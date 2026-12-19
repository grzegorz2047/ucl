//! Optional single-pack reduction in the post-present tail, before driver work.
//! Never extend the ordinary compute scan, never carry early recipes into graphics.
//! A failure here leaves the full archive and the normal late history read intact.
use super::super::{gfx_records, GraphicsHistoryRecord};
use super::{Input, Instant};
use crate::ram_telemetry::win32;
use std::collections::HashSet;
use std::io::Read;
use std::path::PathBuf;

mod parallel;

const MIB: usize = 1 << 20;
const MAX_COPY: usize = 96 * MIB;
const MAX_META: usize = 8 * MIB;
const MAX_RECORDS: usize = 262_144;
const SKIP: usize = usize::MAX;

fn headroom(m: win32::HostMemoryStatus) -> bool {
    let free = m
        .system_commit_limit_bytes
        .zip(m.system_commit_bytes)
        .and_then(|(limit, used)| limit.checked_sub(used));
    let reserve = (1536 + 96 + 32) * MIB as u64;
    m.avail_phys_bytes.is_some_and(|x| x >= reserve) && free.is_some_and(|x| x >= reserve)
}

fn pws() -> Option<u64> {
    let m = win32::query_current_process_memory(None)?;
    if m.private_working_set_source == "pmc_ex2" {
        m.private_working_set_bytes
    } else {
        None
    }
}

pub(super) fn tail_records(
    inputs: &mut [Input],
    keys: &[u64],
    graphics: &[u64],
    stop: impl Fn() -> bool,
) -> (Vec<(u64, usize, usize)>, Vec<u64>) {
    let mut index = Vec::new();
    if keys.is_empty()
        || graphics.is_empty()
        || !matches!(inputs, [Input::Pack{data, records}] if data.len()>=192*MIB && records.len()<=MAX_RECORDS)
        || !std::env::var("UCL_COMPACT_HISTORY_PACK").is_ok_and(|v| v.trim() == "1")
    {
        return parallel::pick(inputs, keys, None, &stop);
    }
    if stop()
        || !headroom(win32::query_host_memory_status())
        || index.try_reserve_exact(inputs[0].len()).is_err()
    {
        return super::available_records(inputs, keys);
    }
    let (mut selected, missing) = parallel::pick(inputs, keys, Some(&mut index), &stop);
    // Early success or even one failed inflate means this isn't a complete index.
    if selected.is_empty() || index.len() != inputs[0].len() || stop() {
        return (selected, missing);
    }
    let t = Instant::now();
    let before = pws();
    let mut paths = vec![gfx_records::path(), gfx_records::shared_history_path()];
    paths.dedup();
    if let Some(wanted) = graphics_keys(&paths, graphics, &stop) {
        if headroom(win32::query_host_memory_status()) {
            if let Some((old, kept, count)) = compact(inputs, &mut selected, &index, &wanted, MAX_COPY, stop) {
                crate::xlog_info!("History pack: status=compacted old_bytes={old} kept_bytes={kept} records={count} compute={} pws_before={before:?} pws_after={:?} elapsed_us={}",selected.len(),pws(),t.elapsed().as_micros());
            }
        }
    }
    (selected, missing)
}

// Limit the reads themselves, even if a writer appends or rotates a history file.
// A complete set of manifest payload IDs is mandatory. The ordinary graphics phase
// reads the files again and remains authoritative, including strict missing errors.
fn graphics_keys(paths: &[PathBuf], recipes: &[u64], stop: impl Fn() -> bool) -> Option<HashSet<u64>> {
    let mut remaining = MAX_META;
    let mut wanted = recipes.iter().copied().collect::<HashSet<_>>();
    let mut keys = HashSet::new();
    for path in paths {
        if stop() {
            return None;
        }
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return None,
        };
        let size = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if size > remaining {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size.checked_add(1)?).ok()?;
        file.take(size as u64 + 1).read_to_end(&mut bytes).ok()?;
        if bytes.len() != size {
            return None;
        }
        remaining -= size;
        for (i, payload) in gfx_records::complete_history_frames(&bytes)?.into_iter().enumerate() {
            if i % 128 == 0 && stop() {
                return None;
            }
            if wanted.remove(&gfx_records::payload_key(payload)) {
                let record = GraphicsHistoryRecord::from_entry(gfx_records::decode(payload)?)?;
                keys.extend(record.identity().1.iter().copied().filter(|&key| key != 0));
            }
        }
    }
    (wanted.is_empty() && !keys.is_empty()).then_some(keys)
}

// Preserve original first-match compute locations and ALL matching graphics
// duplicates in original order. Only compressed slices move, names and the source
// offsets (used by Input::get) stay unchanged. No writes before the last check.
fn compact(
    inputs: &mut [Input],
    selected: &mut [(u64, usize, usize)],
    index: &[u64],
    wanted: &HashSet<u64>,
    limit: usize,
    stop: impl Fn() -> bool,
) -> Option<(usize, usize, usize)> {
    let [Input::Pack { data, records }] = inputs else {
        return None;
    };
    if selected.is_empty() || index.len() != records.len() || index.len() > MAX_RECORDS || wanted.is_empty() || stop()
    {
        return None;
    }
    let mut map = Vec::new();
    map.try_reserve_exact(index.len()).ok()?;
    map.resize(index.len(), SKIP);
    for &(key, file, i) in selected.iter() {
        if file != 0 || index.get(i) != Some(&key) {
            return None;
        }
        map[i] = 0;
    }
    let mut count = 0usize;
    let mut total = 0usize;
    for (i, r) in records.iter().enumerate() {
        if i % 1024 == 0 && stop() {
            return None;
        }
        if map[i] == SKIP && !wanted.contains(&index[i]) {
            continue;
        }
        if r.csize == 0 || r.data.checked_add(r.csize)? > data.len() {
            return None;
        }
        total = total.checked_add(r.csize)?;
        if total > limit {
            return None;
        }
        map[i] = count;
        count += 1;
    }
    let old = data.len();
    if total == 0 || total > old / 2 || stop() {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total).ok()?;
    for (i, r) in records.iter().enumerate() {
        if i % 256 == 0 && stop() {
            return None;
        }
        if map[i] != SKIP {
            out.extend_from_slice(&data[r.data..r.data + r.csize]);
        }
    }
    if out.len() != total || stop() {
        return None;
    }
    let (mut pos, mut offset) = (0, 0);
    records.retain_mut(|r| {
        let keep = map[pos] != SKIP;
        pos += 1;
        if keep {
            r.data = offset;
            offset += r.csize;
        }
        keep
    });
    *data = out;
    for (_, _, i) in selected {
        *i = map[*i];
    }
    Some((old, total, count))
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests;

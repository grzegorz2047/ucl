//! Optional bounded decompression and hashing for a single immutable pack.
//! Only the coordinator tests container type and selects locations. No blobs,
//! source offsets or cache keys are shared between launches.
use super::super::{is_compute_container, scan_records, shaders_key};
use super::{headroom, win32, Input, MAX_RECORDS, MIB};
use crate::gpu::pack;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

type Selection = (Vec<(u64, usize, usize)>, Vec<u64>);
const BATCH: usize = 1024;
const CLAIM: usize = 8;

fn requested(value: Option<&str>) -> usize {
    match value {
        Some("2") => 2,
        Some("3") => 3,
        Some("4") => 4,
        _ => 1,
    }
}

pub(super) fn pick(
    inputs: &[Input],
    keys: &[u64],
    index: Option<&mut Vec<u64>>,
    stop: &impl Fn() -> bool,
) -> Selection {
    let count = requested(std::env::var("UCL_HISTORY_PACK_THREADS").ok().as_deref());
    let [Input::Pack { data, records }] = inputs else {
        return scan_records(inputs, keys, index);
    };
    if count == 1
        || keys.is_empty()
        || !(4096..=MAX_RECORDS).contains(&records.len())
        || stop()
        || !headroom(win32::query_host_memory_status())
        || records.iter().any(|r| r.usize > MIB || r.csize > MIB)
    {
        return scan_records(inputs, keys, index);
    }
    let lanes = count.min(std::thread::available_parallelism().map_or(1, |n| n.get()));
    if lanes < 2 {
        return scan_records(inputs, keys, index);
    }
    let start = Instant::now();
    let (result, stats) = scan(data, records, keys, index, lanes, stop);
    crate::xlog_info!(
        "History pack scan: lanes={lanes} launched_min={} attempted={} consumed={} rechecks={} elapsed_us={}",
        stats.workers_min,
        stats.hashed,
        stats.consumed,
        stats.rechecks,
        start.elapsed().as_micros()
    );
    result
}

#[derive(Default)]
struct Stats {
    workers_min: usize,
    hashed: usize,
    consumed: usize,
    rechecks: usize,
}

// Zero is reserved for inflate failure. shaders_key always sets the low bit.
// Spawn failure just leaves more claims to the caller. The scope joins before
// any slot is read or recycled, even if a worker fails.
fn fill(data: &[u8], records: &[pack::Record], out: &[AtomicU64], lanes: usize) -> usize {
    let cursor = AtomicUsize::new(0);
    let work = || loop {
        let start = cursor.fetch_add(CLAIM, Ordering::Relaxed);
        if start >= records.len() {
            break;
        }
        let end = (start + CLAIM).min(records.len());
        for i in start..end {
            let hash = pack::inflate(data, &records[i]).map_or(0, |blob| shaders_key(&[blob]));
            out[i].store(hash, Ordering::Relaxed);
        }
    };
    std::thread::scope(|scope| {
        let mut active = 1;
        for _ in 1..lanes.min(records.len().div_ceil(CLAIM)) {
            if std::thread::Builder::new().spawn_scoped(scope, &work).is_err() {
                break;
            }
            active += 1;
        }
        work();
        active
    })
}

fn scan(
    data: &[u8],
    records: &[pack::Record],
    keys: &[u64],
    mut index: Option<&mut Vec<u64>>,
    mut lanes: usize,
    stop: &impl Fn() -> bool,
) -> (Selection, Stats) {
    let mut wanted: HashSet<_> = keys.iter().copied().collect();
    let mut found = HashMap::new();
    let mut stats = Stats {
        workers_min: lanes,
        ..Stats::default()
    };
    let hashes = [const { AtomicU64::new(0) }; BATCH];
    for (batch, part) in records.chunks(BATCH).enumerate() {
        if wanted.is_empty() {
            break;
        }
        // Selection is not cancellable in the original path. Finish the same
        // prefix on the caller, without starting more helpers after a stop.
        if lanes > 1 && stop() {
            lanes = 1;
        }
        let workers = fill(data, part, &hashes[..part.len()], lanes);
        stats.workers_min = stats.workers_min.min(workers);
        stats.hashed += part.len();
        for (i, record) in part.iter().enumerate() {
            if wanted.is_empty() {
                break;
            }
            stats.consumed += 1;
            let key = hashes[i].load(Ordering::Relaxed);
            if key == 0 {
                continue;
            }
            if let Some(ix) = &mut index {
                ix.push(key);
            }
            if !wanted.contains(&key) {
                continue;
            }
            // Re-inflate only candidates instead of retaining a batch of payloads.
            stats.rechecks += 1;
            if pack::inflate(data, record).is_some_and(|blob| is_compute_container(&blob)) {
                found.insert(key, batch * BATCH + i);
                wanted.remove(&key);
            }
        }
    }
    let selected = keys.iter().filter_map(|k| found.get(k).map(|&i| (*k, 0, i))).collect();
    let missing = keys.iter().filter(|k| wanted.contains(*k)).copied().collect();
    ((selected, missing), stats)
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;

    fn fixture(bad: bool) -> (Input, u64, u64) {
        let cs = crate::shaders::tests::compute_sample();
        let other = b"not a compute container";
        let a = shaders_key(&[&cs]);
        let b = shaders_key(&[other]);
        assert_ne!(a, b);
        let mut data = Vec::new();
        let mut add = |item: &[u8]| {
            let compressed = miniz_oxide::deflate::compress_to_vec(item, 1);
            let at = data.len();
            data.extend_from_slice(&compressed);
            pack::Record {
                name: "test".into(),
                offset: at,
                flag: 1,
                data: at,
                csize: compressed.len(),
                usize: item.len(),
            }
        };
        let mut records = vec![add(other); 2 * BATCH + 17];
        records[CLAIM + 3] = add(&cs);
        records[BATCH + 5] = records[CLAIM + 3].clone();
        if bad {
            records[0].data = usize::MAX;
        }
        (Input::Pack { data, records }, a, b)
    }

    fn compare(input: &Input, keys: &[u64], expected_consumed: usize) {
        let Input::Pack { data, records } = input else {
            unreachable!()
        };
        let mut reference = vec![42];
        let first = scan_records(std::slice::from_ref(input), keys, Some(&mut reference));
        for n in 1..=4 {
            let mut index = vec![42];
            let (new, stats) = scan(data, records, keys, Some(&mut index), n, &|| false);
            assert_eq!(new, first);
            assert_eq!(index, reference);
            assert_eq!(stats.consumed, expected_consumed);
            assert!(stats.hashed >= stats.consumed && stats.hashed - stats.consumed < BATCH);
            assert_eq!(scan(data, records, keys, None, n, &|| false).0, first);
        }
    }

    #[test]
    fn history_scan_pack_earliest_duplicate_and_short_index() {
        let (input, a, _) = fixture(false);
        compare(&input, &[a, a], CLAIM + 4);
        compare(&input, &[], 0);
    }

    #[test]
    fn history_scan_pack_failed_inflate_does_not_fill_index() {
        let (input, a, _) = fixture(true);
        compare(&input, &[a, 0, a], input.len());
        compare(&input, &[a], CLAIM + 4);
    }

    #[test]
    fn history_scan_pack_rejects_non_compute_and_keeps_miss_order() {
        let (input, a, b) = fixture(false);
        compare(&input, &[0, a, b, 0], input.len());
    }

    #[test]
    fn history_scan_pack_later_batch_and_cancel_between_batches() {
        let (mut input, a, _) = fixture(false);
        let Input::Pack { data, records } = &mut input else {
            unreachable!()
        };
        let old = records[0].clone();
        records.resize(4 * BATCH + 1, old.clone());
        records[CLAIM + 3] = old;
        let mut duplicate = records[BATCH + 5].clone();
        duplicate.offset = data.len();
        let begin = duplicate.data;
        duplicate.data = data.len();
        data.extend_from_within(begin..begin + duplicate.csize);
        records[BATCH + CLAIM * 3] = duplicate;
        compare(&input, &[a], BATCH + 6);
        let Input::Pack { data, records } = &input else {
            unreachable!()
        };
        let calls = std::cell::Cell::new(0);
        let stop = || {
            calls.set(calls.get() + 1);
            calls.get() > 1
        };
        let ((selected, missing), stats) = scan(data, records, &[a], None, 2, &stop);
        assert_eq!(selected, [(a, 0, BATCH + 5)]);
        assert!(missing.is_empty());
        assert_eq!(calls.get(), 2);
        assert_eq!(stats.workers_min, 1);
    }

    #[test]
    fn history_scan_pack_only_explicit_counts() {
        for s in [
            None,
            Some(""),
            Some("1"),
            Some("0"),
            Some("04"),
            Some("4 "),
            Some("5"),
            Some("99"),
        ] {
            assert_eq!(requested(s), 1);
        }
        for n in 2..=4 {
            assert_eq!(requested(Some(&n.to_string())), n);
        }
    }
}

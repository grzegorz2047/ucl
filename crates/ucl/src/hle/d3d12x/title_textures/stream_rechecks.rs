//! Textures streamed in where no watch sees it: checked again by samples of their bytes.
use super::*;

pub(super) static UNCHANGED: AtomicU64 = AtomicU64::new(0);

/// `UCL_TEXTURE_PARTS=0`: a texture that changed goes up as a whole.
pub(super) fn upload_parts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TEXTURE_PARTS").map_or(true, |v| v.trim() != "0"))
}

/// `UCL_TEXTURE_SKIP_UNCHANGED=0` uploads what was written without comparing it.
pub(super) fn unchanged_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TEXTURE_SKIP_UNCHANGED").map_or(true, |v| v.trim() != "0"))
}

/// Frame milestones (relative to last upload or detected content change) at which unwatched
/// textures (e.g. physical-page / `MEM_MAPPED` views that `GetWriteWatch` cannot track) are
/// re-fingerprinted to catch late streaming writes that land after an initial zeroed upload.
const STREAM_RECHECK_MILESTONES: [u64; 5] = [4, 12, 40, 120, 400];
/// Per-slice sample size (start, mid, end -> at most 48 KiB hashed per due texture).
const STREAM_SAMPLE_SLICE: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StreamRecheck {
    pub(super) base_frame: u64,
    pub(super) stage: u8,
    /// `None`: no whole upload since the entry was made (a partial upload made it), so the PC
    /// texture has no known content to compare with and the first milestone queues a whole upload.
    pub(super) last_fp: Option<u64>,
}

pub(super) static STREAM_RECHECK: Mutex<BTreeMap<usize, StreamRecheck>> = Mutex::new(BTreeMap::new());
static LAST_RECHECK_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static STREAM_RECHECK_HITS: AtomicU64 = AtomicU64::new(0);

/// `UCL_TEXTURE_STREAM_RECHECK=0` disables spaced-milestone fingerprinting for unwatched textures.
fn stream_recheck_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_TEXTURE_STREAM_RECHECK").map_or(true, |v| v.trim() != "0"))
}

/// Whether every 4 KiB page of `[src, src + len)` is covered by the sorted, disjoint
/// write-watched spans `watched` (`(base, size)` pairs from `cached_watch_ranges`).
pub(super) fn range_is_fully_watched(src: usize, len: usize, watched: &[(usize, usize)]) -> bool {
    if len == 0 {
        return true;
    }
    let mut lo = src & !0xFFF;
    let hi = src.saturating_add(len).saturating_add(0xFFF) & !0xFFF;
    if lo >= hi {
        return true;
    }
    let mut i = watched.partition_point(|&(b, s)| b.saturating_add(s) <= lo);
    while lo < hi {
        let Some(&(b, s)) = watched.get(i) else {
            return false;
        };
        if b > lo || s == 0 {
            return false;
        }
        lo = b.saturating_add(s);
        i += 1;
    }
    true
}

/// Bounded (<= 48 KiB) start/mid/end fingerprint of a texture's backing memory, read via
/// `read_committed` so uncommitted or concurrently decommitted pages read as zero without faulting.
pub(super) unsafe fn sample_fingerprint(src: usize, size: usize) -> u64 {
    if size == 0 {
        return 0;
    }
    use texture_upload::content_hash;
    if size <= 3 * STREAM_SAMPLE_SLICE {
        let buf = read_committed(src, size);
        return content_hash(&buf);
    }
    let mid = src.saturating_add((size - STREAM_SAMPLE_SLICE) / 2);
    let end = src.saturating_add(size - STREAM_SAMPLE_SLICE);
    let h0 = content_hash(&read_committed(src, STREAM_SAMPLE_SLICE));
    let h1 = content_hash(&read_committed(mid, STREAM_SAMPLE_SLICE));
    let h2 = content_hash(&read_committed(end, STREAM_SAMPLE_SLICE));
    let mut mix = [0u8; 32];
    mix[0..8].copy_from_slice(&h0.to_le_bytes());
    mix[8..16].copy_from_slice(&h1.to_le_bytes());
    mix[16..24].copy_from_slice(&h2.to_le_bytes());
    mix[24..32].copy_from_slice(&(size as u64).to_le_bytes());
    content_hash(&mix)
}

/// Record baseline fingerprints for unwatched textures that go up whole in `todo` so late streaming
/// writes into mapped physical pages are caught at subsequent frame milestones.
pub(super) unsafe fn seed_stream_recheck(todo: &[Due], watched: &[(usize, usize)], frame: u64) {
    if !stream_recheck_enabled() || todo.is_empty() {
        return;
    }
    let mut seeded = Vec::new();
    let mut unsent = Vec::new();
    for d in todo {
        let size = d.tex.size() as usize;
        // (a texture read through its pages counts as watched: they are found written where they
        // are kept, and a fingerprint of the view's own address would read zeros)
        if size == 0 || d.pages.is_some() || range_is_fully_watched(d.src, size, watched) {
            continue;
        }
        // A partial upload sends only the written pages it knows of, or nothing when they are
        // unchanged, so the PC texture does not hold what its memory holds now: the baseline of
        // the last whole upload stays, and so does its schedule (moving the schedule on every
        // partial upload would keep a texture written every few frames from reaching a milestone).
        // A texture with no entry (retired, pruned, never seeded) gets one without a baseline, so
        // its first milestone queues the whole upload that sets one.
        if !d.whole {
            unsent.push(d.res.as_raw() as usize);
            continue;
        }
        let fp = sample_fingerprint(d.src, size);
        seeded.push((d.res.as_raw() as usize, StreamRecheck { base_frame: frame, stage: 0, last_fp: Some(fp) }));
    }
    if !seeded.is_empty() || !unsent.is_empty() {
        let mut g = STREAM_RECHECK.lock().unwrap();
        for (res, state) in seeded {
            g.insert(res, state);
        }
        for res in unsent {
            g.entry(res).or_insert(StreamRecheck { base_frame: frame, stage: 0, last_fp: None });
        }
    }
}

/// At most once per presented frame, re-fingerprint due unwatched textures at spaced milestones.
pub(super) unsafe fn recheck_streamed_unwatched(watched: &[(usize, usize)], frame: u64) {
    if !stream_recheck_enabled() {
        return;
    }
    if LAST_RECHECK_FRAME.swap(frame, Ordering::AcqRel) == frame {
        return;
    }
    recheck_streamed_unwatched_at(watched, frame);
}

/// Re-fingerprint due unwatched textures at `frame`, re-queuing changed entries and resetting
/// their milestone schedule so subsequent higher-resolution mip streams are also caught.
pub(super) unsafe fn recheck_streamed_unwatched_at(watched: &[(usize, usize)], frame: u64) {
    let due: Vec<(usize, Option<u64>)> = {
        let g = STREAM_RECHECK.lock().unwrap();
        if g.is_empty() {
            return;
        }
        g.iter()
            .filter_map(|(&res, st)| {
                let target = *STREAM_RECHECK_MILESTONES.get(st.stage as usize)?;
                (frame.saturating_sub(st.base_frame) >= target).then_some((res, st.last_fp))
            })
            .collect()
    };
    if due.is_empty() {
        return;
    }

    let mut check = Vec::with_capacity(due.len());
    let mut prune = Vec::new();
    {
        let t = TEXTURES.lock().unwrap();
        for (res, prev_fp) in due {
            match t.by_res.get(&res) {
                Some(e) if e.gpu_written => prune.push(res),
                Some(e) if e.pending => {}
                Some(e) => {
                    let size = e.tex.size() as usize;
                    if e.paged || range_is_fully_watched(e.src, size, watched) {
                        prune.push(res);
                    } else {
                        check.push((res, e.src, size, prev_fp));
                    }
                }
                None => {
                    if !t.shadowed.contains_key(&res) {
                        prune.push(res);
                    }
                }
            }
        }
    }
    if !prune.is_empty() {
        let mut g = STREAM_RECHECK.lock().unwrap();
        for res in prune {
            g.remove(&res);
        }
    }
    if check.is_empty() {
        return;
    }

    let results: Vec<(usize, Option<u64>, u64)> = check
        .into_iter()
        .map(|(res, src, size, prev_fp)| (res, prev_fp, sample_fingerprint(src, size)))
        .collect();

    let mut changed = Vec::new();
    {
        let mut g = STREAM_RECHECK.lock().unwrap();
        for (res, prev_fp, cur_fp) in results {
            let Some(st) = g.get_mut(&res) else {
                continue;
            };
            // (an entry without a baseline is always queued)
            if prev_fp != Some(cur_fp) {
                *st = StreamRecheck { base_frame: frame, stage: 0, last_fp: Some(cur_fp) };
                changed.push(res);
            } else {
                st.stage = st.stage.saturating_add(1);
                if st.stage as usize >= STREAM_RECHECK_MILESTONES.len() {
                    g.remove(&res);
                }
            }
        }
    }
    if !changed.is_empty() {
        let mut queued = 0u64;
        {
            let mut t = TEXTURES.lock().unwrap();
            for res in changed {
                if let Some(e) = t.by_res.get_mut(&res) {
                    if !e.gpu_written && !e.pending {
                        e.pending = true;
                        PENDING.fetch_add(1, Ordering::Relaxed);
                        // (a submit takes the pending ones from this set, not from every texture)
                        t.pending_res.insert(res);
                        queued += 1;
                    }
                }
            }
        }
        if queued > 0 {
            let total = STREAM_RECHECK_HITS.fetch_add(queued, Ordering::Relaxed) + queued;
            if total == queued || (total.is_power_of_two() && total >= 16) {
                crate::xlog_info!("D3D12.X: title textures: streamed unwatched re-uploads triggered: {total}");
            }
        }
    }
}

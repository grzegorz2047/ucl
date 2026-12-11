//! Blocks of pages the title writes often, looked at on every submit.
use super::*;

/// `UCL_WATCH_HOT=0`: every look before a submit walks all the watched memory, as before.
/// Otherwise a look takes the 2 MiB blocks written in the last few seconds only, and a thread of
/// its own walks the rest in small steps and makes a block hot when it finds a written page there
/// (within ~10 ms; its pages stay reported until a look takes them). A look over 8 GiB of
/// committed memory took 4.3-4.9 ms however few pages were written, on one thread or split over
/// sixteen (measured, Windows 11 26300); 64 looks of 2 MiB took 0.2 ms. A retail title's world
/// made ~66 submits a frame on one thread, each behind a 7 ms look over ~11 GiB.
///
/// Under Wine, `GetWriteWatch` scans a flat user-space byte array (`view->prot`) without a slow
/// kernel PTE walk, whereas the background walker thread both misses newly written cooled blocks
/// for one frame and contends on Wine's process-wide virtual-memory lock. Default off under Wine
/// unless `UCL_WATCH_HOT=1` is set explicitly.
pub(super) fn hot_looks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| hot_looks_for(std::env::var("UCL_WATCH_HOT").ok().as_deref(), crate::util::under_wine()))
}

pub(super) fn hot_looks_for(env: Option<&str>, under_wine: bool) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some("0") => false,
        Some(_) => true,
        None => !under_wine,
    }
}

pub(super) const HOT_BLOCK: usize = 2 << 20;
/// Default coalescing gap (MiB) for adjacent hot blocks inside one allocation: keeps `take_hot`
/// call counts low under memory-lock contention and bridges nearby cold gaps by default.
/// Overridable via `UCL_WATCH_GAP_MB` (e.g. `8` for tighter opt-in A/B testing).
pub(super) const DEFAULT_HOT_GAP_MB: usize = 64;

pub(super) fn hot_gap_for(env: Option<&str>) -> usize {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_HOT_GAP_MB)
        .saturating_mul(1 << 20)
}

/// the gap up to which hot blocks go into one write-watch call (`UCL_WATCH_GAP_MB`, 64 MiB unless
/// given): a call waits for the process's memory lock, which is busy while the title loads, and
/// costs more than walking some megabytes of pages
fn hot_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| hot_gap_for(std::env::var("UCL_WATCH_GAP_MB").ok().as_deref()))
}
/// a block nothing was written to for this long is left to the walk again (`UCL_WATCH_HOT_MS`,
/// 1500 unless given)
pub(super) fn hot_for() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("UCL_WATCH_HOT_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v >= 20).unwrap_or(1500)))
}

/// Safety margin before `hot_for()` expiry during which `ucl-watch-walk` resumes scanning a
/// cooling block so there is zero blind window across hot -> cold transitions.
/// Returns `None` when `keep < 500 ms` so `ucl-watch-walk` bypasses hot-block skipping entirely
/// under short `UCL_WATCH_HOT_MS` overrides.
pub(super) fn walk_hot_margin(keep: std::time::Duration) -> Option<std::time::Duration> {
    if keep < std::time::Duration::from_millis(500) {
        return None;
    }
    Some((keep / 3).clamp(std::time::Duration::from_millis(250), std::time::Duration::from_millis(500)))
}

#[derive(Default)]
pub(super) struct HotBlocks {
    /// block -> when a look or the walk last found a written page in it
    pub(super) hot: BTreeMap<usize, std::time::Instant>,
    /// the ranges `known` was made for
    ranges: Option<Arc<Vec<(usize, usize)>>>,
    /// the blocks of those ranges (a block new to the ranges starts hot)
    known: std::collections::HashSet<usize>,
}

pub(super) static HOT: Mutex<Option<HotBlocks>> = Mutex::new(None);
/// the ranges of the last look, for the walk
pub(super) static WALK_RANGES: Mutex<Option<Arc<Vec<(usize, usize)>>>> = Mutex::new(None);
/// a look is at its write-watch calls: the walk stays out of the way (the kernel does one such
/// call at a time; with the walk going all the time, a look of 45 calls waited behind it for
/// ~1.3 ms in all)
pub(super) static LOOKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// looks, runs they took, bytes they covered, blocks the walk made hot
pub(super) static HOT_STATS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Pure core of `hot_runs`: update known blocks, expire cold ones older than `keep`, and return
/// coalesced runs (bridging intra-range gaps up to `gap` while covering every hot block) plus the
/// live hot-block count.
pub(super) fn hot_runs_in(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    // a block new to the ranges starts hot: memory just mapped is often written and used at once
    if !h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
        let mut known = std::collections::HashSet::with_capacity(h.known.len());
        for &(base, size) in ranges.iter() {
            let mut b = base & !(HOT_BLOCK - 1);
            while b < base + size {
                if !h.known.contains(&b) {
                    h.hot.insert(b, now);
                }
                known.insert(b);
                b += HOT_BLOCK;
            }
        }
        h.known = known;
        h.ranges = Some(Arc::clone(ranges));
    }
    h.hot.retain(|_, t| now.saturating_duration_since(*t) < keep);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&b, _) in h.hot.iter() {
        let mut j = ranges.partition_point(|&(base, size)| base + size <= b);
        while let Some(&(base, size)) = ranges.get(j) {
            if base >= b + HOT_BLOCK {
                break;
            }
            let (lo, hi) = (b.max(base), (b + HOT_BLOCK).min(base + size));
            if lo < hi {
                match runs.last_mut() {
                    // one call for hot blocks up to `gap` apart in the same range: a call costs
                    // more than walking some megabytes of pages
                    Some(last) if last.0 >= base && lo.saturating_sub(last.0 + last.1) <= gap => last.1 = hi - last.0,
                    _ => runs.push((lo, hi - lo)),
                }
            }
            j += 1;
        }
    }
    (runs, h.hot.len())
}

/// The hot blocks of `ranges` as runs, each inside one range (a write-watch call covers one
/// allocation), and how many blocks are hot.
pub(super) fn hot_runs(ranges: &Arc<Vec<(usize, usize)>>, now: std::time::Instant) -> (Vec<(usize, usize)>, usize) {
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    hot_runs_in(h, ranges, now, hot_for(), hot_gap())
}

/// Snapshot sorted 2 MiB block bases in `h` that are freshly hot (`age < keep - margin`) and will
/// remain covered by per-submit `take_hot` throughout a walk pass. Returns `None` when
/// `walk_hot_margin(keep)` is `None` (`keep < 500 ms`), signalling `ucl-watch-walk` to bypass
/// hot-block skipping and scan every watched range.
pub(super) fn fresh_hot_blocks_in(
    h: &HotBlocks,
    now: std::time::Instant,
    keep: std::time::Duration,
) -> Option<Vec<usize>> {
    let margin = walk_hot_margin(keep)?;
    let fresh_limit = keep.saturating_sub(margin);
    Some(
        h.hot
            .iter()
            .filter_map(|(&b, &t)| (now.saturating_duration_since(t) < fresh_limit).then_some(b))
            .collect(),
    )
}

/// Snapshot sorted 2 MiB block bases currently guaranteed hot across `walk_hot_margin` so
/// `ucl-watch-walk` skips redundant kernel `GetWriteWatch(0)` calls on hot blocks.
/// Returns `None` when `keep < 500 ms`, bypassing hot-block skipping altogether.
pub(super) fn fresh_hot_blocks(now: std::time::Instant) -> Option<Vec<usize>> {
    let keep = hot_for();
    if walk_hot_margin(keep).is_none() {
        return None;
    }
    let g = HOT.lock().unwrap();
    let Some(h) = g.as_ref() else { return Some(Vec::new()) };
    fresh_hot_blocks_in(h, now, keep)
}

/// Subtract sorted 2 MiB `hot_blocks` (`[b, b + HOT_BLOCK)`) from sorted, disjoint allocation
/// `ranges` (`(base, size)`). Every returned span stays strictly inside one input allocation and
/// `cold_walk_ranges(ranges, hot) ∪ (hot ∩ ranges) == ranges`.
pub(super) fn cold_walk_ranges(ranges: &[(usize, usize)], hot_blocks: &[usize]) -> Vec<(usize, usize)> {
    if hot_blocks.is_empty() {
        return ranges.to_vec();
    }
    let mut out = Vec::with_capacity(ranges.len());
    for &(base, size) in ranges {
        if size == 0 {
            continue;
        }
        let end = base.saturating_add(size);
        let mut cur = base;
        let mut j = hot_blocks.partition_point(|&b| b.saturating_add(HOT_BLOCK) <= cur);
        while let Some(&b) = hot_blocks.get(j) {
            if b >= end {
                break;
            }
            if b > cur {
                out.push((cur, b - cur));
            }
            cur = cur.max(b.saturating_add(HOT_BLOCK)).min(end);
            if cur >= end {
                break;
            }
            j += 1;
        }
        if cur < end {
            out.push((cur, end - cur));
        }
    }
    out
}

/// Promote cold 2 MiB blocks discovered by `ucl-watch-walk` into `h.hot` (returning how many
/// newly became hot), and refresh existing near-expiry entries so a cooling block with a fresh
/// write cannot expire before the next submit scans it.
pub(super) fn promote_walk_blocks(h: &mut HotBlocks, blocks: &[usize], now: std::time::Instant) -> u64 {
    let mut promoted = 0u64;
    for &b in blocks {
        match h.hot.entry(b) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(now);
                promoted += 1;
            }
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let slot = o.get_mut();
                if now > *slot {
                    *slot = now;
                }
            }
        }
    }
    promoted
}

/// The blocks of `pages`, which a look found written, are hot from `now` on.
pub(super) fn keep_hot(pages: &[usize], now: std::time::Instant) {
    if pages.is_empty() {
        return;
    }
    if let Some(h) = HOT.lock().unwrap().as_mut() {
        let mut last = usize::MAX;
        for &p in pages {
            let b = p & !(HOT_BLOCK - 1);
            if b != last {
                h.hot.insert(b, now);
                last = b;
            }
        }
    }
}

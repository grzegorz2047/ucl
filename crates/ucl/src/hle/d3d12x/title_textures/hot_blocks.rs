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
    /// sorted, deduplicated 2 MiB block bases of `ranges` (a block new to `ranges` starts hot)
    known: Vec<usize>,
    /// reusable scratch buffer for allocation-free `known` updates when `ranges` changes
    known_scratch: Vec<usize>,
    /// sorted, disjoint underlying `VirtualAlloc` allocations (`uma.watch_regions() + graphics_reservations()`)
    /// so `hot_runs` can coalesce hot blocks up to `hot_gap()` across `WATCH_GAP`-split `ranges`
    /// entries inside the same OS allocation without ever crossing an allocation boundary
    alloc_regions: Vec<(usize, usize)>,
    alloc_regions_gen: Option<u64>,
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

/// Whether `[prev_start, next_end)` lies strictly inside a single underlying `VirtualAlloc`
/// allocation in sorted, disjoint `alloc_regions` (never crossing an allocation boundary).
pub(super) fn same_alloc(alloc_regions: &[(usize, usize)], prev_start: usize, next_end: usize) -> bool {
    if alloc_regions.is_empty() || prev_start >= next_end {
        return false;
    }
    let idx = alloc_regions
        .partition_point(|&(a_base, a_size)| a_base.saturating_add(a_size) <= prev_start);
    alloc_regions
        .get(idx)
        .is_some_and(|&(a_base, a_size)| a_base <= prev_start && next_end <= a_base.saturating_add(a_size))
}

/// Pure core of `hot_runs` with optional underlying `VirtualAlloc` bounds (`alloc_regions`):
/// updates known blocks without reallocating/hashing in steady state, expires cold blocks older
/// than `keep`, and returns coalesced runs bridging gaps up to `gap` within the same watched range
/// OR across adjacent `WATCH_GAP`-split ranges that belong to the same `VirtualAlloc` allocation
/// (never crossing an allocation boundary), plus the live hot-block count.
pub(super) fn hot_runs_in_allocs(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    alloc_regions: &[(usize, usize)],
    now: std::time::Instant,
    keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    // a block new to the ranges starts hot: memory just mapped is often written and used at once
    if !h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
        h.known_scratch.clear();
        let mut old_idx = 0usize;
        let mut last_pushed: Option<usize> = None;
        let mut unsorted = false;
        for &(base, size) in ranges.iter() {
            if size == 0 {
                continue;
            }
            let end = base.saturating_add(size);
            let mut b = base & !(HOT_BLOCK - 1);
            while b < end {
                match last_pushed {
                    Some(prev) if b == prev => {}
                    Some(prev) if b < prev => {
                        unsorted = true;
                        if h.known.binary_search(&b).is_err() {
                            h.hot.insert(b, now);
                        }
                        h.known_scratch.push(b);
                        last_pushed = Some(b);
                    }
                    _ => {
                        while old_idx < h.known.len() && h.known[old_idx] < b {
                            old_idx += 1;
                        }
                        if h.known.get(old_idx).copied() != Some(b) {
                            h.hot.insert(b, now);
                        }
                        h.known_scratch.push(b);
                        last_pushed = Some(b);
                    }
                }
                match b.checked_add(HOT_BLOCK) {
                    Some(next) => b = next,
                    None => break,
                }
            }
        }
        if unsorted {
            h.known_scratch.sort_unstable();
            h.known_scratch.dedup();
        }
        std::mem::swap(&mut h.known, &mut h.known_scratch);
        h.ranges = Some(Arc::clone(ranges));
    }
    h.hot.retain(|_, t| now.saturating_duration_since(*t) < keep);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut range_cursor = 0usize;
    for (&b, _) in h.hot.iter() {
        let b_end = b.saturating_add(HOT_BLOCK);
        while range_cursor < ranges.len()
            && ranges[range_cursor].0.saturating_add(ranges[range_cursor].1) <= b
        {
            range_cursor += 1;
        }
        let mut j = range_cursor;
        while let Some(&(base, size)) = ranges.get(j) {
            if base >= b_end {
                break;
            }
            let (lo, hi) = (b.max(base), b_end.min(base.saturating_add(size)));
            if lo < hi {
                match runs.last_mut() {
                    // one call for hot blocks up to `gap` apart inside the same watched range or
                    // across `WATCH_GAP`-split watched ranges in the same `VirtualAlloc` allocation:
                    // a call waits on the OS memory lock and costs more than walking a cold gap
                    Some(last)
                        if lo.saturating_sub(last.0.saturating_add(last.1)) <= gap
                            && (last.0 >= base || same_alloc(alloc_regions, last.0, hi)) =>
                    {
                        last.1 = hi - last.0;
                    }
                    _ => runs.push((lo, hi - lo)),
                }
            }
            j += 1;
        }
    }
    (runs, h.hot.len())
}

/// Pure core of `hot_runs` without separate allocation bounds (treats each `ranges` entry as its
/// own allocation boundary).
#[cfg(test)]
pub(super) fn hot_runs_in(
    h: &mut HotBlocks,
    ranges: &Arc<Vec<(usize, usize)>>,
    now: std::time::Instant,
    keep: std::time::Duration,
    gap: usize,
) -> (Vec<(usize, usize)>, usize) {
    hot_runs_in_allocs(h, ranges, &[], now, keep, gap)
}

/// The hot blocks of `ranges` as runs, each strictly inside one OS `VirtualAlloc` allocation (a
/// write-watch call covers one allocation), and how many blocks are hot.
pub(super) fn hot_runs(ranges: &Arc<Vec<(usize, usize)>>, now: std::time::Instant) -> (Vec<(usize, usize)>, usize) {
    let res_gen = crate::hle::kernelx::graphics_reservations_gen();
    let keep = hot_for();
    let gap = hot_gap();
    {
        let mut g = HOT.lock().unwrap();
        if let Some(h) = g.as_mut() {
            if h.alloc_regions_gen == Some(res_gen)
                && h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges))
            {
                let allocs = std::mem::take(&mut h.alloc_regions);
                let out = hot_runs_in_allocs(h, ranges, &allocs, now, keep, gap);
                h.alloc_regions = allocs;
                return out;
            }
        }
    }
    // Fetch underlying allocation bounds strictly outside `HOT.lock()` so `HOT` stays a leaf lock.
    let mut allocs = crate::gpu::uma::get().map_or_else(Vec::new, |u| u.watch_regions());
    allocs.extend(crate::hle::kernelx::graphics_reservations());
    allocs.sort_unstable();
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    h.alloc_regions_gen = Some(res_gen);
    let out = hot_runs_in_allocs(h, ranges, &allocs, now, keep, gap);
    h.alloc_regions = allocs;
    out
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

#[cfg(test)]
mod hot_alloc_coalesce_tests {
    use super::*;

    #[test]
    fn same_alloc_strictly_respects_allocation_boundaries() {
        let m = 1usize << 20;
        let allocs = [(0x1000 * m, 512 * m), (0x1200 * m, 512 * m)];
        // Inside first allocation: true.
        assert!(same_alloc(&allocs, 0x1010 * m, 0x1050 * m));
        // Exact full first allocation: true.
        assert!(same_alloc(&allocs, 0x1000 * m, 0x1200 * m));
        // Spanning across two adjacent VirtualAlloc regions (0x11FE..0x1202): MUST be false!
        assert!(!same_alloc(&allocs, 0x11FE * m, 0x1202 * m));
        // Empty alloc list or empty/inverted span: false.
        assert!(!same_alloc(&[], 0x1010 * m, 0x1020 * m));
        assert!(!same_alloc(&allocs, 0x1020 * m, 0x1020 * m));
    }

    #[test]
    fn hot_runs_coalesces_across_watch_gap_splits_in_same_alloc_but_never_crosses_allocs() {
        let m = 1usize << 20;
        let t0 = std::time::Instant::now();
        let keep = std::time::Duration::from_millis(1500);
        let gap = 64 * m;
        // Two adjacent 256 MiB OS VirtualAlloc allocations: A = [1000M, 1256M), B = [1256M, 1512M).
        let allocs = [(1000 * m, 256 * m), (1256 * m, 256 * m)];
        // `watch_ranges()` (WATCH_GAP = 8 MiB) split allocation A into 4 ranges separated by 12 MiB
        // cold gaps (< 64 MiB), plus 1 range in allocation B starting just 2 MiB after A's last range.
        let ranges = Arc::new(vec![
            (1000 * m, 2 * m), // A-0
            (1014 * m, 2 * m), // A-1 (12 MiB gap from A-0)
            (1028 * m, 2 * m), // A-2 (12 MiB gap from A-1)
            (1252 * m, 2 * m), // A-3 (222 MiB gap from A-2 -> must NOT merge with A-2)
            (1256 * m, 2 * m), // B-0 (2 MiB gap from A-3, but distinct allocation B -> MUST NOT merge!)
        ]);
        let mut hb = HotBlocks::default();
        let (runs, hot_count) = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, keep, gap);
        assert_eq!(hot_count, 5);
        // A-0..A-2 coalesce into ONE 30 MiB GetWriteWatch call (cutting 3 syscalls -> 1!),
        // A-3 stays separate (> 64 MiB from A-2), and B-0 stays separate (distinct VirtualAlloc!).
        assert_eq!(runs, vec![(1000 * m, 30 * m), (1252 * m, 2 * m), (1256 * m, 2 * m)]);

        // Every watched range must be covered by the returned runs (zero missed CPU writes).
        for &(base, size) in ranges.iter() {
            let covered = runs.iter().any(|&(rb, rs)| rb <= base && base + size <= rb + rs);
            assert!(covered, "watched range [{base:#x}, {:#x}) must be covered", base + size);
        }
    }

    #[test]
    fn known_block_diff_marks_only_new_blocks_hot_without_missing_unsorted_ranges() {
        let m = 1usize << 20;
        let t0 = std::time::Instant::now();
        let t1 = t0 + std::time::Duration::from_secs(2); // expires t0 blocks (keep = 1.5 s)
        let keep = std::time::Duration::from_millis(1500);
        let mut hb = HotBlocks::default();

        let r1 = Arc::new(vec![(100 * m, 4 * m)]); // blocks 100M, 102M
        let (_, n1) = hot_runs_in_allocs(&mut hb, &r1, &[(100 * m, 64 * m)], t0, keep, 64 * m);
        assert_eq!(n1, 2);

        // Add new block 106M (and pass unsorted order to exercise the fallback sort/dedup path).
        let r2 = Arc::new(vec![(106 * m, 2 * m), (100 * m, 4 * m)]);
        let (runs2, n2) = hot_runs_in_allocs(&mut hb, &r2, &[(100 * m, 64 * m)], t1, keep, 64 * m);
        // Old blocks 100M and 102M expired at t1; ONLY newly added block 106M starts hot!
        assert_eq!(n2, 1);
        assert_eq!(runs2, vec![(106 * m, 2 * m)]);
    }
}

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
/// the gap up to which hot blocks go into one write-watch call (`UCL_WATCH_GAP_MB`, 64 unless
/// given): a call waits for the process's memory lock, which is busy while the title loads, and
/// costs more than walking some megabytes of pages
fn hot_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("UCL_WATCH_GAP_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64) << 20)
}
/// a block nothing was written to for this long is left to the walk again (`UCL_WATCH_HOT_MS`,
/// 1500 unless given)
pub(super) fn hot_for() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("UCL_WATCH_HOT_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v >= 20).unwrap_or(1500)))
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

/// The hot blocks of `ranges` as runs, each inside one range (a write-watch call covers one
/// allocation), and how many blocks are hot.
pub(super) fn hot_runs(ranges: &Arc<Vec<(usize, usize)>>, now: std::time::Instant) -> (Vec<(usize, usize)>, usize) {
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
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
    let keep = hot_for();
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
                    // one call for hot blocks up to HOT_GAP apart in the same range: a call costs
                    // about as much as walking 6 MiB of committed pages
                    Some(last) if last.0 >= base && lo - (last.0 + last.1) <= hot_gap() => last.1 = hi - last.0,
                    _ => runs.push((lo, hi - lo)),
                }
            }
            j += 1;
        }
    }
    (runs, h.hot.len())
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

//! Writes that are known without a look: noted by UCL or by the GPU.
use super::*;

/// Ranges of the title's memory UCL wrote itself (DirectStorage data) since the last look: a
/// title's loads write gigabytes that way, and the write watch would find the pages one look after
/// the other (each block of them stayed hot for `hot_for`, and every look walked it).
static KNOWN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// `UCL_DS_KNOWN_WRITES=0`: what DirectStorage writes is found by the write watch, as before.
pub(super) fn known_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_DS_KNOWN_WRITES").map_or(true, |v| v.trim() != "0"))
}

/// UCL wrote `[at, at + len)` of the title's memory itself (DirectStorage data). Called once the
/// bytes are there and before the title can learn of it. The write watch is cleared for the pages
/// inside the range (written whole by this, and by nobody else while the request ran); the pages
/// at its ends stay in it, for a neighbour's writes.
pub fn note_known_write(at: usize, len: usize) {
    if len == 0 || !known_writes() || crate::gpu::uma::get().is_none() {
        return;
    }
    let (lo, hi) = ((at + 0xFFF) & !0xFFF, (at + len) & !0xFFF);
    if hi > lo {
        if crate::hle::kernelx::window_use::told_of_stores() {
            crate::hle::kernelx::window_use::cpu(at, len);
        }
        // (not write-watched memory: nothing to clear)
        unsafe { ResetWriteWatch(lo as *const c_void, hi - lo) };
    }
    KNOWN.lock().unwrap().push((at, len));
}

/// Record a GPU write that landed directly into CPU memory `[at, at + len)` through a page view so
/// the next texture and mirror refresh scans those pages into `dirty`. Unlike `note_known_write`,
/// this does not reset write-watch and runs regardless of `UCL_DS_KNOWN_WRITES`.
pub(in crate::hle::d3d12x) fn gpu_wrote(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    KNOWN.lock().unwrap().push((at, len));
}

/// Take the pages the CPU wrote in `[at, at + len)` from the write watch, for a reader that is not the
/// refresh: they are handed to the next look, which would not find them any more. None: the watch
/// cannot be read.
pub(crate) unsafe fn take_written_for_all(at: usize, len: usize) -> Option<Vec<usize>> {
    // (no look between the take and the note)
    let _refresh = REFRESH.lock().unwrap_or_else(|e| e.into_inner());
    let (mut buf, mut pages, mut page) = (vec![std::ptr::null_mut(); (len / 0x1000 + 2).min(WATCH_BUF_LEN)], Vec::new(), 0x1000u32);
    let whole = take_written_with_options(at, len, &mut buf, &mut pages, &mut page, None, split_reset_write_watch(), None);
    let mut known = KNOWN.lock().unwrap();
    for &p in &pages {
        match known.last_mut() {
            Some(l) if l.0 + l.1 == p => l.1 += 0x1000,
            _ => known.push((p, 0x1000)),
        }
    }
    drop(known);
    whole.then_some(pages)
}

#[cfg(test)]
pub(crate) fn known_in(at: usize, len: usize) -> Vec<(usize, usize)> {
    KNOWN.lock().unwrap().iter().copied().filter(|r| r.0 >= at && r.0 < at + len).collect()
}

#[cfg(test)]
pub(crate) fn forget_known_in(at: usize, len: usize) {
    KNOWN.lock().unwrap().retain(|r| r.0 < at || r.0 >= at + len);
}

#[cfg(test)]
pub(crate) struct RefreshHold(Option<std::sync::MutexGuard<'static, ()>>);

#[cfg(test)]
impl Drop for RefreshHold {
    fn drop(&mut self) {
        drop(self.0.take());
        REFRESH.clear_poison();
    }
}

#[cfg(test)]
pub(crate) fn hold_refresh_for_test() -> RefreshHold {
    RefreshHold(Some(REFRESH.lock().unwrap_or_else(|e| e.into_inner())))
}

/// The pages of the known writes, added to `dirty`.
pub(super) fn take_known(dirty: &mut Vec<usize>) {
    let ranges = std::mem::take(&mut *KNOWN.lock().unwrap());
    for (at, len) in ranges {
        let mut p = at & !0xFFF;
        while p < at + len {
            dirty.push(p);
            p += 0x1000;
        }
    }
}

/// Maximum wall-clock window for the per-thread `mark_hot` fast-reject cache.
/// Clamped to `min(keep / 4, 200 ms)` (and disabled when `keep < 40 ms`). When TLS is active,
/// the block's seed timestamp is advanced by the exact `tls_window` grace so ANY write skipped
/// during `[seed_at, seed_at + tls_window]` remains guaranteed hot through `write_at + keep`.
const MARK_HOT_TLS_WINDOW: std::time::Duration = std::time::Duration::from_millis(200);
const MARK_HOT_TLS_MIN_KEEP: std::time::Duration = std::time::Duration::from_millis(40);
/// Keep 4 distinct 256 KiB blocks per thread so alternating descriptor-heap writes and transient
/// buffer-view seeds (CBV/SRV/UAV) do not evict each other and thrash `HOT.lock()`.
const MARK_HOT_TLS_SLOTS: usize = 4;

#[derive(Clone, Copy)]
struct MarkHotTlsEntry {
    block: usize,
    frame: u64,
    at: std::time::Instant,
    epoch: u64,
}

struct MarkHotTlsCache {
    entries: [Option<MarkHotTlsEntry>; MARK_HOT_TLS_SLOTS],
    next: usize,
}

impl MarkHotTlsCache {
    const EMPTY: Self = Self {
        entries: [None; MARK_HOT_TLS_SLOTS],
        next: 0,
    };

    #[inline]
    fn hit(
        &self,
        block: usize,
        frame: u64,
        epoch: u64,
        now: std::time::Instant,
        window: std::time::Duration,
    ) -> bool {
        self.entries
            .iter()
            .any(|&e| mark_hot_tls_hit(e, block, frame, epoch, now, window))
    }

    #[inline]
    fn record(&mut self, entry: MarkHotTlsEntry) {
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.is_some_and(|cur| cur.block == entry.block))
        {
            *slot = Some(entry);
            return;
        }
        self.entries[self.next] = Some(entry);
        self.next = (self.next + 1) % MARK_HOT_TLS_SLOTS;
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.entries.iter().all(Option::is_none)
    }
}

std::thread_local! {
    static LAST_MARKED_BLOCKS: std::cell::RefCell<MarkHotTlsCache> =
        const { std::cell::RefCell::new(MarkHotTlsCache::EMPTY) };
}

#[cfg(test)]
static MARK_HOT_LOCK_TAKES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn mark_hot_tls_window(keep: std::time::Duration) -> std::time::Duration {
    if keep < MARK_HOT_TLS_MIN_KEEP {
        std::time::Duration::ZERO
    } else {
        (keep / 4).min(MARK_HOT_TLS_WINDOW)
    }
}

#[inline]
fn mark_hot_tls_hit(
    cached: Option<MarkHotTlsEntry>,
    block: usize,
    frame: u64,
    epoch: u64,
    now: std::time::Instant,
    window: std::time::Duration,
) -> bool {
    let Some(e) = cached else { return false };
    e.block == block
        && e.frame == frame
        && e.epoch == epoch
        && now.saturating_duration_since(e.at) <= window
}

fn mark_hot_at_with_keep(
    at: usize,
    len: usize,
    now: std::time::Instant,
    frame: u64,
    keep: std::time::Duration,
) {
    let first_block = at & !(HOT_BLOCK - 1);
    let last_block = at.saturating_add(len - 1) & !(HOT_BLOCK - 1);
    let tls_window = mark_hot_tls_window(keep);
    let use_tls = first_block == last_block && !tls_window.is_zero();
    if use_tls {
        let epoch = hot_epoch();
        if LAST_MARKED_BLOCKS.with(|c| c.borrow().hit(first_block, frame, epoch, now, tls_window)) {
            return;
        }
    }
    #[cfg(test)]
    MARK_HOT_LOCK_TAKES.fetch_add(1, Ordering::Relaxed);
    let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
    // (nothing looked yet: blocks new to the ranges start hot; do NOT populate TLS until a seed
    // actually lands in an initialized `HotBlocks` instance)
    let Some(h) = g.as_mut() else { return };
    let seed_ts = if use_tls {
        now.checked_add(tls_window).unwrap_or(now)
    } else {
        now
    };
    seed_hot_range_in_at(h, at, len, seed_ts, frame);
    let seeded_epoch = if use_tls { hot_epoch() } else { 0 };
    drop(g);
    if use_tls {
        LAST_MARKED_BLOCKS.with(|c| {
            c.borrow_mut().record(MarkHotTlsEntry {
                block: first_block,
                frame,
                at: now,
                epoch: seeded_epoch,
            });
        });
    }
}

/// Memory the title just committed or placed something in: the looks take its blocks for a
/// while, as they do a block new to the ranges (a write made right after the commit is there
/// for the next submit).
pub(in crate::hle::d3d12x) fn mark_hot(at: usize, len: usize) {
    if len == 0 || !hot_looks() {
        return;
    }
    let now = std::time::Instant::now();
    let frame = super::super::present::frames();
    mark_hot_at_with_keep(at, len, now, frame, hot_for());
}

#[cfg(test)]
mod mark_hot_tls_tests {
    #![cfg(feature = "t-d3d12x-sparse")]
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn mark_hot_tls_fast_reject_respects_boundaries_uninit_hot_epoch_and_long_frames() {
        let _guard = hold_refresh_for_test();
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);

        let b0 = 0x4000_0000usize;
        let b1 = b0 + HOT_BLOCK;
        let ranges = Arc::new(vec![(b0, 4 * HOT_BLOCK)]);
        let allocs = [(b0, 4 * HOT_BLOCK)];
        let default_keep = Duration::from_millis(1500);
        let short_keep = Duration::from_millis(20);
        let t0 = Instant::now();

        // 1. When HOT is None, mark_hot_at_with_keep must NOT populate TLS so the first call after
        //    HOT initializes still acquires HOT.lock() and seeds b0.
        let prev_hot = {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            g.take()
        };
        bump_hot_epoch();
        let takes_before = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        mark_hot_at_with_keep(b0 + 64, 32, t0, 10, default_keep);
        assert_eq!(MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed), takes_before + 1);
        assert!(
            LAST_MARKED_BLOCKS.with(|c| c.borrow().is_empty()),
            "uninitialized HOT must not populate TLS"
        );

        // Initialize HOT with stable already-known ranges, then expire initial known-range seeding
        // so only explicit `mark_hot` seeds can keep `b0` in hot runs.
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let mut hb = HotBlocks::default();
            let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, default_keep, 0);
            let _ = hot_runs_in_allocs(
                &mut hb,
                &ranges,
                &allocs,
                t0 + Duration::from_secs(5),
                default_keep,
                0,
            );
            assert!(hb.hot.is_empty(), "precondition: all initial known blocks must be cold");
            *g = Some(hb);
        }
        let t_base = t0 + Duration::from_secs(6);

        // 2. Default TTL (1,500 ms): 32 consecutive single-block writes skip HOT.lock() 31 times,
        //    AND a TLS-skipped write at +190 ms (even with an intervening consumed write at +10 ms)
        //    MUST keep `b0` included in actual `hot_runs` at +1,510 ms (zero premature expiry!).
        let takes_init = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        mark_hot_at_with_keep(b0 + 64, 32, t_base, 10, default_keep);
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            keep_hot_in_at(g.as_mut().unwrap(), &[b0 + 64], t_base + Duration::from_millis(10), 10);
        }
        for i in 1..32usize {
            mark_hot_at_with_keep(b0 + i * 32, 32, t_base + Duration::from_millis(190), 10, default_keep);
        }
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_init + 1,
            "32 consecutive single-block writes within tls_window must acquire HOT.lock() only once"
        );
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let (runs, hot_now) = hot_runs_in_allocs(
                g.as_mut().unwrap(),
                &ranges,
                &allocs,
                t_base + Duration::from_millis(1510),
                default_keep,
                0,
            );
            assert_eq!(hot_now, 1);
            assert!(
                runs.iter().any(|&(base, len)| base <= b0 && b0 + HOT_BLOCK <= base + len),
                "TLS-skipped write at +190 ms must remain included in hot_runs at +1,510 ms: runs={runs:x?}"
            );
        }

        // 3. Short legal TTL (`UCL_WATCH_HOT_MS=20`): TLS disables (`tls_window == 0`), so write at
        //    +25 ms refreshes HOT and look at +26 ms MUST keep `b0` in actual `hot_runs`.
        let t_short = t_base + Duration::from_secs(5);
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let _ = hot_runs_in_allocs(g.as_mut().unwrap(), &ranges, &allocs, t_short, short_keep, 0);
            assert!(g.as_ref().unwrap().hot.is_empty());
        }
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);
        mark_hot_at_with_keep(b0 + 64, 32, t_short, 11, short_keep);
        mark_hot_at_with_keep(b0 + 96, 32, t_short + Duration::from_millis(25), 11, short_keep);
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let (runs, hot_now) = hot_runs_in_allocs(
                g.as_mut().unwrap(),
                &ranges,
                &allocs,
                t_short + Duration::from_millis(26),
                short_keep,
                0,
            );
            assert_eq!(hot_now, 1);
            assert!(
                runs.iter().any(|&(base, len)| base <= b0 && b0 + HOT_BLOCK <= base + len),
                "short-TTL (20 ms) write at +25 ms must stay included in hot_runs at +26 ms: runs={runs:x?}"
            );
        }

        // 4. Write crossing the 256 KiB boundary MUST NOT fast-reject; seeds BOTH b0 and b1.
        let t_cross = t_short + Duration::from_secs(5);
        mark_hot_at_with_keep(b0 + 32, 32, t_cross, 12, default_keep);
        let takes_cross = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        mark_hot_at_with_keep(b1 - 16, 64, t_cross + Duration::from_millis(10), 12, default_keep);
        assert_eq!(MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed), takes_cross + 1);
        {
            let g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let h = g.as_ref().unwrap();
            assert!(h.hot.contains_key(&b0));
            assert!(h.hot.contains_key(&b1), "cross-boundary write must seed second 256 KiB block");
        }

        // 5. Long frame (> MARK_HOT_TLS_WINDOW) MUST re-seed on the same frame so block cannot cool.
        let takes_long = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        let t_long = t_cross + MARK_HOT_TLS_WINDOW + Duration::from_millis(50);
        mark_hot_at_with_keep(b0 + 128, 32, t_long, 12, default_keep);
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_long + 1,
            "write past MARK_HOT_TLS_WINDOW on a long frame must re-acquire HOT.lock() and refresh"
        );

        // 6. Cross-thread eviction / epoch bump MUST immediately invalidate TLS on this thread.
        let jh = std::thread::spawn(move || {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(h) = g.as_mut() {
                h.hot.remove(&b0);
            }
            bump_hot_epoch();
        });
        jh.join().unwrap();
        let takes_evict = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        mark_hot_at_with_keep(b0 + 128, 32, t_long + Duration::from_millis(5), 12, default_keep);
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_evict + 1,
            "global HOT_EPOCH bump on another thread must invalidate TLS immediately"
        );
        {
            let g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            assert!(g.as_ref().unwrap().hot.contains_key(&b0), "b0 must be re-seeded after epoch invalidation");
        }

        // Restore prior HOT state cleanly so sibling tests are unaffected.
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            *g = prev_hot;
            bump_hot_epoch();
        }
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);
    }

    #[test]
    fn mark_hot_tls_handles_alternating_descriptor_and_buffer_blocks_without_lock_thrash() {
        let _guard = hold_refresh_for_test();
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);

        let b0 = 0x5000_0000usize;
        let blocks = [
            b0,
            b0 + HOT_BLOCK,
            b0 + 2 * HOT_BLOCK,
            b0 + 3 * HOT_BLOCK,
            b0 + 4 * HOT_BLOCK,
        ];
        let ranges = Arc::new(vec![(b0, 5 * HOT_BLOCK)]);
        let allocs = [(b0, 5 * HOT_BLOCK)];
        let keep = Duration::from_millis(1500);
        let t0 = Instant::now();

        let prev_hot = {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let prev = g.take();
            let mut hb = HotBlocks::default();
            let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0, keep, 0);
            let _ = hot_runs_in_allocs(&mut hb, &ranges, &allocs, t0 + Duration::from_secs(5), keep, 0);
            assert!(hb.hot.is_empty(), "precondition: all initial blocks must be cold");
            *g = Some(hb);
            prev
        };
        bump_hot_epoch();

        // Phase A: 64 alternating iterations across 4 distinct blocks within tls_window on one frame
        // must acquire HOT.lock() only 4 times total (not 256).
        let t_a = t0 + Duration::from_secs(6);
        let takes_a = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        for iter in 0..64usize {
            let ts = t_a + Duration::from_millis((iter % 150) as u64);
            for &b in &blocks[..4] {
                mark_hot_at_with_keep(b + 32, 32, ts, 20, keep);
            }
        }
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_a + 4,
            "64 alternating rounds across 4 blocks must acquire HOT.lock() exactly 4 times"
        );
        {
            let g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let h = g.as_ref().unwrap();
            for &b in &blocks[..4] {
                assert!(h.hot.contains_key(&b), "block {b:#x} must be seeded in HOT");
            }
        }

        // Phase B: in-place refresh of an expired slot (b0) must NOT evict still-fresh partners (b1..b3).
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);
        let t1 = t_a + Duration::from_secs(2);
        let takes_b = MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed);
        mark_hot_at_with_keep(blocks[0] + 64, 32, t1, 21, keep);
        for &b in &blocks[1..4] {
            mark_hot_at_with_keep(b + 64, 32, t1 + Duration::from_millis(100), 21, keep);
        }
        assert_eq!(MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed), takes_b + 4);

        let t_refresh = t1 + Duration::from_millis(250);
        mark_hot_at_with_keep(blocks[0] + 96, 32, t_refresh, 21, keep);
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_b + 5,
            "expired b0 must refresh with 1 lock take"
        );
        for &b in &blocks[1..4] {
            mark_hot_at_with_keep(b + 96, 32, t_refresh, 21, keep);
        }
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_b + 5,
            "in-place refresh of b0 must keep b1..b3 cached with 0 extra lock takes"
        );

        // Phase C: inserting a 5th distinct block evicts slot 0 (b0) in FIFO order.
        mark_hot_at_with_keep(blocks[4] + 32, 32, t_refresh, 21, keep);
        assert_eq!(MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed), takes_b + 6);
        mark_hot_at_with_keep(blocks[0] + 128, 32, t_refresh + Duration::from_millis(5), 21, keep);
        assert_eq!(
            MARK_HOT_LOCK_TAKES.load(Ordering::Relaxed),
            takes_b + 7,
            "5th distinct block must evict slot 0 (b0) so touching b0 re-acquires HOT.lock()"
        );

        // Restore prior HOT state cleanly so sibling tests are unaffected.
        {
            let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
            *g = prev_hot;
            bump_hot_epoch();
        }
        LAST_MARKED_BLOCKS.with(|c| *c.borrow_mut() = MarkHotTlsCache::EMPTY);
    }
}

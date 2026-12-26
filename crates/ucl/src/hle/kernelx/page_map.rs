//! Physical-page mapping, unmapping, moving, home commit/reclaim helpers, and GPU-view placement.

use super::*;

/// Updated per drain or speculative batch, never per page. The scope is reset by
/// AwayReclaimScope at the beginning and end of an individual mapping.
#[derive(Default, Clone, Copy)]
pub(super) struct HomeDrains {
    sum: usize,
    high: usize,
    drains: usize,
    // Frozen for the whole call so the sparse flush and drain always use the same threshold.
    tight: bool,
    skipped_dest_pages: usize,
    skipped_home_batches: usize,
}

impl HomeDrains {
    fn add(&mut self, pages: usize) {
        self.sum = self.sum.saturating_add(pages);
        self.high = self.high.max(pages);
        self.drains = self.drains.saturating_add(1);
    }

    fn skip_dest_run(&mut self, pages: usize) -> bool {
        if self.tight {
            self.skipped_dest_pages = self.skipped_dest_pages.saturating_add(pages);
        }
        self.tight
    }

    fn skip_home_batch(&mut self) -> bool {
        if self.tight {
            self.skipped_home_batches = self.skipped_home_batches.saturating_add(1);
        }
        self.tight
    }
}

// UCL_MOVE_PRESSURE=1: avoid allocating the remaining destinations/backup homes before
// the first page moves. Small calls retain the fast path. The limit covers pending home
// returns only, never the separate deferred OS decommits or a mandatory at-home mapping.
const TIGHT_GIVE_BACK_PAGES: usize = 128; // 8 MiB

fn limit_moves_for(enabled: bool, n: usize, level: crate::hle::d3d12x::governor::Level) -> bool {
    enabled && n > TIGHT_GIVE_BACK_PAGES && level >= crate::hle::d3d12x::governor::Level::Hard
}

fn limit_moves(n: usize) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if n <= TIGHT_GIVE_BACK_PAGES {
        return false;
    }
    let enabled = *ENABLED.get_or_init(|| std::env::var("UCL_MOVE_PRESSURE").as_deref() == Ok("1"));
    // level() is Green when the governor is disabled, not yet sampled or observing only.
    limit_moves_for(enabled, n, crate::hle::d3d12x::governor::level())
}

mod home_trace {
    use super::HomeDrains;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;

    #[derive(Default)]
    struct Counts {
        calls: AtomicU64,
        os_high: AtomicU64,
        os_large: AtomicU64,
        home_high: AtomicU64,
        home_large: AtomicU64,
    }

    fn crossing(old: u64, new: u64) -> bool {
        new > 512 && (old <= 512 || new.ilog2() > old.ilog2())
    }

    impl Counts {
        fn record(&self, os: u64, home: u64) -> Option<[u64; 5]> {
            let count = self.calls.fetch_add(1, Relaxed).wrapping_add(1);
            let old_os = self.os_high.fetch_max(os, Relaxed);
            let old_home = self.home_high.fetch_max(home, Relaxed);
            if os > 512 {
                self.os_large.fetch_add(1, Relaxed);
            }
            if home > 512 {
                self.home_large.fetch_add(1, Relaxed);
            }
            (count.is_power_of_two() || crossing(old_os, os) || crossing(old_home, home)).then(|| {
                [count, old_os.max(os), self.os_large.load(Relaxed), old_home.max(home), self.home_large.load(Relaxed)]
            })
        }
    }

    // Only after dropping both AWAY and the pending decommit guard. Count
    // prepared OS ranges and accepted home pages independently. An accepted
    // decommit may cover uncommitted pages. Neither metric measures RSS.
    pub(super) fn observe(
        scatter: bool, null: bool, n: usize, os: usize, sparse: usize, early: HomeDrains,
        tail: usize, ok: bool, map_us: u128, tail_us: u128,
    ) {
        // Count eligible precommit attempts skipped, not pages saved. A home batch
        // might have found no homes to commit and the eventual copies still run.
        if early.tight {
            static TIGHT_CALLS: AtomicU64 = AtomicU64::new(0);
            static DEST_PAGES: AtomicU64 = AtomicU64::new(0);
            static HOME_BATCHES: AtomicU64 = AtomicU64::new(0);
            let dest = DEST_PAGES.fetch_add(early.skipped_dest_pages as u64, Relaxed) + early.skipped_dest_pages as u64;
            let homes = HOME_BATCHES.fetch_add(early.skipped_home_batches as u64, Relaxed) + early.skipped_home_batches as u64;
            let calls = TIGHT_CALLS.fetch_add(1, Relaxed).wrapping_add(1);
            if calls.is_power_of_two() || !ok {
                crate::xlog_info!(
                    "kernelx: move pressure calls={calls} skip_dest_precommit_pages={dest} skip_home_ahead_batches={homes} last_scatter={} n={n} early={} drains={} largest={} tail={tail} ok={} map_us={map_us} tail_us={tail_us}",
                    scatter as u8, early.sum, early.drains, early.high, ok as u8
                );
            }
        }
        static ACTIVE: OnceLock<bool> = OnceLock::new();
        if n <= 512 || !*ACTIVE.get_or_init(|| std::env::var("UCL_TRACE_HOME_RETURNS").as_deref() == Ok("1")) {
            return;
        }
        static ALL: OnceLock<[Counts; 4]> = OnceLock::new();
        let stats = &ALL.get_or_init(Default::default)[2 * scatter as usize + null as usize];
        let high = early.high.max(tail);
        if let Some([calls, os_high, os_large, home_high, home_large]) = stats.record(os as u64, high as u64) {
            crate::xlog_info!(
                "kernelx: home returns n_gt512=1 scatter={} null={} calls={calls} os_high={os_high} os_large={os_large} home_high={home_high} home_large={home_large} n={n} os={os} sparse={sparse} early={} drains={} largest={} tail={tail} ok={} map_us={map_us} tail_us={tail_us}",
                scatter as u8, null as u8, early.sum, early.drains, early.high, ok as u8
            );
        }
    }

    #[test]
    fn home_trace_detects_separate_pressure_directions() {
        let c = Counts::default();
        assert_eq!(c.record(512, 512), Some([1, 512, 0, 512, 0]));
        assert_eq!(c.record(0, 0), Some([2, 512, 0, 512, 0]));
        assert_eq!(c.record(513, 0), Some([3, 513, 1, 512, 0]));
        assert_eq!(c.record(0, 0), Some([4, 513, 1, 512, 0]));
        assert_eq!(c.record(0, 513), Some([5, 513, 1, 513, 1]));
        assert_eq!(c.record(999, 999), None);
        assert_eq!(c.record(0, 1024), Some([7, 999, 2, 1024, 3]));
        assert_eq!(Counts::default().record(0, 4096), Some([1, 0, 0, 4096, 1]));
    }

    #[test]
    fn home_trace_distinguishes_peak_from_total() {
        let mut d = HomeDrains::default();
        for n in [512, 512, 512, 0, 128] {
            d.add(n);
        }
        assert_eq!((d.drains, d.sum, d.high), (5, 1664, 512));
        let next = HomeDrains::default();
        assert_eq!((next.drains, next.sum, next.high), (0, 0, 0));
    }
}

/// Where UCL keeps page `page`'s bytes now: the address the title mapped it at last, else its
/// home (`true`); `(0, false)` when no allocated page has that number. Caller holds AWAY.
pub(super) fn place_of(away: Option<&Away>, page: usize) -> (usize, bool) {
    if let Some(&at) = away.and_then(|a| a.page.get(&page)) {
        return (at, false);
    }
    page_home(page).map_or((0, false), |h| (h, true))
}

/// Whether kernelx sees memory at `at` decommitted or released, and can tell sparse first:
/// unified memory or a graphics reservation (a tile of a GPU view may show such a place).
pub(super) fn freeing_is_seen(at: usize) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.contains(at)) || in_graphics_reservation(at)
}

/// Classify GPU-view pages returned by `mirrors::peek_page_at` / `mirrors::page_at` into
/// `(from, follow, relink)`: `follow` tiles were linked over `from` where a tile could show them
/// and move to a place where a tile may show them; `relink` tiles are linked again on next submit.
fn classify_moving(moving: &[(usize, usize, bool)], tile: bool) -> (usize, Vec<usize>, Vec<usize>) {
    let from = if tile { moving.iter().find(|m| m.1 != 0 && m.2).map_or(0, |m| m.1) } else { 0 };
    let (mut follow, mut relink): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    for &(g, was, could) in moving {
        let to = if from != 0 && was == from && could { &mut follow } else { &mut relink };
        to.push(g);
    }
    (from, follow, relink)
}

/// `UCL_PAGE_MOVE_HASH=1` (default off): are a moved page's bytes the same where it went?
fn page_move_hash_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_PAGE_MOVE_HASH").as_deref() == Ok("1"))
}

/// Fast 64-bit hash over one committed 64 KiB physical page (`UCL_PAGE_MOVE_HASH=1`, default off).
unsafe fn hash_phys_page(addr: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let p = addr as *const u64;
    for i in 0..(PHYS_PAGE / 8) {
        let w = std::ptr::read_unaligned(p.add(i));
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
        h = h.rotate_left(13);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccdu64);
    h ^= h >> 33;
    h
}

/// Log only when a moving 64 KiB copy sees a source/destination hash mismatch.
fn note_move_hash_mismatch(
    kind: &str,
    page: usize,
    from: usize,
    to: usize,
    leave: u64,
    arrive: u64,
    src_after: u64,
) {
    static DIFFS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = DIFFS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 64 || n.is_power_of_two() {
        crate::xlog_error!(
            "kernelx: page-move hash mismatch ({kind}, page={page:#x}, {from:#x}->{to:#x}): leave={leave:#018x} arrive={arrive:#018x} src_after={src_after:#018x} (#{n})"
        );
    }
}

/// 64 KiB CPU copy for a moving physical page (`unmap_away`, `move_away`, `map_pages`), invoked
/// inside `page_placed_with_copy`'s closure so tests can verify `STATE` ownership and pre-publish
/// state at the exact point of the copy.
unsafe fn copy_moving_page_checked(from: usize, to: usize, check: Option<(&str, usize)>) -> Option<u64> {
    #[cfg(test)]
    tests::BEFORE_MOVE_COPY.with(|h| {
        if let Some(f) = h.borrow_mut().as_mut() {
            f(from, to);
        }
    });
    #[cfg(test)]
    tests::LAST_MOVE_COPY_HELD_STATE.with(|c| {
        c.set(Some(crate::hle::d3d12x::sparse::state_held_by_current_thread()));
    });
    let hash_on = check.is_some() && page_move_hash_enabled();
    let from_before = if hash_on { hash_phys_page(from) } else { 0 };
    coming_back::copy(from, to);
    if hash_on {
        let to_after = hash_phys_page(to);
        if to_after != from_before {
            let from_after = hash_phys_page(from);
            if let Some((kind, page)) = check {
                note_move_hash_mismatch(kind, page, from, to, from_before, to_after, from_after);
            }
        }
        return Some(to_after);
    }
    None
}

/// Optional post-placement check while `AWAY` is still held: detects writes landing on `from`
/// between `copy_moving_page_checked` and the end of `page_placed_with_copy` (e.g. `reopen` or
/// an unprotected source on `unmap_away` / `map_pages`).
unsafe fn verify_after_place(kind: &str, page: usize, from: usize, to: usize, arrived: Option<u64>) {
    let Some(to_hash) = arrived else { return };
    if !page_move_hash_enabled() {
        return;
    }
    let from_now = hash_phys_page(from);
    if from_now != to_hash {
        let to_now = hash_phys_page(to);
        if from_now != to_now {
            note_move_hash_mismatch(kind, page, from, to, from_now, to_now, from_now);
        }
    }
}

/// `old`, which a page is about to leave for another of its addresses, may only be read from now
/// on. The title still has the page there, so a thread of its may store to it at any time; one
/// after the copy went with `old` when that was decommitted, at the end of the call at the latest.
/// Now it faults, waits for the call (`lazy`'s handler, `bring_back`) and is done where the page
/// is. The next commit of `old` lets it be written again. Memory that stays committed is left.
/// A store of UCL's own (GPU data that lands) cannot wait there, it may hold a lock the call needs:
/// `reopen`. Where a tile shows the page the copy is made again (`page_placed_with_copy`); behind
/// the last copy such a store is lost as before, which `reopen` counts.
unsafe fn close_old(old: usize) {
    if crate::gpu::uma::get().is_some_and(|u| u.is_committed(old)) {
        return;
    }
    // (a store there needs the handler, which else comes with the first lazy page)
    lazy::install();
    let mut was = 0;
    mem::VirtualProtect(old as *const c_void, PHYS_PAGE, mem::PAGE_READONLY, &mut was);
}

/// UCL's own store faulted at `at`: true if a page was leaving there, which may be written again
/// now. Takes no lock but the map's own.
pub(super) unsafe fn reopen(at: usize) -> bool {
    let page = at & !(PHYS_PAGE - 1);
    let mut was = 0;
    if title_pages::given_up_in(page, page + 1).is_empty()
        || mem::VirtualProtect(page as *const c_void, PHYS_PAGE, mem::PAGE_READWRITE, &mut was) == 0
    {
        return false;
    }
    static REOPENED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = REOPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_warn!("kernelx: a store of UCL's own came while a page was leaving that address ({at:#x}); {n} so far");
    }
    true
}

/// UCL keeps physical page `page`'s bytes at `at` now (0: nowhere; `home`: its home): the
/// GPU-view pages that show it follow (`mirrors::page_at`). `whole`: its 64 KiB were copied
/// there, a known write at the new address – a CPU write made just before the move went with the
/// page and has no other report. Call it with AWAY held, once the bytes are in place and before
/// the memory the page left can go.
pub(super) unsafe fn page_placed(page: usize, at: usize, home: bool, whole: bool) {
    page_placed_inner(page, at, home, whole, false, || {});
}

/// Variant of `page_placed` for moving-page copies (`unmap_away`, `move_away`, `map_pages`):
/// always performs an initial warm copy of the 64 KiB bytes without holding `STATE` so source and
/// destination page faults and first touches happen outside the lock. When `SOURCES` does not show
/// `from` (and no first link occurs while copying), publishes `mirrors::page_at` with `SOURCES`
/// held (`SOURCES -> PAGES`), avoiding `STATE` contention on unlinked streaming pages. Whenever
/// `SOURCES` shows `from` at either check (or a first link raced with the copy), takes `STATE`
/// once via `sparse::copy_and_move` and runs the authoritative `copy`, `mirrors::page_at`, and
/// `sparse::State::retarget` together inside that hold.
unsafe fn page_placed_with_copy(page: usize, at: usize, home: bool, whole: bool, copy: impl FnMut()) {
    page_placed_inner(page, at, home, whole, true, copy);
}

unsafe fn page_placed_inner(
    page: usize,
    at: usize,
    home: bool,
    whole: bool,
    has_copy: bool,
    mut copy: impl FnMut(),
) {
    if !mirrors::any_mapped() {
        if has_copy {
            copy();
        }
        return;
    }
    let tile = at != 0 && (home || freeing_is_seen(at));
    let Some(peek) = mirrors::peek_page_at(page, at, tile) else {
        if has_copy {
            copy();
        }
        return;
    };
    let (peek_from, peek_follow, _) = classify_moving(&peek, tile);
    #[cfg(test)]
    let mut placed_from = 0usize;
    #[cfg(test)]
    let mut placed_follow = Vec::new();
    let mut relink = Vec::new();
    let mut published = true;

    let mut publish = || -> (usize, Vec<usize>) {
        let Some(moving) = mirrors::page_at(page, at, tile) else {
            published = false;
            return (0, Vec::new());
        };
        let (f, fl, rl) = classify_moving(&moving, tile);
        #[cfg(test)]
        {
            placed_from = f;
            placed_follow = fl.clone();
        }
        relink = rl;
        (f, fl)
    };

    if !peek_follow.is_empty() && peek_from != 0 {
        if !has_copy {
            if crate::hle::d3d12x::sparse::publish_if_unshown(peek_from, None, &mut publish).is_none() {
                crate::hle::d3d12x::sparse::copy_and_move(at, whole, &mut publish);
            }
        } else {
            let (shown1, gen1) = crate::hle::d3d12x::sparse::sources_shows_with_gen(peek_from);
            // Warm copy without `STATE` even when `from` is already shown so source/destination
            // page faults and first touches happen outside the lock. May be torn by a concurrent
            // landing; when shown or raced, the authoritative copy under `STATE` below is the one
            // that counts.
            copy();
            if shown1 || crate::hle::d3d12x::sparse::publish_if_unshown(peek_from, Some(gen1), &mut publish).is_none() {
                crate::hle::d3d12x::sparse::copy_and_move(at, whole, || {
                    copy();
                    publish()
                });
            }
        }
    } else {
        if has_copy {
            copy();
        }
        let _ = publish();
    }

    if !published {
        return;
    }
    #[cfg(test)]
    tests::PLACED.with(|s| s.borrow_mut().push((page, placed_from, at, placed_follow, relink.clone())));
    if !relink.is_empty() {
        crate::hle::d3d12x::sparse::remapped(&relink);
        crate::hle::d3d12x::vram::note_physical_remap_pages(&relink);
    }
    if whole {
        crate::hle::d3d12x::title_textures::note_known_write(at, PHYS_PAGE);
    }
}

/// Homes `move_home_away` collects before it gives them back (`give_back_homes`).
const GIVE_BACK_PAGES: usize = 4096;

#[cfg(test)]
thread_local! {
    pub(super) static GIVE_BACK_PAGES_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn give_back_pages(away: &Away) -> usize {
    #[cfg(test)]
    if let Some(n) = GIVE_BACK_PAGES_OVERRIDE.with(|v| v.get()) {
        return n;
    }
    if away.reclaim.home_drains.tight { TIGHT_GIVE_BACK_PAGES } else { GIVE_BACK_PAGES }
}

/// Pages `map_pages` mapped in a sparse window, told to `sparse::committed` once per run of
/// neighbouring pages instead of once a page. Kept for unit-test coverage alongside the hoisted
/// `DeferredSparseOps` batcher.
#[cfg(test)]
pub(super) struct SparseRun {
    start: usize,
    end: usize,
    commit: unsafe fn(usize, usize),
}

#[cfg(test)]
impl SparseRun {
    pub(super) fn new(commit: unsafe fn(usize, usize)) -> Self {
        SparseRun { start: 0, end: 0, commit }
    }

    /// The page at `at` was mapped in a sparse window.
    pub(super) unsafe fn add(&mut self, at: usize) {
        if self.start == self.end || at != self.end {
            self.flush();
            self.start = at;
        }
        self.end = at + PHYS_PAGE;
    }

    /// Whether the page at `a` waits in the run.
    pub(super) fn holds(&self, a: usize) -> bool {
        (self.start..self.end).contains(&a)
    }

    /// The run's pages are committed now (before anything decommits one of them).
    pub(super) unsafe fn flush(&mut self) {
        if self.end > self.start {
            (self.commit)(self.start, self.end - self.start);
        }
        (self.start, self.end) = (0, 0);
    }
}

/// Sort, deduplicate, and coalesce 64 KiB sparse page base addresses into minimal contiguous
/// `(start, len)` runs for batched `sparse::committed(start, len)` calls.
fn coalesce_sparse_commit_pages(pages: &[usize]) -> Vec<(usize, usize)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<usize> = pages.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let start = sorted[i];
        let mut end = start.saturating_add(PHYS_PAGE);
        i += 1;
        while i < sorted.len() && sorted[i] == end {
            end = end.saturating_add(PHYS_PAGE);
            i += 1;
        }
        runs.push((start, end - start));
    }
    runs
}

struct DeferredSparseEntry {
    op: crate::hle::d3d12x::sparse::DeferredSparseOp,
    dirty_after_commit: bool,
    force_dirty_if_aliased: bool,
}

/// Batched sparse-window alias and commit operations accumulated across an entire
/// `MapTitlePhysicalPages` / `XMemMapPhysicalPagesScatter` call while holding `AWAY`, then flushed
/// strictly BEFORE dropping `TitlePages::changing` while still holding `AWAY` (`AWAY -> STATE`)
/// in arrival order under one `STATE` lock acquisition. Non-aliased destination pages are coalesced
/// into minimal `sparse::committed` runs while any pending commit over a `parked`/`kept` tile
/// flushes before a subsequent alias so stale `phys_home_tile` entries are cleared in causal order.
/// Flushing before `drop(changing)` guarantees lock-free `title_pages` / `phys_pages` readers never
/// observe a newly published home key while `sparse::State` still lacks the aliased/committed
/// binding, and runs strictly before deferred decommits detach old VAs outside `AWAY`. Any
/// intra-call hazard (reusing, unmapping, detaching, or mid-call give-back of a pending VA) flushes
/// immediately to preserve exact chronological ordering.
#[derive(Default)]
struct DeferredSparseOps {
    entries: Vec<DeferredSparseEntry>,
    touched: std::collections::HashSet<usize>,
    min_va: usize,
    max_end: usize,
}

impl DeferredSparseOps {
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn note_va(&mut self, va: usize) {
        let end = va.saturating_add(PHYS_PAGE);
        if self.max_end == 0 {
            self.min_va = va;
            self.max_end = end;
        } else {
            self.min_va = self.min_va.min(va);
            self.max_end = self.max_end.max(end);
        }
        self.touched.insert(va);
    }

    #[inline]
    fn push_commit(&mut self, at: usize, dirty_after_commit: bool) {
        self.entries.push(DeferredSparseEntry {
            op: crate::hle::d3d12x::sparse::DeferredSparseOp::Commit(at),
            dirty_after_commit,
            force_dirty_if_aliased: false,
        });
        self.note_va(at);
    }

    #[inline]
    fn push_alias(
        &mut self,
        old: Option<usize>,
        home: usize,
        at: usize,
        dirty_after_commit: bool,
        force_dirty_if_aliased: bool,
    ) {
        debug_assert!(
            !self.touches(at),
            "DeferredSparseOps::push_alias: caller must flush before reusing pending destination {at:#x}"
        );
        debug_assert!(
            old.is_none_or(|o| !self.touches(o)),
            "DeferredSparseOps::push_alias: caller must flush before aliasing pending source {old:#x?}"
        );
        if old.is_none() && home == 0 {
            self.push_commit(at, dirty_after_commit);
            return;
        }
        self.entries.push(DeferredSparseEntry {
            op: crate::hle::d3d12x::sparse::DeferredSparseOp::Alias { old, home, at },
            dirty_after_commit,
            force_dirty_if_aliased,
        });
        self.note_va(at);
        if let Some(o) = old {
            self.note_va(o);
        }
        if home != 0 {
            self.note_va(home);
        }
    }

    #[inline]
    fn touches(&self, va: usize) -> bool {
        self.max_end != 0 && va >= self.min_va && va < self.max_end && self.touched.contains(&va)
    }

    fn touches_range(&self, start: usize, end: usize) -> bool {
        if self.max_end == 0 || end <= self.min_va || start >= self.max_end {
            return false;
        }
        let mut a = start & !(PHYS_PAGE - 1);
        while a < end {
            if self.touched.contains(&a) {
                return true;
            }
            match a.checked_add(PHYS_PAGE) {
                Some(next) => a = next,
                None => break,
            }
        }
        false
    }

    /// Execute batched commits and aliases in arrival order under one `sparse::STATE` lock hold,
    /// then re-dirty committed CPU-copied/cold pages strictly after `sparse::apply_deferred_ops`
    /// so a concurrent write-watch reset between copy and commit can never hide CPU bytes from
    /// the GPU.
    unsafe fn flush(&mut self) {
        if self.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            DEFERRED_SPARSE_FLUSHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            DEFERRED_SPARSE_MAX_BATCH.fetch_max(self.entries.len(), std::sync::atomic::Ordering::Relaxed);
        }
        let entries = std::mem::take(&mut self.entries);
        self.touched.clear();
        self.min_va = 0;
        self.max_end = 0;
        let ops: Vec<crate::hle::d3d12x::sparse::DeferredSparseOp> = entries.iter().map(|e| e.op).collect();
        let mut post_dirty: Vec<usize> = Vec::new();
        for e in &entries {
            if matches!(e.op, crate::hle::d3d12x::sparse::DeferredSparseOp::Commit(_)) && e.dirty_after_commit {
                if let crate::hle::d3d12x::sparse::DeferredSparseOp::Commit(at) = e.op {
                    post_dirty.push(at);
                }
            }
        }
        crate::hle::d3d12x::sparse::apply_deferred_ops(&ops, |idx, aliased| {
            let e = &entries[idx];
            if let crate::hle::d3d12x::sparse::DeferredSparseOp::Alias { at, .. } = e.op {
                if (aliased && e.force_dirty_if_aliased) || (!aliased && e.dirty_after_commit) {
                    post_dirty.push(at);
                }
            }
        });
        if !post_dirty.is_empty() {
            for (start, len) in coalesce_sparse_commit_pages(&post_dirty) {
                touch_pages_dirty(start, len);
            }
        }
    }
}

/// A page's data went from `home` to another address: a home in a sparse window is
/// decommitted at the end of the call or at the home limit (`give_back_homes`; its GPU tiles go too: the GPU does
/// not see the page while it is away). True if homes were given back now.
unsafe fn move_home_away(away: &mut Away, home: usize) -> bool {
    if lazy_home(home) {
        away.gone.insert(home);
        // (256 MiB or 8 MiB at a time: a call that maps gigabytes would otherwise hold them twice until
        // it ends)
        if away.gone.len() >= give_back_pages(away) {
            give_back_homes(away);
            return true;
        }
    }
    false
}

/// Before a page takes ownership of `at` while `at` is still waiting in `away.gone`, or when a
/// foreign page (`owner_home != at`) takes over a sparse address that still holds its own home
/// page's retained GPU tile, flush any pending `deferred_sparse`, clear the tracking entries, and
/// detach only the previous owner's GPU tile mapping (leaving CPU commit intact and preserving
/// the previous page's `home -> tile` index by passing no home argument).
unsafe fn detach_reused_home(
    away: &mut Away,
    at: usize,
    owner_home: usize,
    deferred_sparse: Option<&mut DeferredSparseOps>,
) {
    let in_gone = away.gone.contains(&at);
    let foreign_own_home = owner_home != at && away.has_own_home_tile(at);
    if in_gone || foreign_own_home {
        if let Some(ops) = deferred_sparse {
            ops.flush();
        }
        away.gone.remove(&at);
        away.remove_own_home_tiles(at, at + PHYS_PAGE);
        if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) {
            crate::hle::d3d12x::sparse::decommitted(at, PHYS_PAGE);
        }
    }
}

#[inline]
fn is_bad_commit_request(err: u32) -> bool {
    matches!(err, fnd::ERROR_INVALID_ADDRESS | fnd::ERROR_INVALID_PARAMETER)
}

/// Commit wrapper for UCL's CPU-copy allocations outside `AWAY`: try once, return immediately on
/// bad-request errors (`ERROR_INVALID_ADDRESS` / `ERROR_INVALID_PARAMETER`), otherwise loop view
/// reclamation up to `reclaim_error_limit()` (excluding pre-`STATE` wait, capped at 400 ms wall
/// time), perform one final commit attempt, and restore the error code of the last real commit
/// attempt on failure.
pub(super) unsafe fn commit_cpu_alloc(addr: *const c_void, len: usize, alloc_type: u32, protect: u32) -> *mut c_void {
    let q = lazy::try_commit_raw_ex(addr, len, alloc_type, protect);
    if !q.is_null() || alloc_type & mem::MEM_COMMIT == 0 {
        return q;
    }
    let mut last_err = fnd::GetLastError();
    if is_bad_commit_request(last_err) {
        return std::ptr::null_mut();
    }
    let mut loop_lim = lazy::ErrorReclaimLoop::start(lazy::reclaim_error_limit());
    while let Some((rem, wall_rem)) = loop_lim.remaining() {
        let (helped, state_wait) = lazy::reclaim_views_for_commit_timed(rem, wall_rem);
        loop_lim.credit_state_wait(state_wait);
        if !helped {
            break;
        }
        let q = lazy::try_commit_raw_ex(addr, len, alloc_type, protect);
        if !q.is_null() {
            return q;
        }
        last_err = fnd::GetLastError();
        if is_bad_commit_request(last_err) {
            return std::ptr::null_mut();
        }
    }
    let q = lazy::try_commit_raw_ex(addr, len, alloc_type, protect);
    if !q.is_null() {
        return q;
    }
    let final_err = fnd::GetLastError();
    fnd::SetLastError(if final_err != 0 { final_err } else { last_err });
    std::ptr::null_mut()
}

/// Commit `len` bytes of read/write CPU memory at `start` (callers outside `AWAY`, e.g. sparse
/// window allocations): try once, then retry after the view-reclaim hook on failure.
pub(crate) unsafe fn commit_cpu_copy(start: usize, len: usize) -> bool {
    !commit_cpu_alloc(start as *const c_void, len, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null()
}

/// Adjacent sparse windows can have distinct OS reservations. Never merge
/// a sparse window with plain addresses on its other side either.
#[inline]
fn follows_in_home_window(end: usize, next: usize) -> bool {
    end == next && end % crate::gpu::uma::WINDOW != 0
}

/// Old homes sorted by address may span adjacent, separately reserved physical
/// blocks. Keep a single OS call in the common case. On rejection, retry each
/// complete title page once and credit only successful calls. These counts
/// describe accepted decommits, not resident bytes or page-file savings.
#[inline]
fn return_home_pages(start: usize, len: usize, mut release: impl FnMut(usize, usize) -> bool) -> usize {
    debug_assert!(len > 0 && len % PHYS_PAGE == 0);
    if release(start, len) {
        return len / PHYS_PAGE;
    }
    if len == PHYS_PAGE {
        return 0;
    }
    (0..len / PHYS_PAGE)
        .filter(|&i| release(start + i * PHYS_PAGE, PHYS_PAGE))
        .count()
}

#[cfg(test)]
mod home_return_tests {
    use super::{follows_in_home_window, return_home_pages, PHYS_PAGE as P};

    #[test]
    fn adjacent_windows_do_not_share_a_release() {
        let w = crate::gpu::uma::WINDOW;
        assert!(follows_in_home_window(w - P, w - P));
        assert!(!follows_in_home_window(w, w));
        assert!(!follows_in_home_window(w + P, w + 2 * P));
    }

    #[test]
    fn fast_path_uses_one_call() {
        let mut calls = Vec::new();
        let released = return_home_pages(P, 4 * P, |a, n| {
            calls.push((a, n));
            true
        });
        assert_eq!(released, 4);
        assert_eq!(calls, [(P, 4 * P)]);
    }

    #[test]
    fn rejected_range_is_returned_page_by_page() {
        let mut calls = Vec::new();
        let pages = return_home_pages(2 * P, 3 * P, |a, n| {
            calls.push((a, n));
            n == P
        });
        assert_eq!(pages, 3);
        assert_eq!(calls, [(2 * P, 3 * P), (2 * P, P), (3 * P, P), (4 * P, P)]);
    }

    #[test]
    fn a_failed_page_is_never_credited_or_retried_alone() {
        let mut calls = 0;
        let released = return_home_pages(P, P, |_, _| {
            calls += 1;
            false
        });
        assert_eq!(released, 0);
        assert_eq!(calls, 1);
        assert_eq!(return_home_pages(P, 3 * P, |a, n| n == P && a != 2 * P), 2);
        assert_eq!(return_home_pages(P, 3 * P, |_, _| false), 0);
    }
}

#[cfg(all(test, feature = "t-core-host", target_os = "windows"))]
#[test]
fn home_return_across_real_reservations() {
    // Restrict all VM operations to pages owned by this test. Never assume
    // addresses are still available after releasing the probe reservation.
    const P: usize = PHYS_PAGE;
    unsafe {
        let p = (0..8)
            .find_map(|_| {
                let probe = mem::VirtualAlloc(std::ptr::null(), 3 * P, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                assert!(!probe.is_null());
                let base = probe as usize;
                assert_ne!(mem::VirtualFree(probe, 0, mem::MEM_RELEASE), 0);
                let mut owned = Vec::new();
                for (a, n) in [(base, 2 * P), (base + 2 * P, P)] {
                    let ptr = mem::VirtualAlloc(a as *const c_void, n, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
                    if !ptr.is_null() {
                        owned.push(ptr);
                    }
                    if ptr as usize != a {
                        for v in owned {
                            assert_ne!(mem::VirtualFree(v, 0, mem::MEM_RELEASE), 0);
                        }
                        return None;
                    }
                }
                Some(base)
            })
            .expect("two consecutive reservations");
        for i in 0..3 {
            std::ptr::write_bytes((p + i * P) as *mut u8, 0x31 + i as u8, P);
            assert!(committed_page(p + i * P));
        }
        let count = finish_give_back_runs(&[(p, p + 3 * P)]);
        let left = (0..3).filter(|i| committed_page(p + i * P)).count();
        for a in [p, p + 2 * P] {
            assert_ne!(mem::VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE), 0);
        }
        assert_eq!((count, left), (3, 0));
    }
}

/// Collect contiguous old homes from `away.gone` into `(start, end)` runs, keeping out any
/// address in `away.at`, `away.ready`, `keep_out`, or `keep_range` (preserving them in
/// `away.gone`), and clear `away.own_home_tiles` for the collected runs while `AWAY` is held.
unsafe fn take_give_back_runs_except(
    away: &mut Away,
    keep_out: &[usize],
    keep_range: Option<&std::ops::Range<usize>>,
) -> Vec<(usize, usize)> {
    if away.gone.is_empty() {
        return Vec::new();
    }
    let mut homes: Vec<usize> = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
    for h in away.gone.drain() {
        // `away.ready` and `away.gone` are structurally disjoint today (`commit_homes_ahead` only
        // adds homes of non-lazy pages in `away.at` that are not in `away.gone`, while
        // `move_home_away` only runs for pages not in `away.page` or lazy, and `unmap_away` removes
        // `h` from `away.ready` before `p` leaves `away.page`); keep the `away.ready` check as a
        // defensive guard against future multi-phase callers.
        if away.at.contains_key(&h) || away.ready.contains(&h) {
            continue;
        }
        if keep_out.contains(&h) || keep_range.is_some_and(|r| r.contains(&h)) {
            kept.push(h);
        } else {
            homes.push(h);
        }
    }
    away.gone.extend(kept);
    if homes.is_empty() {
        return Vec::new();
    }
    homes.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < homes.len() {
        let start = homes[i];
        let mut end = start + PHYS_PAGE;
        i += 1;
        while i < homes.len() && follows_in_home_window(end, homes[i]) {
            end += PHYS_PAGE;
            i += 1;
        }
        away.remove_own_home_tiles(start, end);
        runs.push((start, end));
    }
    runs
}

#[derive(Default)]
pub(super) struct DeferredDecommits {
    sparse: Vec<(usize, usize, Option<usize>)>,
    os_decommit: Vec<(usize, usize)>,
}

impl DeferredDecommits {
    #[inline]
    pub(super) fn push_sparse(&mut self, addr: usize, len: usize, home: Option<usize>) {
        self.sparse.push((addr, len, home));
    }

    #[inline]
    fn push_os(&mut self, addr: usize, len: usize) {
        self.os_decommit.push((addr, len));
    }

    pub(super) fn extend_pending_ranges(&self, out: &mut Vec<(usize, usize)>) {
        for &(a, n, home) in &self.sparse {
            if n > 0 {
                out.push((a, a.saturating_add(n)));
                if let Some(h) = home.filter(|&h| h != 0) {
                    out.push((h, h.saturating_add(PHYS_PAGE)));
                }
            }
        }
        for &(a, n) in &self.os_decommit {
            if n > 0 {
                out.push((a, a.saturating_add(n)));
            }
        }
    }
}

pub(super) fn coalesce_sorted_ranges(ranges: &mut Vec<(usize, usize)>) {
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    for i in 0..ranges.len() {
        let (s, e) = ranges[i];
        if s >= e {
            continue;
        }
        if write > 0 && s <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(e);
        } else {
            ranges[write] = (s, e);
            write += 1;
        }
    }
    ranges.truncate(write);
}

/// Sort and coalesce adjacent or overlapping `(addr, len)` OS decommit ranges (dropping zero-len
/// entries) into minimal sorted disjoint `(start, len)` runs so contiguous unmaps/moves issue one
/// `source_going` + `VirtualFree(MEM_DECOMMIT)` per run instead of one per 64 KiB page.
fn coalesce_os_decommit_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(addr, len)| {
            let end = addr.saturating_add(len);
            (end > addr).then_some((addr, end))
        })
        .collect();
    coalesce_sorted_ranges(&mut intervals);
    intervals.into_iter().map(|(s, e)| (s, e - s)).collect()
}

/// Decommit prepared old-home `(start, end)` runs AND any deferred unmap/sparse decommits in
/// sparse/OS memory, batching all sparse notifications into one `sparse::STATE` acquisition and
/// coalescing contiguous `defer.os_decommit` ranges into minimal `VirtualFree(MEM_DECOMMIT)` runs.
/// Returns the number of 64 KiB homes accepted by the OS. Safe to run either under `AWAY`
/// (mid-call `give_back_homes_except`) or outside `AWAY` guarded by `PendingDecommitGuard`.
unsafe fn finish_give_back_and_deferred(runs: &[(usize, usize)], defer: &DeferredDecommits) -> usize {
    let uma = crate::gpu::uma::get();
    let mut sparse_runs: Vec<(usize, usize, Option<usize>)> =
        Vec::with_capacity(runs.len() + defer.sparse.len());
    for &(start, end) in runs {
        if end > start && uma.is_some_and(|u| u.is_sparse(start)) {
            sparse_runs.push((start, end - start, None));
        }
    }
    for &(addr, len, home) in &defer.sparse {
        if len > 0 && uma.is_some_and(|u| u.is_sparse(addr)) {
            sparse_runs.push((addr, len, home));
        }
    }
    if !sparse_runs.is_empty() {
        crate::hle::d3d12x::sparse::decommitted_ranges_with_homes(&sparse_runs);
    }
    let mut decommitted = 0usize;
    for &(start, end) in runs {
        // (a tile may show a page kept at its home: `source_part`)
        let all_lazy = lazy::unmark_sparse_if_all(start, end - start);
        if !all_lazy {
            let pages = return_home_pages(start, end - start, |a, n| {
                source_going(a, n, false, || mem::VirtualFree(a as *mut c_void, n, mem::MEM_DECOMMIT)) != 0
            });
            lazy::unmark_sparse(start, end - start);
            decommitted += pages;
            #[cfg(test)]
            tests::HOMES_GIVEN_BACK.with(|c| c.set(c.get() + pages));
        }
    }
    match defer.os_decommit.as_slice() {
        [] => {}
        &[(addr, len)] => {
            if len > 0 {
                source_going(addr, len, false, || {
                    mem::VirtualFree(addr as *mut c_void, len, mem::MEM_DECOMMIT)
                });
            }
        }
        entries => {
            let coalesced = coalesce_os_decommit_ranges(entries);
            let any_pairs = mirrors::any_pairs();
            for (start, len) in coalesced {
                let run_end = start + len;
                // Coalesced `VirtualFree(MEM_DECOMMIT)` fails atomically if a merged run crosses
                // two adjacent OS `VirtualAlloc` reservations, and `mirrors::cpu_view_part` only
                // matches paired views starting at `start`. Fall back to per-entry decommit only
                // when crossing a paired-view boundary or when Windows rejects the merged run.
                let single_ok = if len == PHYS_PAGE
                    || !any_pairs
                    || mirrors::cpu_view_part(start, len) == Some((start, len))
                    || !mirrors::blocks_scoped_barrier(start, len)
                {
                    source_going(start, len, false, || {
                        mem::VirtualFree(start as *mut c_void, len, mem::MEM_DECOMMIT)
                    }) != 0
                } else {
                    false
                };
                if !single_ok && len > PHYS_PAGE {
                    for &(orig_addr, orig_len) in entries {
                        if orig_len > 0 {
                            let orig_end = orig_addr.saturating_add(orig_len);
                            if orig_addr >= start && orig_end <= run_end {
                                source_going(orig_addr, orig_len, false, || {
                                    mem::VirtualFree(orig_addr as *mut c_void, orig_len, mem::MEM_DECOMMIT)
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    if decommitted > 0 || !defer.os_decommit.is_empty() {
        note_residency_change();
    }
    decommitted
}

/// Decommit prepared old-home `(start, end)` runs in sparse/OS memory. Returns committed 64 KiB
/// home count decommitted.
unsafe fn finish_give_back_runs(runs: &[(usize, usize)]) -> usize {
    finish_give_back_and_deferred(runs, &DeferredDecommits::default())
}

/// Decommit collected old homes in `away.gone` in runs of neighbouring pages, keeping out any
/// address in `away.at`, `away.ready`, `keep_out`, or `keep_range`. Excluded addresses that are
/// not in `away.at` or `away.ready` remain in `away.gone` for the end-of-call give-back. Never
/// drains `away.ready`. Returns the number of committed 64 KiB homes decommitted.
unsafe fn give_back_homes_except(
    away: &mut Away,
    keep_out: &[usize],
    keep_range: Option<&std::ops::Range<usize>>,
) -> usize {
    let runs = take_give_back_runs_except(away, keep_out, keep_range);
    let returned = finish_give_back_runs(&runs);
    away.reclaim.home_drains.add(returned);
    returned
}

/// The homes `move_home_away` collected, decommitted in runs of neighbouring pages.
unsafe fn give_back_homes(away: &mut Away) {
    let _ = give_back_homes_except(away, &[], None);
}

/// Commit wrapper for callers holding `AWAY`:
/// 1. Try once.
/// 2. On failure, give back `away.gone` (without draining `away.ready`, excluding `keep_out` and
///    `keep_range`) and try again.
/// 3. On failure, loop view reclamation up to `min(page_limit, remaining call budget)`, retrying
///    after each pass that freed memory.
/// Returns `Ok(gave_back)` when the commit succeeded (`gave_back` indicates whether step 2
/// decommitted homes so callers can invalidate cached `StateRun`s), or `Err(())` for the caller's
/// fallback.
unsafe fn commit_cpu_with_away(
    away: &mut Away,
    start: usize,
    len: usize,
    keep_out: &[usize],
    keep_range: Option<&std::ops::Range<usize>>,
    limit: std::time::Duration,
    deferred_sparse: Option<&mut DeferredSparseOps>,
) -> Result<bool, ()> {
    if lazy::try_commit_raw(start, len) {
        return Ok(false);
    }
    if is_bad_commit_request(fnd::GetLastError()) {
        return Err(());
    }
    if let Some(ops) = deferred_sparse {
        ops.flush();
    }
    let gave_back = give_back_homes_except(away, keep_out, keep_range) > 0;
    if gave_back && lazy::try_commit_raw(start, len) {
        return Ok(true);
    }
    let call_budget = away_call_budget();
    let mut loop_lim = lazy::ErrorReclaimLoop::start(limit);
    while let Some((page_rem, wall_rem)) = loop_lim.remaining() {
        let Some(call_rem) = call_budget.checked_sub(away.reclaim.spent).filter(|d| !d.is_zero()) else {
            break;
        };
        let (helped, state_wait) = away_reclaim_once_timed(away, page_rem.min(call_rem), wall_rem.min(call_rem));
        loop_lim.credit_state_wait(state_wait);
        if !helped {
            break;
        }
        if lazy::try_commit_raw(start, len) {
            return Ok(gave_back);
        }
    }
    if lazy::try_commit_raw(start, len) {
        Ok(gave_back)
    } else {
        Err(())
    }
}

/// The home of a page that is unmapped, committed again if `move_home_away` gave it back. Only CPU
/// memory: no sparse GPU tile is allocated until the title maps the page at `home`.
/// The only copy of the page's bytes goes there next: if it cannot be committed after giving back
/// `away.gone` and reclaiming within the outer call's budget, it spends UCL's ballast first, then
/// (if the call's budget was used up) runs its own 2 s view reclaim before ending the process so a
/// multi-page scatter neither holds `AWAY` forever nor aborts while memory can come back.
unsafe fn home_again(
    away: &mut Away,
    home: usize,
    at: usize,
    deferred_sparse: Option<&mut DeferredSparseOps>,
) {
    if lazy_home(home) && !committed_page(home) {
        if commit_cpu_with_away(away, home, PHYS_PAGE, &[home, at], None, lazy::reclaim_fatal_limit(), deferred_sparse).is_err() {
            let budget_exhausted = away.reclaim.spent >= away_call_budget();
            if let Err((failed_page, err)) = lazy::try_commit_with_ballast(home, PHYS_PAGE) {
                if budget_exhausted {
                    crate::xlog_info!(
                        "kernelx: home_again call reclaim budget exhausted ({} round(s), {:.1} ms) – running fallback reclaim",
                        away.reclaim.rounds,
                        away.reclaim.spent.as_secs_f64() * 1e3
                    );
                    let own_deadline = std::time::Instant::now() + lazy::reclaim_fatal_limit();
                    while let Some(rem) = own_deadline
                        .checked_duration_since(std::time::Instant::now())
                        .filter(|d| !d.is_zero())
                    {
                        if !away_reclaim_once(away, rem) {
                            break;
                        }
                        if lazy::try_commit_raw(home, PHYS_PAGE) {
                            lazy::unmark_sparse(home, PHYS_PAGE);
                            return;
                        }
                    }
                    if lazy::try_commit_raw(home, PHYS_PAGE) {
                        lazy::unmark_sparse(home, PHYS_PAGE);
                        return;
                    }
                }
                lazy::commit_failed(failed_page, PHYS_PAGE, err, "the home of a page that is unmapped");
            }
        }
        lazy::unmark_sparse(home, PHYS_PAGE);
    }
}

/// The pages of a scatter whose homes are committed ahead together: they and the memory the pages
/// leave are both committed while these are copied (64 MiB).
pub(super) const HOMES_AHEAD: usize = 1024;

/// The homes of the pages mapped at `ats`, which the caller unmaps next, committed in runs of
/// neighbouring pages (`Away::ready`) – `home_again` does it page by page, and committing only
/// CPU memory avoids allocating GPU sparse tiles for unmapped cold-storage pages (a retail game
/// unmaps thousands of streaming pages while loading, which otherwise consumed hundreds of MiB
/// of VRAM for unmapped backup homes). A home committed already (another page may be mapped at
/// that address, given up in this call), or that cannot be, is left to `home_again`.
pub(super) unsafe fn commit_homes_ahead(away: &mut Away, ats: impl Iterator<Item = usize>) {
    // home_again handles each required copy just in time, as for an unsuccessful speculative commit.
    if away.reclaim.home_drains.skip_home_batch() {
        return;
    }
    let mut homes: Vec<usize> = ats
        .filter_map(|at| away.at.get(&at).filter(|_| !lazy::is_marked(at)).and_then(|&p| page_home(p)))
        .filter(|&h| lazy_home(h) && !away.gone.contains(&h))
        .collect();
    homes.sort_unstable();
    homes.dedup();
    let mut i = 0;
    while i < homes.len() {
        let start = homes[i];
        let mut end = start + PHYS_PAGE;
        i += 1;
        while i < homes.len() && homes[i] == end {
            end += PHYS_PAGE;
            i += 1;
        }
        let mut a = start;
        while a < end {
            let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if mem::VirtualQuery(a as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 {
                break;
            }
            let to = (m.BaseAddress as usize + m.RegionSize).min(end);
            // (whole pages: a state that changes inside one is `home_again`'s)
            let (first, last) = (a.next_multiple_of(PHYS_PAGE), to & !(PHYS_PAGE - 1));
            if m.State == mem::MEM_RESERVE
                && first < last
                && lazy::try_commit_raw(first, last - first)
            {
                lazy::unmark_sparse(first, last - first);
                #[cfg(test)]
                tests::HOME_RUNS.with(|c| c.set(c.get() + 1));
                away.ready.extend((first..last).step_by(PHYS_PAGE));
            }
            a = to;
        }
    }
}

/// Touch each 4 KiB page of `[base, base + len)` so write-watch marks previously cold committed
/// storage dirty for the next sparse GPU upload.
unsafe fn touch_pages_dirty(base: usize, len: usize) {
    for off in (0..len).step_by(4096) {
        let ptr = (base + off) as *mut u8;
        let byte = std::ptr::read_volatile(ptr);
        std::ptr::write_volatile(ptr, byte);
    }
}

/// Retry an invalid single VirtualAlloc only for two adjacent plain home
/// reservations. The caller has resolved every home, holds AWAY, and has not
/// published the new mapping. Keep the whole copy-back interval protected.
unsafe fn commit_two_plain_homes(
    away: &mut Away,
    u: &crate::gpu::uma::Uma,
    range: &std::ops::Range<usize>,
    ops: &mut DeferredSparseOps,
) -> bool {
    let (a, end) = (range.start, range.end);
    let (base, size) = u.span();
    if end <= a || (a < base.saturating_add(size) && end > base)
        || mirrors::blocks_scoped_barrier(a, end - a)
    {
        return false;
    }
    // Preflight both halves before changing either. Reject holes, guard
    // pages, mixed protection/state within a half, and a third reservation.
    unsafe fn part(p: usize) -> Option<(usize, usize, bool)> {
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if mem::VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0
            || m.Type != mem::MEM_PRIVATE
            || m.AllocationBase.is_null()
            || m.AllocationProtect != mem::PAGE_READWRITE
            || !(m.State == mem::MEM_RESERVE || (m.State == mem::MEM_COMMIT && m.Protect == mem::PAGE_READWRITE))
        {
            return None;
        }
        let next = (m.BaseAddress as usize).checked_add(m.RegionSize)?;
        Some((m.AllocationBase as usize, next, m.State == mem::MEM_RESERVE))
    }
    let Some((first, b, reserve_a)) = part(a) else { return false };
    if b <= a || b >= end || b % PHYS_PAGE != 0 {
        return false;
    }
    let Some((second, stop, reserve_b)) = part(b) else { return false };
    if first == second || second != b || stop < end || !(reserve_a || reserve_b) {
        return false;
    }
    let mut commit = |p, len| {
        commit_cpu_with_away(away, p, len, &[], Some(range), lazy::reclaim_error_limit(), Some(&mut *ops)).is_ok()
    };
    if reserve_a && !commit(a, b - a) {
        return false;
    }
    if reserve_b && !commit(b, end - b) {
        if reserve_a {
            // Only a freshly committed, unpublished prefix can be undone.
            // Never decommit an existing home or touch the old source.
            let err = fnd::GetLastError();
            if source_going(a, b - a, false, || mem::VirtualFree(a as *mut c_void, b - a, mem::MEM_DECOMMIT)) == 0 {
                crate::xlog_warn!("physical pages: plain home rollback failed ({} bytes, error {})", b - a, fnd::GetLastError());
            }
            fnd::SetLastError(err);
        }
        return false;
    }
    true
}

/// `n` pages from `home` committed and backed in sparse VRAM if `home` lies in a sparse window
/// (a sparse home is only reserved, or CPU-committed as cold unmapped storage, until mapped here).
/// When `aliases` supplies `(home_va, old_va)` pairs for pages moving back from pinned sparse
/// mappings, those tiles alias the existing pinned pool tile before `sparse::committed` fills the
/// rest of the range.
///
/// With `UCL_SPARSE_LAZY_CPU=1`, uncommitted sparse homes that do not need an immediate copy-back
/// from `copy_back_homes` stay reserved and are marked in `lazy::sparse` while VRAM tiles are
/// mapped immediately; already-committed cold-storage homes keep their bytes and are dirtied for
/// upload, and `copy_back_homes` are committed up front before any lazy mark or sparse mutation.
#[allow(clippy::too_many_arguments)]
unsafe fn commit_homes_with_aliases(
    away: &mut Away,
    home: usize,
    n: usize,
    aliases: &[(usize, Option<usize>)],
    copy_back_homes: &std::collections::HashSet<usize>,
    ops: &mut DeferredSparseOps,
    defer_sparse: bool,
) -> bool {
    let Some(u) = crate::gpu::uma::get() else { return false };
    if !lazy_home(home) {
        return true;
    }
    let len = n * PHYS_PAGE;
    let keep_range = home..home + len;
    if ops.touches_range(home, home + len)
        || aliases.iter().any(|&(h, old)| ops.touches(h) || old.is_some_and(|o| ops.touches(o)))
        || (!defer_sparse && !ops.is_empty())
    {
        ops.flush();
    }
    if u.is_sparse(home) && lazy::sparse_cpu_enabled() {
        let mut touch_dirty: Vec<usize> = Vec::new();
        let mut eager_homes: Vec<usize> = Vec::new();
        let mut lazy_homes: Vec<usize> = Vec::new();
        if n > 1 {
            let home_addrs: Vec<usize> = (0..n).map(|i| home + i * PHYS_PAGE).collect();
            let committed = query_committed_pages(&home_addrs);
            for (h, is_comm) in home_addrs.into_iter().zip(committed) {
                if is_comm {
                    touch_dirty.push(h);
                } else if copy_back_homes.contains(&h) {
                    eager_homes.push(h);
                } else {
                    lazy_homes.push(h);
                }
            }
        } else {
            let mut run = StateRun::default();
            for i in 0..n {
                let h = home + i * PHYS_PAGE;
                if committed_page_in(h, &mut run) {
                    touch_dirty.push(h);
                } else if copy_back_homes.contains(&h) {
                    eager_homes.push(h);
                } else {
                    lazy_homes.push(h);
                }
            }
        }
        // Commit required copy-back homes BEFORE mutating `lazy` or `sparse` state.
        for (run_start, run_len) in lazy::coalesce_page_runs(&eager_homes) {
            if commit_cpu_with_away(away, run_start, run_len, &[], Some(&keep_range), lazy::reclaim_error_limit(), Some(&mut *ops)).is_err() {
                crate::xlog_warn!("physical pages: {n} at sparse home {home:#x} failed copy-back commit at {run_start:#x}");
                return false;
            }
            lazy::unmark_sparse(run_start, run_len);
        }
        for (run_start, run_len) in lazy::coalesce_page_runs(&lazy_homes) {
            lazy::mark_sparse(run_start, run_len);
        }
        if defer_sparse && n == 1 {
            let is_comm = !touch_dirty.is_empty();
            let dirty = is_comm || !eager_homes.is_empty();
            if let Some(&(_, old_at)) = aliases.first() {
                ops.push_alias(old_at.filter(|&o| u.is_sparse(o)), home, home, dirty, is_comm);
            } else {
                ops.push_commit(home, dirty);
            }
        } else {
            crate::hle::d3d12x::sparse::alias_physical_tiles_and_commit(home, len, aliases);
            for h in touch_dirty {
                touch_pages_dirty(h, PHYS_PAGE);
            }
        }
        return true;
    }
    let already_committed = committed_range(home, len);
    if !already_committed
        && commit_cpu_with_away(away, home, len, &[], Some(&keep_range), lazy::reclaim_error_limit(), Some(&mut *ops)).is_err()
        && !(n > 1 && is_bad_commit_request(fnd::GetLastError()) && commit_two_plain_homes(away, u, &keep_range, ops))
    {
        crate::xlog_warn!("physical pages: {n} at their home {home:#x} could not be committed");
        return false;
    }
    lazy::unmark_sparse(home, len);
    if u.is_sparse(home) {
        if defer_sparse && n == 1 {
            if let Some(&(_, old_at)) = aliases.first() {
                ops.push_alias(old_at.filter(|&o| u.is_sparse(o)), home, home, true, true);
            } else {
                ops.push_commit(home, true);
            }
        } else {
            crate::hle::d3d12x::sparse::alias_physical_tiles_and_commit(home, len, aliases);
            // Pages previously CPU-committed as cold unmapped storage may hold non-zero bytes whose
            // write-watch dirty bits were already reset before sparse VRAM tiles were mapped; touch
            // each 4 KiB page so `sparse` uploads their existing bytes on the next submit.
            touch_pages_dirty(home, len);
        }
    }
    true
}

/// Whether all of `[a, a + len)` is committed: one VirtualQuery per run of pages in one state
/// (page by page each asked walked the rest of the run).
pub(super) fn committed_range(a: usize, len: usize) -> bool {
    if len > 0 && crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(a, len)) {
        return true;
    }
    let mut p = a;
    while p < a + len {
        let mut m: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { mem::VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) } == 0 || m.State != mem::MEM_COMMIT {
            return false;
        }
        p = m.BaseAddress as usize + m.RegionSize;
    }
    true
}

pub(super) fn committed_page(a: usize) -> bool {
    committed_page_in(a, &mut StateRun::default())
}

/// The run of pages around an address that one VirtualQuery found in one state. `map_pages`
/// asks about the pages of a range one after the other and nothing it does in between (a page
/// left lazy) changes that state: a run answers them without asking again (VirtualQuery walks
/// the run to its end, and under Wine 98,304 fresh pages took 13 s).
#[derive(Default)]
pub(super) struct StateRun {
    start: usize,
    end: usize,
    committed: bool,
}

#[inline]
fn committed_page_via_state_run(a: usize, run: &mut StateRun) -> bool {
    if (run.start..run.end).contains(&a) {
        return run.committed;
    }
    #[cfg(test)]
    VIRTUAL_QUERIES.with(|n| n.set(n.get() + 1));
    let mut m: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { mem::VirtualQuery(a as *const c_void, &mut m, std::mem::size_of_val(&m)) } == 0 {
        return false;
    }
    let start = m.BaseAddress as usize;
    *run = StateRun { start, end: start + m.RegionSize, committed: m.State == mem::MEM_COMMIT };
    run.committed
}

/// Batch commitment check over `addrs`: skips committed UMA windows, queries Windows working set
/// attributes in chunks of 2048 addresses per `K32QueryWorkingSetEx` syscall, and falls back to
/// `StateRun`-cached `VirtualQuery` only for non-resident / Wine entries.
pub(super) unsafe fn query_committed_pages(addrs: &[usize]) -> Vec<bool> {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    if addrs.is_empty() {
        return Vec::new();
    }
    if addrs.len() == 1 {
        return vec![committed_page(addrs[0])];
    }
    let mut out = vec![false; addrs.len()];
    let uma = crate::gpu::uma::get();
    let mut unresolved: Vec<usize> = Vec::new();
    for (i, &a) in addrs.iter().enumerate() {
        if a != 0 && uma.is_some_and(|u| u.in_committed_window(a, 1)) {
            out[i] = true;
        } else if a != 0 {
            unresolved.push(i);
        }
    }
    if unresolved.is_empty() {
        return out;
    }
    if !crate::util::under_wine() {
        const BATCH: usize = 2048;
        let proc = thr::GetCurrentProcess();
        let mut ws: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::with_capacity(BATCH.min(unresolved.len()));
        let mut run = StateRun::default();
        for chunk in unresolved.chunks(BATCH) {
            ws.clear();
            for &idx in chunk {
                ws.push(PSAPI_WORKING_SET_EX_INFORMATION {
                    VirtualAddress: addrs[idx] as *mut c_void,
                    ..std::mem::zeroed()
                });
            }
            let bytes = std::mem::size_of_val(&ws[..]) as u32;
            let ok = K32QueryWorkingSetEx(proc, ws.as_mut_ptr() as *mut c_void, bytes) != 0;
            for (j, &idx) in chunk.iter().enumerate() {
                if ok && ((ws[j].VirtualAttributes.Flags) & 1) != 0 {
                    out[idx] = true;
                } else {
                    out[idx] = committed_page_via_state_run(addrs[idx], &mut run);
                }
            }
        }
        return out;
    }
    let mut run = StateRun::default();
    for &idx in &unresolved {
        out[idx] = committed_page_via_state_run(addrs[idx], &mut run);
    }
    out
}

/// `committed_page`, remembering in `run` the state of the pages around `a`.
pub(super) fn committed_page_in(a: usize, run: &mut StateRun) -> bool {
    if (run.start..run.end).contains(&a) {
        return run.committed;
    }
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(a, 1)) {
        return true;
    }
    // A page in the working set is committed: asking for that is one entry, where VirtualQuery
    // walks the page table to the end of the committed range the page is in (gigabytes of
    // homes: 0.25 ms a page, and a scatter of pages from their homes grew with its square).
    // Not under Wine: without /proc/self/pagemap (the PS5) the answer is always no, after a wait
    // for the lock VirtualQuery then takes again.
    let mut ws = windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: a as *mut c_void, ..Default::default() };
    if !crate::util::under_wine()
        && unsafe { windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx(thr::GetCurrentProcess(), &mut ws as *mut _ as *mut c_void, std::mem::size_of_val(&ws) as u32) } != 0
        && unsafe { ws.VirtualAttributes.Flags } & 1 != 0
    {
        return true;
    }
    committed_page_via_state_run(a, run)
}

#[cfg(test)]
thread_local! {
    /// The VirtualQuery calls `committed_page_in` made on this thread.
    pub(super) static VIRTUAL_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Copy what is mapped at `at` back home and unmap it (Windows memory is decommitted); the homes
/// in `committed` the caller has committed. True if memory was committed or decommitted (a page
/// never used, or none mapped at `at`, leaves it as it was).
pub(super) unsafe fn unmap_away(away: &mut Away, at: usize, committed: &std::ops::Range<usize>) -> bool {
    unmap_away_with(away, at, committed, None, None, None)
}

unsafe fn unmap_away_with(
    away: &mut Away,
    at: usize,
    committed: &std::ops::Range<usize>,
    no_defer: Option<&std::collections::HashSet<usize>>,
    mut defer: Option<&mut DeferredDecommits>,
    mut deferred_sparse: Option<&mut DeferredSparseOps>,
) -> bool {
    if let Some(page) = away.at.remove(&at) {
        away.page.remove(&page);
        let home = page_home(page);
        // Never used where it was mapped at its own sparse home: move `sparse_phys` back to
        // `sparse` so the home keeps its lazy mark and sparse tile for later touches or remaps.
        if home == Some(at) && crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) && lazy::detach_sparse_phys(at) {
            away.gone.remove(&at);
            away.ready.remove(&at);
            page_log::note("page unmapped (never used at own sparse home)", at, 0, page);
            page_placed(page, at, true, false);
            return false;
        }
        let can_defer = defer.is_some() && no_defer.is_none_or(|s| !s.contains(&at));
        // never used where it was mapped: its home still holds the page (zeros)
        if lazy::unmark(at) {
            if home != Some(at) && !committed.contains(&at) && crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) {
                if can_defer {
                    defer.as_deref_mut().unwrap().push_sparse(at, PHYS_PAGE, home);
                } else {
                    if let Some(ops) = deferred_sparse.as_deref_mut() {
                        if ops.touches(at) {
                            ops.flush();
                        }
                    }
                    crate::hle::d3d12x::sparse::decommitted_with_home(at, PHYS_PAGE, home);
                }
            }
            page_log::note("page unmapped (never used there)", at, 0, page);
            page_placed(page, home.unwrap_or(0), true, false);
            return false;
        }
        // Mixed calls can record a page in `away.at` at its own home address; unmapping that entry
        // leaves the home's bytes in place without copying onto itself or decommitting the home.
        if home == Some(at) {
            away.gone.remove(&at);
            away.ready.remove(&at);
            page_log::note("page unmapped (already at home)", at, 0, page);
            page_placed(page, at, true, true);
            return false;
        }
        page_log::note("page unmapped (copied home)", at, 0, page);
        // (a home this call has not given back yet is still committed)
        let was_gone = home.is_some_and(|h| away.gone.remove(&h));
        if let Some(home) = home {
            if !was_gone && !committed.contains(&home) && !away.ready.remove(&home) {
                home_again(away, home, at, deferred_sparse.as_deref_mut());
            }
            let mut arrived_hash = None;
            page_placed_with_copy(page, home, true, true, || {
                arrived_hash = copy_moving_page_checked(at, home, Some(("unmap_away", page)));
            });
            verify_after_place("unmap_away_post", page, at, home, arrived_hash);
            #[cfg(test)]
            tests::HOME_COPIES.with(|c| c.set(c.get() + 1));
        } else {
            page_placed(page, 0, true, false);
        }
        // (an address among the homes the caller maps back is one of them: it stays)
        if !committed.contains(&at) {
            if can_defer {
                if !crate::gpu::uma::get().is_some_and(|u| u.is_committed(at)) {
                    let d = defer.as_deref_mut().unwrap();
                    if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) {
                        d.push_sparse(at, PHYS_PAGE, home);
                    }
                    d.push_os(at, PHYS_PAGE);
                }
            } else {
                if let Some(ops) = deferred_sparse.as_deref_mut() {
                    if ops.touches(at) {
                        ops.flush();
                    }
                }
                release_at_with_home(at, home);
            }
        }
        true
    } else {
        false
    }
}

/// The memory at `at`, which a page mapped away from home left, decommitted (UMA memory that is
/// committed as a whole stays). When `home` is provided, any pinned sparse pool tile at `at` is
/// indexed under `home` before decommitting so a subsequent remap from `home` reuses it.
unsafe fn release_at_with_home(at: usize, home: Option<usize>) {
    if crate::gpu::uma::get().is_some_and(|u| u.is_committed(at)) {
        return;
    }
    if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at)) {
        crate::hle::d3d12x::sparse::decommitted_with_home(at, PHYS_PAGE, home);
    }
    // (most pages are mapped in the CPU view of a pair: the tiles of its GPU view show them)
    source_going(at, PHYS_PAGE, false, || mem::VirtualFree(at as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT));
    note_residency_change();
}

/// A page mapped away from home (at `old`) that the title maps at `at`: what `old` holds copied
/// to `at`, and `old` given up – its home is not used. By way of its home a move was four
/// commits and decommits, each a tile mapping in a sparse window: a retail game moving pages one
/// at a time after its first movie spent 20 s in them and its watchdog ended it. False: the page
/// was never used at `old` (its home holds it, zeros) and is not mapped anywhere now.
#[cfg(test)]
pub(super) unsafe fn move_away(away: &mut Away, old: usize, at: usize, page: usize, in_uma: bool) -> Result<bool, ()> {
    move_away_with(away, old, at, page, in_uma, None, None, None)
}

#[allow(clippy::too_many_arguments)]
unsafe fn move_away_with(
    away: &mut Away,
    old: usize,
    at: usize,
    page: usize,
    in_uma: bool,
    move_old_blocked: Option<&std::collections::HashSet<usize>>,
    mut defer: Option<&mut DeferredDecommits>,
    mut deferred_sparse: Option<&mut DeferredSparseOps>,
) -> Result<bool, ()> {
    let can_defer_old = defer.is_some()
        && old != at
        && move_old_blocked.is_none_or(|blocked| !blocked.contains(&old));
    if lazy::unmark(old) {
        away.title.give_up(old, page);
        let home = page_home(page).unwrap_or(0);
        away.at.remove(&old);
        away.page.remove(&page);
        if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(old)) {
            let at_is_sparse = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at));
            if at_is_sparse
                && !in_uma
                && !committed_page(at)
                && lazy::sparse_cpu_enabled()
            {
                detach_reused_home(away, at, home, deferred_sparse.as_deref_mut());
                if crate::hle::d3d12x::sparse::alias_physical_tile(Some(old), home, at) {
                    lazy::mark_sparse_phys(at);
                    if home == at {
                        away.add_own_home_tiles(at, at + PHYS_PAGE);
                    }
                    if can_defer_old {
                        defer.as_deref_mut().unwrap().push_sparse(old, PHYS_PAGE, None);
                    } else {
                        crate::hle::d3d12x::sparse::decommitted_with_home(old, PHYS_PAGE, None);
                    }
                    page_placed(page, at, false, false);
                    away.at.insert(at, page);
                    away.page.insert(page, at);
                    page_log::note("page aliased lazily from sparse mapping (never used on CPU)", at, old, page);
                    return Ok(true);
                }
            }
            // Keep `decommitted_with_home(old, Some(home))` immediate when `at` is sparse so any
            // pinned tile at `old` is indexed under `home` before the fallthrough maps `page` at `at`.
            if can_defer_old && !at_is_sparse {
                defer.as_deref_mut().unwrap().push_sparse(old, PHYS_PAGE, (home != 0).then_some(home));
            } else {
                crate::hle::d3d12x::sparse::decommitted_with_home(old, PHYS_PAGE, (home != 0).then_some(home));
            }
        }
        page_log::note("page mapped elsewhere, was never used here", old, at, page);
        return Ok(false);
    }
    page_log::note("page moved here from its other mapping (that one is given up)", at, old, page);
    // (a destination that cannot be committed leaves the page where it was, mapped as before)
    if !in_uma {
        if !lazy::try_commit_raw(at, PHYS_PAGE) {
            return Err(());
        }
        lazy::unmark_sparse(at, PHYS_PAGE);
    }
    away.title.give_up(old, page);
    away.at.remove(&old);
    away.page.remove(&page);
    let home = page_home(page).unwrap_or(0);
    let in_sparse_at = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at));
    let in_sparse_old = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(old));
    let mut aliased = false;
    detach_reused_home(away, at, home, deferred_sparse.as_deref_mut());
    // (before its bytes come, as in `map_pages`; when deferred, `DeferredSparseOps::flush` runs
    // `alias_physical_tile` before `defer` decommits `old` and re-dirties `at` after `committed`)
    if in_sparse_at {
        let alias_old = in_sparse_old.then_some(old);
        if let Some(ops) = deferred_sparse.as_deref_mut() {
            if can_defer_old || alias_old.is_none() {
                ops.push_alias(alias_old, home, at, true, false);
            } else {
                // `old` must be released immediately below before a later step reuses `old`; run
                // the alias check now while `old` is still mapped in `sparse::State`, and batch
                // only the fallback `sparse::committed(at)` if aliasing did not match.
                aliased = crate::hle::d3d12x::sparse::alias_physical_tile(alias_old, home, at);
                if !aliased {
                    ops.push_commit(at, true);
                }
            }
        } else {
            aliased = crate::hle::d3d12x::sparse::alias_physical_tile(alias_old, home, at);
            if !aliased {
                crate::hle::d3d12x::sparse::committed(at, PHYS_PAGE);
            }
        }
        if home == at {
            away.add_own_home_tiles(at, at + PHYS_PAGE);
        }
    }
    close_old(old);
    let mut arrived_hash = None;
    page_placed_with_copy(page, at, false, true, || {
        arrived_hash = copy_moving_page_checked(old, at, Some(("move_away", page)));
    });
    coming_back::arrived(at);
    verify_after_place("move_away_post", page, old, at, arrived_hash);
    if can_defer_old {
        if !crate::gpu::uma::get().is_some_and(|u| u.is_committed(old)) {
            let d = defer.as_deref_mut().unwrap();
            if in_sparse_old {
                d.push_sparse(old, PHYS_PAGE, (!aliased && home != 0).then_some(home));
            }
            d.push_os(old, PHYS_PAGE);
        }
    } else {
        release_at_with_home(old, (!aliased && home != 0).then_some(home));
    }
    away.at.insert(at, page);
    away.page.insert(page, at);
    Ok(true)
}

/// `TitlePages::changing` for a call that maps or unmaps `(address, pages, first page)`: at
/// address 0 the pages go to their home.
fn changing_pages(away: &Away, calls: impl IntoIterator<Item = (usize, usize, usize)>) -> title_pages::Changing {
    away.title.changing(calls.into_iter().filter_map(|(va, n, first)| {
        let start = if va != 0 { va } else { page_home(first)? };
        Some((start & !(PHYS_PAGE - 1), start.saturating_add(n.saturating_mul(PHYS_PAGE))))
    }))
}

fn record_page_map_phase_split(map_ns: u64, give_back_ns: u64) {
    use std::sync::atomic::AtomicU64;
    static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let calls = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let total_map = STATS[1].fetch_add(map_ns, Ordering::Relaxed).saturating_add(map_ns);
    let total_give = STATS[2].fetch_add(give_back_ns, Ordering::Relaxed).saturating_add(give_back_ns);
    if calls >= 64 && calls.is_power_of_two() {
        crate::xlog_info!(
            "kernelx: page-map phase split ({calls} calls): map_pages {:.1} ms, give_back_homes {:.1} ms",
            total_map as f64 / 1e6,
            total_give as f64 / 1e6,
        );
    }
}

unsafe fn check_probe_against(active: &[(usize, usize)], probe: (usize, usize)) -> Option<(usize, usize)> {
    (probe.0 < probe.1 && active.iter().any(|&r| ranges_overlap(probe, r))).then_some(probe)
}

unsafe fn find_map_pending_conflict(
    away: Option<&Away>,
    va: *mut c_void,
    n: usize,
    arr: *mut usize,
) -> Option<(usize, usize)> {
    let active = pending_decommit_snapshot();
    if active.is_empty() || n == 0 {
        return None;
    }
    let blocks = PHYS_BLOCKS.lock().ok();
    let mut last_block = None;
    if !va.is_null() {
        let base = va as usize & !(PHYS_PAGE - 1);
        let end = (va as usize).saturating_add(n.saturating_mul(PHYS_PAGE));
        if let Some(hit) = check_probe_against(&active, (base, end)) {
            return Some(hit);
        }
        if let Some(hit) = super::probe_away_range_and_occupant_homes(
            &active,
            away,
            blocks.as_deref(),
            &mut last_block,
            base,
            end,
            false,
        ) {
            return Some(hit);
        }
    }
    if !arr.is_null() {
        for i in 0..n {
            let p = *arr.add(i);
            if p == 0 {
                continue;
            }
            if let Some(a) = away {
                if let Some(&old_at) = a.page.get(&p) {
                    if let Some(hit) = check_probe_against(&active, (old_at, old_at.saturating_add(PHYS_PAGE))) {
                        return Some(hit);
                    }
                }
            }
            if let Some(ref b) = blocks {
                if let Some(h) = page_home_cached(b, &mut last_block, p) {
                    if let Some(hit) = check_probe_against(&active, (h, h.saturating_add(PHYS_PAGE))) {
                        return Some(hit);
                    }
                }
            }
        }
        if va.is_null() {
            if let Some(b) = blocks.as_deref() {
                if let Some(home0) = page_home_cached(b, &mut last_block, *arr) {
                    let home_end = home0.saturating_add(n.saturating_mul(PHYS_PAGE));
                    if let Some(hit) = super::probe_away_range_and_occupant_homes(
                        &active,
                        away,
                        Some(b),
                        &mut last_block,
                        home0,
                        home_end,
                        true,
                    ) {
                        return Some(hit);
                    }
                }
            }
        }
    }
    None
}

unsafe fn find_scatter_pending_conflict(
    away: Option<&Away>,
    addresses: *const *mut c_void,
    n: usize,
    pages: *const u64,
) -> Option<(usize, usize)> {
    let active = pending_decommit_snapshot();
    if active.is_empty() || n == 0 || addresses.is_null() {
        return None;
    }
    let blocks = PHYS_BLOCKS.lock().ok();
    let mut last_block = None;
    for i in 0..n {
        let va_i = *addresses.add(i) as usize;
        let p = if !pages.is_null() { *pages.add(i) as usize } else { 0 };
        if va_i != 0 {
            let aligned = va_i & !(PHYS_PAGE - 1);
            let aligned_end = aligned.saturating_add(PHYS_PAGE);
            if let Some(hit) = check_probe_against(&active, (aligned, aligned_end)) {
                return Some(hit);
            }
            if let Some(hit) = super::probe_away_range_and_occupant_homes(
                &active,
                away,
                blocks.as_deref(),
                &mut last_block,
                aligned,
                aligned_end,
                false,
            ) {
                return Some(hit);
            }
        } else if p != 0 {
            if let Some(b) = blocks.as_deref() {
                if let Some(h) = page_home_cached(b, &mut last_block, p) {
                    let h_end = h.saturating_add(PHYS_PAGE);
                    if let Some(hit) = super::probe_away_range_and_occupant_homes(
                        &active,
                        away,
                        Some(b),
                        &mut last_block,
                        h,
                        h_end,
                        true,
                    ) {
                        return Some(hit);
                    }
                }
            }
        }
        if p != 0 {
            if let Some(a) = away {
                if let Some(&old_at) = a.page.get(&p) {
                    if let Some(hit) = check_probe_against(&active, (old_at, old_at.saturating_add(PHYS_PAGE))) {
                        return Some(hit);
                    }
                }
            }
            if let Some(ref b) = blocks {
                if let Some(h) = page_home_cached(b, &mut last_block, p) {
                    if let Some(hit) = check_probe_against(&active, (h, h.saturating_add(PHYS_PAGE))) {
                        return Some(hit);
                    }
                }
            }
        }
    }
    None
}

pub unsafe extern "system" fn MapTitlePhysicalPages(va: *mut c_void, n: usize, _t: u32, _p: u32, arr: *mut usize) -> *mut c_void {
    if super::era32::active() {
        return page_map_ptr(super::era32::map_title(va as usize, n, sanitize_protect(_p), arr));
    }
    // Cleanup, tracing and dropping the page vectors can change the thread's
    // last error. Publish the mapping failure only after all of them have run.
    page_map_ptr(map_title_pages(va, n, arr, limit_moves(n)))
}

unsafe fn page_map_ptr(result: Result<*mut c_void, u32>) -> *mut c_void {
    result.unwrap_or_else(|error| {
        fnd::SetLastError(error);
        std::ptr::null_mut()
    })
}

unsafe fn map_title_pages(va: *mut c_void, n: usize, arr: *mut usize, tight: bool) -> Result<*mut c_void, u32> {
    let _cost = super::super::api_cost::time(super::super::api_cost::Call::PhysicalPages);
    let _phys_span = crate::hle::d3d12x::barrier_stats::title_other_span(
        crate::hle::d3d12x::barrier_stats::TitleOtherPart::Phys,
    );
    let mut g = lock_away_waiting_pending(|away| find_map_pending_conflict(away, va, n, arr));
    let t0;
    let t1;
    let r;
    let give_back_runs;
    let early;
    let mut defer = DeferredDecommits::default();
    let mut sparse_ops = DeferredSparseOps::default();
    let pending_guard;
    {
        let mut away = AwayReclaimScope::begin(g.get_or_insert_with(Away::default));
        away.reclaim.home_drains.tight = tight;
        let changing = changing_pages(&away, [(va as usize, n, if arr.is_null() || n == 0 { 0 } else { *arr })]);
        t0 = std::time::Instant::now();
        r = map_pages_with(&mut away, va, n, arr, Some(&mut defer), Some(&mut sparse_ops), None, None, None);
        // Flush batched sparse aliases/commits strictly BEFORE dropping `changing` while still
        // holding `AWAY` (`AWAY -> sparse::STATE`) so lock-free `title_pages` /
        // `resolve_title_page_homes*` readers never observe a newly published home key while
        // `sparse::State` still lacks the aliased/committed binding, and before deferred
        // decommits detach old VAs outside `AWAY`.
        sparse_ops.flush();
        t1 = std::time::Instant::now();
        drop(changing);
        give_back_runs = take_give_back_runs_except(&mut away, &[], None);
        early = away.reclaim.home_drains;
        let mut all_pending = give_back_runs.clone();
        defer.extend_pending_ranges(&mut all_pending);
        coalesce_sorted_ranges(&mut all_pending);
        pending_guard = register_pending_decommits(&all_pending);
    }
    drop(g);
    #[cfg(test)]
    if pending_guard.is_active() {
        if let Some(hook) = AFTER_AWAY_DECOMMIT_DROP.take() {
            hook();
        }
    }
    let tail = finish_give_back_and_deferred(&give_back_runs, &defer);
    drop(pending_guard);
    let t2 = std::time::Instant::now();
    record_page_map_phase_split(
        t1.duration_since(t0).as_nanos().min(u64::MAX as u128) as u64,
        t2.duration_since(t1).as_nanos().min(u64::MAX as u128) as u64,
    );
    if n > 512 || early.tight {
        let error = fnd::GetLastError();
        home_trace::observe(
            false, arr.is_null(), n, defer.os_decommit.len(), defer.sparse.len(), early, tail, r.is_ok(),
            t1.duration_since(t0).as_micros(), t2.duration_since(t1).as_micros(),
        );
        fnd::SetLastError(error);
    }
    r
}

/// `MapTitlePhysicalPages` with `AWAY` held; old homes and eligible unmapped/moved addresses are
/// batched outside `AWAY` when `defer` is supplied, sparse alias/commit ops are batched in
/// `deferred_sparse` and flushed before dropping `TitlePages::changing` under `AWAY`, and batched
/// `K32QueryWorkingSetEx` queries supply pre-resolved commitment states.
#[allow(clippy::too_many_arguments)]
unsafe fn map_pages_with(
    away: &mut Away,
    va: *mut c_void,
    n: usize,
    arr: *mut usize,
    mut defer: Option<&mut DeferredDecommits>,
    deferred_sparse: Option<&mut DeferredSparseOps>,
    external_no_defer: Option<&std::collections::HashSet<usize>>,
    external_move_old_blocked: Option<&std::collections::HashSet<usize>>,
    pre_single_state: Option<(usize, bool, bool)>,
) -> Result<*mut c_void, u32> {
    let mut local_sparse = DeferredSparseOps::default();
    let has_outer_sparse = deferred_sparse.is_some();
    let ops: &mut DeferredSparseOps = match deferred_sparse {
        Some(outer) => outer,
        None => &mut local_sparse,
    };
    note_mapping_range(va as usize, n.saturating_mul(PHYS_PAGE));
    if crate::gpu::uma::get().is_none() || n == 0 || (va.is_null() && arr.is_null()) {
        return Err(fnd::ERROR_INVALID_PARAMETER);
    }
    // pages in a GPU view (a view window) are plain pages there, as before the views had windows
    // (`contains` and `is_sparse` are false there: no sparse commit), which the GPU does not see
    if !va.is_null() && crate::gpu::uma::get().is_some_and(|u| u.is_view(va as usize)) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!("kernelx: the title maps physical pages in a GPU view ({va:?}, {n} pages): plain pages there, which the GPU does not see"));
    }
    let pages: Vec<usize> = if arr.is_null() { vec![0; n] } else { (0..n).map(|i| *arr.add(i)).collect() };
    let homes: Vec<Option<usize>> = if let Some((h_single, _, _)) = pre_single_state.filter(|_| n == 1 && pages[0] != 0) {
        vec![Some(h_single)]
    } else if arr.is_null() {
        vec![None; n]
    } else {
        let blocks = PHYS_BLOCKS.lock().ok();
        let mut last_block = None;
        let mut out = Vec::with_capacity(n);
        for &p in &pages {
            if p == 0 {
                out.push(None);
            } else {
                let Some(h) = blocks.as_deref().and_then(|b| page_home_cached(b, &mut last_block, p)) else {
                    return Err(fnd::ERROR_INVALID_PARAMETER);
                };
                out.push(Some(h));
            }
        }
        out
    };
    // Consecutive page numbers can span separate `AllocateTitlePhysicalPages` blocks whose homes
    // are not contiguous; accept the at-home fast path only when every page's home lies at
    // `first_home + i * PHYS_PAGE`.
    let home = homes[0].filter(|&first_home| (1..n).all(|i| first_home.checked_add(i * PHYS_PAGE) == homes[i]));
    if va.is_null() || home == Some(va as usize) {
        let Some(home) = home else {
            crate::xlog_warn!(
                "MapTitlePhysicalPages(NULL, {n}): pages do not form one contiguous home range – returning ERROR_NOT_SUPPORTED"
            );
            return Err(fnd::ERROR_NOT_SUPPORTED); // scattered or non-contiguous homes need an address
        };
        // Evict any foreign page currently recorded in `away.at` inside `[home, home + n * PHYS_PAGE)`
        // before computing aliases/copy-backs and committing homes, so its bytes return to its own
        // home and no stale `away.at` entry remains at an address now occupied by its home page.
        let home_end = home + n * PHYS_PAGE;
        let foreign_ats: Vec<usize> = away
            .at
            .range(home..home_end)
            .filter_map(|(&at, &existing)| {
                let idx = (at - home) / PHYS_PAGE;
                (existing != pages[idx]).then_some(at)
            })
            .collect();
        if !foreign_ats.is_empty() {
            ops.flush();
            if foreign_ats.len() > 1 {
                commit_homes_ahead(away, foreign_ats.iter().copied());
            }
            for at in foreign_ats {
                away.title.remove(at);
                unmap_away(away, at, &(0..0));
            }
            if !away.ready.is_empty() {
                away.gone.extend(away.ready.drain());
                give_back_homes(away);
            }
        }
        let in_sparse_home = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(home));
        let aliases: Vec<(usize, Option<usize>)> = if in_sparse_home {
            pages
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| away.page.get(&p).copied().map(|old| (home + i * PHYS_PAGE, Some(old))))
                .collect()
        } else {
            Vec::new()
        };
        let copy_back_homes: std::collections::HashSet<usize> = if in_sparse_home && lazy::sparse_cpu_enabled() {
            pages
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| {
                    let at = away.page.get(&p).copied()?;
                    (!lazy::is_marked(at)).then_some(home + i * PHYS_PAGE)
                })
                .collect()
        } else {
            std::collections::HashSet::new()
        };
        if !commit_homes_with_aliases(away, home, n, &aliases, &copy_back_homes, ops, has_outer_sparse && n == 1) {
            if !has_outer_sparse {
                ops.flush();
            }
            return Err(fnd::ERROR_NOT_ENOUGH_MEMORY);
        }
        if in_sparse_home {
            away.add_own_home_tiles(home, home_end);
        }
        // (pages this call moved away and back are home again, not given back)
        if !away.gone.is_empty() {
            if n < away.gone.len() {
                for i in 0..n {
                    away.gone.remove(&(home + i * PHYS_PAGE));
                }
            } else {
                away.gone.retain(|&h| h < home || h >= home + n * PHYS_PAGE);
            }
        }
        away.title.insert_contiguous(home, &pages);
        for (i, &p) in pages.iter().enumerate() {
            page_log::note("page mapped at its home", home + i * PHYS_PAGE, away.page.get(&p).copied().unwrap_or(0), p);
        }
        for (i, &p) in pages.iter().enumerate() {
            if let Some(&at) = away.page.get(&p) {
                unmap_away_with(away, at, &(home..home + n * PHYS_PAGE), external_no_defer, defer.as_deref_mut(), Some(&mut *ops));
            } else {
                page_placed(p, home + i * PHYS_PAGE, true, true);
            }
        }
        if !has_outer_sparse {
            ops.flush();
        }
        return Ok(home as *mut c_void);
    }
    let base = va as usize;
    if !base.is_multiple_of(PHYS_PAGE) {
        return Err(fnd::ERROR_INVALID_PARAMETER);
    }
    let in_uma = |a: usize| crate::gpu::uma::get().is_some_and(|u| u.is_committed(a));
    // For multi-page mappings, pre-commit contiguous runs of homes for pages about to be unmapped
    // (`commit_homes_ahead`) and contiguous runs of destination addresses that will be committed,
    // collapsing N per-page 64 KiB `VirtualAlloc` calls into 1 run per contiguous span.
    let used_homes_ahead = n > 1 && (0..n).any(|i| away.at.contains_key(&(base + i * PHYS_PAGE)));
    if used_homes_ahead {
        commit_homes_ahead(away, (0..n).map(|i| base + i * PHYS_PAGE));
    }
    let (local_no_defer, local_move_old_blocked): (
        Option<std::collections::HashSet<usize>>,
        Option<std::collections::HashSet<usize>>,
    ) = if n > 1 && defer.is_some() && (external_no_defer.is_none() || external_move_old_blocked.is_none()) {
        let mut blocked = std::collections::HashSet::with_capacity(n);
        let mut move_blocked = std::collections::HashSet::with_capacity(n);
        let blocks = PHYS_BLOCKS.lock().ok();
        let mut last_block = None;
        for (i, &p) in pages.iter().enumerate() {
            let at = base + i * PHYS_PAGE;
            move_blocked.insert(at);
            if p != 0 {
                blocked.insert(at);
                if let Some(h) = homes[i] {
                    blocked.insert(h);
                    move_blocked.insert(h);
                }
                if let Some(&old) = away.page.get(&p) {
                    blocked.insert(old);
                }
            }
            if let Some(&occ) = away.at.get(&at) {
                if let Some(occ_home) = blocks.as_deref().and_then(|b| page_home_cached(b, &mut last_block, occ)) {
                    blocked.insert(occ_home);
                    move_blocked.insert(occ_home);
                }
            }
        }
        (
            external_no_defer.is_none().then_some(blocked),
            external_move_old_blocked.is_none().then_some(move_blocked),
        )
    } else {
        (None, None)
    };
    let effective_no_defer = external_no_defer.or(local_no_defer.as_ref());
    let effective_move_old_blocked = external_move_old_blocked.or(local_move_old_blocked.as_ref());
    let mut pre_committed = vec![false; if n > 1 { n } else { 0 }];
    let mut cached_states: Vec<(bool, bool)> = Vec::new();
    let mut cache_valid = false;
    if n > 1 {
        let call_homes: std::collections::HashSet<usize> = homes.iter().flatten().copied().collect();
        let at_addrs: Vec<usize> = (0..n).map(|i| base + i * PHYS_PAGE).collect();
        let home_addrs: Vec<usize> = homes.iter().map(|h| h.unwrap_or(0)).collect();
        let at_comms = query_committed_pages(&at_addrs);
        let home_comms = query_committed_pages(&home_addrs);
        cached_states.reserve(n);
        let mut run_start: Option<usize> = None;
        let drains = &mut away.reclaim.home_drains;
        let mut flush_pre_run = |start: usize, end: usize, pre_committed: &mut [bool]| {
            // Leave pre_committed false so the existing per-page commit/recovery path runs.
            if end - start < 2 || drains.skip_dest_run(end - start) {
                return;
            }
            let run_base = base + start * PHYS_PAGE;
            let run_len = (end - start) * PHYS_PAGE;
            if lazy::try_commit_raw(run_base, run_len) {
                lazy::unmark_sparse(run_base, run_len);
                pre_committed[start..end].fill(true);
            }
        };
        let sparse_lazy = lazy::sparse_cpu_enabled();
        for (i, &p) in pages.iter().enumerate() {
            let at = at_addrs[i];
            let at_comm = at_comms[i];
            let home_comm = home_comms[i];
            cached_states.push((at_comm, home_comm));
            // Defensive guard on `!away.gone.contains(&at)`: today `n > 1` is only reachable from
            // `MapTitlePhysicalPages` (both scatter entry points pass `n == 1`), and every top-level
            // call drains `away.gone` via `give_back_homes` before releasing `AWAY`, so `away.gone`
            // is empty here; keep the guard so future multi-page scatter callers cannot overlap
            // `pre_committed` with `away.gone`.
            let eligible = p != 0
                && !at_comm
                && !away.at.contains_key(&at)
                && !away.gone.contains(&at)
                && !call_homes.contains(&at)
                && match away.page.get(&p) {
                    Some(&old) => !lazy::is_marked(old),
                    None => {
                        crate::gpu::uma::get().is_some_and(|u| u.contains(at) && !(sparse_lazy && u.is_sparse(at)))
                            || home_comm
                    }
                };
            if eligible {
                if run_start.is_none() {
                    run_start = Some(i);
                }
            } else if let Some(s) = run_start.take() {
                flush_pre_run(s, i, &mut pre_committed);
            }
        }
        if let Some(s) = run_start.take() {
            flush_pre_run(s, n, &mut pre_committed);
        }
        cache_valid = true;
    } else if let Some((_, at_comm, home_comm)) = pre_single_state {
        cached_states.push((at_comm, home_comm));
        cache_valid = true;
    }
    // the state of the addresses and homes asked about: dropped when `unmap_away` commits or
    // decommits and when `move_home_away` gives homes back. The rest of a step changes only an
    // address, or a home not asked about again (the addresses rise; a page mapped twice is
    // unmapped first) – bar an address that is another page's home (a home in plain memory):
    // that answer was wrong before the runs too.
    let (mut at_run, mut home_run) = (StateRun::default(), StateRun::default());
    for (i, &p) in pages.iter().enumerate() {
        let at = base + i * PHYS_PAGE;
        let is_pre = pre_committed.get(i).copied().unwrap_or(false);
        // what was mapped at `at` goes; the new page is written down once it is in place
        away.title.remove(at);
        if let Some(&occ) = away.at.get(&at) {
            if ops.touches(at) || page_home(occ).is_some_and(|h| ops.touches(h)) {
                ops.flush();
            }
        }
        // Never defer decommit of `at` when mapping a new page (`p != 0`) into `at` itself:
        // `at` stays occupied by `p` (whether `n == 1` or `n > 1`), so only pure unmaps (`p == 0`)
        // defer OS/sparse release behind `PendingDecommitGuard`.
        let step_defer = if away.reclaim.rounds == 0 && p == 0 { defer.as_deref_mut() } else { None };
        if unmap_away_with(away, at, &(0..0), effective_no_defer, step_defer, Some(&mut *ops)) {
            (at_run, home_run) = Default::default();
            cache_valid = false;
        }
        if p == 0 {
            continue;
        }
        let home = homes[i].unwrap();
        if let Some(&old) = away.page.get(&p) {
            // Flush pending sparse ops if this move touches any VA buffered by an earlier step
            // so `old` is already mapped in `sparse::State` before moving/decommitting it.
            if ops.touches(old) || ops.touches(at) || ops.touches(home) {
                ops.flush();
            }
            // (a move commits `at` and decommits `old`, which may lie in a run already answered:
            // both runs go – #556; a failed commit leaves the page as it was so recovery can retry)
            let at_ready = in_uma(at) || is_pre;
            let move_defer = if away.reclaim.rounds == 0 { defer.as_deref_mut() } else { None };
            let mut moved = move_away_with(
                away,
                old,
                at,
                p,
                at_ready,
                effective_move_old_blocked,
                move_defer,
                Some(&mut *ops),
            );
            if moved.is_err() && !is_bad_commit_request(fnd::GetLastError()) {
                ops.flush();
                if give_back_homes_except(away, &[home, old, at], None) > 0 {
                    // `Ok(true)` resets `(at_run, home_run)` and `cache_valid` below, `Err(())`
                    // returns immediately, and `Ok(false)` is unreachable once the first
                    // `move_away` passed `lazy::unmark(old)` and failed on `try_commit_raw`.
                    moved = move_away_with(away, old, at, p, at_ready, effective_move_old_blocked, None, Some(&mut *ops));
                }
                if moved.is_err() {
                    let call_budget = away_call_budget();
                    let mut loop_lim = lazy::ErrorReclaimLoop::start(lazy::reclaim_error_limit());
                    while let Some((page_rem, wall_rem)) = loop_lim.remaining() {
                        let Some(call_rem) = call_budget.checked_sub(away.reclaim.spent).filter(|d| !d.is_zero()) else {
                            break;
                        };
                        let (helped, state_wait) =
                            away_reclaim_once_timed(away, page_rem.min(call_rem), wall_rem.min(call_rem));
                        loop_lim.credit_state_wait(state_wait);
                        if !helped {
                            break;
                        }
                        moved = move_away_with(away, old, at, p, at_ready, effective_move_old_blocked, None, Some(&mut *ops));
                        if moved.is_ok() {
                            break;
                        }
                    }
                    if moved.is_err() {
                        moved = move_away_with(away, old, at, p, at_ready, effective_move_old_blocked, None, Some(&mut *ops));
                    }
                }
            }
            match moved {
                Ok(true) => {
                    (at_run, home_run) = Default::default();
                    cache_valid = false;
                    away.title.insert(at, p);
                    continue;
                }
                // a lazy page is only unmarked: memory is as it was, the runs stay
                Ok(false) => {}
                Err(()) => {
                    ops.flush();
                    if used_homes_ahead {
                        away.gone.extend(away.ready.drain());
                    }
                    return Err(fnd::ERROR_INVALID_ADDRESS);
                }
            }
        }
        let fresh = is_pre || if cache_valid { !cached_states[i].0 } else { !in_uma(at) && !committed_page_in(at, &mut at_run) };
        // a page never used (its home not committed) at the title's own reserved address space
        // (or in a sparse window when `UCL_SPARSE_LAZY_CPU=1`): committed on first CPU use
        // (`lazy`) – GPU-owned targets placed there are never touched
        let in_sparse = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(at));
        let home_in_sparse = crate::gpu::uma::get().is_some_and(|u| u.is_sparse(home));
        let defer_cpu = crate::gpu::uma::get().is_none_or(|u| !u.contains(at)) || (in_sparse && lazy::sparse_cpu_enabled());
        let home_is_committed = if cache_valid { cached_states[i].1 } else { committed_page_in(home, &mut home_run) };
        let home_was_lazy_sparse = !home_is_committed && home != at && lazy::sparse_is_marked(home);
        if ops.touches(at) || (home_in_sparse && ops.touches(home)) {
            ops.flush();
        }
        if fresh && defer_cpu && !home_is_committed {
            // (the title maps the page at its home too, and that home has bytes the call's
            // snapshot did not see: they stay at the home and `at` starts as zeros)
            if home != at && away.title.get(home) == Some(p) && committed_page(home) {
                page_log::note("page mapped lazily while its home holds bytes", at, home, p);
            }
            detach_reused_home(away, at, home, Some(&mut *ops));
            if in_sparse {
                lazy::mark_sparse_phys(at);
                let alias_old = (home_in_sparse && (away.has_own_home_tile(home) || home_was_lazy_sparse)).then_some(home);
                ops.push_alias(alias_old, home, at, false, false);
                if home == at {
                    away.add_own_home_tiles(at, at + PHYS_PAGE);
                }
            } else {
                lazy::mark(at);
            }
            // Record the new mapping before `move_home_away` so an immediate `give_back_homes`
            // sees `at` in `away.at` and does not decommit a home that another page now occupies.
            away.at.insert(at, p);
            away.page.insert(p, at);
            away.title.insert(at, p);
            if home_was_lazy_sparse {
                if away.gone.len() + 1 >= give_back_pages(away) {
                    ops.flush();
                }
                if move_home_away(away, home) {
                    (at_run, home_run) = Default::default();
                    cache_valid = false;
                }
            }
            page_placed(p, at, false, false);
            page_log::note("page mapped (never used: zeros on first touch)", at, 0, p);
            continue;
        }
        page_log::note("page mapped (its bytes copied from home, or zeros)", at, 0, p);
        if !in_uma(at) && !is_pre {
            match commit_cpu_with_away(away, at, PHYS_PAGE, &[home, at], None, lazy::reclaim_error_limit(), Some(&mut *ops)) {
                Ok(gave_back) => {
                    if gave_back {
                        (at_run, home_run) = Default::default();
                        cache_valid = false;
                    }
                }
                Err(()) => {
                    ops.flush();
                    if used_homes_ahead {
                        away.gone.extend(away.ready.drain());
                    }
                    return Err(fnd::ERROR_INVALID_ADDRESS);
                }
            }
            lazy::unmark_sparse(at, PHYS_PAGE);
        }
        detach_reused_home(away, at, home, Some(&mut *ops));
        if home_is_committed {
            // Batched in `ops`: `ops.flush()` runs `alias_physical_tile` / coalesced
            // `sparse::committed`, then re-dirties `at` via `touch_pages_dirty` so a concurrent
            // write-watch reset between `copy_moving_page` and `sparse::committed` cannot hide
            // CPU bytes from the GPU (and cold self-mapped homes at `home == at` are dirtied too).
            if in_sparse {
                let alias_old = (home_in_sparse && away.has_own_home_tile(home)).then_some(home);
                ops.push_alias(alias_old, home, at, true, home == at);
                if home == at {
                    away.add_own_home_tiles(at, at + PHYS_PAGE);
                }
            }
            // Record `at` before `move_home_away` so a mid-call `give_back_homes` keeps it live.
            away.at.insert(at, p);
            away.page.insert(p, at);
            away.title.insert(at, p);
            // (before the home can be given back)
            if home != at {
                let mut arrived_hash = None;
                page_placed_with_copy(p, at, false, true, || {
                    arrived_hash = copy_moving_page_checked(home, at, Some(("map_pages", p)));
                });
                coming_back::arrived(at);
                verify_after_place("map_pages_post", p, home, at, arrived_hash);
            } else {
                page_placed(p, at, false, true);
            }
            if home != at {
                if away.gone.len() + 1 >= give_back_pages(away) {
                    ops.flush();
                }
                if move_home_away(away, home) {
                    (at_run, home_run) = Default::default();
                    cache_valid = false;
                }
            }
        } else {
            if !fresh {
                std::ptr::write_bytes(at as *mut u8, 0, PHYS_PAGE); // a page never used: zeros
            }
            if in_sparse {
                if home_was_lazy_sparse {
                    let alias_old = home_in_sparse.then_some(home);
                    ops.push_alias(alias_old, home, at, !fresh, false);
                } else {
                    ops.push_commit(at, !fresh);
                }
                if home == at {
                    away.add_own_home_tiles(at, at + PHYS_PAGE);
                }
            }
            // Record `at` before `move_home_away` so a mid-call `give_back_homes` keeps it live.
            away.at.insert(at, p);
            away.page.insert(p, at);
            away.title.insert(at, p);
            page_placed(p, at, false, true);
            if home_was_lazy_sparse {
                if away.gone.len() + 1 >= give_back_pages(away) {
                    ops.flush();
                }
                if move_home_away(away, home) {
                    (at_run, home_run) = Default::default();
                    cache_valid = false;
                }
            }
        }
    }
    if !has_outer_sparse {
        ops.flush();
    }
    if used_homes_ahead {
        away.gone.extend(away.ready.drain());
    }
    Ok(va)
}

/// Reusable thread-local scratch buffers for `XMemMapPhysicalPagesScatter` (`n > 1`), avoiding 9
/// per-call heap allocations (`HashSet`s + `Vec`s) on hot streaming scatter calls.
#[derive(Default)]
struct ScatterScratch {
    no_defer: std::collections::HashSet<usize>,
    move_old_blocked: std::collections::HashSet<usize>,
    seen_addrs: std::collections::HashSet<usize>,
    touched_vm: std::collections::HashSet<usize>,
    scatter_homes: Vec<Option<usize>>,
    at_query: Vec<usize>,
    home_query: Vec<usize>,
    occ_homes: Vec<Option<usize>>,
    initial_olds: Vec<Option<usize>>,
}

impl ScatterScratch {
    fn reset_for(&mut self, n: usize, has_pages: bool) {
        const SHRINK_CAP: usize = 16_384;
        self.no_defer.clear();
        self.move_old_blocked.clear();
        self.seen_addrs.clear();
        self.touched_vm.clear();
        if self.no_defer.capacity() > SHRINK_CAP && n < SHRINK_CAP / 4 {
            self.no_defer.shrink_to(n);
            self.move_old_blocked.shrink_to(n);
            self.seen_addrs.shrink_to(n);
            self.touched_vm.shrink_to(n);
        }
        self.scatter_homes.clear();
        self.occ_homes.clear();
        self.at_query.clear();
        self.home_query.clear();
        self.initial_olds.clear();
        if self.scatter_homes.capacity() > SHRINK_CAP && n < SHRINK_CAP / 4 {
            self.scatter_homes.shrink_to(n);
            self.occ_homes.shrink_to(n);
            self.at_query.shrink_to(n);
            self.home_query.shrink_to(n);
            self.initial_olds.shrink_to(n);
        }
        self.scatter_homes.resize(n, None);
        self.occ_homes.resize(n, None);
        if has_pages {
            self.at_query.resize(n, 0);
            self.home_query.resize(n, 0);
            self.initial_olds.resize(n, None);
        }
    }
}

thread_local! {
    static SCATTER_SCRATCH: std::cell::RefCell<ScatterScratch> =
        std::cell::RefCell::new(ScatterScratch::default());
}

fn with_scatter_scratch<R>(n: usize, has_pages: bool, f: impl FnOnce(&mut ScatterScratch) -> R) -> R {
    SCATTER_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => {
            guard.reset_for(n, has_pages);
            let r = f(&mut guard);
            guard.no_defer.clear();
            guard.move_old_blocked.clear();
            guard.seen_addrs.clear();
            guard.touched_vm.clear();
            r
        }
        Err(_) => {
            let mut local = ScatterScratch::default();
            local.reset_for(n, has_pages);
            f(&mut local)
        }
    })
}

/// `void* XMemMapPhysicalPages(void* address, SIZE_T count, ULONG64* pages)`
pub unsafe extern "system" fn XMemMapPhysicalPages(va: *mut c_void, n: usize, arr: *mut u64) -> *mut c_void {
    MapTitlePhysicalPages(va, n, 0, 0, arr as *mut usize)
}

/// `BOOL XMemMapPhysicalPagesScatter(void** addresses, SIZE_T count, ULONG64* pages)`: one 64 KiB
/// page at each address (page 0: the address is unmapped). No page array unmaps every address:
/// a retail game unmaps that way while it streams its world and stops on its own `int3` when the
/// call fails.
pub unsafe extern "system" fn XMemMapPhysicalPagesScatter(addresses: *const *mut c_void, n: usize, pages: *mut u64) -> BOOL {
    map_scatter(addresses, n, pages, None)
}

/// The title uses `[p, p + n)`, where it maps pages whose one copy moved on to another address of
/// theirs: each comes back. On the console a page is at all its addresses at once; here the copy
/// follows the use. True when at least one came. Takes `AWAY`: not for a caller that holds a
/// kernelx or sparse lock.
pub(crate) fn bring_back(p: usize, n: usize) -> bool {
    let mut any = false;
    for (at, page) in title_pages::given_up_in(p, p.saturating_add(n)) {
        let (addr, mut one) = (at as *mut c_void, page as u64);
        // (asked again with `AWAY` held: the title may have unmapped the address meanwhile)
        if unsafe { map_scatter(&addr, 1, &mut one, Some((at, page))) } == 0 {
            continue;
        }
        any = true;
        static BACK: AtomicU64 = AtomicU64::new(0);
        let total = BACK.fetch_add(1, Ordering::Relaxed) + 1;
        page_log::note("page brought back to an address in use", at, 0, page);
        if total.is_power_of_two() {
            crate::xlog_info!("kernelx: a page mapped at several addresses brought back to the one in use ({at:#x}, page {page:#x}); {total} so far");
        }
    }
    // (another thread is bringing it back: it is no longer named as given up)
    any || coming_back::wait(p, n)
}

unsafe fn map_scatter(addresses: *const *mut c_void, n: usize, pages: *mut u64, back: Option<(usize, usize)>) -> BOOL {
    let _cost = super::super::api_cost::time(super::super::api_cost::Call::PhysicalPages);
    let _phys_span = crate::hle::d3d12x::barrier_stats::title_other_span(
        crate::hle::d3d12x::barrier_stats::TitleOtherPart::Phys,
    );
    if addresses.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    if crate::gpu::uma::get().is_none() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let tight = limit_moves(n);
    let mut g = lock_away_waiting_pending(|away| find_scatter_pending_conflict(away, addresses, n, pages));
    if back.is_some_and(|(at, page)| title_pages::given_up_in(at, at + 1) != [(at, page)]) {
        return 0;
    }
    // (dropped before `AWAY`)
    let coming = back.map(|(at, _)| coming_back::ComingBack::to(at));
    let t0;
    let t1;
    let ok;
    let give_back_runs;
    let early;
    let mut defer = DeferredDecommits::default();
    let mut sparse_ops = DeferredSparseOps::default();
    let pending_guard;
    {
        let mut away = AwayReclaimScope::begin(g.get_or_insert_with(Away::default));
        away.reclaim.home_drains.tight = tight;
        let first_page = |i: usize| if pages.is_null() { 0 } else { *pages.add(i) as usize };
        let changing = changing_pages(&away, (0..n).map(|i| (*addresses.add(i) as usize, 1, first_page(i))));
        t0 = std::time::Instant::now();
        if n <= 1 {
            // no page array: page 0 (unmap) for every address
            ok = (0..n).all(|i| {
                let mut none = 0usize;
                let page = if pages.is_null() { &mut none as *mut usize } else { pages.add(i) as *mut usize };
                let step_defer = if away.reclaim.rounds == 0 { Some(&mut defer) } else { None };
                !page_map_ptr(map_pages_with(&mut away, *addresses.add(i), 1, page, step_defer, Some(&mut sparse_ops), None, None, None)).is_null()
            });
        } else {
            ok = with_scatter_scratch(n, !pages.is_null(), |s| {
                {
                    let blocks = PHYS_BLOCKS.lock().ok();
                    let mut last_block = None;
                    for i in 0..n {
                        let raw_at = *addresses.add(i) as usize;
                        let aligned_at = raw_at & !(PHYS_PAGE - 1);
                        if aligned_at != 0 {
                            s.move_old_blocked.insert(aligned_at);
                            if !s.seen_addrs.insert(aligned_at) {
                                s.no_defer.insert(aligned_at);
                            }
                            if let Some(&occ) = away.at.get(&aligned_at) {
                                if let Some(occ_h) = blocks.as_deref().and_then(|b| page_home_cached(b, &mut last_block, occ)) {
                                    s.occ_homes[i] = Some(occ_h);
                                    s.no_defer.insert(occ_h);
                                    s.move_old_blocked.insert(occ_h);
                                }
                            }
                        }
                        if !pages.is_null() {
                            let p = *pages.add(i) as usize;
                            if p != 0 {
                                if aligned_at != 0 {
                                    s.no_defer.insert(aligned_at);
                                    s.at_query[i] = aligned_at;
                                }
                                if let Some(h) = blocks.as_deref().and_then(|b| page_home_cached(b, &mut last_block, p)) {
                                    s.scatter_homes[i] = Some(h);
                                    s.home_query[i] = h;
                                    s.no_defer.insert(h);
                                    s.move_old_blocked.insert(h);
                                }
                                if let Some(&old) = away.page.get(&p) {
                                    s.initial_olds[i] = Some(old);
                                    s.no_defer.insert(old);
                                }
                            }
                        }
                    }
                }
                let (at_comms, home_comms) = if !pages.is_null() {
                    (query_committed_pages(&s.at_query), query_committed_pages(&s.home_query))
                } else {
                    (Vec::new(), Vec::new())
                };
                let initial_reclaim_rounds = away.reclaim.rounds;
                let mut vm_globally_invalidated = false;
                let mut all_ok = true;
                for i in 0..n {
                    if i % HOMES_AHEAD == 0 {
                        let part = i..n.min(i + HOMES_AHEAD);
                        if part.len() > 1 && part.clone().all(|k| pages.is_null() || *pages.add(k) == 0) {
                            commit_homes_ahead(&mut away, part.map(|k| *addresses.add(k) as usize));
                            if !pages.is_null() {
                                vm_globally_invalidated = true;
                            }
                        }
                    }
                    let mut none = 0usize;
                    let page = if pages.is_null() { &mut none as *mut usize } else { pages.add(i) as *mut usize };
                    let p_val = *page;
                    let raw_at = *addresses.add(i);
                    let aligned_at = (raw_at as usize) & !(PHYS_PAGE - 1);
                    let pre_state = if !vm_globally_invalidated && p_val != 0 && !raw_at.is_null() {
                        if let Some(h) = s.scatter_homes[i] {
                            if !s.touched_vm.contains(&aligned_at) && !s.touched_vm.contains(&h) {
                                Some((h, at_comms[i], home_comms[i]))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let prev_gone_len = away.gone.len();
                    let step_defer = if away.reclaim.rounds == 0 { Some(&mut defer) } else { None };
                    if page_map_ptr(map_pages_with(
                        &mut away,
                        raw_at,
                        1,
                        page,
                        step_defer,
                        Some(&mut sparse_ops),
                        Some(&s.no_defer),
                        Some(&s.move_old_blocked),
                        pre_state,
                    ))
                    .is_null()
                    {
                        all_ok = false;
                        break;
                    }
                    if !pages.is_null() {
                        if away.reclaim.rounds != initial_reclaim_rounds || away.gone.len() < prev_gone_len {
                            vm_globally_invalidated = true;
                        }
                        if !vm_globally_invalidated {
                            if aligned_at != 0 {
                                s.touched_vm.insert(aligned_at);
                            }
                            if let Some(occ_h) = s.occ_homes[i] {
                                s.touched_vm.insert(occ_h);
                            }
                            if p_val != 0 {
                                if let Some(h) = s.scatter_homes[i] {
                                    s.touched_vm.insert(h);
                                }
                                if let Some(old) = s.initial_olds[i] {
                                    s.touched_vm.insert(old);
                                }
                            }
                        }
                    }
                }
                all_ok
            });
        }
        // Flush batched sparse aliases/commits strictly BEFORE dropping `changing` while still
        // holding `AWAY` (`AWAY -> sparse::STATE`) so lock-free `title_pages` /
        // `resolve_title_page_homes*` readers never observe a newly published home key while
        // `sparse::State` still lacks the aliased/committed binding, and before deferred
        // decommits detach old VAs outside `AWAY`.
        // (before the flush, which stores to the page)
        drop(coming);
        sparse_ops.flush();
        t1 = std::time::Instant::now();
        drop(changing);
        // (a call that failed part way: homes no page went back to)
        let ready: Vec<usize> = away.ready.drain().collect();
        away.gone.extend(ready);
        give_back_runs = take_give_back_runs_except(&mut away, &[], None);
        early = away.reclaim.home_drains;
        let mut all_pending = give_back_runs.clone();
        defer.extend_pending_ranges(&mut all_pending);
        coalesce_sorted_ranges(&mut all_pending);
        pending_guard = register_pending_decommits(&all_pending);
    }
    drop(g);
    #[cfg(test)]
    if pending_guard.is_active() {
        if let Some(hook) = AFTER_AWAY_DECOMMIT_DROP.take() {
            hook();
        }
    }
    let tail = finish_give_back_and_deferred(&give_back_runs, &defer);
    drop(pending_guard);
    let t2 = std::time::Instant::now();
    record_page_map_phase_split(
        t1.duration_since(t0).as_nanos().min(u64::MAX as u128) as u64,
        t2.duration_since(t1).as_nanos().min(u64::MAX as u128) as u64,
    );
    if n > 512 || early.tight {
        let error = fnd::GetLastError();
        home_trace::observe(
            true, pages.is_null(), n, defer.os_decommit.len(), defer.sparse.len(), early, tail, ok,
            t1.duration_since(t0).as_micros(), t2.duration_since(t1).as_micros(),
        );
        fnd::SetLastError(error);
    }
    ok as BOOL
}

#[cfg(test)]
static DEFERRED_SPARSE_FLUSHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static DEFERRED_SPARSE_MAX_BATCH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn test_take_deferred_sparse_flush_stats() -> (usize, usize) {
    (
        DEFERRED_SPARSE_FLUSHES.swap(0, std::sync::atomic::Ordering::Relaxed),
        DEFERRED_SPARSE_MAX_BATCH.swap(0, std::sync::atomic::Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) fn test_mapped_va_for_page(p: usize) -> Option<usize> {
    AWAY.lock().unwrap().as_ref().and_then(|a| a.page.get(&p).copied())
}

#[cfg(test)]
pub(crate) unsafe fn test_scatter_with_hook(
    addrs: &[*mut c_void],
    pages: &mut [u64],
    mut after_each: impl FnMut(usize),
) -> bool {
    let mut g = lock_away_waiting_pending(|away| {
        find_scatter_pending_conflict(away, addrs.as_ptr(), addrs.len(), pages.as_ptr())
    });
    let ok;
    let give_back_runs;
    let pending_guard;
    {
        let mut away = AwayReclaimScope::begin(g.get_or_insert_with(Away::default));
        let changing = changing_pages(&away, (0..addrs.len()).map(|i| (addrs[i] as usize, 1, pages[i] as usize)));
        ok = (0..addrs.len()).all(|i| {
            let mut p = pages[i] as usize;
            let ok = !page_map_ptr(map_pages_with(&mut away, addrs[i], 1, &mut p, None, None, None, None, None)).is_null();
            after_each(i);
            ok
        });
        drop(changing);
        let ready: Vec<usize> = away.ready.drain().collect();
        away.gone.extend(ready);
        give_back_runs = take_give_back_runs_except(&mut away, &[], None);
        pending_guard = register_pending_decommits(&give_back_runs);
    }
    drop(g);
    finish_give_back_runs(&give_back_runs);
    drop(pending_guard);
    ok
}

#[cfg(test)]
mod batch_coalesce_tests {
    #![cfg(feature = "t-core-host")]
    use super::*;

    #[test]
    fn move_pressure_disabled_green_soft_and_small_calls_keep_batches() {
        use crate::hle::d3d12x::governor::Level::*;
        for (on, n, level) in [
            (false, 4096, Critical),
            (false, 4096, Hard),
            (true, 4096, Green),
            (true, 4096, Soft),
            (true, 128, Critical),
        ] {
            let mut away = Away::default();
            away.reclaim.home_drains.tight = limit_moves_for(on, n, level);
            assert_eq!(give_back_pages(&away), 4096);
            let d = &mut away.reclaim.home_drains;
            assert!(!d.skip_home_batch());
            assert!(!d.skip_dest_run(n));
            assert_eq!((d.skipped_dest_pages, d.skipped_home_batches), (0, 0));
        }
    }

    #[test]
    fn move_pressure_hard_and_critical_limit_is_scoped_to_one_map() {
        use crate::hle::d3d12x::governor::Level::*;
        let mut state = Away::default();
        for level in [Hard, Critical] {
            {
                let mut away = AwayReclaimScope::begin(&mut state);
                away.reclaim.home_drains.tight = limit_moves_for(true, 129, level);
                assert_eq!(give_back_pages(&away) * PHYS_PAGE, 8 << 20);
                let d = &mut away.reclaim.home_drains;
                assert!(d.skip_dest_run(65));
                assert!(d.skip_dest_run(64));
                // The home lookahead must stop before reading even one address.
                unsafe { commit_homes_ahead(&mut away, std::iter::once_with(|| panic!("unexpected lookahead"))) };
                let d = away.reclaim.home_drains;
                assert_eq!((d.skipped_dest_pages, d.skipped_home_batches), (129, 1));
            }
            assert_eq!(give_back_pages(&state), 4096);
            let d = state.reclaim.home_drains;
            assert_eq!((d.skipped_dest_pages, d.skipped_home_batches), (0, 0));
        }
    }

    /// A real contiguous map followed by a null-array unmap. Observe commit sizes and
    /// the first home at the 129th copy without injecting a failure or changing global policy.
    #[cfg(windows)]
    #[test]
    #[ignore = "native Windows VM, run alone with --test-threads=1"]
    fn move_pressure_roundtrip_returns_old_homes_early_and_preserves_every_byte() {
        use crate::hle::d3d12x::governor::Level;
        const N: usize = TIGHT_GIVE_BACK_PAGES + 1;
        const BYTES: usize = N * PHYS_PAGE;
        unsafe {
            assert!(crate::gpu::uma::get().is_some());
            let home = mem::VirtualAlloc(std::ptr::null(), BYTES, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            let dst = mem::VirtualAlloc(std::ptr::null(), BYTES, mem::MEM_RESERVE, mem::PAGE_READWRITE);
            assert!(home != 0 && !dst.is_null());
            let first = NEXT_PAGE_INDEX.fetch_add(N, Ordering::Relaxed);
            let mut pages: Vec<_> = (first..first + N).map(page_number).collect();
            assert!(PHYS_BLOCKS.lock().unwrap().insert(first, PhysBlock::new(N, home)).is_none());
            let bytes: Vec<u8> = (0..BYTES).map(|i| (i * 13 + i / PHYS_PAGE) as u8).collect();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), home as *mut u8, BYTES);
            let observed = std::rc::Rc::new(std::cell::Cell::new((0usize, 0usize, false)));
            let samples = observed.clone();
            let dest = dst as usize;
            let hook = lazy::set_commit_fail_hook(move |start, len| {
                let (to_dest, to_home, early) = samples.get();
                if (dest..dest + BYTES).contains(&start) {
                    let last = start == dest + BYTES - PHYS_PAGE;
                    samples.set((to_dest.max(len), to_home, early || (last && !committed_page(home))));
                } else if (home..home + BYTES).contains(&start) {
                    samples.set((to_dest, to_home.max(len), early));
                }
                false
            });
            let tight = limit_moves_for(true, N, Level::Hard);
            assert_eq!(map_title_pages(dst, N, pages.as_mut_ptr(), tight), Ok(dst));
            assert_eq!(std::slice::from_raw_parts(dst.cast::<u8>(), BYTES), bytes.as_slice());
            assert_eq!(map_title_pages(dst, N, std::ptr::null_mut(), tight), Ok(dst));
            drop(hook);
            assert_eq!(observed.get(), (PHYS_PAGE, PHYS_PAGE, true));
            assert_eq!(std::slice::from_raw_parts(home as *const u8, BYTES), bytes.as_slice());
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr()), 1);
            assert_ne!(mem::VirtualFree(dst, 0, mem::MEM_RELEASE), 0);
        }
    }

    /// Model two AllocateTitlePhysicalPages plain fallbacks without exhausting UMA.
    /// Real Windows VM, real map/copy-back and release. No GPU submits.
    #[cfg(windows)]
    #[test]
    #[ignore = "native Windows VM, run alone with --test-threads=1"]
    fn plain_adjacent_home_commit_rolls_back_then_preserves_all_data() {
        const P: usize = PHYS_PAGE;
        unsafe fn pair() -> (usize, usize) {
            for _ in 0..16 {
                let probe = mem::VirtualAlloc(std::ptr::null(), 3 * P, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                assert!(!probe.is_null());
                let mid = (probe as usize + 2 * P) as *mut c_void;
                assert_ne!(mem::VirtualFree(probe, 0, mem::MEM_RELEASE), 0);
                let a = mem::VirtualAlloc(probe, 2 * P, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                if a.is_null() {
                    continue;
                }
                assert_eq!(a, probe);
                let b = mem::VirtualAlloc(mid, P, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                if b == mid {
                    return (a as usize, b as usize);
                }
                assert!(b.is_null());
                assert_ne!(mem::VirtualFree(a, 0, mem::MEM_RELEASE), 0);
            }
            panic!("no adjacent plain reservations");
        }
        unsafe {
            assert!(crate::gpu::uma::get().is_some());
            let (a, b) = pair();
            let src = mem::VirtualAlloc(std::ptr::null(), 3 * P, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(!src.is_null());
            let first = NEXT_PAGE_INDEX.fetch_add(3, Ordering::Relaxed);
            let mut pages = [page_number(first), page_number(first + 1), page_number(first + 2)];
            {
                let mut blocks = PHYS_BLOCKS.lock().unwrap();
                assert!(blocks.insert(first, PhysBlock::new(2, a)).is_none());
                assert!(blocks.insert(first + 2, PhysBlock::new(1, b)).is_none());
            }
            assert_eq!(MapTitlePhysicalPages(src, 3, 0, 0, pages.as_mut_ptr()), src);
            let data: Vec<u8> = (0..3 * P).map(|i| ((i * 13 + i / 4096 + 17) & 255) as u8).collect();
            std::ptr::copy_nonoverlapping(data.as_ptr(), src.cast::<u8>(), data.len());
            assert!(!committed_page(a) && !committed_page(a + P) && !committed_page(b));
            // The second reservation fails after a fresh prefix, then again with
            // an existing prefix. Only the fresh commit may be rolled back.
            for existing in [false, true] {
                if existing {
                    assert!(lazy::try_commit_raw(a, 2 * P));
                    std::ptr::write_bytes(a as *mut u8, 0x5a, 2 * P);
                }
                let reached = std::rc::Rc::new(std::cell::Cell::new(false));
                let seen = reached.clone();
                let _no_reclaim = lazy::set_reclaim_views_hook(|| false);
                let _fail = lazy::set_commit_fail_hook(move |start, len| {
                    if start == b && len == P {
                        seen.set(committed_page(a) && committed_page(a + P));
                        return true;
                    }
                    false
                });
                let res = MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 0, pages.as_mut_ptr());
                assert!(res.is_null() && reached.get());
                assert_eq!(committed_page(a), existing);
                assert_eq!(committed_page(a + P), existing);
                assert!(!committed_page(b));
                if existing {
                    assert!(std::slice::from_raw_parts(a as *const u8, 2 * P).iter().all(|&x| x == 0x5a));
                }
                assert!((0..3).all(|i| physical_page_at(src as usize + i * P)));
                assert_eq!(std::slice::from_raw_parts(src.cast::<u8>(), data.len()), data.as_slice());
            }
            assert_ne!(mem::VirtualFree(a as *mut c_void, 2 * P, mem::MEM_DECOMMIT), 0);
            let res = MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 0, pages.as_mut_ptr());
            assert_eq!(res as usize, a);
            assert!(committed_range(a, 3 * P));
            // Keep the slices inside their respective Windows allocations.
            assert_eq!(std::slice::from_raw_parts(a as *const u8, 2 * P), &data[..2 * P]);
            assert_eq!(std::slice::from_raw_parts(b as *const u8, P), &data[2 * P..]);
            assert!((0..3).all(|i| !physical_page_at(src as usize + i * P)));
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
            assert_ne!(mem::VirtualFree(src, 0, mem::MEM_RELEASE), 0);
        }
    }

    #[test]
    fn coalesce_os_decommit_ranges_merges_unsorted_adjacent_overlapping_and_keeps_disjoint() {
        const P: usize = PHYS_PAGE;
        assert!(coalesce_os_decommit_ranges(&[]).is_empty());
        assert!(coalesce_os_decommit_ranges(&[(0x10_0000, 0), (0x20_0000, 0)]).is_empty());

        let base = 0x1_0000_0000usize;
        // Unsorted, adjacent, overlapping, zero-len, and disjoint ranges:
        // - [base+0P..3P] (from unsorted 2P, 0P, 1P)
        // - [base+5P..9P] (from overlapping 5P..7P and 6P..9P)
        // - [base+12P..13P] (isolated single page)
        let input = [
            (base + 2 * P, P),
            (base + 6 * P, 3 * P),
            (base + 12 * P, P),
            (base, P),
            (base + 4 * P, 0),
            (base + P, P),
            (base + 5 * P, 2 * P),
            (base + P, P), // exact duplicate
        ];
        assert_eq!(
            coalesce_os_decommit_ranges(&input),
            vec![(base, 3 * P), (base + 5 * P, 4 * P), (base + 12 * P, P)]
        );
    }

    #[test]
    fn coalesce_sparse_commit_pages_sorts_dedups_and_merges_contiguous_runs() {
        const P: usize = PHYS_PAGE;
        assert!(coalesce_sparse_commit_pages(&[]).is_empty());

        let base = 0x2_0000_0000usize;
        let pages = [
            base + 3 * P,
            base + P,
            base + 7 * P,
            base + 2 * P,
            base + P, // duplicate
            base,
            base + 9 * P,
            base + 8 * P,
        ];
        assert_eq!(
            coalesce_sparse_commit_pages(&pages),
            vec![(base, 4 * P), (base + 7 * P, 3 * P)]
        );

        // Also exercise `SparseRun` directly so its coalescing contract stays covered.
        thread_local! {
            static CALLS: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        unsafe fn record(a: usize, n: usize) {
            CALLS.with(|c| c.borrow_mut().push((a, n)));
        }
        CALLS.with(|c| c.borrow_mut().clear());
        unsafe {
            let mut run = SparseRun::new(record);
            run.add(base);
            run.add(base + P);
            assert!(run.holds(base) && run.holds(base + P) && !run.holds(base + 2 * P));
            run.add(base + 4 * P);
            run.flush();
        }
        assert_eq!(CALLS.with(|c| c.take()), vec![(base, 2 * P), (base + 4 * P, P)]);
    }
}

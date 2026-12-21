//! Title physical-page blocks, `Away` state, decommit preparation, GPU-view map log, home resolution, and allocation/freeing.

use super::*;

/// Title physical pages (64 KiB) emulated in the unified memory region: an allocation is one
/// contiguous UMA block – its pages' home; a page's number counts 4 KiB frames (`page_number`;
/// 0 means "none": unmap). Mapping consecutive pages at their home (or at no chosen address)
/// returns that UMA address (GPU-visible, no copy). Mapping pages at another address – address
/// space the title reserved, in any order – commits it and moves their data there, and a home
/// in a sparse window gives its memory back meanwhile (`move_home_away`); unmapping them (or
/// mapping them elsewhere) moves it back home: a page is in one place at a time, keeps its
/// contents and is committed once. A home in a sparse window is only reserved until the page is
/// used there (mapped at home, or read / written through `read_physical_pages` /
/// `write_physical_pages`): until then the page reads as zeros. (A retail game allocates ~5.7 GB
/// of pages at once and maps them into its own reservation: committed at home first, with
/// video-memory tiles, they took the system's commit.)
pub(super) const PHYS_PAGE: usize = 0x1_0000;

/// Size of one console physical page (64 KiB).
pub const PHYS_PAGE_SIZE: usize = PHYS_PAGE;

/// Keep the entire reservation until its last page dies. A bit is set once per
/// released ID. The common intact block needs no bitmap or extra lookup.
pub(super) struct PhysBlock {
    pub(super) count: usize,
    pub(super) live: usize,
    pub(super) home: usize,
    released: Vec<u64>,
}

impl PhysBlock {
    pub(super) fn new(count: usize, home: usize) -> Self {
        Self { count, live: count, home, released: Vec::new() }
    }

    fn home_at(&self, offset: usize) -> Option<usize> {
        if offset >= self.count || self.live == 0
            || (!self.released.is_empty() && self.released[offset / 64] & (1u64 << (offset % 64)) != 0)
        {
            return None;
        }
        self.home.checked_add(offset.checked_mul(PHYS_PAGE)?)
    }

    fn release(&mut self, offset: usize) -> Option<usize> {
        let home = self.home_at(offset)?;
        self.live -= 1;
        if self.live != 0 {
            if self.released.is_empty() {
                self.released.resize(self.count.div_ceil(64), 0);
            }
            self.released[offset / 64] |= 1u64 << (offset % 64);
        }
        Some(home)
    }
}

pub(super) type PhysBlocks = std::collections::BTreeMap<usize, PhysBlock>;
pub(super) static PHYS_BLOCKS: std::sync::Mutex<PhysBlocks> = std::sync::Mutex::new(PhysBlocks::new());

/// the next page index handed out (page numbers are not addresses: a block's home is in a
/// sparse window, the coherent one, or – without room there – plain reserved memory)
pub(super) static NEXT_PAGE_INDEX: AtomicUsize = AtomicUsize::new(0);

/// Per-outer-call view-reclaim time and round budget tracked inside `Away` so a multi-page
/// scatter cannot hold `AWAY` across unbounded per-page rounds. Counts only time spent inside
/// `reclaim_views_for_commit` (never wall-clock copying time) and resets on entry-point exit,
/// including error returns.
#[derive(Default)]
pub(super) struct AwayReclaimBudget {
    pub(super) home_drains: super::page_map::HomeDrains,
    pub(super) spent: std::time::Duration,
    pub(super) rounds: u64,
}

const AWAY_RECLAIM_CALL_BUDGET: std::time::Duration = std::time::Duration::from_secs(2);

#[cfg(test)]
thread_local! {
    static AWAY_CALL_BUDGET_OVERRIDE: std::cell::Cell<Option<std::time::Duration>> = const { std::cell::Cell::new(None) };
    pub(super) static LAST_AWAY_RECLAIM_CALL: std::cell::Cell<(u64, std::time::Duration)> =
        const { std::cell::Cell::new((0, std::time::Duration::ZERO)) };
}

#[cfg(test)]
pub(super) struct AwayCallBudgetGuard(Option<std::time::Duration>);

#[cfg(test)]
impl Drop for AwayCallBudgetGuard {
    fn drop(&mut self) {
        AWAY_CALL_BUDGET_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn set_away_call_budget_for_test(limit: std::time::Duration) -> AwayCallBudgetGuard {
    let prev = AWAY_CALL_BUDGET_OVERRIDE.with(|c| c.replace(Some(limit)));
    AwayCallBudgetGuard(prev)
}

#[inline]
pub(super) fn away_call_budget() -> std::time::Duration {
    #[cfg(test)]
    if let Some(d) = AWAY_CALL_BUDGET_OVERRIDE.with(|c| c.get()) {
        return d;
    }
    AWAY_RECLAIM_CALL_BUDGET
}

fn log_away_reclaim_call(rounds: u64, spent: std::time::Duration) {
    if rounds > 0 {
        #[cfg(test)]
        LAST_AWAY_RECLAIM_CALL.with(|c| c.set((rounds, spent)));
        static CALLS: AtomicU64 = AtomicU64::new(0);
        let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            crate::xlog_info!(
                "kernelx: physical-page call reclaimed views in {rounds} round(s), {:.1} ms inside reclaim (call #{n})",
                spent.as_secs_f64() * 1e3
            );
        }
    }
}

/// RAII scope resetting `Away::reclaim` on entry and exit (including error returns) and logging
/// rounds and time spent inside view reclamation at powers of two.
pub(super) struct AwayReclaimScope<'a>(&'a mut Away);

impl<'a> AwayReclaimScope<'a> {
    pub(super) fn begin(away: &'a mut Away) -> Self {
        away.reclaim = AwayReclaimBudget::default();
        Self(away)
    }
}

impl std::ops::Deref for AwayReclaimScope<'_> {
    type Target = Away;
    fn deref(&self) -> &Away {
        self.0
    }
}

impl std::ops::DerefMut for AwayReclaimScope<'_> {
    fn deref_mut(&mut self) -> &mut Away {
        self.0
    }
}

impl Drop for AwayReclaimScope<'_> {
    fn drop(&mut self) {
        let rounds = self.0.reclaim.rounds;
        let spent = self.0.reclaim.spent;
        self.0.reclaim = AwayReclaimBudget::default();
        log_away_reclaim_call(rounds, spent);
    }
}

/// Local RAII reclaim budget for `AWAY`-holding calls where `Option<&Away>` may be `None`
/// (`resolve_physical_pages`). Shares power-of-two logging with `AwayReclaimScope`.
#[derive(Default)]
struct LocalAwayReclaimScope(AwayReclaimBudget);

impl Drop for LocalAwayReclaimScope {
    fn drop(&mut self) {
        log_away_reclaim_call(self.0.rounds, self.0.spent);
    }
}

/// Call `lazy::reclaim_views_for_commit(limit)` while accounting only time spent inside reclaim
/// against `away.reclaim`.
pub(super) fn away_reclaim_once(away: &mut Away, limit: std::time::Duration) -> bool {
    let t0 = std::time::Instant::now();
    let ok = lazy::reclaim_views_for_commit(limit);
    away.reclaim.spent = away.reclaim.spent.saturating_add(t0.elapsed());
    away.reclaim.rounds += 1;
    ok
}

/// Call `lazy::reclaim_views_for_commit_timed(limit, max_wall)` while accounting full elapsed time
/// inside reclaim (including pre-`STATE` wait, since `AWAY` is held throughout) against `away.reclaim`.
pub(super) fn away_reclaim_once_timed(
    away: &mut Away,
    limit: std::time::Duration,
    max_wall: std::time::Duration,
) -> (bool, std::time::Duration) {
    let t0 = std::time::Instant::now();
    let res = lazy::reclaim_views_for_commit_timed(limit, max_wall);
    away.reclaim.spent = away.reclaim.spent.saturating_add(t0.elapsed());
    away.reclaim.rounds += 1;
    res
}

/// Pages mapped away from home: address → page, and page → address.
#[derive(Default)]
pub(super) struct Away {
    pub(super) at: std::collections::BTreeMap<usize, usize>,
    pub(super) page: std::collections::HashMap<usize, usize>,
    /// homes in a sparse window whose pages went away in this call, given back at its end in
    /// runs (`give_back_homes`): one page at a time, a retail game's start took 20 s
    pub(super) gone: std::collections::HashSet<usize>,
    /// homes committed ahead of the pages the call in progress unmaps (`commit_homes_ahead`)
    pub(super) ready: std::collections::HashSet<usize>,
    /// address → the page the title mapped there last. `at` cannot serve: it holds an address
    /// only while the page's bytes are kept there, and when the title maps the same page at a
    /// second address UCL moves the bytes and `move_away` drops the first one – on the console
    /// the page stays mapped there too, and that first address is the pool address the queue's
    /// page-mapping method names.
    /// Submits read it without `AWAY`: who changes it says so first (`title_pages`).
    pub(super) title: title_pages::TitlePages,
    /// coalesced sparse home ranges `[start, end)` that currently hold their own physical page's
    /// live GPU tile (from at-home `map_pages` or own-home `unmap_away`); checked in O(log K) so
    /// a foreign page placed at that address detaches the previous owner's GPU tile without
    /// locking `STATE` per page on normal maps.
    pub(super) own_home_tiles: std::collections::BTreeMap<usize, usize>,
    /// Per-outer-call view-reclaim time/round tracker (reset on every outer `AWAY` call exit).
    pub(super) reclaim: AwayReclaimBudget,
}

impl Away {
    pub(super) fn has_own_home_tile(&self, at: usize) -> bool {
        self.own_home_tiles.range(..=at).next_back().is_some_and(|(_, &end)| at < end)
    }

    pub(super) fn add_own_home_tiles(&mut self, mut start: usize, mut end: usize) {
        if start >= end {
            return;
        }
        if let Some((&s, &e)) = self.own_home_tiles.range(..=start).next_back() {
            if e >= start {
                start = s;
                end = end.max(e);
                self.own_home_tiles.remove(&s);
            }
        }
        let merged: Vec<(usize, usize)> = self.own_home_tiles.range(start..=end).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in merged {
            self.own_home_tiles.remove(&s);
            end = end.max(e);
        }
        self.own_home_tiles.insert(start, end);
    }

    pub(super) fn remove_own_home_tiles(&mut self, start: usize, end: usize) {
        if start >= end || self.own_home_tiles.is_empty() {
            return;
        }
        let first = self
            .own_home_tiles
            .range(..=start)
            .next_back()
            .filter(|(_, &e)| e > start)
            .map(|(&s, _)| s)
            .unwrap_or(start);
        let hit: Vec<(usize, usize)> = self.own_home_tiles.range(first..end).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in hit {
            self.own_home_tiles.remove(&s);
            if s < start {
                self.own_home_tiles.insert(s, start);
            }
            if e > end {
                self.own_home_tiles.insert(end, e);
            }
        }
    }
}
pub(super) static AWAY: std::sync::Mutex<Option<Away>> = std::sync::Mutex::new(None);

/// Active `(ticket, start, end)` VA runs whose OS decommit/release and sparse cleanup are
/// currently executing outside `AWAY`. Any concurrent `AWAY` caller (or VM call) whose target VA
/// or page home overlaps an active run waits until that ticket finishes before mutating or reusing
/// the range, preventing TOCTOU/double-decommit races while keeping disjoint operations lock-free
/// with respect to OS `VirtualFree` latency.
struct PendingDecommitState {
    next_ticket: u64,
    ranges: Vec<(u64, usize, usize)>,
}

static PENDING_DECOMMIT_STATE: std::sync::Mutex<PendingDecommitState> =
    std::sync::Mutex::new(PendingDecommitState { next_ticket: 1, ranges: Vec::new() });
static PENDING_DECOMMIT_DONE: std::sync::Condvar = std::sync::Condvar::new();
static PENDING_DECOMMIT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// Test-only hook invoked once right after `AWAY` is dropped for a deferred decommit/release
    /// while its `PendingDecommitGuard` is still active.
    pub(super) static AFTER_AWAY_DECOMMIT_DROP: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
}

pub(super) struct PendingDecommitGuard(u64);

impl PendingDecommitGuard {
    #[cfg(test)]
    pub(super) fn is_active(&self) -> bool {
        self.0 != 0
    }
}

impl Drop for PendingDecommitGuard {
    fn drop(&mut self) {
        if self.0 != 0 {
            let mut st = PENDING_DECOMMIT_STATE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.ranges.retain(|&(ticket, _, _)| ticket != self.0);
            PENDING_DECOMMIT_COUNT.store(st.ranges.len(), Ordering::Release);
            PENDING_DECOMMIT_DONE.notify_all();
        }
    }
}

/// Register contiguous `[start, end)` ranges as actively decommitting/releasing outside `AWAY`.
/// Must be called while holding `AWAY` (before dropping `AWAY`) so no thread acquiring `AWAY`
/// after observing empty/non-overlapping `PENDING_DECOMMIT_STATE` can miss an in-flight decommit.
pub(super) fn register_pending_decommits(runs: &[(usize, usize)]) -> PendingDecommitGuard {
    if runs.is_empty() {
        return PendingDecommitGuard(0);
    }
    let mut st = PENDING_DECOMMIT_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ticket = st.next_ticket;
    st.next_ticket = st.next_ticket.wrapping_add(1).max(1);
    for &(start, end) in runs {
        if start < end {
            st.ranges.push((ticket, start, end));
        }
    }
    PENDING_DECOMMIT_COUNT.store(st.ranges.len(), Ordering::Release);
    if st.ranges.iter().any(|&(t, _, _)| t == ticket) {
        PendingDecommitGuard(ticket)
    } else {
        PendingDecommitGuard(0)
    }
}

#[inline]
pub(super) fn any_pending_decommits() -> bool {
    PENDING_DECOMMIT_COUNT.load(Ordering::Acquire) != 0
}

pub(super) fn pending_decommit_snapshot() -> Vec<(usize, usize)> {
    if !any_pending_decommits() {
        return Vec::new();
    }
    PENDING_DECOMMIT_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .ranges
        .iter()
        .map(|&(_, s, e)| (s, e))
        .collect()
}

#[inline]
pub(super) fn ranges_overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

#[inline]
pub(super) fn align_page_span(base: usize, len: usize) -> (usize, usize) {
    let lo = base & !(PHYS_PAGE - 1);
    let sum = base.saturating_add(len);
    let hi = if sum > usize::MAX - (PHYS_PAGE - 1) {
        usize::MAX
    } else {
        sum.next_multiple_of(PHYS_PAGE)
    };
    (lo, hi)
}

pub(super) unsafe fn probe_away_range_and_occupant_homes<'a>(
    active: &[(usize, usize)],
    away: Option<&Away>,
    blocks: Option<&'a PhysBlocks>,
    last_block: &mut Option<(usize, &'a PhysBlock)>,
    start: usize,
    end: usize,
    probe_at: bool,
) -> Option<(usize, usize)> {
    let a = away?;
    if start >= end {
        return None;
    }
    for (&at, &old_p) in a.at.range(start..end) {
        if probe_at {
            let at_probe = (at, at.saturating_add(PHYS_PAGE));
            if at_probe.0 < at_probe.1 && active.iter().any(|&r| ranges_overlap(at_probe, r)) {
                return Some(at_probe);
            }
        }
        if let Some(b) = blocks {
            if let Some(old_h) = page_home_cached(b, last_block, old_p) {
                let h_probe = (old_h, old_h.saturating_add(PHYS_PAGE));
                if h_probe.0 < h_probe.1 && active.iter().any(|&r| ranges_overlap(h_probe, r)) {
                    return Some(h_probe);
                }
            }
        }
    }
    None
}

/// Probe `[base, base + len)` aligned to 64 KiB pages AND the physical homes of any `away.at`
/// occupants inside that span against `PENDING_DECOMMIT_STATE`, so `prepare_away_decommit_locked`
/// and `forget_title_mappings_locked` wait before touching any home currently decommitting or
/// releasing outside `AWAY`.
pub(super) unsafe fn find_range_and_away_homes_pending_conflict(
    away: Option<&Away>,
    base: usize,
    len: usize,
) -> Option<(usize, usize)> {
    if len == 0 || !any_pending_decommits() {
        return None;
    }
    let active = pending_decommit_snapshot();
    if active.is_empty() {
        return None;
    }
    let (lo, hi) = align_page_span(base, len);
    if lo < hi && active.iter().any(|&r| ranges_overlap((lo, hi), r)) {
        return Some((lo, hi));
    }
    let blocks = PHYS_BLOCKS.lock().ok();
    let mut last_block = None;
    probe_away_range_and_occupant_homes(
        &active,
        away,
        blocks.as_deref(),
        &mut last_block,
        lo,
        hi,
        false,
    )
}

/// Block until no active deferred decommit/release overlaps `[start, end)`. Caller must hold NO
/// kernelx/sparse locks (`AWAY`, `REGIONS`, `PHYS_BLOCKS`, `STATE`, `LAZY`).
pub(super) fn wait_for_pending_range(start: usize, end: usize) {
    if start >= end || !any_pending_decommits() {
        return;
    }
    let mut st = PENDING_DECOMMIT_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    while st.ranges.iter().any(|&(_, ps, pe)| ps < end && start < pe) {
        st = PENDING_DECOMMIT_DONE
            .wait(st)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

/// Wait on `PendingDecommits` if an external VM call touches `[addr, addr + len)`. Zero-cost
/// single atomic load when no deferred decommit/release is running.
#[inline]
pub(super) fn wait_pending_vm_range(addr: usize, len: usize) {
    if !any_pending_decommits() || addr == 0 || len == 0 {
        return;
    }
    let lo = addr & !0xFFF;
    let sum = addr.saturating_add(len);
    let hi = if sum > usize::MAX - 0xFFF { usize::MAX } else { (sum + 0xFFF) & !0xFFF };
    wait_for_pending_range(lo, hi);
}

/// Acquire `AWAY`, check `find_conflict(away.as_ref())` while holding `AWAY`, and if a conflicting
/// deferred decommit/release is active, drop `AWAY`, sleep until that range completes, and retry.
pub(super) unsafe fn lock_away_waiting_pending<'a>(
    mut find_conflict: impl FnMut(Option<&Away>) -> Option<(usize, usize)>,
) -> std::sync::MutexGuard<'a, Option<Away>> {
    loop {
        let g = AWAY.lock().unwrap();
        if any_pending_decommits() {
            if let Some((ps, pe)) = find_conflict(g.as_ref()) {
                drop(g);
                wait_for_pending_range(ps, pe);
                continue;
            }
        }
        return g;
    }
}

#[cfg(test)]
pub(crate) fn with_away_held<R>(f: impl FnOnce() -> R) -> R {
    let _g = AWAY.lock().unwrap();
    f()
}

#[cfg(test)]
pub(super) static PHYS_HOME_FREE_SCANS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Log once if a title calls `VirtualFree(MEM_RELEASE)` on an address inside a live physical-page
/// block's home range (such as one returned by `MapTitlePhysicalPages(NULL, ...)`).
pub(super) fn log_if_phys_home_free(addr: usize, size: usize, flags: u32) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if addr == 0 || LOGGED.load(Ordering::Relaxed) {
        return;
    }
    // Physical-page homes are never recorded in `TITLE_REGIONS` or `GRAPHICS_RESERVATIONS`; skip
    // walking `PHYS_BLOCKS` for tracked plain and graphics reservations.
    if TITLE_REGIONS.lock().unwrap().contains_key(&addr)
        || GRAPHICS_RESERVATIONS.lock().unwrap().contains_key(&addr)
    {
        return;
    }
    #[cfg(test)]
    PHYS_HOME_FREE_SCANS.fetch_add(1, Ordering::Relaxed);
    let hit = {
        let g = PHYS_BLOCKS.lock().unwrap();
        g.values().find_map(|&PhysBlock { count, live, home, .. }| {
            let len = count * PHYS_PAGE;
            (live > 0 && addr >= home && addr < home.saturating_add(len)).then_some((home, len, live))
        })
    };
    if let Some((home, len, live)) = hit {
        if !LOGGED.swap(true, Ordering::Relaxed) {
            crate::xlog_warn!(
                "kernelx: VirtualFree({addr:#x}, {size:#x}, {flags:#x}) targets live physical-page home block [{home:#x}, {:#x}) ({live} live pages)",
                home + len
            );
        }
    }
}

/// Coalesce dropped physical-page home addresses into contiguous runs and clear their stale
/// `phys_home_tile` entries in `sparse` so a subsequent lazy mapping does not alias an old tile.
unsafe fn forget_dropped_physical_homes(mut homes: Vec<usize>) {
    if homes.is_empty() {
        return;
    }
    homes.sort_unstable();
    homes.dedup();
    let mut run_start = homes[0];
    let mut run_end = run_start.saturating_add(PHYS_PAGE);
    for h in homes.into_iter().skip(1) {
        if h == run_end {
            run_end = run_end.saturating_add(PHYS_PAGE);
        } else {
            crate::hle::d3d12x::sparse::forget_physical_homes(run_start, run_end - run_start);
            run_start = h;
            run_end = h.saturating_add(PHYS_PAGE);
        }
    }
    crate::hle::d3d12x::sparse::forget_physical_homes(run_start, run_end - run_start);
}

/// Drop `title` and `away.at`/`away.page` entries and lazy marks in `[base, base + len)` while
/// `AWAY` is already locked by the caller (e.g. `placeholders::free`, which locks `AWAY` before
/// `REGIONS`).
pub(super) fn forget_title_mappings_locked(held: &mut Option<Away>, base: usize, len: usize) {
    static RELEASED_AWAY_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Some(a) = held.as_mut() {
        let end = base.saturating_add(len);
        let gone = a.title.mapped_in(base, end);
        a.title.remove_all(&gone);
        let dropped: Vec<(usize, usize)> = a.at.range(base..end).map(|(&at, &p)| (at, p)).collect();
        let mut homes_to_forget = Vec::new();
        for (at, page) in dropped {
            a.at.remove(&at);
            if a.page.get(&page) == Some(&at) {
                a.page.remove(&page);
            }
            if !lazy::unmark(at) {
                if let Some(h) = page_home(page) {
                    homes_to_forget.push(h);
                }
            }
            let total = RELEASED_AWAY_PAGES.fetch_add(1, Ordering::Relaxed) + 1;
            if total.is_power_of_two() {
                crate::xlog_info!(
                    "kernelx: {total} physical page(s) dropped without copying home on VirtualFree(MEM_RELEASE) (latest at {at:#x})"
                );
            }
        }
        if base < end {
            a.remove_own_home_tiles(base, end);
        }
        if !homes_to_forget.is_empty() {
            unsafe {
                forget_dropped_physical_homes(homes_to_forget);
            }
        }
    }
}

/// The title released `[base, base + len)` (`VirtualFree` with `MEM_RELEASE` or placeholder
/// release/preserve): clear `title` and drop any `away.at`/`away.page` entries and lazy marks in
/// that range without copying bytes back to physical homes (titles commonly release a range right
/// before freeing its pages; copying gigabytes home in between would hurt console memory).
pub(super) fn forget_title_mappings(base: usize, len: usize) {
    let mut held = unsafe {
        lock_away_waiting_pending(|away| find_range_and_away_homes_pending_conflict(away, base, len))
    };
    forget_title_mappings_locked(&mut held, base, len);
}

/// Result of preparing `AWAY` before a `MEM_DECOMMIT` of `[base, base + len)`.
pub(super) struct DecommitPlan {
    /// Trimmed `(start, len)` to hand to `sparse::decommitted`, `source_decommit`, OS
    /// `MEM_DECOMMIT`, and `lazy::unmark_sparse`. `None` means the entire range lay inside cut
    /// 64 KiB mapped pages that were zeroed in place.
    pub(super) os_range: Option<(usize, usize)>,
    /// True when a partial mapped page at either end was zeroed in place and excluded from the OS
    /// range.
    pub(super) trimmed: bool,
}

#[cfg(test)]
thread_local! {
    pub(super) static FAIL_ZERO_CUT_PROTECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Zero `[cut_lo, cut_hi)` inside a committed mapped physical page without punching an OS hole,
/// upgrading non-writable or guarded committed sub-regions to `PAGE_READWRITE` first.
unsafe fn zero_cut_mapped_range(cut_lo: usize, cut_hi: usize) {
    static PROTECT_FAIL_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut cur = cut_lo;
    while cur < cut_hi {
        let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if mem::VirtualQuery(cur as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)) == 0 || mbi.RegionSize == 0 {
            break;
        }
        let sub_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).min(cut_hi);
        if sub_end <= cur {
            break;
        }
        let sub_len = sub_end - cur;
        if mbi.State == mem::MEM_COMMIT {
            if !read_write(mbi.Protect) {
                let mut old = 0u32;
                let ok = {
                    #[cfg(test)]
                    let injected = FAIL_ZERO_CUT_PROTECT.with(|f| f.replace(false));
                    #[cfg(not(test))]
                    let injected = false;
                    if injected {
                        fnd::SetLastError(fnd::ERROR_ACCESS_DENIED);
                        0
                    } else {
                        mem::VirtualProtect(cur as *mut c_void, sub_len, mem::PAGE_READWRITE, &mut old)
                    }
                };
                if ok == 0 {
                    if !PROTECT_FAIL_LOGGED.swap(true, Ordering::Relaxed) {
                        crate::xlog_warn!(
                            "kernelx: VirtualProtect({cur:#x}, {sub_len:#x}, PAGE_READWRITE) failed while zeroing cut mapped page (err={})",
                            fnd::GetLastError()
                        );
                    }
                    cur = sub_end;
                    continue;
                }
            }
            std::ptr::write_bytes(cur as *mut u8, 0, sub_len);
        }
        cur = sub_end;
    }
}

/// Prepare `AWAY` (already locked by the caller) before `VirtualFree(MEM_DECOMMIT)` on
/// `[base, base + len)`. The rules are those of `prepare_away_decommit`. Views of a page that
/// returns to its home are notified here (`page_placed`); the returned addresses, of pages with
/// no home, are for the caller to pass to `sparse::remapped` once its locks are released (on the
/// placeholder path, after the OS decommit).
pub(super) unsafe fn prepare_away_decommit_locked(
    held: &mut Option<Away>,
    base: usize,
    len: usize,
) -> (DecommitPlan, Vec<usize>) {
    static DECOMMITTED_AWAY_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static DECOMMITTED_CUT_AWAY_PAGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    if len == 0 {
        return (DecommitPlan { os_range: Some((base, 0)), trimmed: false }, Vec::new());
    }
    let raw_start = base & !0xFFF;
    let Some(raw_end) = base.checked_add(len).and_then(|e| e.checked_next_multiple_of(0x1000)) else {
        return (DecommitPlan { os_range: Some((base, len)), trimmed: false }, Vec::new());
    };
    if raw_start >= raw_end {
        return (DecommitPlan { os_range: Some((base, len)), trimmed: false }, Vec::new());
    }

    let mut view_gone: Vec<usize> = Vec::new();
    let mut os_start = raw_start;
    let mut os_end = raw_end;
    let mut trimmed = false;

    if let Some(a) = held.as_mut() {
        let first_p = raw_start & !(PHYS_PAGE - 1);
        let last_p = (raw_end - 1) & !(PHYS_PAGE - 1);
        // True when a committed (non-lazy) physical page currently lives at `addr`, whether
        // recorded in `away.at` or mapped directly at its own home (`away.title` only).
        let is_unmarked_mapped_here = |a: &Away, addr: usize| -> bool {
            if a.at.contains_key(&addr) {
                return !lazy::is_marked(addr);
            }
            if let Some(p) = a.title.get(addr) {
                if !a.page.contains_key(&p) && page_home(p) == Some(addr) {
                    return !lazy::uncommitted(addr);
                }
            }
            false
        };

        // Partial cut on the leading 64 KiB page (or single-page interior range).
        if (raw_start > first_p || raw_end < first_p + PHYS_PAGE)
            && is_unmarked_mapped_here(a, first_p)
        {
            let cut_lo = raw_start;
            let cut_hi = raw_end.min(first_p + PHYS_PAGE);
            zero_cut_mapped_range(cut_lo, cut_hi);
            os_start = (first_p + PHYS_PAGE).min(raw_end);
            trimmed = true;
            let cut = DECOMMITTED_CUT_AWAY_PAGES.fetch_add(1, Ordering::Relaxed) + 1;
            if cut.is_power_of_two() {
                let dropped = DECOMMITTED_AWAY_PAGES.load(Ordering::Relaxed);
                crate::xlog_info!(
                    "kernelx: VirtualFree(MEM_DECOMMIT) on mapped physical pages: {dropped} whole page(s) dropped without copying home, {cut} partial page(s) zeroed in place (latest cut at {first_p:#x})"
                );
            }
        }

        // Partial cut on the trailing 64 KiB page (when distinct from `first_p`).
        if last_p > first_p
            && raw_end < last_p + PHYS_PAGE
            && is_unmarked_mapped_here(a, last_p)
        {
            zero_cut_mapped_range(last_p, raw_end);
            os_end = last_p.max(os_start);
            trimmed = true;
            let cut = DECOMMITTED_CUT_AWAY_PAGES.fetch_add(1, Ordering::Relaxed) + 1;
            if cut.is_power_of_two() {
                let dropped = DECOMMITTED_AWAY_PAGES.load(Ordering::Relaxed);
                crate::xlog_info!(
                    "kernelx: VirtualFree(MEM_DECOMMIT) on mapped physical pages: {dropped} whole page(s) dropped without copying home, {cut} partial page(s) zeroed in place (latest cut at {last_p:#x})"
                );
            }
        }

        // Whole 64 KiB pages remaining inside `[os_start, os_end)`.
        let whole_first = os_start.checked_next_multiple_of(PHYS_PAGE).unwrap_or(os_end);
        let whole_end = os_end & !(PHYS_PAGE - 1);
        if whole_first < whole_end {
            // (in one step: a submit that asks for these pages meanwhile sees all of them or none)
            let mut gone = a.title.mapped_in(whole_first, whole_end);
            gone.retain(|&at| !lazy::is_marked(at));
            a.title.remove_all(&gone);
            let whole_entries: Vec<(usize, usize)> =
                a.at.range(whole_first..whole_end).map(|(&at, &p)| (at, p)).collect();
            let mut homes_to_forget = Vec::new();
            for (at, page) in whole_entries {
                if lazy::is_marked(at) {
                    continue;
                }
                a.at.remove(&at);
                if a.page.get(&page) == Some(&at) {
                    a.page.remove(&page);
                }
                a.remove_own_home_tiles(at, at + PHYS_PAGE);
                let dropped = DECOMMITTED_AWAY_PAGES.fetch_add(1, Ordering::Relaxed) + 1;
                if dropped.is_power_of_two() {
                    let cut = DECOMMITTED_CUT_AWAY_PAGES.load(Ordering::Relaxed);
                    crate::xlog_info!(
                        "kernelx: VirtualFree(MEM_DECOMMIT) on mapped physical pages: {dropped} whole page(s) dropped without copying home, {cut} partial page(s) zeroed in place (latest dropped at {at:#x})"
                    );
                }
                match page_home(page) {
                    Some(h) => {
                        homes_to_forget.push(h);
                        page_placed(page, h, true, false);
                    }
                    None => view_gone.extend(mirrors::place_gone(at, PHYS_PAGE)),
                }
            }
            if !homes_to_forget.is_empty() {
                forget_dropped_physical_homes(homes_to_forget);
            }
        }
    }

    let plan = if !trimmed {
        DecommitPlan { os_range: Some((base, len)), trimmed: false }
    } else if os_start >= os_end {
        DecommitPlan { os_range: None, trimmed: true }
    } else {
        DecommitPlan { os_range: Some((os_start, os_end - os_start)), trimmed: true }
    };
    (plan, view_gone)
}

/// Prepare `AWAY` before `VirtualFree(MEM_DECOMMIT)` on `[base, base + len)` for the sparse,
/// view, and plain/graphics branches:
/// - Any whole 64 KiB mapped page in `[base, base + len)` that is NOT lazily marked drops its
///   `title`/`at`/`page` entries, forgets stale `phys_home_tile` entries, and notifies GPU views
///   before the OS decommit (bytes are lost with the decommit anyway, so `unmap_away`/`move_away`
///   never reads reserved memory later).
/// - Any mapped unmarked 64 KiB page (whether in `away.at` or mapped directly at its own home)
///   cut partially at either end, or containing the whole range, has its decommitted sub-range
///   zeroed in place and excluded from the OS decommit and sparse decommit calls, preserving the
///   invariant that every unmarked mapped page is committed as a whole 64 KiB page.
/// - Lazily marked pages stay untouched.
pub(super) unsafe fn prepare_away_decommit(base: usize, len: usize) -> DecommitPlan {
    let (plan, view_gone) = {
        let mut held = lock_away_waiting_pending(|away| {
            find_range_and_away_homes_pending_conflict(away, base, len)
        });
        prepare_away_decommit_locked(&mut held, base, len)
    };
    if !view_gone.is_empty() {
        crate::hle::d3d12x::sparse::remapped(&view_gone);
    }
    plan
}

/// Whether a physical page is mapped at the page holding `va` away from its home – committed
/// or not yet (`lazy`: a page never used is committed at its first access).
pub fn physical_page_at(va: usize) -> bool {
    AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&(va & !(PHYS_PAGE - 1))))
}

/// Counts the calls that map or unmap physical pages in a GPU view (`mirrors`): what
/// `physical_page_at` says there may have changed.
static GPU_VIEW_MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Generation of the physical-page mappings inside GPU views.
pub fn gpu_view_map_gen() -> u64 {
    GPU_VIEW_MAP_GEN.load(Ordering::Acquire)
}

/// Pages are mapped or unmapped at `va`: a GPU view's mappings changed if it lies in one.
fn note_mapping_at(va: usize) {
    note_mapping_range(va, PHYS_PAGE);
}

/// The address ranges of the last mapping changes inside GPU views with the generation each made
/// (`gpu_view_map_gen`), oldest first, and the newest generation dropped from the front (`0`:
/// none): a reader that has seen generation n looks at the ranges with a later one.
static GPU_VIEW_MAP_LOG: std::sync::Mutex<(u64, std::collections::VecDeque<(u64, usize, usize)>)> = std::sync::Mutex::new((0, std::collections::VecDeque::new()));
const MAP_LOG: usize = 4096;

/// Pages are mapped or unmapped in `[lo, lo + len)`.
pub(super) fn note_mapping_range(lo: usize, len: usize) {
    if len == 0 || (mirrors::source(lo).is_none() && mirrors::source(lo + len - 1).is_none()) {
        return;
    }
    note_gpu_view_change(lo, len);
}

/// What `[lo, lo + len)` of a GPU view shows changed (its mappings, or the view was paired with
/// its CPU view or went): a new generation of `gpu_view_map_gen` with the range in the log.
pub(super) fn note_gpu_view_change(lo: usize, len: usize) {
    let mut g = GPU_VIEW_MAP_LOG.lock().unwrap();
    let gen = GPU_VIEW_MAP_GEN.load(Ordering::Relaxed) + 1;
    g.1.push_back((gen, lo, lo.saturating_add(len)));
    if g.1.len() > MAP_LOG {
        if let Some((dropped, _, _)) = g.1.pop_front() {
            g.0 = dropped;
        }
    }
    GPU_VIEW_MAP_GEN.store(gen, Ordering::Release);
}

/// The ranges whose mappings in GPU views changed after generation `since`, or None when the log
/// no longer has them all.
pub fn gpu_view_map_changes(since: u64) -> Option<Vec<(usize, usize)>> {
    let g = GPU_VIEW_MAP_LOG.lock().unwrap();
    if since < g.0 {
        return None;
    }
    Some(g.1.iter().filter(|e| e.0 > since).map(|e| (e.1, e.2)).collect())
}

/// Page numbers count 4 KiB frames, as on the console: a 64 KiB page's is a multiple of 16 (a retail game
/// packs them shifted right by 4). Index 0 of unified memory is page 16 - 0 means "no page".
pub(super) const FRAMES: usize = PHYS_PAGE >> 12;

pub(super) fn page_number(index: usize) -> usize {
    (index + 1) * FRAMES
}

pub(super) fn page_index(page: usize) -> Option<usize> {
    page.is_multiple_of(FRAMES).then(|| (page / FRAMES).checked_sub(1)).flatten()
}

/// The home address of page `page` inside `blocks` if it belongs to a live allocation.
pub(super) fn page_home_in(blocks: &PhysBlocks, page: usize) -> Option<usize> {
    let index = page_index(page)?;
    let (&first, block) = blocks.range(..=index).next_back()?;
    block.home_at(index - first)
}

/// The cached block is borrowed under the same lock. Always check its bitmap on a hit.
pub(super) fn page_home_cached<'a>(
    blocks: &'a PhysBlocks,
    last: &mut Option<(usize, &'a PhysBlock)>,
    page: usize,
) -> Option<usize> {
    let index = page_index(page)?;
    if let Some((first, block)) = *last {
        if index >= first && index - first < block.count {
            return block.home_at(index - first);
        }
    }
    let (&first, block) = blocks.range(..=index).next_back()?;
    *last = Some((first, block));
    block.home_at(index - first)
}

/// The home address of page `page` if it belongs to a live allocation.
pub(super) fn page_home(page: usize) -> Option<usize> {
    let blocks = PHYS_BLOCKS.lock().ok()?;
    page_home_in(&blocks, page)
}

/// Resolve each 64 KiB page address `first + i * PHYS_PAGE` (`i` in `0..count`) to its
/// immutable physical-page home address (`page_home`) when the title mapped an Xbox physical page
/// there via `MapTitlePhysicalPages` (`Away::title`), or keep the virtual address unchanged
/// otherwise. Two distinct virtual addresses aliasing the same physical page resolve to the exact
/// same key so `vram::Pages` shares their VRAM tiles instead of duplicating video memory.
/// Waits for `AWAY` only when a page call is changing one of these addresses (`title_pages`).
pub fn resolve_title_page_homes(first: usize, count: usize) -> Vec<usize> {
    let mut out = Vec::new();
    resolve_cpu_homes_into(first, count, &mut out, &mut Vec::new());
    out
}

fn resolve_cpu_homes_into(first: usize, count: usize, out: &mut Vec<usize>, hits: &mut Vec<(usize, usize)>) {
    out.clear();
    out.extend((0..count).map(|i| first.saturating_add(i.saturating_mul(PHYS_PAGE))));
    if count == 0 {
        hits.clear();
        return;
    }
    if title_pages::pages_at_into(first, count, false, hits).is_none() {
        let t0 = std::time::Instant::now();
        let _away = match AWAY.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => {
                // Only arm bounded StallHoldGuard while actually blocked on contended `AWAY`.
                let _stall_hold = crate::hle::d3d12x::present::stall_hold();
                AWAY.lock().unwrap()
            }
            Err(std::sync::TryLockError::Poisoned(_)) => AWAY.lock().unwrap(),
        };
        let waited_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        static AWAY_FALLBACKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
        let n = AWAY_FALLBACKS[0].fetch_add(1, Ordering::Relaxed) + 1;
        let total_ns = AWAY_FALLBACKS[1].fetch_add(waited_ns, Ordering::Relaxed).saturating_add(waited_ns);
        if n == 1 || n.is_power_of_two() {
            crate::xlog_info!(
                "kernelx: resolve_title_page_homes waited on AWAY ({n} fallback(s), total {:.1} ms, last {:.2} ms)",
                total_ns as f64 / 1e6,
                waited_ns as f64 / 1e6,
            );
        }
        title_pages::pages_at_into(first, count, true, hits).expect("AWAY held");
    }
    if hits.is_empty() {
        return;
    }
    let Ok(blocks) = PHYS_BLOCKS.lock() else { return };
    let mut last_block = None;
    for &(i, p) in hits.iter() {
        if let Some(home) = page_home_cached(&blocks, &mut last_block, p) {
            out[i] = home;
        }
    }
}

/// Like `resolve_title_page_homes`, also honoring explicit GPU-view page mappings recorded by
/// `CopyPageMappingsBatchX` (`mirrors::shown_pages_at`) when `raw_first != first` (a texture
/// placed inside a GPU view paired with CPU view `first`). An explicitly mapped GPU-view page
/// resolves to its physical page's immutable home; an explicitly unmapped GPU-view page stays
/// unaliased at its GPU-view address rather than aliasing the CPU view.
pub fn resolve_title_page_homes_for(raw_first: usize, first: usize, count: usize) -> Vec<usize> {
    let mut out = Vec::new();
    resolve_homes_into(raw_first, first, count, &mut out, &mut Vec::new());
    out
}

/// Reuse storage within one scan, never a mapping. The resolver resets both
/// vectors for each query. A very large texture must not pin its space for the
/// remainder of the scan, including while later textures wait on page changes.
#[derive(Default)]
pub(crate) struct PageHomeScratch {
    keys: Vec<usize>,
    pairs: Vec<(usize, usize)>,
}

impl PageHomeScratch {
    pub(crate) fn with_homes<T>(
        &mut self,
        raw_first: usize,
        first: usize,
        count: usize,
        use_keys: impl FnOnce(&[usize]) -> T,
    ) -> T {
        if count > 4096 {
            return use_keys(&resolve_title_page_homes_for(raw_first, first, count));
        }
        resolve_homes_into(raw_first, first, count, &mut self.keys, &mut self.pairs);
        use_keys(&self.keys)
    }
}

fn resolve_homes_into(
    raw_first: usize,
    first: usize,
    count: usize,
    out: &mut Vec<usize>,
    pairs: &mut Vec<(usize, usize)>,
) {
    resolve_cpu_homes_into(first, count, out, pairs);
    if count == 0 || raw_first == first || !mirrors::any_mapped() {
        return;
    }
    mirrors::shown_pages_at_into(raw_first, count, pairs);
    if pairs.is_empty() {
        return;
    }
    let Ok(blocks) = PHYS_BLOCKS.lock() else { return };
    let mut last_block = None;
    for &(i, p) in pairs.iter() {
        let raw_addr = raw_first.saturating_add(i.saturating_mul(PHYS_PAGE));
        out[i] = if p != 0 {
            page_home_cached(&blocks, &mut last_block, p).unwrap_or(raw_addr)
        } else {
            raw_addr
        };
    }
}

/// Non-blocking variant of [`resolve_title_page_homes_for`]: returns `None` on lock contention
/// or when a concurrent `AWAY` mutation overlaps `[first, first + count * PHYS_PAGE)` so callers
/// (such as `vram::texture_is_known_unaliased`) fail closed without blocking.
pub(crate) fn try_resolve_title_page_homes_for(
    raw_first: usize,
    first: usize,
    count: usize,
) -> Option<Vec<usize>> {
    let mut out: Vec<usize> = (0..count)
        .map(|i| first.saturating_add(i.saturating_mul(PHYS_PAGE)))
        .collect();
    if count == 0 {
        return Some(out);
    }
    let hits = title_pages::pages_at(first, count, false)?;
    let needs_mirror = raw_first != first && mirrors::any_mapped();
    let shown = if needs_mirror {
        mirrors::try_shown_pages_at(raw_first, count)?
    } else {
        Vec::new()
    };
    if hits.is_empty() && shown.is_empty() {
        return Some(out);
    }
    let blocks = PHYS_BLOCKS.try_lock().ok()?;
    let mut last_block = None;
    for (i, p) in hits {
        if let Some(home) = page_home_cached(&blocks, &mut last_block, p) {
            out[i] = home;
        }
    }
    for (i, p) in shown {
        let raw_addr = raw_first.saturating_add(i.saturating_mul(PHYS_PAGE));
        out[i] = if p != 0 {
            page_home_cached(&blocks, &mut last_block, p).unwrap_or(raw_addr)
        } else {
            raw_addr
        };
    }
    Some(out)
}

/// Non-blocking check whether `[start, end)` overlaps any active `MapTitlePhysicalPages`
/// mapping, `Away` away/pending-home entry, pending decommit, or live `PhysBlock` physical-home
/// allocation. Returns `None` on lock contention or ongoing mutation so callers fail closed.
pub(crate) fn try_range_has_physical_alias_activity(start: usize, end: usize) -> Option<bool> {
    if start >= end {
        return Some(false);
    }
    let (lo, hi) = align_page_span(start, end - start);
    if lo >= hi {
        return Some(false);
    }
    if any_pending_decommits() {
        let st = PENDING_DECOMMIT_STATE.try_lock().ok()?;
        if st.ranges.iter().any(|&(_, ps, pe)| ranges_overlap((lo, hi), (ps, pe))) {
            return Some(true);
        }
    }
    let count = (hi - lo) / PHYS_PAGE;
    if title_pages::try_range_has_mappings(lo, count)? {
        return Some(true);
    }
    {
        let away_g = AWAY.try_lock().ok()?;
        if let Some(away) = away_g.as_ref() {
            if away.at.range(lo..hi).next().is_some()
                || away.gone.iter().any(|&h| h >= lo && h < hi)
                || away.ready.iter().any(|&h| h >= lo && h < hi)
            {
                return Some(true);
            }
        }
    }
    let blocks = PHYS_BLOCKS.try_lock().ok()?;
    for block in blocks.values() {
        if block.live == 0 || block.count == 0 {
            continue;
        }
        let block_end = block.home.saturating_add(block.count.saturating_mul(PHYS_PAGE));
        if block.home < hi && lo < block_end {
            let first_off = lo.saturating_sub(block.home) / PHYS_PAGE;
            let last_off = (hi.min(block_end).saturating_sub(block.home)).div_ceil(PHYS_PAGE).min(block.count);
            if (first_off..last_off).any(|off| block.home_at(off).is_some()) {
                return Some(true);
            }
        }
    }
    Some(false)
}

/// If `[va, va + bytes)` is 64 KiB-aligned and every 64 KiB page in it maps via
/// `MapTitlePhysicalPages` (`Away::title`) to a contiguous run of physical-page homes starting at
/// `home0` (with `home0 != va`), return `Some(home0)`. Used by `vram::ARENAS` so aliased depth
/// buffers share one arena heap.
pub fn resolve_contiguous_physical_home(va: usize, bytes: usize) -> Option<usize> {
    if bytes == 0 || !va.is_multiple_of(PHYS_PAGE) {
        return None;
    }
    let count = bytes.div_ceil(PHYS_PAGE);
    let homes = resolve_title_page_homes(va, count);
    let home0 = *homes.first()?;
    if home0 == va {
        return None;
    }
    let contiguous = homes
        .iter()
        .enumerate()
        .all(|(i, &h)| home0.checked_add(i.saturating_mul(PHYS_PAGE)) == Some(h));
    contiguous.then_some(home0)
}

/// Whether every page of `pages` (at least one) is a physical page allocated now.
pub fn physical_pages_live(pages: &[usize]) -> bool {
    !pages.is_empty() && pages.iter().all(|&p| page_home(p).is_some())
}

/// Whether a home is only reserved until it is used (a sparse window's, or plain memory's –
/// the coherent window is committed as a whole).
pub(super) fn lazy_home(home: usize) -> bool {
    crate::gpu::uma::get().is_none_or(|u| u.is_sparse(home) || !u.contains(home))
}

/// Resolve the live virtual addresses of the physical pages covering `offset..offset+len`.
/// Contiguous uncommitted physical homes are committed in one `VirtualAlloc(MEM_COMMIT)` per run
/// to avoid fragmenting host VM/direct-memory map entries during multi-page DirectStorage writes.
/// Caller must hold `AWAY`.
unsafe fn resolve_physical_pages(away: Option<&Away>, pages: &[usize], offset: usize, len: usize) -> Option<Vec<usize>> {
    if offset >= PHYS_PAGE {
        return None;
    }
    let span = offset.checked_add(len)?;
    let need = span.div_ceil(PHYS_PAGE);
    if pages.len() < need {
        return None;
    }
    let mut resolved = Vec::with_capacity(need);
    let mut to_commit_homes: Vec<(usize, bool)> = Vec::new();
    let mut home_run = StateRun::default();
    for &p in &pages[..need] {
        let home = page_home(p)?;
        let away_at = away.and_then(|a| a.page.get(&p).copied());
        if away_at.is_none() && lazy_home(home) && !committed_page_in(home, &mut home_run) {
            let gpu_visible = away.is_some_and(|a| a.title.contains(home));
            to_commit_homes.push((home, gpu_visible));
        }
        resolved.push((home, away_at));
    }
    if !to_commit_homes.is_empty() {
        to_commit_homes.sort_unstable_by_key(|&(h, _)| h);
        to_commit_homes.dedup_by(|b, a| {
            if a.0 == b.0 {
                a.1 |= b.1;
                true
            } else {
                false
            }
        });
        let mut sparse_runs: Vec<(usize, usize)> = Vec::new();
        let mut resolve_budget = LocalAwayReclaimScope::default();
        let call_budget = away_call_budget();
        let mut i = 0;
        while i < to_commit_homes.len() {
            let start = to_commit_homes[i].0;
            let mut end = start + PHYS_PAGE;
            let mut j = i + 1;
            while j < to_commit_homes.len() && to_commit_homes[j].0 == end {
                end += PHYS_PAGE;
                j += 1;
            }
            let run_len = end - start;
            if !lazy::try_commit_raw(start, run_len) {
                // Fall back page-by-page if the run crosses separate reservation bases or memory is tight.
                for f in i..j {
                    let h = to_commit_homes[f].0;
                    if lazy::commit_or_reclaim_then_ballast_budgeted(
                        h,
                        PHYS_PAGE,
                        Some((call_budget, &mut resolve_budget.0.spent, &mut resolve_budget.0.rounds)),
                    )
                    .is_some()
                    {
                        for &(c, visible) in &to_commit_homes[..f] {
                            if visible && crate::gpu::uma::get().is_some_and(|u| u.is_sparse(c)) {
                                crate::hle::d3d12x::sparse::committed(c, PHYS_PAGE);
                            }
                        }
                        crate::xlog_warn!("physical page: its home {h:#x} could not be committed again");
                        return None;
                    }
                    lazy::unmark_sparse(h, PHYS_PAGE);
                }
            } else {
                lazy::unmark_sparse(start, run_len);
            }
            // Collect contiguous GPU-visible sparse sub-runs for batched `sparse::committed`.
            let mut k = i;
            while k < j {
                if !to_commit_homes[k].1 || !crate::gpu::uma::get().is_some_and(|u| u.is_sparse(to_commit_homes[k].0)) {
                    k += 1;
                    continue;
                }
                let s_start = to_commit_homes[k].0;
                let mut s_end = s_start + PHYS_PAGE;
                k += 1;
                while k < j && to_commit_homes[k].1 && to_commit_homes[k].0 == s_end && crate::gpu::uma::get().is_some_and(|u| u.is_sparse(s_end)) {
                    s_end += PHYS_PAGE;
                    k += 1;
                }
                sparse_runs.push((s_start, s_end - s_start));
            }
            i = j;
        }
        for (s_start, s_len) in sparse_runs {
            crate::hle::d3d12x::sparse::committed(s_start, s_len);
        }
    }
    Some(resolved.into_iter().map(|(home, away_at)| away_at.unwrap_or(home)).collect())
}

unsafe fn find_phys_pages_pending_conflict(away: Option<&Away>, pages: &[usize]) -> Option<(usize, usize)> {
    let active = pending_decommit_snapshot();
    if active.is_empty() || pages.is_empty() {
        return None;
    }
    let blocks = PHYS_BLOCKS.lock().ok();
    let mut last_block = None;
    for &p in pages {
        if let Some(a) = away {
            if let Some(&at) = a.page.get(&p) {
                let probe = (at, at.saturating_add(PHYS_PAGE));
                if active.iter().any(|&r| ranges_overlap(probe, r)) {
                    return Some(probe);
                }
            }
        }
        if let Some(ref b) = blocks {
            if let Some(h) = page_home_cached(b, &mut last_block, p) {
                let probe = (h, h.saturating_add(PHYS_PAGE));
                if active.iter().any(|&r| ranges_overlap(probe, r)) {
                    return Some(probe);
                }
            }
        }
    }
    None
}

/// Copy `dst.len()` bytes starting at `offset` within `pages` (each a 64 KiB physical page
/// number from `AllocateTitlePhysicalPages`). Returns `false` if `offset >= PHYS_PAGE_SIZE`,
/// `pages` is too short, or any page is not a live allocation.
pub unsafe fn read_physical_pages(pages: &[usize], offset: usize, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return offset < PHYS_PAGE;
    }
    let Some(span) = offset.checked_add(dst.len()) else { return false };
    let need = span.div_ceil(PHYS_PAGE);
    if offset >= PHYS_PAGE || pages.len() < need {
        return false;
    }
    let g = lock_away_waiting_pending(|away| find_phys_pages_pending_conflict(away, &pages[..need]));
    let Some(addrs) = resolve_physical_pages(g.as_ref(), pages, offset, dst.len()) else { return false };
    let mut done = 0;
    let mut page_off = offset;
    for addr in addrs {
        let chunk = (PHYS_PAGE - page_off).min(dst.len() - done);
        std::ptr::copy_nonoverlapping((addr + page_off) as *const u8, dst.as_mut_ptr().add(done), chunk);
        done += chunk;
        page_off = 0;
    }
    true
}

/// Copy `src` into `pages` starting at `offset` within the first page. Validates every page
/// before writing so the destination gets all bytes or nothing.
pub unsafe fn write_physical_pages(pages: &[usize], offset: usize, src: &[u8]) -> bool {
    if src.is_empty() {
        return offset < PHYS_PAGE;
    }
    let Some(span) = offset.checked_add(src.len()) else { return false };
    let need = span.div_ceil(PHYS_PAGE);
    if offset >= PHYS_PAGE || pages.len() < need {
        return false;
    }
    let g = lock_away_waiting_pending(|away| find_phys_pages_pending_conflict(away, &pages[..need]));
    let Some(addrs) = resolve_physical_pages(g.as_ref(), pages, offset, src.len()) else { return false };
    let mut done = 0;
    let mut page_off = offset;
    for addr in addrs {
        let chunk = (PHYS_PAGE - page_off).min(src.len() - done);
        page_log::note("DirectStorage write by page number", addr + page_off, 0, chunk);
        std::ptr::copy_nonoverlapping(src.as_ptr().add(done), (addr + page_off) as *mut u8, chunk);
        crate::hle::d3d12x::title_textures::note_known_write(addr + page_off, chunk);
        done += chunk;
        page_off = 0;
    }
    true
}

/// Reserve home storage for `bytes` of title physical pages: sparse UMA first, coherent UMA
/// only when this `Uma` has no sparse windows (so overflow on runtime layouts never eats the
/// coherent window's `KEEP` headroom or creates non-lazy homes), and finally plain
/// `MEM_RESERVE` memory committed on first use (`home_again`).
/// In the sparse windows from window 1 on while they have room (`sparse_alloc_above`): homes are
/// never 32-bit addressed, window 0 is the console's low 4 GiB. A retail game on the Series S
/// profile had 664+ MB of pages (its page numbers) before it made its view heap; with their homes
/// first-fit in window 0, beside the GPU heaps of `UCL_COHERENT_HEAPS=sparse`, the memory it gave
/// the heap was in window 1, which descriptor tables cannot reach (`console_heap::title_memory`),
/// and it stopped on its own breakpoint.
pub(super) unsafe fn alloc_physical_home(u: &crate::gpu::uma::Uma, bytes: usize) -> Option<usize> {
    if let Some((p, _)) = u.sparse_alloc_above(bytes, PHYS_PAGE) {
        return Some(p);
    }
    if !u.has_sparse() {
        if let Some(p) = u.alloc(bytes, PHYS_PAGE) {
            return Some(p as usize);
        }
    }
    let p = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::xlog_info!(
            "AllocateTitlePhysicalPages({}): no room in unified memory – their home is plain memory",
            bytes / PHYS_PAGE
        )
    });
    (p != 0).then_some(p)
}

pub unsafe extern "system" fn AllocateTitlePhysicalPages(_p: HANDLE, _t: u32, num: *mut usize, arr: *mut usize) -> BOOL {
    if num.is_null() || arr.is_null() || *num == 0 {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    let n = *num;
    if super::era32::active() {
        return super::era32::allocate(n, arr);
    }
    let Some(bytes) = n.checked_mul(PHYS_PAGE) else {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };
    let Some(u) = crate::gpu::uma::get() else {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };
    let block = alloc_physical_home(u, bytes);
    let Some(block) = block else {
        crate::xlog_warn!("AllocateTitlePhysicalPages({n}): no room");
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };
    let first = NEXT_PAGE_INDEX.fetch_add(n, Ordering::Relaxed);
    for i in 0..n {
        *arr.add(i) = page_number(first + i);
    }
    PHYS_BLOCKS.lock().unwrap().insert(first, PhysBlock::new(n, block));
    1
}

#[cfg(test)]
thread_local! {
    /// Tests: run once by this thread's next `FreeTitlePhysicalPages`, between the mappings and the blocks.
    pub(super) static BEFORE_BLOCKS_GO: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

// Cumulative counters distinguish partial frees from releases of whole reservations.
// The reported bytes are committed CPU memory returned to the OS, not reserved VA.
static FREE_CALLS: AtomicU64 = AtomicU64::new(0);
static PARTIAL_CALLS: AtomicU64 = AtomicU64::new(0);
static PARTIAL_PAGES: AtomicU64 = AtomicU64::new(0);
static RETURNED_BYTES: AtomicU64 = AtomicU64::new(0);
static PROTECTED_PAGES: AtomicU64 = AtomicU64::new(0);
static FAILED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn log_physical_frees() {
    crate::xlog_info!(
        "kernelx: physical frees calls={} partial_pages={} decommitted_KiB={} protected_pages={} failed_KiB={} partial_calls={}",
        FREE_CALLS.load(Ordering::Relaxed),
        PARTIAL_PAGES.load(Ordering::Relaxed),
        RETURNED_BYTES.load(Ordering::Relaxed) / 1024,
        PROTECTED_PAGES.load(Ordering::Relaxed),
        FAILED_BYTES.load(Ordering::Relaxed) / 1024,
        PARTIAL_CALLS.load(Ordering::Relaxed),
    );
}

// Count committed subranges, including a partially committed 64 KiB page. Query
// once per VM region, not once per 4 KiB page on Wine.
unsafe fn committed_home_bytes(mut at: usize, end: usize) -> Option<usize> {
    let mut bytes = 0;
    while at < end {
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if mem::VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 {
            return None;
        }
        let next = (m.BaseAddress as usize).checked_add(m.RegionSize)?.min(end);
        if next <= at || m.State == mem::MEM_FREE {
            return None;
        }
        if m.State == mem::MEM_COMMIT {
            bytes += next - at;
        }
        at = next;
    }
    Some(bytes)
}

/// Prepare contiguous partial-home `(start, end)` decommit runs under `AWAY` (updating
/// `away.remove_own_home_tiles`), before dropping `AWAY` for the actual OS `VirtualFree` /
/// `VirtualQuery` calls. Adjacent addresses in different `VirtualAlloc` reservations must never
/// share a decommit.
fn collect_partial_home_runs(
    away: &mut Option<Away>,
    mut homes: Vec<(usize, usize)>,
    detached: &std::collections::HashSet<usize>,
) -> Vec<(usize, usize)> {
    PARTIAL_PAGES.fetch_add(homes.len() as u64, Ordering::Relaxed);
    homes.sort_unstable();
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (first, home) in homes {
        if !lazy_home(home)
            || detached.contains(&home)
            || away
                .as_ref()
                .is_some_and(|a| a.at.contains_key(&home) || a.title.contains(home) || a.ready.contains(&home))
        {
            PROTECTED_PAGES.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        if let Some((prev, _, end)) = runs.last_mut() {
            if *prev == first && *end == home {
                *end += PHYS_PAGE;
                continue;
            }
        }
        runs.push((first, home, home + PHYS_PAGE));
    }
    let out: Vec<(usize, usize)> = runs.into_iter().map(|(_, s, e)| (s, e)).collect();
    if let Some(a) = away.as_mut() {
        for &(start, end) in &out {
            a.remove_own_home_tiles(start, end);
        }
    }
    out
}

/// Perform `VirtualQuery` (`committed_home_bytes`), sparse decommit notification, and OS
/// `VirtualFree(MEM_DECOMMIT)` for prepared partial-home runs outside `AWAY` under
/// `PendingDecommitGuard`.
unsafe fn finish_partial_home_runs(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    for &(start, end) in runs {
        let len = end - start;
        let Some(bytes) = committed_home_bytes(start, end) else {
            FAILED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
            continue;
        };
        crate::hle::d3d12x::sparse::forget_physical_homes(start, len);
        if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(start)) {
            crate::hle::d3d12x::sparse::decommitted(start, len);
        }
        if !lazy::unmark_sparse_if_all(start, len) {
            let ok = source_going(start, len, false, || {
                mem::VirtualFree(start as *mut c_void, len, mem::MEM_DECOMMIT)
            });
            lazy::unmark_sparse(start, len);
            if ok != 0 {
                RETURNED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
            } else {
                FAILED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
            }
        }
    }
    memory_changes::note(runs.iter().copied());
}

unsafe fn find_free_pending_conflict(away: Option<&Away>, n: usize, arr: *mut usize) -> Option<(usize, usize)> {
    let active = pending_decommit_snapshot();
    if active.is_empty() || n == 0 {
        return None;
    }
    let blocks = PHYS_BLOCKS.lock().ok()?;
    let mut last_block = None;
    let mut dying_candidates: std::collections::HashMap<usize, (usize, usize, std::collections::HashSet<usize>)> =
        std::collections::HashMap::new();
    for i in 0..n {
        let p = *arr.add(i);
        if let Some(a) = away {
            if let Some(&at) = a.page.get(&p) {
                let probe = (at, at.saturating_add(PHYS_PAGE));
                if active.iter().any(|&r| ranges_overlap(probe, r)) {
                    return Some(probe);
                }
            }
        }
        if let Some(idx) = page_index(p) {
            if let Some(h) = page_home_cached(&blocks, &mut last_block, p) {
                let probe = (h, h.saturating_add(PHYS_PAGE));
                if active.iter().any(|&r| ranges_overlap(probe, r)) {
                    return Some(probe);
                }
            }
            if let Some((&first, block)) = blocks.range(..=idx).next_back() {
                if block.home_at(idx - first).is_some() {
                    let entry = dying_candidates
                        .entry(first)
                        .or_insert_with(|| (block.live, block.home, std::collections::HashSet::new()));
                    entry.2.insert(idx);
                }
            }
        }
    }
    for (first, (live, home, seen)) in dying_candidates {
        if seen.len() >= live {
            if let Some(block) = blocks.get(&first) {
                let block_end = home.saturating_add(block.count * PHYS_PAGE);
                let probe = (home, block_end);
                if active.iter().any(|&r| ranges_overlap(probe, r)) {
                    return Some(probe);
                }
                if let Some(a) = away {
                    for (&at, &foreign_p) in a.at.range(home..block_end) {
                        let f_probe = (at, at.saturating_add(PHYS_PAGE));
                        if active.iter().any(|&r| ranges_overlap(f_probe, r)) {
                            return Some(f_probe);
                        }
                        if let Some(fh) = page_home_cached(&blocks, &mut last_block, foreign_p) {
                            let h_probe = (fh, fh.saturating_add(PHYS_PAGE));
                            if active.iter().any(|&r| ranges_overlap(h_probe, r)) {
                                return Some(h_probe);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

pub unsafe extern "system" fn FreeTitlePhysicalPages(_p: HANDLE, n: usize, arr: *mut usize) -> BOOL {
    if super::era32::active() {
        return super::era32::free(n, arr);
    }
    let Some(u) = crate::gpu::uma::get() else { return 0 };
    if arr.is_null() {
        fnd::SetLastError(fnd::ERROR_INVALID_PARAMETER);
        return 0;
    }
    // (held until mappings & block bookkeeping are updated; actual OS VirtualFree/sparse release
    // runs outside `AWAY` protected by `PendingDecommitGuard`)
    let mut held = lock_away_waiting_pending(|away| find_free_pending_conflict(away, n, arr));
    let mut detached = std::collections::HashSet::new();
    // freed pages mapped elsewhere: that address keeps whatever it holds, the mapping goes
    if let Some(away) = held.as_mut() {
        for i in 0..n {
            if let Some(at) = away.page.remove(&*arr.add(i)) {
                detached.insert(at);
                away.at.remove(&at);
                let _ = lazy::detach_sparse_phys(at);
                lazy::unmark(at);
                note_mapping_at(at);
                page_log::note("page freed while mapped (the address keeps its bytes)", at, 0, *arr.add(i));
            }
            // (those at home too: their home goes with the block)
            crate::hle::d3d12x::sparse::remapped(&mirrors::page_freed(*arr.add(i)));
        }
        // (page numbers are never handed out again: their entries go)
        let freed: std::collections::HashSet<usize> = (0..n).map(|i| *arr.add(i)).collect();
        let removed_ats = away.title.remove_pages(&freed);
        crate::hle::d3d12x::vram::note_physical_remap_pages(&removed_ats);
    }
    #[cfg(test)]
    if let Some(f) = BEFORE_BLOCKS_GO.take() {
        f();
    }
    // Collect blocks whose last page is being freed under `PHYS_BLOCKS`, then drop `PHYS_BLOCKS`
    // before evicting any foreign `away.at` entries inside those blocks (`unmap_away` calls
    // `page_home`, which locks `PHYS_BLOCKS`).
    let mut dying_blocks: Vec<(usize, usize)> = Vec::new();
    let mut partial = Vec::new();
    {
        let mut g = PHYS_BLOCKS.lock().unwrap();
        for i in 0..n {
            let Some(page) = page_index(*arr.add(i)) else { continue };
            let Some((&first, block)) = g.range_mut(..=page).next_back() else { continue };
            let Some(home) = block.release(page - first) else { continue };
            if block.live == 0 {
                dying_blocks.push((block.home, block.count));
                g.remove(&first);
            } else {
                partial.push((first, home));
            }
        }
        if !dying_blocks.is_empty() {
            partial.retain(|(first, _)| g.contains_key(first));
        }
    }
    let is_partial = !partial.is_empty();
    let partial_runs = if is_partial {
        collect_partial_home_runs(&mut held, partial, &detached)
    } else {
        Vec::new()
    };
    let call = FREE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    let sample_partial = is_partial && (PARTIAL_CALLS.fetch_add(1, Ordering::Relaxed) + 1).is_power_of_two();

    let mut dying_ranges: Vec<(usize, usize)> = Vec::with_capacity(dying_blocks.len());
    {
        let mut scope = held.as_mut().map(AwayReclaimScope::begin);
        // Hold `title.changing` covering partial runs and dying-block eviction only while `AWAY`
        // is held so concurrent lock-free readers fall back cleanly until mapping updates finish.
        let partial_changing = scope
            .as_ref()
            .filter(|_| !partial_runs.is_empty())
            .map(|away| away.title.changing(partial_runs.iter().copied()));
        for &(home, count) in &dying_blocks {
            let block_len = count * PHYS_PAGE;
            let block_end = home + block_len;
            dying_ranges.push((home, block_end));
            // (until the block's foreign `away.at` mappings are evicted)
            let _changing = scope.as_ref().map(|away| away.title.changing([(home, block_end)]));
            if let Some(away) = scope.as_deref_mut() {
                let foreign_ats: Vec<usize> = away.at.range(home..block_end).map(|(&at, _)| at).collect();
                if !foreign_ats.is_empty() {
                    if foreign_ats.len() > 1 {
                        commit_homes_ahead(away, foreign_ats.iter().copied());
                    }
                    for at in foreign_ats {
                        away.title.remove(at);
                        unmap_away(away, at, &(0..0));
                    }
                    // `unmap_away` consumes every home `commit_homes_ahead` committed into `ready`,
                    // and `FreeTitlePhysicalPages` never populates `away.gone`.
                    debug_assert!(away.ready.is_empty() && away.gone.is_empty());
                }
                away.remove_own_home_tiles(home, block_end);
            }
        }
        drop(partial_changing);
    }

    let pending_guard = if partial_runs.is_empty() && dying_ranges.is_empty() {
        PendingDecommitGuard(0)
    } else {
        let mut all_pending = Vec::with_capacity(partial_runs.len() + dying_ranges.len());
        all_pending.extend_from_slice(&partial_runs);
        all_pending.extend_from_slice(&dying_ranges);
        register_pending_decommits(&all_pending)
    };
    drop(held);

    #[cfg(test)]
    if pending_guard.0 != 0 {
        if let Some(hook) = AFTER_AWAY_DECOMMIT_DROP.take() {
            hook();
        }
    }

    finish_partial_home_runs(&partial_runs);
    if call.is_power_of_two() || sample_partial {
        log_physical_frees();
    }
    for (home, block_end) in dying_ranges {
        let block_len = block_end - home;
        crate::hle::d3d12x::sparse::forget_physical_homes(home, block_len);
        // (a tile may show a page kept in the block: `source_part`)
        source_going(home, block_len, true, || {
            if u.is_sparse(home) {
                crate::hle::d3d12x::sparse::free(home);
            } else if u.contains(home) {
                u.free(home);
            } else {
                mem::VirtualFree(home as *mut c_void, 0, mem::MEM_RELEASE);
            }
        });
        memory_changes::note([(home, block_end)]);
    }
    drop(pending_guard);
    1
}

/// `BOOL XMemAllocatePhysicalPages(XALLOC_ATTRIBUTES, SIZE_T* count, ULONG64* pages)`: the
/// title physical pages above (64 KiB)
pub unsafe extern "system" fn XMemAllocatePhysicalPages(_attrs: u64, num: *mut usize, arr: *mut u64) -> BOOL {
    AllocateTitlePhysicalPages(std::mem::zeroed(), 0, num, arr as *mut usize)
}

/// `BOOL XMemFreePhysicalPages(SIZE_T count, ULONG64* pages)`
pub unsafe extern "system" fn XMemFreePhysicalPages(n: usize, arr: *mut u64) -> BOOL {
    FreeTitlePhysicalPages(std::mem::zeroed(), n, arr as *mut usize)
}

#[cfg(test)]
pub(crate) fn test_page_home(p: usize) -> Option<usize> {
    page_home(p)
}

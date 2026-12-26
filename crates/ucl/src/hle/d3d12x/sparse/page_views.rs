//! Wine/DXVK page views (`PageViews`), background view-drop worker, view reclaim, and immediate-tile naming.

use super::*;

/// One active or retiring page-view mapping of a 64 KiB CPU page `c` at window GPU address `at`.
/// Deliberately not `Clone` so every created view record is owned by exactly one of `live`,
/// `leaving`, or a `ViewBatch` in `gone`, and dropped at most once.
pub(super) struct View {
    /// GPU virtual address of the window resource tile (`res.GetGPUVirtualAddress() + (w - base)`).
    pub(super) at: u64,
    /// The view returned by `ViewMaker::map`: its Wine direct-memory offset, and the id its one
    /// drop takes.
    pub(super) shown: super::super::page_view::ViewRef,
    /// How often Wine refused to drop it.
    pub(super) refusals: u32,
    /// CPU page address `c` that this view shows.
    #[allow(dead_code)] // Read by GPU-write notices and the periodic page check.
    pub(super) c: usize,
    /// `mirror_link_epoch[w]` when this view was mapped, distinguishing a whole move of the same
    /// page (same epoch) from a remap onto another page (higher epoch).
    pub(super) epoch: u64,
}

/// What the memory report's line about page views says, read under `STATE`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PageViewSample {
    pub(super) live: usize,
    leaving: usize,
    gone: usize,
    dropped: u64,
    refused: u64,
    given_up: u64,
    stopped: bool,
}

impl PageViewSample {
    /// `wine`: Wine's own counters, asked for without `STATE`.
    pub(super) fn line(&self, wine: Result<super::super::page_view::ViewInfo, i32>) -> String {
        let wine = match wine {
            Ok(i) => format!("held_KiB={} orphaned_KiB={} lost={}", i.held_bytes / 1024, i.orphaned_bytes / 1024, i.lost),
            Err(status) => format!("QUERY failed {status:#x}"),
        };
        format!(
            "sparse page views: live={} leaving={} gone={} dropped={} drops_refused={} given_up={} stopped={} wine({wine})",
            self.live, self.leaving, self.gone, self.dropped, self.refused, self.given_up, self.stopped,
        )
    }
}

/// Refusals after which a view is not asked to be dropped any more (after about 2.3 s).
pub(super) const MAX_DROP_REFUSALS: u32 = 9;

/// One unmapped batch of retired page views awaiting completion of `unmapped` on the sparse queue
/// and `behind` across every active/retiring title queue before `ViewMaker::drop_views`.
pub(super) struct ViewBatch {
    pub(super) views: Vec<(usize, View)>,
    /// Inclusive minimum window-tile VA in `views` (`usize::MAX` when empty).
    pub(super) min_w: usize,
    /// Exclusive maximum window-tile end VA (`w + TILE`) in `views` (`0` when empty).
    pub(super) max_w_end: usize,
    /// Sparse queue fence value signalled immediately after `unmap_views`.
    pub(super) unmapped: u64,
    /// How many views in this batch were in `again` when unmapped.
    #[allow(dead_code)] // Read by telemetry counters.
    pub(super) reshown: u32,
    /// Completion marks across title queues (`Behind`, shared with `RetiredTiles`).
    pub(super) behind: Behind,
    #[allow(dead_code)] // Read by telemetry counters (`oldest`).
    pub(super) since: std::time::Instant,
    /// When to ask Wine again, after it refused to drop these views.
    pub(super) retry_at: Option<std::time::Instant>,
}

impl ViewBatch {
    pub(super) fn new(
        views: Vec<(usize, View)>,
        unmapped: u64,
        reshown: u32,
        behind: Behind,
        since: std::time::Instant,
    ) -> Self {
        let mut batch = Self {
            views,
            min_w: usize::MAX,
            max_w_end: 0,
            unmapped,
            reshown,
            behind,
            since,
            retry_at: None,
        };
        batch.recompute_bounds();
        batch
    }

    pub(super) fn recompute_bounds(&mut self) {
        let mut min_w = usize::MAX;
        let mut max_w_end = 0usize;
        for &(w, _) in &self.views {
            if w < min_w {
                min_w = w;
            }
            let end = w.saturating_add(TILE);
            if end > max_w_end {
                max_w_end = end;
            }
        }
        self.min_w = min_w;
        self.max_w_end = max_w_end;
    }

    #[inline]
    pub(super) fn overlaps(&self, lo: usize, hi: usize) -> bool {
        self.min_w < hi && lo < self.max_w_end
    }
}

#[allow(dead_code)] // Telemetry counters read by page-view diagnostics and unit tests.
#[derive(Default, Debug)]
pub(super) struct PageViewCounts {
    pub(super) dropped: u64,
    pub(super) refused_drops: u64,
    /// Views whose drop was refused `MAX_DROP_REFUSALS` times: their memory is kept for good.
    pub(super) leaked_drops: u64,
    pub(super) guard: u64,
    pub(super) registry_pending: u64,
    pub(super) registry_failed: u64,
    #[allow(dead_code)] // Telemetry counters populated as remaining page-view stages land.
    reclaims_asked: u64,
    #[allow(dead_code)]
    reclaims_helped: u64,
    #[allow(dead_code)]
    reclaims_at_limit: u64,
    #[allow(dead_code)]
    reclaims_refused_lease: u64,
    pub(super) good_views_unmapped_by_reclaim: u64,
    pub(super) unmap_calls: u64,
    pub(super) unmap_tiles: u64,
    pub(super) imm_without_tile: u64,
    pub(super) late_pool_readback: u64,
    pub(super) late_pool_dropped_epoch: u64,
    pub(super) moved_with_notice_open: u64,
    pub(super) shown_over_older_gone: u64,
    pub(super) buffer_tiles_left_out: u64,
    pub(super) shown: u64,
    pub(super) reshown_by_worker: u64,
    pub(super) late: u64,
    pub(super) long_waits: u64,
    pub(super) wait_us: u64,
    pub(super) owed_tiles: u64,
    pub(super) owed_us: u64,
    pub(super) moved_no_tile: u64,
    holes_without_tile: u64,
    pub(super) max_empty_us: u64,
    pub(super) mixed: u64,
    pub(super) refused_stopped: u64,
    pub(super) refused_holes: u64,
    pub(super) refused_imm: u64,
    pub(super) refused_state: u64,
    pub(super) refused_coherent: u64,
    pub(super) refused_pool_tile: u64,
    pub(super) refused_tracked_write: u64,
    pub(super) refused_zero_heap: u64,
    pub(super) refused_maker: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MirrorForce {
    /// Normal ask / CPU-write mirror (`fill_later`, `mirror_writes`): respects `mirror_cap` and
    /// the 1 s `short_of_memory()` cooldown.
    Asked,
    /// Owed tile from `again` that could not be shown as a page view (or a batch of buffer /
    /// immediate / `no_source` tiles under `UCL_LOCAL_BUDGET`): bypasses `mirror_cap` and asks for
    /// a new heap past the 1 s cooldown until the first failure in this batch, then uses only
    /// tiles already at hand.
    Owed { allow_new_heap: bool },
    /// Placed buffer, immediate tile, or `no_source` remap when `UCL_LOCAL_BUDGET` is unset:
    /// bypasses `mirror_cap` and always asks for a new heap.
    Always,
}

pub(super) fn batch_mirror_force(budget_active: bool, allow_new_heap: bool) -> MirrorForce {
    if budget_active {
        MirrorForce::Owed { allow_new_heap }
    } else {
        MirrorForce::Always
    }
}

pub(super) fn mirror_tile_must_wait(force: MirrorForce, at_cap: bool, short_of_memory: bool, at_hand: bool) -> bool {
    match force {
        MirrorForce::Asked => at_cap || (short_of_memory && !at_hand),
        MirrorForce::Owed { allow_new_heap } => !allow_new_heap && !at_hand,
        MirrorForce::Always => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewRefuseReason {
    Stopped,
    NotLinked,
    Holes,
    ImmTile,
    HasTileOrView,
    NoWindow,
    CoherentWindow,
    PoolTileOnPage,
    TrackedWritePending,
    NoZeroHeap,
    Maker,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShowOutcome {
    Shown,
    Late,
    Refused(ViewRefuseReason),
}

pub(super) enum MirrorTileChoice {
    Reuse((u32, u32)),
    Fresh { tile: (u32, u32), reused: bool },
}

/// How long the calls for page views of one submit may take together with windows mapped in parts:
/// what Wine waits for the driver in one call (`PS5_VIEWS_PATIENCE`).
const MAP_PATIENCE: std::time::Duration = std::time::Duration::from_millis(50);

/// Per-`State` page-view lifecycle sets, Wine/fake backend, and pre-allocated MAP/DROP scratch buffers.
pub(super) struct PageViews {
    pub(super) maker: Box<dyn super::super::page_view::ViewMaker>,
    /// Window tile `w` -> currently mapped live page view.
    pub(super) live: FxHashMap<usize, View>,
    /// Window tile `w` -> retired page view still mapped in the GPU window until `unmap_views`.
    pub(super) leaving: FxHashMap<usize, View>,
    /// Show no page at a tile while an older view there of another page may still be in use
    /// (`UCL_VIEW_WAIT_OLDER=1`).
    pub(super) wait_older: bool,
    /// Linked window tiles whose view moved/changed and must be shown anew at the next submit.
    pub(super) again: FxHashSet<usize>,
    /// Subset of `again` unmapped outside a submit (stage-2 reclaim) or left late for re-showing.
    pub(super) emptied: FxHashSet<usize>,
    /// Timestamp when each tile entered `emptied` (tracks `counts.max_empty_us`).
    pub(super) emptied_since: FxHashMap<usize, std::time::Instant>,
    /// Unmapped view batches awaiting GPU completion and DROP (`w` can appear in several batches).
    pub(super) gone: VecDeque<ViewBatch>,
    /// Window tile `w` -> sparse queue fence value of its last queued map or unmap.
    pub(super) called: FxHashMap<usize, u64>,
    /// Window tile `w` -> CPU page `c` refused by `maker.map`, kept until `w` unlinks/moves or
    /// `c` is wholly decommitted so writes under pool pressure do not re-ask the maker every submit.
    pub(super) maker_refused: FxHashMap<usize, usize>,
    /// The driver was too busy for a view in this submit. Wine waits for it a little at each call,
    /// so it is not asked again before the next one (`new_submit`).
    pub(super) busy: bool,
    /// With windows mapped in parts: how long this submit's calls to Wine took together. Each may
    /// have waited for the driver, also when it got its views in the end.
    pub(super) map_spent: std::time::Duration,
    /// Permanent stop flag once a queue retirement fails (`QueueCompletionTry::Failed`) or DROP
    /// repeatedly fails as a whole.
    pub(super) stopped: bool,
    /// Consecutive whole-call DROP errors (reset on any `Ok` DROP call).
    pub(super) drop_err_streak: u32,
    /// Total whole-call DROP errors (for power-of-two warning throttling).
    drop_err_total: u64,
    /// Total whole-call MAP errors (for power-of-two warning throttling).
    map_err_total: u64,
    /// Maker-wide backoff deadline after a whole-call DROP error (cleared on `Ok`).
    pub(super) drop_retry_at: Option<std::time::Instant>,
    /// Pre-allocated scratch buffers so `map` and `drop_views` avoid heap allocations on hot/reclaim paths.
    map_reqs: Vec<super::super::page_view::MapReq>,
    map_views: Vec<super::super::page_view::ViewRef>,
    drop_reqs: Vec<super::super::page_view::DropReq>,
    drop_refused: Vec<bool>,
    pub(super) drop_entries: Vec<(usize, View)>,
    pub(super) counts: PageViewCounts,
}

impl PageViews {
    /// A submit begins: Wine may be asked for views again.
    pub(super) fn new_submit(&mut self) {
        self.busy = false;
        self.map_spent = Default::default();
    }

    pub(super) fn new(maker: Box<dyn super::super::page_view::ViewMaker>) -> Self {
        Self {
            maker,
            live: FxHashMap::default(),
            leaving: FxHashMap::default(),
            again: FxHashSet::default(),
            emptied: FxHashSet::default(),
            emptied_since: FxHashMap::default(),
            gone: VecDeque::new(),
            called: FxHashMap::default(),
            maker_refused: FxHashMap::default(),
            wait_older: std::env::var("UCL_VIEW_WAIT_OLDER").is_ok_and(|v| v.trim() == "1"),
            busy: false,
            map_spent: Default::default(),
            stopped: false,
            drop_err_streak: 0,
            drop_err_total: 0,
            map_err_total: 0,
            drop_retry_at: None,
            map_reqs: Vec::with_capacity(super::super::page_view::MAX_BATCH),
            map_views: Vec::with_capacity(super::super::page_view::MAX_BATCH),
            drop_reqs: Vec::with_capacity(super::super::page_view::MAX_BATCH),
            drop_refused: Vec::with_capacity(super::super::page_view::MAX_BATCH),
            drop_entries: Vec::with_capacity(super::super::page_view::MAX_BATCH),
            counts: PageViewCounts::default(),
        }
    }

    /// Put the refused ones of `drop_entries` back into `gone`, to be asked again after a pause
    /// that grows; given up and forgotten after `MAX_DROP_REFUSALS`. An id stays valid until its
    /// drop is done.
    fn keep_refused_drops(&mut self, sparse_fence: &ID3D12Fence) {
        let now = std::time::Instant::now();
        let mut by_refusals: std::collections::BTreeMap<u32, Vec<(usize, View)>> = std::collections::BTreeMap::new();
        for ((w, mut view), refused) in self.drop_entries.drain(..).zip(self.drop_refused.iter()) {
            if *refused {
                view.refusals += 1;
                by_refusals.entry(view.refusals).or_default().push((w, view));
            }
        }
        for (refusals, views) in by_refusals {
            let given_up = refusals >= MAX_DROP_REFUSALS;
            if refusals == 1 || given_up {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    let (n, then) = (views.len(), if given_up { "their memory is kept" } else { "asking again" });
                    crate::xlog_warn!("sparse: page view DROP refused {refusals} time(s) for {n} view(s) - {then}");
                }
            }
            if given_up {
                self.counts.leaked_drops += views.len() as u64;
                continue;
            }
            let mut behind = Behind::new((sparse_fence.clone(), 0), None);
            behind.asked = true;
            let mut batch = ViewBatch::new(views, 0, 0, behind, now);
            batch.retry_at = Some(now + std::time::Duration::from_millis((10u64 << (refusals - 1).min(7)).min(1000)));
            self.gone.push_back(batch);
        }
    }

    /// The older view at `w` of another page that the title's queues may still be at work with:
    /// what they write there late lands in the page shown there next.
    pub(super) fn older_view_in_use(&self, w: usize, epoch: u64) -> Option<&View> {
        self.gone
            .iter()
            .filter(|b| b.overlaps(w, w.saturating_add(TILE)))
            .flat_map(|b| &b.views)
            .find(|(gw, v)| *gw == w && v.epoch != epoch)
            .map(|(_, v)| v)
    }

    pub(super) fn is_settled(&self, w: usize, sparse_done: u64) -> bool {
        match self.called.get(&w).copied() {
            None => true,
            Some(v) => fence_reached(sparse_done, v),
        }
    }

    pub(super) fn record_called(&mut self, ws: &[usize], value: u64) {
        for &w in ws {
            self.called.insert(w, value);
        }
    }

    pub(super) fn mark_emptied(&mut self, w: usize, now: std::time::Instant) {
        let was_empty = self.emptied.is_empty();
        self.emptied.insert(w);
        self.emptied_since.entry(w).or_insert(now);
        if was_empty {
            wake_view_worker_if_global();
        }
    }

    /// Summary appended to the periodic `sparse windows timing:` line when direct page views are
    /// active (`shown`, `late`, `wait_us`, `long_waits`, `owed_tiles`, `max_empty_us`, refusals,
    /// and remap/readback telemetry).
    pub(super) fn timing_summary(&self) -> String {
        let c = &self.counts;
        format!(
            "; page views: live {}, leaving {}, again {}, emptied {}, gone {}, shown {}, reshown {}, dropped {}, late {}, wait_us {}, long_waits {}, owed_tiles {} ({} us), max_empty_us {}, shown_over_older_gone {}, late_pool_readback {} (dropped_epoch {}), refused (holes {}, imm {}, state {}, coherent {}, pool_tile {}, tracked_write {}, zero_heap {}, maker {}, stopped {}), drops refused {} (given up {})",
            self.live.len(),
            self.leaving.len(),
            self.again.len(),
            self.emptied.len(),
            self.gone.len(),
            c.shown,
            c.reshown_by_worker,
            c.dropped,
            c.late,
            c.wait_us,
            c.long_waits,
            c.owed_tiles,
            c.owed_us,
            c.max_empty_us,
            c.shown_over_older_gone,
            c.late_pool_readback,
            c.late_pool_dropped_epoch,
            c.refused_holes,
            c.refused_imm,
            c.refused_state,
            c.refused_coherent,
            c.refused_pool_tile,
            c.refused_tracked_write,
            c.refused_zero_heap,
            c.refused_maker,
            c.refused_stopped,
            c.refused_drops,
            c.leaked_drops,
        )
    }

    pub(super) fn sample(&self) -> PageViewSample {
        PageViewSample {
            live: self.live.len(),
            leaving: self.leaving.len(),
            gone: self.gone.iter().map(|b| b.views.len()).sum(),
            dropped: self.counts.dropped,
            refused: self.counts.refused_drops,
            given_up: self.counts.leaked_drops,
            stopped: self.stopped,
        }
    }

    pub(super) fn prune_called(&mut self, sparse_done: u64) {
        if self.called.len() > 4096 {
            self.called.retain(|_, &mut v| !fence_reached(sparse_done, v));
        }
    }

    pub(super) fn has_active_gone(&self) -> bool {
        if self.stopped {
            self.gone.iter().any(|b| b.behind.asked && !b.behind.failed)
        } else {
            self.gone.iter().any(|b| !b.behind.failed)
        }
    }

    pub(super) fn has_marked_batch(&self) -> bool {
        self.gone.iter().any(|b| b.behind.ready_to_check())
    }

    fn has_unmarked_batch(&self) -> bool {
        self.gone.iter().any(|b| !b.behind.ready_to_check() && !b.behind.failed)
    }

    fn total_views(&self) -> usize {
        self.live.len() + self.leaving.len() + self.gone.iter().map(|b| b.views.len()).sum::<usize>()
    }
}

#[inline]
pub(super) fn fence_reached(done: u64, target: u64) -> bool {
    target != u64::MAX && done != u64::MAX && done >= target
}

/// Pure wait-time policy for the `ucl-view-drops` worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ViewWorkerWait {
    /// All view sets are empty: park on the condition variable until the first view wakes it.
    None,
    /// Wake after the given milliseconds (1 ms request/emptied, 5 ms leaving/gone, 100 ms live only).
    Millis(u64),
}

pub(super) fn view_worker_wait(
    request_open: bool,
    has_emptied: bool,
    has_leaving: bool,
    has_active_gone: bool,
    has_live: bool,
) -> ViewWorkerWait {
    if request_open || has_emptied {
        ViewWorkerWait::Millis(1)
    } else if has_leaving || has_active_gone {
        ViewWorkerWait::Millis(5)
    } else if has_live {
        ViewWorkerWait::Millis(100)
    } else {
        ViewWorkerWait::None
    }
}

/// Zero-allocation coordination between `reclaim_views` callers and the `ucl-view-drops` worker.
/// Leaf lock: `STATE` may be held when briefly locking `mu`, while `mu` is NEVER held when locking
/// `STATE`.
pub(super) struct ViewDropCoord {
    pub(super) mu: Mutex<ViewDropState>,
    pub(super) cv: Condvar,
    pub(super) worker_tid: AtomicU32,
    pub(super) stop: AtomicBool,
    #[cfg(test)]
    pub(super) only_on_request: AtomicBool,
    #[cfg(test)]
    pub(super) stage2_delay_ms: AtomicU64,
    #[cfg(test)]
    pub(super) parked_seq: AtomicU64,
    #[cfg(test)]
    pub(super) request_read_seq: AtomicU64,
}

#[derive(Default)]
pub(super) struct ViewDropState {
    pub(super) wake: bool,
    pub(super) waiters: usize,
    pub(super) allow_stage2_waiters: usize,
    pub(super) state_acquired_seq: u64,
    state_acquired_at: Option<std::time::Instant>,
    drop_seq: u64,
    idle_seq: u64,
    lease_idle_seq: u64,
}

impl ViewDropCoord {
    pub(super) fn new() -> Self {
        Self {
            mu: Mutex::new(ViewDropState::default()),
            cv: Condvar::new(),
            worker_tid: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            #[cfg(test)]
            only_on_request: AtomicBool::new(false),
            #[cfg(test)]
            stage2_delay_ms: AtomicU64::new(25),
            #[cfg(test)]
            parked_seq: AtomicU64::new(0),
            #[cfg(test)]
            request_read_seq: AtomicU64::new(0),
        }
    }

    #[inline]
    fn stage2_delay(&self) -> std::time::Duration {
        #[cfg(test)]
        {
            std::time::Duration::from_millis(self.stage2_delay_ms.load(Ordering::Acquire))
        }
        #[cfg(not(test))]
        {
            std::time::Duration::from_millis(25)
        }
    }

    pub(super) fn wake(&self) {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.wake = true;
        self.cv.notify_all();
    }

    fn is_worker_thread(&self) -> bool {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        tid != 0 && self.worker_tid.load(Ordering::Acquire) == tid
    }
}

/// Whether global `STATE` currently owns `PageViews` (fast atomic gate for `reclaim_views`).
pub(super) static GLOBAL_HAS_PAGE_VIEWS: AtomicBool = AtomicBool::new(false);
/// Never false again: views left behind by a state that was replaced stay mapped.
pub(super) static PAGE_VIEWS_EVER: AtomicBool = AtomicBool::new(false);

/// Whether shaders may write the title's pages in place, through tiles that are views of them. No
/// write watch and no notice (`gpu_wrote`) tells of those writes.
pub(in crate::hle::d3d12x) fn shaders_write_pages() -> bool {
    PAGE_VIEWS_EVER.load(Ordering::Acquire)
}

/// Fast relaxed gate enabling `IMM_TILES` recording when page views are active so normal PC runs
/// neither lock `IMM_TILES` nor retain tile names without a consumer.
pub(super) static IMM_NAMING: AtomicBool = AtomicBool::new(false);
static GLOBAL_VIEW_COORD: OnceLock<Arc<ViewDropCoord>> = OnceLock::new();
pub(super) static GLOBAL_VIEW_WORKER_RUNNING: AtomicBool = AtomicBool::new(false);
static GLOBAL_VIEW_WORKER_START_LOCK: Mutex<()> = Mutex::new(());

#[derive(Default)]
pub(super) struct ImmTiles {
    /// Every GPU-view tile `w` named by an immediate while its view lives (prevents page views
    /// at `w` and deduplicates `fresh`).
    pub(super) all: FxHashSet<usize>,
    /// Newly named tiles waiting to be processed in step 3 of `before_execute_on_with`.
    pub(super) fresh: Vec<usize>,
}

/// Leaf lock (taken alone at command-list recording or under `STATE` in submit step 3).
pub(super) static IMM_TILES: Mutex<Option<ImmTiles>> = Mutex::new(None);
/// Diagnostic counter: `resolve_query_data_x` immediate writes overlapping a live/leaving view
/// (must stay 0 because query resolve targets placed buffers backed by pool tiles).
pub(super) static RESOLVE_QUERY_VIEW_HITS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(in crate::hle::d3d12x) fn imm_naming_enabled() -> bool {
    IMM_NAMING.load(Ordering::Relaxed)
}

/// Pure decision for whether recording an immediate over `[va, va + len)` must name its GPU-view
/// tile(s) in `IMM_TILES`.
#[inline]
pub(in crate::hle::d3d12x) fn should_name_imm_tile(imm_naming: bool, is_view: bool, len: usize) -> bool {
    imm_naming && is_view && len > 0
}

/// Record the 64 KiB GPU-view tile(s) covered by `[va, va + len)` into `IMM_TILES` (deduplicated).
pub(in crate::hle::d3d12x) fn note_imm_tiles(va: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = IMM_TILES.lock().unwrap_or_else(|e| e.into_inner());
    let t = g.get_or_insert_with(ImmTiles::default);
    let end = va.saturating_add(len);
    let mut w = va & !(TILE - 1);
    while w < end {
        if t.all.insert(w) {
            t.fresh.push(w);
        }
        match w.checked_add(TILE) {
            Some(next) => w = next,
            None => break,
        }
    }
}

/// Remove every tile in `[base, base + len)` from `IMM_TILES` before a GPU view reservation is
/// released back to `Uma`, so later reservations reusing the same VA can hold page views again.
pub(crate) fn forget_imm_tiles(base: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = IMM_TILES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(t) = g.as_mut() else { return };
    if t.all.is_empty() && t.fresh.is_empty() {
        return;
    }
    let end = base.saturating_add(len);
    let lo = base & !(TILE - 1);
    t.all.retain(|&w| w < lo || w >= end);
    t.fresh.retain(|&w| w < lo || w >= end);
}

#[allow(dead_code)] // Used by page-view admission and unit tests.
pub(in crate::hle::d3d12x) fn is_imm_tile(w: usize) -> bool {
    let g = IMM_TILES.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref().is_some_and(|t| t.all.contains(&w))
}

/// Diagnostic check for `list_x::resolve_query_data_x`: query resolve targets placed buffers,
/// whose tiles are pool tiles when memory is available (`views_are_apart` enforces disjointness
/// with `mapped`). A hit normally means a placed-buffer tile was left out when pool memory ran
/// out and its window tile kept a page view. Uses `try_lock` so recording never blocks, drops the
/// lock before logging, and warns on the first hit and powers of two without panicking.
pub(super) fn check_resolve_query_not_view_in(state_lock: &Mutex<Option<State>>, va: usize, len: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    let (hits, first_w) = {
        let Ok(g) = state_lock.try_lock() else { return 0 };
        let Some(pv) = g.as_ref().and_then(|s| s.page_views.as_ref()) else { return 0 };
        let end = va.saturating_add(len);
        let mut w = va & !(TILE - 1);
        let mut hits = 0u64;
        let mut first_w = 0usize;
        while w < end {
            if pv.live.contains_key(&w) || pv.leaving.contains_key(&w) {
                if hits == 0 {
                    first_w = w;
                }
                hits += 1;
            }
            match w.checked_add(TILE) {
                Some(next) => w = next,
                None => break,
            }
        }
        (hits, first_w)
    };
    if hits > 0 {
        let prev = RESOLVE_QUERY_VIEW_HITS.fetch_add(hits, Ordering::Relaxed);
        let total = prev.saturating_add(hits);
        if prev == 0 || (prev + 1..=total).any(|k| k.is_power_of_two()) {
            crate::xlog_warn!(
                "sparse: resolve_query_data_x hit {hits} live/leaving page-view tile(s) at {first_w:#x} (total={total}; usually a buffer tile left out under pool memory pressure)"
            );
        }
    }
    hits
}

pub(in crate::hle::d3d12x) fn check_resolve_query_not_view(va: usize, len: usize) {
    let _ = check_resolve_query_not_view_in(&STATE, va, len);
}

pub(super) fn global_view_coord() -> &'static Arc<ViewDropCoord> {
    GLOBAL_VIEW_COORD.get_or_init(|| Arc::new(ViewDropCoord::new()))
}

/// Wake the global `ucl-view-drops` worker when page views are active on global `STATE` and the
/// caller is not already running on the worker thread.
fn wake_view_worker_if_global() {
    if GLOBAL_HAS_PAGE_VIEWS.load(Ordering::Acquire) {
        let coord = global_view_coord();
        if !coord.is_worker_thread() {
            coord.wake();
        }
    }
}

/// Start the process-wide `ucl-view-drops` worker outside any reclaim or memory-failure path.
/// Returns `true` if the worker is running; on spawn failure logs once and returns `false` so
/// page views stay disabled and a later `init` may retry.
pub(super) fn start_global_view_worker() -> bool {
    if GLOBAL_VIEW_WORKER_RUNNING.load(Ordering::Acquire) {
        return true;
    }
    let _guard = GLOBAL_VIEW_WORKER_START_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if GLOBAL_VIEW_WORKER_RUNNING.load(Ordering::Acquire) {
        return true;
    }
    let coord = Arc::clone(global_view_coord());
    #[cfg(test)]
    let injected_fail = tests::FAIL_VIEW_WORKER_SPAWN.with(|c| c.get());
    #[cfg(not(test))]
    let injected_fail = false;
    let spawned = if injected_fail {
        Err(std::io::Error::new(std::io::ErrorKind::OutOfMemory, "injected view worker spawn failure"))
    } else {
        std::thread::Builder::new()
            .name("ucl-view-drops".into())
            .spawn(move || {
                crate::hle::thread_priority::boost_xcl_frame_thread("ucl-view-drops");
                run_view_drop_worker(&STATE, &coord);
            })
    };
    match spawned {
        Ok(_) => {
            GLOBAL_VIEW_WORKER_RUNNING.store(true, Ordering::Release);
            true
        }
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                crate::xlog_warn!("sparse: failed to start ucl-view-drops worker ({e}) – page views disabled");
            });
            false
        }
    }
}

#[cfg(test)]
pub(super) static TEST_INIT_VIEW_MAKER: Mutex<Option<Box<dyn super::super::page_view::ViewMaker>>> = Mutex::new(None);

/// Submit-pass wait limit for `show_pages_with_uma` (250 ms across all steps of one pass).
#[inline]
pub(super) fn view_show_wait_limit() -> std::time::Duration {
    #[cfg(test)]
    if let Some(d) = tests::VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.get()) {
        return d;
    }
    std::time::Duration::from_millis(250)
}

/// Batch size for submit step 5 (`show_again_with_uma`), default `MAX_BATCH` (256).
#[inline]
fn step5_batch_size() -> usize {
    #[cfg(test)]
    if let Some(n) = tests::STEP5_BATCH_SIZE.with(|c| c.get()) {
        return n.max(1);
    }
    super::super::page_view::MAX_BATCH
}

/// Prepare a `State` for publication as global `STATE`: when `page_views` is set, start the
/// background drop worker before taking `STATE`, disabling `page_views` if spawning fails.
pub(super) fn prepare_page_views_for_global(s: &mut State) -> bool {
    if s.page_views.is_none() {
        return false;
    }
    if !start_global_view_worker() {
        s.page_views = None;
        return false;
    }
    true
}

/// One pass of the `ucl-view-drops` worker loop against `state_lock`. Never takes `AWAY` or
/// `REGIONS`, never drops queue references under `STATE`, and returns the next wait interval.
pub(super) unsafe fn view_drop_worker_round(
    state_lock: &Mutex<Option<State>>,
    coord: &ViewDropCoord,
    stage1_started: &mut Option<std::time::Instant>,
) -> ViewWorkerWait {
    let (mut has_request, mut allow_stage2) = {
        let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.wake = false;
        (st.waiters > 0, st.allow_stage2_waiters > 0)
    };
    #[cfg(test)]
    if has_request {
        coord.request_read_seq.fetch_add(1, Ordering::Release);
    }
    #[cfg(test)]
    if !has_request && coord.only_on_request.load(Ordering::Acquire) {
        return ViewWorkerWait::None;
    }
    let is_global = std::ptr::eq(state_lock, &STATE);
    if !has_request && is_global && submit_lock_first() && SUBMITS_WAITING.load(Ordering::Acquire) > 0 {
        return ViewWorkerWait::Millis(1);
    }
    let mut g = if has_request {
        state_lock.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match state_lock.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::WouldBlock) => return ViewWorkerWait::Millis(1),
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        }
    };
    let held = is_global.then(|| holding(Holder::Other));
    if has_request {
        let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
        st.state_acquired_seq = st.state_acquired_seq.wrapping_add(1);
        st.state_acquired_at = Some(std::time::Instant::now());
        has_request = st.waiters > 0;
        allow_stage2 = st.allow_stage2_waiters > 0;
        coord.cv.notify_all();
    }

    let mut dropped = 0usize;
    let mut can_progress_normal = false;
    let mut can_progress_lease = false;
    let wait = if let Some(s) = g.as_mut() {
        if s.page_views.is_some() {
            // Stage 1: unmap only retired tiles that are NOT in `again`, then run `views_pass`.
            let _ = s.flush_views();
            dropped += s.views_pass();

            // Stage 2: only under an active non-lease reclaim request when stage 1 left `gone`
            // empty or the stage-2 delay (25 ms) went by without a drop, unmap `again` tiles too
            // (putting them in `emptied`).
            if dropped == 0 && has_request && allow_stage2 {
                let started = *stage1_started.get_or_insert_with(std::time::Instant::now);
                let run_stage2 = {
                    let pv = s.page_views.as_ref().unwrap();
                    !pv.stopped
                        && !pv.leaving.is_empty()
                        && (pv.gone.is_empty() || started.elapsed() >= coord.stage2_delay())
                };
                if run_stage2 {
                    let n_good = s.flush_views_including_again();
                    if let Some(pv) = s.page_views.as_mut() {
                        pv.counts.good_views_unmapped_by_reclaim += n_good as u64;
                    }
                    dropped += s.views_pass();
                }
            }

            if dropped > 0 || !has_request {
                *stage1_started = None;
            }

            // Re-show settled tiles in `emptied` without making pool tiles or waiting (skipped on
            // a round that just satisfied a reclaim drop so the commit waiter wakes immediately,
            // and handled on the next 1 ms round while `emptied` is non-empty).
            if dropped == 0 {
                let _ = s.show_emptied_settled(crate::gpu::uma::get());
            }

            // Periodic registry check when only `live` views exist so a failed queue retirement is
            // observed before new views keep piling up.
            let check_live_only = {
                let pv = s.page_views.as_ref().unwrap();
                !has_request && !pv.stopped && pv.leaving.is_empty() && pv.gone.is_empty() && !pv.live.is_empty()
            };
            if check_live_only {
                s.poll_registry_for_stopped();
            }

            let fence_lost = super::super::real::fence_completed(&s.fence) == u64::MAX;
            let pv = s.page_views.as_ref().unwrap();
            let has_leaving = !pv.leaving.is_empty();
            let has_marked = pv.has_marked_batch();
            let has_unmarked = pv.has_unmarked_batch();
            let has_active_gone = pv.has_active_gone();
            let has_emptied = !pv.emptied.is_empty();
            let has_live = !pv.live.is_empty();
            if fence_lost {
                can_progress_normal = false;
                can_progress_lease = false;
            } else {
                can_progress_normal = has_marked || (!pv.stopped && (has_leaving || has_unmarked));
                can_progress_lease = has_marked;
            }
            view_worker_wait(has_request && dropped == 0, has_emptied, has_leaving, has_active_gone, has_live)
        } else {
            *stage1_started = None;
            ViewWorkerWait::None
        }
    } else {
        *stage1_started = None;
        ViewWorkerWait::None
    };

    // Publish completion/idle sequences under `coord.mu` BEFORE releasing `STATE` so a waiter that
    // acquires `STATE` afterwards to retire a view cannot receive this older round's idle answer.
    // When `dropped > 0`, clear open waiter counts immediately so a subsequent round cannot run
    // stage 2 for requests that were already served.
    {
        #[cfg(test)]
        assert!(state_lock.try_lock().is_err(), "publish before STATE is released");
        let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
        if dropped > 0 {
            st.drop_seq = st.drop_seq.wrapping_add(1);
            st.waiters = 0;
            st.allow_stage2_waiters = 0;
        } else if has_request {
            if !can_progress_normal {
                st.idle_seq = st.idle_seq.wrapping_add(1);
            }
            if !can_progress_lease {
                st.lease_idle_seq = st.lease_idle_seq.wrapping_add(1);
            }
        }
        coord.cv.notify_all();
    }

    drop(held);
    drop(g);
    wait
}

/// Main loop of `ucl-view-drops` (shared by production global state and isolated test states).
pub(super) fn run_view_drop_worker(state_lock: &Mutex<Option<State>>, coord: &ViewDropCoord) {
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    coord.worker_tid.store(tid, Ordering::Release);
    let mut stage1_started: Option<std::time::Instant> = None;
    while !coord.stop.load(Ordering::Acquire) {
        let wait = unsafe { view_drop_worker_round(state_lock, coord, &mut stage1_started) };
        if coord.stop.load(Ordering::Acquire) {
            break;
        }
        let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
        if st.wake || coord.stop.load(Ordering::Acquire) {
            continue;
        }
        let eff_wait = if st.waiters > 0 { ViewWorkerWait::Millis(1) } else { wait };
        match eff_wait {
            ViewWorkerWait::None => {
                while !st.wake && st.waiters == 0 && !coord.stop.load(Ordering::Acquire) {
                    #[cfg(test)]
                    coord.parked_seq.fetch_add(1, Ordering::Release);
                    st = coord.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }
            ViewWorkerWait::Millis(ms) => {
                let (guard, _) = coord
                    .cv
                    .wait_timeout(st, std::time::Duration::from_millis(ms))
                    .unwrap_or_else(|e| e.into_inner());
                drop(guard);
            }
        }
    }
    coord.worker_tid.store(0, Ordering::Release);
}

pub(crate) fn default_reclaim_hard_cap(limit: std::time::Duration) -> std::time::Duration {
    if limit <= std::time::Duration::from_millis(100) {
        std::time::Duration::from_millis(400)
    } else {
        limit.saturating_add(std::time::Duration::from_millis(300))
    }
}

/// Post a reclaim request to `ucl-view-drops` and wait on `coord.cv` without allocating.
///
/// Returns `(helped, state_wait)` where `helped` is `true` as soon as a pass drops at least one
/// view and `state_wait` is the time spent waiting before the worker acquired `STATE` for this
/// request. Returns `(false, Duration::ZERO)` immediately when called on `ucl-view-drops`, when
/// the calling thread owns `STATE`, or when `limit`/`max_wall` is zero.
///
/// `limit` counts from the moment the worker acquires `STATE`, bounded overall by `max_wall`.
pub(super) fn reclaim_views_in_capped(
    state_lock: &Mutex<Option<State>>,
    coord: &ViewDropCoord,
    limit: std::time::Duration,
    max_wall: std::time::Duration,
) -> (bool, std::time::Duration) {
    if limit.is_zero() || max_wall.is_zero() || coord.is_worker_thread() {
        return (false, std::time::Duration::ZERO);
    }
    if std::ptr::eq(state_lock, &STATE) && state_held_by_current_thread() {
        return (false, std::time::Duration::ZERO);
    }
    let holds_lease = super::super::queue_submit::holding_any();
    let t_start = std::time::Instant::now();
    let hard_deadline = t_start + max_wall;

    let mut st = coord.mu.lock().unwrap_or_else(|e| e.into_inner());
    let drop0 = st.drop_seq;
    let acq0 = st.state_acquired_seq;
    let idle0 = st.idle_seq;
    let lease_idle0 = st.lease_idle_seq;
    st.waiters += 1;
    if !holds_lease {
        st.allow_stage2_waiters += 1;
    }
    st.wake = true;
    coord.cv.notify_all();

    let mut state_deadline: Option<std::time::Instant> = None;
    let mut state_wait: Option<std::time::Duration> = None;
    let mut helped = false;
    loop {
        if state_deadline.is_none() && st.state_acquired_seq != acq0 {
            let acq_t = st.state_acquired_at.unwrap_or_else(std::time::Instant::now);
            state_wait = Some(acq_t.saturating_duration_since(t_start));
            state_deadline = Some(acq_t + limit);
        }
        if st.drop_seq != drop0 {
            helped = true;
            break;
        }
        if holds_lease {
            if st.lease_idle_seq != lease_idle0 {
                break;
            }
        } else if st.idle_seq != idle0 {
            break;
        }
        let now = std::time::Instant::now();
        let eff_deadline = match state_deadline {
            Some(sd) => sd.min(hard_deadline),
            None => hard_deadline,
        };
        let Some(rem) = eff_deadline.checked_duration_since(now).filter(|d| !d.is_zero()) else {
            break;
        };
        let (guard, _) = coord.cv.wait_timeout(st, rem).unwrap_or_else(|e| e.into_inner());
        st = guard;
    }

    if !helped {
        st.waiters = st.waiters.saturating_sub(1);
        if !holds_lease {
            st.allow_stage2_waiters = st.allow_stage2_waiters.saturating_sub(1);
        }
    }
    drop(st);
    let waited = state_wait.unwrap_or_else(|| std::time::Instant::now().saturating_duration_since(t_start));
    (helped, waited)
}

#[cfg(test)]
pub(super) fn reclaim_views_in(
    state_lock: &Mutex<Option<State>>,
    coord: &ViewDropCoord,
    limit: std::time::Duration,
) -> bool {
    reclaim_views_in_capped(state_lock, coord, limit, default_reclaim_hard_cap(limit)).0
}

/// Ask `ucl-view-drops` to reclaim retired page-view memory on global `STATE` up to `limit`
/// counted from worker `STATE` acquisition, bounded overall by `max_wall`. Returns `(helped,
/// state_wait)` so multi-round error-limit loops can exclude pre-`STATE` wait from their 100 ms
/// budget while keeping total wall-clock time within 400 ms. Never takes `LAZY`, `AWAY`, or
/// `REGIONS`, never spawns threads, and never allocates on the waiting side.
pub(crate) fn reclaim_views_timed(
    limit: std::time::Duration,
    max_wall: std::time::Duration,
) -> (bool, std::time::Duration) {
    if state_held_by_current_thread() {
        return (false, std::time::Duration::ZERO);
    }
    #[cfg(test)]
    if let Some(res) = tests::RECLAIM_VIEWS_TIMED_OVERRIDE
        .with(|h| h.borrow_mut().as_mut().map(|f| f(limit, max_wall)))
    {
        return res;
    }
    #[cfg(test)]
    if let Some(recovered) = tests::RECLAIM_VIEWS_OVERRIDE.with(|h| h.borrow_mut().as_mut().map(|f| f(limit))) {
        return (recovered, std::time::Duration::ZERO);
    }
    if !GLOBAL_HAS_PAGE_VIEWS.load(Ordering::Acquire) || !GLOBAL_VIEW_WORKER_RUNNING.load(Ordering::Acquire) {
        return (false, std::time::Duration::ZERO);
    }
    reclaim_views_in_capped(&STATE, global_view_coord(), limit, max_wall)
}

/// Ask `ucl-view-drops` to reclaim retired page-view memory on global `STATE` up to `limit`.
/// Never takes `LAZY`, `AWAY`, or `REGIONS`, never spawns threads, and never allocates on the
/// waiting side.
pub(crate) fn reclaim_views(limit: std::time::Duration) -> bool {
    reclaim_views_timed(limit, default_reclaim_hard_cap(limit)).0
}

/// Leak any page views held by a replaced `State` (0 drops, one log line) so direct memory is
/// never freed underneath GPU buffers belonging to the older device state.
pub(super) fn leak_views_on_replace(old: &mut Option<State>) -> usize {
    let Some(s) = old.as_mut() else { return 0 };
    let Some(pv) = s.page_views.take() else { return 0 };
    let n = pv.total_views();
    if n > 0 {
        crate::xlog_warn!(
            "sparse: state replaced with {n} active/retiring page view(s) ({} live, {} leaving, {} in gone) – leaking them without DROP",
            pv.live.len(),
            pv.leaving.len(),
            pv.gone.iter().map(|b| b.views.len()).sum::<usize>()
        );
        std::mem::forget(pv);
    }
    n
}

/// What the tiles over CPU views did, for the timing line
#[derive(Default, Debug)]
pub(super) struct MirrorCounts {
    /// the most tiles with video memory at once
    pub(super) peak: usize,
    /// tiles filled whole from their CPU view, and the bytes of their committed pages
    pub(super) fills: u64,
    pub(super) fill_bytes: u64,
    /// tiles refused for `mirror_cap` or for want of video memory (each once until it has some)
    pub(super) refused: u64,
    /// tiles whose video memory went back (their CPU view decommitted, or the view gone)
    pub(super) given_back: u64,
    /// pages that were not committed in a CPU view, written since and asked about again
    pub(super) rechecks: u64,
    /// after-execute readback chunks skipped because the title queue had not waited past the
    /// tile's `not_before` fence value (GPU-view tiles vs own sparse tiles)
    pub(super) early_copy_view: u64,
    pub(super) early_copy_own: u64,
    /// immediates stored into a linked CPU view whose GPU-view tile had no mapped entry
    pub(super) imm_without_tile: u64,
    /// immediates left out on landing because their tile had no live backing or changed
    pub(super) imm_dropped: u64,
}

/// Diagnostics of the GPU-view tiles, all off unless set: `UCL_VIEW_KEEP=1` (a tile over a CPU
/// view keeps its video memory once filled, within `mirror_cap`), `UCL_VIEW_POISON=1` (or a
/// 32-bit pattern, `0x…`: what a tile of the windows without video memory reads instead of zeros,
/// `State::poison_windows`) and `UCL_VIEW_STATS=1`. Any of them logs `view_stats_line` every 2 s.
pub(super) struct ViewSwitches {
    pub(super) keep: bool,
    pub(super) poison: Option<u32>,
    pub(super) stats: bool,
}

pub(super) fn view_switches() -> &'static ViewSwitches {
    static ON: std::sync::OnceLock<ViewSwitches> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty() && v != "0");
        let (keep, poison) = (var("UCL_VIEW_KEEP").is_some(), poison_pattern(var("UCL_VIEW_POISON").as_deref()));
        ViewSwitches { keep, poison, stats: keep || poison.is_some() || var("UCL_VIEW_STATS").is_some() }
    })
}

/// The poison pattern of `UCL_VIEW_POISON` (set, not "0"): a NaN as a float, a wild index or count
/// as an integer, or the pattern given in hex.
pub(super) fn poison_pattern(v: Option<&str>) -> Option<u32> {
    let v = v?;
    match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok().filter(|&p| p != 0),
        None => Some(0x7FC0_DEAD),
    }
}

/// Whether a tile over a CPU view whose video memory would go back keeps it mapped where it is
/// (`UCL_VIEW_KEEP`): while the tiles with video memory and kept, this one among them, are within
/// the cap.
pub(super) fn keep_view_tile(keep: bool, held: usize, cap: usize) -> bool {
    keep && held <= cap
}

/// The bucket of a tile that got video memory again `submits` after it went: 0-1, 2-8, 9-64, more.
pub(super) fn back_bucket(submits: u64) -> usize {
    match submits {
        0..=1 => 0,
        2..=8 => 1,
        9..=64 => 2,
        _ => 3,
    }
}

/// What the GPU-view diagnostics count (`ViewSwitches`; nothing while they are off but submits).
#[derive(Default, Debug)]
pub(super) struct ViewDiag {
    pub(super) keep: bool,
    pub(super) stats: bool,
    /// submits so far (`before_execute_on`)
    pub(super) submits: u64,
    /// tiles kept mapped that would have gone back (`UCL_VIEW_KEEP`)
    pub(super) kept: u64,
    /// tile given back or kept → the submit then, until it gets video memory again
    pub(super) left_at: FxHashMap<usize, u64>,
    /// tiles that got video memory again, by submits since they went (`back_bucket`), and the
    /// bytes of their committed pages filled again
    pub(super) back: [u64; 4],
    pub(super) back_bytes: u64,
    /// submits that left tiles asked for waiting (`later`, `asks`) for a later one
    pub(super) deferred: u64,
}

/// Tiles of GPU views asked for (`map_mirror` queued them), while `ViewSwitches::stats`.
pub(super) static VIEW_ASKED: AtomicU64 = AtomicU64::new(0);

/// `view_stats`: [asked, filled, given back, kept, back 0-1, 2-8, 9-64, more, bytes back, submits,
/// deferred] so far, then [with video memory, kept mapped, waiting, refused] now.
pub(super) const VS: usize = 15;
pub(super) const VS_NOW: usize = 11;

/// tiles over CPU views asked for taken in at a time, and refused ones tried again at a submit at
/// most (`State::map_mirrors`); the rest wait for the next one
pub(super) const MIRROR_ASKS_MAX: usize = 4096;

/// Committed pages of the CPU views filled into tiles given video memory at a submit at most
/// (`UCL_MIRROR_FILL_MB`, 256 MB by default; at least a page; with 16 MB a close-up's mesh
/// data was asked for at a submit and drawn with part of it still unfilled, as shards and
/// slabs on the heads of a title's characters): the fills are hashed and go
/// through the staging ring on the title's submitting thread, with the state's lock held.
pub(super) fn fill_pages() -> usize {
    static PAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("UCL_MIRROR_FILL_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(256);
        (mb.saturating_mul(1 << 20) / PAGE).max(1)
    })
}

/// Default tight-VRAM budget threshold (6 GiB) below which GPU view mirror windows (`v4..v6`)
/// apply an automatic LRU eviction cap on native Windows (`!under_wine()`).
/// Resolve the GPU view mirror LRU eviction cap (in 64 KiB tiles; `0` = unbounded) from
/// `UCL_VIEW_MIRROR_CAP_MB`.
/// - Defaults to `0` (OFF / opt-in only) everywhere: `gpu_view_demand` uses a TLS hot-hit cache and
///   re-executed command lists/bundles do not re-run `gpu_view_demand`, so proactive eviction without
///   explicit opt-in could unmap a live bound tile on the same submit.
/// - Explicit `UCL_VIEW_MIRROR_CAP_MB=0|off|false` disables the cap (`0`).
/// - Explicit positive integer MiB enables opt-in LRU eviction at that cap in tiles.
pub(super) fn parse_view_mirror_cap_tiles(
    env: Option<&str>,
    _under_wine: bool,
    _local_vram_budget: Option<u64>,
) -> usize {
    if let Some(raw) = env.map(str::trim).filter(|s| !s.is_empty()) {
        if raw == "0" || raw.eq_ignore_ascii_case("off") || raw.eq_ignore_ascii_case("false") {
            return 0;
        }
        if let Ok(mb) = raw.parse::<usize>() {
            return if mb == 0 { 0 } else { (mb.saturating_mul(1 << 20) / TILE).max(1) };
        }
    }
    0
}

/// Target tile count after cold LRU eviction when `mirrored > cap` (~87.5% of `cap`, e.g. 448 MiB
/// for a 512 MiB cap, giving hysteresis so steady-state mirrors do not thrash every submit).
pub(super) fn view_mirror_evict_target(cap: usize) -> usize {
    if cap == 0 {
        return 0;
    }
    let target = cap.saturating_mul(7) / 8;
    if cap > 1 { target.min(cap - 1) } else { 0 }
}

/// Resolved `UCL_VIEW_MIRROR_CAP_MB` cap in tiles for `dev` (`0` = unbounded / opt-in off).
pub(super) fn view_mirror_cap_for(_dev: &ID3D12Device) -> usize {
    let env = std::env::var("UCL_VIEW_MIRROR_CAP_MB").ok();
    parse_view_mirror_cap_tiles(env.as_deref(), crate::util::under_wine(), None)
}

/// Video memory for tiles over CPU views at most, in tiles (`UCL_MIRROR_MB`, 4096 MB by default):
/// a GPU view covers the whole of a 24 GB CPU reservation, and the card is mostly in use already.
pub(super) fn mirror_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("UCL_MIRROR_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(4096);
        mb.saturating_mul(1 << 20) / TILE
    })
}

/// What the GPU has at a tile of a view window (`tiles_seen`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::hle::d3d12x) enum TileSeen {
    #[default]
    Unknown,
    /// no memory: reads give zeros, writes are lost
    Nothing,
    /// the title's own page
    Page,
    /// a page of the title, but not the one asked about
    OtherPage,
    /// video memory of UCL's, filled from the title's page
    Copy,
}

/// What the GPU has at each window tile `w`, asked about the CPU page `c` (`(w, c)`).
pub(in crate::hle::d3d12x) fn tiles_seen(tiles: &[(usize, usize)]) -> Vec<TileSeen> {
    let g = lock_state();
    let Some(s) = g.as_ref() else { return vec![TileSeen::Unknown; tiles.len()] };
    tiles.iter().map(|&(w, c)| s.tile_seen(w, c)).collect()
}

impl State {
    pub(super) fn tile_seen(&self, w: usize, c: usize) -> TileSeen {
        let view = self.page_views.as_ref().and_then(|pv| pv.live.get(&w).or_else(|| pv.leaving.get(&w)));
        match view {
            Some(v) if v.c == c => TileSeen::Page,
            Some(_) => TileSeen::OtherPage,
            None if self.mapped.contains_key(&w) => TileSeen::Copy,
            None => TileSeen::Nothing,
        }
    }

    #[inline]
    pub(super) fn is_view_live_or_leaving(&self, w: usize) -> bool {
        self.page_views
            .as_ref()
            .is_some_and(|pv| pv.live.contains_key(&w) || pv.leaving.contains_key(&w))
    }

    #[inline]
    pub(super) fn in_live_or_again(&self, w: usize) -> bool {
        self.page_views
            .as_ref()
            .is_some_and(|pv| pv.live.contains_key(&w) || pv.again.contains(&w))
    }

    #[inline]
    pub(super) fn has_view_or_again(&self, w: usize) -> bool {
        self.page_views
            .as_ref()
            .is_some_and(|pv| pv.live.contains_key(&w) || pv.leaving.contains_key(&w) || pv.again.contains(&w))
    }

    /// Debug/test invariant check: every tile `w` is in at most one of pool memory
    /// (`mapped`, `parked`, `kept`), `live`, or `leaving`; every `w` in `again` is linked and in
    /// neither `live` nor `mapped`; `emptied` is a subset of `again`.
    #[cfg(any(debug_assertions, test))]
    pub(super) fn views_are_apart(&self) {
        let Some(pv) = self.page_views.as_ref() else { return };
        for &w in pv.live.keys() {
            assert!(
                !self.mapped.contains_key(&w)
                    && !self.parked.contains_key(&w)
                    && !self.kept.contains_key(&w)
                    && !pv.leaving.contains_key(&w),
                "page view invariant violated for live tile {w:#x}"
            );
        }
        for &w in pv.leaving.keys() {
            assert!(
                !self.mapped.contains_key(&w)
                    && !self.parked.contains_key(&w)
                    && !self.kept.contains_key(&w)
                    && !pv.live.contains_key(&w),
                "page view invariant violated for leaving tile {w:#x}"
            );
        }
        for &w in &pv.again {
            assert!(
                self.mirror_src.contains_key(&w) && !pv.live.contains_key(&w) && !self.mapped.contains_key(&w),
                "page view invariant violated for again tile {w:#x}"
            );
        }
        for &w in &pv.emptied {
            assert!(pv.again.contains(&w), "emptied tile {w:#x} is not in again");
        }
    }

    /// Probe runtime page-view enablement (`UCL_VIEW_ALIAS=1`, Wine ABI v1, `rbq`, no keep/poison)
    /// and attach `PageViews` when allowed.
    pub(super) unsafe fn try_enable_runtime_page_views(&mut self, sw: &ViewSwitches) {
        let mut maker = super::super::page_view::try_new_wine_maker(self.rbq.is_some(), sw.keep, sw.poison.is_some());
        #[cfg(test)]
        if maker.is_none() {
            maker = TEST_INIT_VIEW_MAKER.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        if let Some(maker) = maker {
            if !self.enable_page_views(maker) {
                crate::xlog_warn!("sparse: page views disabled because Tier-1 zero heap could not be created");
            }
        }
    }

    /// Attach `PageViews` to this `State` after verifying Tier-2+ safe NULL reads or pre-creating
    /// the Tier-1 shared zero heap so `unmap_views` never allocates or waits under `STATE`.
    pub(super) unsafe fn enable_page_views(&mut self, maker: Box<dyn super::super::page_view::ViewMaker>) -> bool {
        if !null_tiles_read_zero(&self.dev) && self.poison.is_none() && !self.ensure_zero_heap() {
            return false;
        }
        self.page_views = Some(PageViews::new(maker));
        true
    }

    /// Move `w` from `live` to `leaving` (bookkeeping only; wakes the drop worker when idle).
    /// Never returns from `leaving` to `live`.
    pub(super) fn retire_view(&mut self, w: usize) {
        let Some(pv) = self.page_views.as_mut() else { return };
        let was_quiet = pv.leaving.is_empty() && !pv.has_active_gone();
        if let Some(view) = pv.live.remove(&w) {
            crate::hle::kernelx::page_log::page_view(view.c, w, crate::hle::kernelx::page_log::ViewStep::Leaving);
            pv.leaving.insert(w, view);
            if was_quiet {
                wake_view_worker_if_global();
            }
        }
    }

    /// Single entry point for unmapping retiring page views (`leaving` -> `gone`): groups by window,
    /// sends one `unmap_tiles` call per window and one `signal()`, records `called[w]`, bumps
    /// `mapping_epoch`, marks any `again` tiles in `emptied`, and pushes one `ViewBatch` into
    /// `gone`. Tier-2+ NULL-zero reads or a pre-created Tier-1 `zero_heap` must already hold before
    /// any view is mapped. Returns how many tiles were unmapped.
    pub(super) unsafe fn unmap_views(&mut self, ws: &[usize]) -> usize {
        if ws.is_empty() || self.page_views.is_none() {
            return 0;
        }
        let mut taken: Vec<(usize, View)> = Vec::new();
        {
            let pv = self.page_views.as_mut().unwrap();
            for &w in ws {
                if let Some(view) = pv.leaving.remove(&w) {
                    taken.push((w, view));
                }
            }
        }
        if taken.is_empty() {
            return 0;
        }
        debug_assert!(
            null_tiles_read_zero(&self.dev) || self.zero_heap.is_some() || self.poison.is_some(),
            "page views require Tier-2+ safe NULL reads or a pre-created Tier-1 zero heap before unmap_views"
        );
        let mut by_window: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &(w, _) in &taken {
            if let Some(wi) = self.window_index(w) {
                by_window.entry(wi).or_default().push(w);
            }
        }
        let mut unmap_calls = 0u64;
        for (wi, ts) in by_window {
            let (b, r) = (self.windows[wi].0, self.windows[wi].1.clone());
            TILE_WORK[2].fetch_add(ts.len() as u64, Ordering::Relaxed);
            self.unmap_tiles(&r, b, &ts);
            unmap_calls += 1;
        }
        self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
        if !self.signal() {
            let _ = self.signal();
        }
        let unmapped = self.value;
        let count = taken.len();
        let fence = self.fence.clone();
        let pv = self.page_views.as_mut().unwrap();
        let was_quiet = pv.leaving.is_empty() && !pv.has_active_gone();
        let mut reshown = 0u32;
        let now = std::time::Instant::now();
        for &(w, _) in &taken {
            pv.called.insert(w, unmapped);
            if pv.again.contains(&w) {
                pv.mark_emptied(w, now);
                reshown = reshown.saturating_add(1);
            }
        }
        pv.counts.unmap_calls += unmap_calls;
        pv.counts.unmap_tiles += count as u64;
        pv.gone.push_back(ViewBatch::new(
            taken,
            unmapped,
            reshown,
            Behind::new((fence, unmapped), None),
            std::time::Instant::now(),
        ));
        if was_quiet {
            wake_view_worker_if_global();
        }
        count
    }

    /// Retire every view in `ws`, remove each `w` from `again` and `emptied`, and immediately unmap
    /// those now in `leaving`. Does nothing (no GPU call, no signal) when none had a view.
    pub(super) unsafe fn no_views_at(&mut self, ws: &[usize]) {
        if ws.is_empty() || self.page_views.is_none() {
            return;
        }
        let mut to_unmap: Vec<usize> = Vec::new();
        {
            let pv = self.page_views.as_mut().unwrap();
            for &w in ws {
                if let Some(view) = pv.live.remove(&w) {
                    crate::hle::kernelx::page_log::page_view(view.c, w, crate::hle::kernelx::page_log::ViewStep::Leaving);
                    pv.leaving.insert(w, view);
                }
                pv.again.remove(&w);
                pv.emptied.remove(&w);
                pv.emptied_since.remove(&w);
                if pv.leaving.contains_key(&w) {
                    to_unmap.push(w);
                }
            }
        }
        if !to_unmap.is_empty() {
            let _ = self.unmap_views(&to_unmap);
        }
    }

    /// Step 3 of `before_execute_on_with`: take every newly named immediate tile in `IMM_TILES.fresh`
    /// belonging to this `State`'s windows and replace any page view with a pool tile BEFORE the
    /// list executes so late GPU immediates cannot overwrite the title's CPU cell directly. If no
    /// pool tile can be obtained, unmap any view at `w` immediately (`no_views_at`), insert `w` in
    /// `refused`, and log/count it.
    pub(super) unsafe fn flush_imm_tiles(&mut self) {
        if self.page_views.is_none() {
            return;
        }
        let fresh: Vec<usize> = {
            let mut g = IMM_TILES.lock().unwrap_or_else(|e| e.into_inner());
            let Some(t) = g.as_mut() else { return };
            if t.fresh.is_empty() {
                return;
            }
            let mut mine = Vec::new();
            t.fresh.retain(|&w| {
                if self.window_index(w).is_some() {
                    mine.push(w);
                    false
                } else {
                    true
                }
            });
            mine
        };
        let budget_active = super::super::vram::local_budget_enabled();
        let mut allow_new_heap = true;
        for w in fresh {
            let Some(&c) = self.mirror_src.get(&w) else {
                continue;
            };
            if self.mapped.contains_key(&w) {
                continue;
            }
            let holes = self.holes_now(&[c])[0];
            if !self.imm_tile(w, c, holes, batch_mirror_force(budget_active, allow_new_heap)) {
                allow_new_heap = false;
                self.no_views_at(&[w]);
                self.refused.insert(w);
                if let Some(pv) = self.page_views.as_mut() {
                    pv.counts.imm_without_tile += 1;
                    let n = pv.counts.imm_without_tile;
                    if n.is_power_of_two() {
                        crate::xlog_warn!(
                            "sparse: immediate on GPU-view tile {w:#x} got no pool tile ({n} total) – unmapped view and deferred to refused"
                        );
                    }
                }
            }
        }
        #[cfg(debug_assertions)]
        self.views_are_apart();
    }

    /// Collect deduplicated `(window_va, c_va, len)` write notices for every range in sorted
    /// non-overlapping `merged` that may have written into a page view:
    /// - `live[w]` and `leaving[w]`
    /// - `mirror_src[w]` for every linked `w` with no pool tile in `mapped` (covering moved
    ///   `live`/`leaving`, `again`/`emptied`, `later`, and `refused`)
    /// - every view of `w` in every `gone` batch with `batch.unmapped > ran_behind` (walking `gone`
    ///   once per submit and binary-searching each view in `merged`), plus differing `mirror_src[w]`.
    pub(super) fn collect_view_write_notes(
        &self,
        merged: &[(usize, usize)],
        ran_behind: u64,
    ) -> Vec<(usize, usize, usize)> {
        #[inline]
        fn visit_tile_overlaps(
            merged: &[(usize, usize)],
            merged_lo: usize,
            merged_hi: usize,
            w: usize,
            mut on_hit: impl FnMut(usize, usize, usize),
        ) {
            let tile_end = w.saturating_add(TILE);
            if w >= merged_hi || tile_end <= merged_lo {
                return;
            }
            let mut idx = merged.partition_point(|&(a, n)| a.saturating_add(n) <= w);
            while idx < merged.len() {
                let (a, n) = merged[idx];
                if a >= tile_end {
                    break;
                }
                let lo = a.max(w);
                let hi = a.saturating_add(n).min(tile_end);
                if hi > lo {
                    on_hit(lo, lo - w, hi - lo);
                }
                idx += 1;
            }
        }

        let Some(pv) = self.page_views.as_ref() else {
            return Vec::new();
        };
        if merged.is_empty() {
            return Vec::new();
        }
        let mut merged_lo = usize::MAX;
        let mut merged_hi = 0usize;
        for &(a, n) in merged {
            if n > 0 {
                if a < merged_lo {
                    merged_lo = a;
                }
                let end = a.saturating_add(n);
                if end > merged_hi {
                    merged_hi = end;
                }
            }
        }
        if merged_hi <= merged_lo {
            return Vec::new();
        }
        let mut notes: Vec<(usize, usize, usize)> = Vec::new();
        let mut seen: Option<FxHashSet<(usize, usize, usize)>> = None;
        let mut push_note = |w_va: usize, c_va: usize, len: usize| {
            if len == 0 {
                return;
            }
            let item = (w_va, c_va, len);
            if let Some(set) = seen.as_mut() {
                if set.insert(item) {
                    notes.push(item);
                }
            } else if notes.is_empty() {
                notes.push(item);
            } else if notes[0] != item {
                let mut set = FxHashSet::default();
                set.insert(notes[0]);
                set.insert(item);
                seen = Some(set);
                notes.push(item);
            }
        };

        // 1) `live`, `leaving`, and any linked tile without a pool tile in `mapped`.
        //    Pick the smaller iteration side: small write ranges walk tiles of `merged`, while
        //    large write ranges walk the smaller active maps via O(log R) range binary search.
        let active_len = pv.live.len() + pv.leaving.len() + self.mirror_src.len();
        if active_len > 0 {
            let mut merged_tiles = 0usize;
            for &(a, n) in merged {
                if n > 0 {
                    let first_t = a & !(TILE - 1);
                    let last_t = a.saturating_add(n - 1) & !(TILE - 1);
                    merged_tiles = merged_tiles.saturating_add((last_t - first_t) / TILE + 1);
                    if merged_tiles > active_len {
                        break;
                    }
                }
            }
            if merged_tiles <= active_len {
                let has_live = !pv.live.is_empty();
                let has_leaving = !pv.leaving.is_empty();
                let has_mirror = !self.mirror_src.is_empty();
                for &(a, n) in merged {
                    let mut at = 0usize;
                    while at < n {
                        let cur = a + at;
                        let w = cur & !(TILE - 1);
                        let chunk = (n - at).min((w + TILE) - cur);
                        let off = cur - w;
                        if has_live {
                            if let Some(v) = pv.live.get(&w) {
                                push_note(cur, v.c + off, chunk);
                            }
                        }
                        if has_leaving {
                            if let Some(v) = pv.leaving.get(&w) {
                                push_note(cur, v.c + off, chunk);
                            }
                        }
                        // Probe `mirror_src` before `mapped` so non-mirrored sparse tiles skip
                        // probing the much larger `mapped` table.
                        if has_mirror {
                            if let Some(&ms) = self.mirror_src.get(&w) {
                                if !self.mapped.contains_key(&w) {
                                    push_note(cur, ms + off, chunk);
                                }
                            }
                        }
                        at += chunk;
                    }
                }
            } else {
                for (&w, v) in &pv.live {
                    visit_tile_overlaps(merged, merged_lo, merged_hi, w, |lo, off, len| {
                        push_note(lo, v.c + off, len);
                    });
                }
                for (&w, v) in &pv.leaving {
                    visit_tile_overlaps(merged, merged_lo, merged_hi, w, |lo, off, len| {
                        push_note(lo, v.c + off, len);
                    });
                }
                for (&w, &ms) in &self.mirror_src {
                    if w < merged_hi && w.saturating_add(TILE) > merged_lo && !self.mapped.contains_key(&w) {
                        visit_tile_overlaps(merged, merged_lo, merged_hi, w, |lo, off, len| {
                            push_note(lo, ms + off, len);
                        });
                    }
                }
            }
        }

        // 2) Walk `gone` ONCE per submit, rejecting disjoint batches in O(1) via `[min_w, max_w_end)`
        //    before looking up each overlapping view in sorted `merged` ranges.
        for b in &pv.gone {
            if b.unmapped <= ran_behind || !b.overlaps(merged_lo, merged_hi) {
                continue;
            }
            for &(w, ref view) in &b.views {
                visit_tile_overlaps(merged, merged_lo, merged_hi, w, |lo, off, len| {
                    push_note(lo, view.c + off, len);
                    if let Some(&ms) = self.mirror_src.get(&w) {
                        if ms != view.c {
                            push_note(lo, ms + off, len);
                        }
                    }
                });
            }
        }
        notes
    }

    /// Emit immediate `title_textures::gpu_wrote` notices for any page views overlapping
    /// `[va, va + len)` during synchronous `readback_now`.
    pub(super) fn notify_views_in_range(&self, va: usize, len: usize) {
        if len == 0 || self.page_views.is_none() {
            return;
        }
        let notes = self.collect_view_write_notes(&[(va, len)], 0);
        for &(_, c_va, n) in &notes {
            super::super::title_textures::gpu_wrote(c_va, n);
        }
    }

    /// Final step of `readback_now_locked`: emit write notices for any overlapping page views and
    /// read back `[va, va + len)` synchronously with `gpu_written = false`.
    pub(super) unsafe fn finish_readback_now(&mut self, va: usize, len: usize) -> Vec<RbJob> {
        self.notify_views_in_range(va, len);
        self.readback_ranges(&[(va, len)], false)
    }

    /// Unmap all `leaving` views that are NOT in `again` (no limit).
    pub(super) unsafe fn flush_views(&mut self) -> usize {
        let Some(pv) = self.page_views.as_ref() else { return 0 };
        if pv.leaving.is_empty() {
            return 0;
        }
        let ws: Vec<usize> = pv.leaving.keys().copied().filter(|w| !pv.again.contains(w)).collect();
        if ws.is_empty() {
            return 0;
        }
        self.unmap_views(&ws)
    }

    /// Stage-2 reclaim flush: unmap all remaining `leaving` views, including those in `again`
    /// (putting them into `emptied` so the drop worker can show them again once settled).
    pub(super) unsafe fn flush_views_including_again(&mut self) -> usize {
        let Some(pv) = self.page_views.as_ref() else { return 0 };
        if pv.leaving.is_empty() {
            return 0;
        }
        let ws: Vec<usize> = pv.leaving.keys().copied().collect();
        self.unmap_views(&ws)
    }

    /// Admit and create page views for `cands` (`(window_tile, cpu_tile, holes)`), checking every
    /// admission condition, waiting up to `*wait_budget` on the sparse fence for unsettled `called`
    /// values, and batching `ViewMaker::map` calls up to `MAX_BATCH` (256).
    ///
    /// Takes `uma` explicitly so tests can pass a standalone `Uma` (coherent window refusal).
    /// A shown tile is inserted into `live` and removed from `again`, `emptied`, and `refused`.
    pub(super) unsafe fn show_pages_with_uma(
        &mut self,
        cands: &[(usize, usize, u16)],
        wait_budget: &mut std::time::Duration,
        uma: Option<&crate::gpu::uma::Uma>,
    ) -> Vec<ShowOutcome> {
        let mut outcomes = vec![ShowOutcome::Refused(ViewRefuseReason::Stopped); cands.len()];
        if cands.is_empty() || self.page_views.is_none() {
            return outcomes;
        }
        let stopped = self.page_views.as_ref().unwrap().stopped;
        if stopped {
            let pv = self.page_views.as_mut().unwrap();
            pv.counts.refused_stopped += cands.len() as u64;
            return outcomes;
        }

        // Snapshot immediate-named flags in one leaf lock hold across the batch.
        let is_imm: Vec<bool> = {
            let g = IMM_TILES.lock().unwrap_or_else(|e| e.into_inner());
            match g.as_ref() {
                Some(t) if !t.all.is_empty() => cands.iter().map(|&(w, _, _)| t.all.contains(&w)).collect(),
                _ => vec![false; cands.len()],
            }
        };

        // Snapshot whether an older tracked write (pre-after-execute, preparing/publishing, or
        // queued in `imm_jobs`/`rb_jobs`) still targets any candidate tile under a prior link epoch.
        let older_tracked_write: Vec<bool> = {
            let rq = self.readbacks.lock().unwrap();
            if rq.in_flight_writes.is_empty()
                && rq.imm_jobs.is_empty()
                && rq.rb_jobs.is_empty()
                && rq.untracked_write_min_epoch.is_empty()
            {
                vec![false; cands.len()]
            } else {
                cands
                    .iter()
                    .map(|&(w, _, _)| {
                        let cur_epoch = self.mirror_link_epoch.get(&w).copied().unwrap_or(0);
                        rq.has_older_tracked_write(w, cur_epoch)
                    })
                    .collect()
            }
        };

        let mut eligible: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(cands.len());
        let mut seen_w: FxHashSet<usize> = FxHashSet::default();
        for (idx, ((&(w, c, holes), &imm), &older_write)) in cands
            .iter()
            .zip(is_imm.iter())
            .zip(older_tracked_write.iter())
            .enumerate()
        {
            if self.mirror_src.get(&w) != Some(&c) {
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::NotLinked);
                continue;
            }
            if holes != 0 {
                self.page_views.as_mut().unwrap().counts.refused_holes += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::Holes);
                continue;
            }
            if imm {
                self.page_views.as_mut().unwrap().counts.refused_imm += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::ImmTile);
                continue;
            }
            let has_view_or_tile = self.mapped.contains_key(&w)
                || self.parked.contains_key(&w)
                || self.kept.contains_key(&w)
                || self.is_view_live_or_leaving(w)
                || !seen_w.insert(w);
            if has_view_or_tile {
                self.page_views.as_mut().unwrap().counts.refused_state += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::HasTileOrView);
                continue;
            }
            let Some(wi) = self.window_index(w) else {
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::NoWindow);
                continue;
            };
            if uma.is_some_and(|u| u.is_committed(c)) {
                self.page_views.as_mut().unwrap().counts.refused_coherent += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::CoherentWindow);
                continue;
            }
            let has_pool_on_page = self.mapped.get(&c).is_some_and(|e| e.src == 0)
                || self.mirrors.get(&c).is_some_and(|ws| ws.iter().any(|&w2| self.mapped.contains_key(&w2)));
            if has_pool_on_page {
                self.page_views.as_mut().unwrap().counts.refused_pool_tile += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::PoolTileOnPage);
                continue;
            }
            if older_write {
                self.page_views.as_mut().unwrap().counts.refused_tracked_write += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::TrackedWritePending);
                continue;
            }
            if !self.tile_open(w) {
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::NoWindow);
                continue;
            }
            let (win_base, ref res) = self.windows[wi];
            let at = res.GetGPUVirtualAddress() + (w - win_base) as u64;
            eligible.push((idx, w, c, at));
        }

        if eligible.is_empty() {
            return outcomes;
        }

        // Tier 1 requires the shared zero heap before any view is mapped so unmap never uses the
        // driver's shared writable zero block or allocates under memory pressure.
        if !null_tiles_read_zero(&self.dev) && self.zero_heap.is_none() && self.poison.is_none() && !self.ensure_zero_heap() {
            let pv = self.page_views.as_mut().unwrap();
            for &(idx, _, _, _) in &eligible {
                pv.counts.refused_zero_heap += 1;
                outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::NoZeroHeap);
            }
            return outcomes;
        }

        // Wait on the sparse queue fence up to remaining `*wait_budget` for the highest finite
        // `called[w]` among eligible candidates so freshly unmapped tiles settle before MAP.
        let mut sparse_done = super::super::real::fence_completed(&self.fence);
        let max_target = {
            let pv = self.page_views.as_ref().unwrap();
            eligible
                .iter()
                .filter_map(|&(_, w, _, _)| pv.called.get(&w).copied())
                .filter(|&v| v != u64::MAX && !fence_reached(sparse_done, v))
                .max()
                .unwrap_or(0)
        };
        if max_target > 0 && !wait_budget.is_zero() {
            let (_, waited) = self.wait_for_duration(max_target, *wait_budget);
            *wait_budget = wait_budget.saturating_sub(waited);
            let pv = self.page_views.as_mut().unwrap();
            pv.counts.wait_us += waited.as_micros() as u64;
            if waited > std::time::Duration::from_millis(20) {
                pv.counts.long_waits += 1;
                let n = pv.counts.long_waits;
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_warn!(
                        "sparse: show_pages waited {:.1} ms for sparse fence {max_target} (long wait #{n})",
                        waited.as_secs_f64() * 1000.0
                    );
                }
            }
            sparse_done = super::super::real::fence_completed(&self.fence);
        }

        let mut to_map: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(eligible.len());
        {
            let pv = self.page_views.as_mut().unwrap();
            for item in eligible {
                let epoch = self.mirror_link_epoch.get(&item.1).copied().unwrap_or(0);
                if let Some(old) = pv.older_view_in_use(item.1, epoch) {
                    static SEEN: AtomicU64 = AtomicU64::new(0);
                    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
                    let wait = pv.wait_older;
                    if n <= 200 || n.is_power_of_two() {
                        crate::xlog_info!(
                            "sparse: GPU view tile {:#x} goes from page {:#x} to {:#x} while the title's queues may still use the old view (#{n}, {})",
                            item.1,
                            old.c,
                            item.2,
                            if wait { "waits" } else { "goes on" }
                        );
                    }
                    if wait {
                        pv.counts.late += 1;
                        outcomes[item.0] = ShowOutcome::Late;
                        continue;
                    }
                }
                if pv.is_settled(item.1, sparse_done) {
                    to_map.push(item);
                } else {
                    pv.counts.late += 1;
                    outcomes[item.0] = ShowOutcome::Late;
                }
            }
        }

        let was_empty = {
            let pv = self.page_views.as_ref().unwrap();
            pv.live.is_empty() && pv.leaving.is_empty() && !pv.has_active_gone()
        };

        for chunk in to_map.chunks(super::super::page_view::MAX_BATCH) {
            let pv = self.page_views.as_mut().unwrap();
            if pv.busy {
                pv.counts.late += chunk.len() as u64;
                for &(idx, ..) in chunk {
                    outcomes[idx] = ShowOutcome::Late;
                }
                continue;
            }
            let mut reqs = std::mem::take(&mut pv.map_reqs);
            let mut made = std::mem::take(&mut pv.map_views);
            reqs.clear();
            made.clear();
            for &(_, _, c, at) in chunk {
                reqs.push(super::super::page_view::MapReq { cpu: c, at, bytes: TILE });
            }
            let since = self.parts.is_some().then(std::time::Instant::now);
            // (the first call of a submit may wait for the driver, `MAP_PATIENCE` at most: the
            // others do not wait at all)
            let res = if since.is_some() && !pv.map_spent.is_zero() {
                pv.maker.map_at_once(&reqs, &mut made)
            } else {
                pv.maker.map(&reqs, &mut made)
            };
            if let (Some(since), Some(parts)) = (since, &self.parts) {
                let took = since.elapsed();
                parts.note_time(super::super::view_parts::Took::Views, took);
                pv.map_spent += took.max(std::time::Duration::from_nanos(1));
                // (the rest of this submit's views come with the next one)
                pv.busy |= pv.map_spent >= MAP_PATIENCE;
            }
            match res {
                Ok(()) => {
                    for (&(idx, w, c, at), &shown) in chunk.iter().zip(made.iter()) {
                        if shown.made() {
                            let cur_epoch = self.mirror_link_epoch.get(&w).copied().unwrap_or(0);
                            let w_end = w.saturating_add(TILE);
                            if pv.gone.iter().any(|b| b.overlaps(w, w_end) && b.views.iter().any(|(gw, v)| *gw == w && v.epoch != cur_epoch)) {
                                pv.counts.shown_over_older_gone += 1;
                            }
                            pv.live.insert(w, View { at, shown, refusals: 0, c, epoch: cur_epoch });
                            crate::hle::kernelx::page_log::page_view(c, w, crate::hle::kernelx::page_log::ViewStep::Made);
                            pv.again.remove(&w);
                            pv.emptied.remove(&w);
                            pv.maker_refused.remove(&w);
                            if let Some(since) = pv.emptied_since.remove(&w) {
                                let us = since.elapsed().as_micros() as u64;
                                pv.counts.max_empty_us = pv.counts.max_empty_us.max(us);
                            }
                            self.refused.remove(&w);
                            pv.counts.shown += 1;
                            outcomes[idx] = ShowOutcome::Shown;
                        } else if shown == super::super::page_view::ViewRef::BUSY {
                            // (nothing is wrong with the page: it is asked for again, not remembered)
                            pv.counts.late += 1;
                            pv.busy = true;
                            outcomes[idx] = ShowOutcome::Late;
                        } else {
                            pv.maker_refused.insert(w, c);
                            pv.counts.refused_maker += 1;
                            outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::Maker);
                        }
                    }
                    if made.len() < chunk.len() {
                        for &(idx, w, c, _) in &chunk[made.len()..] {
                            pv.maker_refused.insert(w, c);
                            pv.counts.refused_maker += 1;
                            outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::Maker);
                        }
                    }
                }
                Err(status) => {
                    pv.map_err_total += 1;
                    let total = pv.map_err_total;
                    if total == 1 || total.is_power_of_two() {
                        crate::xlog_warn!(
                            "sparse: page view MAP failed with NTSTATUS {:#x} for {} tile(s) (total={total}) – falling back to pool tiles",
                            status as u32,
                            chunk.len()
                        );
                    }
                    pv.counts.refused_maker += chunk.len() as u64;
                    for &(idx, w, c, _) in chunk {
                        pv.maker_refused.insert(w, c);
                        outcomes[idx] = ShowOutcome::Refused(ViewRefuseReason::Maker);
                    }
                }
            }
            reqs.clear();
            made.clear();
            pv.map_reqs = reqs;
            pv.map_views = made;
        }

        if was_empty && !self.page_views.as_ref().unwrap().live.is_empty() {
            wake_view_worker_if_global();
        }

        #[cfg(any(debug_assertions, test))]
        self.views_are_apart();
        outcomes
    }

    /// Step 5 of `before_execute_on_with`: empty `emptied` and process all of `again` in batches
    /// (default 256) with no count limit. Each batch unmaps its tiles still in `leaving`, queries
    /// `holes_now`, drops all-hole tiles (`0xFFFF`) from `again` while keeping their link, calls
    /// `show_pages_with_uma`, and backs any `Late` or `Refused` tile with an owed pool tile
    /// (`MirrorForce::Owed`, at most one new-heap failure recovery per submit, never charging
    /// `fill_pages`). A `Late` tile that gets no pool tile stays in `again` + `emptied` (not
    /// `refused`); a `Refused` tile that gets no pool tile leaves `again` and enters `refused`.
    pub(super) unsafe fn show_again_with_uma(
        &mut self,
        wait_budget: &mut std::time::Duration,
        uma: Option<&crate::gpu::uma::Uma>,
    ) {
        let mut all_again: Vec<usize> = {
            let Some(pv) = self.page_views.as_mut() else { return };
            pv.emptied.clear();
            if pv.again.is_empty() {
                return;
            }
            pv.again.iter().copied().collect()
        };
        all_again.sort_unstable();
        let batch_size = step5_batch_size();
        let mut owed_allow_new_heap = true;

        for chunk in all_again.chunks(batch_size) {
            let leaving_in_chunk: Vec<usize> = {
                let pv = self.page_views.as_ref().unwrap();
                chunk.iter().copied().filter(|w| pv.leaving.contains_key(w)).collect()
            };
            if !leaving_in_chunk.is_empty() {
                let _ = self.unmap_views(&leaving_in_chunk);
            }

            let mut linked: Vec<(usize, usize)> = Vec::with_capacity(chunk.len());
            for &w in chunk {
                if self.mapped.contains_key(&w) || self.page_views.as_ref().is_some_and(|pv| pv.live.contains_key(&w)) {
                    let pv = self.page_views.as_mut().unwrap();
                    pv.again.remove(&w);
                    pv.emptied.remove(&w);
                    pv.emptied_since.remove(&w);
                    continue;
                }
                if let Some(&c) = self.mirror_src.get(&w) {
                    linked.push((w, c));
                } else {
                    let pv = self.page_views.as_mut().unwrap();
                    pv.again.remove(&w);
                    pv.emptied.remove(&w);
                    pv.emptied_since.remove(&w);
                }
            }
            if linked.is_empty() {
                continue;
            }

            let holes = self.holes_now(&linked.iter().map(|&(_, c)| c).collect::<Vec<_>>());
            let mut cands: Vec<(usize, usize, u16)> = Vec::with_capacity(linked.len());
            for ((w, c), h) in linked.into_iter().zip(holes) {
                if h == 0xFFFF {
                    let pv = self.page_views.as_mut().unwrap();
                    pv.again.remove(&w);
                    pv.emptied.remove(&w);
                    pv.emptied_since.remove(&w);
                    self.refused.remove(&w);
                } else {
                    cands.push((w, c, h));
                }
            }
            if cands.is_empty() {
                continue;
            }

            let outcomes = self.show_pages_with_uma(&cands, wait_budget, uma);
            for ((w, c, h), outcome) in cands.into_iter().zip(outcomes) {
                match outcome {
                    ShowOutcome::Shown => {}
                    ShowOutcome::Late => {
                        self.page_views.as_mut().unwrap().again.insert(w);
                        let t_owed = std::time::Instant::now();
                        if self.new_mirror(w, c, h, MirrorForce::Owed { allow_new_heap: owed_allow_new_heap }) {
                            let pv = self.page_views.as_mut().unwrap();
                            pv.counts.owed_tiles += 1;
                            pv.counts.owed_us += t_owed.elapsed().as_micros() as u64;
                        } else {
                            owed_allow_new_heap = false;
                            let pv = self.page_views.as_mut().unwrap();
                            pv.again.insert(w);
                            pv.mark_emptied(w, std::time::Instant::now());
                        }
                    }
                    ShowOutcome::Refused(reason) => {
                        {
                            let pv = self.page_views.as_mut().unwrap();
                            pv.again.remove(&w);
                            pv.emptied.remove(&w);
                        }
                        let t_owed = std::time::Instant::now();
                        if self.new_mirror(w, c, h, MirrorForce::Owed { allow_new_heap: owed_allow_new_heap }) {
                            let pv = self.page_views.as_mut().unwrap();
                            pv.counts.owed_tiles += 1;
                            pv.counts.owed_us += t_owed.elapsed().as_micros() as u64;
                        } else {
                            owed_allow_new_heap = false;
                            let pv = self.page_views.as_mut().unwrap();
                            pv.emptied_since.remove(&w);
                            if reason == ViewRefuseReason::Holes {
                                pv.counts.holes_without_tile += 1;
                            } else {
                                pv.counts.moved_no_tile += 1;
                            }
                        }
                    }
                }
            }
        }
        #[cfg(any(debug_assertions, test))]
        self.views_are_apart();
    }

    /// Background-thread recovery of settled tiles in `emptied`: tries up to `MAX_BATCH` settled
    /// tiles once each with zero wait budget and no pool-tile fallback. A refused tile leaves
    /// `emptied` and stays in `again` for the next submit so the worker never retries it every 1 ms.
    pub(super) unsafe fn show_emptied_settled(&mut self, uma: Option<&crate::gpu::uma::Uma>) -> usize {
        let Some(pv) = self.page_views.as_ref() else { return 0 };
        if pv.emptied.is_empty() {
            return 0;
        }
        let sparse_done = super::super::real::fence_completed(&self.fence);
        if sparse_done == u64::MAX {
            // Lost device: fences never advance, so avoid spinning every 1 ms on `emptied`.
            let pv = self.page_views.as_mut().unwrap();
            pv.emptied.clear();
            pv.emptied_since.clear();
            return 0;
        }
        let mut ready: Vec<usize> = pv
            .emptied
            .iter()
            .copied()
            .filter(|&w| pv.is_settled(w, sparse_done))
            .collect();
        if ready.is_empty() {
            return 0;
        }
        ready.sort_unstable();
        ready.truncate(super::super::page_view::MAX_BATCH);

        let mut linked: Vec<(usize, usize)> = Vec::with_capacity(ready.len());
        {
            let pv = self.page_views.as_mut().unwrap();
            for &w in &ready {
                pv.emptied.remove(&w);
                if self.mapped.contains_key(&w) || pv.live.contains_key(&w) || pv.leaving.contains_key(&w) {
                    pv.emptied_since.remove(&w);
                    continue;
                }
                if let Some(&c) = self.mirror_src.get(&w) {
                    linked.push((w, c));
                } else {
                    pv.again.remove(&w);
                    pv.emptied_since.remove(&w);
                }
            }
        }
        if linked.is_empty() {
            return 0;
        }
        let holes = self.holes_now(&linked.iter().map(|&(_, c)| c).collect::<Vec<_>>());
        let mut cands: Vec<(usize, usize, u16)> = Vec::with_capacity(linked.len());
        for ((w, c), h) in linked.into_iter().zip(holes) {
            if h == 0xFFFF {
                let pv = self.page_views.as_mut().unwrap();
                pv.again.remove(&w);
                pv.emptied_since.remove(&w);
                self.refused.remove(&w);
            } else {
                cands.push((w, c, h));
            }
        }
        if cands.is_empty() {
            return 0;
        }
        let mut zero_budget = std::time::Duration::ZERO;
        let outcomes = self.show_pages_with_uma(&cands, &mut zero_budget, uma);
        let mut shown = 0usize;
        let pv = self.page_views.as_mut().unwrap();
        for ((w, _, _), outcome) in cands.into_iter().zip(outcomes) {
            match outcome {
                ShowOutcome::Shown => {
                    shown += 1;
                    pv.counts.reshown_by_worker += 1;
                }
                ShowOutcome::Late => {
                    pv.emptied.insert(w);
                }
                ShowOutcome::Refused(_) => {
                    // Already removed from `emptied`; remains in `again` for the next submit.
                }
            }
        }
        shown
    }

    /// Single entry point for inserting a window tile into `mapped`: guarantees no live/leaving
    /// page view remains at `t` before `mapped` takes ownership.
    pub(super) unsafe fn insert_tile(&mut self, t: usize, e: TileEntry) {
        self.no_views_at(&[t]);
        self.mapped.insert(t, e);
        #[cfg(debug_assertions)]
        self.views_are_apart();
    }

    /// Periodic registry probe while only `live` views exist so a failed queue retirement sets
    /// `stopped` immediately. Releases any active queue handles off-thread via `present::drop_later`.
    fn poll_registry_for_stopped(&mut self) {
        let Some(pv) = self.page_views.as_mut() else { return };
        if pv.stopped {
            return;
        }
        match Self::completion_snapshot_try() {
            super::super::present::QueueCompletionTry::Pending => {
                pv.counts.registry_pending += 1;
            }
            super::super::present::QueueCompletionTry::Failed => {
                pv.stopped = true;
                pv.counts.registry_failed += 1;
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    crate::xlog_warn!("sparse: queue retirement failed – stopping new page views");
                });
            }
            super::super::present::QueueCompletionTry::Ready { active, .. } => {
                super::super::present::drop_later(active);
            }
        }
    }

    /// Advance retired page-view batches in `gone` and DROP up to `MAX_BATCH` (256) completed
    /// views in one pass without waiting, without taking `LAZY`/`AWAY`/`REGIONS`, and without
    /// releasing any `ID3D12CommandQueue` under `STATE`. Returns the number of views dropped.
    pub(super) unsafe fn views_pass(&mut self) -> usize {
        self.views_pass_with_done().0
    }

    /// Inner `views_pass` returning `(dropped, sparse_done_used)` so `reclaim_views_under_state`
    /// classifies batches against the exact sparse fence reading this pass used.
    unsafe fn views_pass_with_done(&mut self) -> (usize, u64) {
        enum SignalOnce {
            Busy,
            Signaled(ID3D12Fence, u64),
            Failed,
        }

        let sparse_done = super::super::real::fence_completed(&self.fence);
        if self.page_views.as_ref().is_none_or(|pv| pv.gone.is_empty()) {
            return (0, sparse_done);
        }
        let sparse_raw = self.queue.as_raw() as usize;
        let mut to_drop: Vec<ID3D12CommandQueue> = Vec::new();

        // 1. For batches whose `unmapped` value the sparse fence has reached, take the queue
        //    snapshot once through the non-blocking `try_` registry API.
        let need_snapshot = {
            let pv = self.page_views.as_mut().unwrap();
            if pv.stopped {
                for b in &mut pv.gone {
                    if !b.behind.asked && !b.behind.failed {
                        b.behind.failed = true;
                        to_drop.extend(b.behind.todo.drain(..));
                    }
                }
                false
            } else {
                pv.gone
                    .iter()
                    .any(|b| !b.behind.asked && !b.behind.failed && fence_reached(sparse_done, b.unmapped))
            }
        };
        if need_snapshot {
            match Self::completion_snapshot_try() {
                super::super::present::QueueCompletionTry::Pending => {
                    self.page_views.as_mut().unwrap().counts.registry_pending += 1;
                }
                super::super::present::QueueCompletionTry::Failed => {
                    let pv = self.page_views.as_mut().unwrap();
                    pv.stopped = true;
                    pv.counts.registry_failed += 1;
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        crate::xlog_warn!("sparse: queue retirement failed – stopping new page views");
                    });
                    for b in &mut pv.gone {
                        if !b.behind.asked && !b.behind.failed {
                            b.behind.failed = true;
                            to_drop.extend(b.behind.todo.drain(..));
                        }
                    }
                }
                super::super::present::QueueCompletionTry::Ready { active, retiring } => {
                    let pv = self.page_views.as_mut().unwrap();
                    for b in &mut pv.gone {
                        if b.behind.asked || b.behind.failed || !fence_reached(sparse_done, b.unmapped) {
                            continue;
                        }
                        b.behind.marks.extend(retiring.iter().cloned());
                        let existing = std::mem::take(&mut b.behind.todo);
                        let mut seen = Vec::with_capacity(existing.len() + active.len());
                        let mut kept = Vec::with_capacity(existing.len() + active.len());
                        Self::choose_queues(
                            &self.dev,
                            sparse_raw,
                            existing.into_iter().chain(active.iter().cloned()),
                            &mut seen,
                            &mut kept,
                            &mut to_drop,
                        );
                        b.behind.todo = kept;
                        b.behind.asked = true;
                    }
                    to_drop.extend(active);
                }
            }
        }

        // 2. Signal every remaining queue in `todo` via `try_native_queue_signal`. Busy leases or
        //    failed signals leave the queue in `todo` for a later pass; finished queue references
        //    go to `present::drop_later`.
        let mut signaled: FxHashMap<usize, SignalOnce> = FxHashMap::default();
        if let Some(pv) = self.page_views.as_mut() {
            for b in &mut pv.gone {
                if b.behind.failed || !b.behind.asked || b.behind.todo.is_empty() {
                    continue;
                }
                let pending = std::mem::take(&mut b.behind.todo);
                let mut remaining = Vec::new();
                for q in pending {
                    let key = q.as_raw() as usize;
                    let res = signaled.entry(key).or_insert_with(|| {
                        let entry = match self.queue_fences.entry(key) {
                            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::hash_map::Entry::Vacant(entry) => {
                                match self.dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
                                    Ok(fence) => entry.insert((fence, 0)),
                                    Err(_) => return SignalOnce::Failed,
                                }
                            }
                        };
                        let next = entry.1 + 1;
                        match super::super::real::try_native_queue_signal(&q, &entry.0, next) {
                            None => SignalOnce::Busy,
                            Some(Ok(())) => {
                                entry.1 = next;
                                SignalOnce::Signaled(entry.0.clone(), next)
                            }
                            Some(Err(_)) => SignalOnce::Failed,
                        }
                    });
                    match res {
                        SignalOnce::Busy | SignalOnce::Failed => remaining.push(q),
                        SignalOnce::Signaled(fence, value) => {
                            b.behind.marks.push((fence.clone(), *value));
                            to_drop.push(q);
                        }
                    }
                }
                b.behind.todo = remaining;
            }
        }
        super::super::present::drop_later(to_drop);

        // 3. Collect up to `MAX_BATCH` views from batches whose marks are all reached, apply the
        //    guard-address rule, and call `maker.drop_views`. While a maker-wide DROP backoff
        //    pause is active, steps 1 and 2 above still advance snapshots/marks, but no DROP is sent.
        let pv = self.page_views.as_mut().unwrap();
        if pv.drop_retry_at.is_some_and(|t| std::time::Instant::now() < t) {
            return (0, sparse_done);
        }
        pv.drop_reqs.clear();
        pv.drop_refused.clear();
        pv.drop_entries.clear();

        let mut fence_cache: FxHashMap<usize, u64> = FxHashMap::default();
        fence_cache.insert(self.fence.as_raw() as usize, sparse_done);
        let mut completed = |f: &ID3D12Fence| -> u64 {
            let key = f.as_raw() as usize;
            *fence_cache.entry(key).or_insert_with(|| super::super::real::fence_completed(f))
        };

        let cap = super::super::page_view::MAX_BATCH;
        let now = std::time::Instant::now();
        let mut ready_batches: Vec<usize> = Vec::new();
        for (idx, b) in pv.gone.iter().enumerate() {
            if b.behind.ready_to_check()
                && b.retry_at.is_none_or(|t| t <= now)
                && b.behind.marks.iter().all(|(f, v)| fence_reached(completed(f), *v))
            {
                ready_batches.push(idx);
            }
        }
        if ready_batches.is_empty() {
            return (0, sparse_done);
        }
        for idx in ready_batches {
            if pv.drop_entries.len() >= cap {
                break;
            }
            // A tile with a mapping call still queued stays here with the batch's marks: what is
            // mapped at its address may change yet. It does not hold up the settled ones.
            let (called, entries, b) = (&pv.called, &mut pv.drop_entries, &mut pv.gone[idx]);
            let mut i = b.views.len();
            while i > 0 && entries.len() < cap {
                i -= 1;
                if called.get(&b.views[i].0).is_none_or(|&v| fence_reached(sparse_done, v)) {
                    entries.push(b.views.swap_remove(i));
                }
            }
            if !b.views.is_empty() {
                b.recompute_bounds();
            }
        }
        pv.gone.retain(|b| !b.views.is_empty());

        if pv.drop_entries.is_empty() {
            return (0, sparse_done);
        }
        // Wine looks at the address itself: a view of the same page made there since then covers
        // this one, anything else of its memory that is still mapped refuses the drop.
        for (_, view) in &pv.drop_entries {
            pv.drop_reqs.push(super::super::page_view::DropReq {
                guard_at: view.at,
                view: view.shown,
                bytes: TILE,
            });
        }
        let dropped = match pv.maker.drop_views(&pv.drop_reqs, &mut pv.drop_refused) {
            Ok(refused_count) => {
                pv.drop_err_streak = 0;
                pv.drop_retry_at = None;
                let total = pv.drop_reqs.len();
                let dropped = total.saturating_sub(refused_count);
                pv.counts.dropped += dropped as u64;
                if refused_count > 0 {
                    pv.counts.refused_drops += refused_count as u64;
                    pv.keep_refused_drops(&self.fence);
                }
                // (with the few that were refused: this is only what a crash report says)
                for (w, view) in &pv.drop_entries {
                    crate::hle::kernelx::page_log::page_view(view.c, *w, crate::hle::kernelx::page_log::ViewStep::Dropped);
                }
                pv.drop_entries.clear();
                dropped
            }
            Err(status) => {
                // Whole call failed before Wine touched any entry: keep the pre-allocated scratch
                // buffer, pause all DROP calls with growing backoff, and leak + stop after
                // repeated consecutive failures.
                const MAX_CONSECUTIVE_DROP_ERRORS: u32 = 8;
                let restored: Vec<(usize, View)> = pv.drop_entries.drain(..).collect();
                pv.drop_err_total = pv.drop_err_total.saturating_add(1);
                pv.drop_err_streak = pv.drop_err_streak.saturating_add(1);
                if pv.drop_err_total.is_power_of_two() {
                    crate::xlog_warn!(
                        "sparse: page view DROP failed with NTSTATUS {status:#x} (streak={}, total={}) – keeping batch in gone",
                        pv.drop_err_streak,
                        pv.drop_err_total
                    );
                }
                let mut behind = Behind::new((self.fence.clone(), 0), None);
                behind.asked = true;
                if pv.drop_err_streak >= MAX_CONSECUTIVE_DROP_ERRORS {
                    behind.failed = true;
                    pv.stopped = true;
                    pv.drop_retry_at = None;
                    crate::xlog_error!(
                        "sparse: page view DROP failed {} times in a row (last NTSTATUS {status:#x}) – leaking {} view(s) and stopping new page views",
                        pv.drop_err_streak,
                        restored.len()
                    );
                } else {
                    let shift = pv.drop_err_streak.saturating_sub(1).min(7);
                    let backoff_ms = (10u64 << shift).min(1000);
                    pv.drop_retry_at = Some(std::time::Instant::now() + std::time::Duration::from_millis(backoff_ms));
                }
                pv.gone.push_back(ViewBatch::new(
                    restored,
                    0,
                    0,
                    behind,
                    std::time::Instant::now(),
                ));
                0
            }
        };
        (dropped, sparse_done)
    }

    /// Reclaim view memory in place while `STATE` is already held by this thread (`copy_back` and
    /// `store_imm`). Runs two-stage reclamation (`flush_views`, then `flush_views_including_again`
    /// when nothing is worth waiting for or blocked, or after 25 ms without a DROP) using
    /// `views_pass` directly, waiting only for the sparse fence and already-set marks up to `limit`
    /// (plus a short grace for busy leases or a `Pending` registry snapshot, never running stage 2
    /// because of a blocked batch; holding a queue lease leaves stage 2 out while still allowing
    /// the in-place pass to mark its own queue re-entrantly).
    pub(super) unsafe fn reclaim_views_under_state(&mut self, limit: std::time::Duration) -> bool {
        #[cfg(test)]
        if let Some(recovered) = tests::RECLAIM_UNDER_STATE_HOOK.with(|h| h.borrow_mut().as_mut().map(|f| f())) {
            return recovered;
        }
        if self.page_views.is_none() || limit.is_zero() {
            return false;
        }
        const BLOCKED_GRACE: std::time::Duration = std::time::Duration::from_millis(8);
        const STAGE2_DELAY: std::time::Duration = std::time::Duration::from_millis(25);
        let holds_lease = super::super::queue_submit::holding_any();
        let start = std::time::Instant::now();
        let deadline = start + limit;
        let mut stage2_done = false;
        let mut blocked_since: Option<std::time::Instant> = None;

        // Stage 1: unmap retired views not in `again`.
        let _ = self.flush_views();
        loop {
            let (dropped, sparse_done) = self.views_pass_with_done();
            if dropped > 0 {
                return true;
            }
            if sparse_done == u64::MAX {
                return false;
            }
            let now = std::time::Instant::now();
            let (worth_waiting, has_blocked, has_leaving, stopped) = {
                let pv = self.page_views.as_ref().unwrap();
                let mut worth = false;
                let mut blocked = false;
                for b in &pv.gone {
                    if b.behind.failed {
                        continue;
                    }
                    if b.behind.ready_to_check() {
                        // Not for a batch that Wine refused and that is asked again too late.
                        if [pv.drop_retry_at, b.retry_at].iter().flatten().all(|&t| t < deadline) {
                            worth = true;
                        }
                    } else if !b.behind.asked {
                        if !pv.stopped {
                            if !fence_reached(sparse_done, b.unmapped) {
                                worth = true;
                            } else {
                                blocked = true;
                            }
                        }
                    } else {
                        blocked = true;
                    }
                }
                (worth, blocked, !pv.leaving.is_empty(), pv.stopped)
            };

            let blocked_grace_rem = if has_blocked {
                let bs = *blocked_since.get_or_insert(now);
                BLOCKED_GRACE.checked_sub(now.saturating_duration_since(bs))
            } else {
                blocked_since = None;
                None
            };

            let run_stage2 = !holds_lease
                && !stage2_done
                && !stopped
                && has_leaving
                && !has_blocked
                && (!worth_waiting || now.saturating_duration_since(start) >= STAGE2_DELAY);
            if run_stage2 {
                stage2_done = true;
                let n_good = self.flush_views_including_again();
                if let Some(pv) = self.page_views.as_mut() {
                    pv.counts.good_views_unmapped_by_reclaim += n_good as u64;
                }
                continue;
            }
            let wait_for_blocked = blocked_grace_rem.is_some_and(|d| !d.is_zero());
            if (!worth_waiting && !wait_for_blocked) || now >= deadline {
                return false;
            }
            let mut sleep_dur = deadline
                .saturating_duration_since(now)
                .min(std::time::Duration::from_millis(1));
            if !worth_waiting {
                if let Some(rem) = blocked_grace_rem {
                    sleep_dur = sleep_dur.min(rem);
                }
            }
            if sleep_dur.is_zero() {
                return false;
            }
            std::thread::sleep(sleep_dur);
        }
    }
}

//! Pre-submit orchestration (`before_execute*`), submit-lock fairness, placed buffers, and owed-buffer retries.

use super::*;

/// Submits waiting for the state's lock. A thread that takes it again and again – a title mapping
/// its memory a page at a time – can keep them out for seconds: the lock goes to the first to ask
/// once it is free, and the thread that just gave it up is back before a waiting one has woken (a
/// retail title's loading screen stood still for 8 s while another of its threads mapped 1.2 GB).
pub(super) static SUBMITS_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// what a commit waits for them at most
const GIVE_WAY_US: u128 = 2000;

/// `m` for a submit: the others let it in first (`lock_in_turn`).
pub(super) fn lock_first<'a, T>(m: &'a Mutex<T>, waiting: &std::sync::atomic::AtomicUsize) -> std::sync::MutexGuard<'a, T> {
    waiting.fetch_add(1, Ordering::AcqRel);
    let g = m.lock();
    waiting.fetch_sub(1, Ordering::AcqRel);
    g.unwrap()
}

/// Submits in `before_execute` waiting for the state's lock (they send the put-off mappings).
pub(super) static FLUSHERS_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `UCL_SUBMIT_LOCK_FIRST=1` (off unless set): a submit's other uses of the state's lock (its
/// after stage's copies back, its ranges' mapped tiles) are let in first like its `before_execute`,
/// and the threads that only try the lock in a loop (copies back settled at a fence look, the
/// readback thread, put-off mappings sent) do not try it while a submit waits. A retail title's
/// world: each submit waited ~2 ms for the lock while title threads looked at fences ~170 times a
/// second, each trying the lock for up to 5 ms; a thread that tries the lock as it is let go takes
/// it before the waiting submit has woken.
pub(super) fn submit_lock_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_SUBMIT_LOCK_FIRST").is_ok_and(|v| v.trim() == "1"))
}

/// `UCL_SPARSE_SEAL_LEGACY=1` (default off): mirror each legacy submit attempt into
/// `State::coordination` (`seal_legacy` / `obsolete`) for parity diagnostics. Off by default in
/// production because the legacy upload path is authoritative and the parity ledger otherwise
/// allocates, locks, and grows `ClaimFrontier::records` on every submit with no production effect.
pub(super) fn seal_legacy_enabled_for(env: Option<&str>) -> bool {
    env.is_some_and(|v| v.trim() == "1")
}

fn seal_legacy_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| seal_legacy_enabled_for(std::env::var("UCL_SPARSE_SEAL_LEGACY").ok().as_deref()))
}

/// The state's lock for a submit's after stage and ranges: `lock_first` with
/// `UCL_SUBMIT_LOCK_FIRST=1`, else `lock_state` as before.
pub(super) fn lock_for_submit() -> std::sync::MutexGuard<'static, Option<State>> {
    if !submit_lock_first() {
        return lock_state();
    }
    let mut g = lock_first(&STATE, &SUBMITS_WAITING);
    forget_released(&mut g);
    g
}

/// `m` tried until it is had or `budget` has gone by (None). With `give_way`, it is not tried
/// while a submit waits for it (`waiting`); that time does not count against `budget`, up to
/// `budget` more (a caller that may not wait for the lock still gives up in the end).
pub(super) fn try_lock_giving_way<'a, T>(m: &'a Mutex<T>, waiting: &std::sync::atomic::AtomicUsize, budget: std::time::Duration, give_way: bool) -> Option<std::sync::MutexGuard<'a, T>> {
    let t0 = std::time::Instant::now();
    let mut gave = std::time::Duration::ZERO;
    loop {
        if give_way && gave < budget && waiting.load(Ordering::Acquire) > 0 {
            let t = std::time::Instant::now();
            std::thread::yield_now();
            gave += t.elapsed();
            continue;
        }
        if let Ok(g) = m.try_lock() {
            return Some(g);
        }
        if t0.elapsed().saturating_sub(gave) >= budget {
            return None;
        }
        std::thread::yield_now();
    }
}

/// `m` once no submit waits for it (or `GIVE_WAY_US` have gone by).
pub(super) fn lock_in_turn<'a, T>(m: &'a Mutex<T>, waiting: &std::sync::atomic::AtomicUsize) -> std::sync::MutexGuard<'a, T> {
    if waiting.load(Ordering::Acquire) > 0 {
        let t0 = std::time::Instant::now();
        while waiting.load(Ordering::Acquire) > 0 && t0.elapsed().as_micros() < GIVE_WAY_US {
            std::thread::yield_now();
        }
    }
    m.lock().unwrap()
}

pub(super) fn poll_unique<F>(mut fences: Vec<F>, key: impl Fn(&F) -> usize, mut completed: impl FnMut(&F) -> u64) -> Vec<(F, u64)> {
    fences.sort_unstable_by_key(&key);
    fences.dedup_by(|a, b| key(a) == key(b));
    fences.into_iter().map(|fence| {
        let value = completed(&fence);
        (fence, value)
    }).collect()
}

pub(super) fn observed_completion<F>(observed: &[(F, u64)], fence: &F, same: impl Fn(&F, &F) -> bool) -> u64 {
    observed.iter().find_map(|(known, value)| same(known, fence).then_some(*value)).unwrap_or(0)
}

pub(super) fn reserve_queue_wait(waited: &mut FxHashMap<usize, u64>, queue: usize, value: u64) -> bool {
    if value == 0 || waited.get(&queue).copied().unwrap_or(0) >= value {
        return false;
    }
    waited.insert(queue, value);
    true
}

pub(super) fn retry_journal(outcome: PreparationOutcome, mut deferred: Vec<usize>, runs: &[(usize, usize)]) -> Vec<usize> {
    if outcome != PreparationOutcome::Ready {
        for &(a, n) in runs {
            let mut pg = a & !(PAGE - 1);
            let end = a.saturating_add(n);
            while pg < end {
                deferred.push(pg);
                pg += PAGE;
            }
        }
    }
    deferred.sort_unstable();
    deferred.dedup();
    deferred
}

pub(super) fn remember_metric_runs(seen: &mut BTreeMap<usize, usize>, runs: &[(usize, usize)]) {
    for &(a, n) in runs {
        early_add(seen, a, a.saturating_add(n));
    }
}

#[cfg(test)]
pub(super) fn note_transfer_metrics(
    sample: Option<&mut LookSample>, seen: Option<&(BTreeMap<usize, usize>, BTreeMap<usize, usize>)>,
) {
    let (Some(sample), Some((zero, dirty))) = (sample, seen) else { return };
    sample.add(RUNS, (zero.len() + dirty.len()) as u64);
    let bytes = zero.iter().chain(dirty).fold(0usize, |sum, (&a, &b)| sum.saturating_add(b.saturating_sub(a)));
    sample.add(TRANSFER_BYTES, bytes as u64);
}

/// Zero-allocation fast-path transfer-metric accumulator for `before_execute_locked_with_writes`.
/// On the single-attempt common path (`will_retry == false` from `Fresh`), `zero_runs` and
/// `dirty_runs` are already sorted and non-overlapping, so counting runs and bytes takes a single
/// register loop with zero `BTreeMap` allocations. Only retries spill into `BTreeMap`s so retried
/// ranges are still deduplicated identically.
pub(super) enum MetricRunTracker {
    Fresh,
    Single { runs: u64, bytes: u64 },
    Merged(BTreeMap<usize, usize>, BTreeMap<usize, usize>),
}

impl MetricRunTracker {
    pub(super) fn record(&mut self, will_retry: bool, zero_runs: &[(usize, usize)], dirty_runs: &[(usize, usize)]) {
        if !will_retry && matches!(self, Self::Fresh) {
            let runs = (zero_runs.len() + dirty_runs.len()) as u64;
            let bytes = zero_runs
                .iter()
                .chain(dirty_runs.iter())
                .fold(0u64, |sum, &(_, n)| sum.saturating_add(n as u64));
            *self = Self::Single { runs, bytes };
            return;
        }
        if !matches!(self, Self::Merged(_, _)) {
            *self = Self::Merged(BTreeMap::new(), BTreeMap::new());
        }
        if let Self::Merged(zero, dirty) = self {
            remember_metric_runs(zero, zero_runs);
            remember_metric_runs(dirty, dirty_runs);
        }
    }

    pub(super) fn note(&self, sample: Option<&mut LookSample>) {
        let Some(sample) = sample else { return };
        match self {
            Self::Fresh => {}
            &Self::Single { runs, bytes } => {
                sample.add(RUNS, runs);
                sample.add(TRANSFER_BYTES, bytes);
            }
            Self::Merged(zero, dirty) => {
                sample.add(RUNS, (zero.len() + dirty.len()) as u64);
                let bytes = zero
                    .iter()
                    .chain(dirty)
                    .fold(0usize, |sum, (&a, &b)| sum.saturating_add(b.saturating_sub(a)));
                sample.add(TRANSFER_BYTES, bytes as u64);
            }
        }
    }
}

pub(super) fn note_transfer_metrics_tracker(sample: Option<&mut LookSample>, tracker: Option<&MetricRunTracker>) {
    if let Some(tracker) = tracker {
        tracker.note(sample);
    }
}

pub(super) fn rollback_queue_wait(waited: &mut FxHashMap<usize, u64>, queue: usize, value: u64, previous: Option<u64>) {
    if waited.get(&queue) != Some(&value) {
        return;
    }
    match previous {
        Some(previous) => { waited.insert(queue, previous); }
        None => { waited.remove(&queue); }
    }
}

/// Before the title's ExecuteCommandLists on `queue`: the pages the CPU wrote (`dirty`, 4 KiB
/// pages from the write-watch, sorted) and the reused tiles are copied asynchronously into video
/// memory, and `queue` GPU-waits for that and for new tile mappings.
/// What the title's lists being recorded will write on the GPU in the sparse windows (address,
/// bytes; `will_write`), taken by the next submit: with `lazy_commits` a tile there may have no
/// video memory yet, and the write would go nowhere.
static WRITE_ASKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static WRITE_ASKING: AtomicBool = AtomicBool::new(false);
/// An address, bytes, and whether a shader writes there: no list's recorded writes have those.
pub(super) type WriteAsk = (usize, usize, bool);
static MIRROR_WRITE_ASKS: Mutex<Vec<WriteAsk>> = Mutex::new(Vec::new());
static MIRROR_WRITE_ASKING: AtomicBool = AtomicBool::new(false);

fn restore_mirror_write_asks(is_global: bool, staged: &mut StagedMirrorGpuWrite) {
    if is_global && !staged.mirror_write_asks.is_empty() {
        MIRROR_WRITE_ASKS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .append(&mut staged.mirror_write_asks);
        MIRROR_WRITE_ASKING.store(true, Ordering::Release);
    }
}

/// A list being recorded writes `[va, va + len)` on the GPU with a memory operation (an
/// immediate, a fill, a copy, a timestamp, or a root UAV):
/// - For view-window addresses, always queues into `MIRROR_WRITE_ASKS` for always-on GPU-written
///   mirror telemetry and opt-in `UCL_GPU_WRITTEN_MIRROR_PIN=1` protection.
/// - For non-view sparse windows under `lazy_commits`, queues into `WRITE_ASKS` so tiles get video
///   memory at the next submit (`State::give_memory`). Never waits for `STATE`.
pub(in crate::hle::d3d12x) fn will_write(va: usize, len: usize) {
    ask_to_write(va, len, false);
}

/// `will_write` for what a shader of the list writes through a root UAV.
pub(in crate::hle::d3d12x) fn shader_will_write(va: usize, len: usize) {
    ask_to_write(va, len, true);
}

fn ask_to_write(va: usize, len: usize, shader: bool) {
    if len == 0 {
        return;
    }
    if crate::gpu::uma::get().is_some_and(|u| u.is_view(va)) {
        MIRROR_WRITE_ASKS.lock().unwrap_or_else(|e| e.into_inner()).push((va, len, shader));
        MIRROR_WRITE_ASKING.store(true, Ordering::Release);
        return;
    }
    if !lazy_commits() && !HAS_DEMOTED_LAZY.load(Ordering::Relaxed) {
        return;
    }
    WRITE_ASKS.lock().unwrap_or_else(|e| e.into_inner()).push((va, len));
    WRITE_ASKING.store(true, Ordering::Release);
}

impl State {
    /// Commit staged GPU-written mirror pins and submit-time root-UAV tile telemetry while holding
    /// `STATE`; `staged` stays as a rollback token if `native_queue_wait` subsequently fails.
    pub(super) fn commit_staged_mirror_gpu_writes(&mut self, staged: &StagedMirrorGpuWrite) {
        let mgw = &mut self.free.mirror_gpu_writes;
        for &(w, gen) in &staged.newly_pinned {
            mgw.pinned_staged.remove(&w);
            mgw.pinned_committed.insert(w, gen);
            #[cfg(test)]
            super::super::vram::diag(w, &format!("pinned (gen {gen})"));
        }
        mgw.uav_tiles_requested = mgw.uav_tiles_requested.saturating_add(staged.uav_req_delta);
        mgw.uav_tiles_mapped = mgw.uav_tiles_mapped.saturating_add(staged.uav_map_delta);
        mgw.uav_tiles_filled = mgw.uav_tiles_filled.saturating_add(staged.uav_fill_delta);
        mgw.uav_tiles_ordered = mgw.uav_tiles_ordered.saturating_add(staged.uav_ord_delta);
    }

    /// Roll back staged (uncommitted) GPU-written mirror state on `Restart`, `Wait`, non-`Ready`,
    /// or `!uploads_ordered`.
    pub(super) fn rollback_staged_mirror_gpu_writes(&mut self, staged: &mut StagedMirrorGpuWrite) {
        let mgw = &mut self.free.mirror_gpu_writes;
        for (w, _) in staged.newly_pinned.drain(..) {
            mgw.pinned_staged.remove(&w);
        }
        for w in staged.newly_seen.drain(..) {
            mgw.seen_gpu_written.remove(&w);
        }
        for w in staged.newly_marked_entry.drain(..) {
            if let Some(e) = self.mapped.get_mut(&w) {
                e.gpu_written = false;
            }
        }
        staged.uav_req_delta = 0;
        staged.uav_map_delta = 0;
        staged.uav_fill_delta = 0;
        staged.uav_ord_delta = 0;
    }

    /// Roll back optimistically committed GPU-written mirror pins and telemetry when
    /// `native_queue_wait` fails after releasing `STATE`.
    pub(super) fn rollback_committed_mirror_gpu_writes(&mut self, staged: &mut StagedMirrorGpuWrite) {
        let mgw = &mut self.free.mirror_gpu_writes;
        for (w, gen) in staged.newly_pinned.drain(..) {
            if mgw.pinned_committed.get(&w) == Some(&gen) {
                mgw.pinned_committed.remove(&w);
            }
        }
        for w in staged.newly_seen.drain(..) {
            mgw.seen_gpu_written.remove(&w);
        }
        for w in staged.newly_marked_entry.drain(..) {
            if let Some(e) = self.mapped.get_mut(&w) {
                e.gpu_written = false;
            }
        }
        mgw.uav_tiles_requested = mgw.uav_tiles_requested.saturating_sub(staged.uav_req_delta);
        mgw.uav_tiles_mapped = mgw.uav_tiles_mapped.saturating_sub(staged.uav_map_delta);
        mgw.uav_tiles_filled = mgw.uav_tiles_filled.saturating_sub(staged.uav_fill_delta);
        mgw.uav_tiles_ordered = mgw.uav_tiles_ordered.saturating_sub(staged.uav_ord_delta);
        staged.uav_req_delta = 0;
        staged.uav_map_delta = 0;
        staged.uav_fill_delta = 0;
        staged.uav_ord_delta = 0;
    }

    /// `before_execute` with the state locked: everything up to the queue's wait. Returns the step
    /// and excess recycled `RbJob`s to drop outside `STATE`. `observed`: the retirement fences'
    /// values read before the lock (`poll_retirement_fences`).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments, dead_code)]
    pub(super) unsafe fn before_execute_on_with(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        observed: &[(ID3D12Fence, u64)],
        look: Option<&mut LookSample>,
        metric_runs: &mut Option<MetricRunTracker>,
        t_started: Option<std::time::Instant>,
    ) -> (SubmitStep, Vec<RbJob>) {
        let mut staged = StagedMirrorGpuWrite::default();
        self.before_execute_on_with_policy_and_writes(
            queue,
            dirty,
            page,
            observed,
            look,
            metric_runs,
            t_started,
            true,
            &[],
            &[],
            &mut staged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn before_execute_on_with_policy_and_writes(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        observed: &[(ID3D12Fence, u64)],
        look: Option<&mut LookSample>,
        metric_runs: &mut Option<MetricRunTracker>,
        t_started: Option<std::time::Instant>,
        allow_pre_handoff_park: bool,
        uav_write_tiles: &[usize],
        tracked_write_tiles: &[usize],
        staged: &mut StagedMirrorGpuWrite,
    ) -> (SubmitStep, Vec<RbJob>) {
        self.before_execute_on_with_uma(
            queue,
            dirty,
            page,
            observed,
            look,
            metric_runs,
            t_started,
            crate::gpu::uma::get(),
            allow_pre_handoff_park,
            uav_write_tiles,
            tracked_write_tiles,
            staged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn before_execute_on_with_uma(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        observed: &[(ID3D12Fence, u64)],
        mut look: Option<&mut LookSample>,
        metric_runs: &mut Option<MetricRunTracker>,
        t_started: Option<std::time::Instant>,
        uma: Option<&crate::gpu::uma::Uma>,
        allow_pre_handoff_park: bool,
        uav_write_tiles: &[usize],
        tracked_write_tiles: &[usize],
        staged: &mut StagedMirrorGpuWrite,
    ) -> (SubmitStep, Vec<RbJob>) {
        let t0 = std::time::Instant::now();
        let s = self;
        let q = queue.as_raw() as usize;
        // (`UCL_LOOK_STATS=2`: the time after each step, and the work counted so far)
        let split = super::super::write_watch_stats::deep();
        let stamp = || split.then(std::time::Instant::now);
        let work0: [u64; 4] = std::array::from_fn(|k| if split { TILE_WORK[k].load(Ordering::Relaxed) } else { 0 });
        // UCL's own writes since the look before, and those of them this look found (before the
        // copies back below land: those the next look finds)
        let own = (split && LOOKED.with(|l| l.replace(false))).then(|| {
            let mut own = std::mem::take(&mut s.own_pages);
            own.sort_unstable();
            own.dedup();
            let found: Vec<usize> = own.iter().copied().filter(|p| dirty.binary_search(p).is_ok()).collect();
            (own.len(), found)
        });
        // (copies back done before the tiles change below: a page that stops being a hole there
        // would take what the GPU had in it)
        let excess = s.land_finished_readbacks();
        let t_back = stamp();
        // tiles whose page the queue's page mappings changed (after the copies back: one for the
        // old link lands nowhere), tiles asked to show CPU views, and the CPU writes that change
        // them: before the flushes below, so their mappings reach the title's work (a tile taken
        // back from `parked` needs none)
        if let Some(pv) = s.page_views.as_mut() {
            pv.new_submit();
        }
        s.remap_mirrors();
        // (nothing of the submit is made yet: it can begin again)
        let due = std::mem::take(&mut s.imm_due);
        #[cfg(test)]
        if !due.is_empty() && owed_uses::recheck_refused() {
            return (SubmitStep::Memory, excess);
        }
        if !due.is_empty() && !s.give_imm_tiles(&due) {
            return (SubmitStep::Memory, excess);
        }
        let mut view_wait_budget = view_show_wait_limit();
        if s.page_views.is_some() {
            let _ = s.note_queue(queue);
            // Step 3: replace any page view named by an immediate at recording with a pool tile
            // before the list executes (or unmap into `refused` when no pool tile is available).
            s.flush_imm_tiles();
            // Step 4: unmap retired views not in `again` before `show_again`, `map_mirrors`, and
            // `mirror_writes` so tiles asked for again batch into one unmap call.
            let _ = s.flush_views();
            // Step 5: show all of `again` in batches (default 256), with owed pool tiles on
            // refusal/late and no fill-budget cap.
            s.show_again_with_uma(&mut view_wait_budget, uma);
        }
        s.fill_imm_reserve();
        s.map_mirrors_with_uma(&mut view_wait_budget, uma);
        let submits_before = s.diag.submits;
        s.diag.submits += 1;
        if s.diag.stats && !(s.later.is_empty() && s.asks.is_empty()) {
            s.diag.deferred += 1;
        }
        s.mirror_writes_with_uma(dirty, page, &mut view_wait_budget, uma);
        let pin_gpu_written = gpu_written_mirror_pin_enabled();
        if !uav_write_tiles.is_empty() || !tracked_write_tiles.is_empty() {
            for &t in uav_write_tiles.iter().chain(tracked_write_tiles.iter()) {
                if let Some(e) = s.mapped.get_mut(&t) {
                    e.last_used_submit = s.diag.submits;
                    if !e.gpu_written {
                        e.gpu_written = true;
                        #[cfg(test)]
                        super::super::vram::diag(t, &format!("marked (gen {}, uav {}, tracked {})", e.gen, uav_write_tiles.contains(&t), tracked_write_tiles.contains(&t)));
                        staged.newly_marked_entry.push(t);
                    }
                    if e.src != 0
                        && pin_gpu_written
                        && !s.free.mirror_gpu_writes.pinned_committed.contains_key(&t)
                        && !s.free.mirror_gpu_writes.pinned_staged.contains_key(&t)
                    {
                        s.free.mirror_gpu_writes.pinned_staged.insert(t, e.gen);
                        staged.newly_pinned.push((t, e.gen));
                    }
                }
            }
        }
        let sparse_done = observed_completion(observed, &s.fence, |known, current| known.as_raw() == current.as_raw());
        let _ = s.evict_cold_mirrors_to_cap(sparse_done);
        let t_views = stamp();
        if s.page_views.is_some() {
            s.page_views.as_mut().unwrap().prune_called(sparse_done);
        }
        // the title's work sees what was committed mapped …
        s.flush_pending();
        PENDING.store(false, Ordering::Release);
        let t_map = stamp();
        // the title's work sees what was decommitted unmapped, as it was (quarantined behind this
        // queue and the title queues `present` knows; pools whose last tiles cooled since go with
        // no tile freed now too: those a flush frees wait for the GPU in `quarantined`, then still
        // cool there: `retire_due` sees them)
        let flushed = s.flush_parked_with(Some(queue));
        s.drain_quarantined_with(|fence| observed_completion(observed, fence, |known, current| known.as_raw() == current.as_raw()));
        let hard_pressure = super::super::vram::hard_reclaim_active();
        let local_pressure = super::super::vram::local_pressure_active();
        let local_over_budget = super::super::vram::local_over_budget_active();
        let active_cool = effective_cool(local_pressure);
        let now_retire = std::time::Instant::now();
        if flushed
            || retire_due_with_cool(
                &s.cooling,
                !s.retired.is_empty() || !s.free.retired_l0.is_empty() || s.free.has_empty_heap(),
                s.retire_tried,
                now_retire,
                sparse_retire_interval(local_pressure),
                active_cool,
            )
        {
            let sparse_done = observed_completion(observed, &s.fence, |known, current| known.as_raw() == current.as_raw());
            let retire_hold = sparse_retired_hold(local_pressure);
            let released = s.retire_free_pools_with_policy(
                sparse_done,
                retire_hold,
                active_cool,
            );
            let (l0_released, l0_raws) =
                s.free.drain_completed_retired_l0(sparse_done, retire_hold, now_retire);
            let copy_bufs_gone = s.free.reap_copy_bufs(sparse_done);
            let released_bytes = released.len() * POOL_TILES as usize * TILE;
            drop(copy_bufs_gone);
            drop(released);
            drop_retired_l0_heaps(l0_released, l0_raws);
            if hard_pressure && released_bytes > 0 {
                super::super::vram::record_hard_reclaim(false, 0, 0, 0, released_bytes as u64, 0);
            }
        }
        let mut compaction_unordered = !s.uploads_ordered;
        let compact_pressure = local_pressure || local_over_budget || hard_pressure;
        let now_compact = std::time::Instant::now();
        let cadence_due = s.diag.submits.saturating_sub(s.free.last_compact_submit) >= SPARSE_COMPACT_SUBMIT_CADENCE;
        let interval_due = allow_pre_handoff_park
            || should_run_sparse_compact_scan(
                s.free.last_compact_submit_at,
                now_compact,
                SPARSE_COMPACT_SUBMIT_MIN_INTERVAL,
            );
        let arm_due = compact_pressure
            && (sparse_compact_enabled() || sparse_l0_migrate_enabled())
            && cadence_due
            && interval_due;
        if s.free.has_pending_migration() || arm_due {
            let mut dirty_tiles = FxHashSet::default();
            if arm_due {
                for &p in dirty {
                    let end = p.saturating_add(page);
                    let mut t = p & !(TILE - 1);
                    while t < end {
                        dirty_tiles.insert(t);
                        if let Some(over) = s.mirrors.get(&t) {
                            dirty_tiles.extend(over.iter().copied());
                        }
                        match t.checked_add(TILE) {
                            Some(next) => t = next,
                            None => break,
                        }
                    }
                }
                s.free.last_compact_submit = s.diag.submits;
                s.free.last_compact_submit_at = Some(now_compact);
            }
            let arm_mode = if !arm_due {
                CompactArmMode::PollOnly
            } else if allow_pre_handoff_park {
                CompactArmMode::ArmAndPark
            } else {
                CompactArmMode::ImmediateOrDeferPark
            };
            let scan_deadline = (!allow_pre_handoff_park)
                .then(|| now_compact + SPARSE_COMPACT_SUBMIT_MAX_WALL);
            let sparse_done_now = super::super::real::fence_completed(&s.fence);
            let compact_outcome = s.compact_and_migrate_pools_with_policy(
                Some(queue),
                &dirty_tiles,
                sparse_done_now,
                compact_pressure,
                local_over_budget || hard_pressure,
                SPARSE_MIGRATE_SUBMIT_BATCH_MAX,
                arm_mode,
                ArmOrigin::Submit,
                scan_deadline,
                Some(submits_before),
                Self::completion_snapshot_try,
            );
            if compact_outcome.unordered || !s.uploads_ordered {
                compaction_unordered = true;
            }
        }
        let t_locked = std::time::Instant::now();
        PHASES[0].fetch_add((t_locked - t0).as_micros() as u64, Ordering::Relaxed);
        if let (Some(t_back), Some(t_views), Some(t_map)) = (t_back, t_views, t_map) {
            let us = |a: std::time::Instant, b: std::time::Instant| (b - a).as_micros() as u64;
            let work = |k: usize| TILE_WORK[k].load(Ordering::Relaxed) - work0[k];
            LOCK_SPLIT.add(LS_ALL, us(t0, t_locked));
            LOCK_SPLIT.add(LS_BACK, us(t0, t_back));
            LOCK_SPLIT.add(LS_BACK_BYTES, work(3));
            LOCK_SPLIT.add(LS_VIEWS, us(t_back, t_views));
            LOCK_SPLIT.add(LS_MAP, us(t_views, t_map));
            LOCK_SPLIT.add(LS_MAP_TILES, work(0));
            LOCK_SPLIT.add(LS_MAP_CALLS, work(1));
            LOCK_SPLIT.add(LS_UNMAP, us(t_map, t_locked));
            LOCK_SPLIT.add(LS_UNMAP_TILES, work(2));
            if LOCK_SPLIT.add(LS_SUBMITS, 1) >= 1024 {
                let x = LOCK_SPLIT.take();
                crate::xlog_info!("D3D12.X: {}; {}", lock_split_line(&x), holders_line(&HELD.take(), x[LS_SUBMITS]));
            }
        }
        let t_maintained = t_started.map(|_| t_locked);
        let zero_runs = zero_runs(std::mem::take(&mut s.to_zero));
        for &(a, n) in &zero_runs {
            s.clear_sent_range(a, n);
        }
        let mut captured = std::mem::take(&mut s.upload_scratch.scan_captured);
        captured.clear();
        captured.runs = std::mem::take(&mut s.scratch_runs);
        captured.runs.clear();
        // pages an upload before could not send (`retry_pages`, window addresses): scanned again
        // with this submit's; one that lost its video memory meanwhile stays journaled
        let mut deferred = Vec::new();
        let retry_pages = std::mem::take(&mut s.retry_pages);
        let mut pages = std::mem::take(&mut s.upload_scratch.pages);
        pages.clear();
        pages.reserve(dirty.len() + retry_pages.len());
        // tiles that came to show a CPU view: all of it (what is committed there)
        let mut fill = std::mem::take(&mut s.fill);
        let had_fill = !fill.is_empty();
        let mut filled_uav_count = 0u64;
        let track_uav_fills = !uav_write_tiles.is_empty();
        if had_fill {
            fill.sort_unstable();
            fill.dedup();
            for &w in &fill {
                let Some(entry) = s.mapped.get_mut(&w).filter(|e| e.src != 0) else { continue };
                entry.last_used_submit = s.diag.submits;
                if s.free.mirror_gpu_writes.seen_gpu_written.contains(&w) {
                    s.free.mirror_gpu_writes.gpu_written_refills += 1;
                    if pin_gpu_written
                        && s.free.mirror_gpu_writes.pinned_committed.get(&w) == Some(&entry.gen)
                    {
                        s.free.mirror_gpu_writes.gpu_written_refills_prevented += 1;
                        continue;
                    }
                }
                if track_uav_fills && uav_write_tiles.binary_search(&w).is_ok() {
                    filled_uav_count += 1;
                }
                s.counts.fills += 1;
                for idx in 0..PAGES_PER_TILE {
                    if entry.holes & (1u16 << idx) == 0 {
                        pages.push(PageSlot { cpu: entry.src + idx * PAGE, win: w + idx * PAGE, slot: &mut entry.sent[idx] });
                        s.counts.fill_bytes += PAGE as u64;
                    }
                }
            }
        }
        // Record this submit's mirror write tiles into `seen_gpu_written` AFTER checking `fill` so
        // first-map initial CPU uploads on the writing submit itself are never miscounted as stale
        // refills, while subsequent first-maps (after unmapped writes), cap-evict reloads, and
        // mirror fills are counted.
        if !uav_write_tiles.is_empty() {
            for &t in uav_write_tiles {
                let is_own_tile = s.mapped.get(&t).is_some_and(|e| e.src == 0);
                if !is_own_tile && s.free.mirror_gpu_writes.seen_gpu_written.insert(t) {
                    staged.newly_seen.push(t);
                }
            }
        }
        if !tracked_write_tiles.is_empty() {
            for &t in tracked_write_tiles {
                let is_mirror_tile = s.mirror_src.contains_key(&t)
                    || s.mapped.get(&t).is_some_and(|e| e.src != 0)
                    || uma.is_some_and(|u| u.is_view(t));
                if is_mirror_tile && s.free.mirror_gpu_writes.seen_gpu_written.insert(t) {
                    staged.newly_seen.push(t);
                }
            }
        }
        // tiles whose bytes found no video memory at an upload: all that is committed there, once
        // a moment went by since (the upload gives them their tile, or leaves them here again)
        let mut again = false;
        if !s.starved.is_empty() && !s.short_of_memory() {
            let mut starved = std::mem::take(&mut s.starved);
            starved.sort_unstable();
            starved.dedup();
            for &t in &starved {
                let Some(entry) = s.mapped.get_mut(&t).filter(|e| e.src == 0) else { continue };
                again = true;
                for idx in 0..PAGES_PER_TILE {
                    if entry.holes & (1u16 << idx) == 0 {
                        pages.push(PageSlot { cpu: t + idx * PAGE, win: t + idx * PAGE, slot: &mut entry.sent[idx] });
                    }
                }
            }
        }
        // Hoist the `LAZY` read guard outside the dirty-page loop: zero locking when no lazy
        // sparse pages are marked, and at most one `LAZY.read()` (strictly respecting
        // `STATE -> LAZY` lock order) with per-64 KiB tile grouping so non-adjacent dirty 4 KiB
        // pages inside the same tile do at most one `mapped` / `mirrors` / `lazy` lookup.
        let mut pushed_mirror = false;
        {
            let lazy_marks = crate::hle::kernelx::lazy::sparse_marks_if_any();
            let has_mirrors = !s.mirrors.is_empty();
            debug_assert!(dirty.windows(2).all(|w| w[0] <= w[1]), "dirty pages must be sorted in ascending order");
            if page == PAGE {
                let mut i = 0;
                while i < dirty.len() {
                    let t = dirty[i] & !(TILE - 1);
                    let tile_end = t.saturating_add(TILE);
                    let tile_start_i = i;
                    i += 1;
                    while i < dirty.len() && dirty[i] >= t && dirty[i] < tile_end {
                        i += 1;
                    }
                    let tile_pages = &dirty[tile_start_i..i];
                    if let Some(entry) = s.mapped.get_mut(&t).filter(|e| e.src == 0) {
                        let skip_lazy_zeros = if let Some(ref marks) = lazy_marks {
                            marks.is_marked(t)
                                && entry
                                    .sent
                                    .iter()
                                    .all(|p| p.as_deref().is_none_or(|h| h.iter().all(|&c| c == ZERO_HASH)))
                        } else {
                            false
                        };
                        if !skip_lazy_zeros {
                            entry.last_used_submit = s.diag.submits;
                            let holes = entry.holes;
                            let sent_ptr = entry.sent.as_mut_ptr();
                            let mut last_pg = usize::MAX;
                            for &raw_pg in tile_pages {
                                let pg = raw_pg & !(PAGE - 1);
                                if pg == last_pg {
                                    continue;
                                }
                                last_pg = pg;
                                let idx = (pg - t) / PAGE;
                                if holes & (1u16 << idx) == 0 {
                                    pages.push(PageSlot { cpu: pg, win: pg, slot: sent_ptr.add(idx) });
                                }
                            }
                        }
                    }
                    if has_mirrors {
                        if let Some(over) = s.mirrors.get(&t) {
                            for &w in over {
                                let Some(entry) = s.mapped.get_mut(&w).filter(|e| e.src == t) else { continue };
                                let holes = entry.holes;
                                let sent_ptr = entry.sent.as_mut_ptr();
                                let mut last_pg = usize::MAX;
                                for &raw_pg in tile_pages {
                                    let pg = raw_pg & !(PAGE - 1);
                                    if pg == last_pg {
                                        continue;
                                    }
                                    last_pg = pg;
                                    let idx = (pg - t) / PAGE;
                                    if holes & (1u16 << idx) == 0 {
                                        pages.push(PageSlot { cpu: pg, win: w + (pg - t), slot: sent_ptr.add(idx) });
                                        pushed_mirror = true;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                let mut last_lazy_tile: Option<(usize, bool)> = None;
                let mut i = 0;
                while i < dirty.len() {
                    let a = dirty[i];
                    let mut n = page;
                    i += 1;
                    while i < dirty.len() && dirty[i] == a + n {
                        n += page;
                        i += 1;
                    }
                    let mut x = a;
                    while x < a + n {
                        let t = x & !(TILE - 1);
                        let end = (t + TILE).min(a + n);
                        if let Some(entry) = s.mapped.get_mut(&t).filter(|e| e.src == 0) {
                            let skip_lazy_zeros = if let Some(ref marks) = lazy_marks {
                                let marked = match last_lazy_tile {
                                    Some((prev, m)) if prev == t => m,
                                    _ => {
                                        let m = marks.is_marked(t);
                                        last_lazy_tile = Some((t, m));
                                        m
                                    }
                                };
                                marked
                                    && entry
                                        .sent
                                        .iter()
                                        .all(|p| p.as_deref().is_none_or(|h| h.iter().all(|&c| c == ZERO_HASH)))
                            } else {
                                false
                            };
                            if !skip_lazy_zeros {
                                entry.last_used_submit = s.diag.submits;
                                let mut pg = x & !(PAGE - 1);
                                while pg < end {
                                    let idx = (pg - t) / PAGE;
                                    if entry.holes & (1u16 << idx) == 0 {
                                        pages.push(PageSlot { cpu: pg, win: pg, slot: &mut entry.sent[idx] });
                                    }
                                    pg += PAGE;
                                }
                            }
                        }
                        if has_mirrors {
                            if let Some(over) = s.mirrors.get(&t) {
                                for &w in over {
                                    let Some(entry) = s.mapped.get_mut(&w).filter(|e| e.src == t) else { continue };
                                    let mut pg = x & !(PAGE - 1);
                                    while pg < end {
                                        let idx = (pg - t) / PAGE;
                                        if entry.holes & (1u16 << idx) == 0 {
                                            pages.push(PageSlot { cpu: pg, win: w + (pg - t), slot: &mut entry.sent[idx] });
                                            pushed_mirror = true;
                                        }
                                        pg += PAGE;
                                    }
                                }
                            }
                        }
                        x = end;
                    }
                }
            }
        }
        for &pg in &retry_pages {
            let t = pg & !(TILE - 1);
            if s.is_view_live_or_leaving(t) {
                s.page_views.as_mut().unwrap().counts.guard += 1;
                crate::xlog_error!("sparse: retry_pages guard dropped page-view tile {t:#x}");
                continue;
            }
            let idx = (pg - t) / PAGE;
            let Some(entry) = s.mapped.get_mut(&t).filter(|e| e.holes & (1u16 << idx) == 0) else {
                deferred.push(pg);
                continue;
            };
            entry.last_used_submit = s.diag.submits;
            // (read at the tile's CPU address: a tile over a CPU view shows that view's bytes)
            pages.push(PageSlot { cpu: entry.cpu(t) + (pg - t), win: pg, slot: &mut entry.sent[idx] });
        }
        let needs_sort = page != PAGE || had_fill || pushed_mirror || again || !retry_pages.is_empty();
        if needs_sort {
            // (in window order, for the runs; a page filled, written or retried is one slot,
            // scanned once)
            pages.sort_unstable_by_key(|p| p.win);
            pages.dedup_by_key(|p| p.win);
        }
        fill.clear();
        s.fill = fill;
        // (`UCL_LOOK_STATS=2`: the gather of the pages apart from their scan)
        let t_gathered = super::super::write_watch_stats::deep().then(std::time::Instant::now);
        let (use_capture, shares) = scan_pages_for_submit(&pages, &mut s.upload_scratch, &mut captured);
        let t_scan_end = std::time::Instant::now();
        super::super::write_watch_stats::scan(pages.len(), &captured.runs);
        if let Some(t_gathered) = t_gathered {
            super::super::write_watch_stats::scan_split(t_gathered - t_locked, t_scan_end - t_gathered, shares);
        }
        if let Some((written, found)) = own {
            let (scanned, unchanged) = own_scanned(&found, &pages, &captured.runs);
            super::super::write_watch_stats::own_writes(written, found.len(), scanned, unchanged);
        }
        pages.clear();
        s.upload_scratch.pages = pages;
        PHASES[1].fetch_add((t_scan_end - t_locked).as_micros() as u64, Ordering::Relaxed);
        PHASES[3].fetch_add((zero_runs.len() + captured.runs.len()) as u64, Ordering::Relaxed);
        let t_scanned = t_started.map(|_| t_scan_end);
        // Opt-in diagnostic parity record (`UCL_SPARSE_SEAL_LEGACY=1`, default off in production):
        // the established upload path remains authoritative and retires any sealed parity batch as
        // obsolete after publishing its own retry state.
        // Owned planning remains preparatory only (main #2962): capturing and revalidating source
        // hashes both require title-memory reads under STATE. Do not activate it until capture can
        // be made genuinely lock-free and measured on a title workload.
        let mut legacy_parity = if seal_legacy_enabled() {
            let legacy_batch = s
                .coordination
                .seal_legacy(q as u64, &zero_runs, &retry_pages, &captured.runs)
                .ok()
                .flatten();
            let state_generation = s.generation;
            let mapping_epoch = s.mapping_epoch;
            legacy_batch.map(|lease| LegacyParityUpload::Lease {
                lease, state_generation, mapping_epoch,
            })
        } else {
            None
        };
        if let Some(parity) = legacy_parity.as_ref() {
            match parity.revalidate(s.generation, s.mapping_epoch, |page| s.upload_page_observation(page)) {
                // "Ready" accepts only the legacy attempt. The parity lease stays pending until that
                // authoritative path finishes; coordinated accept/publish remains a later activation.
                LegacyParityRevalidation::Ready => {}
                LegacyParityRevalidation::RestartForGeneration => {
                    let _ = legacy_parity.take().unwrap().retry();
                    s.scratch_runs = std::mem::take(&mut captured.runs);
                    s.upload_scratch.scan_captured = captured;
                    s.upload_scratch.trim_capture_retention();
                    return (SubmitStep::Restart, excess);
                }
                LegacyParityRevalidation::RetryCurrentGeneration => {
                    rejournal_zeros(&mut s.to_zero, zero_runs);
                    s.retry_pages = retry_journal(PreparationOutcome::RetryRequired, deferred, &captured.runs);
                    let _ = legacy_parity.take().unwrap().retry();
                    s.scratch_runs = std::mem::take(&mut captured.runs);
                    s.upload_scratch.scan_captured = captured;
                    s.upload_scratch.trim_capture_retention();
                    return (SubmitStep::Restart, excess);
                }
            }
        }
        // Submit tile clears before CPU writes so overlapping CopyBufferRegion destinations have no WAW hazard.
        // Fail closed BEFORE entering `Ready` whenever sparse uploads/remaps are unordered
        // (including on empty submits with no zero-fill or dirty runs) so title queues never
        // issue `Wait(...)` on an unsignaled fence or consume an unordered remap.
        let mut outcome = if compaction_unordered || !s.uploads_ordered {
            if !zero_runs.is_empty() {
                rejournal_zeros(&mut s.to_zero, zero_runs.clone());
            }
            PreparationOutcome::ExecutedUntracked
        } else {
            PreparationOutcome::Ready
        };
        let mut upload_wait = None;
        if outcome == PreparationOutcome::Ready && !zero_runs.is_empty() {
            match s.upload_zeros(&zero_runs) {
                UploadStep::Done(done) => outcome = done,
                UploadStep::Wait(ticket) => {
                    outcome = PreparationOutcome::RetryRequired;
                    upload_wait = Some(ticket);
                }
            }
            if outcome != PreparationOutcome::Ready {
                rejournal_zeros(&mut s.to_zero, zero_runs.clone());
            }
        }
        if outcome == PreparationOutcome::Ready && !captured.runs.is_empty() {
            let step = if use_capture {
                s.upload_dirty_captured(&captured)
            } else {
                s.upload_dirty(&captured.runs)
            };
            match step {
                UploadStep::Done(done) => outcome = done,
                UploadStep::Wait(ticket) => {
                    outcome = PreparationOutcome::RetryRequired;
                    upload_wait = Some(ticket);
                }
            }
        }
        if s.poison.as_ref().is_some_and(|p| p.at.elapsed() >= std::time::Duration::from_millis(16)) {
            s.refresh_poison();
        }
        PHASES[2].fetch_add(t_scan_end.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            static BYTES: AtomicU64 = AtomicU64::new(0);
            let bytes: usize = zero_runs.iter().chain(captured.runs.iter()).map(|r| r.1).sum();
            let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
            let b = BYTES.fetch_add(bytes as u64, Ordering::Relaxed) + bytes as u64;
            let us = SUBMIT_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed) + t0.elapsed().as_micros() as u64;
            if n.is_power_of_two() && n >= 16 {
                let listed = s.mapped.values().filter(|e| e.pool == LAZY).count();
                crate::xlog_info!("sparse windows: {n} submits, {} MB of CPU writes uploaded, {} ms spent, {} tiles mapped", b >> 20, us / 1000, s.mapped.len() - listed);
                let (own, unsent) = never_sent(&s.mapped);
                crate::xlog_info!(
                    "sparse windows: {unsent} of the windows' own {own} mapped tiles ({} of {} MB) never got a byte from the CPU (zeros, or what the GPU wrote); {listed} listed with no video memory (UCL_SPARSE_LAZY); kept {} ({} MB), parked {}, mirrored {} ({} MB), pinned {}, aliased {} ({} MB)",
                    unsent * TILE >> 20,
                    own * TILE >> 20,
                    s.kept.len(),
                    s.kept.len() * TILE >> 20,
                    s.parked.len(),
                    s.mirrored,
                    s.mirrored * TILE >> 20,
                    s.pinned.len(),
                    s.aliased_tiles.len(),
                    s.aliased_tiles.len() * TILE >> 20,
                );
                if let Some(u) = crate::gpu::uma::get() {
                    let spans = window_mapped_extents(&s.windows, s.mapped.keys().copied());
                    let summary: Vec<String> = spans
                        .into_iter()
                        .map(|(base, tiles, max_end)| {
                            let idx = u.window_of(base).unwrap_or(usize::MAX);
                            let kind = if u.is_view_window(idx) { "v" } else { "w" };
                            let cap_m = u.buffer_size(idx) >> 20;
                            format!("{kind}{idx}: {tiles}t max={}M/{cap_m}M", max_end.div_ceil(1 << 20))
                        })
                        .collect();
                    if !summary.is_empty() {
                        crate::xlog_info!("sparse window spans: {}", summary.join(", "));
                    }
                }
                crate::xlog_info!("sparse windows timing: {}", s.format_timing_summary());
                if sparse_compact_enabled()
                    || sparse_l0_migrate_enabled()
                    || s.free.has_any_compaction_activity()
                {
                    s.log_compaction_summary("submit");
                }
            }
        }
        if !uav_write_tiles.is_empty() {
            let mapped_uav = uav_write_tiles
                .iter()
                .filter(|&&t| s.mapped.get(&t).is_some_and(|e| e.pool != LAZY))
                .count() as u64;
            let ordered_uav = if outcome == PreparationOutcome::Ready && s.uploads_ordered {
                mapped_uav
            } else {
                0
            };
            staged.uav_req_delta = uav_write_tiles.len() as u64;
            staged.uav_map_delta = mapped_uav;
            staged.uav_fill_delta = filled_uav_count;
            staged.uav_ord_delta = ordered_uav;
        }
        s.retry_pages = retry_journal(outcome, deferred, &captured.runs);
        if let Some(parity) = legacy_parity {
            let _ = parity.obsolete();
        }
        if let (Some(sample), Some(t_started), Some(t_maintained), Some(t_scanned)) =
            (look.as_deref_mut(), t_started, t_maintained, t_scanned)
        {
            let t_uploaded = std::time::Instant::now();
            sample.add_time(MAINTENANCE_US, t_maintained.duration_since(t_started));
            sample.add_time(SCAN_US, t_scanned.duration_since(t_maintained));
            sample.add_time(UPLOAD_US, t_uploaded.duration_since(t_scanned));
        }
        if let Some(tracker) = metric_runs.as_mut() {
            tracker.record(upload_wait.is_some(), &zero_runs, &captured.runs);
        }
        s.scratch_runs = std::mem::take(&mut captured.runs);
        s.upload_scratch.scan_captured = captured;
        s.upload_scratch.trim_capture_retention();
        let step = match upload_wait {
            Some(ticket) => SubmitStep::Wait(ticket),
            None => SubmitStep::Done(outcome),
        };
        (step, excess)
    }

    /// Format the combined sparse timing, `GPU views`, `gpu_written_mirror`, and `root_uav`
    /// telemetry summary shared by periodic submit ticks and `end_title` shutdown dumps.
    pub(super) fn format_timing_summary(&self) -> String {
        let ms = |x: &AtomicU64| x.load(Ordering::Relaxed) / 1000;
        let c = &self.counts;
        let pv_suffix = self.page_views.as_ref().map_or_else(String::new, PageViews::timing_summary);
        let mgw = &self.free.mirror_gpu_writes;
        let uav_tel = super::super::bind::root_uav_telemetry_snapshot();
        format!(
            "write-watch {} ms ({} dirty pages), lock wait {} ms, chunk scan {} ms, upload {} ms ({} runs, {} of them in {} dispatches); GPU views: {} tiles with video memory ({} at most, cap {}), {} filled ({} MB), {} refused, {} given back, {} holes asked again; early copies skipped: {} view, {} own; immediates: {} without tile, {} dropped{}; gpu_written_mirror[refills={} prevented={} pinned={} direct_l0={}]; root_uav[dispatches={} gt64k_bvh={} gt64k_res={} req_t={} inv={} remaps={} sub_req={} sub_map={} sub_fill={} sub_ord={}]",
            ms(&WATCH[0]),
            WATCH[1].load(Ordering::Relaxed),
            ms(&PHASES[0]),
            ms(&PHASES[1]),
            ms(&PHASES[2]),
            PHASES[3].load(Ordering::Relaxed),
            SCATTERED[1].load(Ordering::Relaxed),
            SCATTERED[0].load(Ordering::Relaxed),
            self.mirrored,
            c.peak,
            self.mirror_cap,
            c.fills,
            c.fill_bytes >> 20,
            c.refused,
            c.given_back,
            c.rechecks,
            c.early_copy_view,
            c.early_copy_own,
            c.imm_without_tile,
            c.imm_dropped,
            pv_suffix,
            mgw.gpu_written_refills,
            mgw.gpu_written_refills_prevented,
            mgw.pinned_committed.len(),
            self.free.direct_l0_mirror_tiles,
            uav_tel.dispatches,
            uav_tel.gt64k_compressed_bvh,
            uav_tel.gt64k_other_resource,
            uav_tel.requested_tiles,
            uav_tel.root_uav_cache_invalidations,
            uav_tel.root_uav_remaps,
            mgw.uav_tiles_requested,
            mgw.uav_tiles_mapped,
            mgw.uav_tiles_filled,
            mgw.uav_tiles_ordered,
        )
    }

    /// The retirement fences' values now (`poll_retirement_fences` on a standalone `State`).
    #[cfg(test)]
    unsafe fn observe_retirement_fences(&self) -> Vec<(ID3D12Fence, u64)> {
        let fences = std::iter::once(self.fence.clone())
            .chain(self.quarantined.iter().flat_map(|batch| batch.behind.marks.iter().map(|(fence, _)| fence.clone())))
            .collect();
        poll_unique(fences, |fence| fence.as_raw() as usize, |fence| super::super::real::fence_completed(fence))
    }

    /// `before_execute` on a standalone `State` (tests): its steps under the caller's hold of the
    /// state, a wait for the GPU where an upload needs one, then the queue's wait for the state's
    /// fence. Returns excess recycled `RbJob`s.
    #[cfg(test)]
    pub(super) unsafe fn before_execute_on(&mut self, queue: &ID3D12CommandQueue, dirty: &[usize], page: usize) -> Vec<RbJob> {
        self.before_execute_on_uma(queue, dirty, page, crate::gpu::uma::get())
    }

    #[cfg(test)]
    pub(super) unsafe fn before_execute_on_uma(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        uma: Option<&crate::gpu::uma::Uma>,
    ) -> Vec<RbJob> {
        self.before_execute_on_uma_with_writes(queue, dirty, page, uma, &[], &[]).1
    }

    #[cfg(test)]
    pub(super) unsafe fn before_execute_on_uma_with_writes(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        uma: Option<&crate::gpu::uma::Uma>,
        uav_writes: &[(usize, usize)],
        tracked_writes: &[(usize, usize)],
    ) -> (PreparationOutcome, Vec<RbJob>) {
        let mut metric_runs = None;
        let mut excess = Vec::new();
        let uav_tiles = if uav_writes.is_empty() { Vec::new() } else { self.window_tiles_for(uav_writes) };
        let tracked_tiles = if tracked_writes.is_empty() { Vec::new() } else { self.window_tiles_for(tracked_writes) };
        loop {
            let observed = self.observe_retirement_fences();
            let mut staged = StagedMirrorGpuWrite::default();
            let (step, more) = self.before_execute_on_with_uma(
                queue,
                dirty,
                page,
                &observed,
                None,
                &mut metric_runs,
                None,
                uma,
                true,
                &uav_tiles,
                &tracked_tiles,
                &mut staged,
            );
            excess.extend(more);
            match step {
                SubmitStep::Restart => {
                    self.rollback_staged_mirror_gpu_writes(&mut staged);
                }
                SubmitStep::Memory => {
                    self.rollback_staged_mirror_gpu_writes(&mut staged);
                    return (PreparationOutcome::NoMemory, excess);
                }
                SubmitStep::Wait(ticket) => {
                    self.rollback_staged_mirror_gpu_writes(&mut staged);
                    if crate::gpu::fence::wait(&ticket.fence, ticket.target, &ticket.dev, None, 5000).is_err() {
                        return (PreparationOutcome::RetryRequired, excess);
                    }
                    if self.wait_ticket_valid(&ticket) {
                        self.reclaim_ring();
                    }
                }
                SubmitStep::Done(PreparationOutcome::Ready) if self.uploads_ordered => {
                    self.commit_staged_mirror_gpu_writes(&staged);
                    let q = queue.as_raw() as usize;
                    if reserve_queue_wait(&mut self.waited, q, self.value) {
                        let _ = super::super::real::native_queue_wait(queue, &self.fence, self.value);
                        super::super::list_x::note_internal_wait(q, "sparse uploads and tile mappings", &self.fence, self.value);
                    }
                    self.waited_link_epoch.insert(q, self.link_epoch);
                    return (PreparationOutcome::Ready, excess);
                }
                SubmitStep::Done(outcome) => {
                    self.rollback_staged_mirror_gpu_writes(&mut staged);
                    let final_out = if outcome == PreparationOutcome::Ready {
                        PreparationOutcome::ExecutedUntracked
                    } else {
                        outcome
                    };
                    return (final_out, excess);
                }
            }
        }
    }
    /// Sorted unique window-tile addresses touched by `ranges`.
    pub(super) fn window_tiles_for(&self, ranges: &[(usize, usize)]) -> Vec<usize> {
        let mut tiles = Vec::new();
        let mut last_wi: Option<usize> = None;
        for &(a, n) in ranges {
            if n == 0 {
                continue;
            }
            let end = a.saturating_add(n);
            let mut cur = a & !(TILE - 1);
            while cur < end {
                if self.window_index_cached(cur, &mut last_wi).is_some() {
                    tiles.push(cur);
                }
                let Some(next) = cur.checked_add(TILE) else { break };
                cur = next;
            }
        }
        tiles.sort_unstable();
        tiles.dedup();
        tiles
    }

    /// Sorted unique window-tile addresses touched by already-sorted, non-overlapping `merged`
    /// ranges (avoids per-submit sort and dedup).
    pub(super) fn window_tiles_for_sorted(&self, merged: &[(usize, usize)]) -> Vec<usize> {
        let mut tiles = Vec::new();
        let mut last_wi: Option<usize> = None;
        for &(a, n) in merged {
            if n == 0 {
                continue;
            }
            let end = a.saturating_add(n);
            let mut cur = a & !(TILE - 1);
            while cur < end {
                if self.window_index_cached(cur, &mut last_wi).is_some() && tiles.last() != Some(&cur) {
                    tiles.push(cur);
                }
                let Some(next) = cur.checked_add(TILE) else { break };
                cur = next;
            }
        }
        tiles
    }

    /// Register a submission's tracked sparse writes with its submit-time `link_epoch` while
    /// `STATE` is still held, before native `ExecuteCommandLists` is allowed.
    pub(super) fn register_in_flight_writes(&self, ranges: &[(usize, usize)], link_epoch: u64) -> Option<TrackedWriteGuard> {
        let tiles = self.window_tiles_for(ranges);
        if tiles.is_empty() {
            return None;
        }
        let id = self.readbacks.lock().unwrap().register_in_flight_writes(tiles, link_epoch)?;
        Some(TrackedWriteGuard { readbacks: Arc::clone(&self.readbacks), id })
    }

    #[cfg(test)]
    pub(super) unsafe fn before_execute_on_tracked(
        &mut self,
        queue: &ID3D12CommandQueue,
        dirty: &[usize],
        page: usize,
        tracked_writes: &[(usize, usize)],
    ) -> (Vec<RbJob>, Option<TrackedWriteGuard>) {
        let excess = self.before_execute_on(queue, dirty, page);
        let guard = if self.page_views.is_some() && !tracked_writes.is_empty() {
            self.register_in_flight_writes(tracked_writes, self.link_epoch)
        } else {
            None
        };
        (excess, guard)
    }
}

struct SendMaintDevice(ID3D12Device);
// D3D12 devices are free-threaded COM objects.
unsafe impl Send for SendMaintDevice {}

const POST_HANDOFF_WAKE_IMMEDIATE_RETRIES: u32 = 4;
const POST_HANDOFF_WAKE_MAX_RETRIES: u32 = 64;
const POST_HANDOFF_WAKE_RETRY_GAP: std::time::Duration = std::time::Duration::from_millis(25);
const POST_HANDOFF_WAKE_COALESCE_WINDOW: std::time::Duration = std::time::Duration::from_millis(250);

struct WakeLatchState {
    dev: Option<SendMaintDevice>,
    armed_generation: u64,
    armed_epoch: u64,
    last_accepted_generation: u64,
    last_accepted_epoch: u64,
    last_accepted_at: Option<std::time::Instant>,
    retries: u32,
    last_attempt: Option<std::time::Instant>,
}

impl WakeLatchState {
    const fn new() -> Self {
        Self {
            dev: None,
            armed_generation: 0,
            armed_epoch: 0,
            last_accepted_generation: 0,
            last_accepted_epoch: 0,
            last_accepted_at: None,
            retries: 0,
            last_attempt: None,
        }
    }
}

/// Coalesced post-handoff maintenance wake latch held strictly outside `STATE`.
///
/// Armed when `before_execute_locked_with_writes` sees `has_deferred_submit_compact_due()` and
/// flushed from `SparseSubmitHandoffGuard::drop` strictly AFTER `gate.exit_raw()` releases the
/// submission handoff gate (so `ucl-local-reclaim` wakes against a quiescent gate rather than
/// hitting `handoff snap busy`). Retries boundedly on subsequent drops if the reclaim tracker
/// rejects the wake (busy/cooldown/in-flight), while coalescing duplicate wakes for an already
/// accepted deferred-due epoch.
pub(super) struct PostHandoffWakeLatch {
    armed: AtomicBool,
    state: Mutex<WakeLatchState>,
    requested: AtomicU64,
    accepted: AtomicU64,
    deferred_busy: AtomicU64,
}

impl PostHandoffWakeLatch {
    pub(super) const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            state: Mutex::new(WakeLatchState::new()),
            requested: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            deferred_busy: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn stats(&self) -> (u64, u64, u64) {
        (
            self.requested.load(Ordering::Relaxed),
            self.accepted.load(Ordering::Relaxed),
            self.deferred_busy.load(Ordering::Relaxed),
        )
    }

    pub(super) fn latch(&self, dev: ID3D12Device, generation: u64, due_epoch: u64) {
        let drop_dev = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let key = (generation, due_epoch);
            let accepted_key = (g.last_accepted_generation, g.last_accepted_epoch);
            let armed_key = (g.armed_generation, g.armed_epoch);
            if due_epoch != 0
                && key == accepted_key
                && g.last_accepted_at
                    .is_some_and(|t| t.elapsed() < POST_HANDOFF_WAKE_COALESCE_WINDOW)
            {
                Some(SendMaintDevice(dev))
            } else if g.dev.is_some() && key < armed_key {
                // Stale older `(generation, epoch)` arriving after a newer submit already latched:
                // preserve the newer submit's armed wake and its monotonic token.
                Some(SendMaintDevice(dev))
            } else {
                let same_armed = g.dev.is_some() && armed_key == key;
                let old = g.dev.replace(SendMaintDevice(dev));
                if !same_armed {
                    g.armed_generation = generation;
                    g.armed_epoch = due_epoch;
                    g.retries = 0;
                    g.last_attempt = None;
                    self.requested.fetch_add(1, Ordering::Relaxed);
                    self.armed.store(true, Ordering::Release);
                }
                old
            }
        };
        drop(drop_dev);
    }

    /// Disarm the wake latch only if its currently armed `(generation, epoch)` token matches
    /// `(generation, epoch)`. Returns `true` if a matching armed wake was cleared, or `false` if
    /// already disarmed or a newer submit latched a different `(generation, epoch)`.
    pub(super) fn disarm_if_epoch(&self, generation: u64, epoch: u64) -> bool {
        if !self.armed.load(Ordering::Acquire) {
            return false;
        }
        let (disarmed, old) = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.dev.is_none() || (g.armed_generation, g.armed_epoch) != (generation, epoch) {
                (false, None)
            } else {
                g.retries = 0;
                g.last_attempt = None;
                self.armed.store(false, Ordering::Release);
                (true, g.dev.take())
            }
        };
        drop(old);
        disarmed
    }

    pub(super) fn note_worker_skipped(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.last_accepted_generation = 0;
        g.last_accepted_epoch = 0;
        g.last_accepted_at = None;
    }

    pub(super) fn flush_with(&self, dispatch: impl FnOnce(&ID3D12Device, u64) -> bool) -> bool {
        if !self.armed.load(Ordering::Acquire) {
            return false;
        }
        let (dev, generation, epoch) = {
            let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let Some(ref d) = g.dev else {
                self.armed.store(false, Ordering::Release);
                return false;
            };
            if g.retries >= POST_HANDOFF_WAKE_IMMEDIATE_RETRIES
                && g.last_attempt.is_some_and(|t| t.elapsed() < POST_HANDOFF_WAKE_RETRY_GAP)
            {
                return false;
            }
            (d.0.clone(), g.armed_generation, g.armed_epoch)
        };
        let accepted = dispatch(&dev, POOL_TILES as u64 * TILE as u64);
        drop(dev);
        let old_dev = {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.dev.is_none() || (g.armed_generation, g.armed_epoch) != (generation, epoch) {
                None
            } else if accepted {
                g.last_accepted_generation = generation;
                g.last_accepted_epoch = epoch;
                g.last_accepted_at = Some(std::time::Instant::now());
                g.retries = 0;
                g.last_attempt = None;
                self.armed.store(false, Ordering::Release);
                self.accepted.fetch_add(1, Ordering::Relaxed);
                g.dev.take()
            } else {
                self.deferred_busy.fetch_add(1, Ordering::Relaxed);
                g.retries = g.retries.saturating_add(1);
                g.last_attempt = Some(std::time::Instant::now());
                if g.retries >= POST_HANDOFF_WAKE_MAX_RETRIES {
                    self.armed.store(false, Ordering::Release);
                    g.dev.take()
                } else {
                    None
                }
            }
        };
        drop(old_dev);
        accepted
    }
}

static POST_HANDOFF_WAKE: PostHandoffWakeLatch = PostHandoffWakeLatch::new();

#[cfg(test)]
thread_local! {
    static TEST_POST_HANDOFF_WAKE_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_post_handoff_wake_hook(f: Option<Box<dyn FnMut()>>) {
    TEST_POST_HANDOFF_WAKE_HOOK.with(|slot| *slot.borrow_mut() = f);
}

pub(super) fn latch_post_handoff_maintenance_wake(dev: ID3D12Device, generation: u64, due_epoch: u64) {
    super::super::real::register_sparse_post_handoff_wake(flush_post_handoff_maintenance_wake);
    POST_HANDOFF_WAKE.latch(dev, generation, due_epoch);
}

pub(super) fn disarm_post_handoff_maintenance_wake_if_epoch(generation: u64, epoch: u64) -> bool {
    POST_HANDOFF_WAKE.disarm_if_epoch(generation, epoch)
}

pub(super) fn note_post_handoff_worker_skipped() {
    POST_HANDOFF_WAKE.note_worker_skipped();
}

#[inline]
pub(super) fn post_handoff_wake_stats() -> (u64, u64, u64) {
    POST_HANDOFF_WAKE.stats()
}

pub(super) fn flush_post_handoff_maintenance_wake() {
    #[cfg(test)]
    {
        let handled = TEST_POST_HANDOFF_WAKE_HOOK.with(|slot| {
            if let Some(f) = slot.borrow_mut().as_mut() {
                f();
                true
            } else {
                false
            }
        });
        if handled {
            return;
        }
    }
    let _ = POST_HANDOFF_WAKE.flush_with(|dev, bytes| {
        super::super::vram::request_async_reclaim_for_maintenance(dev, bytes)
    });
}

/// Before a title submit on `queue`: what the title committed and decommitted mapped and unmapped
/// on the GPU, the tiles over CPU views and what they show, and the CPU writes at `dirty` (pages
/// of `page` bytes, sorted) uploaded; the queue then waits for all of it. `look`
/// (`UCL_ACTIVITY`) gets the look's times. Not `Ready`: the submit must not go (main's
/// preparation outcome); the journals of what did not go out are kept for the next submit.
pub(in crate::hle::d3d12x) unsafe fn before_execute(queue: &ID3D12CommandQueue, dirty: &[usize], page: usize, look: Option<&mut LookSample>) -> PreparationOutcome {
    before_execute_with_writes(queue, dirty, page, look, &[]).0
}

/// `before_execute` once more within a submit, for the lists that are `left` of it. What they write
/// is marked again (`left`, and what shaders were said to write): a tile they write into may show
/// another page since the first time, and marks and pins are that page's. The submit's
/// `TrackedWriteGuard` stays the one it has.
pub(in crate::hle::d3d12x) unsafe fn before_execute_again(queue: &ID3D12CommandQueue, left: &[(usize, usize)]) -> PreparationOutcome {
    before_execute_for(queue, &[], 0x1000, None, &[], Some(left)).0
}

pub(in crate::hle::d3d12x) unsafe fn before_execute_with_writes(
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    look: Option<&mut LookSample>,
    tracked_writes: &[(usize, usize)],
) -> (PreparationOutcome, Option<TrackedWriteGuard>) {
    before_execute_for(queue, dirty, page, look, tracked_writes, None)
}

unsafe fn before_execute_for(
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    mut look: Option<&mut LookSample>,
    tracked_writes: &[(usize, usize)],
    left: Option<&[(usize, usize)]>,
) -> (PreparationOutcome, Option<TrackedWriteGuard>) {
    if OWED_BUFFERS_COUNT.load(Ordering::Acquire) != 0 {
        retry_owed_buffers(false);
    }
    if look.is_some() {
        super::super::vram::begin_before_execute_timing();
    }
    let t_entry = std::time::Instant::now();
    let q = queue.as_raw() as usize;
    let t0 = look.is_some().then_some(t_entry);
    let (res, wake_reclaim_dev) = {
        let queue_gate = WAIT_GATES.lock().unwrap().entry(q).or_default().clone();
        let _queue_serial = queue_gate.lock().unwrap();
        let _upload_lifetime = UPLOAD_STATE_LIFETIME.read().unwrap();
        let (mut uploads, mut timing) = UploadGateTiming::acquire(look.is_some());
        let t_gated = t0.map(|_| std::time::Instant::now());
        if let (Some(sample), Some(t0), Some(t_gated)) = (look.as_deref_mut(), t0, t_gated) {
            sample.add_time(QUEUE_WAIT_US, t_gated.duration_since(t0));
        }
        let (outcome, tracked_guard, wake_dev) = before_execute_locked_with_writes(
            &STATE,
            queue,
            dirty,
            page,
            q,
            Some(&queue_gate),
            t_entry,
            t0,
            &mut look,
            &mut uploads,
            &mut timing,
            tracked_writes,
            left,
            false,
        );
        let times = timing.finish();
        drop(uploads.take());
        if let Some(sample) = look.as_deref_mut() {
            add_gate_times(&mut sample.0, SUBMIT_GATE_WAIT_US, SUBMIT_GATE_HOLD_US, None, times);
        }
        ((outcome, tracked_guard), wake_dev)
    };
    if let Some((dev, generation, due_epoch)) = wake_reclaim_dev {
        latch_post_handoff_maintenance_wake(dev, generation, due_epoch);
        if !super::super::real::in_sparse_submit_handoff() {
            flush_post_handoff_maintenance_wake();
        }
    }
    res
}

/// What `State::before_execute_on_with` came to.
pub(super) enum SubmitStep {
    /// prepared (`Ready`), or the outcome the submit gets (the journals were put back)
    Done(PreparationOutcome),
    /// an upload slot or ring room the GPU still holds: waited for with the locks let go, then again
    /// from the start (the journals were put back)
    Wait(WaitTicket),
    /// the state's generation changed under the parity record: again from the start
    Restart,
    /// a tile that the GPU writes a single value into has no memory (`State::imm_due`): the caller
    /// begins again (`PreparationOutcome::NoMemory`)
    Memory,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn before_execute_locked(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    q: usize,
    t_entry: std::time::Instant,
    t0: Option<std::time::Instant>,
    look: &mut Option<&mut LookSample>,
    uploads: &mut Option<UploadGuard>,
    timing: &mut UploadGateTiming,
) -> PreparationOutcome {
    before_execute_locked_with_policy(
        state_lock,
        queue,
        dirty,
        page,
        q,
        t_entry,
        t0,
        look,
        uploads,
        timing,
        true,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn before_execute_locked_with_policy(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    q: usize,
    t_entry: std::time::Instant,
    t0: Option<std::time::Instant>,
    look: &mut Option<&mut LookSample>,
    uploads: &mut Option<UploadGuard>,
    timing: &mut UploadGateTiming,
    allow_pre_handoff_park: bool,
) -> PreparationOutcome {
    before_execute_locked_with_writes(
        state_lock,
        queue,
        dirty,
        page,
        q,
        None,
        t_entry,
        t0,
        look,
        uploads,
        timing,
        &[],
        None,
        allow_pre_handoff_park,
    )
    .0
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn before_execute_locked_with_wake_for_test(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    q: usize,
    queue_gate: Option<&Arc<Mutex<()>>>,
    allow_pre_handoff_park: bool,
) -> (PreparationOutcome, Option<(ID3D12Device, u64, u64)>) {
    let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
    let mut look = None;
    let (outcome, _, wake) = before_execute_locked_with_writes(
        state_lock,
        queue,
        dirty,
        page,
        q,
        queue_gate,
        std::time::Instant::now(),
        None,
        &mut look,
        &mut uploads,
        &mut timing,
        &[],
        None,
        allow_pre_handoff_park,
    );
    let _ = timing.finish();
    drop(uploads.take());
    (outcome, wake)
}

#[allow(clippy::too_many_arguments)]
unsafe fn before_execute_locked_with_writes(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    q: usize,
    queue_gate: Option<&Arc<Mutex<()>>>,
    t_entry: std::time::Instant,
    t0: Option<std::time::Instant>,
    look: &mut Option<&mut LookSample>,
    uploads: &mut Option<UploadGuard>,
    timing: &mut UploadGateTiming,
    tracked_writes: &[(usize, usize)],
    left: Option<&[(usize, usize)]>,
    allow_pre_handoff_park: bool,
) -> (PreparationOutcome, Option<TrackedWriteGuard>, Option<(ID3D12Device, u64, u64)>) {
    let is_global = std::ptr::eq(state_lock, &STATE);
    if is_global {
        super::super::real::register_sparse_submit_verifier(verify_or_rewait_before_execute_raw);
        super::super::real::register_sparse_post_handoff_wake(flush_post_handoff_maintenance_wake);
    }
    let mut metric_runs = look.is_some().then_some(MetricRunTracker::Fresh);
    'prepare: loop {
    let t_started = t0.map(|_| std::time::Instant::now());
    let observed = if is_global { poll_retirement_fences() } else { Vec::new() };
    let t_lock = std::time::Instant::now();
    // (who had the lock when this began to wait for it: `UCL_LOOK_STATS=2`)
    let behind = (HOLDER.load(Ordering::Relaxed) as usize).min(HOLDERS - 1);
    FLUSHERS_WAITING.fetch_add(1, Ordering::AcqRel);
    let mut g = lock_first(state_lock, &SUBMITS_WAITING);
    FLUSHERS_WAITING.fetch_sub(1, Ordering::AcqRel);
    let held = is_global.then(|| holding(Holder::Submit));
    let t_got = super::super::write_watch_stats::deep().then(std::time::Instant::now);
    if is_global {
        forget_released(&mut g);
    }
    let Some(s) = g.as_mut() else {
        if let (Some(sample), Some(t_started)) = (look.as_deref_mut(), t_started) {
            sample.add_time(MAINTENANCE_US, t_started.elapsed());
        }
        note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
        return (PreparationOutcome::Ready, None, None);
    };
    if !s.serves_queue_with_gate(queue, queue_gate) {
        // (the windows' journals stay for the next submit on their own device)
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("sparse windows: a queue of another D3D12 device submitted; its lists cannot reach the windows, so nothing is uploaded or waited for there");
        }
        note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
        return (PreparationOutcome::Ready, None, None);
    }
    let mut mirror_write_asks = Vec::new();
    if is_global {
        if MIRROR_ASKING.swap(false, Ordering::AcqRel) {
            s.asks.append(&mut MIRROR_ASKS.lock().unwrap());
        }
        if REMAPPING.swap(false, Ordering::AcqRel) {
            take_remaps(&mut s.remaps, &mut REMAPS.lock().unwrap());
        }
        if MIRROR_WRITE_ASKING.swap(false, Ordering::AcqRel) {
            mirror_write_asks =
                std::mem::take(&mut *MIRROR_WRITE_ASKS.lock().unwrap_or_else(|e| e.into_inner()));
        }
        let write_asks = if WRITE_ASKING.swap(false, Ordering::AcqRel) {
            std::mem::take(&mut *WRITE_ASKS.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            Vec::new()
        };
        let missing = if lazy_windows() { s.missing_lazy_windows(&write_asks) } else { 0 };
        if missing != 0 {
            if !mirror_write_asks.is_empty() {
                MIRROR_WRITE_ASKS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(mirror_write_asks);
                MIRROR_WRITE_ASKING.store(true, Ordering::Release);
            }
            if !write_asks.is_empty() {
                WRITE_ASKS.lock().unwrap_or_else(|e| e.into_inner()).extend(write_asks);
                WRITE_ASKING.store(true, Ordering::Release);
            }
            drop(held);
            drop(g);
            drop(observed);
            materialize_window_mask(missing);
            continue 'prepare;
        }
        if !write_asks.is_empty() {
            s.give_memory(&write_asks);
        }
    }
    let waited = t_lock.elapsed().as_micros() as u64;
    PHASES[0].fetch_add(waited, Ordering::Relaxed);
    // (the gates before the lock count with it: all of `before_execute` is the submit's sparse time)
    SUBMIT_US.fetch_add(waited + t_lock.duration_since(t_entry).as_micros() as u64, Ordering::Relaxed);
    if let Some(t_got) = t_got {
        LOCK_SPLIT.add(LS_WAIT, (t_got - t_lock).as_micros() as u64);
        LOCK_SPLIT.add(LS_ALL, waited);
        HELD.add(HOLDERS + behind, (t_got - t_lock).as_micros() as u64);
    }
    let uav_write_tiles = if mirror_write_asks.is_empty() {
        Vec::new()
    } else {
        s.window_tiles_for(&mirror_write_asks.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>())
    };
    let tracked_write_tiles = if let Some(left) = left {
        s.window_tiles_for(&[left, &shader_writes_asked()].concat())
    } else if tracked_writes.is_empty() {
        Vec::new()
    } else {
        s.window_tiles_for(tracked_writes)
    };
    let mut staged = StagedMirrorGpuWrite {
        mirror_write_asks,
        ..Default::default()
    };
    if is_global {
        s.imm_due = due_tiles();
    }
    let (step, excess) = s.before_execute_on_with_policy_and_writes(
        queue,
        dirty,
        page,
        &observed,
        look.as_deref_mut(),
        &mut metric_runs,
        t_started,
        allow_pre_handoff_park,
        &uav_write_tiles,
        &tracked_write_tiles,
        &mut staged,
    );
    let outcome = match step {
        SubmitStep::Restart => {
            s.rollback_staged_mirror_gpu_writes(&mut staged);
            let pending_prio = s.take_pending_priority_heaps();
            drop(held);
            drop(g);
            drop(observed);
            drop(excess);
            restore_mirror_write_asks(is_global, &mut staged);
            if pending_prio.is_some() {
                timing.with_released(uploads, || apply_pending_priorities(pending_prio));
            }
            continue 'prepare;
        }
        SubmitStep::Wait(ticket) => {
            // `to_zero` and `retry_pages` were restored before ownership is released. Another
            // queue may consume either journal; reacquisition is included in UPLOAD_WAIT_US and the
            // next iteration always rebuilds its plan from current state.
            s.rollback_staged_mirror_gpu_writes(&mut staged);
            let pending_prio = s.take_pending_priority_heaps();
            drop(held);
            drop(g);
            drop(observed);
            drop(excess);
            restore_mirror_write_asks(is_global, &mut staged);
            let wait_started = t0.map(|_| std::time::Instant::now());
            if !timing.with_released(uploads, || {
                apply_pending_priorities(pending_prio);
                wait_upload_released(ticket)
            }) {
                if let (Some(sample), Some(wait_started)) = (look.as_deref_mut(), wait_started) {
                    sample.add_time(UPLOAD_WAIT_US, wait_started.elapsed());
                }
                note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
                return (PreparationOutcome::RetryRequired, None, None);
            }
            if let (Some(sample), Some(wait_started)) = (look.as_deref_mut(), wait_started) {
                sample.add_time(UPLOAD_WAIT_US, wait_started.elapsed());
            }
            continue 'prepare;
        }
        SubmitStep::Memory => {
            s.rollback_staged_mirror_gpu_writes(&mut staged);
            let pending_prio = s.take_pending_priority_heaps();
            drop(held);
            drop(g);
            drop(observed);
            drop(excess);
            restore_mirror_write_asks(is_global, &mut staged);
            timing.release(uploads);
            apply_pending_priorities(pending_prio);
            note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
            return (PreparationOutcome::NoMemory, None, None);
        }
        SubmitStep::Done(outcome) => outcome,
    };
    let pending_prio = s.take_pending_priority_heaps();
    if outcome != PreparationOutcome::Ready || !s.uploads_ordered {
        s.rollback_staged_mirror_gpu_writes(&mut staged);
        if is_global && !s.uploads_ordered {
            super::super::real::set_sparse_uploads_unordered(true);
        }
        let final_outcome = if outcome == PreparationOutcome::Ready {
            PreparationOutcome::ExecutedUntracked
        } else {
            outcome
        };
        drop(held);
        drop(g);
        drop(observed);
        drop(excess);
        restore_mirror_write_asks(is_global, &mut staged);
        timing.release(uploads);
        apply_pending_priorities(pending_prio);
        note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
        return (final_outcome, None, None);
    }
    // the queue waits for the uploads and tile mappings (outside the lock; given back if it fails)
    s.commit_staged_mirror_gpu_writes(&staged);
    let value = s.value;
    let generation = s.generation;
    let link_epoch = s.link_epoch;
    let handoff_gate = s.handoff_gate();
    let remap_gen = super::super::real::current_sparse_remap_gen();
    let wake_reclaim_dev = (!allow_pre_handoff_park
        && s.free.has_deferred_submit_compact_due())
    .then(|| (s.dev.clone(), generation, s.free.deferred_submit_compact_epoch));
    if is_global {
        super::super::real::set_sparse_uploads_unordered(false);
    }
    // Arm the production sparse submission consumer guard STILL UNDER `STATE` so no concurrent
    // parked migration poll can commit between capturing `value` (`V`) and final `Execute`.
    super::super::real::note_sparse_prepared_for_submit(q, handoff_gate, remap_gen, value);
    let tracked_guard = if s.page_views.is_some() && !tracked_writes.is_empty() {
        s.register_in_flight_writes(tracked_writes, link_epoch)
    } else {
        None
    };
    let previous = s.waited.get(&q).copied();
    let wait = reserve_queue_wait(&mut s.waited, q, value).then(|| (s.fence.clone(), value, previous));
    drop(held);
    drop(g);
    drop(observed);
    // (recycled copy-back jobs past the pool's cap drop outside all locks)
    drop(excess);
    // Release UPLOAD_GATE before waiting for the queue's submit lease: another thread holding that
    // lease may need UPLOAD_GATE in its after-execute stage. WAIT_GATES[q] stays held so the order
    // of waits on this queue is unchanged.
    timing.release(uploads);
    apply_pending_priorities(pending_prio);
    if let Some((fence, value, previous)) = wait {
        let waited = super::super::queue_submit::with(q, || {
            let res = super::super::real::native_queue_wait(queue, &fence, value);
            if res.is_ok() {
                record_ran_behind(q, generation, value, link_epoch);
            }
            res
        });
        if waited.is_err() {
            super::super::real::disarm_sparse_prepared_for_submit(q);
            drop(tracked_guard);
            drop(wake_reclaim_dev);
            {
                let mut g = state_lock.lock().unwrap();
                if let Some(s) = g.as_mut().filter(|s| s.fence.as_raw() == fence.as_raw()) {
                    if s.waited.get(&q) == Some(&value) {
                        rollback_queue_wait(&mut s.waited, q, value, previous);
                    }
                    s.rollback_committed_mirror_gpu_writes(&mut staged);
                }
            }
            restore_mirror_write_asks(is_global, &mut staged);
            note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
            return (PreparationOutcome::RetryRequired, None, None);
        }
        super::super::list_x::note_internal_wait(q, "sparse uploads and tile mappings", &fence, value);
    } else if ran_behind_for(q).is_none_or(|(g, _, e)| g != generation || e < link_epoch) {
        // Even when no GPU wait is needed (e.g. a refused GPU-view tile linked in this submit's
        // preparation without raising `s.value`), advance `RAN_BEHIND`'s `link_epoch` inside the
        // queue lease so this submit's immediates match the bindings it prepared.
        super::super::queue_submit::with(q, || {
            record_ran_link_epoch(q, generation, link_epoch);
        });
    }
    if is_global {
        keep_shader_writes(&staged.mirror_write_asks);
    }
    note_transfer_metrics_tracker(look.as_deref_mut(), metric_runs.as_ref());
    return (PreparationOutcome::Ready, tracked_guard, wake_reclaim_dev);
    }
}

/// Final submission-turn sparse remap/ordering verification invoked from `real.rs` strictly inside
/// `queue_submit::with(q)` BEFORE native `ExecuteCommandLists`.
///
/// Lock order: caller holds `queue_submit(q)`. This verifier NEVER acquires `WAIT_GATES`,
/// `UPLOAD_STATE_LIFETIME`, or `UPLOAD_GATE`; it acquires `state_lock` briefly (`queue_submit(q)
/// -> STATE`) and drops `state_lock` before issuing re-entrant `issue_wait` on `queue`.
///
/// - If `!s.uploads_ordered`: fails closed (`false`) so native `ExecuteCommandLists` is aborted.
/// - If a sparse pool compaction/migration committed after preparation (`cur_global_gen !=
///   prepared_remap_gen`, `s.free.remap_gen != 0 && s.free.remap_gen != prepared_remap_gen`, or
///   `s.free.last_remap_val > prepared_val`), reserves and issues a covering GPU `Wait(Vnew)` on
///   `queue`. On `Wait` failure, rolls back `s.waited[q]` to its prior value and returns `false`.
pub(super) unsafe fn verify_or_rewait_before_execute_with(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    prepared_remap_gen: u64,
    prepared_val: u64,
    mut issue_wait: impl FnMut(&ID3D12CommandQueue, &ID3D12Fence, u64) -> bool,
) -> bool {
    let is_global = std::ptr::eq(state_lock, &STATE);
    let q = queue.as_raw() as usize;
    let cur_global_gen = super::super::real::current_sparse_remap_gen();
    let (wait, generation, link_epoch, current_val, new_gen) = {
        let mut g = state_lock.lock().unwrap();
        let Some(s) = g.as_mut() else {
            return !(is_global && super::super::real::sparse_uploads_unordered());
        };
        if !s.serves_queue(queue) {
            return true;
        }
        if !s.uploads_ordered {
            if is_global {
                super::super::real::set_sparse_uploads_unordered(true);
            }
            return false;
        }
        let remap_changed = cur_global_gen != prepared_remap_gen
            || (s.free.remap_gen != 0 && s.free.remap_gen != prepared_remap_gen)
            || s.free.last_remap_val > prepared_val;
        let value = s.value;
        let generation = s.generation;
        let link_epoch = s.link_epoch;
        let new_gen = cur_global_gen.max(s.free.remap_gen);
        if !remap_changed && s.waited.get(&q).copied().unwrap_or(0) >= value {
            if is_global {
                super::super::real::update_sparse_prepared_for_submit(q, new_gen, value);
            }
            return true;
        }
        let previous = s.waited.get(&q).copied();
        let wait = reserve_queue_wait(&mut s.waited, q, value)
            .then(|| (s.fence.clone(), value, previous));
        (wait, generation, link_epoch, value, new_gen)
    };
    if let Some((fence, value, previous)) = wait {
        if !issue_wait(queue, &fence, value) {
            let mut g = state_lock.lock().unwrap();
            if let Some(s) = g.as_mut().filter(|s| {
                s.fence.as_raw() == fence.as_raw() && s.waited.get(&q) == Some(&value)
            }) {
                rollback_queue_wait(&mut s.waited, q, value, previous);
            }
            return false;
        }
        record_ran_behind(q, generation, value, link_epoch);
        super::super::list_x::note_internal_wait(q, "sparse pool compaction rewait", &fence, value);
    }
    if is_global {
        super::super::real::update_sparse_prepared_for_submit(q, new_gen, current_val);
    }
    true
}

pub(super) unsafe fn verify_or_rewait_before_execute_in(
    state_lock: &Mutex<Option<State>>,
    queue: &ID3D12CommandQueue,
    prepared_remap_gen: u64,
    prepared_val: u64,
) -> bool {
    verify_or_rewait_before_execute_with(
        state_lock,
        queue,
        prepared_remap_gen,
        prepared_val,
        |q, fence, val| super::super::real::native_queue_wait(q, fence, val).is_ok(),
    )
}

unsafe fn verify_or_rewait_before_execute_raw(
    queue_raw: *mut c_void,
    prepared_remap_gen: u64,
    prepared_val: u64,
) -> bool {
    let Some(queue) = ID3D12CommandQueue::from_raw_borrowed(&queue_raw) else {
        return false;
    };
    verify_or_rewait_before_execute_in(&STATE, queue, prepared_remap_gen, prepared_val)
}

impl State {
    /// The tiles of a buffer placed at `[start, start + len)` (`place_buffer`, `start` a tile's),
    /// with video memory where they can have it: a tile of a GPU view shows its CPU view
    /// (`new_mirror`, with no committed page and past `mirror_cap` too: the buffer needs the tile,
    /// and maps it once), the others are the
    /// window's own, with the pages committed there.
    pub(super) unsafe fn buffer_tiles(&mut self, start: usize, len: usize) -> Vec<(usize, (u32, u32))> {
        let end = start + len;
        let mut over: Vec<(usize, usize)> = Vec::new();
        for t in (start..end).step_by(TILE) {
            if self.mapped.contains_key(&t) || self.window_index(t).is_none() {
                continue;
            }
            if let Some(c) = self.mirror_src.get(&t).copied().or_else(|| buffer_source(tile_shows(t))) {
                over.push((t, c));
            }
        }
        if !over.is_empty() {
            // linked before their CPU tiles' pages are asked about (`holes_now`), and given up
            // when their pair went meanwhile, linked again when their page changed (as in
            // `take_asks`)
            over.retain_mut(|(t, c)| {
                if self.mirror_src.contains_key(t) {
                    return true;
                }
                // Re-check `tile_shows` after `link_mirror` (each extra round needs another move
                // of the same page under `AWAY`, so the loop terminates).
                self.link_mirror(*t, *c);
                loop {
                    match buffer_source(tile_shows(*t)) {
                        Some(now) if now == *c => break true,
                        Some(now) => {
                            self.unlink_kept(*t);
                            self.link_mirror(*t, now);
                            *c = now;
                        }
                        None => break !self.unlink_mirror(*t),
                    }
                }
            });
            let holes = self.holes_now(&over.iter().map(|o| o.1).collect::<Vec<_>>());
            // Remember any `over` tiles whose mapping is still unsent in `pending` before the take
            // loop: `take_mirror_tile` removes a reused tile from `parked`/`kept` immediately so a
            // later `take_tile` OOM recovery cannot quarantine it, which would otherwise cause
            // `flush_pending` inside `take_tile` to discard that tile's unsent mapping before
            // `put_mirror_tile` inserts it into `mapped`.
            let unsent_pending: FxHashSet<usize> = if self.pending.is_empty() {
                FxHashSet::default()
            } else {
                let pend: FxHashSet<usize> = self.pending.iter().copied().collect();
                over.iter().map(|&(t, _)| t).filter(|t| pend.contains(t)).collect()
            };
            let mut taken: Vec<(usize, usize, u16, MirrorTileChoice)> = Vec::with_capacity(over.len());
            let budget_active = super::super::vram::local_budget_enabled();
            let mut allow_new_heap = true;
            for (&(t, c), h) in over.iter().zip(holes) {
                if let Some(choice) = self.take_mirror_tile(t, batch_mirror_force(budget_active, allow_new_heap)) {
                    taken.push((t, c, h, choice));
                } else {
                    allow_new_heap = false;
                    if let Some(pv) = self.page_views.as_mut() {
                        pv.counts.buffer_tiles_left_out += 1;
                    }
                }
            }
            if self.page_views.is_some() && !taken.is_empty() {
                let view_ws: Vec<usize> = taken
                    .iter()
                    .map(|&(t, _, _, _)| t)
                    .filter(|&t| self.has_view_or_again(t))
                    .collect();
                if !view_ws.is_empty() {
                    self.no_views_at(&view_ws);
                }
            }
            for (t, c, h, choice) in taken {
                let was_reuse = matches!(choice, MirrorTileChoice::Reuse(_));
                self.put_mirror_tile(t, c, h, choice);
                if was_reuse && unsent_pending.contains(&t) {
                    self.pending.push(t);
                }
            }
        }
        // tiles listed with no video memory get it for the buffer (before `ensure_mapped`, which
        // sends what is pending or asks for it soon); one that finds none is left out
        let mut reused = Vec::new();
        self.materialize(start, len, true, &mut reused);
        self.to_zero.extend(reused);
        self.ensure_mapped(start, len, |t| {
            let holes = query_tile_holes(t);
            (holes, !holes)
        });
        (start..end).step_by(TILE).filter_map(|t| self.mapped.get(&t).filter(|e| e.pool != LAZY).map(|e| (t, e.pool))).collect()
    }

    /// Retry mapping previously refused tiles `missing` of live placed buffer `res` (`raw`, aligned
    /// base `start`). Returns `(still_missing, newly_mapped_count, alloc_failed)`.
    unsafe fn map_owed_buffer_tiles(
        &mut self,
        res: &ID3D12Resource,
        raw: usize,
        start: usize,
        missing: &[usize],
        allow_alloc: bool,
    ) -> (Vec<usize>, usize, bool) {
        let Some(existing) = self.buffers.get(&raw) else {
            return (Vec::new(), 0, false);
        };
        let already: FxHashSet<usize> = if existing.is_empty() {
            FxHashSet::default()
        } else {
            existing.iter().map(|&(t, _)| t).collect()
        };
        let mut newly_mapped: Vec<(usize, (u32, u32))> = Vec::new();
        let mut need_alloc: Vec<usize> = Vec::new();
        for &t in missing {
            if (!already.is_empty() && already.contains(&t)) || self.window_index(t).is_none() {
                continue;
            }
            if let Some(e) = self.mapped.get(&t).filter(|e| e.pool != LAZY) {
                newly_mapped.push((t, e.pool));
            } else {
                need_alloc.push(t);
            }
        }
        let mut alloc_failed = false;
        // (tiles whose part of the window is not mapped: no lack of pool tiles, others get theirs)
        let mut still_missing: Vec<usize> = Vec::new();
        need_alloc.retain(|&t| {
            let open = self.tile_open(t);
            if !open {
                still_missing.push(t);
            }
            open
        });
        if !need_alloc.is_empty() {
            need_alloc.sort_unstable();
            need_alloc.dedup();
            if allow_alloc {
                // Coalesce sorted missing tile addresses into contiguous runs so `buffer_tiles`
                // handles mirrors, lazy materialization, and own tiles identically to placement.
                let mut i = 0;
                while i < need_alloc.len() {
                    let run_start = need_alloc[i];
                    let mut run_end = run_start + TILE;
                    i += 1;
                    while i < need_alloc.len() && need_alloc[i] == run_end {
                        run_end += TILE;
                        i += 1;
                    }
                    let expected = (run_end - run_start) / TILE;
                    let got = self.buffer_tiles(run_start, run_end - run_start);
                    if got.len() < expected {
                        alloc_failed = true;
                        break;
                    }
                }
            }
            for t in need_alloc {
                if let Some(e) = self.mapped.get(&t).filter(|e| e.pool != LAZY) {
                    newly_mapped.push((t, e.pool));
                } else {
                    still_missing.push(t);
                }
            }
            still_missing.sort_unstable();
        }
        let count = newly_mapped.len();
        if count > 0 {
            self.mapping_epoch = self.mapping_epoch.wrapping_add(1);
            self.map_tiles(res, start, &newly_mapped);
            for &(t, tile) in &newly_mapped {
                *self.pinned.entry(tile).or_default() += 1;
                *self.pinned_at.entry((t, tile)).or_default() += 1;
            }
            if let Some(buf_tiles) = self.buffers.get_mut(&raw) {
                buf_tiles.extend(newly_mapped);
            }
            self.signal();
        }
        (still_missing, count, alloc_failed)
    }
}

/// A buffer the title places at `va` in a sparse window (`bytes` long, `desc` the PC
/// description): a reserved resource over the window's tiles there, starting at the 64 KiB
/// below `va` (returned: its distance from there).
pub unsafe fn place_buffer(this: *mut c_void, va: usize, desc: &D3D12_RESOURCE_DESC, state: u32, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<(crate::util::HRESULT, usize)> {
    let start = va & !(TILE - 1);
    let bytes = desc.Width as usize;
    if bytes > 0 {
        ensure_windows_in_range(start, (va - start).saturating_add(bytes));
    }
    let _placement = PLACEMENT.lock().unwrap();
    place_buffer_in(
        &STATE,
        &FORGOTTEN,
        va,
        desc,
        state,
        |d| {
            let hr = super::super::real::dev_create_reserved_resource(this, d as *const _ as usize, state as usize, 0, riid, ppv);
            (hr >= 0 && !ppv.is_null() && !(*ppv).is_null()).then_some((hr, *ppv))
        },
        |raw| {
            if !ppv.is_null() && *ppv == raw {
                *ppv = std::ptr::null_mut();
            }
            drop(ID3D12Resource::from_raw(raw));
        },
    )
}

pub(super) struct OwedBuffer {
    pub(super) start: usize,
    pub(super) missing: Vec<usize>,
}

/// Live placed buffers whose initial `buffer_tiles` left one or more tiles unmapped under
/// `UCL_LOCAL_BUDGET`. Serialized against final `Release` in `real::resource_calls::res_release`
/// (same lifetime-gate pattern as `vram::TRACKED_SRV_LIFETIMES`) so `retry_owed_buffers` can
/// safely upgrade raw pointers to strong `ID3D12Resource` handles without holding `STATE` or
/// leaking the buffer.
pub(super) static OWED_BUFFERS: std::sync::LazyLock<Mutex<FxHashMap<usize, OwedBuffer>>> =
    std::sync::LazyLock::new(Default::default);
pub(super) static OWED_BUFFERS_COUNT: AtomicUsize = AtomicUsize::new(0);
static OWED_LAST_RECLAIM_EPOCH: AtomicU64 = AtomicU64::new(u64::MAX);

/// Whether any live placed buffer currently owes unmapped tiles.
pub(in crate::hle::d3d12x) fn has_owed_buffers() -> bool {
    OWED_BUFFERS_COUNT.load(Ordering::Acquire) != 0
}

/// Keep only elements of strictly-sorted `dst` that also appear in strictly-sorted `keep_sorted`,
/// in O(n + m) time with zero allocations.
pub(super) fn retain_sorted_intersection(dst: &mut Vec<usize>, keep_sorted: &[usize]) {
    debug_assert!(dst.windows(2).all(|w| w[0] < w[1]));
    debug_assert!(keep_sorted.windows(2).all(|w| w[0] < w[1]));
    let (mut i, mut j, mut out) = (0usize, 0usize, 0usize);
    while i < dst.len() && j < keep_sorted.len() {
        match dst[i].cmp(&keep_sorted[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dst[out] = dst[i];
                out += 1;
                i += 1;
                j += 1;
            }
        }
    }
    dst.truncate(out);
}

#[cfg(test)]
pub(super) static TEST_OWED_RETRY_PASSES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// One-shot test hook run in `place_buffer_in_with_owed` right before inserting into
    /// `OWED_BUFFERS`, used to deterministically test the Dekker `RECLAIM_OPEN_EPOCH` inline retry.
    pub(super) static TEST_BEFORE_OWED_INSERT: std::cell::RefCell<Option<Box<dyn FnOnce(usize)>>> =
        const { std::cell::RefCell::new(None) };
}

pub(in crate::hle::d3d12x) struct OwedBufferLifetimeGuard(std::sync::MutexGuard<'static, FxHashMap<usize, OwedBuffer>>);

/// Serialize final `res_release` of an owed placed buffer against `retry_owed_buffers` taking a
/// strong COM reference. Fast-path returns `None` with one `Acquire` load when no buffer owes tiles.
pub(in crate::hle::d3d12x) fn lock_owed_buffer_lifetime(res: usize) -> Option<OwedBufferLifetimeGuard> {
    if OWED_BUFFERS_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let g = OWED_BUFFERS.lock().unwrap();
    g.contains_key(&res).then_some(OwedBufferLifetimeGuard(g))
}

/// Remove `res` from `OWED_BUFFERS` while `res_release` holds the lifetime guard at logical zero.
pub(in crate::hle::d3d12x) fn forget_owed_buffer_locked(res: usize, guard: Option<&mut OwedBufferLifetimeGuard>) {
    if let Some(g) = guard {
        if g.0.remove(&res).is_some() {
            OWED_BUFFERS_COUNT.store(g.0.len(), Ordering::SeqCst);
        }
    }
}

/// Size in bytes of one sparse tile pool heap (`POOL_TILES * TILE`).
pub(in crate::hle::d3d12x) const fn pool_heap_bytes() -> u64 {
    POOL_TILES as u64 * TILE as u64
}

/// Retry mapping any owed tiles on live placed buffers.
/// - `force == true` (called from `ucl-local-reclaim` after local usage drops under budget, either
///   post-reclaim or on its periodic timer poll): clears `State::no_memory` and allocates tiles.
/// - `force == false` (called at the top of `before_execute_with_writes` outside all locks): skips
///   with zero locks/clones/AddRefs while `SPARSE_RECLAIM_OPEN_EPOCH` has not moved since the last
///   pass, avoiding per-submit lock/retry churn under streaming while usage stays over budget.
pub(in crate::hle::d3d12x) fn retry_owed_buffers(force: bool) -> usize {
    if OWED_BUFFERS_COUNT.load(Ordering::SeqCst) == 0 {
        return 0;
    }
    if !force {
        let rec_ep = super::super::vram::local_budget_sparse_reclaim_open_epoch();
        if rec_ep == OWED_LAST_RECLAIM_EPOCH.load(Ordering::Acquire) {
            // (a part of a window that could not be mapped is nobody's budget: asked for again as
            // soon as it may be, and pool tiles once in a while unless those are short)
            static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
            let now = std::time::Instant::now();
            let due = super::super::view_parts::global().is_some_and(|p| p.take_due(now) || super::super::view_parts::retry_due(&LAST, now));
            if !due {
                return 0;
            }
            return unsafe { retry_owed_buffers_in(&STATE, &FORGOTTEN, &OWED_BUFFERS, Some(&OWED_BUFFERS_COUNT), false) };
        }
    }
    unsafe {
        retry_owed_buffers_in(&STATE, &FORGOTTEN, &OWED_BUFFERS, Some(&OWED_BUFFERS_COUNT), true)
    }
}

pub(super) unsafe fn retry_owed_buffers_in(
    state_lock: &Mutex<Option<State>>,
    forgotten: &Mutex<Vec<usize>>,
    owed_buffers: &Mutex<FxHashMap<usize, OwedBuffer>>,
    owed_count: Option<&AtomicUsize>,
    force: bool,
) -> usize {
    let is_global = std::ptr::eq(state_lock, &STATE);
    let rec_ep_before = super::super::vram::local_budget_sparse_reclaim_open_epoch();
    #[cfg(test)]
    if is_global {
        TEST_OWED_RETRY_PASSES.fetch_add(1, Ordering::Relaxed);
    }

    // 1. Snapshot live owed buffers and take strong COM references while holding ONLY `owed_buffers`
    //    (never `STATE`). `res_release` holds `owed_buffers` across its final refcount decrement.
    let snapshot: Vec<(usize, ID3D12Resource, usize, Vec<usize>)> = {
        let g = owed_buffers.lock().unwrap();
        if g.is_empty() {
            return 0;
        }
        g.iter()
            .filter_map(|(&raw, entry)| {
                let p = raw as *mut c_void;
                let res = ID3D12Resource::from_raw_borrowed(&p).cloned()?;
                Some((raw, res, entry.start, entry.missing.clone()))
            })
            .collect()
    };
    if snapshot.is_empty() {
        return 0;
    }

    // 2. Under `STATE` alone (never holding `owed_buffers`), map any newly available tiles.
    let mut updates: Vec<(usize, Vec<usize>)> = Vec::with_capacity(snapshot.len());
    let mut mapped_total = 0usize;
    let mut any_changed = false;
    let mut pending_prio = None;
    {
        let mut g = lock_state_in(state_lock, forgotten);
        let _held = is_global.then(|| holding(Holder::Buffers));
        if let Some(s) = g.as_mut() {
            if force {
                s.no_memory = None;
            }
            let mut allow_alloc = force || !s.short_of_memory();
            for &(raw, ref res, start, ref missing) in &snapshot {
                let (still_missing, mapped_now, alloc_failed) =
                    s.map_owed_buffer_tiles(res, raw, start, missing, allow_alloc);
                mapped_total += mapped_now;
                if mapped_now > 0 || still_missing.len() != missing.len() {
                    any_changed = true;
                }
                if alloc_failed {
                    allow_alloc = false;
                }
                updates.push((raw, still_missing));
            }
            pending_prio = s.take_pending_priority_heaps();
        }
    }
    apply_pending_priorities(pending_prio);

    // 3. Under `owed_buffers` alone, merge-intersect remaining missing sets in O(n + m) time
    //    (commutative under concurrent retries; never resurrects a removed buffer). Skip the
    //    lock entirely when nothing changed.
    if any_changed {
        let mut g = owed_buffers.lock().unwrap();
        for (raw, still_missing) in updates {
            if let Some(entry) = g.get_mut(&raw) {
                retain_sorted_intersection(&mut entry.missing, &still_missing);
                if entry.missing.is_empty() {
                    g.remove(&raw);
                }
            }
        }
        if let Some(cnt) = owed_count {
            cnt.store(g.len(), Ordering::SeqCst);
        }
    }

    if is_global {
        OWED_LAST_RECLAIM_EPOCH.store(rec_ep_before, Ordering::Release);
    }

    // 4. Drop strong `ID3D12Resource` handles strictly outside all locks.
    drop(snapshot);
    mapped_total
}

pub(super) unsafe fn place_buffer_in(
    state_lock: &Mutex<Option<State>>,
    forgotten: &Mutex<Vec<usize>>,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    create: impl FnOnce(&D3D12_RESOURCE_DESC) -> Option<(crate::util::HRESULT, *mut c_void)>,
    on_abort: impl FnOnce(*mut c_void),
) -> Option<(crate::util::HRESULT, usize)> {
    let is_global = std::ptr::eq(state_lock, &STATE);
    place_buffer_in_with_owed(
        state_lock,
        forgotten,
        is_global.then(|| (&*OWED_BUFFERS, &OWED_BUFFERS_COUNT)),
        va,
        desc,
        state,
        create,
        on_abort,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn place_buffer_in_with_owed(
    state_lock: &Mutex<Option<State>>,
    forgotten: &Mutex<Vec<usize>>,
    owed: Option<(&Mutex<FxHashMap<usize, OwedBuffer>>, &AtomicUsize)>,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    create: impl FnOnce(&D3D12_RESOURCE_DESC) -> Option<(crate::util::HRESULT, *mut c_void)>,
    on_abort: impl FnOnce(*mut c_void),
) -> Option<(crate::util::HRESULT, usize)> {
    let start = va & !(TILE - 1);
    let delta = va - start;
    let bytes = desc.Width as usize;
    if bytes == 0 {
        return None;
    }
    let end = va.checked_add(bytes)?.checked_sub(1)?;
    let is_global = std::ptr::eq(state_lock, &STATE);
    let generation = {
        let g = lock_state_in(state_lock, forgotten);
        let _held = is_global.then(|| holding(Holder::Buffers));
        let s = g.as_ref()?;
        s.window_index(start)?;
        s.window_index(end)?;
        s.fence.clone()
    };
    let mut d = *desc;
    d.Width = (delta + bytes) as u64;
    d.Alignment = 0;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    // Reserved buffers only accept NONE or ALLOW_UNORDERED_ACCESS (strip console flags and ALLOW_CROSS_ADAPTER).
    d.Flags &= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if state & (D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32 | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32) != 0 {
        d.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    }
    // Driver creation may call back into a release path which needs `STATE`. Revalidate the
    // strongly owned fence generation before publishing the resulting resource.
    let (hr, raw) = create(&d)?;
    let mut g = lock_state_in(state_lock, forgotten);
    let held = is_global.then(|| holding(Holder::Buffers));
    let valid = g.as_ref().is_some_and(|s| {
        s.fence.as_raw() == generation.as_raw() && s.window_index(start).is_some() && s.window_index(end).is_some()
    });
    let Some(res) = valid.then(|| ID3D12Resource::from_raw_borrowed(&raw).cloned()).flatten() else {
        drop(held);
        drop(g);
        drop(generation);
        on_abort(raw);
        return None;
    };
    let s = g.as_mut().unwrap();
    // (a name for what a device removal reports about an address, `real::log_device_removed`)
    let _ = res.SetName(&windows::core::HSTRING::from(format!("title buffer over tiles at {va:#x} ({bytes:#x} bytes)")));
    // its tiles: the window's video memory at the same addresses; probe actual OS commitment
    // so uncommitted pages (e.g. [start, va) or reserved tails) stay marked as holes (of the CPU
    // view a tile of a GPU view shows)
    let epoch_before = super::super::vram::local_budget_sparse_reclaim_open_epoch();
    let tiles = s.buffer_tiles(start, delta + bytes);
    // (a part of the window that is not mapped yet, `view_parts`, is mapped later too)
    let missing_tiles: Vec<usize> = if super::super::vram::local_budget_enabled() || s.parts.is_some() {
        let mapped_set: FxHashSet<usize> = tiles.iter().map(|&(t, _)| t).collect();
        (start..start + delta + bytes)
            .step_by(TILE)
            .filter(|&t| s.window_index(t).is_some() && !mapped_set.contains(&t))
            .collect()
    } else {
        Vec::new()
    };
    s.mapping_epoch = s.mapping_epoch.wrapping_add(1);
    // (`UCL_VIEW_POISON`: its tiles without video memory show the poison tile as the window's do)
    s.poison_all(&res, (delta + bytes).div_ceil(TILE) as u32);
    s.map_tiles(&res, start, &tiles);
    if s.buffers.contains_key(&(raw as usize)) {
        forget_in(s, raw as usize);
    }
    for &(t, tile) in &tiles {
        *s.pinned.entry(tile).or_default() += 1;
        *s.pinned_at.entry((t, tile)).or_default() += 1;
    }
    s.buffers.insert(raw as usize, tiles);
    s.signal();
    let dev_for_poll =
        (!missing_tiles.is_empty() && super::super::vram::local_budget_any_active()).then(|| s.dev.clone());
    let pending_prio = s.take_pending_priority_heaps();
    drop(held);
    drop(g);
    apply_pending_priorities(pending_prio);
    // Record owed tiles strictly after dropping `STATE` (never nesting `STATE` and `OWED_BUFFERS`)
    // and strictly while `res` is still alive on the stack before returning it to the title.
    if !missing_tiles.is_empty() {
        let missing_count = missing_tiles.len() as u64;
        if let Some((owed_map, owed_cnt)) = owed {
            #[cfg(test)]
            if let Some(hook) = TEST_BEFORE_OWED_INSERT.with(|c| c.borrow_mut().take()) {
                hook(raw as usize);
            }
            if is_global {
                OWED_LAST_RECLAIM_EPOCH.store(epoch_before, Ordering::Release);
            }
            {
                let mut om = owed_map.lock().unwrap();
                om.insert(raw as usize, OwedBuffer { start, missing: missing_tiles });
                owed_cnt.store(om.len(), Ordering::SeqCst);
            }
            if let Some(dev) = dev_for_poll.as_ref() {
                super::super::vram::note_local_budget_buffer_tiles_refused(dev, missing_count);
            }
            // If `ucl-local-reclaim` opened the sparse budget before we published `owed_cnt`
            // (Dekker pair with `SPARSE_RECLAIM_OPEN_EPOCH`), run one retry pass now while holding
            // zero locks.
            if super::super::vram::local_budget_sparse_reclaim_open_epoch() != epoch_before {
                retry_owed_buffers_in(state_lock, forgotten, owed_map, Some(owed_cnt), true);
            }
        } else if let Some(dev) = dev_for_poll.as_ref() {
            super::super::vram::note_local_budget_buffer_tiles_refused(dev, missing_count);
        }
    } else if let Some((owed_map, owed_cnt)) = owed {
        if owed_cnt.load(Ordering::Acquire) != 0 {
            let mut om = owed_map.lock().unwrap();
            if om.remove(&(raw as usize)).is_some() {
                owed_cnt.store(om.len(), Ordering::SeqCst);
            }
        }
    }
    drop(res);
    drop(generation);
    Some((hr, delta))
}

/// A placed buffer is gone: its tiles are not pinned by it any more. This runs from the
/// resource's last Release, which D3D12 can make while it holds a lock of its own (in a title's
/// command list Reset), and `before_execute` calls D3D12 with `STATE` held: waiting for `STATE`
/// here deadlocked the two threads. So it does not wait: with `STATE` held, the holder's next
/// `lock_state` lets the buffer go.
pub fn forget_buffer(res: usize) {
    if OWED_BUFFERS_COUNT.load(Ordering::Acquire) != 0 {
        let mut om = OWED_BUFFERS.lock().unwrap();
        if om.remove(&res).is_some() {
            OWED_BUFFERS_COUNT.store(om.len(), Ordering::Release);
        }
    }
    forget_buffer_in(&STATE, &FORGOTTEN, res);
}

pub(super) fn forget_buffer_in(state: &Mutex<Option<State>>, forgotten: &Mutex<Vec<usize>>, res: usize) {
    forgotten.lock().unwrap().push(res);
    match state.try_lock() {
        Ok(mut g) => {
            let _held = std::ptr::eq(state, &STATE).then(|| holding(Holder::Other));
            forget_released_in(&mut g, forgotten)
        }
        Err(std::sync::TryLockError::WouldBlock) => {}
        Err(e) => panic!("sparse state: {e}"),
    }
}

pub(in crate::hle::d3d12x) fn log_shutdown_telemetry() {
    if !state_held_by_current_thread() {
        if let Ok(g) = STATE.try_lock() {
            if let Some(s) = g.as_ref() {
                crate::xlog_info!("sparse windows shutdown summary: {}", s.format_timing_summary());
                return;
            }
        }
    }
    let uav_tel = super::super::bind::root_uav_telemetry_snapshot();
    if uav_tel.dispatches != 0 || uav_tel.requested_tiles != 0 || uav_tel.root_uav_remaps != 0 {
        crate::xlog_info!(
            "sparse windows shutdown summary (state unavailable): root_uav[dispatches={} gt64k_bvh={} gt64k_res={} req_t={} inv={} remaps={}]",
            uav_tel.dispatches,
            uav_tel.gt64k_compressed_bvh,
            uav_tel.gt64k_other_resource,
            uav_tel.requested_tiles,
            uav_tel.root_uav_cache_invalidations,
            uav_tel.root_uav_remaps,
        );
    }
}

pub(super) fn forget_in(s: &mut State, res: usize) {
    let Some(tiles) = s.buffers.remove(&res) else { return };
    for (t, tile) in tiles {
        let mut va_unpinned = false;
        if let Some(c) = s.pinned_at.get_mut(&(t, tile)) {
            *c -= 1;
            if *c == 0 {
                s.pinned_at.remove(&(t, tile));
                va_unpinned = true;
            }
        }
        if va_unpinned && s.aliased_tiles.contains_key(&tile) && s.kept.get(&t) == Some(&tile) {
            s.kept.remove(&t);
            s.parked.insert(t, tile);
        }
        if let Some(c) = s.pinned.get_mut(&tile) {
            *c -= 1;
            if *c == 0 {
                s.pinned.remove(&tile);
                s.forget_tile_phys_home(tile);
                s.release_if_unused(t, tile);
            }
        }
    }
}

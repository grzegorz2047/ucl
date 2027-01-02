//! Multi-queue heap retirement, under-pressure VRAM reclaim, and `before_execute` queue synchronization.

use super::*;

pub(super) struct BeforeExecuteQueue<D> {
    pub(super) serial: Mutex<()>,
    /// A queue's device is immutable. Cache only a successful, non-null lookup; failures retry.
    pub(super) device: OnceLock<D>,
    /// `SUBMIT_WORK_GEN` observed and waited for by this queue's last clean `before_execute`
    /// (`0` when unsynchronized or while `mapped_dirty` or `held_unmaps` remain pending).
    pub(super) synced_work_gen: std::sync::atomic::AtomicU64,
}

impl<D> Default for BeforeExecuteQueue<D> {
    fn default() -> Self {
        Self {
            serial: Mutex::new(()),
            device: OnceLock::new(),
            synced_work_gen: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl<D> BeforeExecuteQueue<D> {
    /// Called with `serial` held, so the first successful lookup is also the only successful lookup.
    pub(super) fn cached_or_try_device(&self, lookup: impl FnOnce() -> Option<D>) -> Option<&D> {
        if let Some(device) = self.device.get() {
            return Some(device);
        }
        let device = lookup()?;
        let _ = self.device.set(device);
        self.device.get()
    }

    pub(super) fn is_synced_to(&self, work_gen: u64) -> bool {
        work_gen != 0 && self.synced_work_gen.load(std::sync::atomic::Ordering::Acquire) == work_gen
    }

    pub(super) fn mark_synced(&self, work_gen: u64) {
        self.synced_work_gen.store(work_gen, std::sync::atomic::Ordering::Release);
    }
}

type BeforeExecuteGate = BeforeExecuteQueue<ID3D12Device>;

fn wait_gates() -> &'static Mutex<HashMap<usize, Arc<BeforeExecuteGate>>> {
    static GATES: OnceLock<Mutex<HashMap<usize, Arc<BeforeExecuteGate>>>> = OnceLock::new();
    GATES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Monotonic invalidation epoch bumped whenever any queue wait gate is removed (`forget_queue`),
/// so thread-local weak gate caches never alias a reused queue address.
static WAIT_GATES_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Maintenance cadence (ms) for periodic reclaim / idle-page / retained-fence sweeps inside
/// `before_execute` when no new mappings, held unmaps, or retiring batches exist.
pub(super) const BEFORE_EXECUTE_MAINT_HEALTHY_MS: u64 = 50;
pub(super) const BEFORE_EXECUTE_MAINT_PRESSURE_MS: u64 = 25;

static BEFORE_EXECUTE_EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
/// Last monotonic clock timestamp (ms, `>= 1`; `0` = never ran) when `before_execute` completed a
/// full maintenance pass.
static LAST_BEFORE_EXECUTE_MAINT_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Lock-free hint recording whether the most recent `before_execute` slow pass observed positive
/// `target_slack_excess_bytes()` (tightening the maintenance cadence to `PRESSURE_MS`).
static BEFORE_EXECUTE_SLACK_HINT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[inline]
fn before_execute_clock_ms() -> u64 {
    let origin = *BEFORE_EXECUTE_EPOCH.get_or_init(std::time::Instant::now);
    let ms = std::time::Instant::now()
        .saturating_duration_since(origin)
        .as_millis()
        .min((u64::MAX - 1) as u128) as u64;
    ms + 1
}

/// Maintenance cadence (ms) before an already-synced `before_execute` queue re-enters the slow
/// path to check `pages.last_reclaim`, slack pressure, and retained in-flight fences.
#[inline]
pub(super) const fn before_execute_maint_interval_ms(
    hard_or_dmem_hard: bool,
    over_local_or_dmem_soft: bool,
    slack_hint: bool,
) -> u64 {
    if hard_or_dmem_hard || over_local_or_dmem_soft || slack_hint {
        BEFORE_EXECUTE_MAINT_PRESSURE_MS
    } else {
        BEFORE_EXECUTE_MAINT_HEALTHY_MS
    }
}

/// Pure fast-path guard for `vram::before_execute`: allows skipping `wait_gates`, `wait_gate.serial`,
/// `GetDevice`, `PAGES.lock()`, and `sweep_retained_in_flight_fences` ONLY when `cur_gen != 0`
/// (compaction sync ordered), this queue already synchronized to `cur_gen` with no wait failure,
/// zero `HeldUnmap`s and zero `RETIRING_BATCHES` exist, and periodic maintenance is not due.
#[inline]
pub(super) const fn can_fast_path_before_execute(
    cur_gen: u64,
    queue_synced: bool,
    wait_failed: bool,
    held_unmaps: usize,
    retiring_batches: usize,
    maint_due: bool,
) -> bool {
    cur_gen != 0
        && queue_synced
        && !wait_failed
        && held_unmaps == 0
        && retiring_batches == 0
        && !maint_due
}

const TL_WAIT_GATE_SLOTS: usize = 4;

struct TlWaitGateCache {
    epoch: u64,
    slots: [Option<(usize, std::sync::Weak<BeforeExecuteGate>)>; TL_WAIT_GATE_SLOTS],
    next: usize,
}

impl TlWaitGateCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            slots: [None, None, None, None],
            next: 0,
        }
    }

    fn reset_if_stale(&mut self, cur_epoch: u64) {
        if self.epoch != cur_epoch {
            self.epoch = cur_epoch;
            for slot in &mut self.slots {
                *slot = None;
            }
            self.next = 0;
        }
    }

    fn get(&mut self, cur_epoch: u64, queue_key: usize) -> Option<Arc<BeforeExecuteGate>> {
        self.reset_if_stale(cur_epoch);
        for slot in &mut self.slots {
            if let Some((k, weak)) = slot.as_ref() {
                if *k == queue_key {
                    if let Some(arc) = weak.upgrade() {
                        return Some(arc);
                    }
                    *slot = None;
                    return None;
                }
            }
        }
        None
    }

    fn insert(&mut self, cur_epoch: u64, queue_key: usize, gate: &Arc<BeforeExecuteGate>) {
        self.reset_if_stale(cur_epoch);
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|(k, _)| *k == queue_key) {
                *slot = Some((queue_key, Arc::downgrade(gate)));
                return;
            }
        }
        let idx = self.next % TL_WAIT_GATE_SLOTS;
        self.slots[idx] = Some((queue_key, Arc::downgrade(gate)));
        self.next = self.next.wrapping_add(1);
    }
}

pub(super) fn remove_wait_gate<D>(gates: &Mutex<HashMap<usize, Arc<BeforeExecuteQueue<D>>>>, queue: usize) -> Option<Arc<BeforeExecuteQueue<D>>> {
    let removed = gates.lock().unwrap().remove(&queue);
    WAIT_GATES_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
    removed
}

/// CPU time inside the residency work one `UCL_ACTIVITY` look caused. The look owns this
/// thread-local accumulator; internal uploads on the same thread join the same sample without
/// adding shared counters to the submission path.
#[derive(Default)]
pub(in crate::hle::d3d12x) struct BeforeExecuteTiming {
    pub gate_wait: std::time::Duration,
    pub device: std::time::Duration,
    pub unmap_poll: std::time::Duration,
    pub state: std::time::Duration,
    pub queue_wait: std::time::Duration,
    pub retirement: std::time::Duration,
    pub calls: usize,
    pub device_cache_hits: usize,
    pub device_queries: usize,
    pub mapping_waits: usize,
    pub reclaim_passes: usize,
    pub retirement_passes: usize,
}

thread_local! {
    static BEFORE_EXECUTE_TIMING: std::cell::RefCell<Option<BeforeExecuteTiming>> = const { std::cell::RefCell::new(None) };
    static IN_SOFT_BUDGET_RECLAIM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TL_WAIT_GATE: std::cell::RefCell<TlWaitGateCache> = const { std::cell::RefCell::new(TlWaitGateCache::new()) };
}

/// Lock-free check whether `queue_key` is already synchronized to `cur_gen` via the thread-local
/// weak gate cache (falling back to one `wait_gates()` lookup on cold thread/queue misses and
/// populating the weak cache without extending any `ID3D12Device` lifetime).
#[inline]
/// Whether the queue waits for every tile mapping of video memory made so far.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn ordered_for_test(queue_key: usize) -> bool {
    is_queue_synced_fast(queue_key, current_submit_work_gen())
}

/// A tile mapping of video memory was made, as compaction makes them.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn mapping_made_for_test() {
    bump_submit_work_gen();
}

fn is_queue_synced_fast(queue_key: usize, cur_gen: u64) -> bool {
    if cur_gen == 0 {
        return false;
    }
    let epoch = WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    if let Some(gate) = TL_WAIT_GATE.with(|c| c.borrow_mut().get(epoch, queue_key)) {
        return gate.is_synced_to(cur_gen);
    }
    let gate = wait_gates().lock().unwrap().get(&queue_key).cloned();
    let Some(gate) = gate else {
        return false;
    };
    let synced = gate.is_synced_to(cur_gen);
    let epoch_after = WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    if epoch_after == epoch {
        TL_WAIT_GATE.with(|c| c.borrow_mut().insert(epoch, queue_key, &gate));
    }
    synced
}

pub(super) struct SoftBudgetReclaimScope(bool);

impl SoftBudgetReclaimScope {
    pub(super) fn enter(active: bool) -> Self {
        let prev = if active {
            IN_SOFT_BUDGET_RECLAIM.with(|c| c.replace(true))
        } else {
            IN_SOFT_BUDGET_RECLAIM.with(|c| c.get())
        };
        Self(prev)
    }
}

impl Drop for SoftBudgetReclaimScope {
    fn drop(&mut self) {
        IN_SOFT_BUDGET_RECLAIM.with(|c| c.set(self.0));
    }
}

/// True while the current thread is executing an inline render-thread `ReclaimCause::SoftBudget`
/// pass (inside `GuardedTitleSubmission`), advising compaction/migration helpers to skip heavy
/// or handoff-gated work and leave it for the asynchronous background reclaim worker.
#[inline]
pub(super) fn in_soft_budget_reclaim() -> bool {
    IN_SOFT_BUDGET_RECLAIM.with(|c| c.get())
}

/// Begin an activity look's residency measurement. Retried sparse preparation reaches this more
/// than once, so an already-active accumulator is preserved until `take_before_execute_timing`.
pub(in crate::hle::d3d12x) fn begin_before_execute_timing() {
    BEFORE_EXECUTE_TIMING.with(|timing| {
        let mut timing = timing.borrow_mut();
        if timing.is_none() {
            *timing = Some(BeforeExecuteTiming::default());
        }
    });
}

pub(in crate::hle::d3d12x) fn take_before_execute_timing() -> Option<BeforeExecuteTiming> {
    BEFORE_EXECUTE_TIMING.with(|timing| timing.borrow_mut().take())
}

pub(super) fn before_execute_timing_active() -> bool {
    BEFORE_EXECUTE_TIMING.with(|timing| timing.borrow().is_some())
}

pub(super) fn record_before_execute_timing(measured: BeforeExecuteTiming) {
    BEFORE_EXECUTE_TIMING.with(|timing| {
        let mut timing = timing.borrow_mut();
        let Some(total) = timing.as_mut() else { return };
        total.gate_wait += measured.gate_wait;
        total.device += measured.device;
        total.unmap_poll += measured.unmap_poll;
        total.state += measured.state;
        total.queue_wait += measured.queue_wait;
        total.retirement += measured.retirement;
        total.calls = total.calls.saturating_add(measured.calls);
        total.device_cache_hits = total.device_cache_hits.saturating_add(measured.device_cache_hits);
        total.device_queries = total.device_queries.saturating_add(measured.device_queries);
        total.mapping_waits = total.mapping_waits.saturating_add(measured.mapping_waits);
        total.reclaim_passes = total.reclaim_passes.saturating_add(measured.reclaim_passes);
        total.retirement_passes = total.retirement_passes.saturating_add(measured.retirement_passes);
    });
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn reserve_page_wait(waited: &mut HashMap<usize, u64>, queue: usize, value: u64) -> bool {
    reserve_page_wait_with_prev(waited, queue, value).is_some()
}

/// Reserve a GPU `Wait(pages.fence, value)` for `queue`, returning `Some(previous)` (the queue's
/// prior completed wait value, or `None` if never waited) when a wait must be issued. Callers MUST
/// call [`rollback_page_wait`] on `Wait` failure so retrying the exact same `value` re-issues `Wait`.
pub(super) fn reserve_page_wait_with_prev(
    waited: &mut HashMap<usize, u64>,
    queue: usize,
    value: u64,
) -> Option<Option<u64>> {
    let previous = waited.get(&queue).copied();
    if value == 0 || previous.unwrap_or(0) >= value {
        return None;
    }
    waited.insert(queue, value);
    Some(previous)
}

/// Roll back a `waited[queue]` reservation when `native_queue_wait` fails, restoring `previous`
/// only if `waited[queue]` still holds the failed `value`.
pub(super) fn rollback_page_wait(
    waited: &mut HashMap<usize, u64>,
    queue: usize,
    value: u64,
    previous: Option<u64>,
) {
    if waited.get(&queue) != Some(&value) {
        return;
    }
    match previous {
        Some(prev) => {
            waited.insert(queue, prev);
        }
        None => {
            waited.remove(&queue);
        }
    }
}

/// Pure helper combining reservation, `issue_wait`, and rollback on `Wait` failure for unit tests.
#[cfg(test)]
pub(super) fn issue_reserved_page_wait_with(
    waited: &mut HashMap<usize, u64>,
    queue: usize,
    value: u64,
    issue_wait: impl FnOnce(u64) -> bool,
) -> Result<bool, ()> {
    let Some(previous) = reserve_page_wait_with_prev(waited, queue, value) else {
        return Ok(false);
    };
    if issue_wait(value) {
        Ok(true)
    } else {
        rollback_page_wait(waited, queue, value, previous);
        Err(())
    }
}

/// Reclaimed heaps waiting for `unmap_mark` (if any) and every live queue's fence mark on one device.
pub(super) struct RetiringBatch<H, F> { pub(super) heaps: Vec<H>, pub(super) unmap_mark: Option<(F, u64)>, pub(super) marks: Vec<(F, u64)> }

/// Outcome of attempting to seal reclaimed candidates behind all active and retiring queues.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RetireOutcome<C, H> {
    /// Candidates were sealed into a retiring batch (or input was empty).
    Sealed,
    /// No GPU work guards these heaps (`queues` and `retiring` empty, `unmap_mark` absent); caller
    /// may hand them straight to `late_release`.
    Immediate(Vec<H>),
    /// Snapshot was unavailable or fence creation/signalling failed on at least one active queue;
    /// no batch was queued and the caller must restore `candidates` back to their pools/arenas.
    Failed(C),
}

/// Per-device multi-queue retirement state (`H` = heap, `F` = fence; pure-CPU types in tests).
pub(super) struct RetireQueue<H, F> {
    pub(super) fences: std::collections::HashMap<usize, (F, u64)>,
    pub(super) batches: Vec<RetiringBatch<H, F>>,
}

impl<H, F: Clone> RetireQueue<H, F> {
    pub(super) fn new() -> Self {
        Self { fences: std::collections::HashMap::new(), batches: Vec::new() }
    }

    fn has_work(&self) -> bool {
        !self.batches.is_empty() || !self.fences.is_empty()
    }

    /// Signal one fresh fence value per queue in `queues` and combine with `retiring` marks.
    /// Returns `None` if any active queue's `make_fence` or `signal` fails (failing closed so the
    /// caller can restore its detached heaps with full metadata).
    fn seal_marks<Q>(
        &mut self,
        queues: &[(usize, Q)],
        retiring: &[(F, u64)],
        mut make_fence: impl FnMut() -> Option<F>,
        mut signal: impl FnMut(&Q, &F, u64) -> bool,
    ) -> Option<Vec<(F, u64)>> {
        let mut marks = Vec::with_capacity(queues.len() + retiring.len());
        for (k, q) in queues {
            let (f, v) = match self.fences.entry(*k) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let f = make_fence()?;
                    e.insert((f, 0))
                }
            };
            if signal(q, f, *v + 1) {
                *v += 1;
                marks.push((f.clone(), *v));
            } else {
                return None;
            }
        }
        marks.extend(retiring.iter().cloned());
        Some(marks)
    }

    /// Seal `candidates` behind `unmap_mark`, one fence signal per active queue, and every retiring
    /// queue's completion mark. Converts `candidates` via `into_heaps` only after every queue has
    /// signalled, failing closed (`RetireOutcome::Failed(candidates)`) whenever `snapshot` is
    /// `None` or any active queue's `make_fence`/`signal` fails.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn retire_with<C, Q>(
        &mut self,
        candidates: C,
        is_empty: impl FnOnce(&C) -> bool,
        into_heaps: impl FnOnce(C) -> Vec<H>,
        unmap_mark: Option<(F, u64)>,
        snapshot: Option<(&[(usize, Q)], &[(F, u64)])>,
        make_fence: impl FnMut() -> Option<F>,
        signal: impl FnMut(&Q, &F, u64) -> bool,
    ) -> RetireOutcome<C, H> {
        if is_empty(&candidates) {
            return RetireOutcome::Sealed;
        }
        let Some((queues, retiring)) = snapshot else {
            return RetireOutcome::Failed(candidates);
        };
        let Some(marks) = self.seal_marks(queues, retiring, make_fence, signal) else {
            return RetireOutcome::Failed(candidates);
        };
        let heaps = into_heaps(candidates);
        if marks.is_empty() && unmap_mark.is_none() {
            return RetireOutcome::Immediate(heaps);
        }
        self.batches.push(RetiringBatch { heaps, unmap_mark, marks });
        RetireOutcome::Sealed
    }

    /// Strong owners of every fence whose completion can change a sweep decision. The caller
    /// polls them after dropping the retirement-state lock, then rechecks the current batches.
    pub(super) fn completion_fences(&self) -> Vec<F> {
        let mut fences: Vec<_> = self.fences.values().map(|(fence, _)| fence.clone()).collect();
        for batch in &self.batches {
            fences.extend(batch.unmap_mark.as_ref().map(|(fence, _)| fence.clone()));
            fences.extend(batch.marks.iter().map(|(fence, _)| fence.clone()));
        }
        fences
    }

    /// Reap completed batches and, when a live-queue snapshot is available, prune dead-queue
    /// fences once completed; caller drops outside locks.
    pub(super) fn sweep_with(&mut self, live_queues: Option<&HashSet<usize>>, mut completed: impl FnMut(&F) -> u64) -> (Vec<RetiringBatch<H, F>>, Vec<F>) {
        let (mut done, mut kept) = (Vec::new(), Vec::new());
        for b in std::mem::take(&mut self.batches) {
            if b.unmap_mark.as_ref().is_none_or(|(f, v)| completed(f) >= *v) && b.marks.iter().all(|(f, v)| completed(f) >= *v) { done.push(b); } else { kept.push(b); }
        }
        self.batches = kept;
        let pruned = if let Some(live_queues) = live_queues {
            let stale: Vec<usize> = self.fences.iter().filter(|(k, (f, v))| !live_queues.contains(k) && completed(f) >= *v).map(|(&k, _)| k).collect();
            stale.into_iter().filter_map(|k| self.fences.remove(&k).map(|(f, _)| f)).collect()
        } else {
            Vec::new()
        };
        (done, pruned)
    }

    /// Signal a fresh fence value on each queue in `queues` using the reusable per-queue fences
    /// (without queueing any heaps) and return the resulting `(fence, value)` marks.
    fn signal_queues_barrier<Q>(
        &mut self,
        queues: &[(usize, Q)],
        mut make_fence: impl FnMut() -> Option<F>,
        mut signal: impl FnMut(&Q, &F, u64) -> bool,
    ) -> (Vec<(F, u64)>, bool) {
        let mut marks = Vec::with_capacity(queues.len());
        let mut all_signaled = true;
        for (k, q) in queues {
            let (f, v) = match self.fences.entry(*k) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let Some(f) = make_fence() else {
                        all_signaled = false;
                        continue;
                    };
                    e.insert((f, 0))
                }
            };
            if signal(q, f, *v + 1) {
                *v += 1;
                marks.push((f.clone(), *v));
            } else {
                all_signaled = false;
            }
        }
        (marks, all_signaled)
    }

    /// All `(fence, value)` marks guarding in-flight retiring batches.
    fn batch_marks(&self) -> Vec<(F, u64)> {
        let mut marks = Vec::new();
        for batch in &self.batches {
            if let Some((f, v)) = &batch.unmap_mark {
                marks.push((f.clone(), *v));
            }
            for (f, v) in &batch.marks {
                marks.push((f.clone(), *v));
            }
        }
        marks
    }

    /// In-flight batches own their marks; only the address-keyed reusable fence is removed.
    pub(super) fn forget_queue(&mut self, queue: usize) -> Option<F> {
        self.fences.remove(&queue).map(|(fence, _)| fence)
    }
}

pub(super) fn observed_completion<F>(observed: &[(F, u64)], fence: &F, mut same: impl FnMut(&F, &F) -> bool) -> u64 {
    observed.iter().find_map(|(known, value)| same(known, fence).then_some(*value)).unwrap_or(0)
}

pub(super) struct ReclaimedPoolHeap {
    pub(super) heap: ID3D12Heap,
    pub(super) bytes: u64,
    pub(super) evictable: bool,
}

#[derive(Default)]
pub(super) struct RetireCandidates {
    pub(super) pools: Vec<ReclaimedPoolHeap>,
    pub(super) arenas: Vec<Arena<ID3D12Heap>>,
    pub(super) small_tex: Vec<super::super::small_tex::ReclaimedSmallTexHeap>,
}

impl RetireCandidates {
    pub(super) fn is_empty(&self) -> bool {
        self.pools.is_empty() && self.arenas.is_empty() && self.small_tex.is_empty()
    }

    pub(super) fn into_retiring_heaps(self) -> Vec<RetiringHeap> {
        let mut out = Vec::with_capacity(self.pools.len() + self.arenas.len() + self.small_tex.len());
        out.extend(self.pools.into_iter().map(|p| RetiringHeap {
            heap: p.heap,
            bytes: p.bytes,
            kind: RetiringHeapKind::Pool,
        }));
        out.extend(self.arenas.into_iter().map(|a| RetiringHeap {
            heap: a.heap,
            bytes: a.size as u64,
            kind: RetiringHeapKind::Arena,
        }));
        out.extend(self.small_tex.into_iter().map(|s| RetiringHeap {
            heap: s.heap,
            bytes: s.bytes,
            kind: RetiringHeapKind::SmallTex,
        }));
        out
    }
}

/// Restore detached pool heaps, arenas, and small-texture heaps back into `PAGES`, `ARENAS`,
/// and `small_tex` with full metadata when sealing failed.
fn restore_retire_candidates(dev_key: usize, candidates: RetireCandidates) {
    if !candidates.pools.is_empty() {
        let mut g = PAGES.lock().unwrap();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            pages.restore_pool_heaps(candidates.pools);
        }
    }
    if !candidates.arenas.is_empty() {
        ARENAS.lock().unwrap().restore(candidates.arenas);
    }
    if !candidates.small_tex.is_empty() {
        super::super::small_tex::restore_heaps(dev_key, candidates.small_tex);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RetiringHeapKind {
    Pool,
    Arena,
    SmallTex,
}

pub(super) struct RetiringHeap {
    pub(super) heap: ID3D12Heap,
    pub(super) bytes: u64,
    pub(super) kind: RetiringHeapKind,
}

unsafe impl Send for RetireQueue<RetiringHeap, ID3D12Fence> {}

pub(super) type DeviceRetire = std::sync::Arc<Mutex<RetireQueue<RetiringHeap, ID3D12Fence>>>;

/// Per-device retirement states. The registry is held only while acquiring a strong state lease;
/// fence creation, queue signaling, polling, and COM destruction never hold it.
pub(super) static RETIRE: Mutex<Option<std::collections::HashMap<usize, DeviceRetire>>> = Mutex::new(None);
/// Sealed batches waiting for GPU fences (`before_execute` sweeps these promptly on submits).
pub(super) static RETIRING_BATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Per-device `(retiring_arena_bytes, retiring_pool_bytes)` currently queued in `RETIRE`.
pub(super) static RETIRE_BYTES: Mutex<Option<std::collections::HashMap<usize, (u64, u64)>>> = Mutex::new(None);

fn adjust_retire_bytes(dev_key: usize, arena_delta: i128, pool_delta: i128) {
    if dev_key == 0 || (arena_delta == 0 && pool_delta == 0) {
        return;
    }
    let mut g = RETIRE_BYTES.lock().unwrap();
    let m = g.get_or_insert_with(std::collections::HashMap::new);
    let slot = m.entry(dev_key).or_default();
    slot.0 = (slot.0 as i128 + arena_delta).max(0) as u64;
    slot.1 = (slot.1 as i128 + pool_delta).max(0) as u64;
    if *slot == (0, 0) {
        m.remove(&dev_key);
    }
}

pub(super) fn sum_retiring_heaps(heaps: &[RetiringHeap]) -> (u64, u64) {
    let mut arena = 0u64;
    let mut pool = 0u64;
    for h in heaps {
        match h.kind {
            RetiringHeapKind::Arena => arena = arena.saturating_add(h.bytes),
            RetiringHeapKind::Pool => pool = pool.saturating_add(h.bytes),
            RetiringHeapKind::SmallTex => {}
        }
    }
    (arena, pool)
}

pub(super) fn device_retire_state(dev_key: usize) -> DeviceRetire {
    RETIRE
        .lock()
        .unwrap()
        .get_or_insert_with(std::collections::HashMap::new)
        .entry(dev_key)
        .or_insert_with(|| std::sync::Arc::new(Mutex::new(RetireQueue::new())))
        .clone()
}

/// Remove raw queue-address state before a retired queue's final owner can be released. Fence and
/// cached device objects are extracted from their locks and dropped afterward; batches keep clones.
pub(in crate::hle::d3d12x) fn forget_queue(id: super::super::present::QueueId) {
    let queue = id.raw();
    super::super::real::clear_vram_wait_failed(queue);
    {
        let mut pages = PAGES.lock().unwrap();
        for pages in pages.values_mut().flatten() {
            pages.waited.remove(&queue);
        }
    }
    let wait_gate = remove_wait_gate(wait_gates(), queue);
    let states: Vec<_> = RETIRE.lock().unwrap().as_ref().into_iter().flat_map(|devices| devices.values().cloned()).collect();
    let gone: Vec<_> = states
        .iter()
        .filter_map(|state| state.lock().unwrap().forget_queue(queue))
        .collect();
    drop((gone, wait_gate));
}

/// Device-scoped completion snapshot for heap retirement and pressure barriers.
pub(super) enum DeviceQueueSnapshot {
    Ready {
        active: Vec<(usize, ID3D12CommandQueue)>,
        retiring: Vec<(ID3D12Fence, u64)>,
        state_gen: u64,
        /// Duplicate or foreign-device queue clones to release alongside `active` in one
        /// `present::drop_later` message.
        extra_drop: Vec<ID3D12CommandQueue>,
    },
    Unavailable,
}

/// Collect all known active command queues and retiring-queue completion marks belonging to
/// `dev_key` (deduplicated by raw ptr). Fails closed (`Unavailable`) if any queue is in
/// `Preparing`/`Failed` retirement or if `GetDevice` fails on any active queue or retiring fence.
/// Skips cloning `extra` when it is already present in the snapshot and returns any rejected
/// clones inside `extra_drop` so the caller issues at most one `present::drop_later` message.
pub(super) unsafe fn collect_device_queue_snapshot(dev_key: usize, extra: Option<&ID3D12CommandQueue>) -> DeviceQueueSnapshot {
    let (snap, state_gen) = super::super::present::try_queue_completion_snapshot_for_device_with_gen(dev_key);
    let (snap_active, snap_retiring) = match snap {
        super::super::present::QueueCompletionTry::Ready { active, retiring } => (active, retiring),
        super::super::present::QueueCompletionTry::Pending | super::super::present::QueueCompletionTry::Failed => {
            return DeviceQueueSnapshot::Unavailable;
        }
    };
    let (mut seen, mut active, mut drop_other) = (HashSet::new(), Vec::new(), Vec::new());
    let mut all_candidates = snap_active;
    if let Some(eq) = extra {
        let eq_raw = eq.as_raw() as usize;
        if !all_candidates.iter().any(|q| q.as_raw() as usize == eq_raw) {
            all_candidates.push(eq.clone());
        }
    }
    for q in super::super::title_textures::upload_queues() {
        let raw = q.as_raw() as usize;
        if all_candidates.iter().any(|existing| existing.as_raw() as usize == raw) {
            drop_other.push(q);
        } else {
            all_candidates.push(q);
        }
    }
    if let Some(q) = super::super::sparse::queue() {
        let raw = q.as_raw() as usize;
        if all_candidates.iter().any(|existing| existing.as_raw() as usize == raw) {
            drop_other.push(q);
        } else {
            all_candidates.push(q);
        }
    }
    let mut iter = all_candidates.into_iter();
    while let Some(q) = iter.next() {
        let key = q.as_raw() as usize;
        let mut q_dev: Option<ID3D12Device> = None;
        if q.GetDevice(&mut q_dev).is_err() || q_dev.is_none() {
            drop_other.push(q);
            drop_other.extend(iter);
            drop_other.extend(active.into_iter().map(|(_, kept)| kept));
            super::super::present::drop_later(drop_other);
            return DeviceQueueSnapshot::Unavailable;
        }
        if q_dev.as_ref().is_some_and(|d| d.as_raw() as usize == dev_key) && seen.insert(key) {
            active.push((key, q));
        } else {
            drop_other.push(q);
        }
    }
    let mut retiring = Vec::with_capacity(snap_retiring.len());
    for (fence, value) in snap_retiring {
        let mut f_dev: Option<ID3D12Device> = None;
        if fence.GetDevice(&mut f_dev).is_err() || f_dev.is_none() {
            drop_other.extend(active.into_iter().map(|(_, kept)| kept));
            super::super::present::drop_later(drop_other);
            return DeviceQueueSnapshot::Unavailable;
        }
        if f_dev.as_ref().is_some_and(|d| d.as_raw() as usize == dev_key) {
            retiring.push((fence, value));
        }
    }
    DeviceQueueSnapshot::Ready { active, retiring, state_gen, extra_drop: drop_other }
}

#[cfg(test)]
pub(super) static TEST_RETIRE_DETACH_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
type BeforeDetachHookFn = Box<dyn FnOnce() + Send>;

#[cfg(test)]
static TEST_BEFORE_DETACH_HOOK: Mutex<Option<BeforeDetachHookFn>> = Mutex::new(None);

#[cfg(test)]
pub(super) struct TestBeforeDetachHookGuard;

#[cfg(test)]
impl Drop for TestBeforeDetachHookGuard {
    fn drop(&mut self) {
        *TEST_BEFORE_DETACH_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
pub(super) fn install_test_before_detach_hook(hook: impl FnOnce() + Send + 'static) -> TestBeforeDetachHookGuard {
    *TEST_BEFORE_DETACH_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(hook));
    TestBeforeDetachHookGuard
}

#[cfg(test)]
static TEST_BEFORE_RECLAIM_STEP3_HOOK: Mutex<Option<Box<dyn FnOnce() + Send>>> = Mutex::new(None);

#[cfg(test)]
pub(super) struct TestBeforeReclaimStep3HookGuard;

#[cfg(test)]
impl Drop for TestBeforeReclaimStep3HookGuard {
    fn drop(&mut self) {
        *TEST_BEFORE_RECLAIM_STEP3_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
pub(super) fn install_test_before_reclaim_step3_hook(hook: impl FnOnce() + Send + 'static) -> TestBeforeReclaimStep3HookGuard {
    *TEST_BEFORE_RECLAIM_STEP3_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(hook));
    TestBeforeReclaimStep3HookGuard
}

#[cfg(test)]
fn run_test_before_reclaim_step3_hook() {
    let hook = TEST_BEFORE_RECLAIM_STEP3_HOOK.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(hook) = hook {
        hook();
    }
}

/// Shared snapshot -> Ready-gated detach -> queue-generation check -> seal/rollback -> sweep
/// driver used by `before_execute`, `reclaim_under_pressure`, and `place()` arena expiration.
/// If `QUEUES` changes between the pre-detach snapshot and detachment, takes one post-detach
/// snapshot so any queue tracked before detachment is included (or rolls back if unavailable).
/// Returns `(sealed_ok, detached_pool_count, detached_arena_count)`.
pub(super) unsafe fn detach_and_retire(
    dev: &ID3D12Device,
    dev_key: usize,
    extra_queue: Option<&ID3D12CommandQueue>,
    do_detach: bool,
    detach: impl FnOnce() -> (RetireCandidates, Option<(ID3D12Fence, u64)>),
    wait_timeout: Option<std::time::Duration>,
) -> (bool, usize, usize) {
    let mut snapshot = collect_device_queue_snapshot(dev_key, extra_queue);
    let mut stale_drops: Vec<ID3D12CommandQueue> = Vec::new();
    let (candidates, unmap_mark) = if do_detach {
        if let DeviceQueueSnapshot::Ready { state_gen, .. } = &snapshot {
            let snap_gen = *state_gen;
            #[cfg(test)]
            {
                let hook = TEST_BEFORE_DETACH_HOOK.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(hook) = hook {
                    hook();
                }
            }
            #[cfg(test)]
            TEST_RETIRE_DETACH_CALLS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            let (cands, mark) = detach();
            if !cands.is_empty() && super::super::present::queue_state_gen() != snap_gen {
                let old = std::mem::replace(&mut snapshot, collect_device_queue_snapshot(dev_key, extra_queue));
                if let DeviceQueueSnapshot::Ready { active, extra_drop, .. } = old {
                    stale_drops.extend(extra_drop);
                    stale_drops.extend(active.into_iter().map(|(_, q)| q));
                }
            }
            (cands, mark)
        } else {
            (RetireCandidates::default(), None)
        }
    } else {
        (RetireCandidates::default(), None)
    };
    let pool_count = candidates.pools.len();
    let arena_count = candidates.arenas.len();
    let sealed_ok = if let Some(timeout) = wait_timeout {
        retire_candidates_and_sweep_wait_with_snapshot(dev, dev_key, candidates, unmap_mark, snapshot, stale_drops, timeout)
    } else {
        retire_candidates_and_sweep_with_snapshot(dev, dev_key, candidates, unmap_mark, snapshot, stale_drops)
    };
    (sealed_ok, pool_count, arena_count)
}

/// Seal `candidates` using the already-taken `snapshot` (rolling every candidate back into
/// `PAGES`/`ARENAS` with full metadata if `snapshot` is `Unavailable` or any queue fence creation
/// or signal fails), sweep completed batches, and prune dead-queue fences; drops every finished
/// `ID3D12Fence` outside all locks and releases cloned command queues via one `present::drop_later`.
/// Finished heaps go to `late_release::hold_heap_with_bytes`, outside all locks too.
/// Lock order: both this function and the pressure barrier hold the per-device retirement mutex
/// across `native_queue_signal` (preserving signal order), and no caller holding a queue submit
/// lease ever waits on the retirement mutex or on any lock held across it (`WAIT_GATES`, `REFRESH`,
/// or `title_textures`'s per-queue upload slot).
pub(super) unsafe fn retire_candidates_and_sweep_with_snapshot(
    dev: &ID3D12Device,
    dev_key: usize,
    candidates: RetireCandidates,
    unmap_mark: Option<(ID3D12Fence, u64)>,
    snapshot: DeviceQueueSnapshot,
    stale_drops: Vec<ID3D12CommandQueue>,
) -> bool {
    retire_candidates_and_sweep_with_hooks(
        dev_key,
        candidates,
        unmap_mark,
        snapshot,
        stale_drops,
        || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
        |q, f, v| super::super::real::native_queue_signal(q, f, v).is_ok(),
    )
}

pub(super) unsafe fn retire_candidates_and_sweep_with_hooks(
    dev_key: usize,
    candidates: RetireCandidates,
    unmap_mark: Option<(ID3D12Fence, u64)>,
    snapshot: DeviceQueueSnapshot,
    mut to_drop: Vec<ID3D12CommandQueue>,
    make_fence: impl FnMut() -> Option<ID3D12Fence>,
    signal: impl FnMut(&ID3D12CommandQueue, &ID3D12Fence, u64) -> bool,
) -> bool {
    let (active_queues, retiring_marks, live_keys) = match snapshot {
        DeviceQueueSnapshot::Ready { active, retiring, extra_drop, .. } => {
            to_drop.extend(extra_drop);
            let live_keys: HashSet<usize> = active.iter().map(|&(k, _)| k).collect();
            (Some(active), retiring, Some(live_keys))
        }
        DeviceQueueSnapshot::Unavailable => (None, Vec::new(), None),
    };
    if candidates.is_empty() {
        if let Some(active) = active_queues {
            to_drop.extend(active.into_iter().map(|(_, q)| q));
        }
        super::super::present::drop_later(to_drop);
        drop(retiring_marks);
        sweep_completed_batches(dev_key, live_keys.as_ref());
        return true;
    }
    let pool_count = candidates.pools.len() + candidates.small_tex.len();
    let pool_bytes: u64 = candidates
        .pools
        .iter()
        .map(|p| p.bytes)
        .sum::<u64>()
        .saturating_add(candidates.small_tex.iter().map(|s| s.bytes).sum::<u64>());
    let arena_count = candidates.arenas.len();
    let state = device_retire_state(dev_key);
    let (sealed_ok, immediate, rollback, mut probes) = {
        let mut rq = state.lock().unwrap();
        let snap_ref = active_queues.as_deref().map(|a| (a, retiring_marks.as_slice()));
        let (sealed_ok, immediate, rollback) = match rq.retire_with(
            candidates,
            RetireCandidates::is_empty,
            RetireCandidates::into_retiring_heaps,
            unmap_mark,
            snap_ref,
            make_fence,
            signal,
        ) {
            RetireOutcome::Sealed => {
                if let Some(batch) = rq.batches.last() {
                    let totals = sum_retiring_heaps(&batch.heaps);
                    adjust_retire_bytes(dev_key, totals.0 as i128, totals.1 as i128);
                    RETIRING_BATCHES.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                }
                (true, Vec::new(), None)
            }
            RetireOutcome::Immediate(heaps) => (true, heaps, None),
            RetireOutcome::Failed(cands) => (false, Vec::new(), Some(cands)),
        };
        (sealed_ok, immediate, rollback, rq.completion_fences())
    };
    if let Some(active) = active_queues {
        to_drop.extend(active.into_iter().map(|(_, q)| q));
    }
    super::super::present::drop_later(to_drop);
    drop(retiring_marks);
    if let Some(cands) = rollback {
        restore_retire_candidates(dev_key, cands);
        crate::xlog_info!(
            "D3D12.X: rolled back {pool_count} empty VRAM pool heap(s) and {arena_count} idle arena(s) (retirement snapshot unavailable or queue signal failed)"
        );
    } else if pool_count > 0 {
        let mb = pool_bytes >> 20;
        let how = if immediate.is_empty() { "sealed for GPU retirement" } else { "released directly" };
        crate::xlog_info!("D3D12.X: {how} {pool_count} empty VRAM pool heap(s) ({mb} MiB)");
    }
    sweep_completed_batches_with_probes(dev_key, &state, &mut probes, live_keys.as_ref(), immediate);
    sealed_ok
}

unsafe fn sweep_completed_batches(dev_key: usize, live_keys: Option<&HashSet<usize>>) {
    let state = {
        let registry = RETIRE.lock().unwrap();
        let Some(state) = registry.as_ref().and_then(|map| map.get(&dev_key)).cloned() else { return };
        state
    };
    let mut probes = {
        let rq = state.lock().unwrap();
        if !rq.has_work() {
            return;
        }
        rq.completion_fences()
    };
    sweep_completed_batches_with_probes(dev_key, &state, &mut probes, live_keys, Vec::new());
}

unsafe fn sweep_completed_batches_with_probes(
    dev_key: usize,
    state: &DeviceRetire,
    probes: &mut Vec<ID3D12Fence>,
    live_keys: Option<&HashSet<usize>>,
    immediate: Vec<RetiringHeap>,
) {
    // Deduplication and every COM call/drop happen without RETIRE held. The strong snapshots keep
    // raw addresses from being reused while results are identified by their exact fence object.
    probes.sort_unstable_by_key(|fence| fence.as_raw() as usize);
    probes.dedup_by_key(|fence| fence.as_raw() as usize);
    let observed: Vec<_> = probes
        .drain(..)
        .map(|fence| {
            // (UCL's own fences, without the title's hook)
            let completed = super::super::real::fence_completed(&fence);
            (fence, completed)
        })
        .collect();
    let (done, pruned) = {
        let mut rq = state.lock().unwrap();
        rq.sweep_with(live_keys, |fence| {
            observed_completion(&observed, fence, |known, current| known.as_raw() == current.as_raw())
        })
    };
    let (mut done_arena, mut done_pool) = (0u64, 0u64);
    for b in &done {
        let (a, p) = sum_retiring_heaps(&b.heaps);
        done_arena = done_arena.saturating_add(a);
        done_pool = done_pool.saturating_add(p);
    }
    if done_arena != 0 || done_pool != 0 {
        adjust_retire_bytes(dev_key, -(done_arena as i128), -(done_pool as i128));
        RETIRED_HEAPS_EPOCH.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    RETIRING_BATCHES.fetch_sub(done.len(), std::sync::atomic::Ordering::AcqRel);
    // (the finished heaps go as a resource the title released does: a texture the title released
    // may still map pages of one until the work queued before its release is done)
    for h in immediate.into_iter().chain(done.into_iter().flat_map(|b| b.heaps)) {
        super::super::late_release::hold_heap_with_bytes(h.heap, dev_key, h.bytes);
    }
    drop((pruned, observed));
}

/// Poll `marks` until every `(fence, value)` has completed or `timeout` elapses.
unsafe fn wait_fences(marks: &[(ID3D12Fence, u64)], timeout: std::time::Duration) -> bool {
    if marks.is_empty() {
        return true;
    }
    let start = std::time::Instant::now();
    loop {
        if marks.iter().all(|(f, v)| super::super::real::fence_completed(f) >= *v) {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Seal `candidates` with the already-taken `snapshot` (rolling back if sealing fails), then wait
/// up to `timeout` for all retiring batches on `dev_key` to complete and reap them immediately
/// into `late_release::hold_heap_with_bytes`. Returns whether sealing succeeded.
unsafe fn retire_candidates_and_sweep_wait_with_snapshot(
    dev: &ID3D12Device,
    dev_key: usize,
    candidates: RetireCandidates,
    unmap_mark: Option<(ID3D12Fence, u64)>,
    snapshot: DeviceQueueSnapshot,
    stale_drops: Vec<ID3D12CommandQueue>,
    timeout: std::time::Duration,
) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    let sealed_ok = retire_candidates_and_sweep_with_snapshot(dev, dev_key, candidates, unmap_mark, snapshot, stale_drops);
    let marks = {
        let registry = RETIRE.lock().unwrap();
        registry
            .as_ref()
            .and_then(|map| map.get(&dev_key))
            .cloned()
            .map(|state| state.lock().unwrap().batch_marks())
            .unwrap_or_default()
    };
    if !marks.is_empty() {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let _ = wait_fences(&marks, remaining);
        sweep_completed_batches(dev_key, None);
    }
    sealed_ok
}

/// Signal a fresh fence on every active queue of `dev_key` and wait up to `timeout` for all
/// active and retiring queues to complete. Returns `(barrier_ok, queues_done)` and fails closed
/// if the queue snapshot is unavailable or any queue fence fails to signal. Never holds locks
/// across fence waits or queue COM drops.
pub(super) unsafe fn wait_device_queues_idle(
    dev: &ID3D12Device,
    dev_key: usize,
    timeout: std::time::Duration,
) -> (bool, bool) {
    match collect_device_queue_snapshot(dev_key, None) {
        DeviceQueueSnapshot::Ready { active, retiring, mut extra_drop, .. } => {
            let state = device_retire_state(dev_key);
            let (mut queue_marks, all_signaled) = {
                let mut rq = state.lock().unwrap();
                rq.signal_queues_barrier(
                    &active,
                    || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
                    |q, f, v| super::super::real::native_queue_signal(q, f, v).is_ok(),
                )
            };
            extra_drop.extend(active.into_iter().map(|(_, q)| q));
            super::super::present::drop_later(extra_drop);
            queue_marks.extend(retiring);
            if all_signaled {
                (true, wait_fences(&queue_marks, timeout))
            } else {
                (false, false)
            }
        }
        DeviceQueueSnapshot::Unavailable => (false, false),
    }
}

/// Minimum non-local DXGI headroom (512 MiB) required to keep non-local `UPLOAD` staging pools
/// warm during local-only VRAM pressure reclaim.
pub(super) const NON_LOCAL_STAGING_KEEP_HEADROOM: u64 = 512 * 1024 * 1024;
/// Minimum available physical host RAM (256 MiB) required to keep non-local `UPLOAD` staging pools
/// warm during local-only VRAM pressure reclaim.
pub(super) const HOST_RAM_STAGING_KEEP_FLOOR: u64 = 256 * 1024 * 1024;
/// Acute host physical RAM emergency threshold (192 MiB): wakes the async `ucl-local-reclaim`
/// worker so deep host-RAM trimming runs off the render thread before paging stalls.
pub(super) const HOST_RAM_EMERGENCY_BYTES: u64 = 192 * 1024 * 1024;
/// Critical host physical RAM threshold (128 MiB): drains all idle upload staging on background
/// `Worker`/`OsTrim` passes and triggers non-blocking 32 MiB `FREE` trimming on `SoftBudget`.
pub(super) const HOST_RAM_CRITICAL_BYTES: u64 = 128 * 1024 * 1024;
/// Warm idle reserved resources retained per device during local-only reclaim so streaming reuse
/// is preserved instead of thrashing `CreateReservedResource`.
pub(super) const RESERVED_POOL_LOCAL_KEEP: usize = 64;

/// Segment scope controlling which pools [`reclaim_under_pressure_scoped`] drains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReclaimScope {
    pub local: bool,
    pub non_local: bool,
    pub host_ram: bool,
}

impl ReclaimScope {
    pub(super) const ALL: Self = Self { local: true, non_local: true, host_ram: true };

    pub(super) fn from_pressure(
        non_local_headroom_bytes: u64,
        host_avail_phys_bytes: u64,
        reason: local_budget::RefusalReason,
    ) -> Self {
        let total_reason = matches!(reason, local_budget::RefusalReason::TotalResidency { .. });
        let non_local = total_reason || non_local_headroom_bytes < NON_LOCAL_STAGING_KEEP_HEADROOM;
        let host_ram = host_avail_phys_bytes < HOST_RAM_STAGING_KEEP_FLOOR;
        Self { local: true, non_local, host_ram }
    }

    pub(super) const fn trims_non_local(self) -> bool {
        self.non_local || self.host_ram
    }

    pub(super) const fn label(self) -> &'static str {
        match (self.local, self.non_local, self.host_ram) {
            (true, true, true) => "all",
            (true, true, false) => "local+non-local",
            (true, false, true) => "local+host-ram",
            (true, false, false) => "local-only",
            (false, true, true) => "non-local+host-ram",
            (false, true, false) => "non-local",
            (false, false, true) => "host-ram",
            (false, false, false) => "none",
        }
    }
}

/// Entry point for external callers (such as `device_x` committed-resource fallback) when a D3D12
/// allocation fails with `E_OUTOFMEMORY`.
pub(in crate::hle::d3d12x) unsafe fn reclaim_under_pressure_for(this: *mut c_void) {
    let Some(dev) = ID3D12Device::from_raw_borrowed(&this) else { return };
    reclaim_under_pressure_as(dev, dev.as_raw() as usize, OomCaller::Other);
}

/// [`reclaim_and_retry_as`] for callers outside `vram`.
pub(in crate::hle::d3d12x) unsafe fn reclaim_and_retry_for_as<T>(
    this: *mut c_void,
    class: OomClass,
    caller: OomCaller,
    retry: impl FnOnce() -> T,
    worked: impl FnOnce(&T) -> bool,
) -> Option<T> {
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    reclaim_and_retry_as(dev, dev.as_raw() as usize, class, caller, retry, worked)
}

/// A full OOM pass unless earlier ones for `(device, class)` did not help and still rest.
/// Returns `Some(pass_duration)` when a pass ran, or `None` when resting (or `this` is null).
/// Callers that do not invoke [`reclaim_and_retry_for_as`] next MUST report the outcome via
/// [`record_oom_rest_outcome_for`].
pub(in crate::hle::d3d12x) unsafe fn reclaim_unless_resting_for_as(
    this: *mut c_void,
    class: OomClass,
    caller: OomCaller,
) -> Option<std::time::Duration> {
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let key = dev.as_raw() as usize;
    if oom_rest_enabled() {
        let mut g = oom_rests().lock().unwrap_or_else(|e| e.into_inner());
        let r = g.entry((key, class)).or_default();
        if !r.may_run(std::time::Instant::now()) {
            let n = r.skipped();
            drop(g);
            record_oom_caller_skipped(caller);
            if n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: {n} full OOM reclaims skipped [{}/{}]: earlier ones did not help",
                    caller.label(),
                    class.label(),
                );
            }
            return None;
        }
    }
    let begun = std::time::Instant::now();
    reclaim_under_pressure_as(dev, key, caller);
    Some(begun.elapsed())
}

/// Record whether an allocation whose reclaim pass ran via [`reclaim_unless_resting_for_as`]
/// succeeded afterwards.
pub(in crate::hle::d3d12x) unsafe fn record_oom_rest_outcome_for(
    this: *mut c_void,
    class: OomClass,
    took: std::time::Duration,
    helped: bool,
) {
    if !oom_rest_enabled() {
        return;
    }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&this) else { return };
    oom_rests()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry((dev.as_raw() as usize, class))
        .or_default()
        .done(std::time::Instant::now(), took, helped);
}

/// Rate-limited soft-budget refusal reclaim entry point for external callers (`device_x`,
/// `small_tex`). Returns `true` when one reclaim pass ran, or `false` when suppressed or `this`
/// is null. Genuine `E_OUTOFMEMORY` failures must still call [`reclaim_under_pressure_for`].
pub(in crate::hle::d3d12x) unsafe fn reclaim_for_soft_budget_refusal_for(
    this: *mut c_void,
    need_bytes: u64,
) -> bool {
    let Some(dev) = ID3D12Device::from_raw_borrowed(&this) else { return false };
    matches!(
        reclaim_for_soft_budget_refusal(dev, dev.as_raw() as usize, need_bytes),
        SoftReclaimOutcome::Ran { .. }
    )
}

/// Gentle idle-page / periodic-reclaim window when adapter local usage exceeds `UCL_LOCAL_BUDGET`
/// (`local_over_budget_active`) BEFORE crossing OS `local.Budget` (`hard_reclaim_active`).
pub(super) const SOFT_OVER_BUDGET_IDLE: std::time::Duration = std::time::Duration::from_millis(500);
/// Minimum idle age passed to `sweep_view_at_under_pressure_bounded` during pressure reclaim
/// (1500 ms) so recently used visible `view_at` textures stay protected at 30+ FPS while slow
/// 0.5-2 FPS frames reclaim idle textures after 2 frames under local budget pressure.
pub(super) const VIEW_AT_PRESSURE_IDLE: std::time::Duration = std::time::Duration::from_millis(1500);

/// Synchronous wait budgets for [`reclaim_under_pressure_scoped`].
///
/// On hot `local-only` budget-refusal reclaim (`!scope.trims_non_local()`), keep waits tightly
/// bounded (fast non-blocking `late_release` reap + brief fence polls + asynchronous heap
/// retirement) so slow GPU frames never burn hundreds of milliseconds on reclaim stalls. Reserve
/// the full 100-200 ms blocking waits for genuine OOM / combined-residency / host-RAM pressure
/// (`scope.trims_non_local()` / `ReclaimScope::ALL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReclaimWaitBudgets {
    pub(super) reclaim_views: std::time::Duration,
    pub(super) reclaim_views_max_wall: std::time::Duration,
    pub(super) mip_trim_queue_wait: std::time::Duration,
    pub(super) pre_late_release: std::time::Duration,
    pub(super) held_unmaps: std::time::Duration,
    pub(super) pages_fence: std::time::Duration,
    pub(super) queues_idle: std::time::Duration,
    pub(super) retire_wait: Option<std::time::Duration>,
    pub(super) post_late_release: std::time::Duration,
    pub(super) total_cap: Option<std::time::Duration>,
    pub(super) view_at_batch: usize,
}

#[cfg(test)]
pub(super) const fn reclaim_wait_budgets(scope: ReclaimScope) -> ReclaimWaitBudgets {
    reclaim_wait_budgets_for_cause(scope, ReclaimCause::SoftBudget)
}

/// Synchronous wait budgets tuned by [`ReclaimScope`] and [`ReclaimCause`]:
/// - [`ReclaimCause::Oom`] (real driver `E_OUTOFMEMORY` only): unbounded full blocking waits
///   (`total_cap: None`), never gated on `scope.trims_non_local()` alone.
/// - [`ReclaimCause::SoftBudget`] (render thread, regardless of `scope`): strictly bounded to
///   `16 ms` (`queues_idle: 4 ms`) so soft budget refusals never stall frame submission.
/// - [`ReclaimCause::Worker`] / [`ReclaimCause::OsTrim`] (background thread): bounded to `80 ms`
///   (`queues_idle: 45 ms`) across both local-only and non-local/host-RAM scopes.
pub(super) const fn reclaim_wait_budgets_for_cause(
    scope: ReclaimScope,
    cause: ReclaimCause,
) -> ReclaimWaitBudgets {
    match cause {
        ReclaimCause::Oom => ReclaimWaitBudgets {
            reclaim_views: std::time::Duration::from_millis(100),
            reclaim_views_max_wall: std::time::Duration::from_millis(400),
            mip_trim_queue_wait: std::time::Duration::from_millis(100),
            pre_late_release: std::time::Duration::from_millis(200),
            held_unmaps: std::time::Duration::from_millis(100),
            pages_fence: std::time::Duration::from_millis(100),
            queues_idle: std::time::Duration::from_millis(150),
            retire_wait: Some(std::time::Duration::from_millis(200)),
            post_late_release: std::time::Duration::from_millis(200),
            total_cap: None,
            view_at_batch: super::super::real::VIEW_AT_HARD_SWEEP_BATCH,
        },
        ReclaimCause::SoftBudget => ReclaimWaitBudgets {
            reclaim_views: std::time::Duration::from_millis(2),
            reclaim_views_max_wall: std::time::Duration::from_millis(2),
            mip_trim_queue_wait: std::time::Duration::from_millis(3),
            pre_late_release: std::time::Duration::ZERO,
            held_unmaps: std::time::Duration::from_millis(2),
            pages_fence: std::time::Duration::from_millis(3),
            queues_idle: std::time::Duration::from_millis(4),
            retire_wait: None,
            post_late_release: std::time::Duration::ZERO,
            total_cap: Some(std::time::Duration::from_millis(16)),
            view_at_batch: super::super::real::VIEW_AT_HARD_SWEEP_BATCH / 4,
        },
        ReclaimCause::Worker | ReclaimCause::OsTrim => ReclaimWaitBudgets {
            reclaim_views: std::time::Duration::from_millis(5),
            reclaim_views_max_wall: std::time::Duration::from_millis(5),
            mip_trim_queue_wait: std::time::Duration::from_millis(8),
            pre_late_release: std::time::Duration::ZERO,
            held_unmaps: std::time::Duration::from_millis(5),
            pages_fence: std::time::Duration::from_millis(8),
            queues_idle: std::time::Duration::from_millis(45),
            retire_wait: None,
            post_late_release: std::time::Duration::ZERO,
            total_cap: Some(std::time::Duration::from_millis(80)),
            view_at_batch: if scope.trims_non_local() {
                super::super::real::VIEW_AT_HARD_SWEEP_BATCH / 2
            } else {
                super::super::real::VIEW_AT_HARD_SWEEP_BATCH / 4
            },
        },
    }
}

/// Pure decision for whether a `local-only` pressure reclaim pass should invoke bounded
/// `view_at` eviction after pool/arena sealing: true whenever `scope.local && !scope.trims_non_local()`,
/// active local pressure exists (`over_local_budget || need_bytes > 0`), pool/arena sealing freed
/// less than `need_bytes` (or `0` when `need_bytes == 0`), and time remains before the shared
/// `deadline` (`<= 45 ms`).
pub(super) fn should_run_local_only_view_at_fallback(
    scope: ReclaimScope,
    hard_enabled: bool,
    over_local_budget: bool,
    sealed_bytes: u64,
    need_bytes: u64,
    deadline: Option<std::time::Instant>,
    now: std::time::Instant,
) -> bool {
    if !scope.local || scope.trims_non_local() || !hard_enabled {
        return false;
    }
    if !over_local_budget && need_bytes == 0 {
        return false;
    }
    let shortfall = if need_bytes > 0 {
        sealed_bytes < need_bytes
    } else {
        sealed_bytes == 0
    };
    shortfall && deadline.is_none_or(|dl| now < dl)
}

/// Clamp one reclaim step's wait duration against an optional shared pass `deadline`.
pub(super) fn bounded_step_wait(
    step: std::time::Duration,
    deadline: Option<std::time::Instant>,
    now: std::time::Instant,
) -> std::time::Duration {
    match deadline {
        Some(dl) => step.min(dl.saturating_duration_since(now)),
        None => step,
    }
}

/// Periodic `before_execute` reclaim parameters resolved from hard over-budget and local-budget
/// pressure state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PeriodicReclaimPolicy {
    pub(super) interval: std::time::Duration,
    pub(super) idle_age: std::time::Duration,
    pub(super) keep_spare: usize,
}

/// Pure policy resolver for `before_execute`:
/// - under hard over-budget VRAM pressure (`hard_active`, e.g. `local > os_budget` or total near
///   OS wall), reclaim every `HARD_IDLE` (250 ms), expire idle pages and arenas after `HARD_IDLE`,
///   and drop ALL empty pool heaps (`keep_spare = 0`);
/// - when local usage exceeds `UCL_LOCAL_BUDGET` (`over_local_budget`) before crossing OS
///   `local.Budget`, proactively reclaim every `SOFT_OVER_BUDGET_IDLE` (500 ms), expire idle pages
///   and arenas after `SOFT_OVER_BUDGET_IDLE`, and drop empty spare pool heaps (`keep_spare = 0`)
///   so headroom recovers before Windows WDDM begins PCIe paging;
/// - otherwise keep the steady-state 1 s interval, `IDLE` (2 s), and `default_keep_spare`.
/// Pure policy resolver for `before_execute` incorporating `UCL_TARGET_SLACK_CAP_MB` (`slack_over_cap`).
/// When target-pool slack (idle + cooling + partially-free pool bytes) exceeds the configured cap,
/// tighten to `HARD_IDLE` (250 ms) and `keep_spare = 0` so completed cooled target pages release
/// empty pool heaps promptly without waiting 2 s.
pub(super) fn periodic_reclaim_policy_with_slack(
    hard_active: bool,
    over_local_budget: bool,
    slack_over_cap: bool,
    default_keep_spare: usize,
) -> PeriodicReclaimPolicy {
    if hard_active || slack_over_cap {
        PeriodicReclaimPolicy {
            interval: HARD_IDLE,
            idle_age: HARD_IDLE,
            keep_spare: 0,
        }
    } else {
        periodic_reclaim_policy_for(false, over_local_budget, default_keep_spare)
    }
}

pub(super) fn periodic_reclaim_policy_for(
    hard_active: bool,
    over_local_budget: bool,
    default_keep_spare: usize,
) -> PeriodicReclaimPolicy {
    if hard_active {
        PeriodicReclaimPolicy {
            interval: HARD_IDLE,
            idle_age: HARD_IDLE,
            keep_spare: 0,
        }
    } else if over_local_budget {
        PeriodicReclaimPolicy {
            interval: SOFT_OVER_BUDGET_IDLE,
            idle_age: SOFT_OVER_BUDGET_IDLE,
            keep_spare: 0,
        }
    } else {
        PeriodicReclaimPolicy {
            interval: std::time::Duration::from_secs(1),
            idle_age: IDLE,
            keep_spare: default_keep_spare,
        }
    }
}

/// Legacy 2-arg wrapper preserved for existing unit tests (`over_local_budget = false`).
#[cfg(test)]
pub(super) fn periodic_reclaim_policy(hard_active: bool, default_keep_spare: usize) -> PeriodicReclaimPolicy {
    periodic_reclaim_policy_for(hard_active, false, default_keep_spare)
}

/// Cause classifying why [`reclaim_under_pressure_scoped_with_cause`] ran, keeping genuine
/// driver `E_OUTOFMEMORY` recovery strictly distinct from soft residency-budget refusal reclaim
/// and asynchronous worker / OS-trim reclaim in both control flow and telemetry.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReclaimCause {
    /// Real D3D12 `E_OUTOFMEMORY` / binding failure: unconditional full `ReclaimScope::ALL`.
    Oom = 0,
    /// Soft `budget_refused_bind` fallback (no driver OOM): rate-limited via
    /// [`SoftBudgetReclaimGate`] and scoped via `local_budget::soft_reclaim_scope`.
    SoftBudget = 1,
    /// Asynchronous `ucl-local-reclaim` worker request.
    Worker = 2,
    /// Asynchronous WDDM `ID3D12Device15` OS trim notification.
    OsTrim = 3,
}

impl ReclaimCause {
    pub(super) const ALL: [Self; 4] = [Self::Oom, Self::SoftBudget, Self::Worker, Self::OsTrim];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Oom => "oom",
            Self::SoftBudget => "soft-budget",
            Self::Worker => "worker",
            Self::OsTrim => "os-trim",
        }
    }
}

/// Lock-free per-cause reclaim timing & yield telemetry indexed by `[ReclaimCause as usize]`:
/// `[0]` calls, `[1]` total_ns, `[2]` max_ns, `[3]` local_freed_bytes, `[4]` staging_trimmed_bytes.
static RECLAIM_BY_CAUSE: [[std::sync::atomic::AtomicU64; 5]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ReclaimCauseStats {
    pub(super) calls: u64,
    pub(super) total_ns: u64,
    pub(super) max_ns: u64,
    pub(super) local_freed_bytes: u64,
    pub(super) staging_trimmed_bytes: u64,
}

pub(super) fn record_reclaim_cause_stats(
    cause: ReclaimCause,
    elapsed_ns: u64,
    local_freed_bytes: u64,
    staging_trimmed_bytes: u64,
) {
    let row = &RECLAIM_BY_CAUSE[cause as usize];
    row[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    row[1].fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
    row[2].fetch_max(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
    if local_freed_bytes > 0 {
        row[3].fetch_add(local_freed_bytes, std::sync::atomic::Ordering::Relaxed);
    }
    if staging_trimmed_bytes > 0 {
        row[4].fetch_add(staging_trimmed_bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) fn reclaim_by_cause_snapshot() -> [ReclaimCauseStats; 4] {
    let mut out = [ReclaimCauseStats::default(); 4];
    for (i, row) in RECLAIM_BY_CAUSE.iter().enumerate() {
        out[i] = ReclaimCauseStats {
            calls: row[0].load(std::sync::atomic::Ordering::Relaxed),
            total_ns: row[1].load(std::sync::atomic::Ordering::Relaxed),
            max_ns: row[2].load(std::sync::atomic::Ordering::Relaxed),
            local_freed_bytes: row[3].load(std::sync::atomic::Ordering::Relaxed),
            staging_trimmed_bytes: row[4].load(std::sync::atomic::Ordering::Relaxed),
        };
    }
    out
}

pub(super) fn format_reclaim_by_cause_line(snap: &[ReclaimCauseStats; 4]) -> Option<String> {
    let mut parts = Vec::new();
    for cause in ReclaimCause::ALL {
        let s = snap[cause as usize];
        if s.calls == 0 {
            continue;
        }
        let total_ms = s.total_ns as f64 / 1_000_000.0;
        let max_ms = s.max_ns as f64 / 1_000_000.0;
        parts.push(format!(
            "{}(calls={}, total={:.1}ms, max={:.1}ms, local={}MB, staging={}MB)",
            cause.label(),
            s.calls,
            total_ms,
            max_ms,
            s.local_freed_bytes >> 20,
            s.staging_trimmed_bytes >> 20,
        ));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("reclaim_by_cause: {}", parts.join(", ")))
    }
}

/// Independent [`OomRest`] back-off buckets so failures in optional/deferrable allocations
/// (`Upload`, `SmallHeap`, `Deferred`) never put title-facing allocations (`Title`) to rest,
/// and a failed multi-MiB small-texture heap never denies a 64 KiB bind or small committed texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::hle::d3d12x) enum OomClass {
    Upload,
    SmallHeap,
    Deferred,
    Title,
}

impl OomClass {
    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Upload => "upload",
            Self::SmallHeap => "small_heap",
            Self::Deferred => "deferred",
            Self::Title => "title",
        }
    }
}

/// Caller label attached to `ReclaimCause::Oom` passes and skips in `reclaim_by_cause`.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum OomCaller {
    Upload = 0,
    SmallTex = 1,
    Deferred = 2,
    Device = 3,
    Placement = 4,
    Other = 5,
}

impl OomCaller {
    pub(super) const COUNT: usize = 6;
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::Upload,
        Self::SmallTex,
        Self::Deferred,
        Self::Device,
        Self::Placement,
        Self::Other,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::Upload => "upload",
            Self::SmallTex => "small_tex",
            Self::Deferred => "deferred",
            Self::Device => "device",
            Self::Placement => "placement",
            Self::Other => "other",
        }
    }
}

/// Lock-free per-caller OOM counters indexed by `[OomCaller as usize]`:
/// `[0]` calls, `[1]` skipped, `[2]` total_ns, `[3]` max_ns.
static OOM_BY_CALLER: [[std::sync::atomic::AtomicU64; 4]; OomCaller::COUNT] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; OomCaller::COUNT];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct OomCallerStats {
    pub(super) calls: u64,
    pub(super) skipped: u64,
    pub(super) total_ns: u64,
    pub(super) max_ns: u64,
}

pub(super) fn record_oom_caller_pass(caller: OomCaller, elapsed_ns: u64) {
    let row = &OOM_BY_CALLER[caller as usize];
    row[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    row[2].fetch_add(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
    row[3].fetch_max(elapsed_ns, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn record_oom_caller_skipped(caller: OomCaller) {
    OOM_BY_CALLER[caller as usize][1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn oom_by_caller_snapshot() -> [OomCallerStats; OomCaller::COUNT] {
    let mut out = [OomCallerStats::default(); OomCaller::COUNT];
    for (i, row) in OOM_BY_CALLER.iter().enumerate() {
        out[i] = OomCallerStats {
            calls: row[0].load(std::sync::atomic::Ordering::Relaxed),
            skipped: row[1].load(std::sync::atomic::Ordering::Relaxed),
            total_ns: row[2].load(std::sync::atomic::Ordering::Relaxed),
            max_ns: row[3].load(std::sync::atomic::Ordering::Relaxed),
        };
    }
    out
}

pub(super) fn format_oom_callers_suffix(
    snap: &[OomCallerStats; OomCaller::COUNT],
) -> Option<String> {
    let mut parts = Vec::new();
    for caller in OomCaller::ALL {
        let s = snap[caller as usize];
        if s.calls == 0 && s.skipped == 0 {
            continue;
        }
        parts.push(format!(
            "{}(calls={}, skip={}, total={:.1}ms, max={:.1}ms)",
            caller.label(),
            s.calls,
            s.skipped,
            s.total_ns as f64 / 1_000_000.0,
            s.max_ns as f64 / 1_000_000.0,
        ));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!("oom_callers: {}", parts.join(", ")))
    }
}

pub(super) fn format_reclaim_by_cause_line_with_callers(
    cause_snap: &[ReclaimCauseStats; 4],
    caller_snap: &[OomCallerStats; OomCaller::COUNT],
) -> Option<String> {
    let base = format_reclaim_by_cause_line(cause_snap);
    let callers = format_oom_callers_suffix(caller_snap);
    match (base, callers) {
        (Some(b), Some(c)) => Some(format!("{b}; {c}")),
        (Some(b), None) => Some(b),
        (None, Some(c)) => Some(format!("reclaim_by_cause: {c}")),
        (None, None) => None,
    }
}

/// Periodic `UCL_ACTIVITY=1` status line summarizing VRAM pressure reclaim timing and yields by
/// cause, plus per-caller OOM pass/skip breakdowns (`None` until at least one reclaim pass/skip).
pub fn reclaim_by_cause_status_line() -> Option<String> {
    format_reclaim_by_cause_line_with_callers(&reclaim_by_cause_snapshot(), &oom_by_caller_snapshot())
}

/// Per-step timing buckets for `ReclaimCause::SoftBudget` (Codex #2169 / Claude #2173 #4),
/// identifying which step dominates render-thread soft-budget overruns (`> 16 ms`).
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SoftReclaimStep {
    /// DXGI `QueryVideoMemoryInfo` / `local_budget::soft_reclaim_scope`.
    ScopeQuery = 0,
    /// Step 0 / 0c / 1: `reclaim_views_timed`, `drain_recycled`, `reclaim_completed_to_free`,
    /// `reserved_pool` lock+drain, `trim_levels_under_pressure_with_wait`, `pre_late_release`.
    TitleTex = 1,
    /// Steps 2-4: `held_unmaps`, `pages_fence`, `wait_device_queues_idle`, `detach_and_retire`,
    /// `post_late_release`.
    PoolsArenas = 2,
    /// Steps 0b & 5b: `sweep_view_at_under_pressure_bounded` (+ follow-up `late_release` drain).
    ViewAt = 3,
    /// Step 6: `sparse::reclaim_under_pressure_deadline`, `trim_free_to`, `drain_free_scratch`,
    /// `drain_fixup_pool`, `alloc_pool::trim_idle_aside`.
    SparseStep = 4,
    /// Releasing dropped COM objects outside locks (`drained_reserved`, `done` unmapped targets).
    ComDrop = 5,
}

impl SoftReclaimStep {
    pub(super) const COUNT: usize = 6;
    pub(super) const ALL: [Self; Self::COUNT] = [
        Self::ScopeQuery,
        Self::TitleTex,
        Self::PoolsArenas,
        Self::ViewAt,
        Self::SparseStep,
        Self::ComDrop,
    ];

    pub(super) const fn label(self) -> &'static str {
        match self {
            Self::ScopeQuery => "scope_query",
            Self::TitleTex => "title_tex",
            Self::PoolsArenas => "pools_arenas",
            Self::ViewAt => "view_at",
            Self::SparseStep => "sparse_step",
            Self::ComDrop => "com_drop",
        }
    }
}

/// Lock-free `SoftBudget` per-step wall timings indexed by `[SoftReclaimStep as usize]`:
/// `[0]` calls, `[1]` total_us, `[2]` max_us.
static SOFT_RECLAIM_STEPS: [[std::sync::atomic::AtomicU64; 3]; SoftReclaimStep::COUNT] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; SoftReclaimStep::COUNT];
/// Number of `SoftBudget` passes that hit the 16 ms `total_deadline`, skipped remaining optional
/// inline steps on the render thread, and handed off to `local_budget::request_async_reclaim`.
static SOFT_RECLAIM_HANDOVERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SoftReclaimStepStats {
    pub(super) calls: u64,
    pub(super) total_us: u64,
    pub(super) max_us: u64,
}

#[inline]
pub(super) fn record_soft_reclaim_step_us(step: SoftReclaimStep, elapsed_us: u64) {
    let row = &SOFT_RECLAIM_STEPS[step as usize];
    row[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    row[1].fetch_add(elapsed_us, std::sync::atomic::Ordering::Relaxed);
    row[2].fetch_max(elapsed_us, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn record_soft_step_if(cause: ReclaimCause, step: SoftReclaimStep, started: Option<std::time::Instant>) {
    if cause == ReclaimCause::SoftBudget {
        if let Some(t0) = started {
            let us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
            record_soft_reclaim_step_us(step, us);
        }
    }
}

pub(super) fn reclaim_soft_steps_snapshot() -> ([SoftReclaimStepStats; SoftReclaimStep::COUNT], u64) {
    let mut out = [SoftReclaimStepStats::default(); SoftReclaimStep::COUNT];
    for (i, row) in SOFT_RECLAIM_STEPS.iter().enumerate() {
        out[i] = SoftReclaimStepStats {
            calls: row[0].load(std::sync::atomic::Ordering::Relaxed),
            total_us: row[1].load(std::sync::atomic::Ordering::Relaxed),
            max_us: row[2].load(std::sync::atomic::Ordering::Relaxed),
        };
    }
    (out, SOFT_RECLAIM_HANDOVERS.load(std::sync::atomic::Ordering::Relaxed))
}

pub(super) fn format_reclaim_soft_steps_line(
    snap: &[SoftReclaimStepStats; SoftReclaimStep::COUNT],
    handovers: u64,
) -> Option<String> {
    let mut parts = Vec::new();
    for step in SoftReclaimStep::ALL {
        let s = snap[step as usize];
        if s.calls == 0 {
            continue;
        }
        let tot_ms = s.total_us as f64 / 1000.0;
        let max_ms = s.max_us as f64 / 1000.0;
        parts.push(format!(
            "{}(n={}, tot={tot_ms:.1}ms, max={max_ms:.1}ms)",
            step.label(),
            s.calls,
        ));
    }
    if parts.is_empty() && handovers == 0 {
        None
    } else {
        Some(format!("reclaim_soft_steps: {}, handovers={handovers}", parts.join(", ")))
    }
}

/// Periodic `UCL_ACTIVITY=1` / `UCL_LOCAL_BUDGET` status line reporting per-step wall timings and
/// post-deadline async worker handover count for `SoftBudget` reclaims (`None` until first run).
pub fn reclaim_soft_steps_status_line() -> Option<String> {
    let (snap, handovers) = reclaim_soft_steps_snapshot();
    format_reclaim_soft_steps_line(&snap, handovers)
}

/// True iff `cause` is `ReclaimCause::SoftBudget` and the shared `16 ms` `total_deadline` has
/// already expired at `now`, signalling that remaining optional inline steps must be skipped and
/// handed off to the asynchronous `ucl-local-reclaim` worker.
#[inline]
pub(super) fn soft_deadline_expired(
    cause: ReclaimCause,
    total_deadline: Option<std::time::Instant>,
    now: std::time::Instant,
) -> bool {
    cause == ReclaimCause::SoftBudget && total_deadline.is_some_and(|dl| now >= dl)
}

/// Separate lock-free telemetry counters distinguishing genuine `E_OUTOFMEMORY` reclaims from
/// soft `budget_refused_bind` reclaims (run vs suppressed).
static OOM_RECLAIMS_RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SOFT_BUDGET_RECLAIMS_RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SOFT_BUDGET_RECLAIMS_SUPPRESSED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Monotonic epoch bumped whenever GPU-retired pool heaps or arenas complete and detach into
/// `late_release`, immediately lifting any active soft-budget reclaim backoff.
static RETIRED_HEAPS_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Snapshot of `(oom_reclaims_run, soft_budget_reclaims_run, soft_budget_reclaims_suppressed)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn soft_budget_reclaim_stats() -> (u64, u64, u64) {
    (
        OOM_RECLAIMS_RUN.load(std::sync::atomic::Ordering::Relaxed),
        SOFT_BUDGET_RECLAIMS_RUN.load(std::sync::atomic::Ordering::Relaxed),
        SOFT_BUDGET_RECLAIMS_SUPPRESSED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Progress epochs observed by [`SoftBudgetReclaimGate`]: any advance proves budget reopened,
/// backoff reset (recovery / fresh OOM), or GPU-retired heaps finished freeing, immediately
/// lifting soft-budget reclaim suppression.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SoftReclaimEpochs {
    pub(super) reclaim_open: u64,
    pub(super) backoff_reset: u64,
    pub(super) retired_heaps: u64,
}

impl SoftReclaimEpochs {
    pub(super) fn current() -> Self {
        Self {
            reclaim_open: local_budget::reclaim_open_epoch(),
            backoff_reset: local_budget::backoff_reset_epoch(),
            retired_heaps: RETIRED_HEAPS_EPOCH.load(std::sync::atomic::Ordering::Acquire),
        }
    }
}

/// Outcome of a soft `budget_refused_bind` reclaim check in `vram/deferred.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SoftReclaimOutcome {
    /// Executed one rate-limited, segment-scoped soft reclaim pass and freed `freed_bytes`.
    Ran { freed_bytes: u64 },
    /// Suppressed a redundant synchronous soft reclaim during an active pass or zero-yield
    /// cooldown window with no progress epoch change.
    Suppressed,
}

/// Short burst guard (250 ms) after a useful/partial soft-budget reclaim so a multi-texture
/// submit/refresh burst never storms repeated synchronous reclaims within a single frame.
pub(super) const SOFT_RECLAIM_BURST_GUARD: std::time::Duration = std::time::Duration::from_millis(250);
/// Shorter zero-yield cooldown cap (2 s) ONLY when combined OS total/non-local residency is
/// genuinely tight (`scope.non_local`), stopping back-to-back zero-yield calls in one frame while
/// letting local-only and host-RAM-only soft refusals back off exponentially (`2s -> 4s -> 8s -> 15s`).
pub(super) const SOFT_RECLAIM_NON_LOCAL_MAX_COOLDOWN: std::time::Duration =
    std::time::Duration::from_secs(2);

pub(super) const fn soft_budget_reclaim_cooldown(
    zero_yield_streak: u32,
    non_local_pressure: bool,
) -> std::time::Duration {
    if zero_yield_streak == 0 {
        return SOFT_RECLAIM_BURST_GUARD;
    }
    let base = local_budget::reclaim_backoff_cooldown(zero_yield_streak);
    if non_local_pressure && base.as_nanos() > SOFT_RECLAIM_NON_LOCAL_MAX_COOLDOWN.as_nanos() {
        SOFT_RECLAIM_NON_LOCAL_MAX_COOLDOWN
    } else {
        base
    }
}

/// Per-device clock- and epoch-injectable gate preventing soft `budget_refused_bind` bursts from
/// running dozens of back-to-back synchronous reclaims after a zero/low-yield pass while never
/// affecting genuine `E_OUTOFMEMORY` recovery.
#[derive(Debug, Default)]
pub(super) struct SoftBudgetReclaimGate {
    in_flight: bool,
    last_run: Option<std::time::Instant>,
    zero_yield_streak: u32,
    seen_epochs: SoftReclaimEpochs,
    runs: u64,
    suppressed: u64,
}

impl SoftBudgetReclaimGate {
    pub(super) const fn new() -> Self {
        Self {
            in_flight: false,
            last_run: None,
            zero_yield_streak: 0,
            seen_epochs: SoftReclaimEpochs { reclaim_open: 0, backoff_reset: 0, retired_heaps: 0 },
            runs: 0,
            suppressed: 0,
        }
    }

    /// Try to claim the synchronous soft-budget reclaim slot at `now`. Returns `Ok(())` when the
    /// caller owns the slot (and must call `finish` or `cancel`), or `Err((suppressed, runs, streak))`
    /// when the attempt is suppressed.
    pub(super) fn try_begin(
        &mut self,
        now: std::time::Instant,
        epochs: SoftReclaimEpochs,
        non_local_pressure: bool,
    ) -> Result<(), (u64, u64, u32)> {
        if self.in_flight {
            self.suppressed = self.suppressed.saturating_add(1);
            return Err((self.suppressed, self.runs, self.zero_yield_streak));
        }
        if epochs != self.seen_epochs {
            self.zero_yield_streak = 0;
            self.last_run = None;
            self.seen_epochs = epochs;
        }
        if let Some(last) = self.last_run {
            let cooldown = soft_budget_reclaim_cooldown(self.zero_yield_streak, non_local_pressure);
            if now.saturating_duration_since(last) < cooldown {
                self.suppressed = self.suppressed.saturating_add(1);
                return Err((self.suppressed, self.runs, self.zero_yield_streak));
            }
        }
        self.in_flight = true;
        self.runs = self.runs.saturating_add(1);
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        finished_at: std::time::Instant,
        freed_bytes: u64,
        need_bytes: u64,
        epochs_after: SoftReclaimEpochs,
    ) {
        self.in_flight = false;
        let epoch_progressed = epochs_after != self.seen_epochs;
        self.seen_epochs = epochs_after;
        let low_yield_target = need_bytes
            .max(4 << 20)
            .min(local_budget::RECLAIM_LOW_YIELD_BYTES);
        if epoch_progressed {
            self.zero_yield_streak = 0;
            self.last_run = None;
        } else if freed_bytes >= local_budget::RECLAIM_GOOD_YIELD_BYTES
            || (need_bytes > 0 && freed_bytes >= need_bytes)
        {
            self.zero_yield_streak = 0;
            self.last_run = Some(finished_at);
        } else if freed_bytes < low_yield_target {
            self.zero_yield_streak = self.zero_yield_streak.saturating_add(1);
            self.last_run = Some(finished_at);
        } else {
            self.zero_yield_streak = 0;
            self.last_run = Some(finished_at);
        }
    }

    pub(super) fn cancel(&mut self) {
        self.in_flight = false;
    }

    #[cfg(test)]
    pub(super) const fn zero_yield_streak(&self) -> u32 {
        self.zero_yield_streak
    }

    #[cfg(test)]
    pub(super) const fn counts(&self) -> (u64, u64) {
        (self.runs, self.suppressed)
    }
}

fn soft_budget_reclaim_gates() -> &'static Mutex<HashMap<usize, SoftBudgetReclaimGate>> {
    static GATES: OnceLock<Mutex<HashMap<usize, SoftBudgetReclaimGate>>> = OnceLock::new();
    GATES.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(test)]
pub(super) fn reset_soft_budget_reclaim_gate_for_test(dev_key: usize) {
    soft_budget_reclaim_gates()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&dev_key);
}

struct SoftReclaimInFlightGuard {
    dev_key: usize,
    armed: bool,
}

impl Drop for SoftReclaimInFlightGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut gates = soft_budget_reclaim_gates()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(gate) = gates.get_mut(&self.dev_key) {
                gate.cancel();
            }
        }
    }
}

/// Rate-limited, segment-scoped reclaim path for soft `budget_refused_bind` fallbacks (non-OOM).
/// Runs strictly outside any gate lock and never calls `local_budget::reset_reclaim_backoff`, so
/// repeated deferred textures under tight VRAM cannot storm synchronous reclaims when zero bytes
/// are reclaimable. Real `E_OUTOFMEMORY` still calls [`reclaim_under_pressure`] unconditionally.
pub(super) unsafe fn reclaim_for_soft_budget_refusal(
    dev: &ID3D12Device,
    dev_key: usize,
    need_bytes: u64,
) -> SoftReclaimOutcome {
    // Check `SoftBudgetReclaimGate` BEFORE `local_budget::soft_reclaim_scope(dev, need_bytes)`
    // using lock-free cached non-local pressure flags so suppressed bursts perform ZERO DXGI
    // queries. Only genuine non-local/total residency pressure caps zero-yield backoff at 2 s;
    // host-RAM-only soft refusals back off exponentially and hand deep trimming to the async worker.
    let cached_non_local_pressure =
        local_budget::hard_total_pressure_active() || local_budget::non_local_headroom_low();
    let now = std::time::Instant::now();
    let epochs_before = SoftReclaimEpochs::current();
    let begin = {
        let mut gates = soft_budget_reclaim_gates()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        gates
            .entry(dev_key)
            .or_insert_with(SoftBudgetReclaimGate::new)
            .try_begin(now, epochs_before, cached_non_local_pressure)
    };
    if let Err((suppressed, runs, streak)) = begin {
        if local_budget::cached_host_avail_phys().is_some_and(|p| p < HOST_RAM_EMERGENCY_BYTES) {
            local_budget::request_async_reclaim(dev, need_bytes, true);
        }
        let total_suppressed =
            SOFT_BUDGET_RECLAIMS_SUPPRESSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if total_suppressed == 1 || total_suppressed.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: soft-budget deferred reclaim suppressed ({suppressed} suppressed, {runs} run on device; total suppressed {total_suppressed}, streak={streak}, non_local={cached_non_local_pressure})",
            );
        }
        return SoftReclaimOutcome::Suppressed;
    }
    SOFT_BUDGET_RECLAIMS_RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut guard = SoftReclaimInFlightGuard { dev_key, armed: true };
    let t_scope = std::time::Instant::now();
    let scope = local_budget::soft_reclaim_scope(dev, need_bytes);
    record_soft_reclaim_step_us(
        SoftReclaimStep::ScopeQuery,
        t_scope.elapsed().as_micros().min(u64::MAX as u128) as u64,
    );
    if local_budget::cached_host_avail_phys().is_some_and(|p| p < HOST_RAM_EMERGENCY_BYTES) {
        local_budget::request_async_reclaim(dev, need_bytes, true);
    }
    let freed_bytes = reclaim_under_pressure_scoped_with_cause_from(
        dev,
        dev_key,
        scope,
        need_bytes,
        ReclaimCause::SoftBudget,
        now,
    );
    let finished_at = std::time::Instant::now();
    let epochs_after = SoftReclaimEpochs::current();
    {
        let mut gates = soft_budget_reclaim_gates()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(gate) = gates.get_mut(&dev_key) {
            gate.finish(finished_at, freed_bytes, need_bytes, epochs_after);
        }
    }
    guard.armed = false;
    SoftReclaimOutcome::Ran { freed_bytes }
}

/// Rests the full OOM reclaim after passes that did not help, for callers that can do without the
/// memory for now (a deferred texture keeps its placeholder and is asked for again by a later use).
/// With memory at its end every such texture ran a full pass of up to a second, for nothing: one
/// PS5 run spent 573 of its 941 seconds that way. The rest is measured, not fixed: a multiple of
/// what the failed pass took, so useless passes keep a bounded share of the time on any machine.
/// It goes by whether the retry got its memory, not by the bytes the pass counted.
#[derive(Debug, Default)]
pub(in crate::hle::d3d12x) struct OomRest {
    until: Option<std::time::Instant>,
    failures: u32,
    skipped: u64,
}

impl OomRest {
    pub(in crate::hle::d3d12x) const MIN: std::time::Duration = std::time::Duration::from_millis(250);
    pub(in crate::hle::d3d12x) const MAX: std::time::Duration = std::time::Duration::from_secs(10);

    pub(in crate::hle::d3d12x) const fn new() -> Self {
        Self { until: None, failures: 0, skipped: 0 }
    }

    /// Whether a full pass may run at `now`.
    pub(in crate::hle::d3d12x) fn may_run(&mut self, now: std::time::Instant) -> bool {
        if self.until.is_some_and(|u| now < u) {
            self.skipped += 1;
            return false;
        }
        true
    }

    /// A pass of `took` ended at `now`; `helped`: the allocation it ran for worked afterwards.
    pub(in crate::hle::d3d12x) fn done(&mut self, now: std::time::Instant, took: std::time::Duration, helped: bool) {
        if helped {
            self.until = None;
            self.failures = 0;
            return;
        }
        let rest = took.saturating_mul(4 << self.failures.min(3)).clamp(Self::MIN, Self::MAX);
        self.failures = self.failures.saturating_add(1);
        self.until = Some(now + rest);
    }

    pub(in crate::hle::d3d12x) fn skipped(&self) -> u64 {
        self.skipped
    }
}

fn oom_rests() -> &'static Mutex<HashMap<(usize, OomClass), OomRest>> {
    static RESTS: OnceLock<Mutex<HashMap<(usize, OomClass), OomRest>>> = OnceLock::new();
    RESTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// `UCL_OOM_REST=0`: every failed allocation runs a full pass, as before.
fn oom_rest_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_OOM_REST").map_or(true, |v| v.trim() != "0"))
}

/// Run a full OOM reclaim and then `retry`, unless earlier passes for `(dev_key, class)` did not
/// help and still rest: then `None`, and the caller keeps its first failure. `worked` tells whether
/// the retry got its memory. No lock is held across the pass or the retry.
pub(super) unsafe fn reclaim_and_retry_as<T>(
    dev: &ID3D12Device,
    dev_key: usize,
    class: OomClass,
    caller: OomCaller,
    retry: impl FnOnce() -> T,
    worked: impl FnOnce(&T) -> bool,
) -> Option<T> {
    let rests = || oom_rests().lock().unwrap_or_else(|e| e.into_inner());
    if oom_rest_enabled() {
        let mut g = rests();
        let r = g.entry((dev_key, class)).or_default();
        if !r.may_run(std::time::Instant::now()) {
            let n = r.skipped();
            drop(g);
            record_oom_caller_skipped(caller);
            if n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: {n} full OOM reclaims skipped [{}/{}]: earlier ones did not help",
                    caller.label(),
                    class.label(),
                );
            }
            return None;
        }
    }
    let begun = std::time::Instant::now();
    reclaim_under_pressure_as(dev, dev_key, caller);
    let took = begun.elapsed();
    let got = retry();
    let helped = worked(&got);
    rests()
        .entry((dev_key, class))
        .or_default()
        .done(std::time::Instant::now(), took, helped);
    Some(got)
}

/// Synchronous VRAM OOM recovery path tagged with `caller`: runs
/// [`reclaim_under_pressure_scoped_with_cause_caller_from`] with [`ReclaimScope::ALL`] and
/// [`ReclaimCause::Oom`] unconditionally, and resets `local_budget`'s zero-yield backoff streak.
pub(super) unsafe fn reclaim_under_pressure_as(
    dev: &ID3D12Device,
    dev_key: usize,
    caller: OomCaller,
) {
    local_budget::reset_reclaim_backoff();
    let _ = reclaim_under_pressure_scoped_with_cause_caller_from(
        dev,
        dev_key,
        ReclaimScope::ALL,
        u64::MAX,
        ReclaimCause::Oom,
        Some(caller),
        std::time::Instant::now(),
    );
}

#[cfg(test)]
pub(super) unsafe fn reclaim_under_pressure(dev: &ID3D12Device, dev_key: usize) {
    reclaim_under_pressure_as(dev, dev_key, OomCaller::Other);
}

/// Drain late releases while strictly honoring `total_deadline` when present (avoiding
/// `late_release::STANDS` 100 ms waits on latency-capped `local-only` reclaim paths).
#[inline]
unsafe fn flush_late_release_with_cap(
    step_budget: std::time::Duration,
    total_deadline: Option<std::time::Instant>,
) {
    match total_deadline {
        Some(dl) => {
            let now = std::time::Instant::now();
            if now < dl {
                let wait = bounded_step_wait(step_budget, Some(dl), now);
                super::super::late_release::flush_wait_bounded(wait, dl);
            }
        }
        None => super::super::late_release::flush_wait(step_budget),
    }
}

/// Segment-scoped synchronous VRAM reclaim path.
///
/// On local-only pressure (`!scope.non_local && !scope.host_ram`), reclaims local-VRAM pools,
/// arenas, lazy mip levels, and sparse `DEFAULT` pools while keeping warm non-local `UPLOAD`
/// staging rings intact and retaining up to [`RESERVED_POOL_LOCAL_KEEP`] warm entries in
/// `reserved_pool`; if `local > budget` (or `local_need > 0`) and pool/arena sealing freed less
/// than `local_need`, invokes bounded `view_at` eviction within the remaining shared `<= 45 ms`
/// deadline so `residency reclaim (local budget)` reclaims idle `view_at` VRAM instead of looping
/// at `freed 0 MB`. On non-local/host-RAM pressure or OOM (`ReclaimScope::ALL`), sweeps `view_at`
/// upfront, drains `reserved_pool` completely, and drops idle/completed non-local upload staging.
///
/// Returns local-VRAM bytes reclaimed directly by this pass (sealed pool/arena heaps, swept
/// `view_at` textures, trimmed mips, sparse default pools, and default transient scratch).
/// Never holds any lock across COM calls or waits.
pub(super) unsafe fn reclaim_under_pressure_scoped_with_cause(
    dev: &ID3D12Device,
    dev_key: usize,
    scope: ReclaimScope,
    local_need: u64,
    cause: ReclaimCause,
) -> u64 {
    reclaim_under_pressure_scoped_with_cause_from(
        dev,
        dev_key,
        scope,
        local_need,
        cause,
        std::time::Instant::now(),
    )
}

/// Pure policy controlling whether Step 6 drains idle two-pass scratch resources.
/// On unified-memory Wine hosts, `scope.host_ram` shares the same physical pool as local VRAM,
/// so draining idle two-pass scratch during `host_ram`-only passes reclaims real memory.
pub(super) const fn should_drain_two_pass_scratch(
    scope_local: bool,
    scope_host_ram: bool,
    under_wine: bool,
    is_soft_budget: bool,
) -> bool {
    !is_soft_budget && (scope_local || (scope_host_ram && under_wine))
}

unsafe fn reclaim_under_pressure_scoped_with_cause_from(
    dev: &ID3D12Device,
    dev_key: usize,
    scope: ReclaimScope,
    local_need: u64,
    cause: ReclaimCause,
    started_at: std::time::Instant,
) -> u64 {
    reclaim_under_pressure_scoped_with_cause_caller_from(
        dev, dev_key, scope, local_need, cause, None, started_at,
    )
}

unsafe fn reclaim_under_pressure_scoped_with_cause_caller_from(
    dev: &ID3D12Device,
    dev_key: usize,
    scope: ReclaimScope,
    local_need: u64,
    cause: ReclaimCause,
    oom_caller: Option<OomCaller>,
    started_at: std::time::Instant,
) -> u64 {
    let _reclaim = part(Part::Reclaim);
    if cause == ReclaimCause::Oom {
        OOM_RECLAIMS_RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let hard = local_budget::hard_reclaim_enabled();
    let reclaim_non_local = scope.trims_non_local();
    let budgets = reclaim_wait_budgets_for_cause(scope, cause);
    let total_deadline = budgets.total_cap.map(|cap| started_at + cap);
    let is_soft = cause == ReclaimCause::SoftBudget;
    let _soft_budget_scope = SoftBudgetReclaimScope::enter(is_soft);
    let mut soft_handed_over = false;
    let mut soft_check_expired = || -> bool {
        if soft_deadline_expired(cause, total_deadline, std::time::Instant::now()) {
            soft_handed_over = true;
            true
        } else {
            false
        }
    };
    // Wake the dedicated failed-retirement retry worker right at the start of OOM recovery so any
    // pending retry overlaps Steps 0-2 and can unblock Steps 3-4 of this same call. Never runs
    // native driver retries inline on the OOM thread.
    super::super::present::wake_failed_queue_retry();
    let mut reserved_drained = 0usize;
    let mut view_at_swept = 0usize;
    let mut view_at_bytes = 0u64;
    let mut mip_trim_textures = 0u64;
    let mut mip_trim_tiles = 0u64;
    // Step 0 + 0c + 1 (title_tex): skip optional work once `SoftBudget` 16 ms deadline expires.
    if !soft_check_expired() {
        let t_title_tex = is_soft.then(std::time::Instant::now);
        // Reclaim retired page-view memory before VRAM's own waits: on the console the driver's
        // heaps and Wine's page views draw from the same direct-memory pool. Whenever a shared
        // `total_deadline` applies (`SoftBudget`, `Worker`, `OsTrim`), pass an explicit `max_wall`
        // via `reclaim_views_timed` so pre-`STATE` waiting cannot stall for the default 400 ms OOM cap.
        if total_deadline.is_none() {
            let _ = super::super::sparse::reclaim_views(budgets.reclaim_views);
        } else {
            let now = std::time::Instant::now();
            let rv_limit = bounded_step_wait(budgets.reclaim_views, total_deadline, now);
            let rv_wall = bounded_step_wait(budgets.reclaim_views_max_wall, total_deadline, now);
            let _ = super::super::sparse::reclaim_views_timed(rv_limit, rv_wall);
        }
        // 0. Drop idle pooled reserved resources to free kernel VM map entries (retaining a warm slice
        //    on local-only / soft-budget passes so streaming warm reuse is not defeated), and unpin
        //    destination local-VRAM textures held by GPU-completed upload jobs into `FREE` BEFORE
        //    `view_at` sweep, `late_release` flush, and Step 4 pool sealing.
        let drained_reserved: Vec<usize> = if !soft_check_expired() {
            drain_recycled();
            if scope.local {
                super::super::title_textures::reclaim_completed_to_free();
            }
            let drain_all_reserved = cause == ReclaimCause::Oom
                || (cause != ReclaimCause::SoftBudget && reclaim_non_local)
                || scope.non_local;
            if !soft_check_expired() && (scope.local || reclaim_non_local) {
                let mut g = PAGES.lock().unwrap();
                g.get_mut(&dev_key)
                    .and_then(Option::as_mut)
                    .map(|p| {
                        if drain_all_reserved {
                            p.reserved_pool.drain_all()
                        } else {
                            p.reserved_pool.drain_excess(RESERVED_POOL_LOCAL_KEEP)
                        }
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        record_soft_step_if(cause, SoftReclaimStep::TitleTex, t_title_tex);

        // Always release any already-popped `drained_reserved` entries (already GPU-fence-verified
        // before entering `reserved_pool`) outside locks so zero COM handles leak, timing COM drop.
        reserved_drained = drained_reserved.len();
        if !drained_reserved.is_empty() {
            let t_com = is_soft.then(std::time::Instant::now);
            for raw in drained_reserved {
                super::super::barrier_groups::forget(raw);
                let f: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(super::super::real::orig_fn(raw as *mut c_void, 2));
                f(raw as *mut c_void);
            }
            record_soft_step_if(cause, SoftReclaimStep::ComDrop, t_com);
        }

        // 0b. On full OOM / combined-residency / host-RAM reclaim (`reclaim_non_local`), sweep cold
        // unreferenced `view_at` textures upfront BEFORE `late_release::flush_wait` and BEFORE
        // `barrier_cutoff` so their pages enter `Pages::idle` and empty pool heaps can seal in this
        // same pass. On `local-only` reclaim, wait until Step 5b so we only touch `view_at` when
        // pool/arena sealing freed `< local_need` under active local pressure.
        if scope.local && reclaim_non_local && hard && !soft_check_expired() {
            let t_view_at = is_soft.then(std::time::Instant::now);
            let (swept, bytes) = super::super::real::sweep_view_at_under_pressure_bounded(
                VIEW_AT_PRESSURE_IDLE,
                budgets.view_at_batch,
                true,
                total_deadline,
            );
            view_at_swept = swept;
            view_at_bytes = bytes;
            record_soft_step_if(cause, SoftReclaimStep::ViewAt, t_view_at);
        }

        // 0c. Trim unread / pressure-clamped finest mips from lazy-level sampled textures BEFORE
        // `barrier_cutoff` so their released tiles are stamped `<= barrier_cutoff` and Step 3's GPU
        // queue barrier + Step 4's `force_reclaim_before_class(barrier_cutoff)` can seal any emptied
        // pool heaps in this same pass. When candidates exist, `trim_levels_under_pressure_with_wait`
        // drains active device queues first before submitting `UpdateTileMappings` on live resources.
        if scope.local && !soft_check_expired() {
            let t_mip = is_soft.then(std::time::Instant::now);
            let mip_wait = bounded_step_wait(budgets.mip_trim_queue_wait, total_deadline, std::time::Instant::now());
            let (texs, tiles) = trim_levels_under_pressure_with_cause(dev, dev_key, cause, mip_wait, total_deadline);
            mip_trim_textures = texs;
            mip_trim_tiles = tiles;
            // 1. Drain completed late releases (hard-deadline bounded reap on local-only; brief wait on full OOM).
            if !soft_check_expired() {
                flush_late_release_with_cap(budgets.pre_late_release, total_deadline);
            }
            record_soft_step_if(cause, SoftReclaimStep::TitleTex, t_mip);
        } else if !soft_check_expired() {
            let t_pre = is_soft.then(std::time::Instant::now);
            flush_late_release_with_cap(budgets.pre_late_release, total_deadline);
            record_soft_step_if(cause, SoftReclaimStep::TitleTex, t_pre);
        }
    }
    let mip_trim_bytes = mip_trim_tiles.saturating_mul(PAGE as u64);

    let mut detached_bytes = 0u64;
    let (barrier_cutoff, pages_done, queues_done, sealed_ok, pool_heaps_detached, arenas_detached) =
        if scope.local && !soft_check_expired() {
            let t_pools = is_soft.then(std::time::Instant::now);
            // 2. Wait for any held superseded-texture unmaps and submit their NULL tile mappings.
            let unmap_wait_marks: Vec<(ID3D12Fence, u64)> =
                if HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
                    Vec::new()
                } else {
                    let pages = PAGES.lock().unwrap();
                    pages
                        .get(&dev_key)
                        .and_then(Option::as_ref)
                        .map(|p| p.held_unmaps.iter().flat_map(|h| h.marks.iter().map(|(f, v)| (f.clone(), *v))).collect())
                        .unwrap_or_default()
                };
            if !unmap_wait_marks.is_empty() && !soft_check_expired() {
                let unmap_wait = bounded_step_wait(budgets.held_unmaps, total_deadline, std::time::Instant::now());
                let _ = wait_fences(&unmap_wait_marks, unmap_wait);
                let observed = held_unmap_completions(dev_key);
                let done = {
                    let mut g = PAGES.lock().unwrap();
                    g.get_mut(&dev_key)
                        .and_then(Option::as_mut)
                        .map(|p| {
                            p.release_held_unmaps(std::time::Instant::now(), |fence| {
                                observed_completion(&observed, fence, |known, current| known.as_raw() == current.as_raw())
                            })
                        })
                        .unwrap_or_default()
                };
                if !done.is_empty() {
                    let t_com = is_soft.then(std::time::Instant::now);
                    drop(done);
                    record_soft_step_if(cause, SoftReclaimStep::ComDrop, t_com);
                }
            }

            // Capture `barrier_cutoff` strictly AFTER Steps 0-2 (so pages released by `view_at`,
            // `late_release::flush_wait`, and `release_held_unmaps` are stamped `<= barrier_cutoff`) and
            // strictly BEFORE Step 3's queue barriers (so completing Step 3 proves zero GPU work submitted
            // before `barrier_cutoff` can still touch any tile stamped `<= barrier_cutoff`).
            let barrier_cutoff = std::time::Instant::now();

            // 3-4-5. Skip remaining pool/arena fence waits and sealing if `SoftBudget` already
            // exhausted its 16 ms budget (handing remaining optional work to `ucl-local-reclaim`).
            let res = if !soft_check_expired() {
                // 3. Wait for the tile-mapping queue and all live device queues to pass work submitted before `barrier_cutoff`.
                let pages_mark: Option<(ID3D12Fence, u64)> = {
                    let g = PAGES.lock().unwrap();
                    g.get(&dev_key).and_then(Option::as_ref).map(|p| (p.fence.clone(), p.value))
                };
                let pages_done = match &pages_mark {
                    Some(mark) => wait_fences(
                        std::slice::from_ref(mark),
                        bounded_step_wait(budgets.pages_fence, total_deadline, std::time::Instant::now()),
                    ),
                    None => true,
                };
                #[cfg(test)]
                run_test_before_reclaim_step3_hook();
                // If a failed queue still exists after Steps 0-2 freed resources, nudge the retry worker again.
                super::super::present::wake_failed_queue_retry();
                if !soft_check_expired() {
                    let queue_wait = bounded_step_wait(budgets.queues_idle, total_deadline, std::time::Instant::now());
                    let (barrier_ok, queues_done) = wait_device_queues_idle(dev, dev_key, queue_wait);

                    // 4-5. Take a Ready snapshot before detaching empty `Pages` pool heaps (`keep_spare = 0`) and
                    //      idle arenas, reconcile against `QUEUES` state generation after detachment, seal (or
                    //      roll back on failure), wait for retirement fences on OOM (`retire_wait`), and reap
                    //      completed heaps into `late_release`.
                    let (sealed_ok, pool_heaps_detached, arenas_detached) = if !soft_check_expired() {
                        detach_and_retire(
                            dev,
                            dev_key,
                            None,
                            barrier_ok,
                            || {
                                let (pools, mark) = {
                                    let mut g = PAGES.lock().unwrap();
                                    if let Some(Some(pages)) = g.get_mut(&dev_key) {
                                        let heaps = if pages_done && queues_done {
                                            pages.force_reclaim_before_class(barrier_cutoff)
                                        } else {
                                            let fallback_idle = if hard || local_budget::local_pressure_active() {
                                                HARD_IDLE
                                            } else if local_budget::local_over_budget_active() {
                                                SOFT_OVER_BUDGET_IDLE
                                            } else {
                                                IDLE
                                            };
                                            pages.sweep_and_reclaim_with_policy(std::time::Instant::now(), fallback_idle, 0)
                                        };
                                        let mark = (!heaps.is_empty()).then(|| (pages.fence.clone(), pages.value));
                                        (heaps, mark)
                                    } else {
                                        (Vec::new(), None)
                                    }
                                };
                                let arenas = ARENAS.lock().unwrap().sweep_all_idle_arenas_for(dev_key);
                                let small_tex = super::super::small_tex::reclaim_empty_heaps(dev_key, 0);
                                detached_bytes = pools
                                    .iter()
                                    .fold(0u64, |acc, p| acc.saturating_add(p.bytes))
                                    .saturating_add(arenas.iter().fold(0u64, |acc, a| acc.saturating_add(a.size as u64)))
                                    .saturating_add(small_tex.iter().fold(0u64, |acc, s| acc.saturating_add(s.bytes)));
                                (RetireCandidates { pools, arenas, small_tex }, mark)
                            },
                            budgets
                                .retire_wait
                                .map(|w| bounded_step_wait(w, total_deadline, std::time::Instant::now())),
                        )
                    } else {
                        (true, 0, 0)
                    };
                    if !soft_check_expired() {
                        flush_late_release_with_cap(budgets.post_late_release, total_deadline);
                    }
                    (barrier_cutoff, pages_done, queues_done, sealed_ok, pool_heaps_detached, arenas_detached)
                } else {
                    (barrier_cutoff, pages_done, false, true, 0, 0)
                }
            } else {
                (barrier_cutoff, false, false, true, 0, 0)
            };
            record_soft_step_if(cause, SoftReclaimStep::PoolsArenas, t_pools);
            res
        } else {
            (std::time::Instant::now(), false, false, true, 0, 0)
        };
    let sealed_bytes = if sealed_ok { detached_bytes } else { 0 };

    // 5b. On `local-only` pressure reclaim (`scope.local && !reclaim_non_local`), when local
    // usage exceeds budget (or `local_need > 0`) and pool/arena sealing freed `< local_need`,
    // invoke bounded `view_at` eviction within the remaining shared deadline so
    // `residency reclaim (local budget)` reclaims idle `view_at` VRAM instead of looping with
    // `freed 0 MB`.
    let over_local_budget = local_budget::local_over_budget_active()
        || local_budget::local_pressure_active()
        || local_budget::hard_reclaim_active();
    if should_run_local_only_view_at_fallback(
        scope,
        hard,
        over_local_budget,
        sealed_bytes,
        local_need,
        total_deadline,
        std::time::Instant::now(),
    ) {
        let t_view_at = is_soft.then(std::time::Instant::now);
        let (swept, bytes) = super::super::real::sweep_view_at_under_pressure_bounded(
            VIEW_AT_PRESSURE_IDLE,
            budgets.view_at_batch,
            true,
            total_deadline,
        );
        view_at_swept = view_at_swept.saturating_add(swept);
        view_at_bytes = view_at_bytes.saturating_add(bytes);
        if swept > 0 && total_deadline.is_none_or(|dl| std::time::Instant::now() < dl) {
            flush_late_release_with_cap(std::time::Duration::ZERO, total_deadline);
        }
        record_soft_step_if(cause, SoftReclaimStep::ViewAt, t_view_at);
    } else if scope.local && !reclaim_non_local && hard && (over_local_budget || local_need > 0) {
        let _ = soft_check_expired();
    }

    // 6. Drop any GPU-completed retired sparse pools (flushing parked/quarantined/GPU-proven
    //    cooling tiles when `hard` is enabled) and idle local/non-local scratch pools. Non-local
    //    `UPLOAD` staging rings are only drained when `scope.non_local || scope.host_ram` so
    //    local-only VRAM pressure never destroys gigabytes of healthy upload staging.
    //    On `SoftBudget`, skip Step 6 entirely once the 16 ms deadline expires and hand off to
    //    the background reclaim worker instead of blocking the render thread.
    let (sparse_stats, upload_in_flight_freed, upload_free_freed, staging_freed, two_pass_freed, split_scratch_freed, allocators_freed) =
        if !soft_check_expired() {
            let t_sparse = is_soft.then(std::time::Instant::now);
            let sparse_stats = if scope.local || reclaim_non_local {
                super::super::sparse::reclaim_under_pressure_deadline(
                    (scope.local && pages_done && queues_done).then_some(barrier_cutoff),
                    hard,
                    total_deadline,
                )
            } else {
                Default::default()
            };
            let avail_phys = local_budget::cached_host_avail_phys();
            let critical_host_ram = avail_phys.is_some_and(|p| p < HOST_RAM_CRITICAL_BYTES);
            let (upload_in_flight_freed, upload_free_freed, staging_freed) = if !soft_check_expired() {
                match cause {
                    ReclaimCause::Oom if reclaim_non_local => (
                        super::super::title_textures::reclaim_completed_uploads(),
                        super::super::texture_upload::drain_free(),
                        crate::gpu::texture::drain_uploaders(),
                    ),
                    ReclaimCause::Worker | ReclaimCause::OsTrim if reclaim_non_local => {
                        super::super::title_textures::reclaim_completed_to_free();
                        if scope.non_local || critical_host_ram {
                            (
                                0,
                                super::super::texture_upload::drain_free(),
                                crate::gpu::texture::drain_uploaders(),
                            )
                        } else {
                            (0, super::super::texture_upload::trim_free_to(32 << 20), 0)
                        }
                    }
                    ReclaimCause::SoftBudget => {
                        if scope.non_local || critical_host_ram {
                            (0, super::super::texture_upload::trim_free_to(32 << 20), 0)
                        } else {
                            (0, 0, 0)
                        }
                    }
                    _ => (0, 0, 0),
                }
            } else {
                (0, 0, 0)
            };
            let (two_pass_freed, split_scratch_freed) = if (scope.local || scope.host_ram) && !soft_check_expired() {
                let two_pass = if should_drain_two_pass_scratch(
                    scope.local,
                    scope.host_ram,
                    crate::util::under_wine(),
                    cause == ReclaimCause::SoftBudget,
                ) {
                    if cause == ReclaimCause::Oom {
                        super::super::bind::drain_free_res()
                    } else {
                        super::super::bind::trim_free_res()
                    }
                } else {
                    0
                };
                (
                    two_pass,
                    super::super::real::dispatch_chain::drain_free_scratch(),
                )
            } else {
                (0, 0)
            };
            let allocators_freed = if (scope.local || reclaim_non_local) && !soft_check_expired() {
                let _ = super::drain_fixup_pool();
                super::super::alloc_pool::trim_idle_aside(hard)
            } else {
                0
            };
            record_soft_step_if(cause, SoftReclaimStep::SparseStep, t_sparse);
            (
                sparse_stats,
                upload_in_flight_freed,
                upload_free_freed,
                staging_freed,
                two_pass_freed,
                split_scratch_freed,
                allocators_freed,
            )
        } else {
            (Default::default(), 0, 0, 0, 0, 0, 0)
        };
    if soft_handed_over && local_budget::request_async_reclaim(dev, local_need, scope.host_ram) {
        SOFT_RECLAIM_HANDOVERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let sparse_freed = sparse_stats.pools_freed_bytes;
    let sparse_rb_freed = sparse_stats.readback_pool_freed_bytes as u64;
    let transient_freed = upload_in_flight_freed
        .saturating_add(upload_free_freed)
        .saturating_add(staging_freed)
        .saturating_add(two_pass_freed)
        .saturating_add(split_scratch_freed)
        .saturating_add(sparse_rb_freed);
    let (pool_heaps_sealed, arenas_sealed, pool_heaps_rolled_back, arenas_rolled_back) = if sealed_ok {
        (pool_heaps_detached, arenas_detached, 0, 0)
    } else {
        (0, 0, pool_heaps_detached, arenas_detached)
    };
    if hard {
        local_budget::record_hard_reclaim(
            true,
            sealed_bytes,
            view_at_swept as u64,
            view_at_bytes,
            sparse_freed as u64,
            transient_freed,
        );
    }
    if reserved_drained > 0
        || view_at_swept > 0
        || mip_trim_textures > 0
        || pool_heaps_detached > 0
        || arenas_detached > 0
        || sparse_freed > 0
        || sparse_stats.cooling_drained_tiles > 0
        || sparse_stats.lock_missed
        || transient_freed > 0
        || allocators_freed > 0
    {
        let mut extra = String::new();
        if view_at_swept > 0 {
            extra.push_str(&format!(", {} view-at ({} MiB)", view_at_swept, view_at_bytes >> 20));
        }
        if mip_trim_textures > 0 {
            extra.push_str(&format!(", {} mip-trimmed ({} MiB)", mip_trim_textures, mip_trim_bytes >> 20));
        }
        if allocators_freed > 0 {
            extra.push_str(&format!(", {allocators_freed} put-aside allocator(s)"));
        }
        if sparse_rb_freed > 0 {
            extra.push_str(&format!(", {} MiB sparse readback pool", sparse_rb_freed >> 20));
        }
        if sparse_stats.cooling_drained_tiles > 0 {
            extra.push_str(&format!(", {} sparse cooling tile(s)", sparse_stats.cooling_drained_tiles));
        }
        if sparse_stats.lock_missed {
            extra.push_str(", sparse lock busy");
        }
        let cause_label = match oom_caller {
            Some(c) if cause == ReclaimCause::Oom => format!("{}/{}", cause.label(), c.label()),
            _ => cause.label().to_string(),
        };
        crate::xlog_info!(
            "D3D12.X: VRAM pressure reclaim [{cause_label}/{}]: {} pooled reserved resource(s), {} pool heap(s) sealed ({} rolled back), {} idle arena(s) sealed ({} rolled back), {} MiB sparse pool(s), {} MiB upload/staging/two-pass/split-scratch{extra}",
            scope.label(),
            reserved_drained,
            pool_heaps_sealed,
            pool_heaps_rolled_back,
            arenas_sealed,
            arenas_rolled_back,
            sparse_freed >> 20,
            transient_freed >> 20
        );
    }
    // Invalidate `local_budget`'s 100 ms DXGI cache so immediate post-reclaim retries observe the
    // freed video-memory headroom rather than the stale pre-reclaim reading.
    local_budget::invalidate_cache();
    let local_freed_bytes = sealed_bytes
        .saturating_add(view_at_bytes)
        .saturating_add(mip_trim_bytes)
        .saturating_add(sparse_freed as u64)
        .saturating_add(two_pass_freed)
        .saturating_add(split_scratch_freed);
    let staging_trimmed_bytes = upload_in_flight_freed
        .saturating_add(upload_free_freed)
        .saturating_add(staging_freed)
        .saturating_add(sparse_rb_freed);
    let elapsed_ns = started_at.elapsed().as_nanos().min(u64::MAX as u128) as u64;
    record_reclaim_cause_stats(cause, elapsed_ns, local_freed_bytes, staging_trimmed_bytes);
    if let Some(c) = oom_caller {
        record_oom_caller_pass(c, elapsed_ns);
    }
    local_freed_bytes
}

/// Pure predicate deciding whether `before_execute` may record `synced_work_gen = gen_snap`
/// for the `before_execute_for_upload` fast path: requires zero pending `mapped_dirty` retries,
/// zero pending `held_unmaps` awaiting fence completion, and no undrained physical remaps.
#[inline]
pub(super) fn can_mark_submit_synced(
    mapped_dirty_empty: bool,
    held_unmaps_empty: bool,
    alias_enabled: bool,
    remap_seq: u64,
    last_remap_seq: u64,
) -> bool {
    mapped_dirty_empty && held_unmaps_empty && (!alias_enabled || remap_seq == last_remap_seq)
}

/// Fast path for internal texture-upload submissions (`title_textures::submit_on`): skips taking
/// `wait_gate.serial` and `PAGES.lock()` when `queue` has already synchronized with the current
/// `SUBMIT_WORK_GEN` (no new `Pages` creation, tile mapping/unmapping, queued `HeldUnmap`,
/// `mapped_dirty` insertion, or physical remap since `queue`'s last clean [`before_execute`]).
/// Returns `true` iff `queue` is provably ordered behind all live page mappings on its device.
pub(in crate::hle::d3d12x) unsafe fn before_execute_for_upload(queue: &ID3D12CommandQueue) -> bool {
    if !super::super::small_tex::wait_zero_copies(queue) {
        return false;
    }
    let queue_key = queue.as_raw() as usize;
    let cur_gen = current_submit_work_gen();
    if cur_gen != 0
        && !super::super::real::has_vram_wait_failed(queue_key)
        && is_queue_synced_fast(queue_key, cur_gen)
    {
        return true;
    }
    before_execute(queue)
}

/// Before GPU work on `queue`: have it wait for every tile mapping made so far on its device,
/// release any previously retired heaps whose GPU fences have completed, and periodically (once
/// per second per device) retire completely empty 64 MiB VRAM pool heaps and idle arenas behind
/// per-queue GPU fence signals across all live queues on the device.
///
/// Returns `true` iff `queue` is provably ordered behind all live page mappings on its device;
/// returns `false` (and records failure for `real.rs`'s final submission-turn gate) when the
/// device remains `compaction_sync_unordered` or `native_queue_wait` fails.
pub(in crate::hle::d3d12x) unsafe fn before_execute(queue: &ID3D12CommandQueue) -> bool {
    if !super::super::small_tex::wait_zero_copies(queue) {
        return false;
    }
    super::super::real::register_vram_submit_verifier(verify_pages_ordered_for_submit_raw);
    let queue_key = queue.as_raw() as usize;
    let cur_gen = current_submit_work_gen();
    let hard = local_budget::hard_reclaim_active() || local_budget::local_pressure_active();
    let over_local =
        local_budget::local_over_budget_active() || local_budget::local_pressure_active();
    let dmem = super::super::governor::level();
    let slack_hint = BEFORE_EXECUTE_SLACK_HINT.load(std::sync::atomic::Ordering::Relaxed);
    let maint_interval_ms = before_execute_maint_interval_ms(
        hard || dmem >= super::super::governor::Level::Hard,
        over_local || dmem >= super::super::governor::Level::Soft,
        slack_hint,
    );
    let now_ms = before_execute_clock_ms();
    let last_maint = LAST_BEFORE_EXECUTE_MAINT_MS.load(std::sync::atomic::Ordering::Relaxed);
    let maint_due = last_maint == 0 || now_ms.saturating_sub(last_maint) >= maint_interval_ms;
    let held_unmaps = HELD_UNMAPS_COUNT.load(std::sync::atomic::Ordering::Acquire);
    let retiring_batches = RETIRING_BATCHES.load(std::sync::atomic::Ordering::Acquire);
    let wait_failed = super::super::real::has_vram_wait_failed(queue_key);
    let fast_eligible = can_fast_path_before_execute(
        cur_gen,
        true,
        wait_failed,
        held_unmaps,
        retiring_batches,
        maint_due,
    );
    if fast_eligible && is_queue_synced_fast(queue_key, cur_gen) {
        // Advance the compaction submission handoff epoch so any concurrent compaction pre-copy
        // drain snapshot still aborts fail-closed even when a caller invokes `before_execute`
        // outside `GuardedTitleSubmission`.
        let _ = super::super::real::VRAM_COMPACTION_HANDOFF_GATE.note_before_execute();
        if before_execute_timing_active() {
            record_before_execute_timing(BeforeExecuteTiming {
                calls: 1,
                device_cache_hits: 1,
                ..Default::default()
            });
        }
        return true;
    }

    let measure = before_execute_timing_active();
    let mut measured = BeforeExecuteTiming { calls: measure as usize, ..Default::default() };
    let gate_started = measure.then(std::time::Instant::now);
    let wait_gate_epoch = WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire);
    let wait_gate = wait_gates().lock().unwrap().entry(queue_key).or_default().clone();
    if WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire) == wait_gate_epoch {
        TL_WAIT_GATE.with(|c| c.borrow_mut().insert(wait_gate_epoch, queue_key, &wait_gate));
    }
    let _queue_serial = wait_gate.serial.lock().unwrap();
    if let Some(started) = gate_started {
        measured.gate_wait = started.elapsed();
    }
    if measure {
        let cached = wait_gate.device.get().is_some();
        measured.device_cache_hits = cached as usize;
        measured.device_queries = (!cached) as usize;
    }
    let device_started = measure.then(std::time::Instant::now);
    let dev = wait_gate.cached_or_try_device(|| {
        let mut dev: Option<ID3D12Device> = None;
        queue.GetDevice(&mut dev).ok()?;
        dev
    });
    let Some(dev) = dev else {
        super::super::real::note_vram_wait_failed(queue_key);
        wait_gate.mark_synced(0);
        if let Some(started) = device_started {
            measured.device = started.elapsed();
        }
        if measure {
            record_before_execute_timing(measured);
        }
        return false;
    };
    if let Some(started) = device_started {
        measured.device = started.elapsed();
    }
    let dev_key = dev.as_raw() as usize;
    let now = std::time::Instant::now();
    let poll_started = measure.then(std::time::Instant::now);
    let unmap_completions = held_unmap_completions(dev_key);
    if let Some(started) = poll_started {
        measured.unmap_poll = started.elapsed();
    }
    let mut policy = periodic_reclaim_policy_for(
        hard || dmem >= super::super::governor::Level::Hard,
        over_local || dmem >= super::super::governor::Level::Soft,
        keep_spare_pools(),
    );
    let mut slack_async_reclaim_bytes = 0u64;
    let mut saw_slack_excess = false;
    let mut synced_gen = 0u64;
    let mut sync_unordered = false;
    let mut do_reclaim = false;
    let mut completed_unmaps = Vec::new();
    let mut wait: Option<(ID3D12Fence, u64, Option<u64>)> = None;
    let state_started = measure.then(std::time::Instant::now);
    let cur_reclaim_epoch = local_budget::reclaim_open_epoch();
    let over_ceiling_now = local_budget::local_over_budget_active() || local_budget::hard_reclaim_active();
    let mut alias_scan: Option<(RemapDelta, Vec<(usize, ID3D12Resource)>, Vec<usize>)> = None;
    let mut retry_dirty = false;
    {
        let mut g = lock_pages();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            let gen_snap = current_submit_work_gen();
            let has_remaps = current_remap_seq() != pages.last_remap_seq;
            if should_reset_mapped_dirty_retry_epoch(
                !pages.mapped_dirty.is_empty(),
                pages.mapped_dirty_retry_epoch,
                pages.mapped_dirty_retry_at,
                pages.mapped_dirty_retry_was_over_ceiling,
                cur_reclaim_epoch,
                now,
                over_ceiling_now,
            ) {
                pages.clear_mapped_dirty_retry_pause();
            }
            retry_dirty = should_retry_mapped_dirty(
                !pages.mapped_dirty.is_empty(),
                pages.mapped_dirty_retry_epoch,
                cur_reclaim_epoch,
            );
            if alias_invalidate_enabled() && (has_remaps || retry_dirty) {
                alias_scan = Some(pages.collect_remap_candidates(retry_dirty));
            }
            if alias_scan.as_ref().is_none_or(|(_, u, a)| u.is_empty() && a.is_empty()) {
                if let Some((delta, _, _)) = alias_scan.take() {
                    pages.last_remap_seq = pages.last_remap_seq.max(delta.seq(pages.last_remap_seq));
                    if retry_dirty && !pages.mapped_dirty.is_empty() {
                        pages.pause_mapped_dirty_retries(cur_reclaim_epoch, now, over_ceiling_now);
                    }
                }
                completed_unmaps = pages.release_held_unmaps(now, |fence| {
                    observed_completion(&unmap_completions, fence, |known, current| known.as_raw() == current.as_raw())
                });
                if pages.pool.is_compaction_sync_unordered() {
                    sync_unordered = true;
                } else {
                    let value = pages.value;
                    if let Some(previous) = reserve_page_wait_with_prev(&mut pages.waited, queue_key, value) {
                        wait = Some((pages.fence.clone(), value, previous));
                    }
                }
                let slack_excess = pages.target_slack_excess_bytes();
                saw_slack_excess = slack_excess > 0;
                if slack_excess > 0 {
                    policy = periodic_reclaim_policy_with_slack(
                        hard || dmem >= super::super::governor::Level::Hard,
                        over_local || dmem >= super::super::governor::Level::Soft,
                        true,
                        keep_spare_pools(),
                    );
                    if !pages.pool.cooling.is_empty()
                        && (local_budget::local_pressure_active()
                            || local_budget::local_over_budget_active()
                            || local_budget::hard_reclaim_active())
                    {
                        slack_async_reclaim_bytes = slack_excess as u64;
                    }
                }
                if now.duration_since(pages.last_reclaim) >= policy.interval {
                    pages.last_reclaim = now;
                    do_reclaim = true;
                }
                if !sync_unordered
                    && can_mark_submit_synced(
                        pages.mapped_dirty.is_empty(),
                        pages.held_unmaps.is_empty(),
                        alias_invalidate_enabled(),
                        current_remap_seq(),
                        pages.last_remap_seq,
                    )
                {
                    synced_gen = gen_snap;
                }
            }
        } else {
            synced_gen = current_submit_work_gen();
        }
    }
    if let Some((delta, mut leased, adopted_keys)) = alias_scan {
        let had_remaps = !matches!(delta, RemapDelta::None);
        leased.extend(lease_adopted_page_targets(&adopted_keys));
        let mut placement_updates = Vec::new();
        let mut reupload_notices = Vec::new();
        let mut pending_prio = Vec::new();
        let mut eager_lazy = Vec::new();
        {
            let mut g = lock_pages();
            if let Some(Some(pages)) = g.get_mut(&dev_key) {
                let mut saw_budget_refusal = false;
                for (key, res) in &leased {
                    if saw_budget_refusal && !had_remaps {
                        // Pure dirty-retry pass already hit local VRAM budget: pause remaining
                        // retries until `reclaim_open_epoch` advances instead of hammering
                        // `local_budget::reserve` on every remaining dirty target.
                        break;
                    }
                    let rebind = pages.rebind_target_phys(dev, res, *key, now, !saw_budget_refusal);
                    if rebind.refused_budget {
                        saw_budget_refusal = true;
                    }
                    if let Some(note) = rebind.rebound {
                        if let Some(kind) = note.reupload {
                            reupload_notices.push((note.placement_key, kind));
                        }
                        placement_updates.push((note.placement_key, note.ranges));
                    }
                    if let Some(t) = pages.targets.get(key) {
                        if t.mapped && t.levels.is_some() {
                            let meta = pages.target_meta(*key, t.va);
                            if aliases_gpu_pages_for(meta.raw_va, t.va, t.console_bytes, &pages.pages, &pages.gpu_pages) {
                                eager_lazy.push(res.clone());
                            }
                        }
                    }
                }
                if pages.mapped_dirty.is_empty() {
                    pages.clear_mapped_dirty_retry_pause();
                } else if saw_budget_refusal || retry_dirty {
                    let over_ceiling_after = local_budget::local_over_budget_active()
                        || local_budget::hard_reclaim_active();
                    pages.pause_mapped_dirty_retries(cur_reclaim_epoch, now, over_ceiling_after);
                }
                pages.last_remap_seq = pages.last_remap_seq.max(delta.seq(pages.last_remap_seq));
                completed_unmaps = pages.release_held_unmaps(now, |fence| {
                    observed_completion(&unmap_completions, fence, |known, current| known.as_raw() == current.as_raw())
                });
                if pages.pool.is_compaction_sync_unordered() {
                    sync_unordered = true;
                } else {
                    let value = pages.value;
                    if let Some(previous) = reserve_page_wait_with_prev(&mut pages.waited, queue_key, value) {
                        wait = Some((pages.fence.clone(), value, previous));
                    }
                }
                let slack_excess = pages.target_slack_excess_bytes();
                saw_slack_excess = slack_excess > 0;
                if slack_excess > 0 {
                    policy = periodic_reclaim_policy_with_slack(
                        hard || dmem >= super::super::governor::Level::Hard,
                        over_local || dmem >= super::super::governor::Level::Soft,
                        true,
                        keep_spare_pools(),
                    );
                    if !pages.pool.cooling.is_empty()
                        && (local_budget::local_pressure_active()
                            || local_budget::local_over_budget_active()
                            || local_budget::hard_reclaim_active())
                    {
                        slack_async_reclaim_bytes = slack_excess as u64;
                    }
                }
                if now.duration_since(pages.last_reclaim) >= policy.interval {
                    pages.last_reclaim = now;
                    do_reclaim = true;
                }
                if !sync_unordered && eager_lazy.is_empty() {
                    let gen_snap = current_submit_work_gen();
                    if can_mark_submit_synced(
                        pages.mapped_dirty.is_empty(),
                        pages.held_unmaps.is_empty(),
                        alias_invalidate_enabled(),
                        current_remap_seq(),
                        pages.last_remap_seq,
                    ) {
                        synced_gen = gen_snap;
                    }
                }
                pending_prio = pages.take_pending_priorities();
            }
        }
        if !eager_lazy.is_empty() {
            for res in eager_lazy {
                map_levels(&res, None);
            }
            let mut g = lock_pages();
            if let Some(Some(pages)) = g.get_mut(&dev_key) {
                if pages.pool.is_compaction_sync_unordered() {
                    sync_unordered = true;
                    if let Some((ref fence, val, prev)) = wait.take() {
                        if pages.fence.as_raw() == fence.as_raw() {
                            rollback_page_wait(&mut pages.waited, queue_key, val, prev);
                        }
                    }
                } else {
                    sync_unordered = false;
                    let value = pages.value;
                    if let Some(next_prev) = reserve_page_wait_with_prev(&mut pages.waited, queue_key, value) {
                        let orig_prev = match &wait {
                            Some((f, _, prev)) if f.as_raw() == pages.fence.as_raw() => *prev,
                            _ => next_prev,
                        };
                        wait = Some((pages.fence.clone(), value, orig_prev));
                    }
                    let gen_snap = current_submit_work_gen();
                    if can_mark_submit_synced(
                        pages.mapped_dirty.is_empty(),
                        pages.held_unmaps.is_empty(),
                        alias_invalidate_enabled(),
                        current_remap_seq(),
                        pages.last_remap_seq,
                    ) {
                        synced_gen = gen_snap;
                    }
                }
            }
        }
        drop(leased);
        if !pending_prio.is_empty() {
            super::super::residency_priority::apply_heaps(dev, &pending_prio);
        }
        for (placement_key, ranges) in placement_updates {
            super::super::placements::update_physical_ranges(placement_key, ranges);
        }
        if !reupload_notices.is_empty() {
            super::super::title_textures::note_vram_tiles_rebound(&reupload_notices);
        }
    }
    if let Some(started) = state_started {
        measured.state = started.elapsed();
        measured.mapping_waits = wait.is_some() as usize;
        measured.reclaim_passes = do_reclaim as usize;
    }
    let queue_wait_started = measure.then(std::time::Instant::now);
    let mut wait_ok = !sync_unordered;
    if let Some((fence, value, previous)) = wait {
        if sync_unordered {
            wait_ok = false;
        } else {
            wait_ok = super::super::real::native_queue_wait(queue, &fence, value).is_ok();
            if wait_ok {
                super::super::list_x::note_internal_wait(queue_key, "texture page mappings", &fence, value);
            } else {
                let mut g = lock_pages();
                if let Some(Some(pages)) = g.get_mut(&dev_key) {
                    if pages.fence.as_raw() == fence.as_raw() {
                        rollback_page_wait(&mut pages.waited, queue_key, value, previous);
                    }
                }
            }
        }
    }
    if wait_ok {
        super::super::real::clear_vram_wait_failed(queue_key);
        wait_gate.mark_synced(synced_gen);
    } else {
        super::super::real::note_vram_wait_failed(queue_key);
        wait_gate.mark_synced(0);
    }
    if let Some(started) = queue_wait_started {
        measured.queue_wait = started.elapsed();
    }
    let retirement_started = measure.then(std::time::Instant::now);
    let retire = do_reclaim || RETIRING_BATCHES.load(std::sync::atomic::Ordering::Acquire) > 0;
    if retire {
        let mut detached_bytes = 0u64;
        let (sealed_ok, _, _) = detach_and_retire(
            dev,
            dev_key,
            Some(queue),
            do_reclaim,
            || {
                let (pools, mark) = {
                    let mut g = lock_pages();
                    if let Some(Some(pages)) = g.get_mut(&dev_key) {
                        let pools = pages.sweep_and_reclaim_with_policy(now, policy.idle_age, policy.keep_spare);
                        let mark = (!pools.is_empty()).then(|| (pages.fence.clone(), pages.value));
                        (pools, mark)
                    } else {
                        (Vec::new(), None)
                    }
                };
                let arenas = ARENAS.lock().unwrap().sweep_dropped_arenas_with_idle_for(dev_key, now, policy.idle_age);
                let small_tex = super::super::small_tex::reclaim_empty_heaps(dev_key, policy.keep_spare);
                detached_bytes = pools
                    .iter()
                    .fold(0u64, |acc, p| acc.saturating_add(p.bytes))
                    .saturating_add(arenas.iter().fold(0u64, |acc, a| acc.saturating_add(a.size as u64)))
                    .saturating_add(small_tex.iter().fold(0u64, |acc, s| acc.saturating_add(s.bytes)));
                (RetireCandidates { pools, arenas, small_tex }, mark)
            },
            None,
        );
        if hard && sealed_ok && detached_bytes > 0 {
            local_budget::record_hard_reclaim(true, detached_bytes, 0, 0, 0, 0);
        }
    }
    drop(completed_unmaps);
    if slack_async_reclaim_bytes > 0 {
        local_budget::request_async_reclaim(dev, slack_async_reclaim_bytes, false);
    }
    super::super::console_heap::sweep_retained_in_flight_fences();
    BEFORE_EXECUTE_SLACK_HINT.store(saw_slack_excess, std::sync::atomic::Ordering::Relaxed);
    if wait_ok {
        LAST_BEFORE_EXECUTE_MAINT_MS.store(before_execute_clock_ms(), std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(started) = retirement_started {
        measured.retirement = started.elapsed();
        measured.retirement_passes = retire as usize;
    }
    if measure {
        record_before_execute_timing(measured);
    }
    wait_ok
}

#[cfg(test)]
mod reclaim_policy_tests {
    #![cfg(feature = "t-d3d12x-vram")]
    use super::*;

    #[test]
    fn local_only_reclaim_uses_bounded_non_stalling_waits_while_oom_keeps_full_waits() {
        let local_scope = ReclaimScope { local: true, non_local: false, host_ram: false };
        let scopes = [
            local_scope,
            ReclaimScope::ALL,
            ReclaimScope { local: true, non_local: true, host_ram: false },
            ReclaimScope { local: true, non_local: false, host_ram: true },
        ];

        // `ReclaimCause::SoftBudget` (render thread) MUST stay strictly bounded <= 16 ms across
        // ALL scopes (including `host_ram == true` and `ALL`), never escalating to OOM waits.
        for scope in scopes {
            let soft = reclaim_wait_budgets_for_cause(scope, ReclaimCause::SoftBudget);
            assert_eq!(soft, reclaim_wait_budgets(scope));
            assert_eq!(soft.reclaim_views, std::time::Duration::from_millis(2));
            assert_eq!(soft.reclaim_views_max_wall, std::time::Duration::from_millis(2));
            assert_eq!(soft.mip_trim_queue_wait, std::time::Duration::from_millis(3));
            assert_eq!(soft.pre_late_release, std::time::Duration::ZERO);
            assert_eq!(soft.held_unmaps, std::time::Duration::from_millis(2));
            assert_eq!(soft.pages_fence, std::time::Duration::from_millis(3));
            assert_eq!(soft.queues_idle, std::time::Duration::from_millis(4));
            assert_eq!(soft.retire_wait, None);
            assert_eq!(soft.post_late_release, std::time::Duration::ZERO);
            assert_eq!(soft.total_cap, Some(std::time::Duration::from_millis(16)));
            assert!(soft.view_at_batch < crate::hle::d3d12x::real::VIEW_AT_HARD_SWEEP_BATCH);
            let total_soft_wait = soft.reclaim_views_max_wall
                + soft.mip_trim_queue_wait
                + soft.pre_late_release
                + soft.held_unmaps
                + soft.pages_fence
                + soft.queues_idle
                + soft.post_late_release;
            assert!(total_soft_wait <= soft.total_cap.unwrap());
        }

        // Background `Worker` / `OsTrim` passes stay bounded to 80 ms across all scopes.
        for cause in [ReclaimCause::Worker, ReclaimCause::OsTrim] {
            for scope in scopes {
                let bg = reclaim_wait_budgets_for_cause(scope, cause);
                assert_eq!(bg.total_cap, Some(std::time::Duration::from_millis(80)));
                assert_eq!(bg.queues_idle, std::time::Duration::from_millis(45));
                assert_eq!(bg.retire_wait, None);
                assert_eq!(bg.pre_late_release, std::time::Duration::ZERO);
                assert_eq!(bg.post_late_release, std::time::Duration::ZERO);
                let total_bg_wait = bg.reclaim_views_max_wall
                    + bg.mip_trim_queue_wait
                    + bg.pre_late_release
                    + bg.held_unmaps
                    + bg.pages_fence
                    + bg.queues_idle
                    + bg.post_late_release;
                assert!(total_bg_wait <= bg.total_cap.unwrap());
            }
        }

        // ONLY `ReclaimCause::Oom` keeps unbounded full blocking waits (`total_cap: None`).
        for scope in scopes {
            let full = reclaim_wait_budgets_for_cause(scope, ReclaimCause::Oom);
            assert_eq!(full.reclaim_views, std::time::Duration::from_millis(100));
            assert_eq!(full.reclaim_views_max_wall, std::time::Duration::from_millis(400));
            assert_eq!(full.total_cap, None);
            assert_eq!(full.pre_late_release, std::time::Duration::from_millis(200));
            assert_eq!(full.queues_idle, std::time::Duration::from_millis(150));
            assert_eq!(full.retire_wait, Some(std::time::Duration::from_millis(200)));
            assert_eq!(full.post_late_release, std::time::Duration::from_millis(200));
            assert_eq!(full.view_at_batch, crate::hle::d3d12x::real::VIEW_AT_HARD_SWEEP_BATCH);
        }

        // `view_at` pressure idle floor stays >= 1000 ms to avoid ripping out live visible textures.
        assert!(VIEW_AT_PRESSURE_IDLE >= std::time::Duration::from_millis(1000));
    }

    #[test]
    fn reclaim_by_cause_status_line_formats_active_causes_and_skips_zero_call_causes() {
        let empty = [ReclaimCauseStats::default(); 4];
        assert_eq!(format_reclaim_by_cause_line(&empty), None);

        const MIB: u64 = 1 << 20;
        let mut snap = [ReclaimCauseStats::default(); 4];
        snap[ReclaimCause::SoftBudget as usize] = ReclaimCauseStats {
            calls: 3,
            total_ns: 24_500_000,
            max_ns: 12_200_000,
            local_freed_bytes: 64 * MIB,
            staging_trimmed_bytes: 0,
        };
        snap[ReclaimCause::Worker as usize] = ReclaimCauseStats {
            calls: 2,
            total_ns: 95_000_000,
            max_ns: 55_000_000,
            local_freed_bytes: 128 * MIB,
            staging_trimmed_bytes: 32 * MIB,
        };
        let line = format_reclaim_by_cause_line(&snap).expect("non-empty causes must format");
        assert!(line.starts_with("reclaim_by_cause: "), "{line}");
        assert!(
            line.contains("soft-budget(calls=3, total=24.5ms, max=12.2ms, local=64MB, staging=0MB)"),
            "{line}"
        );
        assert!(
            line.contains("worker(calls=2, total=95.0ms, max=55.0ms, local=128MB, staging=32MB)"),
            "{line}"
        );
        assert!(!line.contains("oom("), "zero-call causes must be omitted: {line}");
        assert!(!line.contains("os-trim("), "zero-call causes must be omitted: {line}");
    }

    #[test]
    fn bounded_step_wait_enforces_shared_local_only_deadline_cap() {
        let t0 = std::time::Instant::now();
        let cap = std::time::Duration::from_millis(45);
        let dl = Some(t0 + cap);
        let step = std::time::Duration::from_millis(15);

        // No shared cap (OOM / non-local scope): step wait is untouched.
        assert_eq!(bounded_step_wait(step, None, t0 + std::time::Duration::from_secs(10)), step);
        // Plenty of budget remaining (40 ms left): returns full 15 ms step.
        assert_eq!(bounded_step_wait(step, dl, t0 + std::time::Duration::from_millis(5)), step);
        // Near deadline (8 ms left): trims step down to 8 ms.
        assert_eq!(
            bounded_step_wait(step, dl, t0 + std::time::Duration::from_millis(37)),
            std::time::Duration::from_millis(8)
        );
        // Past deadline: clamps to zero so no subsequent step can stall.
        assert_eq!(
            bounded_step_wait(step, dl, t0 + std::time::Duration::from_millis(50)),
            std::time::Duration::ZERO
        );
    }

    #[test]
    fn periodic_reclaim_policy_triggers_proactively_over_local_budget_before_os_budget() {
        let normal = periodic_reclaim_policy_for(false, false, 2);
        assert_eq!(normal.interval, std::time::Duration::from_secs(1));
        assert_eq!(normal.idle_age, IDLE);
        assert_eq!(normal.keep_spare, 2);

        // Over `UCL_LOCAL_BUDGET` (e.g. 5034 MB) before crossing OS `local.Budget` (5226 MB):
        // drop spare empty pool heaps immediately (`keep_spare = 0`) and gently expire idle pages.
        let over_local = periodic_reclaim_policy_for(false, true, 2);
        assert_eq!(over_local.interval, SOFT_OVER_BUDGET_IDLE);
        assert_eq!(over_local.idle_age, SOFT_OVER_BUDGET_IDLE);
        assert_eq!(over_local.keep_spare, 0);

        // Hard over-budget (`local > os_budget` or total near OS wall) takes precedence with 250 ms.
        let hard = periodic_reclaim_policy_for(true, true, 2);
        assert_eq!(hard.interval, HARD_IDLE);
        assert_eq!(hard.idle_age, HARD_IDLE);
        assert_eq!(hard.keep_spare, 0);
    }

    #[test]
    fn local_only_view_at_fallback_triggers_on_shortfall_and_respects_deadline() {
        const MB: u64 = 1 << 20;
        let local_scope = ReclaimScope { local: true, non_local: false, host_ram: false };
        let t0 = std::time::Instant::now();
        let dl = Some(t0 + std::time::Duration::from_millis(45));

        // Guaranteed headroom inside the cap for Step 5b view_at sweep even if all prior
        // fence waits time out during a slow frame: >= 2 ms for render-thread SoftBudget (16 ms
        // cap) and >= 5 ms for background Worker/OsTrim (80 ms cap).
        let soft_budgets = reclaim_wait_budgets_for_cause(local_scope, ReclaimCause::SoftBudget);
        let soft_prior = soft_budgets.reclaim_views_max_wall
            + soft_budgets.mip_trim_queue_wait
            + soft_budgets.pre_late_release
            + soft_budgets.held_unmaps
            + soft_budgets.pages_fence
            + soft_budgets.queues_idle
            + soft_budgets.post_late_release;
        assert!(
            soft_budgets.total_cap.unwrap().saturating_sub(soft_prior) >= std::time::Duration::from_millis(2),
            "SoftBudget wait budgets must leave >= 2 ms inside 16 ms cap for bounded view_at sweep (prior={soft_prior:?})"
        );
        let worker_budgets = reclaim_wait_budgets_for_cause(local_scope, ReclaimCause::Worker);
        let worker_prior = worker_budgets.reclaim_views_max_wall
            + worker_budgets.mip_trim_queue_wait
            + worker_budgets.pre_late_release
            + worker_budgets.held_unmaps
            + worker_budgets.pages_fence
            + worker_budgets.queues_idle
            + worker_budgets.post_late_release;
        assert!(
            worker_budgets.total_cap.unwrap().saturating_sub(worker_prior) >= std::time::Duration::from_millis(5),
            "Worker wait budgets must leave >= 5 ms inside 80 ms cap for bounded view_at sweep (prior={worker_prior:?})"
        );

        // Over local budget with pool/arena sealing freeing 0 MB (or < need) -> invoke view_at fallback.
        assert!(should_run_local_only_view_at_fallback(
            local_scope,
            true,
            true,
            0,
            186 * MB,
            dl,
            t0 + std::time::Duration::from_millis(36),
        ));
        assert!(should_run_local_only_view_at_fallback(
            local_scope,
            true,
            true,
            64 * MB,
            186 * MB,
            dl,
            t0 + std::time::Duration::from_millis(36),
        ));
        // Even before LOCAL_OVER_BUDGET flips, an explicit refusal need > sealed_bytes triggers fallback.
        assert!(should_run_local_only_view_at_fallback(
            local_scope,
            true,
            false,
            0,
            64 * MB,
            dl,
            t0 + std::time::Duration::from_millis(10),
        ));

        // Pool/arena sealing already covered `need` -> skip view_at eviction.
        assert!(!should_run_local_only_view_at_fallback(
            local_scope,
            true,
            true,
            186 * MB,
            186 * MB,
            dl,
            t0 + std::time::Duration::from_millis(10),
        ));

        // Under budget with zero need -> never evict view_at.
        assert!(!should_run_local_only_view_at_fallback(
            local_scope,
            true,
            false,
            0,
            0,
            dl,
            t0 + std::time::Duration::from_millis(10),
        ));

        // Shared 45 ms deadline exhausted -> skip view_at to avoid stalling.
        assert!(!should_run_local_only_view_at_fallback(
            local_scope,
            true,
            true,
            0,
            186 * MB,
            dl,
            t0 + std::time::Duration::from_millis(45),
        ));

        // Hard reclaim disabled or non-local OOM scope (already handled upfront in Step 0b) -> false.
        assert!(!should_run_local_only_view_at_fallback(
            local_scope,
            false,
            true,
            0,
            186 * MB,
            dl,
            t0 + std::time::Duration::from_millis(10),
        ));
        assert!(!should_run_local_only_view_at_fallback(
            ReclaimScope::ALL,
            true,
            true,
            0,
            186 * MB,
            None,
            t0,
        ));

        // Need calculation matches observed local-over-budget refusal (`5220 + 64 - 5034 = 250 MB`).
        let sample = local_budget::MemorySample {
            local_usage: 5220 * MB,
            local_os_budget: 5226 * MB,
            non_local_usage: 1024 * MB,
            non_local_os_budget: 7800 * MB,
        };
        let cfg = local_budget::BudgetConfig::local_only(5034 * MB);
        let need = local_budget::local_reclaim_need_bytes(
            sample,
            0,
            64 * MB,
            cfg,
            local_budget::RefusalReason::Local {
                local_usage: 5220 * MB,
                local_budget: 5034 * MB,
            },
        );
        assert_eq!(need, 250 * MB);
    }

    #[test]
    fn target_slack_cap_defaults_and_tightens_periodic_reclaim_policy() {
        const GIB: u64 = 1 << 30;
        const MIB: usize = 1 << 20;

        // Tight native Windows VRAM (<= 6 GiB) defaults to 128 MiB cap.
        assert_eq!(parse_target_slack_cap_bytes(None, false, Some(5226 << 20)), 128 * MIB);
        assert_eq!(parse_target_slack_cap_bytes(None, false, Some(6 * GIB)), 128 * MIB);
        // Large VRAM (> 6 GiB), unknown budget, or Wine/PS5 defaults to unbounded (0).
        assert_eq!(parse_target_slack_cap_bytes(None, false, Some(8 * GIB)), 0);
        assert_eq!(parse_target_slack_cap_bytes(None, false, None), 0);
        assert_eq!(parse_target_slack_cap_bytes(None, true, Some(5226 << 20)), 0);
        // Explicit env overrides work everywhere.
        assert_eq!(parse_target_slack_cap_bytes(Some("0"), false, Some(5226 << 20)), 0);
        assert_eq!(parse_target_slack_cap_bytes(Some("off"), false, Some(5226 << 20)), 0);
        assert_eq!(parse_target_slack_cap_bytes(Some("96"), true, Some(16 * GIB)), 96 * MIB);

        // When target slack exceeds the cap, periodic reclaim tightens to HARD_IDLE (250 ms)
        // and drops all spare empty heaps (`keep_spare = 0`) even before hard pressure hits.
        let normal = periodic_reclaim_policy_with_slack(false, false, false, 2);
        assert_eq!(normal.interval, std::time::Duration::from_secs(1));
        assert_eq!(normal.idle_age, IDLE);
        assert_eq!(normal.keep_spare, 2);

        let over_slack = periodic_reclaim_policy_with_slack(false, false, true, 2);
        assert_eq!(over_slack.interval, HARD_IDLE);
        assert_eq!(over_slack.idle_age, HARD_IDLE);
        assert_eq!(over_slack.keep_spare, 0);
    }

    #[test]
    fn soft_reclaim_step_timing_telemetry_records_buckets_and_max() {
        let (before, _) = reclaim_soft_steps_snapshot();
        record_soft_reclaim_step_us(SoftReclaimStep::ScopeQuery, 2_500);
        record_soft_reclaim_step_us(SoftReclaimStep::TitleTex, 4_200);
        record_soft_reclaim_step_us(SoftReclaimStep::PoolsArenas, 9_800);
        record_soft_reclaim_step_us(SoftReclaimStep::ViewAt, 1_100);
        record_soft_reclaim_step_us(SoftReclaimStep::SparseStep, 3_300);
        record_soft_reclaim_step_us(SoftReclaimStep::ComDrop, 6_400);

        let (after, _) = reclaim_soft_steps_snapshot();
        for (step, expected_us) in [
            (SoftReclaimStep::ScopeQuery, 2_500u64),
            (SoftReclaimStep::TitleTex, 4_200),
            (SoftReclaimStep::PoolsArenas, 9_800),
            (SoftReclaimStep::ViewAt, 1_100),
            (SoftReclaimStep::SparseStep, 3_300),
            (SoftReclaimStep::ComDrop, 6_400),
        ] {
            let idx = step as usize;
            assert!(after[idx].calls > before[idx].calls, "step {:?} call count must increment", step);
            assert!(
                after[idx].total_us >= before[idx].total_us + expected_us,
                "step {:?} total_us must accumulate",
                step
            );
            assert!(after[idx].max_us >= expected_us, "step {:?} max_us must record peak", step);
        }

        let mut synth = [SoftReclaimStepStats::default(); SoftReclaimStep::COUNT];
        synth[SoftReclaimStep::ScopeQuery as usize] = SoftReclaimStepStats { calls: 4, total_us: 10_000, max_us: 3_500 };
        synth[SoftReclaimStep::PoolsArenas as usize] = SoftReclaimStepStats { calls: 4, total_us: 48_000, max_us: 15_200 };
        synth[SoftReclaimStep::ComDrop as usize] = SoftReclaimStepStats { calls: 2, total_us: 14_000, max_us: 8_100 };
        let line = format_reclaim_soft_steps_line(&synth, 3).expect("non-empty soft steps line");
        assert!(line.starts_with("reclaim_soft_steps: "), "{line}");
        assert!(line.contains("scope_query(n=4, tot=10.0ms, max=3.5ms)"), "{line}");
        assert!(line.contains("pools_arenas(n=4, tot=48.0ms, max=15.2ms)"), "{line}");
        assert!(line.contains("com_drop(n=2, tot=14.0ms, max=8.1ms)"), "{line}");
        assert!(line.contains("handovers=3"), "{line}");
        assert!(!line.contains("view_at("), "zero-call steps omitted: {line}");
        assert!(format_reclaim_soft_steps_line(&[SoftReclaimStepStats::default(); SoftReclaimStep::COUNT], 0).is_none());
    }

    #[test]
    fn expired_soft_budget_deadline_skips_optional_steps_and_hands_over_to_async_worker() {
        let t0 = std::time::Instant::now();
        let dl = Some(t0 + std::time::Duration::from_millis(16));

        // Before deadline: SoftBudget runs optional steps inline.
        assert!(!soft_deadline_expired(ReclaimCause::SoftBudget, dl, t0 + std::time::Duration::from_millis(5)));
        // At/after 16 ms deadline: SoftBudget skips remaining optional steps and hands over.
        assert!(soft_deadline_expired(ReclaimCause::SoftBudget, dl, t0 + std::time::Duration::from_millis(16)));
        assert!(soft_deadline_expired(ReclaimCause::SoftBudget, dl, t0 + std::time::Duration::from_millis(25)));
        // OOM / Worker / OsTrim never trip the SoftBudget render-thread handover predicate.
        assert!(!soft_deadline_expired(ReclaimCause::Oom, None, t0 + std::time::Duration::from_secs(10)));
        assert!(!soft_deadline_expired(ReclaimCause::Worker, dl, t0 + std::time::Duration::from_millis(25)));
        assert!(!soft_deadline_expired(ReclaimCause::OsTrim, dl, t0 + std::time::Duration::from_millis(25)));

        // End-to-end call into `reclaim_under_pressure_scoped_with_cause_from` with an already-
        // expired `started_at` (20 ms in the past) on a real D3D12 device: must skip optional
        // steps (0 ms, never running Step 3 hook or blocking), increment `SOFT_RECLAIM_HANDOVERS`,
        // and wake the async worker (`reclaim_pending` / hook) while keeping fence invariants intact.
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut dev) }.is_err() {
            return;
        }
        let Some(dev) = dev else { return };
        let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _global = local_budget::test_global_lock();
        local_budget::reset_global_tracker_for_test();
        let worker_woken = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_woken_cb = std::sync::Arc::clone(&worker_woken);
        let _hook = local_budget::set_test_reclaim_hook(move |_, _, _| {
            worker_woken_cb.store(true, std::sync::atomic::Ordering::Release);
            Some(1024 << 20)
        });
        let _budget = local_budget::set_test_budget(
            Some(5000 << 20),
            Some(Box::new(|| Some(5100 << 20))),
        );
        let step3_ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let step3_cb = std::sync::Arc::clone(&step3_ran);
        let _step3_guard = install_test_before_reclaim_step3_hook(move || {
            step3_cb.store(true, std::sync::atomic::Ordering::Release);
        });

        let (_, handovers_before) = reclaim_soft_steps_snapshot();
        let finished_before = local_budget::test_reclaim_finished_count();
        let expired_start = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_millis(20))
            .unwrap();
        let local_scope = ReclaimScope { local: true, non_local: false, host_ram: false };
        let t_call = std::time::Instant::now();
        let freed = unsafe {
            reclaim_under_pressure_scoped_with_cause_from(
                &dev,
                dev.as_raw() as usize,
                local_scope,
                64 << 20,
                ReclaimCause::SoftBudget,
                expired_start,
            )
        };
        let call_took = t_call.elapsed();
        let (_, handovers_after) = reclaim_soft_steps_snapshot();
        assert_eq!(freed, 0, "already-expired SoftBudget must skip inline optional reclaim steps");
        assert!(!step3_ran.load(std::sync::atomic::Ordering::Acquire), "expired SoftBudget must skip Step 3 queue barrier");
        assert!(call_took < std::time::Duration::from_millis(16), "expired SoftBudget must return immediately (took {call_took:?})");
        assert_eq!(handovers_after, handovers_before + 1, "expired SoftBudget must record async worker handover");
        local_budget::wait_for_test_reclaim_finish(finished_before, std::time::Duration::from_secs(2));
        assert!(
            worker_woken.load(std::sync::atomic::Ordering::Acquire)
                || local_budget::test_reclaim_finished_count() > finished_before,
            "expired SoftBudget handover must wake async reclaim worker"
        );
        drop(_step3_guard);
        drop(_budget);
        drop(_hook);
        local_budget::reset_global_tracker_for_test();
    }

    #[test]
    fn before_execute_fast_path_guard_enforces_gen_unmaps_retiring_wait_fail_and_maint_cadence() {
        // Healthy vs pressure/slack maintenance cadences.
        assert_eq!(before_execute_maint_interval_ms(false, false, false), BEFORE_EXECUTE_MAINT_HEALTHY_MS);
        assert_eq!(before_execute_maint_interval_ms(true, false, false), BEFORE_EXECUTE_MAINT_PRESSURE_MS);
        assert_eq!(before_execute_maint_interval_ms(false, true, false), BEFORE_EXECUTE_MAINT_PRESSURE_MS);
        assert_eq!(before_execute_maint_interval_ms(false, false, true), BEFORE_EXECUTE_MAINT_PRESSURE_MS);

        // Fast-path requires ALL guards clean simultaneously.
        assert!(can_fast_path_before_execute(5, true, false, 0, 0, false));
        // Unordered compaction sync (`cur_gen == 0`) blocks fast path.
        assert!(!can_fast_path_before_execute(0, true, false, 0, 0, false));
        // Unsynced queue blocks fast path.
        assert!(!can_fast_path_before_execute(5, false, false, 0, 0, false));
        // Prior wait failure blocks fast path.
        assert!(!can_fast_path_before_execute(5, true, true, 0, 0, false));
        // Any pending `HeldUnmap` blocks fast path.
        assert!(!can_fast_path_before_execute(5, true, false, 1, 0, false));
        // Any pending `RETIRING_BATCHES` blocks fast path.
        assert!(!can_fast_path_before_execute(5, true, false, 0, 1, false));
        // Periodic maintenance due blocks fast path so reclaim & fence sweeps run on schedule.
        assert!(!can_fast_path_before_execute(5, true, false, 0, 0, true));

        // `remove_wait_gate` must bump `WAIT_GATES_EPOCH` so thread-local weak caches invalidate
        // immediately on queue address reuse.
        let gates = Mutex::new(HashMap::<usize, Arc<BeforeExecuteQueue<u32>>>::new());
        let gate = Arc::new(BeforeExecuteQueue::<u32>::default());
        gates.lock().unwrap().insert(0x4242, gate);
        let epoch_before = WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire);
        assert!(remove_wait_gate(&gates, 0x4242).is_some());
        assert!(WAIT_GATES_EPOCH.load(std::sync::atomic::Ordering::Acquire) > epoch_before);
    }

    #[test]
    fn two_pass_scratch_drain_includes_unified_memory_host_ram_passes() {
        assert!(!should_drain_two_pass_scratch(true, true, true, true));
        assert!(!should_drain_two_pass_scratch(true, false, false, true));
        assert!(!should_drain_two_pass_scratch(false, true, false, false));
        assert!(should_drain_two_pass_scratch(false, true, true, false));
        assert!(should_drain_two_pass_scratch(true, false, false, false));
        assert!(should_drain_two_pass_scratch(true, true, false, false));
    }
}

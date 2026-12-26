//! PendingWait, per-address Write64/Wait64 GPU fence bridge, and cycle breaking.
use super::*;

// ---------------------------------------------------------------------------------------
// per-address GPU fence bridge for monotonic 64-bit Write64BitValue* -> Wait64BitValueX
// ---------------------------------------------------------------------------------------

/// Recorded GPU-side memory wait from `Wait32BitValueX` (#71) or `Wait64BitValueX` (#72).
/// Evaluates `(mem_value & mask) <comparison> value` using `D3D12_COMPARISON_FUNC` (1..=8),
/// matching AMD PM4 `WAIT_REG_MEM` semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingWait {
    /// where the CPU has the value (`cpu_at`: the CPU view of an address in a GPU view)
    pub(super) va: u64,
    pub(super) width: u8, // 4 or 8
    pub(super) comparison: u32,
    pub(super) value: u64,
    pub(super) mask: u64,
    /// True if this list already recorded a `Write64BitValue*` before this wait (potential
    /// intra-list fork-join where hoisting a GPU wait before list submission could deadlock).
    pub(super) after_write64: bool,
}

pub(super) fn compare_u64(op: u32, lhs: u64, rhs: u64) -> Option<bool> {
    match op {
        1 => Some(false),        // D3D12_COMPARISON_FUNC_NEVER
        2 => Some(lhs < rhs),    // D3D12_COMPARISON_FUNC_LESS
        3 => Some(lhs == rhs),   // D3D12_COMPARISON_FUNC_EQUAL
        4 => Some(lhs <= rhs),   // D3D12_COMPARISON_FUNC_LESS_EQUAL
        5 => Some(lhs > rhs),    // D3D12_COMPARISON_FUNC_GREATER
        6 => Some(lhs != rhs),   // D3D12_COMPARISON_FUNC_NOT_EQUAL
        7 => Some(lhs >= rhs),   // D3D12_COMPARISON_FUNC_GREATER_EQUAL
        8 => Some(true),         // D3D12_COMPARISON_FUNC_ALWAYS
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PendingWaitObservation {
    Satisfied,
    Pending,
    Unreadable,
    Invalid,
}

/// Whether a CPU poll of `[va, va + width)` may depend on `sparse::settle_readbacks()`.
/// Unshadowed committed UMA memory is directly coherent with GPU writes; shadowed UMA and
/// sparse/mirrored ranges require settling GPU copy-backs.
#[inline]
pub(super) fn wait_needs_sparse_settle(va: u64, width: u8, uma: Option<&crate::gpu::uma::Uma>) -> bool {
    if !matches!(width, 4 | 8) {
        return true;
    }
    let addr = va as usize;
    !uma.is_some_and(|u| u.in_committed_window(addr, width as usize) && !u.shadowed() && !u.is_gpu_copy(addr))
}

impl PendingWait {
    pub(super) unsafe fn read_value(&self) -> Option<u64> {
        self.read_value_with_uma(crate::gpu::uma::get())
    }

    pub(super) unsafe fn read_value_with_uma(&self, uma: Option<&crate::gpu::uma::Uma>) -> Option<u64> {
        let width = self.width as usize;
        if !matches!(width, 4 | 8) {
            return None;
        }
        let va = self.va as usize;
        if uma.is_some_and(|uma| uma.in_committed_window(va, width)) {
            // The committed coherent UMA window cannot fault. Keep its hot polling path to one
            // acquire load; ReadProcessMemory is reserved for addresses whose lifetime is not
            // controlled by the runtime.
            return Some(match self.width {
                4 => (*(va as *const AtomicU32)).load(Ordering::Acquire) as u64,
                8 => (*(va as *const AtomicU64)).load(Ordering::Acquire),
                _ => unreachable!(),
            });
        }
        let mut bytes = [0u8; 8];
        if !crate::hle::dstorage::read_own(va, bytes.as_mut_ptr(), width) {
            return None;
        }
        // `ReadProcessMemory` performs the possibly-faulting snapshot in the kernel, so a page
        // decommitted concurrently returns failure instead of faulting this submission thread.
        // Keep the title's writes before every host read that follows a successful snapshot.
        std::sync::atomic::fence(Ordering::Acquire);
        match self.width {
            4 => Some(u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64),
            8 => Some(u64::from_ne_bytes(bytes)),
            _ => None,
        }
    }

    pub(super) unsafe fn observe(&self) -> PendingWaitObservation {
        if !matches!(self.width, 4 | 8) {
            return PendingWaitObservation::Invalid;
        }
        let Some(cur) = self.read_value() else {
            return PendingWaitObservation::Unreadable;
        };
        match compare_u64(self.comparison, cur & self.mask, self.value) {
            Some(true) => PendingWaitObservation::Satisfied,
            Some(false) => PendingWaitObservation::Pending,
            None => PendingWaitObservation::Invalid,
        }
    }

    pub(super) unsafe fn is_satisfied(&self) -> bool {
        self.observe() == PendingWaitObservation::Satisfied
    }

    pub(super) unsafe fn wait_until_satisfied(&self, timeout: Duration) -> bool {
        if self.is_satisfied() {
            return true;
        }
        let needs_settle = wait_needs_sparse_settle(self.va, self.width, crate::gpu::uma::get());
        for _ in 0..512 {
            std::hint::spin_loop();
            if self.is_satisfied() {
                return true;
            }
        }
        if needs_settle {
            // Land any already-finished GPU sparse copy-back before paying a timer sleep.
            super::super::sparse::settle_readbacks();
            if self.is_satisfied() {
                return true;
            }
        }
        let start = Instant::now();
        while start.elapsed() < timeout {
            let step = if start.elapsed() < Duration::from_millis(10) {
                Duration::from_micros(100)
            } else {
                Duration::from_millis(1)
            };
            std::thread::sleep(step);
            if needs_settle {
                // a value a list wrote into a sparse window reaches this memory with its copy back
                super::super::sparse::settle_readbacks();
            }
            if self.is_satisfied() {
                return true;
            }
        }
        self.is_satisfied()
    }
}

/// Active GPU `queue.Wait(&fence, val)` tracked for exact cycle detection and deadlock watchdog.
#[derive(Clone, Copy)]
pub(super) struct ArmedGpuWait {
    pub(super) val: u64,
    pub(super) waiting_queue: usize,
    pub(super) waiting_queue_ty: i32,
    /// Per-queue submission sequence number at which this `Wait` was issued on `waiting_queue`.
    pub(super) wait_seq: u64,
    /// Wall-clock instant when this `Wait` was first armed (never reset by `title_held()`).
    pub(super) first_armed_at: Instant,
    /// Watchdog expiry clock; refreshed while `title_held()` is true only while compile progress
    /// stays within `gpu_wait_held_cap()` and total age stays below `gpu_wait_held_ceiling()`.
    pub(super) armed_at: Instant,
    /// Wall-clock instant when compile completion progress was last observed (initialized at arming).
    pub(super) last_progress_at: Instant,
    /// Monotonic `pso_async::build_completions()` value observed at `last_progress_at`.
    pub(super) last_completions: u64,
    /// Whether this wait already emitted its one-shot held-past-cap diagnostic dump.
    pub(super) held_cap_dumped: bool,
    pub(super) after_write64: bool,
}

impl ArmedGpuWait {
    pub(super) fn new(val: u64, waiting_queue: usize, waiting_queue_ty: i32, wait_seq: u64, armed_at: Instant, after_write64: bool) -> Self {
        Self::new_at_completions(
            val,
            waiting_queue,
            waiting_queue_ty,
            wait_seq,
            armed_at,
            after_write64,
            super::super::pso_async::compile_progress_snapshot(),
        )
    }

    pub(super) fn new_at_completions(
        val: u64,
        waiting_queue: usize,
        waiting_queue_ty: i32,
        wait_seq: u64,
        armed_at: Instant,
        after_write64: bool,
        completions: u64,
    ) -> Self {
        Self {
            val,
            waiting_queue,
            waiting_queue_ty,
            wait_seq,
            first_armed_at: armed_at,
            armed_at,
            last_progress_at: armed_at,
            last_completions: completions,
            held_cap_dumped: false,
            after_write64,
        }
    }
}

/// Exact GPU `queue.Signal(&fence, val)` submission point on `queue`.
#[derive(Clone, Copy)]
pub(super) struct SubmittedSignal {
    pub(super) val: u64,
    pub(super) queue: usize,
    /// Per-queue submission sequence number at which this `Signal` was issued on `queue`.
    pub(super) seq: u64,
}

/// Per-address GPU fence state bridging `Write64BitValue{Bottom,Top}OfPipeX` to cross-queue
/// `Wait64BitValueX` (`GREATER_EQUAL`, full 64-bit mask).
#[derive(Default)]
pub(super) struct SyncCell {
    pub(super) fence: Option<ID3D12Fence>,
    /// Raw `ID3D12Device` pointer owning `fence`.
    pub(super) device: usize,
    /// Highest non-zero value recorded in a `Write64BitValue*` targeting this VA.
    pub(super) recorded_max: u64,
    /// Command list type of the most recent recording advancing `recorded_max`.
    pub(super) recorded_list_type: Option<D3D12_COMMAND_LIST_TYPE>,
    /// Last queue the recording list was executed on (if known).
    pub(super) recorded_last_queue: Option<usize>,
    /// The PC list of the recording that set `recorded_max`, when, and what came to that
    /// recording (the sync-state dump).
    pub(super) recorded_by: Option<(usize, Instant, Arc<Mutex<ListTrace>>)>,
    /// Highest value submitted via `queue.Signal(&fence, v)` or released on CPU.
    pub(super) submitted_max: u64,
    /// Queue that issued the latest GPU `Signal` (`None` if released on CPU).
    pub(super) submitted_queue: Option<usize>,
    /// Highest value explicitly released on CPU (cycle-break or watchdog). Protects against
    /// vkd3d-proton rewinding `fence->virtual_value` when an older in-flight GPU signal retires.
    pub(super) cpu_signaled_max: u64,
    /// Set once a strictly decreasing write (`value < submitted_max`) is observed at this VA,
    /// disabling GPU-fence bridging and falling back to CPU polling.
    pub(super) non_monotonic: bool,
    /// Active GPU `queue.Wait(&fence, v)` calls on this cell not yet confirmed completed on GPU.
    pub(super) armed_waits: Vec<ArmedGpuWait>,
    /// Active GPU `queue.Signal(&fence, v)` calls on this cell not yet confirmed completed on GPU.
    pub(super) submitted_signals: Vec<SubmittedSignal>,
}

// SAFETY: `ID3D12Fence` is a free-threaded COM object in D3D12.
unsafe impl Send for SyncCell {}

/// Tracked title `ID3D12CommandQueue::Wait` / `Signal` edges on a title `ID3D12Fence`, used so
/// exact cycle detection sees mixed cycles involving both `Wait64BitValueX` and title fences.
#[derive(Default)]
pub(super) struct TitleFenceSync {
    pub(super) waits: Vec<(u64, usize, u64)>,   // (val, waiting_queue, wait_seq)
    pub(super) signals: Vec<SubmittedSignal>,   // (val, signaling_queue, sig_seq)
}

#[derive(Default)]
pub(super) struct SyncGraph {
    pub(super) cells: HashMap<u64, SyncCell>,
    pub(super) title_fences: HashMap<usize, TitleFenceSync>,
    pub(super) queue_seq: HashMap<usize, u64>,
}

impl SyncGraph {
    pub(super) fn next_seq(&mut self, queue: usize) -> u64 {
        let s = self.queue_seq.entry(queue).or_insert(0);
        *s += 1;
        *s
    }

    pub(super) fn forget_queue(&mut self, queue: usize) -> usize {
        self.queue_seq.remove(&queue);
        let mut armed = 0;
        for cell in self.cells.values_mut() {
            if cell.recorded_last_queue == Some(queue) {
                cell.recorded_last_queue = None;
            }
            if cell.submitted_queue == Some(queue) {
                cell.submitted_queue = None;
            }
            let before = cell.armed_waits.len();
            cell.armed_waits.retain(|wait| wait.waiting_queue != queue);
            armed += before - cell.armed_waits.len();
            cell.submitted_signals.retain(|signal| signal.queue != queue);
        }
        for fence in self.title_fences.values_mut() {
            fence.waits.retain(|&(_, waiting_queue, _)| waiting_queue != queue);
            fence.signals.retain(|signal| signal.queue != queue);
        }
        armed
    }
}

pub(super) static SYNC_GRAPH: Mutex<Option<SyncGraph>> = Mutex::new(None);

pub(super) static ARMED_GPU_WAITS: AtomicUsize = AtomicUsize::new(0);
static STALE_ARMED_WAITS_PRUNED: AtomicU64 = AtomicU64::new(0);

/// Lock-free check for whether any cross-queue `Write64 -> Wait64` GPU wait is currently armed.
pub(in crate::hle::d3d12x) fn has_armed_gpu_waits() -> bool {
    ARMED_GPU_WAITS.load(Ordering::Acquire) > 0
}

/// Cumulative count of completed armed GPU waits pruned during SRV rewrite checks.
pub(in crate::hle::d3d12x) fn stale_armed_waits_pruned() -> u64 {
    STALE_ARMED_WAITS_PRUNED.load(Ordering::Relaxed)
}

/// Prune completed `armed_waits` across `SYNC_GRAPH` before checking whether cross-queue GPU
/// waits are genuinely still active (`rev#4219` a). Returns `(remaining_armed, stale_pruned)`.
/// Must NOT be called while holding `SHARED_VIEW_EPOCHS`, `PENDING_DEFERRED_REWRITES`, or `TRACKED_SRVS`.
pub(in crate::hle::d3d12x) unsafe fn prune_and_count_armed_gpu_waits() -> (usize, usize) {
    if ARMED_GPU_WAITS.load(Ordering::Acquire) == 0 {
        return (0, 0);
    }
    let mut stale_pruned = 0usize;
    {
        let mut g = SYNC_GRAPH.lock().unwrap();
        if let Some(sg) = g.as_mut() {
            for cell in sg.cells.values_mut() {
                if !cell.armed_waits.is_empty() {
                    let before = cell.armed_waits.len();
                    let _ = prune_completed_waits(cell);
                    stale_pruned += before.saturating_sub(cell.armed_waits.len());
                }
            }
        }
    }
    let remaining = ARMED_GPU_WAITS.load(Ordering::Acquire);
    if stale_pruned > 0 {
        let total = STALE_ARMED_WAITS_PRUNED.fetch_add(stale_pruned as u64, Ordering::Relaxed) + stale_pruned as u64;
        static LOG_CALLS: AtomicU64 = AtomicU64::new(0);
        let c = LOG_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if c <= 4 || c.is_power_of_two() {
            crate::xlog_info!(
                "D3D12.X: pruned {stale_pruned} stale armed GPU wait(s) at SRV rewrite check (remaining={remaining}, total_pruned={total})"
            );
        }
    }
    (remaining, stale_pruned)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn arm_test_gpu_wait(va: u64, fence: ID3D12Fence, wait_val: u64) {
    let mut g = SYNC_GRAPH.lock().unwrap();
    let sg = g.get_or_insert_with(SyncGraph::default);
    let cell = sg.cells.entry(va).or_default();
    cell.fence = Some(fence);
    cell.armed_waits.push(ArmedGpuWait::new_at_completions(
        wait_val,
        0x7E57_9000,
        0,
        1,
        Instant::now(),
        false,
        0,
    ));
    ARMED_GPU_WAITS.fetch_add(1, Ordering::AcqRel);
}

/// Whether a wait is armed at `va` (`has_armed_gpu_waits` counts what other tests left as well).
#[cfg(test)]
pub(in crate::hle::d3d12x) fn test_gpu_wait_armed(va: u64) -> bool {
    SYNC_GRAPH.lock().unwrap().as_ref().and_then(|sg| sg.cells.get(&va)).is_some_and(|cell| !cell.armed_waits.is_empty())
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_test_gpu_wait(va: u64) {
    let mut g = SYNC_GRAPH.lock().unwrap();
    let Some(sg) = g.as_mut() else { return };
    if let Some(cell) = sg.cells.remove(&va) {
        let removed = cell.armed_waits.len();
        if removed > 0 {
            ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
        }
    }
}

/// Remove any `armed_waits` and `submitted_signals` already satisfied on the GPU (or if the device
/// was removed). Returns the fence's current completed value (or `0` if no fence exists yet).
pub(super) unsafe fn prune_completed_waits(cell: &mut SyncCell) -> u64 {
    let Some(ref fence) = cell.fence else { return 0 };
    let completed = super::super::real::fence_completed(&fence);
    if completed == u64::MAX {
        let removed = cell.armed_waits.len();
        cell.armed_waits.clear();
        cell.submitted_signals.clear();
        if removed > 0 {
            ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
        }
        return completed;
    }
    if !cell.armed_waits.is_empty() {
        let before = cell.armed_waits.len();
        cell.armed_waits.retain(|aw| aw.val > completed);
        let removed = before - cell.armed_waits.len();
        if removed > 0 {
            ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
        }
    }
    if !cell.submitted_signals.is_empty() {
        cell.submitted_signals.retain(|s| s.val > completed);
    }
    completed
}

/// Prune completed waits/signals from a tracked title `ID3D12Fence`.
unsafe fn prune_title_fence(fence_raw: usize, tf: &mut TitleFenceSync) {
    if tf.waits.is_empty() && tf.signals.is_empty() {
        return;
    }
    let p = fence_raw as *mut c_void;
    let Some(f) = ID3D12Fence::from_raw_borrowed(&p) else { return };
    let completed = super::super::real::fence_completed(&f);
    if completed == u64::MAX {
        tf.waits.clear();
        tf.signals.clear();
    } else if completed > 0 {
        tf.waits.retain(|&(val, _, _)| val > completed);
        tf.signals.retain(|s| s.val > completed);
    }
}

/// Exact `(queue, seq)` cycle detection BEFORE emitting `sig_q.Signal(&cell_va_fence, sig_val)`.
///
/// Theorem: in any GPU deadlock cycle of length `k >= 1` (`q_0 -> q_1 -> ... -> q_0`), every queue
/// `q_i` submits its `Wait` strictly before its `Signal` (`wait_seq < sig_seq`). Therefore the
/// chronologically last call closing any cycle is ALWAYS a `Signal`. Checking the exact submitted
/// `(queue, seq)` graph right before emitting each `Signal` catches 100% of cycles (including
/// same-queue self-deadlocks, 2..N-queue cycles across rotating compute queues, and mixed cycles
/// involving title `ID3D12Fence` waits/signals) before any cyclic wait-signal pair reaches Vulkan.
///
/// Returns `true` iff emitting `sig_q.Signal` for `(target_va, sig_val)` would close a cycle.
pub(super) unsafe fn would_signal_close_cycle(graph: &mut SyncGraph, sig_q: usize, target_va: u64, sig_val: u64) -> bool {
    // Prune completed waits/signals on target cell first.
    let target_waiters: Vec<(usize, u64)> = {
        let Some(target) = graph.cells.get_mut(&target_va) else { return false };
        let completed = prune_completed_waits(target);
        if completed == u64::MAX || target.armed_waits.is_empty() {
            return false;
        }
        // A wait an earlier signal of this cell already satisfies (GPU or CPU) does not wait on
        // this one: counting it made every pipelined frame (wait N armed, signal N+1 next) a cycle.
        let covered = target.submitted_max.max(target.cpu_signaled_max);
        target
            .armed_waits
            .iter()
            .filter(|aw| aw.val <= sig_val && aw.val > covered)
            .map(|aw| (aw.waiting_queue, aw.wait_seq))
            .collect()
    };
    if target_waiters.is_empty() {
        return false;
    }
    // k = 1: direct same-queue self-deadlock (`sig_q` is already waiting on `target_va <= sig_val`).
    if target_waiters.iter().any(|&(wq, _)| wq == sig_q) {
        return true;
    }

    // Prune all cells & title fences and build exact edge list: (waiter_q, wait_seq, prod_q, prod_sig_seq).
    // Include earlier submitted signals on `target_va` too (e.g. frame N-1 wait -> signal).
    let mut edges: Vec<(usize, u64, usize, u64)> = Vec::new();
    for (&_va, cell) in graph.cells.iter_mut() {
        if cell.armed_waits.is_empty() {
            continue;
        }
        let completed = prune_completed_waits(cell);
        if completed == u64::MAX || cell.armed_waits.is_empty() {
            continue;
        }
        for aw in &cell.armed_waits {
            // Earliest submitted GPU signal satisfying `aw.val` (matches vkd3d-proton update_count order).
            if let Some(s) = cell.submitted_signals.iter().find(|s| s.val >= aw.val) {
                edges.push((aw.waiting_queue, aw.wait_seq, s.queue, s.seq));
            }
        }
    }
    for (&tf_raw, tf) in graph.title_fences.iter_mut() {
        prune_title_fence(tf_raw, tf);
        for &(val, wq, wseq) in &tf.waits {
            if let Some(s) = tf.signals.iter().find(|s| s.val >= val) {
                edges.push((wq, wseq, s.queue, s.seq));
            }
        }
    }
    if edges.is_empty() {
        return false;
    }

    // BFS over `(queue, limit_seq)`: all waits on `sig_q` sit before our new `sig_q.Signal` (`u64::MAX`).
    let mut best_limit: HashMap<usize, u64> = HashMap::new();
    let mut stack: Vec<(usize, u64)> = vec![(sig_q, u64::MAX)];
    best_limit.insert(sig_q, u64::MAX);
    while let Some((cur_q, limit_seq)) = stack.pop() {
        for &(wq, wseq, pq, pseq) in &edges {
            if wq != cur_q || wseq >= limit_seq {
                continue;
            }
            // If `pq` has a wait on `target_va <= sig_val` strictly BEFORE `pq`'s signal `pseq`,
            // then `pq`'s signal cannot execute until `target_va` completes -> exact cycle!
            if target_waiters.iter().any(|&(twq, twseq)| twq == pq && twseq < pseq) {
                return true;
            }
            let prev = best_limit.get(&pq).copied().unwrap_or(0);
            if pseq > prev {
                best_limit.insert(pq, pseq);
                stack.push((pq, pseq));
            }
        }
    }
    false
}

/// Record a title `ID3D12CommandQueue::Wait(fence, value)` in the exact sync graph.
pub(in crate::hle::d3d12x) unsafe fn note_title_queue_wait(queue: usize, fence: usize, value: u64) {
    if queue == 0 || fence == 0 || value == 0 {
        return;
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if once(&LOGGED, 8) {
        crate::xlog_info!("D3D12.X: title ID3D12CommandQueue::Wait on q{} fence {fence:#x} >= {value:#x}", queue_id(queue));
    }
    let mut g = SYNC_GRAPH.lock().unwrap();
    let graph = g.get_or_insert_with(SyncGraph::default);
    let seq = graph.next_seq(queue);
    let tf = graph.title_fences.entry(fence).or_default();
    prune_title_fence(fence, tf);
    tf.waits.push((value, queue, seq));
}

/// Record a title `ID3D12CommandQueue::Signal(fence, value)` in the exact sync graph.
pub(in crate::hle::d3d12x) unsafe fn note_title_queue_signal(queue: usize, fence: usize, value: u64) {
    if queue == 0 || fence == 0 || value == 0 {
        return;
    }
    let mut g = SYNC_GRAPH.lock().unwrap();
    let graph = g.get_or_insert_with(SyncGraph::default);
    let seq = graph.next_seq(queue);
    let tf = graph.title_fences.entry(fence).or_default();
    prune_title_fence(fence, tf);
    tf.signals.push(SubmittedSignal { val: value, queue, seq });
}

/// Publish a cycle-broken `Write64` value into title memory (`fetch_max`) so CPU polling and
/// subsequent `Wait64BitValueX` checks observe the counter advancing. Sparse UMA windows are
/// skipped: CPU writes there dirty write-watched pages and would upload stale sibling bytes into
/// tiled VRAM. Committed coherent UMA takes the O(1) fast path; non-UMA title memory reuses
/// `cpu_writes::max_u64_now` (off the hot path: cycle breaks only).
unsafe fn publish_cpu_cycle_break(va: u64, val: u64) {
    publish_cpu_cycle_break_with(va, val, crate::gpu::uma::get());
}

pub(super) unsafe fn publish_cpu_cycle_break_with(va: u64, val: u64, uma: Option<&crate::gpu::uma::Uma>) {
    if val == 0 || va == 0 || !va.is_multiple_of(8) {
        return;
    }
    let addr = va as usize;
    if uma.is_some_and(|u| u.is_sparse(addr)) {
        return;
    }
    if uma.is_some_and(|u| u.in_committed_window(addr, 8)) {
        (*(addr as *const AtomicU64)).fetch_max(val, Ordering::AcqRel);
    } else {
        super::super::cpu_writes::max_u64_now(addr, val);
    }
}

/// Remove a synthetic test fence and queue entry from `SYNC_GRAPH` before they are dropped.
#[cfg(test)]
pub(in crate::hle::d3d12x) fn forget_title_fence_for_test(fence: usize, queue: usize) {
    if let Some(graph) = SYNC_GRAPH.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        graph.title_fences.remove(&fence);
        graph.queue_seq.remove(&queue);
    }
}

/// Before a title `ID3D12CommandQueue::Signal(title_fence, value)` is submitted, check if it would
/// close a mixed cycle passing through any `Wait64BitValueX` `SyncCell`. If so, release that
/// `SyncCell` on CPU BEFORE the title signal executes so Vulkan never enters a semaphore cycle.
pub(in crate::hle::d3d12x) unsafe fn break_cycles_before_title_signal(sig_q: usize, title_fence: usize, sig_val: u64) {
    if sig_q == 0 || title_fence == 0 || sig_val == 0 {
        return;
    }
    let to_release: Vec<(u64, u64, ID3D12Fence)> = {
        let mut g = SYNC_GRAPH.lock().unwrap();
        let Some(graph) = g.as_mut() else { return };
        let Some(tf) = graph.title_fences.get_mut(&title_fence) else { return };
        prune_title_fence(title_fence, tf);
        // (a wait an earlier signal of the fence satisfies does not wait on this one, as for the
        // cells in `would_signal_close_cycle`)
        let covered = tf.signals.iter().map(|s| s.val).max().unwrap_or(0);
        let target_waiters: Vec<(usize, u64)> = tf.waits.iter().filter(|&&(v, _, _)| v <= sig_val && v > covered).map(|&(_, wq, wseq)| (wq, wseq)).collect();
        if target_waiters.is_empty() {
            return;
        }
        // Build edges tagging whether each edge is a Wait64 SyncCell `(Some((va, aw_val)))` or title fence (`None`).
        let mut edges: Vec<(usize, u64, usize, u64, Option<(u64, u64)>)> = Vec::new();
        for (&va, cell) in graph.cells.iter_mut() {
            if cell.armed_waits.is_empty() {
                continue;
            }
            let completed = prune_completed_waits(cell);
            if completed == u64::MAX || cell.armed_waits.is_empty() {
                continue;
            }
            for aw in &cell.armed_waits {
                if let Some(s) = cell.submitted_signals.iter().find(|s| s.val >= aw.val) {
                    edges.push((aw.waiting_queue, aw.wait_seq, s.queue, s.seq, Some((va, aw.val))));
                }
            }
        }
        for (&tf_raw, other_tf) in graph.title_fences.iter_mut() {
            if tf_raw == title_fence {
                continue;
            }
            prune_title_fence(tf_raw, other_tf);
            for &(val, wq, wseq) in &other_tf.waits {
                if let Some(s) = other_tf.signals.iter().find(|s| s.val >= val) {
                    edges.push((wq, wseq, s.queue, s.seq, None));
                }
            }
        }
        // BFS carrying the first Wait64 SyncCell edge encountered on the path from `sig_q`.
        let mut best_limit: HashMap<usize, u64> = HashMap::new();
        let mut stack: Vec<(usize, u64, Option<(u64, u64)>)> = vec![(sig_q, u64::MAX, None)];
        best_limit.insert(sig_q, u64::MAX);
        let mut break_cells: Vec<(u64, u64)> = Vec::new();
        while let Some((cur_q, limit_seq, first_cell)) = stack.pop() {
            for &(wq, wseq, pq, pseq, cell_edge) in &edges {
                if wq != cur_q || wseq >= limit_seq {
                    continue;
                }
                let tracked = first_cell.or(cell_edge);
                if target_waiters.iter().any(|&(twq, twseq)| twq == pq && twseq < pseq) {
                    if let Some((va, val)) = tracked {
                        if !break_cells.iter().any(|&(bva, bval)| bva == va && bval >= val) {
                            break_cells.push((va, val));
                        }
                    }
                    continue;
                }
                let prev = best_limit.get(&pq).copied().unwrap_or(0);
                if pseq > prev {
                    best_limit.insert(pq, pseq);
                    stack.push((pq, pseq, tracked));
                }
            }
        }
        let mut out = Vec::new();
        for (va, val) in break_cells {
            if let Some(cell) = graph.cells.get_mut(&va) {
                if cell.non_monotonic {
                    continue;
                }
                cell.cpu_signaled_max = cell.cpu_signaled_max.max(val);
                let before = cell.armed_waits.len();
                cell.armed_waits.retain(|aw| aw.val > val);
                let removed = before - cell.armed_waits.len();
                if removed > 0 {
                    ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
                }
                cell.submitted_signals.retain(|s| s.val > val);
                if let Some(ref f) = cell.fence {
                    out.push((va, val, f.clone()));
                }
            }
        }
        out
    };
    for (va, val, fence) in to_release {
        publish_cpu_cycle_break(va, val);
        let _ = fence.Signal(val);
        super::super::deferred_queue::note_cpu_signal(fence.as_raw() as usize, val);
        static MIXED_WARN: AtomicU64 = AtomicU64::new(0);
        if once(&MIXED_WARN, 16) {
            crate::xlog_warn!(
                "D3D12.X: Wait64 fence {va:#x} >= {val:#x} released on CPU before title queue q{} Signal({title_fence:#x}, {sig_val:#x}) to break mixed GPU cycle",
                queue_id(sig_q)
            );
        }
    }
}

unsafe fn queue_device_and_type(queue: *mut c_void) -> Option<(ID3D12Device, usize, D3D12_COMMAND_LIST_TYPE)> {
    if queue.is_null() {
        return None;
    }
    let q = ID3D12CommandQueue::from_raw_borrowed(&queue)?;
    let ty = q.GetDesc().Type;
    let mut dev: Option<ID3D12Device> = None;
    q.GetDevice(&mut dev).ok()?;
    let dev = dev?;
    let raw = dev.as_raw() as usize;
    Some((dev, raw, ty))
}

unsafe fn ensure_cell_fence(va: u64, dev: &ID3D12Device, dev_raw: usize) -> Option<ID3D12Fence> {
    {
        let g = SYNC_GRAPH.lock().unwrap();
        if let Some(cell) = g.as_ref().and_then(|gr| gr.cells.get(&va)) {
            if cell.non_monotonic {
                return None;
            }
            if let Some(ref f) = cell.fence {
                return (cell.device == dev_raw).then(|| f.clone());
            }
        }
    }
    let created: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
    let mut g = SYNC_GRAPH.lock().unwrap();
    let cell = g.get_or_insert_with(SyncGraph::default).cells.entry(va).or_default();
    if cell.non_monotonic {
        return None;
    }
    if let Some(ref existing) = cell.fence {
        return (cell.device == dev_raw).then(|| existing.clone());
    }
    cell.fence = Some(created.clone());
    cell.device = dev_raw;
    Some(created)
}

pub(super) fn note_write64_recorded(list: *mut c_void, va: u64, value: u64) {
    if value == 0 || !va.is_multiple_of(8) {
        return;
    }
    // (the cell is the CPU's: a wait on the other view of the same memory meets it)
    let va = cpu_at(va);
    let (lty, last_q, recording) = LISTS.with(list as usize, |s| {
        s.push_write64_signal(va, value);
        let recording = if sync_state_tracing() {
            Some(s.write64_trace.get_or_insert_with(Default::default).clone())
        } else {
            None
        };
        (s.list_type, s.last_queue, recording)
    });
    let rescue: Option<(ID3D12Fence, u64, u64)> = {
        let mut g = SYNC_GRAPH.lock().unwrap();
        let cell = g.get_or_insert_with(SyncGraph::default).cells.entry(va).or_default();
        if cell.non_monotonic {
            return;
        }
        // Strictly decreasing write (`value < submitted_max`) marks this address non-monotonic.
        // Duplicate same-value writes from parallel command-list recording threads remain monotonic.
        if value < cell.submitted_max {
            let max_armed = cell.armed_waits.iter().map(|aw| aw.val).max().unwrap_or(0);
            let removed = cell.armed_waits.len();
            if removed > 0 {
                cell.armed_waits.clear();
                ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
            }
            cell.submitted_signals.clear();
            cell.non_monotonic = true;
            let prev_sub = cell.submitted_max;
            let old_fence = cell.fence.take();
            old_fence.filter(|_| max_armed > 0).map(|f| (f, max_armed, prev_sub))
        } else {
            if value > cell.recorded_max {
                cell.recorded_max = value;
                cell.recorded_by = recording.map(|recording| (list as usize, Instant::now(), recording));
                if lty.is_some() {
                    cell.recorded_list_type = lty;
                }
                if last_q.is_some() {
                    cell.recorded_last_queue = last_q;
                }
            }
            None
        }
    };
    // Rescue any armed GPU waits BEFORE dropping the fence so no vkd3d_queue thread can be orphaned.
    if let Some((old_fence, max_armed, prev_sub)) = rescue {
        unsafe {
            let _ = old_fence.Signal(max_armed);
        }
        let raw_fence = old_fence.as_raw() as usize;
        super::super::deferred_queue::note_cpu_signal(raw_fence, max_armed);
        super::super::deferred_queue::forget_fence(raw_fence);
        static NON_MONO_WARN: AtomicU64 = AtomicU64::new(0);
        if once(&NON_MONO_WARN, 16) {
            crate::xlog_warn!(
                "D3D12.X: Write64 at {va:#x} became non-monotonic ({value:#x} < submitted {prev_sub:#x}) – released armed GPU waits up to {max_armed:#x} on CPU"
            );
        }
    }
}

pub(super) unsafe fn signal_write64_pairs(queue: *mut c_void, pairs: &[(u64, u64)]) {
    if queue.is_null() || pairs.is_empty() {
        return;
    }
    let Some((dev, dev_raw, q_ty)) = queue_device_and_type(queue) else { return };
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let sig_q = queue as usize;
    // Coalesce per-VA max value within this batch.
    let mut max_by_va: Vec<(u64, u64)> = Vec::with_capacity(pairs.len());
    for &(va, val) in pairs {
        if val == 0 {
            continue;
        }
        if let Some(entry) = max_by_va.iter_mut().find(|e| e.0 == va) {
            entry.1 = entry.1.max(val);
        } else {
            max_by_va.push((va, val));
        }
    }
    for (va, val) in max_by_va {
        let skip = {
            let g = SYNC_GRAPH.lock().unwrap();
            g.as_ref()
                .and_then(|gr| gr.cells.get(&va))
                .is_some_and(|c| c.non_monotonic || c.submitted_max >= val)
        };
        if skip {
            continue;
        }
        let Some(fence) = ensure_cell_fence(va, &dev, dev_raw) else { continue };
        enum SignalAction {
            Skip,
            GpuSignal,
            CpuCycleBreak(Vec<(usize, bool)>),
        }
        let action = {
            let mut g = SYNC_GRAPH.lock().unwrap();
            let graph = g.get_or_insert_with(SyncGraph::default);
            let eligible = match graph.cells.get_mut(&va) {
                Some(cell) => {
                    let completed = prune_completed_waits(cell);
                    if cell.non_monotonic || cell.device != dev_raw || val <= cell.submitted_max {
                        None
                    } else {
                        Some(completed)
                    }
                }
                None => None,
            };
            match eligible {
                None => SignalAction::Skip,
                Some(completed) => {
                    if would_signal_close_cycle(graph, sig_q, va, val) {
                        let cell = graph.cells.get_mut(&va).unwrap();
                        let waiters: Vec<(usize, bool)> =
                            cell.armed_waits.iter().filter(|aw| aw.val <= val).map(|aw| (aw.waiting_queue, aw.after_write64)).collect();
                        cell.submitted_max = val;
                        cell.submitted_queue = None;
                        cell.cpu_signaled_max = cell.cpu_signaled_max.max(val);
                        if val > cell.recorded_max {
                            cell.recorded_max = val;
                        }
                        let before = cell.armed_waits.len();
                        cell.armed_waits.retain(|aw| aw.val > val);
                        let removed = before - cell.armed_waits.len();
                        if removed > 0 {
                            ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
                        }
                        cell.submitted_signals.retain(|s| s.val > val);
                        SignalAction::CpuCycleBreak(waiters)
                    } else {
                        let sig_seq = graph.next_seq(sig_q);
                        let cell = graph.cells.get_mut(&va).unwrap();
                        cell.submitted_max = val;
                        cell.submitted_queue = Some(sig_q);
                        if val > cell.recorded_max {
                            cell.recorded_max = val;
                        }
                        if completed < val && cell.cpu_signaled_max < val {
                            cell.submitted_signals.push(SubmittedSignal { val, queue: sig_q, seq: sig_seq });
                            SignalAction::GpuSignal
                        } else {
                            SignalAction::Skip
                        }
                    }
                }
            }
        };
        sync_trace(|| {
            let how = match &action {
                SignalAction::Skip => "nobody needs it".to_string(),
                SignalAction::GpuSignal => "SIGNAL".to_string(),
                SignalAction::CpuCycleBreak(w) => format!("CYCLE – signalled on the CPU, waiters {:?}", w.iter().map(|x| queue_id(x.0)).collect::<Vec<_>>()),
            };
            let seq = SYNC_GRAPH.lock().unwrap().as_ref().and_then(|g| g.cells.get(&va)).and_then(|c| c.submitted_signals.iter().rev().find(|x| x.queue == sig_q && x.val == val).map(|x| x.seq));
            format!("q{}@{} signal {va:#x} = {val:#x}: {how}", queue_id(sig_q), seq.map_or("-".to_string(), |x| x.to_string()))
        });
        if matches!(action, SignalAction::CpuCycleBreak(_)) {
            static DUMPS: AtomicU64 = AtomicU64::new(0);
            dump_sync_trace("cycle break", &DUMPS, 3);
        }
        match action {
            SignalAction::Skip => {}
            SignalAction::GpuSignal => {
                if let Err(e) = super::super::real::native_queue_signal(q, &fence, val) {
                    crate::xlog_warn!("D3D12.X: Write64 fence Signal({va:#x}, {val:#x}) failed ({e}) – signalling on CPU");
                    let _ = fence.Signal(val);
                    super::super::deferred_queue::note_cpu_signal(fence.as_raw() as usize, val);
                }
            }
            SignalAction::CpuCycleBreak(waiters) => {
                publish_cpu_cycle_break(va, val);
                let _ = fence.Signal(val);
                super::super::deferred_queue::note_cpu_signal(fence.as_raw() as usize, val);
                static BREAK_WARN: AtomicU64 = AtomicU64::new(0);
                if once(&BREAK_WARN, 32) {
                    let sq = queue_id(sig_q);
                    let mut wids: Vec<String> = waiters
                        .into_iter()
                        .map(|(w, aw)| if aw { format!("q{}(after_w64)", queue_id(w)) } else { format!("q{}", queue_id(w)) })
                        .collect();
                    wids.sort();
                    wids.dedup();
                    crate::xlog_warn!(
                        "D3D12.X: Write64 Signal at {va:#x} = {val:#x} on q{sq}/ty{} would close a GPU cycle (waiters=[{}]) – signalled on CPU",
                        q_ty.0,
                        wids.join(",")
                    );
                }
            }
        }
    }
}

/// After `queue.ExecuteCommandLists(lists)`: signal per-address GPU fences for any
/// `Write64BitValue{Bottom,Top}OfPipeX` commands recorded on `lists`.
pub(super) unsafe fn signal_write64_fences(queue: *mut c_void, lists: &[*mut c_void]) {
    if WRITE64_SIGNAL_LISTS.load(Ordering::Acquire) == 0 || queue.is_null() || lists.is_empty() {
        return;
    }
    for &l in lists {
        trace_list(l as usize, ListEvent::Executed);
    }
    let pairs: Vec<(u64, u64)> = {
        let mut out = Vec::new();
        for &l in lists {
            LISTS.with_if_present(l as usize, |s| {
                out.extend_from_slice(&s.write64_signals);
            });
        }
        out
    };
    signal_write64_pairs(queue, &pairs);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GpuWaitOutcome {
    /// Satisfied on GPU (via `queue.Wait` or same-queue FIFO order) — no CPU wait needed.
    Handled,
    /// Skipping this wait avoids a same-batch self-deadlock.
    CycleSkip,
    /// Not eligible for GPU fence bridging — fall back to bounded CPU poll.
    FallbackCpu,
}

pub(super) fn wait_is_resolved(outcome: GpuWaitOutcome, cpu_satisfied: bool) -> bool {
    match outcome {
        GpuWaitOutcome::Handled | GpuWaitOutcome::CycleSkip => true,
        GpuWaitOutcome::FallbackCpu => cpu_satisfied,
    }
}

/// Attempt to satisfy a `Wait64BitValueX(GREATER_EQUAL, u64::MAX)` on the GPU via
/// `queue.Wait(&fence, w.value)` (or same-queue FIFO ordering) instead of blocking the
/// submission thread on the CPU.
///
/// Cycle breaking is performed with 100% precision at `Signal` time (`signal_write64_pairs` /
/// `break_cycles_before_title_signal`) rather than guessing producer queues from previous frames,
/// so rotating multi-queue schedules neither skip valid barriers nor form Vulkan timeline cycles.
pub(super) unsafe fn try_gpu_wait(queue: *mut c_void, w: &PendingWait, list_writes: &[(u64, u64)]) -> GpuWaitOutcome {
    if queue.is_null()
        || w.width != 8
        || w.comparison != D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32
        || w.mask != u64::MAX
        || w.value == 0
    {
        return GpuWaitOutcome::FallbackCpu;
    }
    let Some((dev, dev_raw, q_ty)) = queue_device_and_type(queue) else { return GpuWaitOutcome::FallbackCpu };
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return GpuWaitOutcome::FallbackCpu };
    let q_raw = queue as usize;

    // Fast path: check eligibility, CPU-released bypass, and same-queue FIFO before allocating a fence.
    let pre = {
        let g = SYNC_GRAPH.lock().unwrap();
        g.as_ref().and_then(|gr| gr.cells.get(&w.va)).map(|c| {
            (c.non_monotonic, c.recorded_max, c.submitted_max, c.submitted_queue, c.cpu_signaled_max)
        })
    };
    let Some((non_mono, rec_max, sub_max, sub_q, cpu_sig_max)) = pre else {
        return GpuWaitOutcome::FallbackCpu;
    };
    if non_mono || rec_max < w.value {
        return GpuWaitOutcome::FallbackCpu;
    }
    // Already released on CPU (cycle break or watchdog): never re-arm a GPU wait that could
    // observe a vkd3d-proton fence rewind.
    if cpu_sig_max >= w.value {
        sync_trace(|| format!("q{} wait {:#x} >= {:#x}: released on the CPU before", queue_id(q_raw), w.va, w.value));
        return GpuWaitOutcome::Handled;
    }
    // Producer already submitted earlier on THIS EXACT queue: D3D12 FIFO executes it strictly
    // before this list without needing a CPU wait or redundant queue.Wait.
    if sub_max >= w.value && sub_q == Some(q_raw) {
        sync_trace(|| format!("q{} wait {:#x} >= {:#x}: this queue signals {sub_max:#x} before", queue_id(q_raw), w.va, w.value));
        return GpuWaitOutcome::Handled;
    }
    // Same-batch self-wait: this very submission writes `(w.va, >= w.value)`, so hoisting a GPU
    // Wait ahead of it on the same queue would immediately self-deadlock.
    if sub_max < w.value && list_writes.iter().any(|&(wva, wv)| wva == w.va && wv >= w.value) {
        static SELF_WARN: AtomicU64 = AtomicU64::new(0);
        if once(&SELF_WARN, 8) {
            crate::xlog_warn!(
                "D3D12.X: Wait64BitValueX at {:#x} >= {:#x} skipped to avoid same-batch self-deadlock (q{}/ty{})",
                w.va,
                w.value,
                queue_id(q_raw),
                q_ty.0
            );
        }
        return GpuWaitOutcome::CycleSkip;
    }

    let Some(fence) = ensure_cell_fence(w.va, &dev, dev_raw) else { return GpuWaitOutcome::FallbackCpu };

    let (unsubmitted, final_rec_ty, final_prod_q, wait_seq) = {
        let mut g = SYNC_GRAPH.lock().unwrap();
        let Some(graph) = g.as_mut() else { return GpuWaitOutcome::FallbackCpu };
        let pre_ok = match graph.cells.get_mut(&w.va) {
            Some(cell) => {
                if cell.non_monotonic || cell.device != dev_raw || cell.recorded_max < w.value {
                    return GpuWaitOutcome::FallbackCpu;
                }
                if cell.cpu_signaled_max >= w.value {
                    return GpuWaitOutcome::Handled;
                }
                let completed = prune_completed_waits(cell);
                if completed >= w.value {
                    // Fence already reached `w.value`: trust it if CPU memory agrees (not reset).
                    drop(g);
                    super::super::sparse::settle_readbacks();
                    return if w.is_satisfied() { GpuWaitOutcome::Handled } else { GpuWaitOutcome::FallbackCpu };
                }
                if cell.submitted_max >= w.value && cell.submitted_queue == Some(q_raw) {
                    return GpuWaitOutcome::Handled;
                }
                (cell.submitted_max < w.value, cell.recorded_list_type, cell.submitted_queue.or(cell.recorded_last_queue))
            }
            None => return GpuWaitOutcome::FallbackCpu,
        };
        let wait_seq = graph.next_seq(q_raw);
        let cell = graph.cells.get_mut(&w.va).unwrap();
        cell.armed_waits.push(ArmedGpuWait::new(
            w.value,
            q_raw,
            q_ty.0,
            wait_seq,
            Instant::now(),
            w.after_write64,
        ));
        ARMED_GPU_WAITS.fetch_add(1, Ordering::AcqRel);
        (pre_ok.0, pre_ok.1, pre_ok.2, wait_seq)
    };
    sync_trace(|| {
        format!(
            "q{}@{wait_seq} WAIT {:#x} >= {:#x} (submitted {sub_max:#x} by {:?}{}{})",
            queue_id(q_raw),
            w.va,
            w.value,
            sub_q.map(queue_id),
            if unsubmitted { ", not signalled yet" } else { "" },
            if w.after_write64 { ", after a Write64 of its list" } else { "" }
        )
    });

    if let Err(e) = super::super::real::native_queue_wait(q, &fence, w.value) {
        let mut g = SYNC_GRAPH.lock().unwrap();
        if let Some(cell) = g.as_mut().and_then(|gr| gr.cells.get_mut(&w.va)) {
            if let Some(pos) = cell.armed_waits.iter().rposition(|aw| aw.val == w.value && aw.waiting_queue == q_raw && aw.wait_seq == wait_seq) {
                cell.armed_waits.remove(pos);
                ARMED_GPU_WAITS.fetch_sub(1, Ordering::AcqRel);
            }
        }
        crate::xlog_warn!("D3D12.X: Wait64 GPU queue.Wait({:#x}, {:#x}) failed ({e}) – falling back to CPU wait", w.va, w.value);
        return GpuWaitOutcome::FallbackCpu;
    }

    note_cell_wait(q_raw, w.va, &fence, w.value);
    wake_sync_watchdog();
    if unsubmitted {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if once(&LOGGED, 8) {
            crate::xlog_info!(
                "D3D12.X: Wait64BitValueX at {:#x} >= {:#x} bridged to GPU queue.Wait (waiter=q{}/ty{}, prod=q{:?}/ty{:?}; wait-before-signal, after_write64={})",
                w.va,
                w.value,
                queue_id(q_raw),
                q_ty.0,
                final_prod_q.map(queue_id),
                final_rec_ty.map(|t| t.0),
                w.after_write64
            );
        }
    }
    GpuWaitOutcome::Handled
}

#[cfg(test)]
pub(super) unsafe fn wait_all_on_with_timeout(
    queue: *mut c_void,
    waits: &[PendingWait],
    list_writes: &[(u64, u64)],
    timeout: Duration,
) -> bool {
    wait_all_on_noting_cpu(queue, waits, list_writes, timeout).0
}

/// `wait_all_on_with_timeout`, and whether a wait was waited for on the CPU.
unsafe fn wait_all_on_noting_cpu(
    queue: *mut c_void,
    waits: &[PendingWait],
    list_writes: &[(u64, u64)],
    timeout: Duration,
) -> (bool, bool) {
    static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
    static RING_DUMPED: AtomicU64 = AtomicU64::new(0);
    let q_ty = queue_device_and_type(queue).map_or(-1, |(_, _, t)| t.0);
    let mut on_cpu = false;
    for w in waits {
        if w.is_satisfied() {
            sync_trace(|| format!("q{} wait {:#x} >= {:#x}: memory holds it", queue_id(queue as usize), w.va, w.value));
            continue;
        }
        let outcome = try_gpu_wait(queue, w, list_writes);
        if wait_is_resolved(outcome, false) {
            continue;
        }
        on_cpu = true;
        sync_trace(|| format!("q{} wait {:#x} (op {}) {:#x}: on the CPU", queue_id(queue as usize), w.va, w.comparison, w.value));
        let memory_stall = crate::stall::span(crate::stall::StallKind::MemorySynchronization);
        let satisfied = w.wait_until_satisfied(timeout);
        drop(memory_stall);
        if wait_is_resolved(outcome, satisfied) {
            continue;
        }
        if once(&TIMEOUTS, 40) {
            let cell_diag = {
                let g = SYNC_GRAPH.lock().unwrap();
                g.as_ref().and_then(|gr| gr.cells.get(&w.va)).map(|c| (c.recorded_max, c.submitted_max, c.non_monotonic, c.recorded_list_type.map(|t| t.0), c.submitted_queue.map(queue_id)))
            };
            let behind = progress_summary();
            crate::xlog_warn!(
                "D3D12.X: Wait{}BitValueX timed out after {} ms at {:#x} (op {}, want {:#x}, mask {:#x}; memory holds {:x?}; queue_type={}, after_write64={}, sync={cell_diag:x?})",
                w.width * 8,
                timeout.as_millis(),
                w.va,
                w.comparison,
                w.value,
                w.mask,
                w.read_value(),
                q_ty,
                w.after_write64
            );
            if !behind.is_empty() {
                crate::xlog_warn!("D3D12.X: queues at that time-out: {behind}");
            }
            if once(&RING_DUMPED, 2) {
                let (total, entries) = WRITE_TRACE.lock().unwrap().snapshot();
                let summary: Vec<String> = entries
                    .iter()
                    .rev()
                    .take(16)
                    .map(|e| format!("{}({:#x}={:#x},f={:#x},ty={})", e.what, e.va, e.value, e.flags, e.list_type))
                    .collect();
                crate::xlog_warn!("D3D12.X: recent Write32/64 calls ({total} total): [{}]", summary.join(", "));
            }
        }
        return (false, on_cpu);
    }
    (true, on_cpu)
}

/// The waits of a list before it goes: on the GPU where they can be, else on the CPU. Whether one
/// was waited for on the CPU.
pub(super) unsafe fn wait_all_on(queue: *mut c_void, waits: &[PendingWait], list_writes: &[(u64, u64)]) -> bool {
    let (resolved, on_cpu) = wait_all_on_noting_cpu(queue, waits, list_writes, wait_timeout());
    // (`UCL_WAIT_TIMEOUT_CONTINUE=1`: the list goes out after the time-out, as before the merge on nvidia-dev)
    if !resolved && !wait_timeout_continues() {
        stop_for_unresolved_wait("a CPU fallback memory wait timed out without a proven completion");
    }
    on_cpu
}

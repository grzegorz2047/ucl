//! Publication leases, retired shared-heap ranges, and per-queue fence synchronization.

use super::*;

/// Shared ranges being written by lock-free single-descriptor publication, and releases which
/// cannot return to the allocator until every overlapping write has finished.
#[derive(Default)]
pub(super) struct PublishLeases {
    active: Vec<(u32, u32)>,
    deferred: Vec<(u32, u32)>,
}

impl PublishLeases {
    pub(super) fn acquire(&mut self, first: u32, count: u32) {
        self.active.push((first, count));
    }

    /// Defer `(first, count)` if any active publication lease overlaps it.
    pub(super) fn defer_if_leased(&mut self, first: u32, count: u32) -> bool {
        let range = (first, count);
        if self.active.iter().any(|&active| ranges_overlap(active, range)) {
            self.deferred.push(range);
            true
        } else {
            false
        }
    }

    pub(super) fn release_range(&mut self, free: &mut Vec<(u32, u32)>, first: u32, count: u32) {
        if !self.defer_if_leased(first, count) {
            merge_release(free, first, count);
        }
    }

    fn finish_ranges_take_ready(&mut self, ranges: &[(u32, u32)]) -> Vec<(u32, u32)> {
        for &range in ranges {
            if let Some(i) = self.active.iter().position(|&active| active == range) {
                self.active.swap_remove(i);
            }
        }
        let mut ready = Vec::new();
        let mut i = 0;
        while i < self.deferred.len() {
            let deferred = self.deferred[i];
            if self.active.iter().any(|&active| ranges_overlap(active, deferred)) {
                i += 1;
            } else {
                self.deferred.swap_remove(i);
                ready.push(deferred);
            }
        }
        ready
    }
}

fn ranges_overlap(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

/// Complete active publication leases and, for view ranges whose release was deferred while leased,
/// null their shared descriptors under `SLOT_WRITES` (after the finished publication) before
/// merging them back into `GLOBAL.free`.
fn finish_global_leases(sampler: bool, ranges: &[(u32, u32)]) {
    if sampler {
        if let Some(global) = GLOBAL_SAMPLER.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            for (first, count) in global.leases.finish_ranges_take_ready(ranges) {
                merge_release(&mut global.free, first, count);
            }
        }
        return;
    }
    let ready_and_target = {
        let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(global) = g.as_mut() else { return };
        let ready = global.leases.finish_ranges_take_ready(ranges);
        if ready.is_empty() {
            return;
        }
        let target = (
            global.dev.clone(),
            global.cpu,
            global.inc,
            global.nulls.as_ref().map(|(h, at)| (h.clone(), *at)),
        );
        (ready, target)
    };
    let (ready, (dev, cpu, inc, nulls)) = ready_and_target;
    {
        let _w = SLOT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
        let nulls_at = nulls.as_ref().map(|&(_, at)| at);
        let track_named = super::super::real::view_at_release_active();
        let mut deltas = Vec::new();
        for &(first, count) in &ready {
            unsafe { fill_or_write_nulls(&dev, cpu, inc, first, first + count, nulls_at) };
            if let Some(n) = NAMES.get() {
                let d = n.clear_collecting(first, first + count, track_named);
                if track_named {
                    deltas.extend(d);
                }
            }
        }
        if !deltas.is_empty() {
            super::super::real::view_at_apply_named_deltas(&deltas);
        }
    }
    drop((nulls, dev));
    if let Some(global) = GLOBAL.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        for (first, count) in ready {
            merge_release(&mut global.free, first, count);
        }
        GLOBAL_DRAIN_SEQ.fetch_add(1, Release);
    }
}

pub(super) struct PublishLease {
    pub(super) sampler: bool,
    pub(super) range: (u32, u32),
}

pub(super) struct PublishRangeLease {
    pub(super) sampler: bool,
    pub(super) ranges: Vec<(u32, u32)>,
}

impl Drop for PublishRangeLease {
    fn drop(&mut self) {
        finish_global_leases(self.sampler, &self.ranges);
    }
}

impl Drop for PublishLease {
    fn drop(&mut self) {
        finish_global_leases(self.sampler, &[self.range]);
    }
}

/// Released descriptor range in `GLOBAL` or `GLOBAL_SAMPLER` awaiting active GPU queues before
/// being returned to `free` (prevents overwriting shader-visible descriptors still read in flight).
pub(super) struct RetiredRange<F> {
    pub(super) first: u32,
    pub(super) count: u32,
    /// Fence marks across all live queues on the device (`None` = signal failed, keep held).
    pub(super) marks: Option<Vec<(F, u64)>>,
}

/// `UCL_INC_DESC_SWEEP=0` disables bounded incremental off-lock descriptor sweeps and reverts to
/// full synchronous drains on entry (default ON).
pub(super) fn inc_desc_sweep_enabled_for(env: Option<&str>) -> bool {
    match env.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) | None => true,
    }
}

pub(in crate::hle::d3d12x) fn inc_desc_sweep_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| inc_desc_sweep_enabled_for(std::env::var("UCL_INC_DESC_SWEEP").ok().as_deref()))
}

/// Non-blocking RAII guard over an `AtomicBool` sweep flag so concurrent callers never stall
/// waiting for another thread's background/incremental sweep and unwinds always clear the flag.
pub(super) struct SweepGuard<'a> {
    flag: &'a AtomicBool,
}

impl<'a> SweepGuard<'a> {
    pub(super) fn try_acquire(flag: &'a AtomicBool) -> Option<Self> {
        flag.compare_exchange(false, true, Acquire, Relaxed)
            .ok()
            .map(|_| Self { flag })
    }
}

impl Drop for SweepGuard<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Release);
    }
}

/// Bounded per-pass incremental sweep budget: `ceil(allocated_units / 4)` (at least 1 whenever
/// `pending_len > 0`), clamped to `pending_len`.
pub(super) fn incremental_sweep_budget(allocated_units: usize, pending_len: usize) -> usize {
    if pending_len == 0 {
        return 0;
    }
    allocated_units.div_ceil(4).max(1).min(pending_len)
}

/// Pop up to `max_ranges` (or all if `None`) retired ranges whose queue fences have all
/// completed, returning `(ready_ranges, retired_marks)` in flat append-only vectors so callers
/// drop extracted COM fence refs strictly outside all locks. A `None` entry (failed signal) stays
/// quarantined without wedging subsequent healthy ranges.
pub(super) fn pop_ready_ranges_extracting<F>(
    retired: &mut VecDeque<RetiredRange<F>>,
    max_ranges: Option<usize>,
    mut completed: impl FnMut(&F) -> u64,
) -> (Vec<(u32, u32)>, Vec<Vec<(F, u64)>>) {
    let limit = max_ranges.unwrap_or(usize::MAX);
    if limit == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut ready = Vec::new();
    let mut retired_marks = Vec::new();
    let mut kept = VecDeque::new();
    while ready.len() < limit {
        let Some(r) = retired.pop_front() else { break };
        match r.marks.as_ref() {
            Some(m) if m.iter().all(|(f, v)| completed(f) >= *v) => {
                ready.push((r.first, r.count));
                if let Some(m) = r.marks {
                    if !m.is_empty() {
                        retired_marks.push(m);
                    }
                }
            }
            None => kept.push_back(r),
            Some(_) => {
                kept.push_back(r);
                break;
            }
        }
    }
    while let Some(r) = kept.pop_back() {
        retired.push_front(r);
    }
    (ready, retired_marks)
}

/// Pop retired ranges whose queue fences have all completed. A `None` entry (failed signal) stays
/// quarantined without wedging subsequent healthy ranges.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn pop_ready_ranges<F>(
    retired: &mut VecDeque<RetiredRange<F>>,
    completed: impl FnMut(&F) -> u64,
) -> Vec<(u32, u32)> {
    pop_ready_ranges_extracting(retired, None, completed).0
}

struct RetainedFences(Vec<ID3D12Fence>);

// D3D12 fences are free-threaded; accessed only under RETAINED_IN_FLIGHT_FENCES lock.
unsafe impl Send for RetainedFences {}

/// Fresh per-queue fences already signalled to `1` on a queue whose caller no longer keeps them
/// alive (e.g. a partial signal failure during descriptor-heap retirement, or a superseded-texture
/// unmap cancelled by `remap_if_unmapped`). Kept alive until `fence_completed(f) >= 1` so D3D12
/// never destroys a fence with a `Signal` still in flight on the GPU.
static RETAINED_IN_FLIGHT_FENCES: Mutex<RetainedFences> = Mutex::new(RetainedFences(Vec::new()));
static HAS_RETAINED_IN_FLIGHT_FENCES: AtomicBool = AtomicBool::new(false);
static RETAINED_FENCE_SWEEP_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static GLOBAL_RETIRED: AtomicBool = AtomicBool::new(false);
/// Non-blocking guard for incremental off-lock `GLOBAL.retired` sweeps so concurrent `slot()` /
/// `release_global()` callers skip instead of stalling when a sweep is already active.
pub(super) static GLOBAL_SWEEP_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Serialises `GLOBAL.retired` drains across `fill_nulls` and `merge_release` so concurrent
/// `slot()` / `publish_range()` callers cannot miss ranges popped from `GLOBAL.retired` before
/// they reach `GLOBAL.free`. Blocking full drains (`drain_global_retired` /
/// `drain_global_retired_since`) wait on `lock()`, whereas the non-blocking incremental path
/// (`try_drain_global_retired_incremental`) uses `try_lock()` and skips immediately when busy.
/// Lock order: `GLOBAL_DRAIN` -> `SLOT_WRITES` -> `GLOBAL` (never held alongside `HEAPS`).
pub(super) static GLOBAL_DRAIN: Mutex<()> = Mutex::new(());
/// Incremented under `GLOBAL` whenever descriptors are merged back into `GLOBAL.free`.
pub(super) static GLOBAL_DRAIN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn retain_in_flight_fences(fences: Vec<ID3D12Fence>) {
    if fences.is_empty() {
        return;
    }
    let mut g = RETAINED_IN_FLIGHT_FENCES.lock().unwrap();
    g.0.extend(fences);
    HAS_RETAINED_IN_FLIGHT_FENCES.store(true, Release);
}

/// Non-blocking hot-path wrapper around `sweep_retained_in_flight_fences` so concurrent threads
/// skip instead of cloning and polling the same in-flight fences simultaneously.
pub(super) unsafe fn try_sweep_retained_in_flight_fences() {
    if !HAS_RETAINED_IN_FLIGHT_FENCES.load(Acquire) {
        return;
    }
    let _guard = if inc_desc_sweep_enabled() {
        match SweepGuard::try_acquire(&RETAINED_FENCE_SWEEP_ACTIVE) {
            Some(g) => Some(g),
            None => return,
        }
    } else {
        None
    };
    sweep_retained_in_flight_fences();
}

pub(in crate::hle::d3d12x) unsafe fn sweep_retained_in_flight_fences() {
    if !HAS_RETAINED_IN_FLIGHT_FENCES.load(Acquire) {
        return;
    }
    let snapshot: Vec<ID3D12Fence> = {
        let g = RETAINED_IN_FLIGHT_FENCES.lock().unwrap();
        if g.0.is_empty() {
            HAS_RETAINED_IN_FLIGHT_FENCES.store(false, Release);
            return;
        }
        g.0.clone()
    };
    let completed: Vec<usize> = snapshot
        .iter()
        .filter(|f| super::super::real::fence_completed(f) >= 1)
        .map(|f| f.as_raw() as usize)
        .collect();
    if completed.is_empty() {
        drop(snapshot);
        return;
    }
    let gone: Vec<ID3D12Fence> = {
        let mut g = RETAINED_IN_FLIGHT_FENCES.lock().unwrap();
        let mut kept = Vec::with_capacity(g.0.len());
        let mut done = Vec::new();
        for f in g.0.drain(..) {
            if completed.contains(&(f.as_raw() as usize)) {
                done.push(f);
            } else {
                kept.push(f);
            }
        }
        HAS_RETAINED_IN_FLIGHT_FENCES.store(!kept.is_empty(), Release);
        g.0 = kept;
        done
    };
    drop(gone);
    drop(snapshot);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn has_retained_in_flight_fence_for_test(raw: usize) -> bool {
    RETAINED_IN_FLIGHT_FENCES
        .lock()
        .unwrap()
        .0
        .iter()
        .any(|f| f.as_raw() as usize == raw)
}

/// Match and deduplicate queues in `queues` belonging to `dev_raw`, allocating one fresh fence
/// (value `1` when signalled) per matching queue. Returning indices into `queues` lets callers
/// keep ownership of `queues` and hand every reference to `present::drop_later` outside all locks.
pub(in crate::hle::d3d12x) unsafe fn prepare_device_queue_fences_with<F>(
    queues: &[ID3D12CommandQueue],
    dev_raw: *mut std::ffi::c_void,
    mut make_fence: impl FnMut() -> Option<F>,
) -> Option<Vec<(usize, F)>> {
    let mut seen = std::collections::HashSet::new();
    let mut matching = Vec::new();
    for (idx, q) in queues.iter().enumerate() {
        if !seen.insert(q.as_raw() as usize) {
            continue;
        }
        let mut qdev: Option<ID3D12Device> = None;
        if q.GetDevice(&mut qdev).is_ok() && qdev.as_ref().is_some_and(|d| d.as_raw() == dev_raw) {
            matching.push(idx);
        }
    }
    let mut prepared = Vec::with_capacity(matching.len());
    for idx in matching {
        prepared.push((idx, make_fence()?));
    }
    Some(prepared)
}

/// Signal each `(queue_index, fence)` in `prepared` with `1` outside locks and pass all queue
/// references in `queues` to `drop_queues` on every path. Returns `Ok(marks)` if every signal
/// succeeded, or `Err(signaled_fences)` with any fences already signalled before a failure.
pub(super) unsafe fn signal_prepared_queue_fences_with<F>(
    queues: Vec<ID3D12CommandQueue>,
    prepared: Vec<(usize, F)>,
    mut signal_fn: impl FnMut(&ID3D12CommandQueue, &F, u64) -> bool,
    drop_queues: impl FnOnce(Vec<ID3D12CommandQueue>),
) -> Result<Vec<(F, u64)>, Vec<F>> {
    let mut marks = Vec::with_capacity(prepared.len());
    let mut failed = false;
    for (idx, fence) in prepared {
        if !signal_fn(&queues[idx], &fence, 1) {
            failed = true;
            break;
        }
        marks.push((fence, 1));
    }
    drop_queues(queues);
    if failed {
        Err(marks.into_iter().map(|(f, _)| f).collect())
    } else {
        Ok(marks)
    }
}

/// Signal each prepared fresh per-queue fence with `1` via `native_queue_signal` and release all
/// queue references through `present::drop_later`.
pub(in crate::hle::d3d12x) unsafe fn signal_prepared_queue_fences(
    queues: Vec<ID3D12CommandQueue>,
    prepared: Vec<(usize, ID3D12Fence)>,
) -> Result<Vec<(ID3D12Fence, u64)>, Vec<ID3D12Fence>> {
    signal_prepared_queue_fences_with(
        queues,
        prepared,
        |q, f, v| super::super::real::native_queue_signal(q, f, v).is_ok(),
        super::super::present::drop_later,
    )
}

/// Signal every queue in `all_queues` belonging to `dev_raw` with a fresh fence per queue
/// (value `1`), holding no module lock across `Signal` so concurrent callers cannot block each
/// other or rewind a shared fence out of order. Every queue reference in `all_queues` is passed to
/// `drop_queues` (`present::drop_later`) outside all locks on every path; on a partial signal
/// failure, already-signalled fences are handed to `retain_in_flight` and `None` is returned so
/// the released descriptor range stays quarantined.
pub(super) unsafe fn signal_queues_with<F>(
    all_queues: Vec<ID3D12CommandQueue>,
    dev_raw: *mut std::ffi::c_void,
    make_fence: impl FnMut() -> Option<F>,
    signal_fn: impl FnMut(&ID3D12CommandQueue, &F, u64) -> bool,
    retain_in_flight: impl FnOnce(Vec<F>),
    drop_queues: impl FnOnce(Vec<ID3D12CommandQueue>),
) -> Option<Vec<(F, u64)>> {
    let Some(prepared) = prepare_device_queue_fences_with(&all_queues, dev_raw, make_fence) else {
        drop_queues(all_queues);
        return None;
    };
    match signal_prepared_queue_fences_with(all_queues, prepared, signal_fn, drop_queues) {
        Ok(marks) => Some(marks),
        Err(signaled) => {
            if !signaled.is_empty() {
                retain_in_flight(signaled);
            }
            None
        }
    }
}

/// Signal every known live title queue belonging to `dev` (called outside `GLOBAL`,
/// `GLOBAL_SAMPLER`, `HEAPS`, and `SLOT_WRITES`) with a fresh fence per queue (value `1`).
/// Returns `Some(vec![])` when no live queues exist for `dev`, or `None` if fence creation or
/// signaling fails so released descriptor ranges stay safely quarantined.
pub(super) unsafe fn signal_live_queues_for(dev: &ID3D12Device) -> Option<Vec<(ID3D12Fence, u64)>> {
    try_sweep_retained_in_flight_fences();
    signal_queues_with(
        super::super::present::known_queues_held(),
        dev.as_raw(),
        || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
        |q, f, v| super::super::real::native_queue_signal(q, f, v).is_ok(),
        retain_in_flight_fences,
        super::super::present::drop_later,
    )
}

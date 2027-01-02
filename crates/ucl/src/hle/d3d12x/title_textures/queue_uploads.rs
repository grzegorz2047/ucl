//! Uploads on UCL's queues: batches, the bytes in flight, reclaiming what has finished.
use super::*;

/// bytes and textures of one batch at most: a batch's upload buffer is kept at its size, and each GPU
/// copy list stays short enough for the 2 s a driver gives one, when thousands of small textures
/// stream at once
pub(super) const BATCH_BYTES: usize = 32 << 20;
pub(super) const BATCH_ITEMS: usize = 256;

/// Resolve effective pressure for texture upload batch sizing: keep full `BATCH_BYTES` (32 MiB)
/// on native Windows unless available host physical RAM is genuinely low (`< 512 MiB`,
/// `vram::host_phys_low()`), while honoring DXGI memory-governor pressure on Wine/PS5.
pub(super) fn effective_batch_pressure(
    under_wine: bool,
    host_phys_low: bool,
    governor_level: super::super::governor::Level,
) -> super::super::governor::Level {
    if !under_wine && !host_phys_low {
        super::super::governor::Level::Green
    } else {
        governor_level
    }
}

/// Whether another upload `(next_dev, next_bytes)` still fits in the current batch of
/// `picked_count` textures totalling `picked_bytes` on `batch_dev`. An empty batch always takes
/// its first upload (even if larger than `BATCH_BYTES`) so progress is guaranteed.
#[cfg(test)]
pub(super) fn batch_fits(picked_count: usize, picked_bytes: usize, batch_dev: usize, next_dev: usize, next_bytes: usize) -> bool {
    let pressure = effective_batch_pressure(
        crate::util::under_wine(),
        super::super::vram::host_phys_low(),
        super::super::governor::level(),
    );
    batch_fits_at(picked_count, picked_bytes, batch_dev, next_dev, next_bytes, pressure)
}

pub(super) fn batch_fits_at(
    picked_count: usize, picked_bytes: usize, batch_dev: usize, next_dev: usize,
    next_bytes: usize, pressure: super::super::governor::Level,
) -> bool {
    use super::super::governor::Level;
    let limit = match pressure {
        Level::Green => BATCH_BYTES,
        Level::Soft => 24 << 20,
        Level::Hard => 16 << 20,
        Level::Critical => 8 << 20,
    };
    picked_count == 0
        || (picked_count < BATCH_ITEMS
            && next_dev == batch_dev
            && picked_bytes.saturating_add(next_bytes) <= limit)
}

#[test]
fn dmem_batches_shrink_before_allocating_and_allow_single_oversize_upload() {
    use super::super::governor::Level::*;
    for (level, mb) in [(Green, 32), (Soft, 24), (Hard, 16), (Critical, 8)] {
        assert!(batch_fits_at(0, 0, 0, 1, 128 << 20, level));
        assert!(batch_fits_at(1, 1 << 20, 1, 1, (mb - 1) << 20, level));
        assert!(!batch_fits_at(1, 1 << 20, 1, 1, mb << 20, level));
        assert!(!batch_fits_at(1, 1, 1, 2, 1, level));
    }
    assert_eq!(effective_batch_pressure(false, false, Critical), Green);
    assert_eq!(effective_batch_pressure(false, true, Hard), Hard);
    assert_eq!(effective_batch_pressure(true, false, Critical), Critical);
}

pub(super) struct QueueUploads {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) in_flight: std::collections::VecDeque<(u64, texture_upload::Job)>,
    pub(super) bytes: u64,
    pub(super) peak_bytes: u64,
}

unsafe impl Send for QueueUploads {}

impl Drop for QueueUploads {
    fn drop(&mut self) {
        let n = self.in_flight.len();
        if n > 0 {
            IN_FLIGHT_JOBS.fetch_sub(n, Ordering::Release);
        }
        if self.bytes > 0 {
            IN_FLIGHT_BYTES_LIVE.fetch_sub(self.bytes, Ordering::Release);
            self.bytes = 0;
        }
    }
}

/// Total number of upload `Job`s currently held across all queues in `ON_QUEUE`. Fast-paths
/// `reclaim_completed_to_free` with a single atomic load when idle.
static IN_FLIGHT_JOBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Total `UPLOAD` buffer bytes currently held in flight across all queues in `ON_QUEUE`
/// (lock-free read for `memory_report`'s `"texture upload staging"` row).
static IN_FLIGHT_BYTES_LIVE: AtomicU64 = AtomicU64::new(0);
/// Peak total `UPLOAD` buffer bytes observed simultaneously in flight across all queues.
static IN_FLIGHT_BYTES_PEAK: AtomicU64 = AtomicU64::new(0);

/// Host available physical RAM threshold (`1 GiB`) below which pressure-aware soft-cap
/// backpressure uses a longer bounded event wait (`20 ms` vs `4 ms`) to keep staging near
/// `soft_cap`.
const SOFT_CAP_LOW_HOST_RAM_BYTES: u64 = 1 << 30;
const SOFT_CAP_WAIT_MS_NORMAL: u32 = 4;
const SOFT_CAP_WAIT_MS_LOW_RAM: u32 = 20;
const HARD_CAP_WAIT_MS: u32 = 10_000;
const STAGING_TELEMETRY_INTERVAL_MS: u64 = 5_000;
const STAGING_TELEMETRY_WAIT_INTERVAL_MS: u64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BackpressureSnapshot {
    soft_waits: u64,
    soft_timeouts: u64,
    hard_waits: u64,
    hard_timeouts: u64,
}

struct BackpressureCounters {
    soft_waits: AtomicU64,
    soft_timeouts: AtomicU64,
    hard_waits: AtomicU64,
    hard_timeouts: AtomicU64,
}

impl BackpressureCounters {
    const fn new() -> Self {
        Self {
            soft_waits: AtomicU64::new(0),
            soft_timeouts: AtomicU64::new(0),
            hard_waits: AtomicU64::new(0),
            hard_timeouts: AtomicU64::new(0),
        }
    }

    fn record_wait_result(&self, is_hard: bool, res: &Result<(), crate::gpu::fence::FenceError>) {
        let timed_out = matches!(res, Err(crate::gpu::fence::FenceError::Timeout(_)));
        if is_hard {
            self.hard_waits.fetch_add(1, Ordering::Relaxed);
            if timed_out {
                self.hard_timeouts.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            self.soft_waits.fetch_add(1, Ordering::Relaxed);
            if timed_out {
                self.soft_timeouts.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn snapshot(&self) -> BackpressureSnapshot {
        BackpressureSnapshot {
            soft_waits: self.soft_waits.load(Ordering::Relaxed),
            soft_timeouts: self.soft_timeouts.load(Ordering::Relaxed),
            hard_waits: self.hard_waits.load(Ordering::Relaxed),
            hard_timeouts: self.hard_timeouts.load(Ordering::Relaxed),
        }
    }
}

static BACKPRESSURE: BackpressureCounters = BackpressureCounters::new();
static HARD_WAIT_WARNS: AtomicU64 = AtomicU64::new(0);
static STAGING_TELEMETRY_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static LAST_STAGING_TELEMETRY_MS: AtomicU64 = AtomicU64::new(0);

fn should_emit_staging_telemetry(last_ms: &AtomicU64, now_ms: u64, wait_occurred: bool) -> bool {
    let min_interval = if wait_occurred {
        STAGING_TELEMETRY_WAIT_INTERVAL_MS
    } else {
        STAGING_TELEMETRY_INTERVAL_MS
    };
    let prev = last_ms.load(Ordering::Relaxed);
    let due = if prev == 0 {
        wait_occurred || now_ms >= min_interval
    } else {
        now_ms.saturating_sub(prev) >= min_interval
    };
    if !due {
        return false;
    }
    last_ms
        .compare_exchange(prev, now_ms.max(1), Ordering::AcqRel, Ordering::Relaxed)
        .is_ok()
}

fn maybe_log_staging_telemetry(
    queue_key: usize,
    queue_bytes: u64,
    queue_peak: u64,
    live_bytes: u64,
    soft_cap: u64,
    hard_cap: u64,
    wait_occurred: bool,
) {
    let now_ms = STAGING_TELEMETRY_EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    if !should_emit_staging_telemetry(&LAST_STAGING_TELEMETRY_MS, now_ms, wait_occurred) {
        return;
    }
    let snap = BACKPRESSURE.snapshot();
    let live_peak = IN_FLIGHT_BYTES_PEAK.load(Ordering::Relaxed);
    crate::xlog_info!(
        "D3D12.X: texture upload staging queue={queue_key:#x} q_mib={} q_peak_mib={} live_mib={} live_peak_mib={} soft_cap_mib={} hard_cap_mib={} soft_waits={} soft_timeouts={} hard_waits={} hard_timeouts={}",
        queue_bytes >> 20,
        queue_peak >> 20,
        live_bytes >> 20,
        live_peak >> 20,
        soft_cap >> 20,
        hard_cap >> 20,
        snap.soft_waits,
        snap.soft_timeouts,
        snap.hard_waits,
        snap.hard_timeouts,
    );
}

/// Total `UPLOAD` staging buffer bytes currently in flight across all tracked queues.
pub(in crate::hle::d3d12x) fn in_flight_upload_bytes() -> u64 {
    IN_FLIGHT_BYTES_LIVE.load(Ordering::Acquire)
}

#[cfg(test)]
pub(super) fn in_flight_jobs_for_test() -> usize {
    IN_FLIGHT_JOBS.load(Ordering::Acquire)
}

pub(super) type QueueUploadState = Arc<Mutex<Option<QueueUploads>>>;

/// Queue-local serialization for upload retirement. The registry is held only long enough to
/// acquire a strong state lease; driver calls and waits on one title queue do not block another.
pub(super) static ON_QUEUE: Mutex<BTreeMap<usize, QueueUploadState>> = Mutex::new(BTreeMap::new());

pub(super) fn queue_upload_state(key: usize) -> QueueUploadState {
    Arc::clone(
        ON_QUEUE
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(None))),
    )
}

/// Drop completed uploads cached for a retired title queue after releasing the cache and queue
/// locks, and what it waited for of UCL's own uploads (a queue made later at the same address has
/// waited for none of them).
pub(in crate::hle::d3d12x) fn forget_queue(id: super::super::present::QueueId) {
    let raw = id.raw();
    let gone = ON_QUEUE.lock().unwrap().remove(&raw);
    if let Some(state) = gone {
        let taken = state.lock().unwrap().take();
        drop(taken);
    }
    OWN_WAITED.lock().unwrap().remove(&raw);
    let known: Vec<texture_upload::Known> = {
        let t = TEXTURES.lock().unwrap();
        t.by_res.values().chain(t.shadowed.values()).map(|e| Arc::clone(&e.known)).collect()
    };
    for k in &known {
        texture_upload::forget_queue(k, raw);
    }
}

/// upload buffers the GPU has not read yet, before a submit waits for it: a moment past the first,
/// in earnest past the second (a title's queue can stand at a wait that another submit ends)
pub(super) const IN_FLIGHT_BYTES: u64 = 512 << 20;
pub(super) const IN_FLIGHT_MAX: u64 = 2 << 30;
/// Tighter in-flight upload caps under Wine so streaming bursts recycle completed UPLOAD buffers
/// promptly instead of piling up hundreds of MiB in unified memory.
pub(super) const WINE_IN_FLIGHT_BYTES: u64 = 64 << 20;
pub(super) const WINE_IN_FLIGHT_MAX: u64 = 256 << 20;

pub(super) fn in_flight_caps_for(under_wine: bool) -> (u64, u64) {
    if under_wine { (WINE_IN_FLIGHT_BYTES, WINE_IN_FLIGHT_MAX) } else { (IN_FLIGHT_BYTES, IN_FLIGHT_MAX) }
}

/// Return all GPU-completed in-flight upload jobs across tracked queues to `texture_upload::FREE`
/// without waiting, dropping their retained destination references outside `ON_QUEUE`, per-queue
/// `slot`, and `FREE`. Fast-paths on a single atomic load when no jobs are in flight.
pub(in crate::hle::d3d12x) unsafe fn reclaim_completed_to_free() {
    if IN_FLIGHT_JOBS.load(Ordering::Acquire) == 0 {
        return;
    }
    let states: Vec<QueueUploadState> = ON_QUEUE.lock().unwrap().values().cloned().collect();
    let mut retired = Vec::new();
    for state in states {
        let Ok(mut slot) = state.try_lock() else { continue };
        if let Some(q) = slot.as_mut() {
            retired.extend(reclaim(q, u64::MAX, 0));
        }
    }
    retired.into_iter().for_each(texture_upload::give_back);
}

/// Drop all GPU-completed in-flight upload jobs across every tracked queue without returning them
/// to `texture_upload::FREE`. Uses `try_lock()` per queue so callers already holding a queue slot
/// (such as `texture_upload::take` under OOM pressure) never deadlock.
pub(in crate::hle::d3d12x) unsafe fn reclaim_completed_uploads() -> u64 {
    let states: Vec<QueueUploadState> = ON_QUEUE.lock().unwrap().values().cloned().collect();
    let mut retired = Vec::new();
    for state in states {
        let Ok(mut slot) = state.try_lock() else { continue };
        if let Some(q) = slot.as_mut() {
            retired.extend(reclaim(q, u64::MAX, 0));
        }
    }
    let bytes = retired.iter().map(|j| j.bytes).sum();
    drop(retired);
    bytes
}

pub(super) unsafe fn title_queue_for(dev: &ID3D12Device, title: Option<&ID3D12CommandQueue>) -> Option<ID3D12CommandQueue> {
    let q = title?;
    if !super::super::present::queue_accepts_internal_work(q.as_raw() as usize) {
        return None;
    }
    if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return None;
    }
    let mut qd: Option<ID3D12Device> = None;
    q.GetDevice(&mut qd).ok()?;
    (qd?.as_raw() == dev.as_raw()).then(|| q.clone())
}

/// Compute the bounded event-driven wait timeout (ms) for pressure-aware soft-cap backpressure
/// from cached available host physical RAM (`20 ms` when `< 1 GiB`, `4 ms` otherwise).
fn soft_cap_wait_ms_for(host_avail_phys: Option<u64>) -> u32 {
    if host_avail_phys.is_some_and(|avail| avail < SOFT_CAP_LOW_HOST_RAM_BYTES) {
        SOFT_CAP_WAIT_MS_LOW_RAM
    } else {
        SOFT_CAP_WAIT_MS_NORMAL
    }
}

/// Fence value of the oldest prefix of `(fence_val, job_bytes)` needed to bring `total_bytes`
/// down to or below `cap` (`None` if already `<= cap` or empty).
fn cap_wait_target(
    in_flight: impl IntoIterator<Item = (u64, u64)>,
    total_bytes: u64,
    cap: u64,
) -> Option<u64> {
    if total_bytes <= cap {
        return None;
    }
    let mut remaining = total_bytes;
    let mut target = None;
    for (v, job_bytes) in in_flight {
        remaining = remaining.saturating_sub(job_bytes);
        target = Some(v);
        if remaining <= cap {
            break;
        }
    }
    target
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackpressureTier {
    Soft,
    Hard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackpressureWait {
    Soft { target_val: u64, wait_ms: u32 },
    Hard { target_val: u64, wait_ms: u32 },
}

/// Choose the backpressure tier and oldest fence prefix needed to return `total_bytes` at or
/// below the crossed cap (`None` if `total_bytes <= soft_cap` or `in_flight` is empty).
fn plan_cap_wait_target(
    in_flight: impl IntoIterator<Item = (u64, u64)>,
    total_bytes: u64,
    soft_cap: u64,
    hard_cap: u64,
) -> Option<(BackpressureTier, u64)> {
    if total_bytes > hard_cap {
        cap_wait_target(in_flight, total_bytes, hard_cap).map(|v| (BackpressureTier::Hard, v))
    } else if total_bytes > soft_cap {
        cap_wait_target(in_flight, total_bytes, soft_cap).map(|v| (BackpressureTier::Soft, v))
    } else {
        None
    }
}

/// Resolve the concrete event-driven wait timeout for a planned backpressure wait outside `slot`.
fn resolve_backpressure_wait(
    tier: BackpressureTier,
    target_val: u64,
    host_avail_phys: Option<u64>,
) -> BackpressureWait {
    match tier {
        BackpressureTier::Soft => BackpressureWait::Soft {
            target_val,
            wait_ms: soft_cap_wait_ms_for(host_avail_phys),
        },
        BackpressureTier::Hard => BackpressureWait::Hard {
            target_val,
            wait_ms: HARD_CAP_WAIT_MS,
        },
    }
}

/// The uploads of `q` the GPU is done with, oldest first, and, while more than `cap` bytes are in
/// flight, the older ones as it gets done with them, for up to `wait_ms`. The caller gives them
/// back (`texture_upload::give_back`) once it no longer holds the queue's state.
pub(super) unsafe fn reclaim(q: &mut QueueUploads, cap: u64, wait_ms: u64) -> Vec<texture_upload::Job> {
    let mut retired = Vec::new();
    let mut reclaimed_bytes = 0u64;
    let start = std::time::Instant::now();
    while let Some(&(v, _)) = q.in_flight.front() {
        let completed = super::super::real::fence_completed(&q.fence);
        // As in gpu::fence::completed_value, UINT64_MAX reports device removal.
        // Leave unconfirmed jobs with the queue for teardown, never in FREE.
        if completed == u64::MAX {
            break;
        }
        if completed < v {
            if q.bytes <= cap || start.elapsed().as_millis() as u64 >= wait_ms {
                break;
            }
            // (no event: a wait that gives up would leave its registration behind)
            std::thread::sleep(std::time::Duration::from_micros(500));
            continue;
        }
        let Some((_, job)) = q.in_flight.pop_front() else { break };
        q.bytes -= job.bytes;
        reclaimed_bytes += job.bytes;
        retired.push(job);
    }
    if !retired.is_empty() {
        IN_FLIGHT_JOBS.fetch_sub(retired.len(), Ordering::Release);
        IN_FLIGHT_BYTES_LIVE.fetch_sub(reclaimed_bytes, Ordering::Release);
    }
    retired
}

/// The queue a submit's uploads go to, by device, and the one it waits for first.
pub(super) struct Target {
    /// the title's queue, when they go to it
    title: Option<(usize, usize)>,
}

impl Target {
    /// (the queue, the one it has waited for) of uploads for `device`; 0: none.
    pub(super) fn on(&self, device: usize) -> (usize, usize) {
        let own = QUEUES.lock().unwrap().get(&device).map_or(0, |q| q.as_raw() as usize);
        match self.title {
            Some((q, d)) if d == device => (q, own),
            _ => (own, 0),
        }
    }
}

pub(super) unsafe fn upload_target(title: Option<&ID3D12CommandQueue>) -> Target {
    let of = |q: &ID3D12CommandQueue| {
        if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return None;
        }
        let mut dev: Option<ID3D12Device> = None;
        q.GetDevice(&mut dev).ok()?;
        Some((q.as_raw() as usize, dev?.as_raw() as usize))
    };
    Target { title: title.and_then(of) }
}

/// textures with something to send again (`texture_upload::sent`)
pub(super) static AGAIN: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());

/// Per-item rebind & retry-debt state carried from upload planning (`upload_rounds.rs`) through
/// [`submit_on_planned`] so any `vram::rebind_target_phys` triggered inside
/// `vram::before_execute_for_upload` replans the affected item before `submit_prepared`, newly
/// GPU-written items have stale CPU copies suppressed while preserving original batch indices,
/// and any failed submit restores consumed `Levels::owed` retry debt only for non-GPU-written items.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) struct PlannedUploadItem {
    /// Registration key in `title_textures::TEXTURES` (placeholder raw pointer for deferred textures).
    pub(in crate::hle::d3d12x) title_key: usize,
    /// Backing resource key in `vram::Pages` (`upload_res.as_raw() as usize`).
    pub(in crate::hle::d3d12x) real_key: usize,
    /// Per-resource `vram` rebind generation observed at planning time.
    pub(in crate::hle::d3d12x) planned_rebind_gen: u64,
    /// `Levels::owed` / newly mapped mip levels consumed during planning (plus any consumed during
    /// post-rebind replanning) so a failed submit restores retry debt cleanly without losing them.
    pub(in crate::hle::d3d12x) consumed_owed_levels: Vec<u32>,
    /// Set once live validation observes that this entry became GPU-written (or non-CPU-backed)
    /// before final submit: suppresses all stale CPU copies and retry-debt restoration while
    /// preserving its original batch index for sibling receipts, failures, and SRV unclamps.
    pub(in crate::hle::d3d12x) suppressed_gpu_written: bool,
}

impl PlannedUploadItem {
    /// Maximum post-rebind replan rounds before failing closed on sustained VRAM remap churn so
    /// stale copies are never submitted and non-GPU-written items retain retry debt.
    pub(in crate::hle::d3d12x) const MAX_REBIND_REPLAN_ROUNDS: usize = 4;
    pub(in crate::hle::d3d12x) const MAX_VRAM_ORDER_RETRIES: usize = 3;

    /// Suppress any pending stale CPU copy on an item that became GPU-written before final submit,
    /// clearing both changed byte ranges and mapped mip mask (so 2D/array/3D uploads emit zero
    /// copies) and dropping consumed `Levels::owed` retry debt while preserving its batch index.
    /// Returns `true` if this call cleared remaining copy state or newly marked the item suppressed.
    pub(in crate::hle::d3d12x) fn suppress_gpu_written_item(
        changed: &mut Option<Vec<(usize, usize)>>,
        mapped_levels: &mut Option<u64>,
        meta: &mut PlannedUploadItem,
    ) -> bool {
        let modified = !meta.suppressed_gpu_written
            || changed.as_ref().is_none_or(|v| !v.is_empty())
            || *mapped_levels != Some(0)
            || !meta.consumed_owed_levels.is_empty();
        meta.suppressed_gpu_written = true;
        meta.consumed_owed_levels.clear();
        *changed = Some(Vec::new());
        *mapped_levels = Some(0);
        modified
    }

    /// Pure/injectable entry point over [`converge_and_submit_upload_batch_core`] so unit tests
    /// can inject multi-round remaps and live GPU-written transitions and assert directly on the
    /// final recorded copy destinations with original batch indices preserved.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::hle::d3d12x) fn plan_and_converge_upload_batch_with<T>(
        item_plans: &mut [(Option<Vec<(usize, usize)>>, Option<u64>)],
        planned: &mut [PlannedUploadItem],
        batch_rebind_gen: u64,
        mut before_execute_hook: impl FnMut(usize),
        rebind_gen_fn: impl FnMut() -> u64,
        mut delta_fn: impl FnMut(usize, u64) -> super::super::vram::ReboundUploadDelta,
        gpu_written_fn: impl FnMut(usize) -> bool,
        mut merge_levels_fn: impl FnMut(usize, Option<Vec<(usize, usize)>>, &[u32]) -> Option<Vec<(usize, usize)>>,
        mut record_copies_fn: impl FnMut(&[(usize, Option<Vec<(usize, usize)>>, Option<u64>)]) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        converge_and_submit_upload_batch_core(
            item_plans,
            planned,
            batch_rebind_gen,
            |attempt| {
                before_execute_hook(attempt);
                true
            },
            rebind_gen_fn,
            gpu_written_fn,
            |plans, planned, gpu_written| {
                for ((changed, mapped_levels), meta) in plans.iter_mut().zip(planned.iter_mut()) {
                    if meta.suppressed_gpu_written || gpu_written(meta.title_key) {
                        let _ = PlannedUploadItem::suppress_gpu_written_item(changed, mapped_levels, meta);
                    }
                }
            },
            |plans, planned, gpu_written| {
                for (orig_idx, ((changed, mapped_levels), meta)) in
                    plans.iter_mut().zip(planned.iter_mut()).enumerate()
                {
                    let is_gpu = meta.suppressed_gpu_written || gpu_written(meta.title_key);
                    let delta = if is_gpu {
                        super::super::vram::ReboundUploadDelta::Unchanged
                    } else {
                        delta_fn(meta.real_key, meta.planned_rebind_gen)
                    };
                    let _ = apply_rebound_delta_to_plan(
                        changed,
                        mapped_levels,
                        meta,
                        is_gpu,
                        delta,
                        |cur, owed| merge_levels_fn(orig_idx, cur, owed),
                    );
                }
            },
            |plans, planned, expected_gen, rebind_gen, gpu_written| {
                let active: Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)> = plans
                    .iter()
                    .zip(planned.iter())
                    .enumerate()
                    .filter_map(|(orig_idx, ((changed, mapped_levels), meta))| {
                        (!meta.suppressed_gpu_written).then(|| (orig_idx, changed.clone(), *mapped_levels))
                    })
                    .collect();
                if active.is_empty() {
                    return SubmitStep::Submitted(None);
                }
                if rebind_gen() != expected_gen {
                    return SubmitStep::RebindAdvanced;
                }
                if planned
                    .iter()
                    .any(|meta| !meta.suppressed_gpu_written && gpu_written(meta.title_key))
                {
                    return SubmitStep::NewlyGpuWritten;
                }
                match record_copies_fn(&active) {
                    Ok(res) => SubmitStep::Submitted(Some(res)),
                    Err(err) => SubmitStep::Fatal(err),
                }
            },
            || None,
        )
    }

    /// Extended injectable convergence helper mirroring the exact two-stage validation in
    /// [`submit_prepared_on_queue_validated`] + [`texture_upload::submit_prepared_validated`]:
    /// validates under the upload slot before fill/record, invokes `after_record_before_turn_hook`
    /// (simulating a late cross-queue GPU write or physical rebind between record and queue turn),
    /// then re-validates right under the final queue turn strictly BEFORE invoking
    /// `execute_on_queue_fn`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::hle::d3d12x) fn plan_and_converge_upload_batch_with_turn_handoff<T>(
        item_plans: &mut [(Option<Vec<(usize, usize)>>, Option<u64>)],
        planned: &mut [PlannedUploadItem],
        batch_rebind_gen: u64,
        mut before_execute_hook: impl FnMut(usize),
        rebind_gen_fn: impl FnMut() -> u64,
        delta_fn: impl FnMut(usize, u64) -> super::super::vram::ReboundUploadDelta,
        gpu_written_fn: impl FnMut(usize) -> bool,
        merge_levels_fn: impl FnMut(usize, Option<Vec<(usize, usize)>>, &[u32]) -> Option<Vec<(usize, usize)>>,
        after_record_before_turn_hook: impl FnMut(usize, &[(usize, Option<Vec<(usize, usize)>>, Option<u64>)]),
        execute_on_queue_fn: impl FnMut(&[(usize, Option<Vec<(usize, usize)>>, Option<u64>)]) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        Self::plan_and_converge_upload_batch_with_vram_ordering(
            item_plans,
            planned,
            batch_rebind_gen,
            |attempt| {
                before_execute_hook(attempt);
                true
            },
            rebind_gen_fn,
            delta_fn,
            gpu_written_fn,
            merge_levels_fn,
            after_record_before_turn_hook,
            |_| true,
            execute_on_queue_fn,
        )
    }

    /// Extended injectable convergence helper mirroring the full production VRAM ordering checks
    /// in [`submit_on_planned`] (`before_execute_for_upload` returning `bool`) and
    /// [`submit_prepared_on_queue_validated`] (`verify_vram_ordered_for_submit_in_turn` strictly
    /// inside `queue_submit::with` before `pc_execute`), in addition to `rebind_gen` and live
    /// `gpu_written` checks.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::hle::d3d12x) fn plan_and_converge_upload_batch_with_vram_ordering<T>(
        item_plans: &mut [(Option<Vec<(usize, usize)>>, Option<u64>)],
        planned: &mut [PlannedUploadItem],
        batch_rebind_gen: u64,
        before_execute_hook: impl FnMut(usize) -> bool,
        rebind_gen_fn: impl FnMut() -> u64,
        mut delta_fn: impl FnMut(usize, u64) -> super::super::vram::ReboundUploadDelta,
        gpu_written_fn: impl FnMut(usize) -> bool,
        mut merge_levels_fn: impl FnMut(usize, Option<Vec<(usize, usize)>>, &[u32]) -> Option<Vec<(usize, usize)>>,
        mut after_record_before_turn_hook: impl FnMut(usize, &[(usize, Option<Vec<(usize, usize)>>, Option<u64>)]),
        mut verify_vram_in_turn_fn: impl FnMut(usize) -> bool,
        mut execute_on_queue_fn: impl FnMut(&[(usize, Option<Vec<(usize, usize)>>, Option<u64>)]) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        let mut record_attempt = 0usize;
        converge_and_submit_upload_batch_core(
            item_plans,
            planned,
            batch_rebind_gen,
            before_execute_hook,
            rebind_gen_fn,
            gpu_written_fn,
            |plans, planned, gpu_written| {
                for ((changed, mapped_levels), meta) in plans.iter_mut().zip(planned.iter_mut()) {
                    if meta.suppressed_gpu_written || gpu_written(meta.title_key) {
                        let _ = PlannedUploadItem::suppress_gpu_written_item(changed, mapped_levels, meta);
                    }
                }
            },
            |plans, planned, gpu_written| {
                for (orig_idx, ((changed, mapped_levels), meta)) in
                    plans.iter_mut().zip(planned.iter_mut()).enumerate()
                {
                    let is_gpu = meta.suppressed_gpu_written || gpu_written(meta.title_key);
                    let delta = if is_gpu {
                        super::super::vram::ReboundUploadDelta::Unchanged
                    } else {
                        delta_fn(meta.real_key, meta.planned_rebind_gen)
                    };
                    let _ = apply_rebound_delta_to_plan(
                        changed,
                        mapped_levels,
                        meta,
                        is_gpu,
                        delta,
                        |cur, owed| merge_levels_fn(orig_idx, cur, owed),
                    );
                }
            },
            |plans, planned, expected_gen, rebind_gen, gpu_written| {
                let active: Vec<(usize, Option<Vec<(usize, usize)>>, Option<u64>)> = plans
                    .iter()
                    .zip(planned.iter())
                    .enumerate()
                    .filter_map(|(orig_idx, ((changed, mapped_levels), meta))| {
                        (!meta.suppressed_gpu_written).then(|| (orig_idx, changed.clone(), *mapped_levels))
                    })
                    .collect();
                if active.is_empty() {
                    return SubmitStep::Submitted(None);
                }
                // Stage 1: early validation under upload slot before fill/record.
                if rebind_gen() != expected_gen {
                    return SubmitStep::RebindAdvanced;
                }
                if planned
                    .iter()
                    .any(|meta| !meta.suppressed_gpu_written && gpu_written(meta.title_key))
                {
                    return SubmitStep::NewlyGpuWritten;
                }
                // Stage 2: fill & record finished; inject late cross-queue race before queue turn.
                let attempt = record_attempt;
                record_attempt += 1;
                after_record_before_turn_hook(attempt, &active);
                // Stage 3: final validation strictly inside the queue turn before ExecuteCommandLists.
                if rebind_gen() != expected_gen {
                    return SubmitStep::RebindAdvanced;
                }
                if planned
                    .iter()
                    .any(|meta| !meta.suppressed_gpu_written && gpu_written(meta.title_key))
                {
                    return SubmitStep::NewlyGpuWritten;
                }
                if !verify_vram_in_turn_fn(attempt) {
                    return SubmitStep::VramUnordered;
                }
                match execute_on_queue_fn(&active) {
                    Ok(res) => SubmitStep::Submitted(Some(res)),
                    Err(err) => SubmitStep::Fatal(err),
                }
            },
            || None,
        )
    }

    /// Test-only multi-round runner over `upload_rounds::PendingRefusedUnclamps` and
    /// `upload_rounds::settle_batch_refused_unclamps` verifying deferred SRV unclamps survive
    /// whole-batch failures, per-item failures, GPU-written transitions, and address reuse.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(in crate::hle::d3d12x) fn simulate_refused_unclamp_rounds_for_test(
        rounds: &[(
            Vec<(usize, u64, Option<usize>, Option<u64>, bool)>,
            bool,
            Vec<usize>,
        )],
    ) -> (Vec<Vec<usize>>, usize) {
        let mut pending = PendingRefusedUnclamps::new();
        let mut enqueued_per_round = Vec::with_capacity(rounds.len());
        for (batch, batch_failed, failed_indices) in rounds {
            let mut planned = Vec::with_capacity(batch.len());
            let mut title_keys = Vec::with_capacity(batch.len());
            let mut generations = Vec::with_capacity(batch.len());
            let mut mapped_levels = Vec::with_capacity(batch.len());
            let mut refused_unclamp_keys = Vec::new();
            for (idx, &(title_key, reg_gen, fresh_key, mapped_mask, suppressed_gpu)) in batch.iter().enumerate() {
                let carried = pending.take_matching(title_key, reg_gen);
                if let Some(key) = fresh_key.or(carried) {
                    refused_unclamp_keys.push((idx, key));
                }
                planned.push(PlannedUploadItem {
                    title_key,
                    real_key: title_key,
                    planned_rebind_gen: 0,
                    consumed_owed_levels: Vec::new(),
                    suppressed_gpu_written: suppressed_gpu,
                });
                title_keys.push(title_key);
                generations.push(reg_gen);
                mapped_levels.push(mapped_mask);
            }
            let enqueued = settle_batch_refused_unclamps(
                &mut pending,
                &refused_unclamp_keys,
                &planned,
                &title_keys,
                &generations,
                &mapped_levels,
                *batch_failed,
                failed_indices,
            );
            enqueued_per_round.push(enqueued);
        }
        (enqueued_per_round, pending.len())
    }
}

fn is_entry_gpu_written_in_table(t: &Table, title_key: usize) -> bool {
    t.by_res
        .get(&title_key)
        .or_else(|| t.shadowed.get(&title_key))
        .is_some_and(|e| !e.cpu_backed || e.gpu_written)
}

pub(super) fn is_entry_gpu_written(title_key: usize) -> bool {
    let t = TEXTURES.lock().unwrap();
    is_entry_gpu_written_in_table(&t, title_key)
}

fn any_active_entry_gpu_written(planned: &[PlannedUploadItem]) -> bool {
    let t = TEXTURES.lock().unwrap();
    planned
        .iter()
        .any(|meta| !meta.suppressed_gpu_written && is_entry_gpu_written_in_table(&t, meta.title_key))
}

fn suppress_gpu_written_entries(
    items: &mut [texture_upload::Item],
    planned: &mut [PlannedUploadItem],
) {
    let t = TEXTURES.lock().unwrap();
    for (it, meta) in items.iter_mut().zip(planned.iter_mut()) {
        if meta.suppressed_gpu_written || is_entry_gpu_written_in_table(&t, meta.title_key) {
            let _ = PlannedUploadItem::suppress_gpu_written_item(
                &mut it.changed,
                &mut it.mapped_levels,
                meta,
            );
        }
    }
}

fn clone_upload_item(it: &texture_upload::Item) -> texture_upload::Item {
    texture_upload::Item {
        res: it.res.clone(),
        src: it.src,
        tex: Arc::clone(&it.tex),
        states: it.states.clone(),
        changed: it.changed.clone(),
        known: it.known.clone(),
        pages: it.pages.clone(),
        mapped_levels: it.mapped_levels,
        subresource_filter: it.subresource_filter.clone(),
    }
}

/// Pure per-item reconciliation core called by [`replan_items_after_rebind`]: applies a
/// post-planning [`super::super::vram::ReboundUploadDelta`] to one item's
/// `(changed, mapped_levels, meta)` without requiring a live `ID3D12Resource`.
/// When `is_gpu_written || meta.suppressed_gpu_written`, actively suppresses any original stale
/// CPU copy ranges and clears consumed `Levels::owed` retry debt instead of only skipping deltas.
pub(in crate::hle::d3d12x) fn apply_rebound_delta_to_plan(
    changed: &mut Option<Vec<(usize, usize)>>,
    mapped_levels: &mut Option<u64>,
    meta: &mut PlannedUploadItem,
    is_gpu_written: bool,
    delta: super::super::vram::ReboundUploadDelta,
    merge_levels: impl FnOnce(Option<Vec<(usize, usize)>>, &[u32]) -> Option<Vec<(usize, usize)>>,
) -> bool {
    if is_gpu_written || meta.suppressed_gpu_written {
        return PlannedUploadItem::suppress_gpu_written_item(changed, mapped_levels, meta);
    }
    match delta {
        super::super::vram::ReboundUploadDelta::Unchanged => false,
        super::super::vram::ReboundUploadDelta::Levels {
            mapped_mask,
            owed_levels,
            rebind_gen,
        } => {
            meta.planned_rebind_gen = rebind_gen;
            if !owed_levels.is_empty() {
                *changed = merge_levels(changed.take(), &owed_levels);
                meta.consumed_owed_levels.extend(owed_levels);
                meta.consumed_owed_levels.sort_unstable();
                meta.consumed_owed_levels.dedup();
            }
            *mapped_levels = Some(mapped_mask);
            true
        }
        super::super::vram::ReboundUploadDelta::Whole { rebind_gen } => {
            meta.planned_rebind_gen = rebind_gen;
            *changed = None;
            true
        }
    }
}

/// Reconcile planned upload items after `vram::before_execute_for_upload` when global
/// `vram::current_rebind_gen()` advanced between planning and submit (Codex #2304 / #2322).
fn replan_items_after_rebind(
    items: &mut [texture_upload::Item],
    planned: &mut [PlannedUploadItem],
    hashes_fresh: &mut [bool],
    is_gpu_written: impl Fn(usize) -> bool,
    mut take_delta: impl FnMut(usize, u64) -> super::super::vram::ReboundUploadDelta,
) {
    for (idx, (it, meta)) in items.iter_mut().zip(planned.iter_mut()).enumerate() {
        let gpu_written = meta.suppressed_gpu_written || is_gpu_written(meta.title_key);
        let delta = if gpu_written {
            super::super::vram::ReboundUploadDelta::Unchanged
        } else {
            take_delta(meta.real_key, meta.planned_rebind_gen)
        };
        let tex = &it.tex;
        if apply_rebound_delta_to_plan(
            &mut it.changed,
            &mut it.mapped_levels,
            meta,
            gpu_written,
            delta,
            |cur, owed| with_fresh_levels(cur, owed, tex),
        ) {
            if let Some(fresh) = hashes_fresh.get_mut(idx) {
                *fresh = false;
            }
            if !meta.suppressed_gpu_written && it.changed.is_none() {
                if let Some(ref k) = it.known {
                    texture_upload::all_sent(k, it.src, it.tex.size() as usize);
                }
            }
        }
    }
}

enum SubmitStep<T> {
    Submitted(T),
    RebindAdvanced,
    NewlyGpuWritten,
    VramUnordered,
    Fatal(String),
}

/// Core bounded convergence, GPU-written suppression, and queue-handoff revalidation loop shared
/// by production [`submit_on_planned`] and [`PlannedUploadItem::plan_and_converge_upload_batch_with`].
#[allow(clippy::too_many_arguments)]
fn converge_and_submit_upload_batch_core<I, R, RG, GW>(
    items: &mut [I],
    planned: &mut [PlannedUploadItem],
    batch_rebind_gen: u64,
    mut before_execute: impl FnMut(usize) -> bool,
    mut rebind_gen: RG,
    mut gpu_written: GW,
    mut revalidate_gpu_written: impl FnMut(&mut [I], &mut [PlannedUploadItem], &mut GW),
    mut replan_non_suppressed: impl FnMut(&mut [I], &mut [PlannedUploadItem], &mut GW),
    mut prepare_and_submit: impl FnMut(&[I], &[PlannedUploadItem], u64, &mut RG, &mut GW) -> SubmitStep<R>,
    empty_result: impl Fn() -> R,
) -> Result<R, String>
where
    RG: FnMut() -> u64,
{
    debug_assert_eq!(items.len(), planned.len());
    if items.is_empty() {
        return Ok(empty_result());
    }
    let mut cur_gen = batch_rebind_gen;
    let mut attempt = 0usize;
    let mut replan_rounds = 0usize;
    let mut suppress_rebuilds = 0usize;
    let mut vram_order_retries = 0usize;
    let max_suppress_rebuilds = planned.len();
    loop {
        if !before_execute(attempt) {
            attempt += 1;
            if vram_order_retries >= PlannedUploadItem::MAX_VRAM_ORDER_RETRIES {
                return Err(format!(
                    "texture upload: VRAM tile mapping sync remained unordered or covering queue Wait failed after {} bounded retries",
                    PlannedUploadItem::MAX_VRAM_ORDER_RETRIES
                ));
            }
            vram_order_retries += 1;
            std::thread::yield_now();
            continue;
        }
        attempt += 1;
        revalidate_gpu_written(items, planned, &mut gpu_written);
        if !planned.is_empty() && planned.iter().all(|m| m.suppressed_gpu_written) {
            return Ok(empty_result());
        }
        let gen_after = rebind_gen();
        if !planned.is_empty() && gen_after != cur_gen {
            if replan_rounds >= PlannedUploadItem::MAX_REBIND_REPLAN_ROUNDS {
                return Err(format!(
                    "texture upload: vram rebind generation did not converge after {} replan rounds",
                    PlannedUploadItem::MAX_REBIND_REPLAN_ROUNDS
                ));
            }
            replan_non_suppressed(items, planned, &mut gpu_written);
            cur_gen = gen_after;
            replan_rounds += 1;
            continue;
        }
        match prepare_and_submit(&*items, &*planned, cur_gen, &mut rebind_gen, &mut gpu_written) {
            SubmitStep::Submitted(res) => return Ok(res),
            SubmitStep::Fatal(err) => return Err(err),
            SubmitStep::VramUnordered => {
                if vram_order_retries >= PlannedUploadItem::MAX_VRAM_ORDER_RETRIES {
                    return Err(format!(
                        "texture upload: VRAM tile mapping sync remained unordered or covering queue Wait failed in queue turn after {} bounded retries",
                        PlannedUploadItem::MAX_VRAM_ORDER_RETRIES
                    ));
                }
                vram_order_retries += 1;
                std::thread::yield_now();
                continue;
            }
            SubmitStep::RebindAdvanced => {
                if replan_rounds >= PlannedUploadItem::MAX_REBIND_REPLAN_ROUNDS {
                    return Err(format!(
                        "texture upload: vram rebind generation did not converge after {} replan rounds",
                        PlannedUploadItem::MAX_REBIND_REPLAN_ROUNDS
                    ));
                }
                continue;
            }
            SubmitStep::NewlyGpuWritten => {
                revalidate_gpu_written(items, planned, &mut gpu_written);
                if !planned.is_empty() && planned.iter().all(|m| m.suppressed_gpu_written) {
                    return Ok(empty_result());
                }
                suppress_rebuilds += 1;
                if suppress_rebuilds > max_suppress_rebuilds {
                    return Err("texture upload: gpu-written suppression did not converge".into());
                }
                continue;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueTurnAbort {
    RebindAdvanced,
    NewlyGpuWritten,
    VramUnordered,
}

fn validate_batch_for_queue_turn(
    expected_gen: u64,
    planned: &[PlannedUploadItem],
) -> Result<(), QueueTurnAbort> {
    if super::super::vram::current_rebind_gen() != expected_gen {
        return Err(QueueTurnAbort::RebindAdvanced);
    }
    if any_active_entry_gpu_written(planned) {
        return Err(QueueTurnAbort::NewlyGpuWritten);
    }
    Ok(())
}

fn harvest_completed_unlocked<T, J>(
    state: &Mutex<T>,
    reclaim_fn: impl FnOnce(&mut T) -> Vec<J>,
    give_back_fn: impl FnMut(J),
) {
    let done = {
        let mut guard = state.lock().unwrap();
        reclaim_fn(&mut guard)
    };
    done.into_iter().for_each(give_back_fn);
}

unsafe fn submit_prepared_on_queue_validated(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    prepared: texture_upload::Prepared<'_>,
    validate_under_slot: Option<(u64, &[PlannedUploadItem])>,
) -> SubmitStep<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>)> {
    let key = queue.as_raw() as usize;
    let state = queue_upload_state(key);
    // Harvest already-completed uploads on this queue and return them to `FREE` *before* taking
    // the slot for submission so `give_back` drops `job.targets` outside the queue slot lock.
    if IN_FLIGHT_JOBS.load(Ordering::Acquire) != 0 {
        harvest_completed_unlocked(
            &state,
            |slot| slot.as_mut().map_or_else(Vec::new, |q| reclaim(q, u64::MAX, 0)),
            |done_job| texture_upload::give_back(done_job),
        );
    }
    let slot_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendSlot);
    let mut slot = state.lock().unwrap();
    drop(slot_time);
    if let Some((expected_gen, planned)) = validate_under_slot {
        let _check = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendCheck);
        if let Err(abort) = validate_batch_for_queue_turn(expected_gen, planned) {
            return match abort {
                QueueTurnAbort::RebindAdvanced => SubmitStep::RebindAdvanced,
                QueueTurnAbort::NewlyGpuWritten => SubmitStep::NewlyGpuWritten,
                QueueTurnAbort::VramUnordered => SubmitStep::VramUnordered,
            };
        }
    }
    if slot.is_none() {
        // (before anything runs that it would have to follow)
        let fence = match dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) {
            Ok(f) => f,
            Err(e) => return SubmitStep::Fatal(e.to_string()),
        };
        *slot = Some(QueueUploads {
            fence,
            value: 0,
            in_flight: std::collections::VecDeque::new(),
            bytes: 0,
            peak_bytes: 0,
        });
    }
    let Some(q) = slot.as_mut() else {
        return SubmitStep::Fatal("no fence for the queue".into());
    };
    // (a piece that panicked on the way into the upload buffer: the batch fails before anything
    // is executed and is tried again, `RETRY`, rather than going up with what the buffer held;
    // right under `queue`'s final `queue_submit::with` turn before `ExecuteCommandLists`, re-verify
    // `rebind_gen`, live `gpu_written`, and VRAM tile mapping sync so a cross-queue race or failed
    // covering `Wait` aborts cleanly before any native upload copy executes)
    let submitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        texture_upload::submit_prepared_validated(queue, prepared, || {
            if let Some((expected_gen, planned)) = validate_under_slot {
                validate_batch_for_queue_turn(expected_gen, planned)?;
            }
            if !super::super::real::verify_vram_ordered_for_submit_in_turn(queue.as_raw()) {
                return Err(QueueTurnAbort::VramUnordered);
            }
            Ok(())
        })
    }));
    let (failed, f, bytes) = match submitted {
        Ok(Ok(texture_upload::SubmitPreparedOutcome::Submitted(v))) => v,
        Ok(Ok(texture_upload::SubmitPreparedOutcome::Aborted(QueueTurnAbort::RebindAdvanced))) => {
            return SubmitStep::RebindAdvanced;
        }
        Ok(Ok(texture_upload::SubmitPreparedOutcome::Aborted(QueueTurnAbort::NewlyGpuWritten))) => {
            return SubmitStep::NewlyGpuWritten;
        }
        Ok(Ok(texture_upload::SubmitPreparedOutcome::Aborted(QueueTurnAbort::VramUnordered))) => {
            return SubmitStep::VramUnordered;
        }
        Ok(Err(e)) => return SubmitStep::Fatal(e),
        Err(_) => return SubmitStep::Fatal("texture upload: filling the upload buffer panicked".to_string()),
    };
    let Some(f) = f else {
        return SubmitStep::Submitted((failed, 0, None));
    };
    // (through the PC queue slot: a title's queue may have the console's layout)
    let signal_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendSignal);
    if let Err(e) = super::super::real::native_queue_signal(queue, &q.fence, q.value + 1) {
        drop(signal_time);
        drop(slot);
        // the GPU may still run the list and read the buffer: they stay when it does not get there
        match texture::wait(dev, queue) {
            Ok(()) => drop(f),
            Err(_) => std::mem::forget(f),
        }
        return SubmitStep::Fatal(e.to_string());
    }
    drop(signal_time);
    q.value += 1;
    q.bytes += f.bytes;
    q.peak_bytes = q.peak_bytes.max(q.bytes);
    let sent = texture_upload::Sent { queue: key, fence: q.fence.clone(), value: q.value };
    let job_bytes = f.bytes;
    q.in_flight.push_back((sent.value, f));
    IN_FLIGHT_JOBS.fetch_add(1, Ordering::Release);
    let live_after_push = IN_FLIGHT_BYTES_LIVE
        .fetch_add(job_bytes, Ordering::Release)
        .saturating_add(job_bytes);
    IN_FLIGHT_BYTES_PEAK.fetch_max(live_after_push, Ordering::Relaxed);
    let (soft_cap, hard_cap) = in_flight_caps_for(crate::util::under_wine());
    // Non-blocking reclaim under the per-queue lock (`wait_ms = 0`, zero sleep inside
    // `ON_QUEUE`/`REFRESH`). Both pressure-aware soft-cap and emergency hard-cap waits run
    // strictly AFTER releasing `slot` and returning already-retired buffers via `give_back`.
    let retire_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendRetire);
    let retired = reclaim(q, u64::MAX, 0);
    let wait_target = plan_cap_wait_target(
        q.in_flight.iter().map(|(v, job)| (*v, job.bytes)),
        q.bytes,
        soft_cap,
        hard_cap,
    )
    .map(|(tier, target_val)| (q.fence.clone(), tier, target_val, q.bytes));
    let mut queue_bytes_final = q.bytes;
    let mut queue_peak_final = q.peak_bytes;
    drop(slot);
    // Return already-completed staging buffers to `FREE` BEFORE any unlocked fence wait so
    // concurrent submitters can reuse them immediately.
    retired.into_iter().for_each(texture_upload::give_back);
    drop(retire_time);
    let wait_occurred = if let Some((fence, tier, target_val, bytes_before_wait)) = wait_target {
        let cap_time = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendCap);
        let host_avail = matches!(tier, BackpressureTier::Soft)
            .then(super::super::vram::cached_host_avail_phys)
            .flatten();
        match resolve_backpressure_wait(tier, target_val, host_avail) {
            BackpressureWait::Soft { target_val, wait_ms } => {
                let res = crate::gpu::fence::wait(&fence, target_val, dev, None, wait_ms);
                BACKPRESSURE.record_wait_result(false, &res);
            }
            BackpressureWait::Hard { target_val, wait_ms } => {
                let res = crate::gpu::fence::wait(&fence, target_val, dev, None, wait_ms);
                BACKPRESSURE.record_wait_result(true, &res);
                if let Err(err) = &res {
                    let warns = HARD_WAIT_WARNS.fetch_add(1, Ordering::Relaxed) + 1;
                    if warns <= 4 || warns.is_power_of_two() {
                        let snap = BACKPRESSURE.snapshot();
                        crate::xlog_warn!(
                            "D3D12.X: texture upload hard-cap wait failed on queue {key:#x} (in_flight={} MiB, hard_cap={} MiB, target={target_val}, hard_timeouts={}, warn=#{warns}): {err}",
                            bytes_before_wait >> 20,
                            hard_cap >> 20,
                            snap.hard_timeouts,
                        );
                    }
                }
            }
        }
        drop(cap_time);
        let _post_retire = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendRetire);
        let post_retired = {
            let mut slot = state.lock().unwrap();
            if let Some(q) = slot.as_mut() {
                let r = reclaim(q, u64::MAX, 0);
                queue_bytes_final = q.bytes;
                queue_peak_final = q.peak_bytes;
                r
            } else {
                Vec::new()
            }
        };
        post_retired.into_iter().for_each(texture_upload::give_back);
        true
    } else {
        false
    };
    maybe_log_staging_telemetry(
        key,
        queue_bytes_final,
        queue_peak_final,
        IN_FLIGHT_BYTES_LIVE.load(Ordering::Acquire),
        soft_cap,
        hard_cap,
        wait_occurred,
    );
    SubmitStep::Submitted((failed, bytes, Some(sent)))
}

/// Upload `items` on `queue`, a DIRECT one: the ones that could not be (with original batch
/// indices preserved), the bytes of the others and where they went (None: there were none).
/// Revalidates live GPU-written status and `vram::current_rebind_gen()` across bounded
/// `before_execute_for_upload` rounds and through queue handoff before `submit_prepared`,
/// suppressing stale CPU copies for GPU-written items and failing closed on sustained rebind churn
/// (Codex #2304 / #2322).
pub(super) unsafe fn submit_on_planned(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &mut [texture_upload::Item],
    planned: &mut [PlannedUploadItem],
    hashes_fresh: &mut [bool],
    batch_rebind_gen: u64,
) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    converge_and_submit_upload_batch_core(
        items,
        planned,
        batch_rebind_gen,
        |_attempt| {
            // The textures' tile mappings made since the queue last waited for them (a texture
            // made on another thread after `refresh_once`'s wait, or its levels mapped just now
            // by `map_levels_with_texels`): a copy into a tile still unmapped is a copy-engine
            // page fault on NVIDIA (`DmaPageFaultWrite`). Uses the `SUBMIT_WORK_GEN` fast path to
            // skip re-locking `PAGES` when no new mappings or physical remaps happened since this
            // queue last synced. Propagates `false` so unordered VRAM sync or failed covering Wait
            // blocks native upload copies fail-closed and preserves retry work.
            let _sync = super::super::texture_cost::send_part(super::super::texture_cost::Part::SendSync);
            super::super::vram::before_execute_for_upload(queue)
        },
        super::super::vram::current_rebind_gen,
        hashes_fresh,
        |items, planned, _| suppress_gpu_written_entries(items, planned),
        |items, planned, fresh| {
            replan_items_after_rebind(
                items,
                planned,
                *fresh,
                is_entry_gpu_written,
                super::super::vram::take_rebound_upload_since,
            );
        },
        |items, planned, expected_gen, rebind_gen, fresh| {
            let any_suppressed = planned.iter().any(|m| m.suppressed_gpu_written);
            if !any_suppressed {
                // Driver footprint queries and rectangle planning do not touch live bytes; keep
                // them outside the queue lock and revalidate `rebind_gen` + live GPU-written
                // status through queue handoff right before `submit_prepared`.
                let fresh_vec = fresh.to_vec();
                let prepared = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    texture_upload::prepare_with_fresh(dev, items, fresh_vec)
                })) {
                    Ok(p) => p,
                    Err(_) => {
                        return SubmitStep::Fatal(
                            "texture upload: planning the upload buffer panicked".to_string(),
                        );
                    }
                };
                if rebind_gen() != expected_gen {
                    return SubmitStep::RebindAdvanced;
                }
                if any_active_entry_gpu_written(planned) {
                    return SubmitStep::NewlyGpuWritten;
                }
                submit_prepared_on_queue_validated(
                    dev,
                    queue,
                    prepared,
                    Some((expected_gen, planned)),
                )
            } else {
                let mut active_indices = Vec::with_capacity(items.len());
                let mut active_items = Vec::with_capacity(items.len());
                let mut active_fresh = Vec::with_capacity(items.len());
                for (orig_idx, (it, meta)) in items.iter().zip(planned.iter()).enumerate() {
                    if !meta.suppressed_gpu_written {
                        active_indices.push(orig_idx);
                        active_items.push(clone_upload_item(it));
                        active_fresh.push(fresh.get(orig_idx).copied().unwrap_or(false));
                    }
                }
                if active_items.is_empty() {
                    return SubmitStep::Submitted((Vec::new(), 0, None));
                }
                let prepared = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    texture_upload::prepare_with_fresh(dev, &active_items, active_fresh)
                })) {
                    Ok(p) => p,
                    Err(_) => {
                        return SubmitStep::Fatal(
                            "texture upload: planning the upload buffer panicked".to_string(),
                        );
                    }
                };
                if rebind_gen() != expected_gen {
                    return SubmitStep::RebindAdvanced;
                }
                if any_active_entry_gpu_written(planned) {
                    return SubmitStep::NewlyGpuWritten;
                }
                match submit_prepared_on_queue_validated(
                    dev,
                    queue,
                    prepared,
                    Some((expected_gen, planned)),
                ) {
                    SubmitStep::Submitted((mut failed, bytes, sent)) => {
                        for (idx, _) in &mut failed {
                            *idx = active_indices[*idx];
                        }
                        SubmitStep::Submitted((failed, bytes, sent))
                    }
                    other => other,
                }
            }
        },
        || (Vec::new(), 0, None),
    )
}

/// Submit owed-init items on `queue` (UCL's own upload queue) without `gpu_written` suppression
/// so newly mapped or freshly materialized owed subresources initialize from title CPU memory even
/// after another subresource of the same texture has been GPU-written (`rev#4204`).
pub(super) unsafe fn submit_on_owed(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    items: &[texture_upload::Item],
) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::prepare(dev, items)))
        .map_err(|_| "texture upload: planning the upload buffer panicked".to_string())?;
    if !super::super::vram::before_execute_for_upload(queue) {
        return Err("texture upload: VRAM tile mapping sync is unordered or covering queue Wait failed".to_string());
    }
    match submit_prepared_on_queue_validated(dev, queue, prepared, None) {
        SubmitStep::Submitted(res) => Ok(res),
        SubmitStep::VramUnordered => Err("texture upload: VRAM tile mapping sync is unordered or covering queue Wait failed in queue turn".to_string()),
        SubmitStep::Fatal(e) => Err(e),
        SubmitStep::RebindAdvanced | SubmitStep::NewlyGpuWritten => unreachable!(),
    }
}

/// Test-only direct wrapper for unit tests that submit static `Item` slices without batch tracking.
#[cfg(test)]
pub(super) unsafe fn submit_on(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &[texture_upload::Item]) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), String> {
    submit_on_owed(dev, queue, items)
}

#[test]
fn gpu_device_removed_value_never_recycles_uploads() {
    // Reproduce the removal sentinel on an independent fence, without removing
    // the device or submitting work. The queue owns the live byte counters.
    if super::super::backend() != super::super::Backend::Real {
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    }
    unsafe {
        let raw_device = super::super::real::device_raw();
        let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let job = texture_upload::take_for_test(dev, 1 << 20).unwrap();
        let bytes = job.bytes;
        let in_flight = std::collections::VecDeque::from([(1, job)]);
        IN_FLIGHT_JOBS.fetch_add(1, Ordering::Release);
        IN_FLIGHT_BYTES_LIVE.fetch_add(bytes, Ordering::Release);
        let mut q = QueueUploads { fence, value: 1, in_flight, bytes, peak_bytes: bytes };
        assert!(reclaim(&mut q, u64::MAX, 0).is_empty());
        q.fence.Signal(u64::MAX).unwrap();
        assert_eq!(super::super::real::fence_completed(&q.fence), u64::MAX);
        assert!(reclaim(&mut q, u64::MAX, 0).is_empty(), "device removal cannot retire an upload");
        assert_eq!(q.in_flight.len(), 1);
        assert_eq!(q.bytes, bytes);
        q.fence.Signal(1).unwrap();
        let retired = reclaim(&mut q, u64::MAX, 0);
        assert_eq!(retired.len(), 1);
        assert!(q.in_flight.is_empty());
        assert_eq!(q.bytes, 0);
    }
}

#[test]
fn reclaim_nonblocking_never_sleeps_past_soft_cap_under_queue_lock() {
    let m = 1u64 << 20;
    assert_eq!(cap_wait_target([], 0, 256 * m), None);
    assert_eq!(cap_wait_target([(1, 100 * m), (2, 100 * m)], 200 * m, 256 * m), None);
    assert_eq!(cap_wait_target([(1, 100 * m), (2, 156 * m)], 256 * m, 256 * m), None);
    assert_eq!(
        cap_wait_target([(1, 300 * m), (2, 300 * m), (3, 300 * m)], 900 * m, 512 * m),
        Some(2)
    );
    assert_eq!(cap_wait_target([(7, 3000 * m)], 3000 * m, 2048 * m), Some(7));

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let warp_only = crate::gpu::adapter::Selector::from_env_or("auto") == crate::gpu::adapter::Selector::Warp;
        let mut dev: Option<ID3D12Device> = None;
        if warp_only || D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            dev = None;
            if let Ok(warp) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
            {
                let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
            }
        }
        let Some(dev) = dev else { return };
        let fence: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
        let job_done = texture_upload::take_for_test(&dev, 1 << 20).unwrap();
        let mut job_pending = texture_upload::take_for_test(&dev, 1 << 20).unwrap();
        let (soft_cap, _) = in_flight_caps_for(crate::util::under_wine());
        let orig_done_bytes = job_done.bytes;
        let orig_pending_bytes = job_pending.bytes;
        let synth_pending_bytes = orig_pending_bytes.max(soft_cap + (16 << 20));
        job_pending.bytes = synth_pending_bytes;
        let total_bytes = job_done.bytes + job_pending.bytes;
        let mut in_flight = std::collections::VecDeque::new();
        in_flight.push_back((1u64, job_done));
        in_flight.push_back((2u64, job_pending));
        IN_FLIGHT_JOBS.fetch_add(2, Ordering::Release);
        IN_FLIGHT_BYTES_LIVE.fetch_add(total_bytes, Ordering::Release);
        let mut q = QueueUploads { fence, value: 2, in_flight, bytes: total_bytes, peak_bytes: total_bytes };

        let t0 = std::time::Instant::now();
        let mut retired = reclaim(&mut q, u64::MAX, 0);
        let elapsed = t0.elapsed();

        assert!(
            elapsed < std::time::Duration::from_millis(15),
            "non-blocking reclaim must not sleep past soft_cap (took {elapsed:?})"
        );
        assert_eq!(retired.len(), 1, "completed prefix job (fence 1 <= 1) must be reclaimed immediately");
        assert_eq!(q.in_flight.len(), 1, "unsignaled job (fence 2 > 1) must remain in flight");
        assert!(q.bytes > soft_cap, "queue bytes remain past soft_cap without blocking");

        for j in &mut retired {
            j.bytes = orig_done_bytes;
        }
        if let Some((_, j)) = q.in_flight.front_mut() {
            let diff = j.bytes - orig_pending_bytes;
            j.bytes = orig_pending_bytes;
            q.bytes -= diff;
            IN_FLIGHT_BYTES_LIVE.fetch_sub(diff, Ordering::Release);
        }
        drop(q);
        retired.into_iter().for_each(texture_upload::give_back);
    }
}

#[test]
fn soft_backpressure_policy_and_wait_telemetry_counters() {
    let m = 1u64 << 20;
    let g = 1u64 << 30;
    let (soft_cap, hard_cap) = (512 * m, 2048 * m);

    // 1. Host-RAM pressure policy: `< 1 GiB` selects 20 ms, `>= 1 GiB` or `None` selects 4 ms.
    assert_eq!(soft_cap_wait_ms_for(None), 4);
    assert_eq!(soft_cap_wait_ms_for(Some(g)), 4);
    assert_eq!(soft_cap_wait_ms_for(Some(4 * g)), 4);
    assert_eq!(soft_cap_wait_ms_for(Some(g - 1)), 20);
    assert_eq!(soft_cap_wait_ms_for(Some(512 * m)), 20);
    assert_eq!(soft_cap_wait_ms_for(Some(0)), 20);

    // 2. `plan_cap_wait_target` + `resolve_backpressure_wait` across under-cap, soft-cap, and hard-cap.
    let under = [(1, 200 * m), (2, 200 * m)];
    assert_eq!(plan_cap_wait_target(under, 400 * m, soft_cap, hard_cap), None);

    let over_soft = [(10, 200 * m), (11, 200 * m), (12, 200 * m)];
    assert_eq!(
        plan_cap_wait_target(over_soft, 600 * m, soft_cap, hard_cap),
        Some((BackpressureTier::Soft, 10)),
        "retiring job 10 drops 600 MiB -> 400 MiB <= 512 MiB soft_cap"
    );
    assert_eq!(
        resolve_backpressure_wait(BackpressureTier::Soft, 10, Some(2 * g)),
        BackpressureWait::Soft { target_val: 10, wait_ms: 4 }
    );
    assert_eq!(
        resolve_backpressure_wait(BackpressureTier::Soft, 10, Some(768 * m)),
        BackpressureWait::Soft { target_val: 10, wait_ms: 20 }
    );

    let over_hard = [(20, 800 * m), (21, 800 * m), (22, 800 * m)];
    assert_eq!(
        plan_cap_wait_target(over_hard, 2400 * m, soft_cap, hard_cap),
        Some((BackpressureTier::Hard, 20)),
        "retiring job 20 drops 2400 MiB -> 1600 MiB <= 2048 MiB hard_cap"
    );
    assert_eq!(
        resolve_backpressure_wait(BackpressureTier::Hard, 20, Some(256 * m)),
        BackpressureWait::Hard { target_val: 20, wait_ms: 10_000 }
    );

    // 3. Wait and timeout counters accurately track soft/hard successes vs timeouts vs other errors.
    let counters = BackpressureCounters::new();
    counters.record_wait_result(false, &Ok(()));
    counters.record_wait_result(false, &Err(crate::gpu::fence::FenceError::Timeout(4)));
    counters.record_wait_result(false, &Err(crate::gpu::fence::FenceError::Timeout(20)));
    counters.record_wait_result(true, &Ok(()));
    counters.record_wait_result(true, &Err(crate::gpu::fence::FenceError::Timeout(10_000)));
    counters.record_wait_result(true, &Err(crate::gpu::fence::FenceError::UnexpectedWait(0xFF)));
    assert_eq!(
        counters.snapshot(),
        BackpressureSnapshot {
            soft_waits: 3,
            soft_timeouts: 2,
            hard_waits: 3,
            hard_timeouts: 1,
        }
    );

    // 4. Staging telemetry throttling: emits immediately on first wait, throttles within interval,
    //    and emits periodically on interval during steady uploads.
    let last_ms = AtomicU64::new(0);
    assert!(!should_emit_staging_telemetry(&last_ms, 200, false));
    assert!(should_emit_staging_telemetry(&last_ms, 200, true));
    assert!(!should_emit_staging_telemetry(&last_ms, 900, true));
    assert!(should_emit_staging_telemetry(&last_ms, 1_200, true));
    assert!(!should_emit_staging_telemetry(&last_ms, 5_000, false));
    assert!(should_emit_staging_telemetry(&last_ms, 6_200, false));
}

#[test]
fn harvest_completed_unlocked_drops_job_target_after_releasing_slot() {
    struct Target<'a>(&'a Mutex<Vec<u64>>, bool);
    impl Drop for Target<'_> {
        fn drop(&mut self) {
            if self.1 {
                assert!(
                    self.0.try_lock().is_ok(),
                    "queue slot must be unlocked when a completed job's target is dropped"
                );
            }
        }
    }
    let state = Mutex::new(vec![42u64]);
    let mut dropped = 0usize;
    harvest_completed_unlocked(
        &state,
        |q| q.drain(..).collect(),
        |_job| {
            let t = Target(&state, true);
            drop(t);
            dropped += 1;
        },
    );
    assert_eq!(dropped, 1);
    assert!(state.lock().unwrap().is_empty());
}

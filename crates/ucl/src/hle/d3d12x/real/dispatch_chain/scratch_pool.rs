//! Shared per-(device, list_type) split-dispatch scratch (Tier 1) and per-list
//! fence-recycled pools for private scratch and indirect command storage (Tier 2).
//!
//! Tier 1 maintains at most one shared `Arc<Scratch>` per `(device, ShareListType)`
//! for `DIRECT` and `COMPUTE` lists separately (never bundles). Every recording that
//! takes it gets `used = true` so the first piece emits a leading UAV barrier, making
//! back-to-back lists and closed-list resubmission on one queue hazard-free. Multi-queue
//! same-type submissions are guarded by `with_shared_scratch_submit` inside
//! `alloc_pool::SubmissionGate::submit_inner` (same bounded CPU-wait + permanent
//! per-(device, list_type) disable protocol as `bind::shared_records`).
//!
//! Tier 2 tracks per-list recordings and recycles private `Scratch` and `CommandStorage`
//! buffers into bounded `FreePool`s once their submit fence marks complete (or on
//! `allocator_reset` for unsubmitted/untracked recordings), avoiding repeated
//! `CreateCommittedResource` / `late_release` churn and 2 MiB budget collapse.
//!
//! Lock order (strict DAG, never inverted):
//!   queue lease -> `bind::Shared::marks` -> `SHARED_SLOTS` -> `SharedScratch::marks`
//!   -> `alloc_pool::STATE` (via submit `run`) -> `LIST_RECORDINGS`
//!   -> `RECORDINGS` / `SHARED_SCRATCH_LISTS` -> `FENCED_RECYCLE`
//!   -> `FREE_SCRATCH` / `FREE_COMMANDS` -> leaf locks (`COUNTED_QUEUES`, `LEDGER.pending`, `STATUS_TRACKER`, `late_release`).
//! No COM object (`ID3D12Resource`, `ID3D12PipelineState`, `Scratch`, `CommandStorage`, `Chain`)
//! is ever dropped while holding any lock in this module.

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::{
    command_storage_bytes, scratch_budget, scratch_buffer, scratch_total, Chain, CommandStorage,
    IndirectStatsBuf, Scratch, TailPieces, COMMANDS, LEAST, LEDGER, LIVE, LIVE_BUFFERS, PEAK,
    SHARED, SHRUNK,
};
use crate::gpu::recomp::pso;
use crate::hle::d3d12x::{alloc_pool, late_release, list_x, pso_async, real, title_textures, vram, gpu_watchdog};

/// Default ceiling per shared scratch buffer (64 MiB), keeping one DIRECT + one COMPUTE
/// shared buffer within 128 MiB even when `UCL_SPLIT_SCRATCH_MB` is at its 256 MiB default.
pub(super) const SHARED_DEFAULT_CAP: u64 = 64 << 20;

/// Backoff after a shared scratch creation refusal or error before retrying.
const SHARED_RETRY_BACKOFF: Duration = Duration::from_millis(250);

/// Per-submit CPU wait ceiling when a pre-recorded shared list hits another queue's pending mark.
const SHARED_WAIT_LIMIT_DEFAULT: Duration = Duration::from_millis(2000);

/// Process-wide total CPU wait budget (microseconds) for cross-queue shared-scratch waits (5000 ms).
const SHARED_WAIT_TOTAL_DEFAULT_US: u64 = 5_000_000;

/// Maximum number of idle private `Scratch` buffers kept in `FREE_SCRATCH`.
pub(super) const FREE_SCRATCH_MAX_COUNT: usize = 4;

/// Maximum number of idle `CommandStorage` buffers kept in `FREE_COMMANDS`.
pub(super) const FREE_COMMANDS_MAX_COUNT: usize = 8;

/// Maximum total bytes of idle `CommandStorage` buffers kept in `FREE_COMMANDS`.
pub(super) const FREE_COMMANDS_MAX_BYTES: u64 = 4 << 20;

/// How long an idle private buffer stays in a free pool before eviction.
pub(super) const FREE_IDLE_AGE: Duration = Duration::from_secs(2);

fn effective_free_idle_age(hard_pressure: bool) -> Duration {
    if hard_pressure {
        vram::HARD_IDLE
    } else {
        FREE_IDLE_AGE
    }
}

pub(super) fn scratch_pool_pressured(
    hard_reclaim: bool,
    host_phys_low: bool,
    dmem: crate::hle::d3d12x::governor::Level,
) -> bool {
    hard_reclaim || host_phys_low || dmem >= crate::hle::d3d12x::governor::Level::Soft
}

fn scratch_pool_pressure_active() -> bool {
    scratch_pool_pressured(
        vram::hard_reclaim_active(),
        vram::host_phys_low(),
        crate::hle::d3d12x::governor::level(),
    )
}

/// List types eligible for Tier 1 shared scratch (`DIRECT` and `COMPUTE` are tracked separately).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum ShareListType {
    Direct,
    Compute,
}

impl ShareListType {
    pub(super) fn from_d3d12(ty: D3D12_COMMAND_LIST_TYPE) -> Option<Self> {
        match ty {
            D3D12_COMMAND_LIST_TYPE_DIRECT => Some(Self::Direct),
            D3D12_COMMAND_LIST_TYPE_COMPUTE => Some(Self::Compute),
            _ => None,
        }
    }

    pub(super) fn index(self) -> usize {
        match self {
            Self::Direct => 0,
            Self::Compute => 1,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Direct => "DIRECT",
            Self::Compute => "COMPUTE",
        }
    }
}

/// Parse `UCL_SPLIT_SCRATCH_SHARED_MB`:
/// - `Some("0")` -> `Some(0)` (disabled cleanly for A/B testing)
/// - `Some("N")` -> `Some(N.min(4096))`
/// - unset or unparseable -> `None` (default sizing)
pub(super) fn parse_shared_mb(env: Option<&str>) -> Option<u64> {
    env.and_then(|v| v.trim().parse::<u64>().ok()).map(|m| m.min(4096))
}

fn shared_mb_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        parse_shared_mb(std::env::var("UCL_SPLIT_SCRATCH_SHARED_MB").ok().as_deref())
    })
}

/// Pure shared scratch buffer size calculation (in bytes). Returns `None` when disabled.
///
/// - `override_mb == Some(0)` disables shared scratch cleanly.
/// - `override_mb == Some(mb)` uses `(mb << 20).min(total)`.
/// - `override_mb == None` uses `budget.min(SHARED_DEFAULT_CAP).min(total / 2).max(LEAST.min(budget)).min(total)`:
///   - `budget=64 MiB, total=64 MiB`  -> `32 MiB` per type (`DIRECT + COMPUTE <= 64 MiB`)
///   - `budget=64 MiB, total=384 MiB` -> `64 MiB` per type
///   - `budget=256 MiB, total=384 MiB` -> `64 MiB` per type
pub(super) fn compute_shared_bytes(budget: u64, total: u64, override_mb: Option<u64>) -> Option<u64> {
    if total == 0 || budget == 0 {
        return None;
    }
    match override_mb {
        Some(0) => None,
        Some(mb) => {
            let bytes = (mb.min(4096) << 20).min(total);
            (bytes > 0).then_some(bytes)
        }
        None => {
            let half = total / 2;
            let bytes = budget
                .min(SHARED_DEFAULT_CAP)
                .min(half)
                .max(LEAST.min(budget))
                .min(total);
            (bytes > 0).then_some(bytes)
        }
    }
}

/// Pure host-aware shared scratch buffer size calculation (in bytes). Returns `None` when disabled.
///
/// - `override_mb == Some(0)` disables Tier 1 shared scratch on any host (A/B testing).
/// - `override_mb == Some(mb)` enables `(mb << 20).min(total)` on any host (explicit PS5 opt-in).
/// - `override_mb == None` defaults Tier 1 shared scratch ON on non-PS5 PC hosts and OFF on PS5
///   (`under_wine && vram::adapter_is_ps5(adapter)`).
pub(super) fn compute_shared_bytes_for_host(
    budget: u64,
    total: u64,
    override_mb: Option<u64>,
    under_wine: bool,
    adapter: &str,
) -> Option<u64> {
    if override_mb.is_none() && under_wine && vram::adapter_is_ps5(adapter) {
        return None;
    }
    compute_shared_bytes(budget, total, override_mb)
}

pub(super) fn shared_scratch_bytes_for_device(dev: *mut c_void) -> Option<u64> {
    let override_mb = shared_mb_override();
    let under_wine = crate::util::under_wine();
    let adapter = if override_mb.is_none() && under_wine {
        super::super::device_adapter_name(dev).unwrap_or_else(real::adapter_name)
    } else {
        String::new()
    };
    compute_shared_bytes_for_host(scratch_budget(), scratch_total(), override_mb, under_wine, &adapter)
}

fn shared_scratch_bytes_for_host() -> Option<u64> {
    let override_mb = shared_mb_override();
    let under_wine = crate::util::under_wine();
    let adapter = if override_mb.is_none() && under_wine {
        real::adapter_name()
    } else {
        String::new()
    };
    compute_shared_bytes_for_host(scratch_budget(), scratch_total(), override_mb, under_wine, &adapter)
}

/// Whether a dispatch with per-group scratch `group` fits inside a shared scratch of `shared_bytes`.
pub(super) fn shared_fits_group(shared_bytes: u64, group: u64) -> bool {
    group <= shared_bytes
}

/// Pure Tier 1 shared-scratch selection result. Whenever shared scratch is selected, `used` is
/// unconditionally `true` so `record_dispatch_chain` emits a leading UAV barrier before piece 0
/// of slab 0 (preventing overlap with prior lists and closed-list resubmission on the same queue).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SharedSelection {
    pub(super) bytes: u64,
    pub(super) used: bool,
    pub(super) shrunk: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_shared_selection(
    shared_bytes: Option<u64>,
    list_type: Option<D3D12_COMMAND_LIST_TYPE>,
    alloc_pool_enabled: bool,
    want: u64,
    group: u64,
    off: bool,
    seen: u32,
    share_after: Option<u32>,
) -> Option<SharedSelection> {
    let bytes = shared_bytes?;
    let threshold = share_after?;
    if !alloc_pool_enabled || ShareListType::from_d3d12(list_type?).is_none() {
        return None;
    }
    if !shared_fits_group(bytes, group) || off || seen < threshold {
        return None;
    }
    Some(SharedSelection {
        bytes,
        used: true,
        shrunk: bytes < want,
    })
}

/// Returns `true` only when every recorded queue mark on a shared scratch has definitively
/// completed (`FenceState::Completed`). Never returns `true` for `Pending`, `Removed` (`u64::MAX`),
/// or `Unknown` marks.
pub(super) unsafe fn shared_marks_all_completed(marks: &[(usize, SharedMark)]) -> bool {
    marks.iter().all(|(_, m)| match m {
        SharedMark::Done(f, v) => fence_state(f, *v) == FenceState::Completed,
        SharedMark::Unknown => false,
    })
}

// ---------------------------------------------------------------------------
// Per-list-type title queue tracking (DIRECT and COMPUTE independent)
// ---------------------------------------------------------------------------

/// Monotonic process-wide counts of title DIRECT ([0]) and COMPUTE ([1]) queues ever seen.
/// Never decremented on release: a released queue can still have GPU work in flight and its
/// raw address can later be reused.
static QUEUES_SEEN: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
static COUNTED_QUEUES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

#[cfg(test)]
thread_local! {
    pub(super) static QUEUES_SEEN_OVERRIDE: std::cell::Cell<[Option<u32>; 2]> =
        const { std::cell::Cell::new([None, None]) };
}

/// Tier 1 shared scratch activates ONLY when the process has observed exactly one title queue
/// of this list type (`queues_seen == 1`). When queue count is unknown (`0`) or multi-queue
/// (`>= 2`), return `None` so recording falls back to Tier 2 without risking cross-queue waits
/// under default-on wait deferral.
pub(super) fn share_after_for(queues_seen: u32) -> Option<u32> {
    (queues_seen == 1).then_some(0)
}

pub(super) fn queues_seen(ty: ShareListType) -> u32 {
    #[cfg(test)]
    if let Some(n) = QUEUES_SEEN_OVERRIDE.with(|c| c.get()[ty.index()]) {
        return n;
    }
    QUEUES_SEEN[ty.index()].load(Ordering::Acquire)
}

fn saturating_inc_queues(ty: ShareListType) {
    let counter = &QUEUES_SEEN[ty.index()];
    let mut cur = counter.load(Ordering::Acquire);
    while cur < u32::MAX {
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

/// Count a newly created title DIRECT or COMPUTE queue before the caller receives it.
/// Internal UCL queues created inside `title_textures::own_work` are excluded.
pub(in crate::hle::d3d12x) fn note_title_queue_created(queue: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    let Some(st) = ShareListType::from_d3d12(ty) else {
        return;
    };
    if queue == 0 || title_textures::is_own_work() {
        return;
    }
    {
        let mut g = COUNTED_QUEUES.lock().unwrap();
        g.get_or_insert_with(HashSet::new).insert(queue);
    }
    saturating_inc_queues(st);
}

/// Count a title DIRECT or COMPUTE queue first seen at submission if it bypassed `creator!`.
pub(in crate::hle::d3d12x) fn note_title_queue_seen(queue: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    let Some(st) = ShareListType::from_d3d12(ty) else {
        return;
    };
    if queue == 0 || title_textures::is_own_work() {
        return;
    }
    let newly_seen = {
        let mut g = COUNTED_QUEUES.lock().unwrap();
        g.get_or_insert_with(HashSet::new).insert(queue)
    };
    if newly_seen {
        saturating_inc_queues(st);
    }
}

/// Remove a released queue address from the live deduplication set without lowering `QUEUES_SEEN`.
pub(in crate::hle::d3d12x) fn forget_counted_queue(queue: usize) {
    if queue == 0 {
        return;
    }
    if let Some(set) = COUNTED_QUEUES.lock().unwrap().as_mut() {
        set.remove(&queue);
    }
}

// ---------------------------------------------------------------------------
// Fence classification (device-removed u64::MAX sentinel never completes)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FenceState {
    Pending,
    Completed,
    Removed,
}

pub(super) fn classify_fence_value(completed: u64, target: u64) -> FenceState {
    if completed == u64::MAX {
        FenceState::Removed
    } else if completed >= target {
        FenceState::Completed
    } else {
        FenceState::Pending
    }
}

/// D3D12 returns `u64::MAX` from `GetCompletedValue()` on device removal; treat that sentinel
/// as `Removed` so outstanding work cannot look complete and re-enter a free pool.
pub(super) unsafe fn fence_state(fence: &ID3D12Fence, target: u64) -> FenceState {
    classify_fence_value(real::fence_completed(fence), target)
}

// ---------------------------------------------------------------------------
// Generic bounded FreePool (bytes + count + idle eviction)
// ---------------------------------------------------------------------------

pub(super) struct FreePool<T> {
    free: Vec<(Instant, u64, usize, T)>,
    bytes: u64,
    cap_bytes: u64,
    cap_count: usize,
}

impl<T> FreePool<T> {
    pub(super) const fn new(cap_bytes: u64, cap_count: usize) -> Self {
        Self {
            free: Vec::new(),
            bytes: 0,
            cap_bytes,
            cap_count,
        }
    }

    pub(super) fn set_cap_bytes(&mut self, cap_bytes: u64) {
        self.cap_bytes = cap_bytes;
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.free.len()
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Keep `item` of `bytes` on `dev` from `now`. Returns oldest items evicted past `cap_bytes`
    /// or `cap_count` for off-lock disposal.
    pub(super) fn put(&mut self, now: Instant, bytes: u64, dev: usize, item: T) -> Vec<T> {
        self.bytes = self.bytes.saturating_add(bytes);
        self.free.push((now, bytes, dev, item));
        let mut over = Vec::new();
        while (self.bytes > self.cap_bytes || self.free.len() > self.cap_count) && !self.free.is_empty() {
            let (_, b, _, t) = self.free.remove(0);
            self.bytes = self.bytes.saturating_sub(b);
            over.push(t);
        }
        over
    }

    /// Smallest kept buffer on `dev` with `min <= bytes <= max`, preferring the most recently
    /// returned on ties so unused sizes age out.
    pub(super) fn take(&mut self, dev: usize, min: u64, max: u64) -> Option<T> {
        let i = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, &(_, b, d, _))| d == dev && b >= min && b <= max)
            .min_by_key(|&(i, &(_, b, _, _))| (b, std::cmp::Reverse(i)))?
            .0;
        let (_, b, _, t) = self.free.remove(i);
        self.bytes = self.bytes.saturating_sub(b);
        Some(t)
    }

    /// Largest kept buffer on `dev` with `bytes >= min`, preferring the most recently returned on ties.
    pub(super) fn take_largest_at_least(&mut self, dev: usize, min: u64) -> Option<T> {
        let i = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, &(_, b, d, _))| d == dev && b >= min)
            .max_by_key(|&(i, &(_, b, _, _))| (b, i))?
            .0;
        let (_, b, _, t) = self.free.remove(i);
        self.bytes = self.bytes.saturating_sub(b);
        Some(t)
    }

    /// Evict oldest buffers (any device/size) until at least `need_bytes` are freed.
    /// Returns `None` if all pooled buffers sum to less than `need_bytes` (leaving all kept).
    pub(super) fn take_room(&mut self, need_bytes: u64) -> Option<Vec<T>> {
        if need_bytes == 0 {
            return Some(Vec::new());
        }
        if self.bytes < need_bytes {
            return None;
        }
        let mut freed = 0u64;
        let n = self
            .free
            .iter()
            .take_while(|&&(_, b, ..)| {
                let more = freed < need_bytes;
                freed = freed.saturating_add(b);
                more
            })
            .count();
        Some(
            self.free
                .drain(..n)
                .map(|(_, b, _, t)| {
                    self.bytes = self.bytes.saturating_sub(b);
                    t
                })
                .collect(),
        )
    }

    /// Evict buffers kept for at least `age` at `now`.
    pub(super) fn take_idle(&mut self, now: Instant, age: Duration) -> Vec<T> {
        let n = self
            .free
            .iter()
            .take_while(|&&(at, ..)| now.saturating_duration_since(at) >= age)
            .count();
        self.free
            .drain(..n)
            .map(|(_, b, _, t)| {
                self.bytes = self.bytes.saturating_sub(b);
                t
            })
            .collect()
    }

    /// Remove all entries (for VRAM pressure drain).
    pub(super) fn drain_all(&mut self) -> (Vec<T>, u64) {
        let bytes = std::mem::replace(&mut self.bytes, 0);
        let items = self.free.drain(..).map(|(_, _, _, t)| t).collect();
        (items, bytes)
    }

    #[cfg(test)]
    pub(super) fn remove_device(&mut self, dev: usize) -> Vec<T> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.free.len() {
            if self.free[i].2 == dev {
                let (_, b, _, t) = self.free.remove(i);
                self.bytes = self.bytes.saturating_sub(b);
                out.push(t);
            } else {
                i += 1;
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Tier 1: Shared per-(device, ShareListType) scratch & multi-queue submit gate
// ---------------------------------------------------------------------------

pub(super) enum SharedMark {
    Done(ID3D12Fence, u64),
    /// `ExecuteCommandLists` ran on this queue, then completion marking failed. Treated as
    /// pending for every other queue until replaced by a later successful mark on this queue
    /// or device removal.
    Unknown,
}

pub(super) struct SharedScratch {
    pub(super) scratch: Arc<Scratch>,
    pub(super) list_type: ShareListType,
    pub(super) off: AtomicBool,
    pub(super) off_logged: AtomicBool,
    /// Bumped whenever `marks` changes so a waiter on `Unknown` notices replacement promptly.
    pub(super) marks_gen: AtomicU64,
    /// One entry per queue that submitted a list holding this shared scratch.
    pub(super) marks: Mutex<Vec<(usize, SharedMark)>>,
}

pub(super) enum SharedSlot<S = Arc<SharedScratch>> {
    Ready(S),
    /// A thread is currently calling `CreateCommittedResource` strictly outside `SHARED_SLOTS`.
    /// Concurrent recorders fall back to Tier 2 without blocking on the driver call.
    Creating,
    RetryAfter(Instant),
}

pub(super) struct DeviceTypeShareState<S = Arc<SharedScratch>> {
    pub(super) owner: Option<usize>,
    pub(super) seen: u32,
    pub(super) off: bool,
    pub(super) off_logged: bool,
    pub(super) slot: Option<SharedSlot<S>>,
}

impl<S> Default for DeviceTypeShareState<S> {
    fn default() -> Self {
        Self {
            owner: None,
            seen: 0,
            off: false,
            off_logged: false,
            slot: None,
        }
    }
}

static SHARED_SLOTS: LazyLock<Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState>>> =
    LazyLock::new(Default::default);
static SHARED_SCRATCH_LIST_COUNT: AtomicU64 = AtomicU64::new(0);
static SHARED_SCRATCH_LISTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static SHARED_UNKNOWN_COUNT: AtomicU64 = AtomicU64::new(0);
static SHARED_WAIT_BUDGET_US: AtomicU64 = AtomicU64::new(SHARED_WAIT_TOTAL_DEFAULT_US);

/// Scratch selection counters: `SHARED_HITS + SCRATCH_REUSED + SCRATCH_RECYCLED + SCRATCH_CREATED`
/// equals the exact number of successful `scratch_for_list` selections.
static SHARED_HITS: AtomicU64 = AtomicU64::new(0);
static SCRATCH_REUSED: AtomicU64 = AtomicU64::new(0);
static SCRATCH_RECYCLED: AtomicU64 = AtomicU64::new(0);
static SCRATCH_CREATED: AtomicU64 = AtomicU64::new(0);
/// Indirect command storage counters (separate from scratch counters).
static CMD_RECYCLED: AtomicU64 = AtomicU64::new(0);
static CMD_CREATED: AtomicU64 = AtomicU64::new(0);
static SHARED_WAIT_MS: AtomicU64 = AtomicU64::new(0);
static SHARED_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static SHARED_DISABLES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct PoolTelemetrySnapshot {
    pub(super) shared_hits: u64,
    pub(super) scratch_reused: u64,
    pub(super) scratch_recycled: u64,
    pub(super) scratch_created: u64,
    pub(super) cmd_recycled: u64,
    pub(super) cmd_created: u64,
    pub(super) shared_wait_ms: u64,
    pub(super) shared_wait_timeouts: u64,
    pub(super) shared_disables: u64,
    pub(super) fenced_pending: u64,
}

impl PoolTelemetrySnapshot {
    const ZERO: Self = Self {
        shared_hits: 0,
        scratch_reused: 0,
        scratch_recycled: 0,
        scratch_created: 0,
        cmd_recycled: 0,
        cmd_created: 0,
        shared_wait_ms: 0,
        shared_wait_timeouts: 0,
        shared_disables: 0,
        fenced_pending: 0,
    };

    fn load() -> Self {
        Self {
            shared_hits: SHARED_HITS.load(Ordering::Relaxed),
            scratch_reused: SCRATCH_REUSED.load(Ordering::Relaxed),
            scratch_recycled: SCRATCH_RECYCLED.load(Ordering::Relaxed),
            scratch_created: SCRATCH_CREATED.load(Ordering::Relaxed),
            cmd_recycled: CMD_RECYCLED.load(Ordering::Relaxed),
            cmd_created: CMD_CREATED.load(Ordering::Relaxed),
            shared_wait_ms: SHARED_WAIT_MS.load(Ordering::Relaxed),
            shared_wait_timeouts: SHARED_WAIT_TIMEOUTS.load(Ordering::Relaxed),
            shared_disables: SHARED_DISABLES.load(Ordering::Relaxed),
            fenced_pending: FENCED_RECYCLE_COUNT.load(Ordering::Relaxed),
        }
    }
}

/// Per-window delta tracker for the 2 s split-scratch status line.
pub(super) struct PoolStatusTracker {
    prev: PoolTelemetrySnapshot,
}

impl PoolStatusTracker {
    pub(super) const fn new() -> Self {
        Self {
            prev: PoolTelemetrySnapshot::ZERO,
        }
    }

    pub(super) fn sample(&mut self, cur: PoolTelemetrySnapshot) -> Option<String> {
        let d_shared = cur.shared_hits.saturating_sub(self.prev.shared_hits);
        let d_reused = cur.scratch_reused.saturating_sub(self.prev.scratch_reused);
        let d_recycled = cur
            .scratch_recycled
            .saturating_sub(self.prev.scratch_recycled);
        let d_created = cur
            .scratch_created
            .saturating_sub(self.prev.scratch_created);
        let d_cmd_recycled = cur.cmd_recycled.saturating_sub(self.prev.cmd_recycled);
        let d_cmd_created = cur.cmd_created.saturating_sub(self.prev.cmd_created);
        let d_wait_ms = cur.shared_wait_ms.saturating_sub(self.prev.shared_wait_ms);
        let d_timeouts = cur
            .shared_wait_timeouts
            .saturating_sub(self.prev.shared_wait_timeouts);
        let d_disables = cur
            .shared_disables
            .saturating_sub(self.prev.shared_disables);
        self.prev = cur;

        if d_shared == 0
            && d_reused == 0
            && d_recycled == 0
            && d_created == 0
            && d_cmd_recycled == 0
            && d_cmd_created == 0
            && d_wait_ms == 0
            && d_timeouts == 0
            && d_disables == 0
            && cur.fenced_pending == 0
        {
            return None;
        }

        Some(format!(
            "D3D12.X: split-scratch (2 s): scratch shared +{d_shared} ({}) / reused +{d_reused} ({}) / recycled +{d_recycled} ({}) / created +{d_created} ({}); cmd recycled +{d_cmd_recycled} ({}) / created +{d_cmd_created} ({}); fenced={}; waits +{d_wait_ms} ms ({} ms), timeouts {} (+{d_timeouts}), disables {} (+{d_disables})",
            cur.shared_hits,
            cur.scratch_reused,
            cur.scratch_recycled,
            cur.scratch_created,
            cur.cmd_recycled,
            cur.cmd_created,
            cur.fenced_pending,
            cur.shared_wait_ms,
            cur.shared_wait_timeouts,
            cur.shared_disables,
        ))
    }
}

/// Strict leaf lock for 2 s split-scratch status-line delta rollover (reads only lock-free
/// atomics; never nested with any subsystem mutex).
static STATUS_TRACKER: Mutex<PoolStatusTracker> = Mutex::new(PoolStatusTracker::new());

/// 2-second status line reporting split scratch (`shared`/`reused`/`recycled`/`created`),
/// indirect command storage (`cmd recycled`/`created`), live `fenced` backlog, cross-queue
/// waits (`waits ... ms`), `timeouts`, and `disables`. Returns `None` when completely idle.
pub(crate) fn status_line() -> Option<String> {
    let snap = PoolTelemetrySnapshot::load();
    let mut tracker = STATUS_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    tracker.sample(snap)
}

fn track_shared_scratch_list(list: usize) {
    let mut g = SHARED_SCRATCH_LISTS.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    if set.insert(list) {
        SHARED_SCRATCH_LIST_COUNT.store(set.len() as u64, Ordering::Release);
    }
}

fn untrack_shared_scratch_list(list: usize) {
    if SHARED_SCRATCH_LIST_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut g = SHARED_SCRATCH_LISTS.lock().unwrap();
    if let Some(set) = g.as_mut() {
        if set.remove(&list) {
            SHARED_SCRATCH_LIST_COUNT.store(set.len() as u64, Ordering::Release);
        }
    }
}

/// Atomically reserve up to `want_us` microseconds from `budget_us` using a CAS loop.
fn reserve_budget_us(budget_us: &AtomicU64, want_us: u64) -> u64 {
    if want_us == 0 {
        return 0;
    }
    let mut cur = budget_us.load(Ordering::Acquire);
    loop {
        if cur == 0 {
            return 0;
        }
        let take = cur.min(want_us);
        let next = cur - take;
        match budget_us.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return take,
            Err(now) => cur = now,
        }
    }
}

pub(super) struct SharedWaitBudgetLease<'a> {
    budget_us: &'a AtomicU64,
    reserved_us: u64,
    pub(super) remaining: Duration,
    polled_total: Duration,
}

impl<'a> SharedWaitBudgetLease<'a> {
    pub(super) fn reserve(budget_us: &'a AtomicU64, want_us: u64) -> Option<Self> {
        let reserved_us = reserve_budget_us(budget_us, want_us);
        (reserved_us > 0).then(|| Self {
            budget_us,
            reserved_us,
            remaining: Duration::from_micros(reserved_us),
            polled_total: Duration::ZERO,
        })
    }

    pub(super) fn record_poll(&mut self, polled: Duration) {
        self.remaining = self.remaining.saturating_sub(polled);
        self.polled_total += polled;
    }

    pub(super) fn finish(self) -> Duration {
        self.polled_total
    }
}

impl Drop for SharedWaitBudgetLease<'_> {
    fn drop(&mut self) {
        if self.reserved_us > 0 {
            let spent_us = self.polled_total.as_micros().min(self.reserved_us as u128) as u64;
            let refund = self.reserved_us.saturating_sub(spent_us);
            self.reserved_us = 0;
            if refund > 0 {
                self.budget_us.fetch_add(refund, Ordering::AcqRel);
            }
        }
    }
}

fn dec_shared_unknown_count(counter: &AtomicU64) {
    let mut cur = counter.load(Ordering::Acquire);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(now) => cur = now,
        }
    }
}

unsafe fn shared_device_removed(shared: &SharedScratch) -> bool {
    let mut dev: Option<ID3D12Device> = None;
    shared.scratch.buffer.GetDevice(&mut dev).is_ok()
        && dev.is_some_and(|d| d.GetDeviceRemovedReason().is_err())
}

fn log_shared_disabled_second_queue(ty: ShareListType, owner: usize, foreign: usize) {
    crate::xlog_info!(
        "D3D12.X: shared {} split scratch disabled after second queue q{} (type {}) received split work (first queue q{}, type {})",
        ty.label(),
        list_x::queue_id(foreign),
        list_x::queue_type_str(foreign),
        list_x::queue_id(owner),
        list_x::queue_type_str(owner),
    );
}

/// Pure multi-queue policy transition for `(dev, ty)`. Returns `(log_pair, newly_disabled)`:
/// `log_pair` is `Some((owner, foreign))` the first time a second queue disables sharing for
/// `(dev, ty)` so the caller can log outside locks; `newly_disabled` is `true` only on the
/// first off transition so `SHARED_DISABLES` is never double-counted.
pub(super) fn note_queue_use_in<S>(
    map: &mut HashMap<(usize, ShareListType), DeviceTypeShareState<S>>,
    dev: usize,
    ty: ShareListType,
    queue: usize,
    mut on_disable: impl FnMut(&S) -> (bool, bool),
) -> (Option<(usize, usize)>, bool) {
    let entry = map.entry((dev, ty)).or_default();
    match entry.owner {
        None => {
            entry.owner = Some(queue);
            entry.seen = 1;
            (None, false)
        }
        Some(owner) if owner == queue => {
            entry.seen = entry.seen.saturating_add(1);
            (None, false)
        }
        Some(owner) => {
            let was_off = entry.off;
            entry.off = true;
            let (already_off, already_logged) = match entry.slot.as_ref() {
                Some(SharedSlot::Ready(sh)) => on_disable(sh),
                _ => (false, false),
            };
            let newly_disabled = !was_off && !already_off;
            let log_pair = if !entry.off_logged && !already_logged {
                entry.off_logged = true;
                Some((owner, queue))
            } else {
                entry.off_logged = true;
                None
            };
            (log_pair, newly_disabled)
        }
    }
}

fn note_scratch_queue_use(dev: usize, ty: ShareListType, queue: usize) {
    if dev == 0 || queue == 0 {
        return;
    }
    let (log_pair, newly_disabled) = {
        let mut slots = SHARED_SLOTS.lock().unwrap();
        note_queue_use_in(&mut slots, dev, ty, queue, |sh| {
            let prev_off = sh.off.swap(true, Ordering::AcqRel);
            let prev_logged = sh.off_logged.swap(true, Ordering::AcqRel);
            (prev_off, prev_logged)
        })
    };
    if newly_disabled {
        SHARED_DISABLES.fetch_add(1, Ordering::Relaxed);
    }
    if let Some((owner, foreign)) = log_pair {
        log_shared_disabled_second_queue(ty, owner, foreign);
    }
}

fn record_shared_mark(
    marks: &mut Vec<(usize, SharedMark)>,
    unknown_count: &AtomicU64,
    queue: usize,
    next: SharedMark,
) {
    if let Some((_, existing)) = marks.iter_mut().find(|(q, _)| *q == queue) {
        match (existing, next) {
            (SharedMark::Done(ef, ev), SharedMark::Done(nf, nv)) if ef.as_raw() == nf.as_raw() => {
                *ev = (*ev).max(nv);
            }
            (slot @ SharedMark::Unknown, SharedMark::Done(nf, nv)) => {
                *slot = SharedMark::Done(nf, nv);
                dec_shared_unknown_count(unknown_count);
            }
            (slot @ SharedMark::Done(..), SharedMark::Done(nf, nv)) => {
                *slot = SharedMark::Done(nf, nv);
            }
            (slot @ SharedMark::Done(..), SharedMark::Unknown) => {
                *slot = SharedMark::Unknown;
                unknown_count.fetch_add(1, Ordering::Release);
            }
            (SharedMark::Unknown, SharedMark::Unknown) => {}
        }
    } else {
        if matches!(next, SharedMark::Unknown) {
            unknown_count.fetch_add(1, Ordering::Release);
        }
        marks.push((queue, next));
    }
}

/// Core multi-queue submit guard operating directly on a `SharedScratch`'s mark table.
/// Separated so unit tests can exercise single-queue, foreign-queue wait, bounded timeout,
/// and `Unknown` fallback with fake fences and isolated counters without a GPU.
#[allow(clippy::too_many_arguments)]
unsafe fn with_shared_marks_submit<F>(
    queue: usize,
    shared_lists: u64,
    list_type: ShareListType,
    off: &AtomicBool,
    off_logged: &AtomicBool,
    marks_gen: &AtomicU64,
    marks_lock: &Mutex<Vec<(usize, SharedMark)>>,
    unknown_count: &AtomicU64,
    wait_limit: Duration,
    total_budget_us: &AtomicU64,
    wait_ms_counter: &AtomicU64,
    timeout_counter: &AtomicU64,
    disable_counter: &AtomicU64,
    device_removed: impl Fn() -> bool,
    run: F,
) -> Result<Option<(ID3D12Fence, u64)>, ()>
where
    F: FnOnce() -> Result<Option<(ID3D12Fence, u64)>, ()>,
{
    let mut budget_lease: Option<SharedWaitBudgetLease<'_>> = None;
    let mut timed_out = false;
    let mut marks = marks_lock.lock().unwrap();

    loop {
        let has_unknown = marks.iter().any(|(_, m)| matches!(m, SharedMark::Unknown));
        let dev_removed = has_unknown && device_removed();
        marks.retain(|(_, m)| match m {
            SharedMark::Done(fence, val) => fence_state(fence, *val) == FenceState::Pending,
            SharedMark::Unknown => {
                if dev_removed {
                    dec_shared_unknown_count(unknown_count);
                    false
                } else {
                    true
                }
            }
        });

        let mut foreign_fences: Vec<(ID3D12Fence, u64)> = Vec::new();
        let mut foreign_unknown = false;
        let mut first_foreign_q: Option<usize> = None;
        for (mq, m) in marks.iter() {
            if *mq == queue {
                continue;
            }
            if first_foreign_q.is_none() {
                first_foreign_q = Some(*mq);
            }
            match m {
                SharedMark::Done(f, v) => foreign_fences.push((f.clone(), *v)),
                SharedMark::Unknown => foreign_unknown = true,
            }
        }
        if foreign_fences.is_empty() && !foreign_unknown {
            break;
        }

        if !off.swap(true, Ordering::AcqRel) {
            disable_counter.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(fq) = first_foreign_q {
            if !off_logged.swap(true, Ordering::AcqRel) {
                log_shared_disabled_second_queue(list_type, fq, queue);
            }
        }

        let lease = match budget_lease.as_mut() {
            Some(lease) => lease,
            None => {
                let want_us = wait_limit.as_micros().min(u64::MAX as u128) as u64;
                let Some(lease) = SharedWaitBudgetLease::reserve(total_budget_us, want_us) else {
                    timed_out = true;
                    break;
                };
                budget_lease.insert(lease)
            }
        };
        if lease.remaining.is_zero() {
            timed_out = true;
            break;
        }
        let poll_rem = lease.remaining;
        let gen = marks_gen.load(Ordering::Acquire);
        drop(marks);

        let _pc = pso_async::pc_call();
        let poll_start = Instant::now();
        let deadline = poll_start + poll_rem;
        if !foreign_fences.is_empty() {
            let _ = alloc_pool::poll_fences_until(&foreign_fences, deadline);
        }
        if foreign_unknown && Instant::now() < deadline {
            let mut polls = 0u32;
            while Instant::now() < deadline {
                if marks_gen.load(Ordering::Acquire) != gen || device_removed() {
                    break;
                }
                if polls < 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
                polls += 1;
            }
        }
        let polled = poll_start.elapsed();
        gpu_watchdog::own_wait(polled);
        if let Some(lease) = budget_lease.as_mut() {
            lease.record_poll(polled);
        }
        drop(_pc);

        marks = marks_lock.lock().unwrap();
    }

    let waited = budget_lease
        .take()
        .map_or(Duration::ZERO, SharedWaitBudgetLease::finish);
    if !waited.is_zero() {
        let ms = waited.as_micros().div_ceil(1000).min(u64::MAX as u128) as u64;
        wait_ms_counter.fetch_add(ms, Ordering::Relaxed);
    }

    if timed_out {
        let total = timeout_counter.fetch_add(shared_lists, Ordering::Relaxed) + shared_lists;
        crate::xlog_warn!(
            "D3D12.X: shared {} split scratch wait timed out on q{} (type {}) after {:.1} ms ({shared_lists} list(s), {total} total) – executing as recorded",
            list_type.label(),
            list_x::queue_id(queue),
            list_x::queue_type_str(queue),
            waited.as_secs_f64() * 1e3,
        );
    }

    let res = run();
    match &res {
        Ok(Some((fence, val))) => {
            record_shared_mark(
                &mut marks,
                unknown_count,
                queue,
                SharedMark::Done(fence.clone(), *val),
            );
            marks_gen.fetch_add(1, Ordering::Release);
        }
        Ok(None) | Err(()) => {
            if !off.swap(true, Ordering::AcqRel) {
                disable_counter.fetch_add(1, Ordering::Relaxed);
            }
            record_shared_mark(&mut marks, unknown_count, queue, SharedMark::Unknown);
            marks_gen.fetch_add(1, Ordering::Release);
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!(
                    "D3D12.X: shared {} split scratch submission mark failed on q{} (type {}); disabling shared scratch and treating queue work as pending until a later mark succeeds",
                    list_type.label(),
                    list_x::queue_id(queue),
                    list_x::queue_type_str(queue),
                );
            }
        }
    }
    drop(marks);
    res
}

/// Gate hook around native `ExecuteCommandLists` + completion marking inside `queue`'s submit
/// lease (`alloc_pool::SubmissionGate::submit_inner`). Pays one atomic load when no command list
/// currently holds a Tier 1 shared scratch.
pub(in crate::hle::d3d12x) unsafe fn with_shared_scratch_submit(
    queue: *mut c_void,
    lists: &[*mut c_void],
    run: impl FnOnce() -> Result<Option<(ID3D12Fence, u64)>, ()>,
) -> Result<Option<(ID3D12Fence, u64)>, ()> {
    if queue.is_null() || lists.is_empty() || SHARED_SCRATCH_LIST_COUNT.load(Ordering::Acquire) == 0 {
        return run();
    }
    let tracked: Vec<usize> = {
        let g = SHARED_SCRATCH_LISTS.lock().unwrap();
        let Some(set) = g.as_ref() else {
            drop(g);
            return run();
        };
        lists.iter().map(|&l| l as usize).filter(|l| set.contains(l)).collect()
    };
    if tracked.is_empty() {
        return run();
    }
    let mut shared: Option<Arc<SharedScratch>> = None;
    let mut shared_lists = 0u64;
    {
        let g = LIST_RECORDINGS.lock().unwrap();
        for l in tracked {
            if let Some(sh) = g.get(&l).and_then(|r| r.shared.as_ref()) {
                shared_lists += 1;
                if shared.is_none() {
                    shared = Some(Arc::clone(sh));
                }
            }
        }
    }
    let Some(shared) = shared else {
        return run();
    };
    with_shared_marks_submit(
        queue as usize,
        shared_lists,
        shared.list_type,
        &shared.off,
        &shared.off_logged,
        &shared.marks_gen,
        &shared.marks,
        &SHARED_UNKNOWN_COUNT,
        SHARED_WAIT_LIMIT_DEFAULT,
        &SHARED_WAIT_BUDGET_US,
        &SHARED_WAIT_MS,
        &SHARED_WAIT_TIMEOUTS,
        &SHARED_DISABLES,
        || shared_device_removed(&shared),
        run,
    )
}

/// Replace any `SharedMark::Unknown` left by a prior failed mark on `queue` with a later
/// successful mark on that same queue (which covers all earlier work of `queue`).
pub(in crate::hle::d3d12x) fn resolve_shared_unknown_mark(queue: usize, fence: &ID3D12Fence, value: u64) {
    if queue == 0 || SHARED_UNKNOWN_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let shared_list: Vec<Arc<SharedScratch>> = {
        let slots = SHARED_SLOTS.lock().unwrap();
        slots
            .values()
            .filter_map(|e| match &e.slot {
                Some(SharedSlot::Ready(sh)) => Some(Arc::clone(sh)),
                _ => None,
            })
            .collect()
    };
    for sh in shared_list {
        let mut marks = sh.marks.lock().unwrap();
        if let Some((_, slot)) = marks
            .iter_mut()
            .find(|(q, m)| *q == queue && matches!(m, SharedMark::Unknown))
        {
            *slot = SharedMark::Done(fence.clone(), value);
            dec_shared_unknown_count(&SHARED_UNKNOWN_COUNT);
            sh.marks_gen.fetch_add(1, Ordering::Release);
        }
    }
}

// ---------------------------------------------------------------------------
// Tier 2: Per-list recordings, fenced recycle queue, and bounded free pools
// ---------------------------------------------------------------------------

struct ListRec {
    allocator: usize,
    dev: usize,
    list_type: Option<ShareListType>,
    shared: Option<Arc<SharedScratch>>,
    shared_refused: bool,
    private_scratches: Vec<Arc<Scratch>>,
    private_commands: Vec<Arc<CommandStorage>>,
    indirect_stats: Vec<Arc<IndirectStatsBuf>>,
    pipelines: Vec<(ID3D12PipelineState, Arc<Chain>, Option<TailPieces>)>,
    marks: Vec<(usize, ID3D12Fence, u64)>,
    untracked: bool,
}

struct AllocatorHeld {
    scratches: Vec<Arc<Scratch>>,
    commands: Vec<Arc<CommandStorage>>,
    indirect_stats: Vec<Arc<IndirectStatsBuf>>,
    shared: Option<Arc<SharedScratch>>,
    pipelines: Vec<(ID3D12PipelineState, Arc<Chain>, Option<TailPieces>)>,
}

struct FencedRecycleBatch {
    scratches: Vec<Arc<Scratch>>,
    commands: Vec<Arc<CommandStorage>>,
    indirect_stats: Vec<Arc<IndirectStatsBuf>>,
    shared: Option<Arc<SharedScratch>>,
    pipelines: Vec<(ID3D12PipelineState, Arc<Chain>, Option<TailPieces>)>,
}

/// Per-queue FIFO queue of fence-gated recycle batches.
///
/// Single-queue batches (the 99.9%+ common case) live in a `VecDeque` keyed by
/// `(queue, fence_raw)` so `pop_completed` checks only the head of each active queue in O(1)
/// `pop_front` and **early-exits** on the first pending head instead of scanning O(n) tail
/// entries. Rare multi-mark batches live in `multi` and reclaim with O(1) `swap_remove`.
pub(super) struct FencedRecycleQueue<B> {
    per_queue: HashMap<(usize, usize), VecDeque<(ID3D12Fence, u64, B)>>,
    multi: Vec<(Vec<(ID3D12Fence, u64)>, B)>,
    len: usize,
}

impl<B> FencedRecycleQueue<B> {
    pub(super) fn new() -> Self {
        Self {
            per_queue: HashMap::new(),
            multi: Vec::new(),
            len: 0,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn push(&mut self, mut marks: Vec<(usize, ID3D12Fence, u64)>, batch: B) {
        if marks.len() == 1 {
            let (q, fence, val) = marks.pop().unwrap();
            let key = (q, fence.as_raw() as usize);
            let deque = self.per_queue.entry(key).or_default();
            if deque.back().is_none_or(|(_, last, _)| *last <= val) {
                deque.push_back((fence, val, batch));
            } else {
                // Rare out-of-order list reset on the same queue: preserve ascending fence order
                // so early-exit at `front()` never stalls an earlier mark behind a later one.
                let pos = deque
                    .iter()
                    .rposition(|(_, v, _)| *v <= val)
                    .map_or(0, |i| i + 1);
                deque.insert(pos, (fence, val, batch));
            }
        } else {
            let pairs: Vec<(ID3D12Fence, u64)> =
                marks.into_iter().map(|(_, f, v)| (f, v)).collect();
            self.multi.push((pairs, batch));
        }
        self.len += 1;
    }

    pub(super) fn pop_completed(
        &mut self,
        mut check: impl FnMut(&ID3D12Fence, u64) -> FenceState,
    ) -> Vec<B> {
        let mut ready = Vec::new();
        for deque in self.per_queue.values_mut() {
            while let Some((fence, val, _)) = deque.front() {
                if check(fence, *val) == FenceState::Completed {
                    let (_, _, batch) = deque.pop_front().unwrap();
                    self.len -= 1;
                    ready.push(batch);
                } else {
                    // Early-exit: FIFO queue tail stays parked without polling.
                    break;
                }
            }
        }
        self.per_queue.retain(|_, deque| !deque.is_empty());

        let mut i = 0;
        while i < self.multi.len() {
            let done = self.multi[i]
                .0
                .iter()
                .all(|(f, v)| check(f, *v) == FenceState::Completed);
            if done {
                let (_, batch) = self.multi.swap_remove(i);
                self.len -= 1;
                ready.push(batch);
            } else {
                i += 1;
            }
        }
        ready
    }
}

static TRACKED_LIST_COUNT: AtomicU64 = AtomicU64::new(0);
static LIST_RECORDINGS: LazyLock<Mutex<HashMap<usize, ListRec>>> = LazyLock::new(Default::default);
static RECORDINGS: LazyLock<Mutex<HashMap<usize, Vec<AllocatorHeld>>>> = LazyLock::new(Default::default);
static FENCED_RECYCLE_COUNT: AtomicU64 = AtomicU64::new(0);
static FENCED_RECYCLE: LazyLock<Mutex<FencedRecycleQueue<FencedRecycleBatch>>> =
    LazyLock::new(|| Mutex::new(FencedRecycleQueue::new()));
static FREE_SCRATCH: Mutex<FreePool<Scratch>> = Mutex::new(FreePool::new(384 << 20, FREE_SCRATCH_MAX_COUNT));
static FREE_COMMANDS: Mutex<FreePool<CommandStorage>> =
    Mutex::new(FreePool::new(FREE_COMMANDS_MAX_BYTES, FREE_COMMANDS_MAX_COUNT));

/// Selected scratch buffer and metadata for one split dispatch recording.
pub(super) struct ScratchChoice {
    pub(super) scratch: Arc<Scratch>,
    pub(super) used: bool,
    pub(super) shrunk: bool,
    pub(super) shared: Option<Arc<SharedScratch>>,
    pub(super) shared_refused: bool,
    pub(super) list_type: Option<ShareListType>,
}

fn let_go_scratch(bufs: Vec<Scratch>) {
    for s in bufs {
        let raw = s.buffer.as_raw() as usize;
        real::claim_committed_default(raw, real::CommittedOwner::LetGo);
        let r = s.buffer.clone();
        drop(s);
        late_release::let_go("a split scratch buffer", r);
    }
}

fn let_go_commands(bufs: Vec<CommandStorage>) {
    for c in bufs {
        real::claim_committed_default(c.buffer.as_raw() as usize, real::CommittedOwner::LetGo);
        late_release::let_go("a split command buffer", c.buffer);
    }
}

fn let_go_shared_scratch(evicted: Vec<Arc<SharedScratch>>) {
    let mut scratches = Vec::new();
    for sh in evicted {
        if let Ok(sh) = Arc::try_unwrap(sh) {
            if let Ok(s) = Arc::try_unwrap(sh.scratch) {
                scratches.push(s);
            }
        }
    }
    let_go_scratch(scratches);
}

/// Remove duplicate `Arc` pointers in place so simultaneous completion of lists sharing one
/// buffer via `list_follows` leaves `strong_count == 1` for `Arc::try_unwrap`. Because one
/// copy stays in `arcs`, dropping duplicates can never drop `T` under any lock.
pub(super) fn dedup_arcs<T>(arcs: &mut Vec<Arc<T>>) {
    let mut i = 0;
    while i < arcs.len() {
        if arcs[..i].iter().any(|prev| Arc::ptr_eq(prev, &arcs[i])) {
            let dup = arcs.swap_remove(i);
            debug_assert!(Arc::strong_count(&dup) >= 2);
            drop(dup);
        } else {
            i += 1;
        }
    }
}

/// Move uniquely-owned `Scratch` and `CommandStorage` values into the bounded free pools.
/// Returns `(evicted_scratches, evicted_commands, still_shared_scratches, still_shared_commands)`
/// so all drops and `late_release::let_go` calls happen strictly off-lock.
fn recycle_arcs_into_pools(
    mut scratches: Vec<Arc<Scratch>>,
    mut commands: Vec<Arc<CommandStorage>>,
) -> (Vec<Scratch>, Vec<CommandStorage>, Vec<Arc<Scratch>>, Vec<Arc<CommandStorage>>) {
    dedup_arcs(&mut scratches);
    dedup_arcs(&mut commands);
    let now = Instant::now();
    let idle_age = effective_free_idle_age(scratch_pool_pressure_active());
    let mut gone_scratch = Vec::new();
    let mut keep_scratch_arcs = Vec::new();
    if !scratches.is_empty() {
        let cap = scratch_total();
        let mut free = FREE_SCRATCH.lock().unwrap();
        free.set_cap_bytes(cap);
        gone_scratch.extend(free.take_idle(now, idle_age));
        for arc in scratches {
            match Arc::try_unwrap(arc) {
                Ok(s) => {
                    let bytes = s.bytes;
                    let dev = s.dev;
                    gone_scratch.extend(free.put(now, bytes, dev, s));
                }
                Err(still) => keep_scratch_arcs.push(still),
            }
        }
    }
    let mut gone_commands = Vec::new();
    let mut keep_command_arcs = Vec::new();
    if !commands.is_empty() {
        let mut free = FREE_COMMANDS.lock().unwrap();
        gone_commands.extend(free.take_idle(now, idle_age));
        for arc in commands {
            match Arc::try_unwrap(arc) {
                Ok(c) => {
                    let bytes = c.bytes;
                    let dev = c.dev;
                    gone_commands.extend(free.put(now, bytes, dev, c));
                }
                Err(still) => keep_command_arcs.push(still),
            }
        }
    }
    (gone_scratch, gone_commands, keep_scratch_arcs, keep_command_arcs)
}

/// Harvest completed batches from `FENCED_RECYCLE` into `FREE_SCRATCH` / `FREE_COMMANDS` in
/// O(active_queues + completed) time via per-queue FIFO head checks, dropping pipelines, shared
/// refs, stats buffers, and evicted buffers strictly off-lock.
pub(super) fn reclaim_fenced() -> usize {
    if FENCED_RECYCLE_COUNT.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut ready_scratches: Vec<Arc<Scratch>> = Vec::new();
    let mut ready_commands: Vec<Arc<CommandStorage>> = Vec::new();
    let mut drop_stats: Vec<Arc<IndirectStatsBuf>> = Vec::new();
    let mut drop_pipelines: Vec<(ID3D12PipelineState, Arc<Chain>, Option<TailPieces>)> = Vec::new();
    let mut drop_shared: Vec<Arc<SharedScratch>> = Vec::new();
    let reclaimed;
    let (gs, gc, ks, kc) = {
        let mut fenced = FENCED_RECYCLE.lock().unwrap();
        let ready = fenced.pop_completed(|f, v| unsafe { fence_state(f, v) });
        reclaimed = ready.len();
        for batch in ready {
            ready_scratches.extend(batch.scratches);
            ready_commands.extend(batch.commands);
            drop_stats.extend(batch.indirect_stats);
            drop_pipelines.extend(batch.pipelines);
            if let Some(sh) = batch.shared {
                drop_shared.push(sh);
            }
        }
        FENCED_RECYCLE_COUNT.store(fenced.len() as u64, Ordering::Release);
        // Move reclaimed buffers into FREE_SCRATCH/FREE_COMMANDS while holding FENCED_RECYCLE so
        // no concurrent thread observes a gap where buffers are in neither queue nor free pool.
        recycle_arcs_into_pools(ready_scratches, ready_commands)
    };
    drop(drop_shared);
    drop(drop_stats);
    drop(drop_pipelines);
    drop(ks);
    drop(kc);
    let_go_scratch(gs);
    let_go_commands(gc);
    reclaimed
}

fn take_free_scratch(dev: usize, min: u64, max: u64) -> Option<Scratch> {
    let idle_age = effective_free_idle_age(scratch_pool_pressure_active());
    let (gone, picked) = {
        let mut free = FREE_SCRATCH.lock().unwrap();
        let gone = free.take_idle(Instant::now(), idle_age);
        let picked = free.take(dev, min, max);
        (gone, picked)
    };
    let_go_scratch(gone);
    picked
}

fn take_largest_free_scratch(dev: usize, min: u64) -> Option<Scratch> {
    let idle_age = effective_free_idle_age(scratch_pool_pressure_active());
    let (gone, picked) = {
        let mut free = FREE_SCRATCH.lock().unwrap();
        let gone = free.take_idle(Instant::now(), idle_age);
        let picked = free.take_largest_at_least(dev, min);
        (gone, picked)
    };
    let_go_scratch(gone);
    picked
}

/// Evict idle pooled buffers when headroom is tight. Under `UCL_SPLIT_SCRATCH_RETIRED=1`,
/// `let_go_scratch` releases ledger charge asynchronously via `late_release` (~10-20 ms) while
/// immediately breaking the 2 s idle pinning window.
fn evict_free_scratch_room(need_bytes: u64) {
    if need_bytes == 0 {
        return;
    }
    let gone = {
        let mut free = FREE_SCRATCH.lock().unwrap();
        free.take_room(need_bytes)
    };
    if let Some(gone) = gone {
        let_go_scratch(gone);
    }
}

fn take_free_commands(dev: usize, min: u64) -> Option<CommandStorage> {
    let idle_age = effective_free_idle_age(scratch_pool_pressure_active());
    let (gone, picked) = {
        let mut free = FREE_COMMANDS.lock().unwrap();
        let gone = free.take_idle(Instant::now(), idle_age);
        let picked = free.take(dev, min, u64::MAX);
        (gone, picked)
    };
    let_go_commands(gone);
    picked
}

pub(super) enum SharedAcquireAttempt<S = Arc<SharedScratch>> {
    /// Existing `SharedSlot::Ready` reused (`None`) or freshly created off-lock (`Some(bytes)`).
    Found(S, SharedSelection, Option<u64>),
    NeedRoom(u64),
    Refused,
    RetryLater,
}

/// Core Tier 1 shared-scratch acquisition state machine.
///
/// Guarantees **zero driver calls (`CreateCommittedResource`) while holding `slots_lock`**:
/// 1. Under `slots_lock`: reuse `Ready`, bail on `off` / `Creating` / active `RetryAfter`, or
///    reserve exact `LEDGER` bytes and transition the slot to `SharedSlot::Creating`.
/// 2. **Off-lock** (with a panic-safe `CreatingSlotGuard` + uncommitted `Reservation`): call
///    `create_off_lock(sel.bytes)`.
/// 3. Re-lock `slots_lock`: publish `Ready` only if the entry still exists, `!entry.off`, and
///    slot is still `Creating`; otherwise roll back `LEDGER` and run `on_discard` strictly
///    off-lock so concurrent `note_scratch_queue_use` disables or `remove_device_for_test`
///    removals are never overwritten.
#[allow(clippy::too_many_arguments)]
pub(super) fn acquire_shared_in<S, B>(
    slots_lock: &Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<S>>>,
    ledger: &super::Ledger,
    key: (usize, ShareListType),
    raw_ty: D3D12_COMMAND_LIST_TYPE,
    shared_bytes: u64,
    want: u64,
    group: u64,
    total: u64,
    share_after: u32,
    allow_room_retry: bool,
    get_bytes: impl Fn(&S) -> u64,
    is_off: impl Fn(&S) -> bool,
    create_off_lock: impl FnOnce(u64) -> Option<B>,
    wrap: impl FnOnce(B, u64, u64) -> S,
    on_discard: impl FnOnce(B),
) -> SharedAcquireAttempt<S>
where
    S: Clone,
{
    enum Phase1<'a, S> {
        Ready(S, SharedSelection),
        NeedRoom(u64),
        Refused,
        RetryLater,
        Create(SharedSelection, super::Reservation<'a>),
    }

    let phase1 = {
        let mut slots = slots_lock.lock().unwrap();
        let entry = if share_after == 0 {
            slots.entry(key).or_default()
        } else {
            match slots.get_mut(&key) {
                Some(entry) => entry,
                None => return SharedAcquireAttempt::Refused,
            }
        };
        let Some(sel) = evaluate_shared_selection(
            Some(shared_bytes),
            Some(raw_ty),
            true,
            want,
            group,
            entry.off,
            entry.seen,
            Some(share_after),
        ) else {
            return SharedAcquireAttempt::Refused;
        };
        match &entry.slot {
            Some(SharedSlot::Ready(existing)) => {
                if is_off(existing) {
                    entry.off = true;
                    Phase1::Refused
                } else if let Some(existing_sel) = evaluate_shared_selection(
                    Some(get_bytes(existing)),
                    Some(raw_ty),
                    true,
                    want,
                    group,
                    false,
                    entry.seen,
                    Some(share_after),
                ) {
                    Phase1::Ready(existing.clone(), existing_sel)
                } else {
                    Phase1::Refused
                }
            }
            Some(SharedSlot::Creating) => Phase1::RetryLater,
            Some(SharedSlot::RetryAfter(until)) if Instant::now() < *until => Phase1::RetryLater,
            None | Some(SharedSlot::RetryAfter(_)) => match ledger.reserve_exact(sel.bytes, total) {
                Some(res) => {
                    entry.slot = Some(SharedSlot::Creating);
                    Phase1::Create(sel, res)
                }
                None if allow_room_retry => {
                    let over = ledger
                        .charged_bytes()
                        .saturating_add(sel.bytes)
                        .saturating_sub(total);
                    Phase1::NeedRoom(over)
                }
                None => {
                    entry.slot = Some(SharedSlot::RetryAfter(Instant::now() + SHARED_RETRY_BACKOFF));
                    Phase1::RetryLater
                }
            },
        }
    };

    let (sel, res) = match phase1 {
        Phase1::Ready(sh, sel) => return SharedAcquireAttempt::Found(sh, sel, None),
        Phase1::NeedRoom(over) => return SharedAcquireAttempt::NeedRoom(over),
        Phase1::Refused => return SharedAcquireAttempt::Refused,
        Phase1::RetryLater => return SharedAcquireAttempt::RetryLater,
        Phase1::Create(sel, res) => (sel, res),
    };

    struct CreatingSlotGuard<'a, S> {
        slots: &'a Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<S>>>,
        key: (usize, ShareListType),
        armed: bool,
    }
    impl<S> Drop for CreatingSlotGuard<'_, S> {
        fn drop(&mut self) {
            if self.armed {
                let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = slots.get_mut(&self.key) {
                    if matches!(entry.slot, Some(SharedSlot::Creating)) {
                        entry.slot = None;
                    }
                }
            }
        }
    }

    let mut guard = CreatingSlotGuard {
        slots: slots_lock,
        key,
        armed: true,
    };
    // Re-bind `res` after `guard` so on panic unwind `res` drops BEFORE `guard`: `LEDGER`
    // releases the reserved bytes before `SharedSlot::Creating` clears to `None`.
    let res = res;

    // Strictly OFF-LOCK: `slots_lock` is not held during `CreateCommittedResource`.
    let created = create_off_lock(sel.bytes);

    let mut discard_buf: Option<B> = None;
    let outcome = {
        let mut slots = slots_lock.lock().unwrap();
        guard.armed = false;
        match created {
            None => {
                drop(res);
                if let Some(entry) = slots.get_mut(&key) {
                    if matches!(entry.slot, Some(SharedSlot::Creating)) {
                        entry.slot = if entry.off {
                            None
                        } else {
                            Some(SharedSlot::RetryAfter(Instant::now() + SHARED_RETRY_BACKOFF))
                        };
                    }
                }
                SharedAcquireAttempt::RetryLater
            }
            Some(buf) => {
                let can_publish = slots
                    .get(&key)
                    .is_some_and(|e| !e.off && matches!(e.slot, Some(SharedSlot::Creating)));
                if can_publish {
                    let charged = res.commit();
                    let made = wrap(buf, sel.bytes, charged);
                    let entry = slots.get_mut(&key).unwrap();
                    entry.slot = Some(SharedSlot::Ready(made.clone()));
                    SharedAcquireAttempt::Found(made, sel, Some(sel.bytes))
                } else {
                    drop(res);
                    if let Some(entry) = slots.get_mut(&key) {
                        if matches!(entry.slot, Some(SharedSlot::Creating)) {
                            entry.slot = None;
                        }
                    }
                    discard_buf = Some(buf);
                    SharedAcquireAttempt::Refused
                }
            }
        }
    };
    if let Some(buf) = discard_buf {
        on_discard(buf);
    }
    outcome
}

#[allow(clippy::too_many_arguments)]
unsafe fn try_acquire_shared(
    dev: &ID3D12Device,
    dev_raw: usize,
    raw_ty: D3D12_COMMAND_LIST_TYPE,
    st: ShareListType,
    shared_bytes: u64,
    want: u64,
    group: u64,
    total: u64,
    share_after: u32,
    allow_room_retry: bool,
) -> SharedAcquireAttempt {
    acquire_shared_in(
        &SHARED_SLOTS,
        &LEDGER,
        (dev_raw, st),
        raw_ty,
        shared_bytes,
        want,
        group,
        total,
        share_after,
        allow_room_retry,
        |sh: &Arc<SharedScratch>| sh.scratch.bytes,
        |sh: &Arc<SharedScratch>| sh.off.load(Ordering::Acquire),
        |bytes| scratch_buffer(dev, bytes),
        |buffer, bytes, charged| {
            SCRATCH_CREATED.fetch_add(1, Ordering::Relaxed);
            LIVE.fetch_add(bytes, Ordering::Relaxed);
            LIVE_BUFFERS.fetch_add(1, Ordering::Relaxed);
            PEAK.fetch_max(charged, Ordering::Relaxed);
            Arc::new(SharedScratch {
                scratch: Arc::new(Scratch {
                    buffer,
                    bytes,
                    dev: dev_raw,
                }),
                list_type: st,
                off: AtomicBool::new(false),
                off_logged: AtomicBool::new(false),
                marks_gen: AtomicU64::new(0),
                marks: Mutex::new(Vec::new()),
            })
        },
        |buffer| {
            real::claim_committed_default(buffer.as_raw() as usize, real::CommittedOwner::LetGo);
            late_release::let_go("a discarded split scratch buffer", buffer);
        },
    )
}

unsafe fn try_shared_scratch(
    dev: &ID3D12Device,
    dev_raw: usize,
    list: usize,
    want: u64,
    group: u64,
    total: u64,
) -> (Option<ScratchChoice>, bool, Option<ShareListType>) {
    let Some(shared_bytes) = shared_scratch_bytes_for_device(dev.as_raw()) else {
        return (None, false, None);
    };
    if !shared_fits_group(shared_bytes, group) {
        return (None, false, None);
    }

    // Fast path: reuse an existing shared scratch already bound to this recording, or skip
    // repeated slow checks if this recording already saw sharing refused.
    if TRACKED_LIST_COUNT.load(Ordering::Acquire) > 0 {
        let cached = {
            let g = LIST_RECORDINGS.lock().unwrap();
            g.get(&list).map(|r| (r.shared.clone(), r.shared_refused, r.list_type))
        };
        if let Some((existing_shared, refused, cached_ty)) = cached {
            if let Some(sh) = existing_shared {
                if shared_fits_group(sh.scratch.bytes, group) {
                    let shrunk = sh.scratch.bytes < want;
                    SHARED_HITS.fetch_add(1, Ordering::Relaxed);
                    return (
                        Some(ScratchChoice {
                            scratch: Arc::clone(&sh.scratch),
                            used: true,
                            shrunk,
                            shared: Some(sh),
                            shared_refused: false,
                            list_type: cached_ty,
                        }),
                        false,
                        cached_ty,
                    );
                }
                return (None, false, cached_ty);
            }
            if refused {
                return (None, true, cached_ty);
            }
        }
    }

    let Some(raw_ty) = list_x::tracked_list_type(list as *mut c_void) else {
        return (None, true, None);
    };
    let Some(st) = ShareListType::from_d3d12(raw_ty) else {
        return (None, true, None);
    };
    if !alloc_pool::enabled() {
        return (None, true, Some(st));
    }

    let q_count = queues_seen(st);
    let Some(share_after) = share_after_for(q_count) else {
        if q_count >= 2 {
            static REFUSED_LOGGED: [AtomicBool; 2] =
                [AtomicBool::new(false), AtomicBool::new(false)];
            if !REFUSED_LOGGED[st.index()].swap(true, Ordering::AcqRel) {
                crate::xlog_info!(
                    "D3D12.X: shared {} split scratch off: {} {} queue(s) seen",
                    st.label(),
                    q_count,
                    st.label(),
                );
            }
        }
        return (None, q_count >= 2, Some(st));
    };
    let attempt = try_acquire_shared(
        dev, dev_raw, raw_ty, st, shared_bytes, want, group, total, share_after, true,
    );
    let (sh, selection, created_bytes) = match attempt {
        SharedAcquireAttempt::Found(sh, sel, created) => (sh, sel, created),
        SharedAcquireAttempt::Refused => return (None, true, Some(st)),
        SharedAcquireAttempt::RetryLater => return (None, false, Some(st)),
        SharedAcquireAttempt::NeedRoom(over) => {
            // Reclaim and evict strictly outside `SHARED_SLOTS`.
            reclaim_fenced();
            evict_free_scratch_room(over);
            match try_acquire_shared(
                dev, dev_raw, raw_ty, st, shared_bytes, want, group, total, share_after, false,
            ) {
                SharedAcquireAttempt::Found(sh, sel, created) => (sh, sel, created),
                SharedAcquireAttempt::Refused => return (None, true, Some(st)),
                SharedAcquireAttempt::RetryLater | SharedAcquireAttempt::NeedRoom(_) => {
                    return (None, false, Some(st));
                }
            }
        }
    };

    if let Some(bytes) = created_bytes {
        crate::xlog_info!(
            "D3D12.X: shared {} split scratch ({} MiB) enabled from the start ({q_count} {} queue(s) seen)",
            st.label(),
            bytes >> 20,
            st.label(),
        );
    } else {
        SHARED_HITS.fetch_add(1, Ordering::Relaxed);
    }
    (
        Some(ScratchChoice {
            scratch: Arc::clone(&sh.scratch),
            // Shared scratch MUST ALWAYS report `used = true` (`selection.used`) so
            // `record_dispatch_chain` emits a leading UAV barrier before piece 0 of slab 0.
            used: selection.used,
            shrunk: selection.shrunk,
            shared: Some(sh),
            shared_refused: false,
            list_type: Some(st),
        }),
        false,
        Some(st),
    )
}

pub(super) fn should_drain_retired_for_room(room: u64, want: u64, retired: u64) -> bool {
    room < want && retired > 0
}

/// Select scratch for a split dispatch on `list` with `allocator`:
/// 1. Reuse an already-sufficient private scratch on this list (`SHARED[list]`).
/// 2. Tier 1: per-`(dev, list_type)` shared scratch (`DIRECT` or `COMPUTE`, always `used = true`).
/// 3. Tier 2: fence-recycled private scratch from `FREE_SCRATCH` or fresh `LEDGER` allocation.
pub(super) unsafe fn scratch_for_list(
    dev: &ID3D12Device,
    list: usize,
    allocator: usize,
    needed: u64,
    group: u64,
) -> Option<ScratchChoice> {
    let budget = scratch_budget();
    let total = scratch_total();
    let want = needed.min(budget).max(group);
    let dev_raw = dev.as_raw() as usize;

    let had = SHARED
        .lock()
        .unwrap()
        .get(&list)
        .filter(|s| s.0 == allocator)
        .and_then(|s| s.1.upgrade());
    if let Some(ref existing) = had {
        if existing.bytes >= want {
            SCRATCH_REUSED.fetch_add(1, Ordering::Relaxed);
            return Some(ScratchChoice {
                scratch: Arc::clone(existing),
                used: true,
                shrunk: false,
                shared: None,
                shared_refused: false,
                list_type: None,
            });
        }
    }

    // Tier 1: shared per-(device, list_type) scratch.
    let (shared_choice, shared_refused, list_type) =
        try_shared_scratch(dev, dev_raw, list, want, group, total);
    if let Some(choice) = shared_choice {
        return Some(choice);
    }

    // Tier 2: fence-recycled private scratch pool + Ledger fallback.
    reclaim_fenced();
    let min_upgrade = had.as_ref().map_or(group, |s| s.bytes.saturating_add(1).max(group));
    if let Some(recycled) = take_free_scratch(dev_raw, want, want.saturating_mul(2).max(budget)) {
        SCRATCH_RECYCLED.fetch_add(1, Ordering::Relaxed);
        let s = Arc::new(recycled);
        SHARED.lock().unwrap().insert(list, (allocator, Arc::downgrade(&s)));
        return Some(ScratchChoice {
            scratch: s,
            used: false,
            shrunk: false,
            shared: None,
            shared_refused,
            list_type,
        });
    }

    let mut room = total.saturating_sub(LEDGER.charged_bytes());
    if should_drain_retired_for_room(room, want, LEDGER.retired_bytes()) {
        // Non-blocking drain of already-completed retired split scratch in `late_release` so
        // finished GPU buffers return ledger room before we shrink to `LEAST = 2 MiB`.
        late_release::drain_known(false);
        reclaim_fenced();
        if let Some(recycled) = take_free_scratch(dev_raw, want, want.saturating_mul(2).max(budget)) {
            SCRATCH_RECYCLED.fetch_add(1, Ordering::Relaxed);
            let s = Arc::new(recycled);
            SHARED.lock().unwrap().insert(list, (allocator, Arc::downgrade(&s)));
            return Some(ScratchChoice {
                scratch: s,
                used: false,
                shrunk: false,
                shared: None,
                shared_refused,
                list_type,
            });
        }
        room = total.saturating_sub(LEDGER.charged_bytes());
    }
    if room < want {
        if let Some(recycled) = take_largest_free_scratch(dev_raw, min_upgrade) {
            SCRATCH_RECYCLED.fetch_add(1, Ordering::Relaxed);
            let shrunk = recycled.bytes < want;
            if shrunk {
                SHRUNK.fetch_add(1, Ordering::Relaxed);
            }
            let s = Arc::new(recycled);
            SHARED.lock().unwrap().insert(list, (allocator, Arc::downgrade(&s)));
            return Some(ScratchChoice {
                scratch: s,
                used: false,
                shrunk,
                shared: None,
                shared_refused,
                list_type,
            });
        }
        evict_free_scratch_room(want.saturating_sub(room));
    }

    let (buffer, bytes, charged, shrunk) = match LEDGER.create_with(
        needed,
        group,
        budget,
        had.as_ref().map(|s| s.bytes),
        total,
        |bytes| scratch_buffer(dev, bytes),
    ) {
        Ok(Some(made)) => made,
        Ok(None) => {
            return had.map(|s| {
                SCRATCH_REUSED.fetch_add(1, Ordering::Relaxed);
                let shrunk = s.bytes < want;
                ScratchChoice {
                    scratch: s,
                    used: true,
                    shrunk,
                    shared: None,
                    shared_refused,
                    list_type,
                }
            });
        }
        Err(()) => return None,
    };
    SCRATCH_CREATED.fetch_add(1, Ordering::Relaxed);
    let s = Arc::new(Scratch {
        buffer,
        bytes,
        dev: dev_raw,
    });
    LIVE.fetch_add(bytes, Ordering::Relaxed);
    LIVE_BUFFERS.fetch_add(1, Ordering::Relaxed);
    PEAK.fetch_max(charged, Ordering::Relaxed);
    if shrunk {
        SHRUNK.fetch_add(1, Ordering::Relaxed);
    }
    SHARED.lock().unwrap().insert(list, (allocator, Arc::downgrade(&s)));
    Some(ScratchChoice {
        scratch: s,
        used: false,
        shrunk,
        shared: None,
        shared_refused,
        list_type,
    })
}

/// Select indirect command storage for `list` on `allocator`, reusing active storage or recycling
/// a GPU-idle buffer from `FREE_COMMANDS` before calling `CreateCommittedResource`.
pub(super) unsafe fn commands_for_list(
    dev: &ID3D12Device,
    list: usize,
    allocator: usize,
    bytes: u64,
) -> Option<Arc<CommandStorage>> {
    {
        let commands = COMMANDS.lock().unwrap();
        if let Some((_, storage)) = commands.get(&list).filter(|entry| entry.0 == allocator) {
            if let Some(storage) = storage.upgrade().filter(|storage| storage.bytes >= bytes) {
                return Some(storage);
            }
        }
    }
    let dev_raw = dev.as_raw() as usize;
    let size = command_storage_bytes(bytes);
    reclaim_fenced();
    if let Some(recycled) = take_free_commands(dev_raw, size) {
        CMD_RECYCLED.fetch_add(1, Ordering::Relaxed);
        let storage = Arc::new(recycled);
        COMMANDS.lock().unwrap().insert(list, (allocator, Arc::downgrade(&storage)));
        return Some(storage);
    }
    let buffer = pso::chain_commands_storage(dev, size)?;
    super::super::claim_committed_default(buffer.as_raw() as usize, super::super::CommittedOwner::SplitScratch);
    super::super::super::vram::note_local_budget_default_alloc(dev, size);
    CMD_CREATED.fetch_add(1, Ordering::Relaxed);
    let storage = Arc::new(CommandStorage {
        buffer,
        bytes: size,
        dev: dev_raw,
    });
    COMMANDS.lock().unwrap().insert(list, (allocator, Arc::downgrade(&storage)));
    Some(storage)
}

/// Record ownership of scratch, optional indirect command storage, and pipeline pieces on `list`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_list_use(
    list: usize,
    allocator: usize,
    dev: usize,
    list_type: Option<ShareListType>,
    shared: Option<Arc<SharedScratch>>,
    shared_refused: bool,
    scratch: Arc<Scratch>,
    first: ID3D12PipelineState,
    chain: Arc<Chain>,
    tail: Option<TailPieces>,
    commands: Option<Arc<CommandStorage>>,
    indirect_stats: Option<Arc<IndirectStatsBuf>>,
) {
    let track_shared = shared.is_some();
    let untracked = !alloc_pool::enabled();
    let mut dropped_extra = None;
    {
        let mut g = LIST_RECORDINGS.lock().unwrap();
        let entry = g.entry(list).or_insert_with(|| ListRec {
            allocator,
            dev,
            list_type,
            shared: None,
            shared_refused: false,
            private_scratches: Vec::new(),
            private_commands: Vec::new(),
            indirect_stats: Vec::new(),
            pipelines: Vec::new(),
            marks: Vec::new(),
            untracked,
        });
        if entry.allocator == 0 {
            entry.allocator = allocator;
        }
        if entry.dev == 0 && dev != 0 {
            entry.dev = dev;
        }
        if entry.list_type.is_none() {
            entry.list_type = list_type;
        }
        if shared_refused {
            entry.shared_refused = true;
        }
        if let Some(sh) = shared {
            if entry.shared.is_none() {
                entry.shared = Some(sh);
            }
        } else if !entry.private_scratches.iter().any(|s| Arc::ptr_eq(s, &scratch)) {
            entry.private_scratches.push(scratch);
        }
        if let Some(cmd) = commands {
            if !entry.private_commands.iter().any(|c| Arc::ptr_eq(c, &cmd)) {
                entry.private_commands.push(cmd);
            }
        }
        if let Some(stats) = indirect_stats {
            if !entry.indirect_stats.iter().any(|s| Arc::ptr_eq(s, &stats)) {
                entry.indirect_stats.push(stats);
            }
        }
        if !entry.pipelines.iter().any(|(p, _, _)| p.as_raw() == first.as_raw()) {
            entry.pipelines.push((first, chain, tail));
        } else {
            dropped_extra = Some((first, chain, tail));
        }
        TRACKED_LIST_COUNT.store(g.len() as u64, Ordering::Release);
    }
    drop(dropped_extra);
    if track_shared {
        track_shared_scratch_list(list);
    }
}

fn record_queue_fence(
    marks: &mut Vec<(usize, ID3D12Fence, u64)>,
    queue: usize,
    fence: &ID3D12Fence,
    value: u64,
) {
    if let Some((_, _, recorded)) = marks
        .iter_mut()
        .find(|(q, f, _)| *q == queue && f.as_raw() == fence.as_raw())
    {
        *recorded = (*recorded).max(value);
    } else {
        marks.push((queue, fence.clone(), value));
    }
}

/// Attach `queue`'s submit fence mark to any tracked split-dispatch recording in `lists`, and
/// update per-`(dev, list_type)` multi-queue ownership tracking.
/// Pays one atomic load when no active list holds split-dispatch recordings.
pub(in crate::hle::d3d12x) unsafe fn submitted(
    queue: *mut c_void,
    fence: Option<&ID3D12Fence>,
    value: u64,
    lists: &[*mut c_void],
) {
    if TRACKED_LIST_COUNT.load(Ordering::Acquire) == 0 || lists.is_empty() {
        return;
    }
    let q = queue as usize;
    let mut learned: Vec<(usize, ShareListType)> = Vec::new();
    {
        let mut g = LIST_RECORDINGS.lock().unwrap();
        for &l in lists {
            let Some(rec) = g.get_mut(&(l as usize)) else {
                continue;
            };
            match fence {
                Some(f) => record_queue_fence(&mut rec.marks, q, f, value),
                None => rec.untracked = true,
            }
            if rec.dev != 0 {
                if let Some(ty) = rec.list_type {
                    learned.push((rec.dev, ty));
                }
            }
        }
    }
    if q != 0 && shared_scratch_bytes_for_host().is_some() && alloc_pool::enabled() {
        for (dev, ty) in learned {
            note_scratch_queue_use(dev, ty, q);
        }
    }
}

fn retire_list_recording(rec: ListRec) {
    let ListRec {
        allocator,
        shared,
        private_scratches,
        private_commands,
        indirect_stats,
        pipelines,
        marks,
        untracked,
        ..
    } = rec;
    if !untracked && !marks.is_empty() {
        let all_done = marks
            .iter()
            .all(|(_, f, v)| unsafe { fence_state(f, *v) == FenceState::Completed });
        if all_done {
            drop(shared);
            drop(indirect_stats);
            drop(pipelines);
            let (gs, gc, ks, kc) = recycle_arcs_into_pools(private_scratches, private_commands);
            drop(ks);
            drop(kc);
            let_go_scratch(gs);
            let_go_commands(gc);
            return;
        }
        let mut fenced = FENCED_RECYCLE.lock().unwrap();
        fenced.push(
            marks,
            FencedRecycleBatch {
                scratches: private_scratches,
                commands: private_commands,
                indirect_stats,
                shared,
                pipelines,
            },
        );
        FENCED_RECYCLE_COUNT.store(fenced.len() as u64, Ordering::Release);
        return;
    }
    if allocator != 0 {
        RECORDINGS
            .lock()
            .unwrap()
            .entry(allocator)
            .or_default()
            .push(AllocatorHeld {
                scratches: private_scratches,
                commands: private_commands,
                indirect_stats,
                shared,
                pipelines,
            });
    } else {
        // `allocator == 0` (no backing or already detached by `allocator_reset_pool`): never
        // park into `RECORDINGS[0]`; drop off-lock so adopted resources go through `late_release`.
        drop(shared);
        drop(indirect_stats);
        drop(pipelines);
        drop(private_scratches);
        drop(private_commands);
    }
}

/// Whether an active list recording on a reset allocator is ready to reclaim immediately
/// (`untracked`, never submitted, or all submit marks `FenceState::Completed`) rather than
/// staying fence-gated until GPU completion.
fn list_rec_ready_on_allocator_reset(untracked: bool, marks: &[(usize, ID3D12Fence, u64)]) -> bool {
    untracked
        || marks.is_empty()
        || marks
            .iter()
            .all(|(_, f, v)| unsafe { fence_state(f, *v) == FenceState::Completed })
}

/// Called on command list Reset / Create / Release / segment retirement: immediately recycles
/// completed private buffers, parks in-flight ones in `FENCED_RECYCLE`, or hands unsubmitted /
/// untracked recordings to `RECORDINGS[allocator]`.
pub(super) fn list_reset_pool(list: usize) {
    SHARED.lock().unwrap().remove(&list);
    COMMANDS.lock().unwrap().remove(&list);
    untrack_shared_scratch_list(list);
    let rec = if TRACKED_LIST_COUNT.load(Ordering::Acquire) != 0 {
        let mut g = LIST_RECORDINGS.lock().unwrap();
        let removed = g.remove(&list);
        if removed.is_some() {
            TRACKED_LIST_COUNT.store(g.len() as u64, Ordering::Release);
        }
        removed
    } else {
        None
    };
    let Some(rec) = rec else {
        return;
    };
    retire_list_recording(rec);
    if FENCED_RECYCLE_COUNT.load(Ordering::Acquire) > 0 {
        reclaim_fenced();
    }
}

/// Called when `allocator` is reset or forgotten (GPU already proven idle by `alloc_pool`):
/// reclaims any active `LIST_RECORDINGS` entries still attached to `allocator` (handling
/// `allocator_reset` before `list_reset`), clears `allocator = 0` on still-pending entries so a
/// later `list_reset` never parks into a dead `RECORDINGS[allocator]`, and recycles all idle
/// private buffers into the free pools instead of dropping them.
pub(super) fn allocator_reset_pool(allocator: usize) {
    let mut scratches = Vec::new();
    let mut commands = Vec::new();
    let mut indirect_stats = Vec::new();
    let mut shared = Vec::new();
    let mut pipelines = Vec::new();

    // 1. Drain ready active recordings on `allocator` (Level 4 `LIST_RECORDINGS` -> optional
    //    Level 5 `SHARED_SCRATCH_LISTS` atomic untrack; zero COM drops while locked).
    let mut removed_lists: Vec<usize> = Vec::new();
    let mut removed_recs: Vec<ListRec> = Vec::new();
    if allocator != 0 && TRACKED_LIST_COUNT.load(Ordering::Acquire) != 0 {
        let mut g = LIST_RECORDINGS.lock().unwrap();
        for (&list, rec) in g.iter_mut() {
            if rec.allocator != allocator {
                continue;
            }
            if list_rec_ready_on_allocator_reset(rec.untracked, &rec.marks) {
                removed_lists.push(list);
            } else {
                // Keep fence-gated until GPU completes, but detach from the reset allocator so
                // a later `list_reset` cannot park this recording into `RECORDINGS[allocator]`.
                rec.allocator = 0;
            }
        }
        for &list in &removed_lists {
            if let Some(rec) = g.remove(&list) {
                removed_recs.push(rec);
            }
        }
        if !removed_lists.is_empty() {
            TRACKED_LIST_COUNT.store(g.len() as u64, Ordering::Release);
            if SHARED_SCRATCH_LIST_COUNT.load(Ordering::Acquire) != 0 {
                let mut sg = SHARED_SCRATCH_LISTS.lock().unwrap();
                if let Some(set) = sg.as_mut() {
                    let mut changed = false;
                    for &list in &removed_lists {
                        changed |= set.remove(&list);
                    }
                    if changed {
                        SHARED_SCRATCH_LIST_COUNT.store(set.len() as u64, Ordering::Release);
                    }
                }
            }
        }
    }

    // 2. Clean per-list weak caches only for entries still tagged with `allocator` (separate
    //    non-nested locks, never held under `LIST_RECORDINGS`).
    if !removed_lists.is_empty() {
        {
            let mut sh = SHARED.lock().unwrap();
            for &list in &removed_lists {
                if sh.get(&list).is_some_and(|entry| entry.0 == allocator) {
                    sh.remove(&list);
                }
            }
        }
        {
            let mut cmds = COMMANDS.lock().unwrap();
            for &list in &removed_lists {
                if cmds.get(&list).is_some_and(|entry| entry.0 == allocator) {
                    cmds.remove(&list);
                }
            }
        }
    }

    // 3. Harvest completed fenced batches and drain allocator-held `RECORDINGS[allocator]`.
    reclaim_fenced();
    let held = RECORDINGS.lock().unwrap().remove(&allocator);

    for rec in removed_recs {
        scratches.extend(rec.private_scratches);
        commands.extend(rec.private_commands);
        indirect_stats.extend(rec.indirect_stats);
        if let Some(sh) = rec.shared {
            shared.push(sh);
        }
        pipelines.extend(rec.pipelines);
    }
    if let Some(held) = held {
        for item in held {
            scratches.extend(item.scratches);
            commands.extend(item.commands);
            indirect_stats.extend(item.indirect_stats);
            if let Some(sh) = item.shared {
                shared.push(sh);
            }
            pipelines.extend(item.pipelines);
        }
    }

    if scratches.is_empty()
        && commands.is_empty()
        && indirect_stats.is_empty()
        && shared.is_empty()
        && pipelines.is_empty()
    {
        return;
    }
    drop(shared);
    drop(indirect_stats);
    drop(pipelines);
    let (gs, gc, ks, kc) = recycle_arcs_into_pools(scratches, commands);
    drop(ks);
    drop(kc);
    let_go_scratch(gs);
    let_go_commands(gc);
}

fn drain_idle_shared_scratch() -> (Vec<Arc<SharedScratch>>, u64) {
    let Ok(mut slots) = SHARED_SLOTS.try_lock() else {
        return (Vec::new(), 0);
    };
    let mut evicted = Vec::new();
    let mut bytes = 0u64;
    for entry in slots.values_mut() {
        let can_evict = match &entry.slot {
            Some(SharedSlot::Ready(sh)) => {
                // While `SHARED_SLOTS` is locked, no recording can clone `sh`.
                // `strong_count == 1` on both `sh` and `sh.scratch` proves zero lists,
                // recordings, submit gates, or fenced batches reference it.
                Arc::strong_count(sh) == 1
                    && Arc::strong_count(&sh.scratch) == 1
                    && sh
                        .marks
                        .try_lock()
                        .is_ok_and(|marks| unsafe { shared_marks_all_completed(&marks) })
            }
            _ => false,
        };
        if can_evict {
            if let Some(SharedSlot::Ready(sh)) = entry.slot.take() {
                bytes = bytes.saturating_add(sh.scratch.bytes);
                evicted.push(sh);
            }
        }
    }
    (evicted, bytes)
}

/// Immediately release GPU-completed fenced and idle split scratch / command buffers under VRAM
/// pressure, dropping COM objects strictly off-lock via `late_release::let_go`.
/// Also evicts idle Tier 1 shared scratch only when zero lists reference it and all queue marks
/// have completed. A bounded pass may leave evicted bytes in late release.
pub(in crate::hle::d3d12x) fn drain_free_scratch(deadline: Option<Instant>) -> u64 {
    reclaim_fenced();
    let (gone_scratch, scratch_bytes) = match FREE_SCRATCH.try_lock() {
        Ok(mut free) => free.drain_all(),
        Err(_) => (Vec::new(), 0),
    };
    let (gone_commands, cmd_bytes) = match FREE_COMMANDS.try_lock() {
        Ok(mut free) => free.drain_all(),
        Err(_) => (Vec::new(), 0),
    };
    let (gone_shared, shared_bytes) = drain_idle_shared_scratch();
    let_go_scratch(gone_scratch);
    let_go_commands(gone_commands);
    let_go_shared_scratch(gone_shared);
    let total = scratch_bytes
        .saturating_add(cmd_bytes)
        .saturating_add(shared_bytes);
    if total > 0 {
        unsafe { vram::flush_scratch_releases(deadline) };
    }
    total
}

#[cfg(test)]
pub(super) fn insert_empty_recordings_for_test(allocator: usize) {
    RECORDINGS.lock().unwrap().entry(allocator).or_default();
}

#[cfg(test)]
pub(super) fn has_recordings_entry_for_test(allocator: usize) -> bool {
    RECORDINGS.lock().unwrap().contains_key(&allocator)
}

#[cfg(test)]
pub(super) fn list_commands_for_test(list: usize) -> Option<Arc<CommandStorage>> {
    LIST_RECORDINGS
        .lock()
        .unwrap()
        .get(&list)
        .and_then(|r| r.private_commands.first().cloned())
}

#[cfg(test)]
pub(super) fn shared_hits_for_test() -> u64 {
    SHARED_HITS.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn scratch_created_for_test() -> u64 {
    SCRATCH_CREATED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(super) fn remove_shared_slot_for_test(dev: usize, ty: ShareListType) {
    let evicted_shared: Option<Arc<SharedScratch>> = {
        let mut slots = SHARED_SLOTS.lock().unwrap();
        slots.remove(&(dev, ty)).and_then(|entry| match entry.slot {
            Some(SharedSlot::Ready(sh)) => {
                let unknowns = sh
                    .marks
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|(_, m)| matches!(m, SharedMark::Unknown))
                    .count();
                for _ in 0..unknowns {
                    dec_shared_unknown_count(&SHARED_UNKNOWN_COUNT);
                }
                Some(sh)
            }
            _ => None,
        })
    };
    drop(evicted_shared);
}

#[cfg(test)]
pub(super) fn remove_device_for_test(dev: usize) {
    remove_shared_slot_for_test(dev, ShareListType::Direct);
    remove_shared_slot_for_test(dev, ShareListType::Compute);
    let evicted_scratch = FREE_SCRATCH.lock().unwrap().remove_device(dev);
    let evicted_commands = FREE_COMMANDS.lock().unwrap().remove_device(dev);
    drop(evicted_scratch);
    drop(evicted_commands);
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::super::Ledger;
    use super::*;

    const MB: u64 = 1 << 20;

    fn make_test_fence(initial: u64) -> (ID3D12Fence, Arc<AtomicU64>) {
        use std::mem::{offset_of, size_of};
        #[repr(C)]
        struct TestFence {
            vtable: *const usize,
            refs: AtomicU32,
            value: Arc<AtomicU64>,
        }
        unsafe extern "system" fn qi(
            _: *mut c_void,
            _: *const windows::core::GUID,
            out: *mut *mut c_void,
        ) -> windows::core::HRESULT {
            if !out.is_null() {
                *out = std::ptr::null_mut();
            }
            windows::Win32::Foundation::E_NOINTERFACE
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*this.cast::<TestFence>()).refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let f = &*this.cast::<TestFence>();
            let left = f.refs.fetch_sub(1, Ordering::Release) - 1;
            if left == 0 {
                std::sync::atomic::fence(Ordering::Acquire);
                drop(Box::from_raw(this.cast::<TestFence>()));
            }
            left
        }
        unsafe extern "system" fn completed(this: *mut c_void) -> u64 {
            (*this.cast::<TestFence>()).value.load(Ordering::Acquire)
        }
        extern "system" fn unexpected() {
            std::process::abort();
        }
        static VTABLE: OnceLock<&'static [usize]> = OnceLock::new();
        let vt = *VTABLE.get_or_init(|| {
            const SLOT: usize = size_of::<usize>();
            let mut v = vec![unexpected as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
            v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.QueryInterface) / SLOT] =
                qi as usize;
            v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.AddRef) / SLOT] =
                add_ref as usize;
            v[offset_of!(ID3D12Fence_Vtbl, base__.base__.base__.base__.Release) / SLOT] =
                release as usize;
            v[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = completed as usize;
            Box::leak(v.into_boxed_slice())
        });
        let value = Arc::new(AtomicU64::new(initial));
        let ptr = Box::into_raw(Box::new(TestFence {
            vtable: vt.as_ptr(),
            refs: AtomicU32::new(1),
            value: Arc::clone(&value),
        }));
        let fence = unsafe { ID3D12Fence::from_raw(ptr.cast()) };
        (fence, value)
    }

    /// Pure tracked scratch stand-in bound to an isolated `Ledger` + `live` counter so tests
    /// verify zero double-subtract and zero underflow across recycle + drain without a GPU.
    struct MockScratch {
        id: u64,
        bytes: u64,
        dev: usize,
        live: Arc<AtomicU64>,
        ledger: Arc<Ledger>,
    }

    impl MockScratch {
        fn new(id: u64, bytes: u64, dev: usize, live: &Arc<AtomicU64>, ledger: &Arc<Ledger>, total: u64) -> Option<Self> {
            let res = ledger.reserve_exact(bytes, total)?;
            let _charged = res.commit();
            live.fetch_add(bytes, Ordering::Relaxed);
            Some(Self {
                id,
                bytes,
                dev,
                live: Arc::clone(live),
                ledger: Arc::clone(ledger),
            })
        }
    }

    impl Drop for MockScratch {
        fn drop(&mut self) {
            let prev_live = self.live.fetch_sub(self.bytes, Ordering::Relaxed);
            assert!(prev_live >= self.bytes, "LIVE underflow on MockScratch drop");
            self.ledger.retire(self.id as usize, self.bytes, false);
        }
    }

    #[test]
    fn shared_scratch_sizing_and_override_switch() {
        // budget=64, total=64 -> 32 MiB per type (DIRECT + COMPUTE <= 64 MiB).
        assert_eq!(compute_shared_bytes(64 * MB, 64 * MB, None), Some(32 * MB));
        // budget=64, total=384 -> 64 MiB per type.
        assert_eq!(compute_shared_bytes(64 * MB, 384 * MB, None), Some(64 * MB));
        // Default budget=256, total=384 -> capped at SHARED_DEFAULT_CAP (64 MiB per type).
        assert_eq!(compute_shared_bytes(256 * MB, 384 * MB, None), Some(64 * MB));
        assert_eq!(compute_shared_bytes(256 * MB, 64 * MB, None), Some(32 * MB));
        // Smaller user budget is respected.
        assert_eq!(compute_shared_bytes(16 * MB, 384 * MB, None), Some(16 * MB));
        // Tiny total floors at LEAST clamped to total.
        assert_eq!(compute_shared_bytes(64 * MB, 2 * MB, None), Some(LEAST));
        assert_eq!(compute_shared_bytes(64 * MB, 0, None), None);

        // UCL_SPLIT_SCRATCH_SHARED_MB=0 disables cleanly for A/B testing.
        assert_eq!(parse_shared_mb(Some("0")), Some(0));
        assert_eq!(parse_shared_mb(Some(" 0 \n")), Some(0));
        assert_eq!(parse_shared_mb(Some("48")), Some(48));
        assert_eq!(parse_shared_mb(Some("not-a-number")), None);
        assert_eq!(parse_shared_mb(None), None);
        assert_eq!(compute_shared_bytes(64 * MB, 384 * MB, Some(0)), None);
        assert_eq!(compute_shared_bytes(64 * MB, 384 * MB, Some(48)), Some(48 * MB));
        assert_eq!(compute_shared_bytes(64 * MB, 32 * MB, Some(48)), Some(32 * MB));

        // group > shared_bytes falls back cleanly; group == shared_bytes fits.
        assert!(shared_fits_group(32 * MB, 32 * MB));
        assert!(!shared_fits_group(32 * MB, 32 * MB + 4));

        // List type eligibility: only DIRECT and COMPUTE, never BUNDLE or COPY.
        assert_eq!(ShareListType::from_d3d12(D3D12_COMMAND_LIST_TYPE_DIRECT), Some(ShareListType::Direct));
        assert_eq!(ShareListType::from_d3d12(D3D12_COMMAND_LIST_TYPE_COMPUTE), Some(ShareListType::Compute));
        assert_eq!(ShareListType::from_d3d12(D3D12_COMMAND_LIST_TYPE_BUNDLE), None);
        assert_eq!(ShareListType::from_d3d12(D3D12_COMMAND_LIST_TYPE_COPY), None);

        // H2 policy: share ONLY when queues_seen == 1 (Some(0)); 0 and >= 2 never share (None).
        assert_eq!(share_after_for(0), None);
        assert_eq!(share_after_for(1), Some(0));
        assert_eq!(share_after_for(2), None);
        assert_eq!(share_after_for(4), None);
    }

    #[test]
    fn foreign_second_queue_disables_only_its_own_device_and_list_type() {
        let mut map: HashMap<(usize, ShareListType), DeviceTypeShareState<Arc<AtomicBool>>> =
            HashMap::new();
        let dev1 = 0x1001usize;
        let dev2 = 0x1002usize;
        let (q_dir1, q_dir2) = (0x2001usize, 0x2002usize);
        let (q_comp1, q_comp2) = (0x3001usize, 0x3002usize);

        let dir1_off = Arc::new(AtomicBool::new(false));
        let comp1_off = Arc::new(AtomicBool::new(false));
        let dev2_dir_off = Arc::new(AtomicBool::new(false));
        map.entry((dev1, ShareListType::Direct)).or_default().slot =
            Some(SharedSlot::Ready(Arc::clone(&dir1_off)));
        map.entry((dev1, ShareListType::Compute)).or_default().slot =
            Some(SharedSlot::Ready(Arc::clone(&comp1_off)));
        map.entry((dev2, ShareListType::Direct)).or_default().slot =
            Some(SharedSlot::Ready(Arc::clone(&dev2_dir_off)));

        // Single queue on each list type increments seen without disabling.
        assert_eq!(note_queue_use_in(&mut map, dev1, ShareListType::Direct, q_dir1, |_| (false, false)), (None, false));
        assert_eq!(note_queue_use_in(&mut map, dev1, ShareListType::Direct, q_dir1, |_| (false, false)), (None, false));
        assert_eq!(note_queue_use_in(&mut map, dev1, ShareListType::Compute, q_comp1, |_| (false, false)), (None, false));
        assert_eq!(note_queue_use_in(&mut map, dev2, ShareListType::Direct, q_dir1, |_| (false, false)), (None, false));
        assert!(!map[&(dev1, ShareListType::Direct)].off);
        assert_eq!(map[&(dev1, ShareListType::Direct)].seen, 2);

        // Foreign 2nd DIRECT queue on dev1 disables (dev1, Direct) ONLY and reports newly_disabled=true once.
        let disabled = note_queue_use_in(&mut map, dev1, ShareListType::Direct, q_dir2, |flag| {
            let prev = flag.swap(true, Ordering::AcqRel);
            (prev, false)
        });
        assert_eq!(disabled, (Some((q_dir1, q_dir2)), true));
        assert!(map[&(dev1, ShareListType::Direct)].off);
        assert!(dir1_off.load(Ordering::Acquire));

        // Repeat foreign sighting does not re-log or double-count disables.
        assert_eq!(
            note_queue_use_in(&mut map, dev1, ShareListType::Direct, q_dir2, |flag| (flag.swap(true, Ordering::AcqRel), true)),
            (None, false)
        );

        // (dev1, Compute) and (dev2, Direct) remain completely unaffected!
        assert!(!map[&(dev1, ShareListType::Compute)].off);
        assert!(!comp1_off.load(Ordering::Acquire));
        assert!(!map[&(dev2, ShareListType::Direct)].off);
        assert!(!dev2_dir_off.load(Ordering::Acquire));

        // If `with_shared_marks_submit` already flipped `sh.off` before `submitted`, `note_queue_use_in`
        // must not double-count `newly_disabled`.
        comp1_off.store(true, Ordering::Release);
        let comp_disabled =
            note_queue_use_in(&mut map, dev1, ShareListType::Compute, q_comp2, |flag| {
                (flag.swap(true, Ordering::AcqRel), true)
            });
        assert_eq!(comp_disabled, (None, false));
        assert!(map[&(dev1, ShareListType::Compute)].off);
        assert!(comp1_off.load(Ordering::Acquire));
        assert!(!map[&(dev2, ShareListType::Direct)].off);
    }

    #[test]
    fn shared_submit_gate_single_queue_foreign_wait_timeout_and_unknown_resolution() {
        let (f1, v1) = make_test_fence(0);
        let (f2, v2) = make_test_fence(0);
        let (q1, q2) = (0x4001usize, 0x4002usize);

        let off = AtomicBool::new(false);
        let off_logged = AtomicBool::new(false);
        let marks_gen = AtomicU64::new(0);
        let marks: Mutex<Vec<(usize, SharedMark)>> = Mutex::new(Vec::new());
        let unknown_count = AtomicU64::new(0);
        let budget_us = AtomicU64::new(500_000);
        let wait_ms = AtomicU64::new(0);
        let timeouts = AtomicU64::new(0);
        let disables = AtomicU64::new(0);

        // 1. Single queue: zero wait, records mark, updates monotonically even out of order.
        let r1 = unsafe {
            with_shared_marks_submit(
                q1,
                1,
                ShareListType::Compute,
                &off,
                &off_logged,
                &marks_gen,
                &marks,
                &unknown_count,
                Duration::from_millis(50),
                &budget_us,
                &wait_ms,
                &timeouts,
                &disables,
                || false,
                || Ok(Some((f1.clone(), 10))),
            )
        };
        assert!(r1.is_ok());
        assert!(!off.load(Ordering::Acquire));
        assert_eq!(wait_ms.load(Ordering::Acquire), 0);
        assert_eq!(timeouts.load(Ordering::Acquire), 0);
        assert_eq!(disables.load(Ordering::Acquire), 0);

        let _ = unsafe {
            with_shared_marks_submit(
                q1,
                1,
                ShareListType::Compute,
                &off,
                &off_logged,
                &marks_gen,
                &marks,
                &unknown_count,
                Duration::from_millis(50),
                &budget_us,
                &wait_ms,
                &timeouts,
                &disables,
                || false,
                || Ok(Some((f1.clone(), 7))),
            )
        };
        {
            let g = marks.lock().unwrap();
            assert_eq!(g.len(), 1);
            match &g[0].1 {
                SharedMark::Done(_, val) => assert_eq!(*val, 10, "out-of-order lower mark must keep max"),
                SharedMark::Unknown => panic!("expected Done mark"),
            }
        }

        // 2. Foreign 2nd queue with pending mark: disables sharing once and waits boundedly until f1 completes.
        let v1_bg = Arc::clone(&v1);
        let signaler = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(15));
            v1_bg.store(10, Ordering::Release);
        });
        let r2 = unsafe {
            with_shared_marks_submit(
                q2,
                1,
                ShareListType::Compute,
                &off,
                &off_logged,
                &marks_gen,
                &marks,
                &unknown_count,
                Duration::from_millis(500),
                &budget_us,
                &wait_ms,
                &timeouts,
                &disables,
                || false,
                || Ok(Some((f2.clone(), 3))),
            )
        };
        signaler.join().unwrap();
        assert!(r2.is_ok());
        assert!(off.load(Ordering::Acquire), "foreign 2nd queue must permanently set off");
        assert!(wait_ms.load(Ordering::Acquire) >= 1, "foreign wait must accumulate wait ms");
        assert_eq!(timeouts.load(Ordering::Acquire), 0, "completing before limit must not time out");
        assert_eq!(disables.load(Ordering::Acquire), 1, "first disable transition counted once");

        // 3. Foreign queue with stuck fence hits bounded wait timeout cleanly (never hangs, no extra disable).
        let wait_before_timeout = wait_ms.load(Ordering::Acquire);
        let r3 = unsafe {
            with_shared_marks_submit(
                q1,
                2,
                ShareListType::Compute,
                &off,
                &off_logged,
                &marks_gen,
                &marks,
                &unknown_count,
                Duration::from_millis(15),
                &budget_us,
                &wait_ms,
                &timeouts,
                &disables,
                || false,
                || Ok(Some((f1.clone(), 20))),
            )
        };
        assert!(r3.is_ok());
        assert!(wait_ms.load(Ordering::Acquire) > wait_before_timeout);
        assert_eq!(timeouts.load(Ordering::Acquire), 2);
        assert_eq!(disables.load(Ordering::Acquire), 1);
        v2.store(3, Ordering::Release);
        v1.store(20, Ordering::Release);

        // 4. Mark failure records Unknown and bumps unknown_count; replacement clears it.
        let r4 = unsafe {
            with_shared_marks_submit(
                q1,
                1,
                ShareListType::Compute,
                &off,
                &off_logged,
                &marks_gen,
                &marks,
                &unknown_count,
                Duration::from_millis(15),
                &budget_us,
                &wait_ms,
                &timeouts,
                &disables,
                || false,
                || Err(()),
            )
        };
        assert!(r4.is_err());
        assert_eq!(unknown_count.load(Ordering::Acquire), 1);
        assert_eq!(disables.load(Ordering::Acquire), 1);

        {
            let mut g = marks.lock().unwrap();
            record_shared_mark(&mut g, &unknown_count, q1, SharedMark::Done(f1.clone(), 25));
        }
        assert_eq!(unknown_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn fence_state_never_treats_device_removed_sentinel_as_completed() {
        assert_eq!(classify_fence_value(0, 1), FenceState::Pending);
        assert_eq!(classify_fence_value(5, 5), FenceState::Completed);
        assert_eq!(classify_fence_value(9, 5), FenceState::Completed);
        assert_eq!(classify_fence_value(u64::MAX, 1), FenceState::Removed);
        assert_eq!(classify_fence_value(u64::MAX, u64::MAX), FenceState::Removed);

        let (fence, val) = make_test_fence(0);
        unsafe {
            assert_eq!(fence_state(&fence, 5), FenceState::Pending);
            val.store(u64::MAX, Ordering::Release);
            assert_eq!(
                fence_state(&fence, 5),
                FenceState::Removed,
                "u64::MAX device-removed sentinel must never read as Completed"
            );
            val.store(5, Ordering::Release);
            assert_eq!(fence_state(&fence, 5), FenceState::Completed);
        }
    }

    #[test]
    fn per_list_fence_recycling_ledger_accounting_and_drain_zero_underflow() {
        let total = 128 * MB;
        let dev = 0x5001usize;
        let live = Arc::new(AtomicU64::new(0));
        let ledger = Arc::new(Ledger::new());
        let mut free_pool: FreePool<MockScratch> = FreePool::new(total, FREE_SCRATCH_MAX_COUNT);
        let mut fenced: VecDeque<(Vec<(ID3D12Fence, u64)>, Vec<Arc<MockScratch>>)> = VecDeque::new();
        let now = Instant::now();

        let (f1, v1) = make_test_fence(0);
        let (f_removed, v_removed) = make_test_fence(u64::MAX);

        // Allocate two private scratch buffers (16 MiB and 32 MiB).
        let s1 = Arc::new(MockScratch::new(1, 16 * MB, dev, &live, &ledger, total).unwrap());
        let s2 = Arc::new(MockScratch::new(2, 32 * MB, dev, &live, &ledger, total).unwrap());
        assert_eq!(live.load(Ordering::Relaxed), 48 * MB);
        assert_eq!(ledger.charged_bytes(), 48 * MB);

        // List 1 (s1) submitted on f1=5 (Pending) -> parked in fenced queue, NOT in free pool.
        fenced.push_back((vec![(f1.clone(), 5)], vec![s1]));
        // List 2 (s2) submitted on removed fence (u64::MAX) -> NEVER treated as completed.
        fenced.push_back((vec![(f_removed.clone(), 1)], vec![s2]));

        let harvest = |fenced: &mut VecDeque<(Vec<(ID3D12Fence, u64)>, Vec<Arc<MockScratch>>)>,
                       pool: &mut FreePool<MockScratch>| {
            let mut i = 0;
            let mut evicted = Vec::new();
            while i < fenced.len() {
                let done = fenced[i]
                    .0
                    .iter()
                    .all(|(f, v)| unsafe { fence_state(f, *v) == FenceState::Completed });
                if done {
                    let (_, mut arcs) = fenced.remove(i).unwrap();
                    dedup_arcs(&mut arcs);
                    for a in arcs {
                        if let Ok(s) = Arc::try_unwrap(a) {
                            let (b, d) = (s.bytes, s.dev);
                            evicted.extend(pool.put(now, b, d, s));
                        }
                    }
                } else {
                    i += 1;
                }
            }
            drop(evicted);
        };

        // While f1 < 5 and f_removed == u64::MAX, neither buffer enters the free pool.
        harvest(&mut fenced, &mut free_pool);
        assert_eq!(fenced.len(), 2);
        assert_eq!(free_pool.len(), 0);
        assert_eq!(live.load(Ordering::Relaxed), 48 * MB);
        assert_eq!(ledger.charged_bytes(), 48 * MB);

        // Complete f1 -> s1 recycles into free pool WITHOUT dropping or changing LIVE/LEDGER!
        v1.store(5, Ordering::Release);
        harvest(&mut fenced, &mut free_pool);
        assert_eq!(fenced.len(), 1, "u64::MAX removed-device batch must stay out of free pool");
        assert_eq!(free_pool.len(), 1);
        assert_eq!(free_pool.bytes(), 16 * MB);
        assert_eq!(live.load(Ordering::Relaxed), 48 * MB);
        assert_eq!(ledger.charged_bytes(), 48 * MB);

        // Take s1 back from free pool without recreating: id matches and accounting stays exact.
        let reused = free_pool.take(dev, 8 * MB, 32 * MB).unwrap();
        assert_eq!(reused.id, 1);
        assert_eq!(free_pool.len(), 0);
        assert_eq!(live.load(Ordering::Relaxed), 48 * MB);
        assert_eq!(ledger.charged_bytes(), 48 * MB);

        // Return s1 to free pool, then verify cap eviction (> FREE_SCRATCH_MAX_COUNT) drops oldest cleanly.
        assert!(free_pool.put(now, reused.bytes, reused.dev, reused).is_empty());
        for id in 10..14u64 {
            let extra = MockScratch::new(id, 4 * MB, dev, &live, &ledger, total).unwrap();
            let evicted = free_pool.put(now, extra.bytes, extra.dev, extra);
            drop(evicted);
        }
        // Pool cap is 4 buffers (10, 11, 12, 13 = 16 MiB); s1 (16 MiB) was evicted and uncharged.
        assert_eq!(free_pool.len(), FREE_SCRATCH_MAX_COUNT);
        assert_eq!(free_pool.bytes(), 16 * MB);
        assert_eq!(live.load(Ordering::Relaxed), 32 * MB + 16 * MB);
        assert_eq!(ledger.charged_bytes(), 32 * MB + 16 * MB);

        // Drain free pool (simulating drain_free_scratch under VRAM pressure): clears pool & updates ledger.
        let (drained, drained_bytes) = free_pool.drain_all();
        assert_eq!(drained_bytes, 16 * MB);
        assert_eq!(free_pool.len(), 0);
        assert_eq!(free_pool.bytes(), 0);
        drop(drained);
        assert_eq!(live.load(Ordering::Relaxed), 32 * MB);
        assert_eq!(ledger.charged_bytes(), 32 * MB);

        // Clean up the remaining device-removed fenced batch (verify exact zero, no underflow).
        v_removed.store(1, Ordering::Release);
        fenced.clear();
        assert_eq!(live.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.charged_bytes(), 0);
    }

    #[test]
    fn list_follows_shared_arc_recycles_only_when_last_owner_finishes() {
        let total = 64 * MB;
        let dev = 0x6001usize;
        let live = Arc::new(AtomicU64::new(0));
        let ledger = Arc::new(Ledger::new());
        let mut pool: FreePool<MockScratch> = FreePool::new(total, FREE_SCRATCH_MAX_COUNT);
        let now = Instant::now();

        let shared_priv = Arc::new(MockScratch::new(99, 8 * MB, dev, &live, &ledger, total).unwrap());
        let list_a = Arc::clone(&shared_priv);
        let list_b = shared_priv;

        // First list finishes while second still holds it: try_unwrap fails (no premature recycle).
        let list_a = match Arc::try_unwrap(list_a) {
            Ok(_) => panic!("second list still owns Arc"),
            Err(arc) => arc,
        };
        assert_eq!(pool.len(), 0);
        drop(list_a);

        // Second list finishes: now uniquely owned -> unwraps and enters pool without dropping!
        let Ok(owned) = Arc::try_unwrap(list_b) else {
            panic!("last owner must unwrap cleanly");
        };
        assert!(pool.put(now, owned.bytes, owned.dev, owned).is_empty());
        assert_eq!(pool.len(), 1);
        assert_eq!(live.load(Ordering::Relaxed), 8 * MB);
        assert_eq!(ledger.charged_bytes(), 8 * MB);

        // Simultaneous batch completion with duplicate Arcs: dedup_arcs collapses strong_count to 1.
        let reused = Arc::new(pool.take(dev, 8 * MB, 8 * MB).unwrap());
        let mut both = vec![Arc::clone(&reused), reused];
        dedup_arcs(&mut both);
        assert_eq!(both.len(), 1);
        let Ok(owned) = Arc::try_unwrap(both.pop().unwrap()) else {
            panic!("dedup leaves strong_count == 1");
        };
        assert!(pool.put(now, owned.bytes, owned.dev, owned).is_empty());

        let (drained, _) = pool.drain_all();
        drop(drained);
        assert_eq!(live.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.charged_bytes(), 0);
    }

    #[test]
    fn shared_wait_budget_lease_reserves_and_refunds_unused_time() {
        let budget = AtomicU64::new(1000);
        {
            let mut lease = SharedWaitBudgetLease::reserve(&budget, 600).unwrap();
            assert_eq!(budget.load(Ordering::Acquire), 400);
            lease.record_poll(Duration::from_micros(250));
            assert_eq!(lease.remaining, Duration::from_micros(350));
            let waited = lease.finish();
            assert_eq!(waited, Duration::from_micros(250));
        }
        // Refunded 350 us -> 400 + 350 = 750 us remaining.
        assert_eq!(budget.load(Ordering::Acquire), 750);

        // Exhaust remaining budget; a concurrent waiter gets None cleanly.
        let lease_all = SharedWaitBudgetLease::reserve(&budget, 2000).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(lease_all.remaining, Duration::from_micros(750));
        assert!(SharedWaitBudgetLease::reserve(&budget, 100).is_none());
        drop(lease_all);
        assert_eq!(budget.load(Ordering::Acquire), 750);
    }

    #[test]
    fn shared_selection_always_reports_used_true_and_enforces_fallbacks() {
        let shared = compute_shared_bytes(64 * MB, 64 * MB, None);
        assert_eq!(shared, Some(32 * MB));

        // Eligible DIRECT and COMPUTE recordings ALWAYS report used = true (even on first dispatch,
        // guaranteeing a leading UAV barrier for back-to-back lists and closed-list resubmission).
        let dir = evaluate_shared_selection(
            shared,
            Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
            true,
            16 * MB,
            190 << 10,
            false,
            0,
            Some(0),
        )
        .expect("DIRECT eligible");
        assert!(dir.used, "shared scratch must always set used = true");
        assert_eq!(dir.bytes, 32 * MB);
        assert!(!dir.shrunk);

        let comp = evaluate_shared_selection(
            shared,
            Some(D3D12_COMMAND_LIST_TYPE_COMPUTE),
            true,
            64 * MB,
            190 << 10,
            false,
            0,
            Some(0),
        )
        .expect("COMPUTE eligible");
        assert!(comp.used, "shared scratch must always set used = true");
        assert!(comp.shrunk, "32 MiB shared < 64 MiB want must report shrunk");

        // All required fallback conditions return None cleanly:
        // 1. UCL_SPLIT_SCRATCH_SHARED_MB=0 (disabled)
        assert_eq!(
            evaluate_shared_selection(
                compute_shared_bytes(64 * MB, 384 * MB, Some(0)),
                Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
                true,
                16 * MB,
                190 << 10,
                false,
                0,
                Some(0),
            ),
            None
        );
        // 2. group > shared_bytes
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_COMPUTE),
                true,
                40 * MB,
                40 * MB,
                false,
                0,
                Some(0),
            ),
            None
        );
        // 3. BUNDLE or untracked list
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_BUNDLE),
                true,
                16 * MB,
                190 << 10,
                false,
                0,
                Some(0),
            ),
            None
        );
        assert_eq!(
            evaluate_shared_selection(shared, None, true, 16 * MB, 190 << 10, false, 0, Some(0)),
            None
        );
        // 4. !alloc_pool::enabled()
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
                false,
                16 * MB,
                190 << 10,
                false,
                0,
                Some(0),
            ),
            None
        );
        // 5. Permanently disabled (off = true), unknown/multi-queue (share_after = None), or seen < threshold
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
                true,
                16 * MB,
                190 << 10,
                true,
                256,
                Some(0),
            ),
            None
        );
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
                true,
                16 * MB,
                190 << 10,
                false,
                1000,
                share_after_for(0),
            ),
            None
        );
        assert_eq!(
            evaluate_shared_selection(
                shared,
                Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
                true,
                16 * MB,
                190 << 10,
                false,
                1000,
                share_after_for(2),
            ),
            None
        );
    }

    #[test]
    fn shared_marks_all_completed_rejects_pending_unknown_and_removed() {
        let (f_done, v_done) = make_test_fence(10);
        let (f_pend, _) = make_test_fence(4);
        let (f_removed, _) = make_test_fence(u64::MAX);

        unsafe {
            assert!(shared_marks_all_completed(&[]));
            assert!(shared_marks_all_completed(&[(1, SharedMark::Done(f_done.clone(), 10))]));
            assert!(!shared_marks_all_completed(&[
                (1, SharedMark::Done(f_done.clone(), 10)),
                (2, SharedMark::Done(f_pend.clone(), 5)),
            ]));
            assert!(!shared_marks_all_completed(&[
                (1, SharedMark::Done(f_done.clone(), 10)),
                (2, SharedMark::Unknown),
            ]));
            assert!(!shared_marks_all_completed(&[
                (1, SharedMark::Done(f_removed, 1)),
            ]));
            v_done.store(9, Ordering::Release);
            assert!(!shared_marks_all_completed(&[(1, SharedMark::Done(f_done, 10))]));
        }
    }

    #[test]
    fn ledger_reserve_exact_enforces_total_and_rolls_back_on_drop() {
        let ledger = Ledger::new();
        {
            let r1 = ledger.reserve_exact(32 * MB, 64 * MB).expect("first 32 MiB fits");
            assert_eq!(r1.bytes(), 32 * MB);
            assert_eq!(ledger.charged_bytes(), 32 * MB);
            let r2 = ledger.reserve_exact(32 * MB, 64 * MB).expect("second 32 MiB fits");
            assert_eq!(ledger.charged_bytes(), 64 * MB);
            // Third exceeds total -> None without mutating charged.
            assert!(ledger.reserve_exact(1, 64 * MB).is_none());
            assert_eq!(ledger.charged_bytes(), 64 * MB);
            r1.commit();
            // Drop r2 uncommitted -> rolls back 32 MiB cleanly.
            drop(r2);
        }
        assert_eq!(ledger.charged_bytes(), 32 * MB);
        // Overflow check
        assert!(ledger.reserve_exact(u64::MAX, u64::MAX).is_none());
        assert_eq!(ledger.charged_bytes(), 32 * MB);
    }

    #[test]
    fn free_pool_largest_idle_and_room_eviction_invariants() {
        let dev1 = 0x7001usize;
        let dev2 = 0x7002usize;
        let t0 = Instant::now();
        let mut pool: FreePool<u64> = FreePool::new(100 * MB, FREE_SCRATCH_MAX_COUNT);

        assert!(pool.put(t0, 8 * MB, dev1, 1).is_empty());
        assert!(pool.put(t0 + Duration::from_secs(1), 32 * MB, dev1, 2).is_empty());
        assert!(pool.put(t0 + Duration::from_secs(1), 16 * MB, dev2, 3).is_empty());
        assert_eq!(pool.bytes(), 56 * MB);

        // take_largest_at_least picks 32 MiB on dev1 (ignores dev2).
        assert_eq!(pool.take_largest_at_least(dev1, 10 * MB), Some(2));
        assert_eq!(pool.bytes(), 24 * MB);

        // take_idle evicts only entries >= FREE_IDLE_AGE (t0 entry aged 2 s, t0+1s entry aged 1 s).
        let aged = pool.take_idle(t0 + FREE_IDLE_AGE, FREE_IDLE_AGE);
        assert_eq!(aged, vec![1]);
        assert_eq!(pool.bytes(), 16 * MB);

        // take_room refuses if total pooled < requested, leaving remaining entry intact.
        assert_eq!(pool.take_room(20 * MB), None);
        assert_eq!(pool.bytes(), 16 * MB);
        assert_eq!(pool.take_room(16 * MB), Some(vec![3]));
        assert_eq!(pool.bytes(), 0);
        assert_eq!(pool.len(), 0);
    }

    #[test]
    fn queues_seen_override_tracks_direct_and_compute_independently() {
        struct OverrideGuard([Option<u32>; 2]);
        impl Drop for OverrideGuard {
            fn drop(&mut self) {
                QUEUES_SEEN_OVERRIDE.with(|c| c.set(self.0));
            }
        }
        let prev = QUEUES_SEEN_OVERRIDE.with(|c| c.replace([Some(1), Some(2)]));
        let _guard = OverrideGuard(prev);
        assert_eq!(queues_seen(ShareListType::Direct), 1);
        assert_eq!(queues_seen(ShareListType::Compute), 2);
        assert_eq!(share_after_for(queues_seen(ShareListType::Direct)), Some(0));
        assert_eq!(share_after_for(queues_seen(ShareListType::Compute)), None);
    }

    #[test]
    fn allocator_reset_before_list_reset_cleans_active_lists_and_detaches_pending() {
        let alloc = 0x7A00_A001usize;
        let other_alloc = 0x7A00_A002usize;
        let q = 0x7A00_9001usize;
        let list_unsubmitted = 0x7A00_B001usize;
        let list_completed = 0x7A00_B002usize;
        let list_pending = 0x7A00_B003usize;
        let list_pending_then_untracked = 0x7A00_B004usize;
        let list_other = 0x7A00_B005usize;

        let (f_done, _) = make_test_fence(5);
        let (f_pend, v_pend) = make_test_fence(0);
        let (f_pend2, _) = make_test_fence(0);

        let make_rec = |allocator: usize, marks: Vec<(usize, ID3D12Fence, u64)>| ListRec {
            allocator,
            dev: 0,
            list_type: None,
            shared: None,
            shared_refused: false,
            private_scratches: Vec::new(),
            private_commands: Vec::new(),
            indirect_stats: Vec::new(),
            pipelines: Vec::new(),
            marks,
            untracked: false,
        };

        {
            let mut g = LIST_RECORDINGS.lock().unwrap();
            g.insert(list_unsubmitted, make_rec(alloc, Vec::new()));
            g.insert(list_completed, make_rec(alloc, vec![(q, f_done, 5)]));
            g.insert(list_pending, make_rec(alloc, vec![(q, f_pend, 10)]));
            g.insert(list_pending_then_untracked, make_rec(alloc, vec![(q, f_pend2, 10)]));
            g.insert(list_other, make_rec(other_alloc, Vec::new()));
            TRACKED_LIST_COUNT.store(g.len() as u64, Ordering::Release);
        }
        for l in [list_unsubmitted, list_completed, list_pending, list_other] {
            track_shared_scratch_list(l);
        }

        // Reset `alloc` BEFORE any `list_reset` runs.
        allocator_reset_pool(alloc);

        // Unsubmitted & completed lists on `alloc` were removed from LIST_RECORDINGS and
        // SHARED_SCRATCH_LISTS; pending lists stay fence-gated with `allocator` cleared to 0;
        // unrelated `other_alloc` stays intact.
        {
            let g = LIST_RECORDINGS.lock().unwrap();
            assert!(!g.contains_key(&list_unsubmitted));
            assert!(!g.contains_key(&list_completed));
            assert_eq!(g.get(&list_pending).map(|r| r.allocator), Some(0));
            assert_eq!(g.get(&list_pending_then_untracked).map(|r| r.allocator), Some(0));
            assert_eq!(g.get(&list_other).map(|r| r.allocator), Some(other_alloc));
        }
        {
            let sg = SHARED_SCRATCH_LISTS.lock().unwrap();
            let set = sg.as_ref().expect("shared scratch list set present");
            assert!(!set.contains(&list_unsubmitted));
            assert!(!set.contains(&list_completed));
            assert!(set.contains(&list_pending));
            assert!(set.contains(&list_other));
        }
        assert!(!has_recordings_entry_for_test(alloc));
        assert!(!has_recordings_entry_for_test(0));

        // Delayed `list_reset` on already-reclaimed lists must never leak into RECORDINGS[alloc].
        list_reset_pool(list_unsubmitted);
        list_reset_pool(list_completed);
        assert!(!has_recordings_entry_for_test(alloc));
        assert!(!has_recordings_entry_for_test(0));

        // Detached pending list that later sees an unmarked submit (`untracked = true`) must
        // drop directly on `list_reset` rather than parking into RECORDINGS[0] or RECORDINGS[alloc].
        unsafe {
            submitted(
                q as *mut c_void,
                None,
                0,
                &[list_pending_then_untracked as *mut c_void],
            );
        }
        list_reset_pool(list_pending_then_untracked);
        assert!(!has_recordings_entry_for_test(alloc));
        assert!(!has_recordings_entry_for_test(0));

        // Detached pending list moves into FENCED_RECYCLE on `list_reset`, then harvests once complete.
        list_reset_pool(list_pending);
        assert!(!has_recordings_entry_for_test(alloc));
        assert!(!has_recordings_entry_for_test(0));
        v_pend.store(10, Ordering::Release);
        reclaim_fenced();

        // Clean up `other_alloc`.
        allocator_reset_pool(other_alloc);
        assert!(!LIST_RECORDINGS.lock().unwrap().contains_key(&list_other));
        assert!(!has_recordings_entry_for_test(other_alloc));
    }

    #[test]
    fn allocator_reset_before_list_reset_recycles_scratch_with_zero_ledger_leak() {
        let total = 128 * MB;
        let dev = 0x7A00_D001usize;
        let alloc = 0x7A00_A010usize;
        let q = 0x7A00_9010usize;
        let now = Instant::now();
        let live = Arc::new(AtomicU64::new(0));
        let ledger = Arc::new(Ledger::new());
        let mut pool: FreePool<MockScratch> = FreePool::new(total, FREE_SCRATCH_MAX_COUNT);

        let (f_done, _) = make_test_fence(7);
        let (f_pend, _) = make_test_fence(2);
        let (f_removed, _) = make_test_fence(u64::MAX);

        let s_unsub = Arc::new(MockScratch::new(101, 16 * MB, dev, &live, &ledger, total).unwrap());
        let s_done = Arc::new(MockScratch::new(102, 32 * MB, dev, &live, &ledger, total).unwrap());
        let s_pend = Arc::new(MockScratch::new(103, 8 * MB, dev, &live, &ledger, total).unwrap());
        let s_rem = Arc::new(MockScratch::new(104, 4 * MB, dev, &live, &ledger, total).unwrap());
        assert_eq!(live.load(Ordering::Relaxed), 60 * MB);
        assert_eq!(ledger.charged_bytes(), 60 * MB);

        let mut entries: Vec<(usize, bool, Vec<(usize, ID3D12Fence, u64)>, Arc<MockScratch>)> = vec![
            (alloc, false, Vec::new(), s_unsub),
            (alloc, false, vec![(q, f_done, 7)], s_done),
            (alloc, false, vec![(q, f_pend, 5)], s_pend),
            (alloc, false, vec![(q, f_removed, 1)], s_rem),
        ];

        // Simulate `allocator_reset_pool(alloc)` before `list_reset`: ready entries recycle into
        // `pool` without dropping; pending and device-removed entries stay held with `allocator = 0`.
        let mut remaining = Vec::new();
        for (mut entry_alloc, untracked, marks, scratch) in entries.drain(..) {
            if entry_alloc == alloc && list_rec_ready_on_allocator_reset(untracked, &marks) {
                let Ok(owned) = Arc::try_unwrap(scratch) else {
                    panic!("ready scratch must unwrap cleanly for recycling");
                };
                let (b, d) = (owned.bytes, owned.dev);
                assert!(pool.put(now, b, d, owned).is_empty());
            } else {
                if entry_alloc == alloc {
                    entry_alloc = 0;
                }
                remaining.push((entry_alloc, untracked, marks, scratch));
            }
        }

        // Unsubmitted (16 MiB) + completed (32 MiB) recycled directly into pool; pending (8 MiB)
        // and removed (4 MiB) stayed out of pool with `allocator == 0`.
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.bytes(), 48 * MB);
        assert_eq!(remaining.len(), 2);
        assert!(remaining.iter().all(|(a, ..)| *a == 0));
        assert_eq!(live.load(Ordering::Relaxed), 60 * MB);
        assert_eq!(ledger.charged_bytes(), 60 * MB);

        // Drain pool + drop remaining detached entries -> exact 0 LIVE and 0 LEDGER.charged.
        let (drained, drained_bytes) = pool.drain_all();
        assert_eq!(drained_bytes, 48 * MB);
        drop(drained);
        assert_eq!(live.load(Ordering::Relaxed), 12 * MB);
        assert_eq!(ledger.charged_bytes(), 12 * MB);

        drop(remaining);
        assert_eq!(live.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.charged_bytes(), 0);
    }

    #[test]
    fn shared_scratch_host_policy_gates_ps5_default_and_honors_overrides() {
        // Native Windows PC: default ON, =0 disables for A/B, =48 overrides cleanly.
        assert_eq!(
            compute_shared_bytes_for_host(256 * MB, 384 * MB, None, false, "NVIDIA GeForce RTX 4070"),
            Some(64 * MB)
        );
        assert_eq!(
            compute_shared_bytes_for_host(64 * MB, 64 * MB, None, false, "AMD Radeon RX 7800 XT"),
            Some(32 * MB)
        );
        assert_eq!(
            compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(0), false, "NVIDIA GeForce RTX 4070"),
            None
        );
        assert_eq!(
            compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(48), false, "NVIDIA GeForce RTX 4070"),
            Some(48 * MB)
        );
        // Non-Wine host named "PS5" is still treated as PC (paired with under_wine()).
        assert_eq!(
            compute_shared_bytes_for_host(256 * MB, 384 * MB, None, false, "PS5"),
            Some(64 * MB)
        );

        // Wine on non-PS5 adapters: default ON, =0 disables, =48 overrides.
        for adapter in ["", "AMD Radeon RX 7900 XT (16384 MiB VRAM)", "PS50 (0 MiB VRAM)"] {
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, None, true, adapter),
                Some(64 * MB),
                "non-PS5 Wine adapter {adapter:?} must default ON"
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(0), true, adapter),
                None
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(48), true, adapter),
                Some(48 * MB)
            );
        }

        // PS5 under Wine (exact `vram::adapter_is_ps5` forms): default OFF, explicit >0 opts in.
        for ps5_adapter in ["PS5", "PS5 (8160 MiB VRAM), feature level 11_0"] {
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, None, true, ps5_adapter),
                None,
                "PS5 adapter {ps5_adapter:?} must default Tier 1 shared scratch OFF"
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(0), true, ps5_adapter),
                None
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 384 * MB, Some(48), true, ps5_adapter),
                Some(48 * MB),
                "explicit UCL_SPLIT_SCRATCH_SHARED_MB > 0 must enable on PS5"
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 32 * MB, Some(48), true, ps5_adapter),
                Some(32 * MB),
                "explicit PS5 override must still clamp to total"
            );
            assert_eq!(
                compute_shared_bytes_for_host(256 * MB, 0, Some(48), true, ps5_adapter),
                None
            );
        }
    }

    #[test]
    fn status_line_tracker_reports_deltas_totals_and_is_silent_when_idle() {
        let mut tracker = PoolStatusTracker::new();

        // Completely idle (zero deltas and fenced=0): silent (`None`).
        assert_eq!(tracker.sample(PoolTelemetrySnapshot::ZERO), None);

        // First active window: split scratch identity (`shared + reused + recycled + created == 130`)
        // separate from indirect command storage (`cmd recycled / created`), zero waits/timeouts/disables.
        let s1 = PoolTelemetrySnapshot {
            shared_hits: 120,
            scratch_reused: 5,
            scratch_recycled: 3,
            scratch_created: 2,
            cmd_recycled: 4,
            cmd_created: 1,
            shared_wait_ms: 0,
            shared_wait_timeouts: 0,
            shared_disables: 0,
            fenced_pending: 0,
        };
        assert_eq!(
            s1.shared_hits + s1.scratch_reused + s1.scratch_recycled + s1.scratch_created,
            130
        );
        let line1 = tracker.sample(s1).expect("active window must emit status line");
        assert_eq!(
            line1,
            "D3D12.X: split-scratch (2 s): scratch shared +120 (120) / reused +5 (5) / recycled +3 (3) / created +2 (2); cmd recycled +4 (4) / created +1 (1); fenced=0; waits +0 ms (0 ms), timeouts 0 (+0), disables 0 (+0)"
        );

        // Next window with no counter change and fenced=0: silent again (`None`).
        assert_eq!(tracker.sample(s1), None);

        // Pending fenced backlog alone keeps the status line visible (`fenced=2`).
        let s_fenced = PoolTelemetrySnapshot {
            fenced_pending: 2,
            ..s1
        };
        let line_fenced = tracker.sample(s_fenced).expect("non-zero fenced backlog emits status line");
        assert_eq!(
            line_fenced,
            "D3D12.X: split-scratch (2 s): scratch shared +0 (120) / reused +0 (5) / recycled +0 (3) / created +0 (2); cmd recycled +0 (4) / created +0 (1); fenced=2; waits +0 ms (0 ms), timeouts 0 (+0), disables 0 (+0)"
        );

        // Subsequent window with foreign wait, timeout, and disable reports both deltas and totals.
        let s2 = PoolTelemetrySnapshot {
            shared_hits: 150,
            scratch_reused: 7,
            scratch_recycled: 8,
            scratch_created: 3,
            cmd_recycled: 6,
            cmd_created: 2,
            shared_wait_ms: 42,
            shared_wait_timeouts: 1,
            shared_disables: 1,
            fenced_pending: 0,
        };
        let line2 = tracker.sample(s2).expect("wait/timeout window must emit status line");
        assert_eq!(
            line2,
            "D3D12.X: split-scratch (2 s): scratch shared +30 (150) / reused +2 (7) / recycled +5 (8) / created +1 (3); cmd recycled +2 (6) / created +1 (2); fenced=0; waits +42 ms (42 ms), timeouts 1 (+1), disables 1 (+1)"
        );

        // Idle again after counters stabilize and fenced backlog drains to 0.
        assert_eq!(tracker.sample(s2), None);
    }

    #[test]
    fn shared_create_runs_off_lock_and_rolls_back_on_concurrent_disable_remove_or_panic() {
        #[derive(Clone)]
        struct FakeShared {
            id: u64,
            bytes: u64,
            off: Arc<AtomicBool>,
        }

        let dev = 0x8B00_0001usize;
        let key = (dev, ShareListType::Compute);
        let raw_ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let total = 128 * MB;

        // 1. Create hook runs strictly OFF-LOCK (try_lock succeeds!) and concurrent caller sees
        //    `SharedSlot::Creating` -> `RetryLater` without blocking.
        let slots: Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<FakeShared>>> =
            Mutex::new(HashMap::new());
        let ledger = Ledger::new();
        let saw_unlocked = AtomicBool::new(false);
        let concurrent_got_retry = AtomicBool::new(false);
        let discarded = AtomicU64::new(0);

        let res = acquire_shared_in(
            &slots,
            &ledger,
            key,
            raw_ty,
            32 * MB,
            16 * MB,
            4096,
            total,
            0,
            true,
            |s: &FakeShared| s.bytes,
            |s: &FakeShared| s.off.load(Ordering::Acquire),
            |bytes| {
                // Prove `slots` mutex is NOT held during the driver create hook!
                assert!(
                    slots.try_lock().is_ok(),
                    "SHARED_SLOTS must NEVER be held across CreateCommittedResource"
                );
                saw_unlocked.store(true, Ordering::Release);
                assert_eq!(ledger.charged_bytes(), bytes);
                // Simulate a concurrent recorder arriving while slot is `Creating`: must return
                // `RetryLater` immediately without blocking or starting a second create.
                let nested = acquire_shared_in(
                    &slots,
                    &ledger,
                    key,
                    raw_ty,
                    32 * MB,
                    16 * MB,
                    4096,
                    total,
                    0,
                    true,
                    |s: &FakeShared| s.bytes,
                    |s: &FakeShared| s.off.load(Ordering::Acquire),
                    |_| -> Option<u64> { panic!("concurrent caller must not invoke create while Creating") },
                    |_: u64, _: u64, _: u64| -> FakeShared { unreachable!() },
                    |_: u64| unreachable!(),
                );
                assert!(matches!(nested, SharedAcquireAttempt::RetryLater));
                concurrent_got_retry.store(true, Ordering::Release);
                Some(101u64)
            },
            |id, bytes, _| FakeShared {
                id,
                bytes,
                off: Arc::new(AtomicBool::new(false)),
            },
            |_| {
                discarded.fetch_add(1, Ordering::Relaxed);
            },
        );
        assert!(saw_unlocked.load(Ordering::Acquire));
        assert!(concurrent_got_retry.load(Ordering::Acquire));
        assert_eq!(discarded.load(Ordering::Relaxed), 0);
        assert_eq!(ledger.charged_bytes(), 32 * MB);
        match res {
            SharedAcquireAttempt::Found(sh, sel, created_bytes) => {
                assert_eq!(sh.id, 101);
                assert!(sel.used);
                assert_eq!(created_bytes, Some(32 * MB));
            }
            _ => panic!("expected Found on clean off-lock create"),
        }

        // Subsequent call reuses `Ready` (`created_bytes == None`) without creating again.
        let hit = acquire_shared_in(
            &slots,
            &ledger,
            key,
            raw_ty,
            32 * MB,
            16 * MB,
            4096,
            total,
            0,
            true,
            |s: &FakeShared| s.bytes,
            |s: &FakeShared| s.off.load(Ordering::Acquire),
            |_| -> Option<u64> { panic!("Ready slot must not create again") },
            |_: u64, _: u64, _: u64| -> FakeShared { unreachable!() },
            |_: u64| unreachable!(),
        );
        match hit {
            SharedAcquireAttempt::Found(sh, sel, created_bytes) => {
                assert_eq!(sh.id, 101);
                assert!(sel.used);
                assert_eq!(created_bytes, None);
            }
            _ => panic!("expected Ready hit"),
        }

        // 2. Concurrent `note_queue_use_in` sets `entry.off = true` while `Creating`: publish must
        //    refuse, keep `entry.off == true`, roll back `ledger`, and run `on_discard` off-lock!
        let slots_dis: Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<FakeShared>>> =
            Mutex::new(HashMap::new());
        let ledger_dis = Ledger::new();
        {
            let mut g = slots_dis.lock().unwrap();
            assert_eq!(note_queue_use_in(&mut g, dev, ShareListType::Compute, 0x10, |_| (false, false)), (None, false));
        }
        let discard_off_lock = AtomicBool::new(false);
        let res_dis = acquire_shared_in(
            &slots_dis,
            &ledger_dis,
            key,
            raw_ty,
            32 * MB,
            16 * MB,
            4096,
            total,
            0,
            true,
            |s: &FakeShared| s.bytes,
            |s: &FakeShared| s.off.load(Ordering::Acquire),
            |_| {
                let mut g = slots_dis.lock().unwrap();
                let (pair, newly) = note_queue_use_in(&mut g, dev, ShareListType::Compute, 0x20, |_| (false, false));
                assert_eq!(pair, Some((0x10, 0x20)));
                assert!(newly);
                Some(202u64)
            },
            |id, bytes, _| FakeShared {
                id,
                bytes,
                off: Arc::new(AtomicBool::new(false)),
            },
            |buf| {
                assert_eq!(buf, 202);
                assert!(slots_dis.try_lock().is_ok(), "on_discard must run off-lock");
                discard_off_lock.store(true, Ordering::Release);
            },
        );
        assert!(matches!(res_dis, SharedAcquireAttempt::Refused));
        assert!(discard_off_lock.load(Ordering::Acquire));
        assert_eq!(ledger_dis.charged_bytes(), 0, "uncommitted reservation must roll back");
        {
            let g = slots_dis.lock().unwrap();
            let entry = &g[&key];
            assert!(entry.off, "off=true set during Creating must never be overwritten");
            assert!(entry.slot.is_none());
        }

        // 3. Concurrent `remove_device` removes the slot entry while `Creating`: publish must
        //    refuse without re-inserting, roll back `ledger`, and run `on_discard` off-lock!
        let slots_rem: Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<FakeShared>>> =
            Mutex::new(HashMap::new());
        let ledger_rem = Ledger::new();
        let rem_discarded = AtomicBool::new(false);
        let res_rem = acquire_shared_in(
            &slots_rem,
            &ledger_rem,
            key,
            raw_ty,
            32 * MB,
            16 * MB,
            4096,
            total,
            0,
            true,
            |s: &FakeShared| s.bytes,
            |s: &FakeShared| s.off.load(Ordering::Acquire),
            |_| {
                assert!(slots_rem.lock().unwrap().remove(&key).is_some());
                Some(303u64)
            },
            |id, bytes, _| FakeShared {
                id,
                bytes,
                off: Arc::new(AtomicBool::new(false)),
            },
            |buf| {
                assert_eq!(buf, 303);
                assert!(slots_rem.try_lock().is_ok());
                rem_discarded.store(true, Ordering::Release);
            },
        );
        assert!(matches!(res_rem, SharedAcquireAttempt::Refused));
        assert!(rem_discarded.load(Ordering::Acquire));
        assert_eq!(ledger_rem.charged_bytes(), 0);
        assert!(!slots_rem.lock().unwrap().contains_key(&key));

        // 4. Panic inside off-lock create clears `Creating` via `CreatingSlotGuard` and rolls back
        //    `ledger.charged` to 0 so the slot is never wedged in `Creating`.
        let slots_panic: Mutex<HashMap<(usize, ShareListType), DeviceTypeShareState<FakeShared>>> =
            Mutex::new(HashMap::new());
        let ledger_panic = Ledger::new();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = acquire_shared_in(
                &slots_panic,
                &ledger_panic,
                key,
                raw_ty,
                32 * MB,
                16 * MB,
                4096,
                total,
                0,
                true,
                |s: &FakeShared| s.bytes,
                |s: &FakeShared| s.off.load(Ordering::Acquire),
                |_| -> Option<u64> { panic!("simulated create panic") },
                |id, bytes, _| FakeShared {
                    id,
                    bytes,
                    off: Arc::new(AtomicBool::new(false)),
                },
                |_| {},
            );
        }));
        assert!(caught.is_err());
        assert_eq!(ledger_panic.charged_bytes(), 0, "panic during create must roll back ledger");
        assert!(
            slots_panic.lock().unwrap()[&key].slot.is_none(),
            "CreatingSlotGuard must clear Creating on unwind"
        );
    }

    #[test]
    fn fenced_recycle_queue_early_exits_per_queue_and_isolates_queues() {
        let (f1, v1) = make_test_fence(5);
        let (f2, v2) = make_test_fence(5);
        let (q1, q2) = (0x9100_0001usize, 0x9100_0002usize);

        let mut queue: FencedRecycleQueue<u64> = FencedRecycleQueue::new();
        // Queue 1: three FIFO batches (targets 10, 20, 30); head (10) is pending while f1=5.
        queue.push(vec![(q1, f1.clone(), 10)], 101);
        queue.push(vec![(q1, f1.clone(), 20)], 102);
        queue.push(vec![(q1, f1.clone(), 30)], 103);
        // Queue 2: two FIFO batches (targets 5, 15); head (5) is already completed while f2=5.
        queue.push(vec![(q2, f2.clone(), 5)], 201);
        queue.push(vec![(q2, f2.clone(), 15)], 202);
        assert_eq!(queue.len(), 5);

        // Pass 1: Queue 1 MUST early-exit after polling ONLY head 10 (never polling 20 or 30!),
        // while Queue 2 pops completed head 5 and early-exits at 15.
        let mut polled_q1: Vec<u64> = Vec::new();
        let mut polled_q2: Vec<u64> = Vec::new();
        let ready1 = queue.pop_completed(|f, target| {
            if f.as_raw() == f1.as_raw() {
                polled_q1.push(target);
            } else if f.as_raw() == f2.as_raw() {
                polled_q2.push(target);
            }
            unsafe { fence_state(f, target) }
        });
        assert_eq!(ready1, vec![201], "Queue 2 completed head must reclaim immediately");
        assert_eq!(queue.len(), 4);
        assert_eq!(polled_q1, vec![10], "early-exit must stop at first pending head without polling tail");
        assert_eq!(polled_q2, vec![5, 15]);

        // Add a multi-queue batch waiting on both f1=30 and f2=15.
        queue.push(vec![(q1, f1.clone(), 30), (q2, f2.clone(), 15)], 301);
        assert_eq!(queue.len(), 5);

        // Pass 2: Advance f1=25 -> pops 10 and 20 from Queue 1 and early-exits at 30; multi-mark
        // still waits on f1=30 and f2=15.
        v1.store(25, Ordering::Release);
        let ready2 = queue.pop_completed(|f, target| unsafe { fence_state(f, target) });
        assert_eq!(ready2, vec![101, 102]);
        assert_eq!(queue.len(), 3);

        // Pass 3: Device-removed sentinel on f1 (u64::MAX) never completes head 30, while f2=15
        // completes Queue 2's tail 15 and drops its empty deque.
        v1.store(u64::MAX, Ordering::Release);
        v2.store(15, Ordering::Release);
        let ready3 = queue.pop_completed(|f, target| unsafe { fence_state(f, target) });
        assert_eq!(ready3, vec![202]);
        assert_eq!(queue.len(), 2);

        // Pass 4: Complete f1=30 -> drains remaining head 30 and multi-mark batch 301.
        v1.store(30, Ordering::Release);
        let mut ready4 = queue.pop_completed(|f, target| unsafe { fence_state(f, target) });
        ready4.sort_unstable();
        assert_eq!(ready4, vec![103, 301]);
        assert_eq!(queue.len(), 0);

        // Pass 5: Out-of-order reset on the same queue (target 50 pushed before 40) preserves
        // ascending order so target 40 still reclaims immediately when f1=45 without stalling
        // behind pending target 50.
        queue.push(vec![(q1, f1.clone(), 50)], 402);
        queue.push(vec![(q1, f1.clone(), 40)], 401);
        v1.store(45, Ordering::Release);
        let ready5 = queue.pop_completed(|f, target| unsafe { fence_state(f, target) });
        assert_eq!(ready5, vec![401]);
        assert_eq!(queue.len(), 1);
        v1.store(50, Ordering::Release);
        let ready6 = queue.pop_completed(|f, target| unsafe { fence_state(f, target) });
        assert_eq!(ready6, vec![402]);
        assert_eq!(queue.len(), 0);
    }

    #[test]
    fn scratch_pool_idle_age_tightens_under_hard_vram_pressure() {
        assert_eq!(effective_free_idle_age(false), FREE_IDLE_AGE);
        assert_eq!(effective_free_idle_age(true), vram::HARD_IDLE);
        assert!(effective_free_idle_age(true) < effective_free_idle_age(false));
    }
}

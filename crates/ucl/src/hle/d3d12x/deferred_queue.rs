//! Defer unsatisfied cross-queue GPU `ID3D12CommandQueue::Wait` calls (`UCL_DEFER_UNSATISFIED_WAITS`,
//! default on for non-PS5 adapters and default off on the PS5 RADV-under-Wine adapter; explicit
//! `0`/`1` overrides on both) until a matching `Signal(>= value)` has actually been submitted to
//! D3D12 (or already completed / signaled on the CPU).
//!
//! Why: on NVIDIA WDDM drivers under VRAM/residency pressure, handing the driver a GPU `queue.Wait`
//! whose producer `Signal` has not been submitted yet can wedge the producer's own command recording
//! / allocation destruction path (`NtGdiDdDDIDestroyAllocation2`) before the producer ever reaches
//! its `Signal`. Holding the unsatisfied `Wait` — together with every subsequent op on the same
//! consumer queue in strict FIFO order — keeps the driver free of unsatisfied GPU waits while
//! preserving exact D3D12 submission semantics.
//!
//! Concurrency & lock-hierarchy invariants:
//! * `STATE` never nests any UCL subsystem lock (`queue_submit`, `SYNC_GRAPH`, `PROGRESS`,
//!   `QUEUE_IDS`, `PRESENTER`, `vram::PAGES`, `sparse::STATE`, `LISTS`) and is never held across
//!   D3D12 queue submissions, DXGI `Present`, or COM object drops. (`real::fence_completed` reads
//!   the D3D12 fence value, taking only the leaf `real::EXTS` table for adopted fences.)
//! * Flushing runs exclusively on the dedicated condvar-driven `ucl-defer-flush` worker thread
//!   (spawned lazily on the first deferred wait; zero polling and zero sleeps on title threads),
//!   so internal callers that invoke `native_queue_signal` while holding subsystem locks
//!   (`vram::PAGES`, `sparse::STATE`, `present::PRESENTER`, etc.) only update `STATE` and notify
//!   `FLUSH_CV` — never executing D3D12 submissions, `IDXGISwapChain3::Present`, or COM drops
//!   inline under caller locks.
//! * `SendQueue` references are released asynchronously via `present::drop_later`, so neither
//!   callers nor `ucl-defer-flush` ever trigger synchronous `quiesce_queue` / cache invalidation.
//! * While a queue `q` is present in `STATE.queues`, caller threads (holding `queue_submit::with(q)`)
//!   never touch D3D12 directly on `q` — they only append to `q.ops`. At most one flusher (`q.flushing`)
//!   drains ready prefix ops in strict FIFO order via `raw_native_queue_*_unlocked`, removing `q`
//!   under `STATE` only after its last native D3D12 call has returned and `q.ops` is empty.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::{IUnknown, Interface};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12CommandQueue, ID3D12Device, ID3D12Fence,
};
use windows::Win32::Graphics::Dxgi::{IDXGISwapChain3, DXGI_PRESENT};

/// Resolved process-wide policy state in [`ENABLED_STATE`].
const STATE_UNINIT: u8 = 0;
const STATE_OFF: u8 = 1;
const STATE_ON: u8 = 2;

/// Latched once in [`init_for_adapter`] when the D3D12 device is created so the hot path in
/// [`enabled`] pays only two relaxed/acquire atomic loads without latching before the adapter is
/// known.
static ENABLED_STATE: AtomicU8 = AtomicU8::new(STATE_UNINIT);

/// Threshold past which a continuously held deferred queue logs a one-time diagnostic (once per
/// hold episode) so multi-second holds can be cross-referenced with cold PSO build timestamps.
const LONG_HOLD_LOG_THRESHOLD: Duration = Duration::from_secs(5);

/// Process shutdown flag set before `end_title` suspends other threads so `drain_gpu` never
/// contends on `STATE` if a suspended thread owned it.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// Set once `ucl-defer-flush` is spawned so off-path callers (`UCL_DEFER_UNSATISFIED_WAITS=0`)
/// skip even the TLS check in [`wrapper_teardown_on_cl_release`].
static FLUSHER_STARTED: AtomicBool = AtomicBool::new(false);

/// Number of queues currently present in `STATE.queues` (O(1) lock-free fast path).
static HELD_QUEUE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of distinct PC command list pointers currently queued or executing inside a deferred
/// `Execute` op (O(1) lock-free fast path for `is_list_deferred`).
static DEFERRED_LIST_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Telemetry counters.
static DEFERRED_WAITS: AtomicU64 = AtomicU64::new(0);
static RELEASED_WAITS: AtomicU64 = AtomicU64::new(0);
static DEFERRED_OPS: AtomicU64 = AtomicU64::new(0);
static FLUSHED_OPS: AtomicU64 = AtomicU64::new(0);
static GPU_SIGNAL_NOTIFIES: AtomicU64 = AtomicU64::new(0);
static CPU_SIGNAL_RELEASES: AtomicU64 = AtomicU64::new(0);
static PRESENT_DROPS: AtomicU64 = AtomicU64::new(0);
static RAW_LIST_WAITS: AtomicU64 = AtomicU64::new(0);
static RAW_LIST_WAIT_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// Longest completed hold duration (in microseconds) observed in the current 2 s window and
/// overall since process startup.
static WINDOW_PEAK_HOLD_US: AtomicU64 = AtomicU64::new(0);
static OVERALL_PEAK_HOLD_US: AtomicU64 = AtomicU64::new(0);
/// Number of long-hold (`>= 5 s`) diagnostic lines emitted (at most once per hold episode).
static LONG_HOLD_LOGS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// True on `ucl-defer-flush` while releasing deferred `ID3D12CommandList` references so
    /// `real::cl_release` tears down any owning `title_list` wrapper even when deferral was
    /// enabled only via a per-thread test guard on the submitting thread.
    static DROPPING_DEFERRED_LISTS: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// Scoped per-thread override so unit tests exercise deferred_queue (and wake `ucl-defer-flush`,
    /// which drains `STATE.queues` without consulting `enabled()`) without ever toggling deferral
    /// on unrelated parallel test threads.
    static TEST_THREAD_OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) };
}

struct SendQueue(ID3D12CommandQueue);
// SAFETY: `ID3D12CommandQueue` COM AddRef/Release is thread-safe; native queue calls on a held
// queue are serialized exclusively by `QueueBacklog::flushing`.
unsafe impl Send for SendQueue {}

struct SendFence(ID3D12Fence);
// SAFETY: `ID3D12Fence` COM methods (`GetCompletedValue`, `Signal`, AddRef/Release) are thread-safe.
unsafe impl Send for SendFence {}

struct SendCommandList(ID3D12CommandList);
// SAFETY: Deferred command lists are closed and untouched until executed; AddRef/Release is atomic.
unsafe impl Send for SendCommandList {}

struct SendSwapChain(IDXGISwapChain3);
// SAFETY: `present.rs` calls atomic `try_begin_present` before any DXGI access, preventing
// concurrent `IDXGISwapChain3` use while a deferred `Present` is queued or executing.
unsafe impl Send for SendSwapChain {}

enum DeferredOp {
    Wait {
        fence: SendFence,
        value: u64,
        armed_at: Instant,
        first_armed_at: Instant,
        last_progress_at: Instant,
        last_completions: u64,
        held_cap_dumped: bool,
        stuck_logged: bool,
    },
    Execute {
        lists: Vec<SendCommandList>,
        raw_ptrs: Vec<usize>,
    },
    Signal {
        fence: SendFence,
        value: u64,
    },
    Present {
        sc: SendSwapChain,
        token: u64,
        extra_tokens: Vec<u64>,
    },
}

#[derive(Clone, Copy, Debug)]
struct LongHoldState {
    started_at: Instant,
    started_uptime_s: f64,
    logged: bool,
}

impl LongHoldState {
    fn new(started_at: Instant, started_uptime_s: f64) -> Self {
        Self { started_at, started_uptime_s, logged: false }
    }

    /// Returns `Some(elapsed)` at most once per hold episode once `now - started_at >= threshold`.
    fn check_trigger(&mut self, now: Instant, threshold: Duration) -> Option<Duration> {
        if self.logged {
            return None;
        }
        let elapsed = now.saturating_duration_since(self.started_at);
        if elapsed >= threshold {
            self.logged = true;
            Some(elapsed)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct LongHoldSnapshot {
    q_raw: usize,
    started_uptime_s: f64,
    elapsed_ms: u128,
    ops_len: usize,
    wait_fence: usize,
    wait_value: u64,
    done: Option<u64>,
    gpu_sub: u64,
    title_held: Option<bool>,
    flushing: bool,
}

fn format_long_hold_log(snap: &LongHoldSnapshot, qid: Option<usize>) -> String {
    let q_label = match qid {
        Some(id) => format!("q{id} ({:#x})", snap.q_raw),
        None => format!("queue {:#x}", snap.q_raw),
    };
    let wait_s = if snap.wait_fence != 0 {
        match snap.done {
            Some(done) => format!(
                "waiting on fence {:#x} >= {:#x} (done {done:#x}, gpu_sub {:#x})",
                snap.wait_fence, snap.wait_value, snap.gpu_sub
            ),
            None => format!(
                "last wait fence {:#x} >= {:#x}",
                snap.wait_fence, snap.wait_value
            ),
        }
    } else {
        "no active wait".to_string()
    };
    let state_s = match (snap.title_held, snap.flushing) {
        (Some(th), true) => format!("; flushing, title_held={th}"),
        (Some(th), false) => format!("; title_held={th}"),
        (None, true) => "; releasing".to_string(),
        (None, false) => String::new(),
    };
    format!(
        "D3D12.X: deferred-queue long hold (>= {} ms): {q_label} started at t={:.3}s, held {} ms ({} ops), {wait_s}{state_s}",
        LONG_HOLD_LOG_THRESHOLD.as_millis(),
        snap.started_uptime_s,
        snap.elapsed_ms,
        snap.ops_len,
    )
}

fn emit_long_hold_log(snap: &LongHoldSnapshot, qid: Option<usize>) {
    LONG_HOLD_LOGS.fetch_add(1, Ordering::Relaxed);
    crate::xlog_warn!("{}", format_long_hold_log(snap, qid));
}

struct QueueBacklog {
    queue: SendQueue,
    flushing: bool,
    ops: VecDeque<DeferredOp>,
    queued_presents: usize,
    hold: LongHoldState,
    peak_ops: usize,
    last_wait_fence: usize,
    last_wait_value: u64,
}

impl QueueBacklog {
    fn push_op(&mut self, op: DeferredOp) {
        self.ops.push_back(op);
        self.peak_ops = self.peak_ops.max(self.ops.len());
    }

    fn take_release_long_hold(&mut self, q_raw: usize, now: Instant) -> Option<LongHoldSnapshot> {
        let elapsed = self.hold.check_trigger(now, LONG_HOLD_LOG_THRESHOLD)?;
        Some(LongHoldSnapshot {
            q_raw,
            started_uptime_s: self.hold.started_uptime_s,
            elapsed_ms: elapsed.as_millis(),
            ops_len: self.peak_ops,
            wait_fence: self.last_wait_fence,
            wait_value: self.last_wait_value,
            done: None,
            gpu_sub: 0,
            title_held: None,
            flushing: true,
        })
    }
}

struct SubmittedFence {
    /// Holds a strong COM reference while `max_val` is in flight so D3D12 cannot free and reuse
    /// the raw pointer address for a fresh fence with a lower value.
    fence: SendFence,
    max_val: u64,
}

#[derive(Default)]
struct DeferredState {
    /// Driver-submitted watermark: raw `ID3D12Fence` pointer -> highest value whose native
    /// `ID3D12CommandQueue::Signal` has returned `S_OK`. Pruned once `fence_completed >= max_val`.
    gpu_submitted: HashMap<usize, SubmittedFence>,
    /// Queues with pending deferred ops or actively draining on `ucl-defer-flush`.
    queues: HashMap<usize, QueueBacklog>,
    /// Raw PC command list pointer -> number of queued or currently-executing `DeferredOp::Execute`
    /// batches referencing that list.
    deferred_lists: HashMap<usize, usize>,
    /// Raw queue pointer -> count of `DeferredOp::Present` currently inside `IDXGISwapChain3::Present`.
    running_presents: HashMap<usize, usize>,
    /// Raw queue pointer -> count of immediate (non-deferred) `present_now` calls currently inside
    /// `try_begin_present_or_attach_token` .. `sc.Present` (or before handing off to
    /// `DeferredOp::Present`).
    present_in_flight: HashMap<usize, usize>,
    /// Raw queue pointer -> frame tokens atomically attached while a deferred `Present`
    /// (`running_presents > 0`) or immediate `Present` (`present_in_flight > 0`) was already
    /// active on that queue. Drained and passed to `frame::mark_flipped` strictly AFTER
    /// `sc.Present` returns (or moved into `DeferredOp::Present.extra_tokens` on handoff).
    running_present_tokens: HashMap<usize, Vec<u64>>,
    /// Test-only `(queue_raw, fence_raw)` pairs held back from `ucl-defer-flush`, `poll_watchdog`,
    /// and unrelated signal wakes until `note_cpu_signal(fence_raw, _)` acquires `STATE`.
    #[cfg(test)]
    flush_hold: Vec<(usize, usize)>,
}

impl DeferredState {
    #[inline]
    fn is_queue_flush_held(&self, q_raw: usize) -> bool {
        #[cfg(test)]
        {
            self.flush_hold.iter().any(|&(q, _)| q == q_raw)
        }
        #[cfg(not(test))]
        {
            let _ = q_raw;
            false
        }
    }
}

static STATE: LazyLock<Mutex<DeferredState>> = LazyLock::new(|| Mutex::new(DeferredState::default()));
/// Signaled whenever at least one unflushed held queue becomes ready to drain (wakes `ucl-defer-flush`).
static FLUSH_CV: LazyLock<Condvar> = LazyLock::new(Condvar::new);
/// Signaled when a deferred command list finishes executing, a running `Present` returns, or a
/// held queue finishes draining completely.
static DONE_CV: LazyLock<Condvar> = LazyLock::new(Condvar::new);

/// Release a `SendQueue` off the calling thread via `present::drop_later` so neither internal
/// locked callers nor `ucl-defer-flush` ever run synchronous `quiesce_queue` / cache invalidation.
fn drop_queue_later(q: SendQueue) {
    super::present::drop_later(vec![q.0]);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnableReason {
    /// Explicit `UCL_DEFER_UNSATISFIED_WAITS` environment override (`0`/`1`).
    EnvOverride,
    /// Unset/empty env var on a non-PS5 adapter (default on).
    DefaultNonPs5,
    /// Unset/empty env var on the PS5 RADV-under-Wine adapter (default off).
    DefaultPs5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EnableDecision {
    enabled: bool,
    reason: EnableReason,
}

fn parse_env_override(env: Option<&str>) -> Option<bool> {
    let raw = env.map(str::trim).filter(|s| !s.is_empty())?;
    if raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("on") {
        Some(true)
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") || raw.eq_ignore_ascii_case("off") {
        Some(false)
    } else {
        None
    }
}

fn decide_enabled(env: Option<&str>, ps5: bool) -> EnableDecision {
    match parse_env_override(env) {
        Some(enabled) => EnableDecision { enabled, reason: EnableReason::EnvOverride },
        None if ps5 => EnableDecision { enabled: false, reason: EnableReason::DefaultPs5 },
        None => EnableDecision { enabled: true, reason: EnableReason::DefaultNonPs5 },
    }
}

/// Resolve `UCL_DEFER_UNSATISFIED_WAITS` for `(under_wine, adapter)` reusing
/// [`super::vram::adapter_is_ps5`].
fn decide_for_adapter(env: Option<&str>, under_wine: bool, adapter: &str) -> EnableDecision {
    let ps5 = under_wine && super::vram::adapter_is_ps5(adapter);
    decide_enabled(env, ps5)
}

fn format_startup_log(decision: EnableDecision, adapter: &str) -> String {
    let adapter_s = if adapter.is_empty() { "unknown" } else { adapter };
    match (decision.enabled, decision.reason) {
        (true, EnableReason::EnvOverride) => format!(
            "D3D12.X: UCL_DEFER_UNSATISFIED_WAITS=1 (env override; adapter '{adapter_s}') – unsatisfied GPU queue.Wait calls are held until their producer Signal is submitted"
        ),
        (false, EnableReason::EnvOverride) => format!(
            "D3D12.X: UCL_DEFER_UNSATISFIED_WAITS=0 (env override; adapter '{adapter_s}') – deferred queue waits disabled"
        ),
        (true, EnableReason::DefaultNonPs5) => format!(
            "D3D12.X: UCL_DEFER_UNSATISFIED_WAITS=1 (default on for non-PS5 adapter '{adapter_s}'; UCL_DEFER_UNSATISFIED_WAITS=0 disables) – unsatisfied GPU queue.Wait calls are held until their producer Signal is submitted"
        ),
        (false, EnableReason::DefaultPs5) => format!(
            "D3D12.X: UCL_DEFER_UNSATISFIED_WAITS=0 (default off on PS5 adapter '{adapter_s}'; UCL_DEFER_UNSATISFIED_WAITS=1 enables) – deferred queue waits disabled"
        ),
        (true, EnableReason::DefaultPs5) | (false, EnableReason::DefaultNonPs5) => format!(
            "D3D12.X: UCL_DEFER_UNSATISFIED_WAITS={} (adapter '{adapter_s}')",
            u8::from(decision.enabled)
        ),
    }
}

/// Latch `UCL_DEFER_UNSATISFIED_WAITS` once the process-wide D3D12 adapter name is known and log
/// the chosen setting and reason once at startup.
pub(super) fn init_for_adapter(adapter: &str) {
    let env = std::env::var("UCL_DEFER_UNSATISFIED_WAITS").ok();
    let decision = decide_for_adapter(env.as_deref(), crate::util::under_wine(), adapter);
    let next = if decision.enabled { STATE_ON } else { STATE_OFF };
    if ENABLED_STATE
        .compare_exchange(STATE_UNINIT, next, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        crate::xlog_info!("{}", format_startup_log(decision, adapter));
    }
}

#[cold]
fn explicit_env_override_before_init() -> bool {
    static EXPLICIT_ENV: OnceLock<Option<bool>> = OnceLock::new();
    (*EXPLICIT_ENV.get_or_init(|| {
        parse_env_override(std::env::var("UCL_DEFER_UNSATISFIED_WAITS").ok().as_deref())
    }))
    .unwrap_or(false)
}

/// Whether `UCL_DEFER_UNSATISFIED_WAITS` is active: default on for non-PS5 adapters, default off
/// on the PS5 RADV-under-Wine adapter (`vram::adapter_is_ps5`), with explicit `0`/`1` overriding
/// both. Does not prematurely latch before [`init_for_adapter`] knows the adapter.
#[inline]
pub(crate) fn enabled() -> bool {
    if SHUTDOWN.load(Ordering::Acquire) {
        return false;
    }
    #[cfg(test)]
    {
        if let Some(v) = TEST_THREAD_OVERRIDE.with(Cell::get) {
            return v;
        }
    }
    match ENABLED_STATE.load(Ordering::Acquire) {
        STATE_ON => true,
        STATE_OFF => false,
        _ => explicit_env_override_before_init(),
    }
}

/// Whether `real::cl_release` must check `title_list` primary->wrapper teardown on this thread.
/// Always `false` when `UCL_DEFER_UNSATISFIED_WAITS=0`, preserving strict zero-extra-lock
/// off-path parity on every PC command-list `Release` (including UCL's own lists).
#[inline]
pub(crate) fn wrapper_teardown_on_cl_release() -> bool {
    enabled() || (FLUSHER_STARTED.load(Ordering::Acquire) && DROPPING_DEFERRED_LISTS.with(Cell::get))
}

fn with_deferred_list_drop<R>(f: impl FnOnce() -> R) -> R {
    struct DropFlagGuard(bool);
    impl Drop for DropFlagGuard {
        fn drop(&mut self) {
            DROPPING_DEFERRED_LISTS.with(|c| c.set(self.0));
        }
    }
    let _guard = DropFlagGuard(DROPPING_DEFERRED_LISTS.with(|c| c.replace(true)));
    f()
}

fn record_hold_duration(dur: Duration) {
    let us = dur.as_micros().min(u64::MAX as u128) as u64;
    if us > 0 {
        WINDOW_PEAK_HOLD_US.fetch_max(us, Ordering::Relaxed);
        OVERALL_PEAK_HOLD_US.fetch_max(us, Ordering::Relaxed);
    }
}

/// Outcome of [`wait_list_executed`] on raw command-list reset paths (`cl_reset`,
/// `reset_pc_inner`, and `kickoff_x` without a standby).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    /// List was not deferred (or deferral is disabled); no wait occurred.
    NotDeferred,
    /// List was deferred; caller blocked until `ucl-defer-flush` executed it.
    Waited,
    /// List was still deferred when `timeout` elapsed.
    Timeout,
}

/// Disable deferral before `end_title` suspends other threads so shutdown `drain_gpu` never
/// contends on a lock held by a suspended thread.
pub(crate) fn begin_shutdown() {
    SHUTDOWN.store(true, Ordering::Release);
    FLUSH_CV.notify_all();
    DONE_CV.notify_all();
}

/// Whether at least one queue currently has deferred work waiting or draining.
#[inline]
pub(crate) fn has_held_queues() -> bool {
    HELD_QUEUE_COUNT.load(Ordering::Acquire) > 0
}

/// Whether `queue_raw` is currently held in the deferred queue table.
pub(crate) fn is_queue_held(queue_raw: usize) -> bool {
    if !enabled() || queue_raw == 0 || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.queues.contains_key(&queue_raw)
}

/// Wait up to `timeout` until `queue_raw` is no longer present in `STATE.queues`.
/// Returns `true` if `queue_raw` is unheld.
pub(crate) fn wait_queue_unheld(queue_raw: usize, timeout: Duration) -> bool {
    if !enabled() || queue_raw == 0 || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return true;
    }
    let deadline = Instant::now() + timeout;
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    while s.queues.contains_key(&queue_raw) {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        let (next, res) = DONE_CV.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner());
        s = next;
        if res.timed_out() && s.queues.contains_key(&queue_raw) {
            return false;
        }
    }
    true
}

/// Whether PC command list `list_raw` is still sitting un-executed (or currently being submitted)
/// inside a deferred `ExecuteCommandLists` batch.
pub(crate) fn is_list_deferred(list_raw: usize) -> bool {
    if !enabled() || list_raw == 0 || DEFERRED_LIST_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.deferred_lists.contains_key(&list_raw)
}

/// Wait up to `timeout` for a raw (unwrapped) PC command list to finish its deferred native
/// `ExecuteCommandLists` before calling native `ID3D12GraphicsCommandList::Reset`.
///
/// Counts every actual deferred wait (once per call that observes `list_raw` deferred) and every
/// timeout (`WaitOutcome::Timeout`) in lock-free telemetry atomics exposed on the 2 s status line.
pub(crate) fn wait_list_executed(list_raw: usize, timeout: Duration) -> WaitOutcome {
    if !enabled() || list_raw == 0 || DEFERRED_LIST_COUNT.load(Ordering::Acquire) == 0 {
        return WaitOutcome::NotDeferred;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !s.deferred_lists.contains_key(&list_raw) {
        return WaitOutcome::NotDeferred;
    }
    RAW_LIST_WAITS.fetch_add(1, Ordering::Relaxed);
    let deadline = Instant::now() + timeout;
    while s.deferred_lists.contains_key(&list_raw) {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            RAW_LIST_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            return WaitOutcome::Timeout;
        };
        let (next, res) = DONE_CV.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner());
        s = next;
        if res.timed_out() && s.deferred_lists.contains_key(&list_raw) {
            RAW_LIST_WAIT_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            return WaitOutcome::Timeout;
        }
    }
    WaitOutcome::Waited
}

/// RAII guard returned by [`try_begin_present_or_attach_token`] when no `Present` is queued or
/// actively executing on `queue_raw`.
///
/// Keeps `STATE.present_in_flight[queue_raw]` armed across the immediate present so any concurrent
/// `try_begin_present_or_attach_token` atomically attaches its frame token to
/// `STATE.running_present_tokens`, and either:
/// - hands off the slot and any late-attached tokens into a queued `DeferredOp::Present` via
///   [`Self::enqueue_deferred_present_if_held`] under a single `STATE` lock, OR
/// - on drop (strictly after immediate `sc.Present` returns or on early error), drains
///   `running_present_tokens`, calls `frame::mark_flipped` outside `STATE`, decrements
///   `present_in_flight`, and notifies `DONE_CV`.
pub(crate) struct PresentInFlightGuard {
    queue_raw: usize,
    armed: bool,
}

impl PresentInFlightGuard {
    #[inline]
    fn noop() -> Self {
        Self { queue_raw: 0, armed: false }
    }

    /// If `queue` is currently held, atomically enqueue `DeferredOp::Present { sc, token, .. }`
    /// (carrying along any tokens already attached to `running_present_tokens`) in strict FIFO
    /// order and disarm this guard under the same `STATE` lock.
    ///
    /// Caller must hold `queue`'s `queue_submit` lease (shared with the preceding copy/signal).
    /// Returns `true` when deferred (so `Drop` becomes a no-op and `ucl-defer-flush` owns
    /// `sc.Present` + flipping every token); returns `false` when `queue` is not held (so the
    /// caller executes immediate `sc.Present` and drops this guard strictly afterward).
    pub(crate) fn enqueue_deferred_present_if_held(
        &mut self,
        queue: &ID3D12CommandQueue,
        sc: &IDXGISwapChain3,
        token: u64,
    ) -> bool {
        if !enabled() || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
            return false;
        }
        let q_raw = queue.as_raw() as usize;
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if !s.queues.contains_key(&q_raw) {
            return false;
        }
        let handed_off = if self.armed && self.queue_raw == q_raw {
            s.running_present_tokens.remove(&q_raw).unwrap_or_default()
        } else {
            Vec::new()
        };
        let backlog = s.queues.get_mut(&q_raw).unwrap();
        backlog.push_op(DeferredOp::Present {
            sc: SendSwapChain(sc.clone()),
            token,
            extra_tokens: handed_off,
        });
        backlog.queued_presents += 1;
        DEFERRED_OPS.fetch_add(1, Ordering::Relaxed);
        if self.armed && self.queue_raw == q_raw {
            self.armed = false;
            decrement_present_count_locked(&mut s, q_raw, false);
            DONE_CV.notify_all();
        }
        true
    }
}

impl Drop for PresentInFlightGuard {
    fn drop(&mut self) {
        if !self.armed || self.queue_raw == 0 {
            return;
        }
        self.armed = false;
        finish_in_flight_present(self.queue_raw, false);
    }
}

fn decrement_present_count_locked(s: &mut DeferredState, q_raw: usize, is_deferred_running: bool) {
    let map = if is_deferred_running {
        &mut s.running_presents
    } else {
        &mut s.present_in_flight
    };
    if let Some(count) = map.get_mut(&q_raw) {
        *count = count.saturating_sub(1);
        if *count == 0 {
            map.remove(&q_raw);
        }
    }
}

/// Complete an active deferred (`running_presents`) or immediate (`present_in_flight`) present on
/// `q_raw`: when this is the last active present on `q_raw`, drain `running_present_tokens` and
/// invoke `frame::mark_flipped` strictly OUTSIDE `STATE` BEFORE decrementing the count and
/// notifying `DONE_CV`, so neither `frame::STATE` nor any `DONE_CV` waiter observes unflipped
/// attached tokens.
fn finish_in_flight_present(q_raw: usize, is_deferred_running: bool) {
    loop {
        let late_tokens: Option<Vec<u64>> = {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let (cur, other) = if is_deferred_running {
                (
                    s.running_presents.get(&q_raw).copied().unwrap_or(0),
                    s.present_in_flight.get(&q_raw).copied().unwrap_or(0),
                )
            } else {
                (
                    s.present_in_flight.get(&q_raw).copied().unwrap_or(0),
                    s.running_presents.get(&q_raw).copied().unwrap_or(0),
                )
            };
            if cur <= 1 && other == 0 {
                if let Some(tokens) = s.running_present_tokens.remove(&q_raw) {
                    if !tokens.is_empty() {
                        Some(tokens)
                    } else {
                        decrement_present_count_locked(&mut s, q_raw, is_deferred_running);
                        DONE_CV.notify_all();
                        None
                    }
                } else {
                    decrement_present_count_locked(&mut s, q_raw, is_deferred_running);
                    DONE_CV.notify_all();
                    None
                }
            } else {
                decrement_present_count_locked(&mut s, q_raw, is_deferred_running);
                DONE_CV.notify_all();
                None
            }
        };
        match late_tokens {
            Some(tokens) => mark_present_tokens_flipped(0, &tokens),
            None => return,
        }
    }
}

/// Atomically either begin a new present on `queue_raw` (returning a [`PresentInFlightGuard`]),
/// OR — if a `DeferredOp::Present` is already queued in `queue_raw`'s backlog, actively executing
/// in `running_presents`, or an immediate present already holds `present_in_flight` — attach
/// `token` under the **same** `STATE` lock acquisition and return `None`.
///
/// Checking and attaching under a single `STATE` lock eliminates the TOCTOU window where
/// `ucl-defer-flush` pops a queued `DeferredOp::Present` into `running_presents` between a
/// separate check and attach call. Returning `None` guarantees `deferred_queue` owns `token` and
/// will call `frame::mark_flipped(token)` strictly AFTER `sc.Present` returns (or on cancel).
pub(crate) fn try_begin_present_or_attach_token(
    queue_raw: usize,
    token: u64,
) -> Option<PresentInFlightGuard> {
    if !enabled() || queue_raw == 0 {
        return Some(PresentInFlightGuard::noop());
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Queued `DeferredOp::Present` in this queue's backlog: attach to the latest queued one.
    if let Some(backlog) = s.queues.get_mut(&queue_raw) {
        for op in backlog.ops.iter_mut().rev() {
            if let DeferredOp::Present { extra_tokens, .. } = op {
                if token != 0 {
                    extra_tokens.push(token);
                }
                PRESENT_DROPS.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    }
    // 2. Actively executing deferred `Present` (`running_presents`) or immediate `Present`
    //    (`present_in_flight`): attach onto `running_present_tokens` so it flips strictly after
    //    that active `sc.Present` completes (or moves into a newly queued `DeferredOp::Present`).
    if s.running_presents.get(&queue_raw).copied().unwrap_or(0) > 0
        || s.present_in_flight.get(&queue_raw).copied().unwrap_or(0) > 0
    {
        if token != 0 {
            s.running_present_tokens.entry(queue_raw).or_default().push(token);
        }
        PRESENT_DROPS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // 3. No queued or active present on `queue_raw`: arm `present_in_flight` and return guard.
    *s.present_in_flight.entry(queue_raw).or_insert(0) += 1;
    Some(PresentInFlightGuard { queue_raw, armed: true })
}

/// Legacy test helper: wait for any actively executing `Present` on `queue_raw`, then check
/// whether a queued `Present` still sits behind an unsatisfied wait.
#[cfg(test)]
pub(crate) fn try_begin_present(queue_raw: usize) -> bool {
    if !enabled() || queue_raw == 0 {
        return true;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if s.running_presents.get(&queue_raw).copied().unwrap_or(0) > 0
            || s.present_in_flight.get(&queue_raw).copied().unwrap_or(0) > 0
        {
            s = DONE_CV.wait(s).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let allowed = s.queues.get(&queue_raw).is_none_or(|b| b.queued_presents == 0);
        if !allowed {
            PRESENT_DROPS.fetch_add(1, Ordering::Relaxed);
        }
        return allowed;
    }
}

/// Non-blocking check for `ucl-window`'s `WM_TIMER` overlay refresh: returns `true` iff
/// `queue_raw` is not held and has no actively executing deferred or immediate `Present`.
/// Never blocks on `DONE_CV` (preventing a `ucl-window` <-> `ucl-defer-flush` deadlock when DXGI
/// `Present` sends synchronous messages to `hwnd`), and does not increment `PRESENT_DROPS`.
pub(crate) fn try_begin_present_nonblocking(queue_raw: usize) -> bool {
    if !enabled() || queue_raw == 0 {
        return true;
    }
    let Ok(s) = STATE.try_lock() else {
        return false;
    };
    s.running_presents.get(&queue_raw).copied().unwrap_or(0) == 0
        && s.present_in_flight.get(&queue_raw).copied().unwrap_or(0) == 0
        && !s.queues.contains_key(&queue_raw)
}

fn mark_present_tokens_flipped(token: u64, extra_tokens: &[u64]) {
    if token != 0 {
        super::frame::mark_flipped(token);
    }
    for &t in extra_tokens {
        if t != 0 {
            super::frame::mark_flipped(t);
        }
    }
}

/// Cancel any still-queued `DeferredOp::Present` entries on `queue_raw` and wait for any running
/// or in-flight one to finish, releasing all `IDXGISwapChain3` clones before swap-chain
/// replacement/destruction and ensuring no attached frame tokens are stranded.
pub(crate) fn cancel_queued_presents_and_wait(queue_raw: usize) {
    if !enabled() || queue_raw == 0 {
        return;
    }
    let (dropped_sc, cancelled_tokens): (Vec<SendSwapChain>, Vec<(u64, Vec<u64>)>) = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out_sc = Vec::new();
        let mut out_tokens = Vec::new();
        if let Some(b) = s.queues.get_mut(&queue_raw) {
            let mut kept = VecDeque::with_capacity(b.ops.len());
            while let Some(op) = b.ops.pop_front() {
                match op {
                    DeferredOp::Present { sc, token, extra_tokens } => {
                        out_sc.push(sc);
                        out_tokens.push((token, extra_tokens));
                    }
                    other => kept.push_back(other),
                }
            }
            b.ops = kept;
            b.queued_presents = 0;
        }
        (out_sc, out_tokens)
    };
    drop(dropped_sc);
    for (token, extra_tokens) in cancelled_tokens {
        mark_present_tokens_flipped(token, &extra_tokens);
    }
    let stranded_tokens = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        while s.running_presents.get(&queue_raw).copied().unwrap_or(0) > 0
            || s.present_in_flight.get(&queue_raw).copied().unwrap_or(0) > 0
        {
            s = DONE_CV.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.running_present_tokens.remove(&queue_raw).unwrap_or_default()
    };
    mark_present_tokens_flipped(0, &stranded_tokens);
}

/// Remove a fence from `gpu_submitted` (e.g. when a `Write64` cell discards its old fence).
pub(crate) fn forget_fence(fence_raw: usize) {
    if !enabled() || fence_raw == 0 {
        return;
    }
    let removed = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.gpu_submitted.remove(&fence_raw)
    };
    drop(removed);
}

/// Pure predicate deciding whether a `Wait(value)` may go to D3D12 immediately without deferral.
#[inline]
fn wait_is_satisfied(value: u64, submitted_max: u64, completed: u64) -> bool {
    value == 0 || submitted_max >= value || completed >= value
}

fn is_wait_satisfied_locked(state: &DeferredState, fence: &ID3D12Fence, value: u64) -> bool {
    if value == 0 {
        return true;
    }
    let ptr = fence.as_raw() as usize;
    let sub = state.gpu_submitted.get(&ptr).map_or(0, |e| e.max_val);
    if sub >= value {
        return true;
    }
    let done = unsafe { super::real::fence_completed(fence) };
    wait_is_satisfied(value, sub, done)
}

fn is_front_ready_locked(state: &DeferredState, backlog: &QueueBacklog) -> bool {
    match backlog.ops.front() {
        None => true,
        Some(DeferredOp::Wait { fence, value, .. }) => is_wait_satisfied_locked(state, &fence.0, *value),
        Some(DeferredOp::Execute { .. } | DeferredOp::Signal { .. } | DeferredOp::Present { .. }) => true,
    }
}

fn any_unflushed_queue_ready_locked(state: &DeferredState) -> bool {
    state
        .queues
        .iter()
        .any(|(&q_raw, b)| !state.is_queue_flush_held(q_raw) && !b.flushing && is_front_ready_locked(state, b))
}

fn push_op_locked(state: &mut DeferredState, queue: &ID3D12CommandQueue, op: DeferredOp) {
    let q_raw = queue.as_raw() as usize;
    let is_present = matches!(op, DeferredOp::Present { .. });
    let (held_since, wait_info) = match &op {
        DeferredOp::Wait { fence, value, first_armed_at, .. } => {
            (*first_armed_at, Some((fence.0.as_raw() as usize, *value)))
        }
        _ => (Instant::now(), None),
    };
    let backlog = state.queues.entry(q_raw).or_insert_with(|| QueueBacklog {
        queue: SendQueue(queue.clone()),
        flushing: false,
        ops: VecDeque::new(),
        queued_presents: 0,
        hold: LongHoldState::new(held_since, crate::log::uptime()),
        peak_ops: 0,
        last_wait_fence: 0,
        last_wait_value: 0,
    });
    if let Some((f_ptr, f_val)) = wait_info {
        if backlog.last_wait_fence == 0 {
            backlog.last_wait_fence = f_ptr;
            backlog.last_wait_value = f_val;
        }
    }
    if is_present {
        backlog.queued_presents += 1;
    }
    backlog.push_op(op);
    HELD_QUEUE_COUNT.store(state.queues.len(), Ordering::Release);
    DEFERRED_OPS.fetch_add(1, Ordering::Relaxed);
}

fn record_gpu_signal_locked(
    state: &mut DeferredState,
    fence: &ID3D12Fence,
    value: u64,
    dropped_fences: &mut Vec<SendFence>,
) -> bool {
    if value == 0 {
        return false;
    }
    let ptr = fence.as_raw() as usize;
    let completed = unsafe { super::real::fence_completed(fence) };
    if completed < value {
        match state.gpu_submitted.entry(ptr) {
            std::collections::hash_map::Entry::Occupied(mut o) => {
                if value > o.get().max_val {
                    o.get_mut().max_val = value;
                }
            }
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(SubmittedFence { fence: SendFence(fence.clone()), max_val: value });
            }
        }
    } else if state.gpu_submitted.get(&ptr).is_some_and(|old| old.max_val <= value) {
        if let Some(removed) = state.gpu_submitted.remove(&ptr) {
            dropped_fences.push(removed.fence);
        }
    }
    if state.gpu_submitted.len() >= 16 {
        prune_completed_fences_locked(state, dropped_fences);
    }
    let ready = any_unflushed_queue_ready_locked(state);
    if ready {
        GPU_SIGNAL_NOTIFIES.fetch_add(1, Ordering::Relaxed);
        FLUSH_CV.notify_one();
    }
    ready
}

fn prune_completed_fences_locked(state: &mut DeferredState, dropped_fences: &mut Vec<SendFence>) {
    let done_keys: Vec<usize> = state
        .gpu_submitted
        .iter()
        .filter_map(|(&k, e)| {
            let done = unsafe { super::real::fence_completed(&e.fence.0) };
            (done >= e.max_val).then_some(k)
        })
        .collect();
    for k in done_keys {
        if let Some(removed) = state.gpu_submitted.remove(&k) {
            dropped_fences.push(removed.fence);
        }
    }
}

/// Lazily spawn the dedicated condvar-driven `ucl-defer-flush` thread on the first deferred wait.
fn ensure_flusher_started() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        FLUSHER_STARTED.store(true, Ordering::Release);
        let _ = std::thread::Builder::new()
            .name("ucl-defer-flush".into())
            .spawn(flusher_main);
    });
}

fn flusher_main() {
    crate::hle::thread_priority::boost_xcl_frame_thread("ucl-defer-flush");
    loop {
        if SHUTDOWN.load(Ordering::Acquire) {
            return;
        }
        let next_queue: Option<(usize, SendQueue)> = {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if SHUTDOWN.load(Ordering::Acquire) {
                    return;
                }
                if let Some(q_raw) = s.queues.iter().find_map(|(&q_raw, b)| {
                    (!s.is_queue_flush_held(q_raw) && !b.flushing && is_front_ready_locked(&s, b)).then_some(q_raw)
                }) {
                    let b = s.queues.get_mut(&q_raw).unwrap();
                    b.flushing = true;
                    break Some((q_raw, SendQueue(b.queue.0.clone())));
                }
                s = FLUSH_CV.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        if let Some((q_raw, q_holder)) = next_queue {
            drain_single_queue(q_raw, &q_holder.0);
            drop_queue_later(q_holder);
        }
    }
}

/// Whether `queue` and `fence` belong to the same `ID3D12Device`. Cross-device waits are invalid
/// in D3D12 and must reach `native_wait` immediately so the driver returns its error instead of
/// deferring forever. Called strictly outside `STATE`.
unsafe fn same_device(queue: &ID3D12CommandQueue, fence: &ID3D12Fence) -> bool {
    let mut q_dev: Option<ID3D12Device> = None;
    let mut f_dev: Option<ID3D12Device> = None;
    if queue.GetDevice(&mut q_dev).is_err() || fence.GetDevice(&mut f_dev).is_err() {
        return false;
    }
    let (Some(q_dev), Some(f_dev)) = (q_dev, f_dev) else {
        return false;
    };
    if q_dev.as_raw() == f_dev.as_raw() {
        return true;
    }
    match (q_dev.cast::<IUnknown>(), f_dev.cast::<IUnknown>()) {
        (Ok(a), Ok(b)) => a.as_raw() == b.as_raw(),
        _ => false,
    }
}

/// Submit a GPU `ID3D12CommandQueue::Wait(fence, value)` through the deferral layer.
///
/// Caller must already hold `queue`'s `queue_submit` lease. When disabled, runs `native_wait`
/// directly with zero lock overhead. When enabled, atomically checks whether `queue` already has
/// deferred work or whether `(fence, value)` is unsatisfied; if so, enqueues `DeferredOp::Wait`
/// in strict FIFO order and returns `Ok(())`.
pub(crate) unsafe fn submit_wait(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    native_wait: impl FnOnce() -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    if !enabled() {
        return native_wait();
    }
    let q_raw = queue.as_raw() as usize;
    let needs_defer = {
        let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.queues.contains_key(&q_raw) || !is_wait_satisfied_locked(&s, fence, value)
    };
    if !needs_defer {
        return native_wait();
    }
    if !same_device(queue, fence) {
        return native_wait();
    }
    let deferred = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let already_held = s.queues.contains_key(&q_raw);
        if !already_held && is_wait_satisfied_locked(&s, fence, value) {
            false
        } else {
            let now = Instant::now();
            let completions = super::pso_async::compile_progress_snapshot();
            let op = DeferredOp::Wait {
                fence: SendFence(fence.clone()),
                value,
                armed_at: now,
                first_armed_at: now,
                last_progress_at: now,
                last_completions: completions,
                held_cap_dumped: false,
                stuck_logged: false,
            };
            push_op_locked(&mut s, queue, op);
            DEFERRED_WAITS.fetch_add(1, Ordering::Relaxed);
            true
        }
    };
    if deferred {
        ensure_flusher_started();
        super::list_x::wake_sync_watchdog_for_deferred();
        return Ok(());
    }
    native_wait()
}

/// Raw-pointer convenience wrapper around [`submit_wait`] for title `queue_dispatch` slot 15.
pub(crate) unsafe fn submit_wait_raw(
    queue_raw: *mut c_void,
    fence_raw: *mut c_void,
    value: u64,
    native_wait: impl FnOnce() -> i32,
) -> i32 {
    if !enabled() {
        return native_wait();
    }
    let (Some(q), Some(f)) = (ID3D12CommandQueue::from_raw_borrowed(&queue_raw), ID3D12Fence::from_raw_borrowed(&fence_raw)) else {
        return native_wait();
    };
    match submit_wait(q, f, value, || windows::core::HRESULT(native_wait()).ok()) {
        Ok(()) => 0,
        Err(e) => e.code().0,
    }
}

/// Submit an `ExecuteCommandLists` batch through the deferral layer.
///
/// Caller must already hold `queue_raw`'s `queue_submit` lease. When `queue_raw` has no deferred
/// backlog, calls `native_exec` directly. When `queue_raw` is held, clones strong `ID3D12CommandList`
/// refs and appends `DeferredOp::Execute` in exact FIFO order.
pub(crate) unsafe fn submit_execute_raw(
    queue_raw: *mut c_void,
    lists: &[*mut c_void],
    native_exec: impl FnOnce(),
) {
    if !enabled() || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 || lists.is_empty() {
        native_exec();
        return;
    }
    let q_raw = queue_raw as usize;
    let deferred = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if s.queues.contains_key(&q_raw) {
            let mut cloned = Vec::with_capacity(lists.len());
            let mut raw_ptrs = Vec::with_capacity(lists.len());
            for &p in lists {
                if let Some(cl) = ID3D12CommandList::from_raw_borrowed(&p) {
                    cloned.push(SendCommandList(cl.clone()));
                    raw_ptrs.push(p as usize);
                }
            }
            if !cloned.is_empty() {
                let backlog = s.queues.get_mut(&q_raw).unwrap();
                backlog.push_op(DeferredOp::Execute {
                    lists: cloned,
                    raw_ptrs: raw_ptrs.clone(),
                });
                for ptr in raw_ptrs {
                    *s.deferred_lists.entry(ptr).or_insert(0) += 1;
                }
                DEFERRED_LIST_COUNT.store(s.deferred_lists.len(), Ordering::Release);
                DEFERRED_OPS.fetch_add(1, Ordering::Relaxed);
            }
            true
        } else {
            false
        }
    };
    if !deferred {
        native_exec();
    }
}

/// Typed convenience wrapper around [`submit_execute_raw`] for `real::native_queue_execute`.
pub(crate) unsafe fn submit_execute(
    queue: &ID3D12CommandQueue,
    list: &ID3D12CommandList,
    native_exec: impl FnOnce(),
) {
    submit_execute_raw(queue.as_raw(), &[list.as_raw()], native_exec);
}

/// Submit a GPU `ID3D12CommandQueue::Signal(fence, value)` through the deferral layer.
///
/// Caller must already hold `queue`'s `queue_submit` lease. If `queue` is held, appends
/// `DeferredOp::Signal` in FIFO order without advancing `gpu_submitted` yet (so downstream waits
/// on `fence` also defer cleanly). If `queue` is not held, runs `native_sig` and records
/// `gpu_submitted`, notifying `ucl-defer-flush` immediately via `FLUSH_CV` (never running D3D12
/// work or COM drops inline under any caller subsystem lock).
pub(crate) unsafe fn submit_signal(
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    native_sig: impl FnOnce() -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    if !enabled() {
        return native_sig();
    }
    let q_raw = queue.as_raw() as usize;
    if HELD_QUEUE_COUNT.load(Ordering::Acquire) > 0 {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(backlog) = s.queues.get_mut(&q_raw) {
            backlog.push_op(DeferredOp::Signal {
                fence: SendFence(fence.clone()),
                value,
            });
            DEFERRED_OPS.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
    }
    let res = native_sig();
    if res.is_ok() {
        note_gpu_signal_submitted(fence, value);
    }
    res
}

/// Raw-pointer convenience wrapper around [`submit_signal`] for title `Signal` / `SignalX`.
pub(crate) unsafe fn submit_signal_raw(
    queue_raw: *mut c_void,
    fence_raw: *mut c_void,
    value: u64,
    native_sig: impl FnOnce() -> i32,
) -> i32 {
    if !enabled() {
        return native_sig();
    }
    let (Some(q), Some(f)) = (ID3D12CommandQueue::from_raw_borrowed(&queue_raw), ID3D12Fence::from_raw_borrowed(&fence_raw)) else {
        return native_sig();
    };
    match submit_signal(q, f, value, || windows::core::HRESULT(native_sig()).ok()) {
        Ok(()) => 0,
        Err(e) => e.code().0,
    }
}

/// Test-only direct enqueue helper (production callers use
/// [`PresentInFlightGuard::enqueue_deferred_present_if_held`] to atomically hand off
/// `present_in_flight` and any late-attached tokens).
#[cfg(test)]
pub(crate) fn enqueue_present_with_token_if_held(
    queue: &ID3D12CommandQueue,
    sc: &IDXGISwapChain3,
    token: u64,
) -> bool {
    if !enabled() || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let q_raw = queue.as_raw() as usize;
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(backlog) = s.queues.get_mut(&q_raw) {
        backlog.push_op(DeferredOp::Present {
            sc: SendSwapChain(sc.clone()),
            token,
            extra_tokens: Vec::new(),
        });
        backlog.queued_presents += 1;
        DEFERRED_OPS.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    }
}

/// Backwards-compatible wrapper for tests exercising `DeferredOp::Present` without a frame token.
#[cfg(test)]
pub(crate) fn enqueue_present_if_held(queue: &ID3D12CommandQueue, sc: &IDXGISwapChain3) -> bool {
    enqueue_present_with_token_if_held(queue, sc, 0)
}

/// Record that a native GPU `Signal(fence, value)` has returned `S_OK` from D3D12 and wake
/// `ucl-defer-flush` if any held queue became ready.
pub(crate) unsafe fn note_gpu_signal_submitted(fence: &ID3D12Fence, value: u64) {
    if !enabled() || value == 0 {
        return;
    }
    let mut dropped_fences = Vec::new();
    {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = record_gpu_signal_locked(&mut s, fence, value, &mut dropped_fences);
    }
    drop(dropped_fences);
}

/// Record that a CPU `ID3D12Fence::Signal(value)` (title call, cycle-break, non-monotonic rescue,
/// or watchdog release) has completed on `fence_raw` and immediately wake `ucl-defer-flush` if
/// any held queue became ready.
pub(crate) fn note_cpu_signal(fence_raw: usize, value: u64) {
    if !enabled() || fence_raw == 0 || value == 0 {
        return;
    }
    let mut dropped_fences = Vec::new();
    {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        s.flush_hold.retain(|&(_, f)| f != fence_raw);
        if s.gpu_submitted.get(&fence_raw).is_some_and(|old| old.max_val <= value) {
            if let Some(removed) = s.gpu_submitted.remove(&fence_raw) {
                dropped_fences.push(removed.fence);
            }
        }
        if any_unflushed_queue_ready_locked(&s) {
            CPU_SIGNAL_RELEASES.fetch_add(1, Ordering::Relaxed);
            FLUSH_CV.notify_one();
        }
    }
    drop(dropped_fences);
}

fn drain_single_queue(q_raw: usize, queue: &ID3D12CommandQueue) {
    struct QueueFlushGuard {
        q_raw: usize,
        armed: bool,
    }
    impl Drop for QueueFlushGuard {
        fn drop(&mut self) {
            if self.armed {
                let mut removed_queue: Option<SendQueue> = None;
                let mut long_hold: Option<LongHoldSnapshot> = None;
                {
                    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                    let is_empty = s.queues.get(&self.q_raw).is_some_and(|b| b.ops.is_empty());
                    if is_empty {
                        if let Some(mut removed) = s.queues.remove(&self.q_raw) {
                            let now = Instant::now();
                            record_hold_duration(now.saturating_duration_since(removed.hold.started_at));
                            long_hold = removed.take_release_long_hold(self.q_raw, now);
                            HELD_QUEUE_COUNT.store(s.queues.len(), Ordering::Release);
                            DONE_CV.notify_all();
                            removed_queue = Some(removed.queue);
                        }
                    } else {
                        if let Some(b) = s.queues.get_mut(&self.q_raw) {
                            b.flushing = false;
                        }
                        if s.queues.get(&self.q_raw).is_some_and(|b| is_front_ready_locked(&s, b)) {
                            FLUSH_CV.notify_one();
                        }
                    }
                }
                if let Some(snap) = long_hold {
                    emit_long_hold_log(&snap, None);
                }
                if let Some(q) = removed_queue {
                    drop_queue_later(q);
                }
            }
        }
    }
    let mut q_guard = QueueFlushGuard { q_raw, armed: true };

    loop {
        let mut removed_queue: Option<SendQueue> = None;
        let mut long_hold: Option<LongHoldSnapshot> = None;
        let op: Option<DeferredOp> = {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let action = match s.queues.get(&q_raw) {
                None => 0u8,
                Some(b) if b.ops.is_empty() => 1u8,
                Some(b) if is_front_ready_locked(&s, b) => 2u8,
                Some(_) => 3u8,
            };
            match action {
                0 => {
                    q_guard.armed = false;
                    return;
                }
                1 => {
                    if let Some(mut removed) = s.queues.remove(&q_raw) {
                        let now = Instant::now();
                        record_hold_duration(now.saturating_duration_since(removed.hold.started_at));
                        long_hold = removed.take_release_long_hold(q_raw, now);
                        removed_queue = Some(removed.queue);
                    }
                    HELD_QUEUE_COUNT.store(s.queues.len(), Ordering::Release);
                    DONE_CV.notify_all();
                    q_guard.armed = false;
                    None
                }
                2 => {
                    let b = s.queues.get_mut(&q_raw).unwrap();
                    let op = b.ops.pop_front().unwrap();
                    match &op {
                        DeferredOp::Wait { fence, value, .. } => {
                            b.last_wait_fence = fence.0.as_raw() as usize;
                            b.last_wait_value = *value;
                        }
                        DeferredOp::Present { .. } => {
                            b.queued_presents = b.queued_presents.saturating_sub(1);
                            *s.running_presents.entry(q_raw).or_insert(0) += 1;
                        }
                        _ => {}
                    }
                    Some(op)
                }
                _ => {
                    if let Some(b) = s.queues.get_mut(&q_raw) {
                        b.flushing = false;
                    }
                    q_guard.armed = false;
                    None
                }
            }
        };
        if let Some(snap) = long_hold {
            emit_long_hold_log(&snap, None);
        }
        if let Some(q) = removed_queue {
            drop_queue_later(q);
        }
        let Some(op) = op else {
            return;
        };
        execute_deferred_op(q_raw, queue, op);
    }
}

fn run_deferred_present<R>(f: impl FnOnce() -> R) -> R {
    let _in_driver = super::gpu_watchdog::in_driver(super::gpu_watchdog::Call::Present);
    // Run DXGI `Present` under `own_work` so internal `queue->ExecuteCommandLists` calls made by
    // `dxgi.dll` take the native fast-path instead of re-entering title submit / write-watch.
    super::title_textures::own_work(f)
}

fn execute_deferred_op(q_raw: usize, queue: &ID3D12CommandQueue, op: DeferredOp) {
    match op {
        DeferredOp::Wait { fence, value, first_armed_at, .. } => {
            record_hold_duration(first_armed_at.elapsed());
            let done = unsafe { super::real::fence_completed(&fence.0) };
            if done < value {
                if let Err(e) = unsafe { super::real::raw_native_queue_wait_unlocked(queue, &fence.0, value) } {
                    static ERR_COUNT: AtomicU64 = AtomicU64::new(0);
                    let n = ERR_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        crate::xlog_warn!(
                            "D3D12.X: deferred queue.Wait({:#x}, {value:#x}) failed ({e}; #{n})",
                            fence.0.as_raw() as usize
                        );
                    }
                }
            }
            RELEASED_WAITS.fetch_add(1, Ordering::Relaxed);
            FLUSHED_OPS.fetch_add(1, Ordering::Relaxed);
            drop(fence);
        }
        DeferredOp::Execute { lists, raw_ptrs } => {
            struct DeferredListsGuard {
                raw_ptrs: Vec<usize>,
            }
            impl Drop for DeferredListsGuard {
                fn drop(&mut self) {
                    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                    for &ptr in &self.raw_ptrs {
                        if let Some(count) = s.deferred_lists.get_mut(&ptr) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                s.deferred_lists.remove(&ptr);
                            }
                        }
                    }
                    DEFERRED_LIST_COUNT.store(s.deferred_lists.len(), Ordering::Release);
                    DONE_CV.notify_all();
                }
            }
            let _lists_guard = DeferredListsGuard { raw_ptrs };
            let raw: Vec<*mut c_void> = lists.iter().map(|l| l.0.as_raw()).collect();
            unsafe {
                let _in_driver = super::gpu_watchdog::in_driver(super::gpu_watchdog::Call::Execute);
                super::real::raw_native_queue_execute_unlocked(queue, &raw);
            }
            FLUSHED_OPS.fetch_add(1, Ordering::Relaxed);
            with_deferred_list_drop(|| drop(lists));
        }
        DeferredOp::Signal { fence, value } => {
            let res = unsafe { super::real::raw_native_queue_signal_unlocked(queue, &fence.0, value) };
            FLUSHED_OPS.fetch_add(1, Ordering::Relaxed);
            match res {
                Ok(()) => {
                    let mut dropped_fences = Vec::new();
                    {
                        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = record_gpu_signal_locked(&mut s, &fence.0, value, &mut dropped_fences);
                    }
                    drop(dropped_fences);
                }
                Err(e) => {
                    static ERR_COUNT: AtomicU64 = AtomicU64::new(0);
                    let n = ERR_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 4 || n.is_power_of_two() {
                        crate::xlog_warn!(
                            "D3D12.X: deferred queue.Signal({:#x}, {value:#x}) failed ({e}; #{n})",
                            fence.0.as_raw() as usize
                        );
                    }
                }
            }
            drop(fence);
        }
        DeferredOp::Present { sc, token, extra_tokens } => {
            struct RunningPresentGuard {
                q_raw: usize,
                token: u64,
                extra_tokens: Vec<u64>,
            }
            impl Drop for RunningPresentGuard {
                fn drop(&mut self) {
                    // Mark primary + queued-extra tokens flipped strictly AFTER `sc.Present`
                    // returned, then drain and flip every token atomically attached to
                    // `running_present_tokens` while `sc.Present` was in flight before
                    // decrementing `running_presents` and notifying `DONE_CV`.
                    mark_present_tokens_flipped(self.token, &self.extra_tokens);
                    finish_in_flight_present(self.q_raw, true);
                }
            }
            let _present_guard = RunningPresentGuard { q_raw, token, extra_tokens };
            // Re-bind `sc` after `_present_guard` so even on unwind `sc` drops BEFORE
            // `RunningPresentGuard` notifies `DONE_CV` (swap-chain resize/replacement observes
            // the dropped COM ref immediately).
            let sc = sc;
            let allow_tearing = unsafe { super::present::swapchain_allows_tearing(&sc.0) };
            let res = unsafe {
                run_deferred_present(|| super::present::present_swapchain(&sc.0, allow_tearing))
            };
            if let Err(e) = res {
                static ERR_COUNT: AtomicU64 = AtomicU64::new(0);
                let n = ERR_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    crate::xlog_warn!("D3D12.X: deferred present failed ({e}; #{n})");
                }
            }
            FLUSHED_OPS.fetch_add(1, Ordering::Relaxed);
            drop(sc);
        }
    }
}

/// Diagnostic edges for `ucl-sync-watch` / `edges_of` / `log_sync_state`.
/// Snapshots raw data under `STATE.try_lock()` and resolves `queue_id` strictly outside `STATE`.
pub(crate) fn held_edges(queue_id: impl Fn(usize) -> usize) -> Vec<String> {
    if !enabled() || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    enum FrontSnap {
        Wait { ptr: usize, value: u64, done: u64, sub: u64, age_ms: u128 },
        Execute(usize),
        Signal(usize, u64),
        Present,
        Empty,
    }
    let snaps: Vec<(usize, usize, bool, FrontSnap)> = {
        let Ok(s) = STATE.try_lock() else {
            return vec!["(deferred queues locked)".into()];
        };
        s.queues
            .iter()
            .map(|(&q_raw, b)| {
                let front = match b.ops.front() {
                    Some(DeferredOp::Wait { fence, value, first_armed_at, .. }) => {
                        let ptr = fence.0.as_raw() as usize;
                        let sub = s.gpu_submitted.get(&ptr).map_or(0, |e| e.max_val);
                        let done = unsafe { super::real::fence_completed(&fence.0) };
                        FrontSnap::Wait { ptr, value: *value, done, sub, age_ms: first_armed_at.elapsed().as_millis() }
                    }
                    Some(DeferredOp::Execute { lists, .. }) => FrontSnap::Execute(lists.len()),
                    Some(DeferredOp::Signal { fence, value }) => FrontSnap::Signal(fence.0.as_raw() as usize, *value),
                    Some(DeferredOp::Present { .. }) => FrontSnap::Present,
                    None => FrontSnap::Empty,
                };
                (q_raw, b.ops.len(), b.flushing, front)
            })
            .collect()
    };
    let mut rows = Vec::with_capacity(snaps.len());
    for (q_raw, ops_len, flushing, front) in snaps {
        let qid = queue_id(q_raw);
        let front_s = match front {
            FrontSnap::Wait { ptr, value, done, sub, age_ms } => {
                format!("front Wait fence {ptr:#x} >= {value:#x} (done {done:#x}, gpu_sub {sub:#x}, {age_ms} ms)")
            }
            FrontSnap::Execute(n) => format!("front Execute ({n} lists)"),
            FrontSnap::Signal(ptr, v) => format!("front Signal {ptr:#x} = {v:#x}"),
            FrontSnap::Present => "front Present".into(),
            FrontSnap::Empty => "draining".into(),
        };
        rows.push(format!(
            "q{qid} deferred ({ops_len} ops{}, {front_s})",
            if flushing { ", flushing" } else { "" }
        ));
    }
    rows.sort();
    rows
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeferredWaitStep {
    dump_held_cap: bool,
    stuck: bool,
}

#[allow(clippy::too_many_arguments)]
fn deferred_wait_watchdog_step(
    armed_at: &mut Instant,
    first_armed_at: Instant,
    last_progress_at: &mut Instant,
    last_completions: &mut u64,
    held_cap_dumped: &mut bool,
    stuck_logged: &mut bool,
    held: bool,
    now: Instant,
    timeout: Duration,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
) -> DeferredWaitStep {
    let mut dump_held_cap = false;
    if held {
        if completions > *last_completions {
            *last_completions = completions;
            *last_progress_at = now;
        }
        if now.saturating_duration_since(*last_progress_at) < held_cap
            && now.saturating_duration_since(first_armed_at) < held_ceiling
        {
            *armed_at = now;
            return DeferredWaitStep { dump_held_cap: false, stuck: false };
        } else if !*held_cap_dumped {
            *held_cap_dumped = true;
            dump_held_cap = true;
        }
    }
    let stuck = if !*stuck_logged && now.saturating_duration_since(*armed_at) >= timeout {
        *stuck_logged = true;
        true
    } else {
        false
    };
    DeferredWaitStep { dump_held_cap, stuck }
}

/// Called periodically by `ucl-sync-watch` to wake `ucl-defer-flush` for any held queue whose
/// front became ready (including externally completed fences, `gpu_submitted` watermarks, or
/// non-`Wait`/empty fronts), to emit a one-time diagnostic once any hold passes
/// [`LONG_HOLD_LOG_THRESHOLD`] (even when `title_held` is true), and to report held queues stuck
/// past `timeout` (respecting `title_held` while compile completions keep advancing within
/// `held_cap`, up to `held_ceiling`). Resolves `queue_id` and logs strictly outside `STATE`.
pub(crate) fn poll_watchdog(
    timeout: Duration,
    held: bool,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
    queue_id: impl Fn(usize) -> usize,
    edges_summary: impl FnOnce() -> String,
) {
    poll_watchdog_at(
        Instant::now(),
        timeout,
        held,
        held_cap,
        held_ceiling,
        completions,
        queue_id,
        edges_summary,
    );
}

#[allow(clippy::too_many_arguments)]
fn poll_watchdog_at(
    now: Instant,
    timeout: Duration,
    held: bool,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
    queue_id: impl Fn(usize) -> usize,
    edges_summary: impl FnOnce() -> String,
) {
    if !enabled() || HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    type WaitSnap = (usize, u128, usize, usize, u64, u64);
    let (long_holds, held_cap_snaps, stuck_snaps): (Vec<LongHoldSnapshot>, Vec<WaitSnap>, Vec<WaitSnap>) = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let ready_keys: Vec<usize> = s
            .queues
            .iter()
            .filter_map(|(&q_raw, b)| {
                (!s.is_queue_flush_held(q_raw) && !b.flushing && is_front_ready_locked(&s, b)).then_some(q_raw)
            })
            .collect();
        if !ready_keys.is_empty() {
            FLUSH_CV.notify_one();
        }
        let mut long_holds = Vec::new();
        let mut held_cap_snaps = Vec::new();
        let mut stuck = Vec::new();
        let DeferredState { ref mut queues, ref gpu_submitted, .. } = *s;
        for (&q_raw, b) in queues.iter_mut() {
            if let Some(elapsed) = b.hold.check_trigger(now, LONG_HOLD_LOG_THRESHOLD) {
                let (wait_fence, wait_value, done, gpu_sub) = match b.ops.front() {
                    Some(DeferredOp::Wait { fence, value, .. }) => {
                        let ptr = fence.0.as_raw() as usize;
                        let done = unsafe { super::real::fence_completed(&fence.0) };
                        let sub = gpu_submitted.get(&ptr).map_or(0, |e| e.max_val);
                        (ptr, *value, Some(done), sub)
                    }
                    _ => (b.last_wait_fence, b.last_wait_value, None, 0),
                };
                long_holds.push(LongHoldSnapshot {
                    q_raw,
                    started_uptime_s: b.hold.started_uptime_s,
                    elapsed_ms: elapsed.as_millis(),
                    ops_len: b.ops.len(),
                    wait_fence,
                    wait_value,
                    done,
                    gpu_sub,
                    title_held: Some(held),
                    flushing: b.flushing,
                });
            }
            if b.flushing || ready_keys.contains(&q_raw) {
                continue;
            }
            let ops_len = b.ops.len();
            if let Some(DeferredOp::Wait {
                fence,
                value,
                armed_at,
                first_armed_at,
                last_progress_at,
                last_completions,
                held_cap_dumped,
                stuck_logged,
            }) = b.ops.front_mut()
            {
                let step = deferred_wait_watchdog_step(
                    armed_at,
                    *first_armed_at,
                    last_progress_at,
                    last_completions,
                    held_cap_dumped,
                    stuck_logged,
                    held,
                    now,
                    timeout,
                    held_cap,
                    held_ceiling,
                    completions,
                );
                if step.dump_held_cap || step.stuck {
                    let ptr = fence.0.as_raw() as usize;
                    let done = unsafe { super::real::fence_completed(&fence.0) };
                    let snap = (
                        q_raw,
                        now.saturating_duration_since(*first_armed_at).as_millis(),
                        ops_len,
                        ptr,
                        *value,
                        done,
                    );
                    if step.dump_held_cap {
                        held_cap_snaps.push(snap);
                    }
                    if step.stuck {
                        stuck.push(snap);
                    }
                }
            }
        }
        (long_holds, held_cap_snaps, stuck)
    };
    for snap in long_holds {
        let qid = queue_id(snap.q_raw);
        emit_long_hold_log(&snap, Some(qid));
    }
    if !held_cap_snaps.is_empty() || !stuck_snaps.is_empty() {
        let edges = edges_summary();
        let compiles = super::pso_async::watchdog_compile_summary();
        for (q_raw, age_ms, ops_len, ptr, value, done) in held_cap_snaps {
            crate::xlog_warn!(
                "D3D12.X: deferred GPU queue wait held past {} ms no-progress cap / {} ms ceiling (stopping armed_at reset): q{} held {age_ms} ms ({ops_len} ops) waiting on fence {ptr:#x} >= {value:#x} (done {done:#x}); wait edges: {edges}; compiles: {compiles}",
                held_cap.as_millis(),
                held_ceiling.as_millis(),
                queue_id(q_raw),
            );
        }
        for (q_raw, age_ms, ops_len, ptr, value, done) in stuck_snaps {
            crate::xlog_warn!(
                "D3D12.X: deferred GPU queue wait stuck past {} ms: q{} held {age_ms} ms ({ops_len} ops) waiting on fence {ptr:#x} >= {value:#x} (done {done:#x}); wait edges: {edges}; compiles: {compiles}",
                timeout.as_millis(),
                queue_id(q_raw),
            );
        }
    }
}

/// Snapshot of monotonic telemetry counters for 2 s status-line delta reporting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TelemetrySnapshot {
    deferred_waits: u64,
    released_waits: u64,
    deferred_ops: u64,
    flushed_ops: u64,
    gpu_notifies: u64,
    cpu_releases: u64,
    present_drops: u64,
    raw_list_waits: u64,
    raw_list_wait_timeouts: u64,
}

impl TelemetrySnapshot {
    const ZERO: Self = Self {
        deferred_waits: 0,
        released_waits: 0,
        deferred_ops: 0,
        flushed_ops: 0,
        gpu_notifies: 0,
        cpu_releases: 0,
        present_drops: 0,
        raw_list_waits: 0,
        raw_list_wait_timeouts: 0,
    };

    fn load() -> Self {
        Self {
            deferred_waits: DEFERRED_WAITS.load(Ordering::Relaxed),
            released_waits: RELEASED_WAITS.load(Ordering::Relaxed),
            deferred_ops: DEFERRED_OPS.load(Ordering::Relaxed),
            flushed_ops: FLUSHED_OPS.load(Ordering::Relaxed),
            gpu_notifies: GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed),
            cpu_releases: CPU_SIGNAL_RELEASES.load(Ordering::Relaxed),
            present_drops: PRESENT_DROPS.load(Ordering::Relaxed),
            raw_list_waits: RAW_LIST_WAITS.load(Ordering::Relaxed),
            raw_list_wait_timeouts: RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed),
        }
    }
}

/// Per-window delta tracker for the 2 s status line.
struct StatusTracker {
    prev: TelemetrySnapshot,
    peak_hold_overall: Duration,
}

impl StatusTracker {
    const fn new() -> Self {
        Self {
            prev: TelemetrySnapshot::ZERO,
            peak_hold_overall: Duration::ZERO,
        }
    }

    fn sample(
        &mut self,
        cur: TelemetrySnapshot,
        held_now: usize,
        active_oldest_hold: Duration,
        window_completed_peak_hold: Duration,
    ) -> Option<String> {
        let d_waits = cur.deferred_waits.saturating_sub(self.prev.deferred_waits);
        let d_released = cur.released_waits.saturating_sub(self.prev.released_waits);
        let d_ops = cur.deferred_ops.saturating_sub(self.prev.deferred_ops);
        let d_flushed = cur.flushed_ops.saturating_sub(self.prev.flushed_ops);
        let d_gpu_notifies = cur.gpu_notifies.saturating_sub(self.prev.gpu_notifies);
        let d_cpu_releases = cur.cpu_releases.saturating_sub(self.prev.cpu_releases);
        let d_present_drops = cur.present_drops.saturating_sub(self.prev.present_drops);
        let d_raw_waits = cur.raw_list_waits.saturating_sub(self.prev.raw_list_waits);
        let d_raw_timeouts = cur.raw_list_wait_timeouts.saturating_sub(self.prev.raw_list_wait_timeouts);

        let window_peak_hold = window_completed_peak_hold.max(active_oldest_hold);
        if window_peak_hold > self.peak_hold_overall {
            self.peak_hold_overall = window_peak_hold;
        }
        self.prev = cur;

        let has_activity = held_now > 0
            || d_waits > 0
            || d_released > 0
            || d_ops > 0
            || d_flushed > 0
            || d_gpu_notifies > 0
            || d_cpu_releases > 0
            || d_present_drops > 0
            || d_raw_waits > 0
            || d_raw_timeouts > 0
            || !window_peak_hold.is_zero();
        if !has_activity {
            return None;
        }

        Some(format!(
            "D3D12.X: deferred-queue (2 s): waits +{d_waits} ({}) held / +{d_released} ({}) released, ops +{d_ops} ({}) deferred / +{d_flushed} ({}) flushed, wakes +{d_gpu_notifies} ({}) gpu / +{d_cpu_releases} ({}) cpu; held now {held_now} (oldest {} ms, peak {} ms window / {} ms max); presents dropped +{d_present_drops} ({}); raw list waits +{d_raw_waits} ({}) (+{d_raw_timeouts} ({}) timeout)",
            cur.deferred_waits,
            cur.released_waits,
            cur.deferred_ops,
            cur.flushed_ops,
            cur.gpu_notifies,
            cur.cpu_releases,
            active_oldest_hold.as_millis(),
            window_peak_hold.as_millis(),
            self.peak_hold_overall.as_millis(),
            cur.present_drops,
            cur.raw_list_waits,
            cur.raw_list_wait_timeouts,
        ))
    }
}

/// Strict leaf lock for 2 s status-line delta rollover (never nested with `STATE` or any
/// subsystem lock).
static STATUS_TRACKER: Mutex<StatusTracker> = Mutex::new(StatusTracker::new());

fn live_held_state(now: Instant) -> (usize, Duration) {
    if HELD_QUEUE_COUNT.load(Ordering::Acquire) == 0 {
        return (0, Duration::ZERO);
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let held_now = s.queues.len();
    let oldest = s
        .queues
        .values()
        .map(|b| now.saturating_duration_since(b.hold.started_at))
        .max()
        .unwrap_or(Duration::ZERO);
    (held_now, oldest)
}

/// 2-second status line reporting deferred-queue deltas, cumulative totals, live held-queue count
/// and longest hold duration, dropped Presents (`try_begin_present == false`), and raw-path
/// `wait_list_executed` waits/timeouts.
///
/// Returns `None` when `UCL_DEFER_UNSATISFIED_WAITS=0` or when no queues are held and no activity
/// occurred during this window. Never acquires `PRESENTER`, `vram::PAGES`, `sparse::STATE`, or
/// any non-leaf lock.
pub(crate) fn status_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let now = Instant::now();
    let (held_now, active_oldest_hold) = live_held_state(now);
    let active_oldest_us = active_oldest_hold.as_micros().min(u64::MAX as u128) as u64;
    if active_oldest_us > 0 {
        OVERALL_PEAK_HOLD_US.fetch_max(active_oldest_us, Ordering::Relaxed);
    }
    // Keep window peak reset and counter snapshot strictly serialized under the leaf
    // `STATUS_TRACKER` lock (after `live_held_state` has already released `STATE`).
    let mut tracker = STATUS_TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    let window_completed_peak_us = WINDOW_PEAK_HOLD_US.swap(0, Ordering::AcqRel);
    let snap = TelemetrySnapshot::load();
    tracker.sample(
        snap,
        held_now,
        active_oldest_hold,
        Duration::from_micros(window_completed_peak_us),
    )
}

/// Diagnostic summary counters for status/sync logs.
pub(crate) fn stats_summary() -> String {
    if !enabled() {
        return "off".into();
    }
    format!(
        "held_queues={}, deferred_waits={}, released_waits={}, deferred_ops={}, flushed_ops={}, gpu_notifies={}, cpu_releases={}, peak_hold_ms={}, present_drops={}, raw_list_waits={}, raw_list_timeouts={}",
        HELD_QUEUE_COUNT.load(Ordering::Relaxed),
        DEFERRED_WAITS.load(Ordering::Relaxed),
        RELEASED_WAITS.load(Ordering::Relaxed),
        DEFERRED_OPS.load(Ordering::Relaxed),
        FLUSHED_OPS.load(Ordering::Relaxed),
        GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed),
        CPU_SIGNAL_RELEASES.load(Ordering::Relaxed),
        OVERALL_PEAK_HOLD_US.load(Ordering::Relaxed) / 1000,
        PRESENT_DROPS.load(Ordering::Relaxed),
        RAW_LIST_WAITS.load(Ordering::Relaxed),
        RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
pub(crate) mod test_hooks {
    use super::*;

    /// Scoped per-thread override (`enable` / `disable`) so `deferred_queue` tests never mutate
    /// deferral state on unrelated parallel test threads. Spawned helper threads inside a test
    /// that call `deferred_queue` entry points take their own `ThreadEnableGuard::enable()`;
    /// `ucl-defer-flush` drains any queued backlog without consulting `enabled()`.
    pub(crate) struct ThreadEnableGuard(Option<bool>);

    impl ThreadEnableGuard {
        pub(crate) fn enable() -> Self {
            let prev = TEST_THREAD_OVERRIDE.with(|c| c.replace(Some(true)));
            Self(prev)
        }

        pub(crate) fn disable() -> Self {
            let prev = TEST_THREAD_OVERRIDE.with(|c| c.replace(Some(false)));
            Self(prev)
        }
    }

    impl Drop for ThreadEnableGuard {
        fn drop(&mut self) {
            TEST_THREAD_OVERRIDE.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn queued_op_count(queue_raw: usize) -> usize {
        let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.queues.get(&queue_raw).map_or(0, |b| b.ops.len())
    }

    pub(crate) fn has_queued_present(queue_raw: usize) -> bool {
        let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.queues.get(&queue_raw).is_some_and(|b| b.queued_presents > 0)
    }

    pub(crate) fn set_queued_presents(queue_raw: usize, count: usize) {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = s.queues.get_mut(&queue_raw) {
            b.queued_presents = count;
        }
    }

    /// Scoped RAII guard inserting a synthetic raw list address into `STATE.deferred_lists`
    /// so unit tests can exercise `wait_list_executed` wait/timeout telemetry without GPU work.
    pub(crate) struct DeferredListGuard {
        list_raw: usize,
        armed: bool,
    }

    impl DeferredListGuard {
        pub(crate) fn insert(list_raw: usize) -> Self {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            *s.deferred_lists.entry(list_raw).or_insert(0) += 1;
            DEFERRED_LIST_COUNT.store(s.deferred_lists.len(), Ordering::Release);
            Self { list_raw, armed: true }
        }

        pub(crate) fn release(mut self) {
            self.clear();
        }

        fn clear(&mut self) {
            if !self.armed {
                return;
            }
            self.armed = false;
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(count) = s.deferred_lists.get_mut(&self.list_raw) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    s.deferred_lists.remove(&self.list_raw);
                }
            }
            DEFERRED_LIST_COUNT.store(s.deferred_lists.len(), Ordering::Release);
            DONE_CV.notify_all();
        }
    }

    impl Drop for DeferredListGuard {
        fn drop(&mut self) {
            self.clear();
        }
    }

    pub(crate) fn prune_completed() {
        let mut dropped = Vec::new();
        {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            prune_completed_fences_locked(&mut s, &mut dropped);
        }
        drop(dropped);
    }

    /// Scoped test guard holding `queue_raw` back from `ucl-defer-flush`, `poll_watchdog`, and
    /// unrelated `record_gpu_signal_locked` wakes until `note_cpu_signal(fence_raw, _)` acquires
    /// `STATE` (or this guard drops on panic). Eliminates the unlocked window between
    /// `ID3D12Fence::Signal` and `note_cpu_signal` without notifying `FLUSH_CV` on the happy
    /// path, so `wait_queue_unheld` still proves `note_cpu_signal` directly woke the flusher.
    pub(crate) struct HoldFlushUntilCpuSignalGuard {
        queue_raw: usize,
        fence_raw: usize,
    }

    impl HoldFlushUntilCpuSignalGuard {
        pub(crate) fn arm(queue_raw: usize, fence_raw: usize) -> Self {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                s.queues.get(&queue_raw).is_some_and(|b| !b.flushing),
                "queue {queue_raw:#x} must be held and not yet flushing when arming CPU-signal hold"
            );
            s.flush_hold.push((queue_raw, fence_raw));
            Self { queue_raw, fence_raw }
        }
    }

    impl Drop for HoldFlushUntilCpuSignalGuard {
        fn drop(&mut self) {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let before = s.flush_hold.len();
            s.flush_hold.retain(|&entry| entry != (self.queue_raw, self.fence_raw));
            if s.flush_hold.len() != before && any_unflushed_queue_ready_locked(&s) {
                FLUSH_CV.notify_one();
            }
        }
    }

    pub(crate) fn forget_queue(queue_raw: usize) {
        let removed = {
            let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            s.flush_hold.retain(|&(q, _)| q != queue_raw);
            s.running_presents.remove(&queue_raw);
            s.present_in_flight.remove(&queue_raw);
            s.running_present_tokens.remove(&queue_raw);
            let r = s.queues.remove(&queue_raw);
            HELD_QUEUE_COUNT.store(s.queues.len(), Ordering::Release);
            DONE_CV.notify_all();
            r
        };
        if let Some(b) = removed {
            drop_queue_later(b.queue);
            with_deferred_list_drop(|| drop(b.ops));
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod present_fastpath_tests {
    #![cfg(feature = "t-d3d12x-misc")]
    use super::*;
    use crate::hle::d3d12x::title_textures;

    static PRESENT_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn flip_qpc_of(tok: u64) -> Option<i64> {
        let mut count = 1u32;
        let mut stats = [0u8; 0x28];
        let hr = unsafe {
            crate::hle::d3d12x::frame::frame_statistics_x(
                std::ptr::null_mut(),
                tok,
                0,
                &mut count,
                stats.as_mut_ptr(),
            )
        };
        if hr == 0 && count == 1 {
            Some(i64::from_le_bytes(stats[0x18..0x20].try_into().unwrap()))
        } else {
            None
        }
    }

    #[test]
    fn deferred_present_executes_under_title_textures_own_work() {
        assert!(!title_textures::is_own_work());
        let inside = run_deferred_present(title_textures::is_own_work);
        assert!(inside, "DeferredOp::Present must execute under title_textures::own_work");
        assert!(!title_textures::is_own_work());
    }

    #[test]
    fn try_begin_present_nonblocking_skips_running_present_without_blocking_or_counting_drop() {
        let _tl = PRESENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _en = test_hooks::ThreadEnableGuard::enable();
        let sentinel_q = 0xDEAD_BEEF_CAFE_0123usize;
        assert!(try_begin_present_nonblocking(sentinel_q));

        struct ClearRunning(usize);
        impl Drop for ClearRunning {
            fn drop(&mut self) {
                let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                s.running_presents.remove(&self.0);
                DONE_CV.notify_all();
            }
        }

        let drops_before = PRESENT_DROPS.load(Ordering::Relaxed);
        {
            STATE.lock().unwrap_or_else(|e| e.into_inner()).running_presents.insert(sentinel_q, 1);
            let _clear = ClearRunning(sentinel_q);
            // Must return false immediately without blocking on DONE_CV and without bumping PRESENT_DROPS.
            let t0 = Instant::now();
            assert!(!try_begin_present_nonblocking(sentinel_q));
            assert!(t0.elapsed() < Duration::from_millis(500));
            assert_eq!(PRESENT_DROPS.load(Ordering::Relaxed), drops_before);
        }
        assert!(try_begin_present_nonblocking(sentinel_q));
    }

    #[test]
    fn try_begin_present_or_attach_token_attaches_to_immediate_present_in_flight_until_drop() {
        let _tl = PRESENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _en = test_hooks::ThreadEnableGuard::enable();
        let sentinel_q = 0xDEAD_BEEF_CAFE_0456usize;
        const TOK_IMM_1: u64 = 0x0000_D3FE_0201;
        const TOK_IMM_2: u64 = 0x0000_D3FE_0202;

        // Zero queue returns a no-op guard.
        assert!(try_begin_present_or_attach_token(0, 1).is_some());

        let guard = try_begin_present_or_attach_token(sentinel_q, 0)
            .expect("idle queue must allow beginning immediate present");
        assert!(!try_begin_present_nonblocking(sentinel_q));

        // Concurrent callers racing an immediate present atomically attach onto
        // `running_present_tokens` and stay unflipped until `PresentInFlightGuard` drops.
        assert!(try_begin_present_or_attach_token(sentinel_q, TOK_IMM_1).is_none());
        assert!(try_begin_present_or_attach_token(sentinel_q, TOK_IMM_2).is_none());
        assert_eq!(flip_qpc_of(TOK_IMM_1), None);
        assert_eq!(flip_qpc_of(TOK_IMM_2), None);

        drop(guard);

        let q1 = flip_qpc_of(TOK_IMM_1).expect("TOK_IMM_1 flipped when immediate present dropped");
        let q2 = flip_qpc_of(TOK_IMM_2).expect("TOK_IMM_2 flipped when immediate present dropped");
        assert!(q1 <= q2);
        assert!(try_begin_present_nonblocking(sentinel_q));
    }

    #[test]
    fn try_begin_present_or_attach_token_attaches_when_present_already_popped_into_running_presents() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, IDXGIFactory4, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
            DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
        };

        let _tl = PRESENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _on = test_hooks::ThreadEnableGuard::enable();
        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_12_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };

        unsafe {
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            let title: Vec<u16> = "ucl-defer-pop-between-test\0".encode_utf16().collect();
            let hwnd_raw = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                64,
                64,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
            );
            if hwnd_raw.is_null() {
                return crate::gpu::recomp::runner::skip_test("headless session without HWND");
            }
            struct HwndGuard(windows_sys::Win32::Foundation::HWND);
            impl Drop for HwndGuard {
                fn drop(&mut self) {
                    unsafe {
                        let _ = DestroyWindow(self.0);
                    }
                }
            }
            let _hwnd_guard = HwndGuard(hwnd_raw);

            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                return crate::gpu::recomp::runner::skip_test("no DXGI factory");
            };
            let q0: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("q0");
            let q1: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("q1");
            let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");

            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 64,
                Height: 64,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let Ok(sc1) = factory.CreateSwapChainForHwnd(
                &q1,
                windows::Win32::Foundation::HWND(hwnd_raw),
                &desc,
                None,
                None,
            ) else {
                return crate::gpu::recomp::runner::skip_test("CreateSwapChainForHwnd unavailable");
            };
            let sc: IDXGISwapChain3 = sc1.cast().expect("IDXGISwapChain3");

            struct DrainOnDrop {
                dev: ID3D12Device,
                queues: Vec<ID3D12CommandQueue>,
            }
            impl Drop for DrainOnDrop {
                fn drop(&mut self) {
                    unsafe {
                        let Ok(f): windows::core::Result<ID3D12Fence> =
                            self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                        else {
                            return;
                        };
                        for (i, q) in self.queues.iter().enumerate() {
                            let target = i as u64 + 1;
                            if q.Signal(&f, target).is_ok() {
                                let deadline = Instant::now() + Duration::from_secs(2);
                                while f.GetCompletedValue() < target && Instant::now() < deadline {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                            }
                        }
                    }
                }
            }
            struct CleanOnDrop {
                fences: Vec<(ID3D12Fence, u64)>,
                queues: Vec<usize>,
            }
            impl Drop for CleanOnDrop {
                fn drop(&mut self) {
                    for (f, v) in &self.fences {
                        unsafe {
                            let _ = f.Signal(*v);
                        }
                        note_cpu_signal(f.as_raw() as usize, *v);
                    }
                    for &q in &self.queues {
                        let _ = wait_queue_unheld(q, Duration::from_secs(2));
                        test_hooks::forget_queue(q);
                        crate::hle::d3d12x::queue_submit::release(q, || 0);
                    }
                    test_hooks::prune_completed();
                }
            }
            let _drain = DrainOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
            let _clean = CleanOnDrop {
                fences: vec![(f_prod.clone(), 10)],
                queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
            };

            let q1_raw = q1.as_raw() as usize;
            const TOK_A: u64 = 101;
            const TOK_B: u64 = 102;
            const TOK_HANDOFF_A: u64 = 0x0000_D3FE_0301;
            const TOK_HANDOFF_B: u64 = 0x0000_D3FE_0302;

            // 1. Hold q1 behind unsatisfied f_prod >= 1 and enqueue present A (token = 101).
            crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait 1");
            let mut guard_a = try_begin_present_or_attach_token(q1_raw, TOK_A)
                .expect("queue has no queued or running present yet");
            assert!(
                guard_a.enqueue_deferred_present_if_held(&q1, &sc, TOK_A),
                "held queue must enqueue DeferredOp::Present A"
            );
            drop(guard_a);
            assert_eq!(flip_qpc_of(TOK_A), None);

            // 2. Force-pop present A out of q1's ops into running_presents (simulating the flush
            //    worker mid-sc.Present right between a check and an attach).
            let popped_present = {
                let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                let b = s.queues.get_mut(&q1_raw).expect("q1 held");
                let op = b.ops.pop_back().expect("queued DeferredOp::Present A");
                assert!(matches!(op, DeferredOp::Present { token: TOK_A, .. }));
                b.queued_presents = b.queued_presents.saturating_sub(1);
                assert_eq!(b.queued_presents, 0);
                *s.running_presents.entry(q1_raw).or_insert(0) += 1;
                op
            };

            // 3. Call try_begin_present_or_attach_token(q1, 102): must atomically attach to
            //    running_present_tokens and return None, with NEITHER 101 nor 102 flipped yet.
            let drops_before = PRESENT_DROPS.load(Ordering::Relaxed);
            assert!(
                try_begin_present_or_attach_token(q1_raw, TOK_B).is_none(),
                "must attach token 102 while present A is already popped into running_presents"
            );
            assert!(PRESENT_DROPS.load(Ordering::Relaxed) >= drops_before + 1);
            assert_eq!(flip_qpc_of(TOK_A), None);
            assert_eq!(flip_qpc_of(TOK_B), None);

            // 4. Complete present A: BOTH 101 and 102 must flip strictly AFTER sc.Present returns.
            execute_deferred_op(q1_raw, &q1, popped_present);
            let q_a = flip_qpc_of(TOK_A).expect("token 101 flipped after present A completed");
            let q_b = flip_qpc_of(TOK_B).expect("token 102 flipped after present A completed");
            assert!(q_a <= q_b);
            {
                let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
                assert_eq!(s.running_presents.get(&q1_raw).copied().unwrap_or(0), 0);
                assert!(s.running_present_tokens.get(&q1_raw).is_none_or(|v| v.is_empty()));
            }

            // 5. Verify PresentInFlightGuard -> DeferredOp::Present handoff preserves late-attached
            //    tokens without prematurely flipping them on guard drop.
            let mut guard_h = try_begin_present_or_attach_token(q1_raw, TOK_HANDOFF_A)
                .expect("queue clear after present A completed");
            assert!(try_begin_present_or_attach_token(q1_raw, TOK_HANDOFF_B).is_none());
            assert!(guard_h.enqueue_deferred_present_if_held(&q1, &sc, TOK_HANDOFF_A));
            drop(guard_h);
            assert_eq!(flip_qpc_of(TOK_HANDOFF_A), None);
            assert_eq!(flip_qpc_of(TOK_HANDOFF_B), None);

            crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal 1");
            assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
            let q_ha = flip_qpc_of(TOK_HANDOFF_A).expect("TOK_HANDOFF_A flipped after deferred flush");
            let q_hb = flip_qpc_of(TOK_HANDOFF_B).expect("TOK_HANDOFF_B flipped after deferred flush");
            assert!(q_ha <= q_hb);
        }
    }

    #[test]
    fn deferred_present_defers_primary_and_attached_tokens_until_after_execute() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Resource,
            D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK,
            D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, IDXGIFactory4, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
            DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
        };

        let _tl = PRESENT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _on = test_hooks::ThreadEnableGuard::enable();

        let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_12_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };

        unsafe {
            let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
            let title: Vec<u16> = "ucl-defer-token-test\0".encode_utf16().collect();
            let hwnd_raw = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                64,
                64,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
            );
            if hwnd_raw.is_null() {
                return crate::gpu::recomp::runner::skip_test("headless session without HWND");
            }
            struct HwndGuard(windows_sys::Win32::Foundation::HWND);
            impl Drop for HwndGuard {
                fn drop(&mut self) {
                    unsafe {
                        let _ = DestroyWindow(self.0);
                    }
                }
            }
            let _hwnd_guard = HwndGuard(hwnd_raw);

            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                return crate::gpu::recomp::runner::skip_test("no DXGI factory");
            };
            let q0: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("q0");
            let q1: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("q1");
            let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
            let f_copy: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_copy");
            let f_after: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_after");

            let make_buf = |ty, state| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .expect("buffer");
                r.unwrap()
            };
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            const MAGIC: u64 = 0x51AB_CDEF_1234_5678;
            {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                upload
                    .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr))
                    .expect("map upload");
                *(ptr as *mut u64) = MAGIC;
                upload.Unmap(0, None);
            }
            let _alloc: ID3D12CommandAllocator =
                dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
            let _list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &_alloc, None)
                .expect("list");
            _list.CopyBufferRegion(&readback, 0, &upload, 0, 8);
            _list.Close().expect("close");
            let cl: ID3D12CommandList = _list.cast().expect("cast");

            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 64,
                Height: 64,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let Ok(sc1) = factory.CreateSwapChainForHwnd(
                &q1,
                windows::Win32::Foundation::HWND(hwnd_raw),
                &desc,
                None,
                None,
            ) else {
                return crate::gpu::recomp::runner::skip_test("CreateSwapChainForHwnd unavailable");
            };
            let sc: IDXGISwapChain3 = sc1.cast().expect("IDXGISwapChain3");

            struct DrainOnDrop {
                dev: ID3D12Device,
                queues: Vec<ID3D12CommandQueue>,
            }
            impl Drop for DrainOnDrop {
                fn drop(&mut self) {
                    unsafe {
                        let Ok(f): windows::core::Result<ID3D12Fence> =
                            self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                        else {
                            return;
                        };
                        for (i, q) in self.queues.iter().enumerate() {
                            let target = i as u64 + 1;
                            if q.Signal(&f, target).is_ok() {
                                let deadline = Instant::now() + Duration::from_secs(2);
                                while f.GetCompletedValue() < target && Instant::now() < deadline {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                            }
                        }
                    }
                }
            }
            struct CleanOnDrop {
                fences: Vec<(ID3D12Fence, u64)>,
                queues: Vec<usize>,
            }
            impl Drop for CleanOnDrop {
                fn drop(&mut self) {
                    for (f, v) in &self.fences {
                        unsafe {
                            let _ = f.Signal(*v);
                        }
                        note_cpu_signal(f.as_raw() as usize, *v);
                    }
                    for &q in &self.queues {
                        let _ = wait_queue_unheld(q, Duration::from_secs(2));
                        test_hooks::forget_queue(q);
                        crate::hle::d3d12x::queue_submit::release(q, || 0);
                    }
                    test_hooks::prune_completed();
                }
            }
            let _drain = DrainOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
            let _clean = CleanOnDrop {
                fences: vec![
                    (f_prod.clone(), 10),
                    (f_copy.clone(), 10),
                    (f_after.clone(), 10),
                ],
                queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
            };

            let q1_raw = q1.as_raw() as usize;
            const TOK_MAIN: u64 = 0x0000_D3FE_0001;
            const TOK_SKIP_1: u64 = 0x0000_D3FE_0002;
            const TOK_SKIP_2: u64 = 0x0000_D3FE_0003;
            const TOK_CANCEL: u64 = 0x0000_D3FE_0004;
            const TOK_CANCEL_SKIP: u64 = 0x0000_D3FE_0005;

            let bb_before = sc.GetCurrentBackBufferIndex();
            crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait 1");
            let mut in_flight = try_begin_present_or_attach_token(q1_raw, TOK_MAIN)
                .expect("must begin present before any DeferredOp::Present is queued");
            crate::hle::d3d12x::queue_submit::with(q1_raw, || {
                crate::hle::d3d12x::real::native_queue_execute(&q1, &cl);
                crate::hle::d3d12x::real::native_queue_signal(&q1, &f_copy, 1)
                    .expect("q1 copy signal");
                assert!(
                    in_flight.enqueue_deferred_present_if_held(&q1, &sc, TOK_MAIN),
                    "held queue must enqueue DeferredOp::Present with token"
                );
            });
            drop(in_flight);
            crate::hle::d3d12x::real::native_queue_signal(&q1, &f_after, 1)
                .expect("q1 after signal");

            assert!(try_begin_present_or_attach_token(q1_raw, TOK_SKIP_1).is_none());
            assert!(try_begin_present_or_attach_token(q1_raw, TOK_SKIP_2).is_none());

            // While deferred Execute + Present sit behind unsatisfied f_prod >= 1, none of the
            // tokens may be reported flipped and the copy must not have completed yet.
            assert_eq!(f_copy.GetCompletedValue(), 0);
            assert_eq!(flip_qpc_of(TOK_MAIN), None);
            assert_eq!(flip_qpc_of(TOK_SKIP_1), None);
            assert_eq!(flip_qpc_of(TOK_SKIP_2), None);

            // Release producer -> ucl-defer-flush runs Wait -> Execute -> Signal(f_copy) ->
            // Present (which marks TOK_MAIN, TOK_SKIP_1, TOK_SKIP_2 flipped) -> Signal(f_after).
            crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal 1");
            assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
            let deadline = Instant::now() + Duration::from_secs(5);
            while f_after.GetCompletedValue() < 1 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(2));
            }
            assert!(f_after.GetCompletedValue() >= 1);
            assert!(f_copy.GetCompletedValue() >= 1);
            assert_ne!(sc.GetCurrentBackBufferIndex(), bb_before);
            {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                readback
                    .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 8 }), Some(&mut ptr))
                    .expect("map readback");
                let got = *(ptr as *const u64);
                readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                assert_eq!(got, MAGIC, "deferred Execute copy must complete before Present");
            }
            let q_main = flip_qpc_of(TOK_MAIN).expect("TOK_MAIN flipped after deferred Present");
            let q_skip1 = flip_qpc_of(TOK_SKIP_1).expect("TOK_SKIP_1 flipped after deferred Present");
            let q_skip2 = flip_qpc_of(TOK_SKIP_2).expect("TOK_SKIP_2 flipped after deferred Present");
            assert!(q_main <= q_skip1 && q_skip1 <= q_skip2);

            // Cancelled DeferredOp::Present must still release its tokens cleanly so
            // GetFrameStatisticsX cannot stall across queue switches/resizes.
            crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 2).expect("q1 wait 2");
            let mut in_flight_cancel = try_begin_present_or_attach_token(q1_raw, TOK_CANCEL)
                .expect("must begin cancel present");
            assert!(in_flight_cancel.enqueue_deferred_present_if_held(&q1, &sc, TOK_CANCEL));
            drop(in_flight_cancel);
            assert!(try_begin_present_or_attach_token(q1_raw, TOK_CANCEL_SKIP).is_none());
            assert_eq!(flip_qpc_of(TOK_CANCEL), None);
            assert_eq!(flip_qpc_of(TOK_CANCEL_SKIP), None);
            cancel_queued_presents_and_wait(q1_raw);
            assert!(flip_qpc_of(TOK_CANCEL).is_some());
            assert!(flip_qpc_of(TOK_CANCEL_SKIP).is_some());
            let after_cancel = try_begin_present_or_attach_token(q1_raw, 0)
                .expect("queue clear after cancel");
            drop(after_cancel);
            crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 2).expect("q0 signal 2");
            assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
        }
    }
}

//! The threads that build pipelines, and how a build gets to them.
use super::*;

/// The stack of the threads that build pipelines: translation recurses deeply on big programs,
/// and the driver compiles on the calling thread (`ucl shaders` builds on the same)
pub const WORKER_STACK: usize = 64 << 20;

/// Workers that only build what one of the title's threads stands still for. The other workers
/// may all be busy with builds that are only wanted: put-off compute programs of hundreds of
/// pieces kept eleven of them for seven minutes, in which two of a retail title's threads waited
/// for one graphics pipeline each. (Under Wine one: its pools are kept small.)
pub(super) fn blocking_workers(wine: bool) -> usize {
    if wine { 1 } else { 2 }
}

/// Parse `UCL_PSO_NORMAL_BELOW_NORMAL` (default OFF: `"1"` / `"on"` / `"true"` enables
/// below-normal OS priority on background `NORMAL` pool workers with dynamic `want()` boost).
pub(super) fn parse_normal_below_normal(v: Option<&str>) -> bool {
    v.is_some_and(|s| {
        let s = s.trim();
        s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
    })
}

#[cfg(test)]
static TEST_NORMAL_BELOW_NORMAL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(super) struct NormalBelowNormalOverride(u8);

#[cfg(test)]
impl NormalBelowNormalOverride {
    pub(super) fn set(enabled: bool) -> Self {
        let prev = TEST_NORMAL_BELOW_NORMAL.swap(if enabled { 2 } else { 1 }, Ordering::AcqRel);
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for NormalBelowNormalOverride {
    fn drop(&mut self) {
        TEST_NORMAL_BELOW_NORMAL.store(self.0, Ordering::Release);
    }
}

/// Whether opt-in `UCL_PSO_NORMAL_BELOW_NORMAL=1` is enabled (default OFF).
pub(super) fn normal_below_normal_enabled() -> bool {
    #[cfg(test)]
    match TEST_NORMAL_BELOW_NORMAL.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_normal_below_normal(std::env::var("UCL_PSO_NORMAL_BELOW_NORMAL").ok().as_deref())
    })
}

/// Run background (`NORMAL`) pipeline workers below normal OS priority when
/// `UCL_PSO_NORMAL_BELOW_NORMAL=1` so title render threads and dedicated `RESERVED` blocking-PSO
/// workers preempt background split-compute compiles. Wanted / blocking builds on `NORMAL`
/// workers are dynamically boosted to `THREAD_PRIORITY_NORMAL`.
pub(super) fn set_normal_worker_priority() {
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

pub(super) fn is_normal_pool() -> bool {
    POOL.get().is_some_and(|pool| std::ptr::eq(pool, &NORMAL))
}

/// Default idle retirement timeout for PSO worker threads (`UCL_PSO_WORKER_IDLE_SECS`,
/// default 30 s; 0 disables idle retirement and keeps workers alive for process lifetime).
pub(super) const DEFAULT_WORKER_IDLE_SECS: u64 = 30;

pub(super) fn parse_worker_idle_secs(v: Option<&str>) -> Option<std::time::Duration> {
    let secs = v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_WORKER_IDLE_SECS);
    (secs > 0).then(|| std::time::Duration::from_secs(secs))
}

pub(super) fn worker_idle_timeout() -> Option<std::time::Duration> {
    static TIMEOUT: OnceLock<Option<std::time::Duration>> = OnceLock::new();
    *TIMEOUT.get_or_init(|| parse_worker_idle_secs(std::env::var("UCL_PSO_WORKER_IDLE_SECS").ok().as_deref()))
}

/// How long a started worker may take to report before it counts as lost (`BandState::starting`).
const WORKER_START_GRACE: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug)]
struct BandState {
    live: usize,
    /// Started, counted in `live`, not heard from yet. Creating a thread can succeed and the
    /// thread still never run: Wine ends one that gets no pipes of its own without a word. If it
    /// went on counting as live, nobody would serve the band again.
    starting: Vec<(usize, std::time::Instant)>,
    busy: usize,
    next_id: usize,
    retired_total: u64,
}

/// Disable Windows 11 EcoQoS (`EXECUTION_SPEED` power throttling) on this process once and on
/// the calling PSO worker thread so background/low-priority shader workers are not parked onto
/// throttled efficiency cores (`UCL_DISABLE_ECOQOS=0` opts out).
pub(in crate::hle::d3d12x) fn disable_ecoqos_for_worker_thread() {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        !std::env::var("UCL_DISABLE_ECOQOS").ok().as_deref().is_some_and(|v| {
            let s = v.trim();
            s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")
        })
    });
    if !on || cfg!(test) {
        return;
    }
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentThread, ProcessPowerThrottling, SetProcessInformation,
            SetThreadInformation, ThreadPowerThrottling, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
            THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            THREAD_POWER_THROTTLING_STATE,
        };
        static PROC_DONE: AtomicBool = AtomicBool::new(false);
        if !PROC_DONE.swap(true, Ordering::AcqRel) {
            let mut proc_state = PROCESS_POWER_THROTTLING_STATE {
                Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                StateMask: 0,
            };
            let _ = SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                &mut proc_state as *mut _ as *mut _,
                std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
            );
        }
        let mut thread_state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            &mut thread_state as *mut _ as *mut _,
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

/// Elastic worker band serving `[low..=high]` on a `BuildQueue`. Workers retire after
/// `idle_timeout` without work (releasing their 64 MiB stacks) and respawn on demand when
/// work enters the band.
///
/// Lock order: `BuildQueue::state` -> `WorkerBand::state` (strictly leaf; never takes any other
/// lock or spawns threads while held).
pub(super) struct WorkerBand {
    low: Priority,
    high: Priority,
    prefix: &'static str,
    pool: Option<&'static Pool>,
    preload: bool,
    state: Mutex<BandState>,
}

impl WorkerBand {
    pub(super) const fn new(
        low: Priority,
        high: Priority,
        prefix: &'static str,
        pool: Option<&'static Pool>,
        preload: bool,
    ) -> Self {
        Self {
            low,
            high,
            prefix,
            pool,
            preload,
            state: Mutex::new(BandState { live: 0, starting: Vec::new(), busy: 0, next_id: 0, retired_total: 0 }),
        }
    }

    fn note_busy_start(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).busy += 1;
    }

    fn note_busy_end(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.busy = s.busy.saturating_sub(1);
    }

    /// `None`: the band's last worker, which `keep_last` lets nobody retire.
    fn retire_one(&self, keep_last: bool) -> Option<(u64, usize)> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        // (one still starting may never come)
        if keep_last && s.live.saturating_sub(s.starting.len()) <= 1 {
            return None;
        }
        s.live = s.live.saturating_sub(1);
        s.retired_total += 1;
        Some((s.retired_total, s.live))
    }

    /// Worker `id` runs. One given up as lost meanwhile counts again.
    fn note_started(&self, id: usize) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match s.starting.iter().position(|&(i, _)| i == id) {
            Some(k) => { s.starting.swap_remove(k); }
            None => s.live += 1,
        }
    }

    /// Worker `id` could not be created. (Given up as lost already, it no longer counts.)
    fn note_not_created(&self, id: usize) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = s.starting.iter().position(|&(i, _)| i == id) {
            s.starting.swap_remove(k);
            s.live = s.live.saturating_sub(1);
        }
    }

    /// Stop counting the workers that never reported; how many there were.
    pub(super) fn give_up_lost(&self, grace: std::time::Duration) -> usize {
        let lost = {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let before = s.starting.len();
            s.starting.retain(|(_, at)| at.elapsed() < grace);
            let lost = before - s.starting.len();
            s.live = s.live.saturating_sub(lost);
            lost
        };
        if lost > 0 {
            static TIMES: AtomicUsize = AtomicUsize::new(0);
            let n = TIMES.fetch_add(lost, Ordering::Relaxed) + lost;
            if n <= 8 || n.is_power_of_two() {
                crate::xlog_warn!("D3D12.X: {lost} pipeline workers {}* were created but did not run within {} s ({n} so far); others are started for them", self.prefix, grace.as_secs());
            }
        }
        lost
    }

    #[cfg(test)]
    pub(super) fn pretend_starting(&self) -> usize {
        let mut s = self.state.lock().unwrap();
        let id = s.next_id;
        s.next_id += 1;
        s.live += 1;
        s.starting.push((id, std::time::Instant::now()));
        id
    }

    #[cfg(test)]
    pub(super) fn pretend_started(&self, id: usize) {
        self.note_started(id);
    }

    fn decrement_live(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.live = s.live.saturating_sub(1);
    }

    pub(super) fn live_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).live
    }

    pub(super) fn busy_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).busy
    }

    #[cfg(test)]
    pub(super) fn retired_total(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).retired_total
    }

    /// Under Wine the band that serves every wanted build keeps one worker for good: a new thread
    /// may not start there once the system's sockets are used up, late in a long run.
    fn keep_last(&self) -> bool {
        self.pool.is_some_and(|pool| std::ptr::eq(pool, &NORMAL)) && crate::util::under_wine()
    }

    pub(super) fn ensure(
        &'static self,
        q: &BuildQueue,
        pending_in_band: usize,
        target: usize,
        idle_timeout: Option<std::time::Duration>,
    ) -> usize {
        self.ensure_with_stack(q, pending_in_band, target, idle_timeout, Some(WORKER_STACK))
    }

    pub(super) fn ensure_with_stack(
        &'static self,
        q: &BuildQueue,
        pending_in_band: usize,
        target: usize,
        idle_timeout: Option<std::time::Duration>,
        stack_size: Option<usize>,
    ) -> usize {
        if target == 0 {
            return 0;
        }
        self.give_up_lost(WORKER_START_GRACE);
        let (to_spawn, first_id) = {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let want = if idle_timeout.is_none() {
                target
            } else {
                s.busy.saturating_add(pending_in_band).min(target)
            };
            if s.live >= want {
                return s.live;
            }
            let to_spawn = want - s.live;
            let first_id = s.next_id;
            s.next_id = s.next_id.wrapping_add(to_spawn);
            s.live += to_spawn;
            let now = std::time::Instant::now();
            s.starting.extend((0..to_spawn).map(|i| (first_id.wrapping_add(i), now)));
            (to_spawn, first_id)
        };
        for i in 0..to_spawn {
            let id = first_id.wrapping_add(i);
            let worker = q.worker_between(self.low, self.high);
            let mut builder = std::thread::Builder::new().name(format!("{}{id}", self.prefix));
            if let Some(stack) = stack_size {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(move || {
                self.note_started(id);
                disable_ecoqos_for_worker_thread();
                if self.preload {
                    unsafe {
                        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
                        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                    }
                    PRELOAD_WORKER.set(true);
                }
                if let Some(pool) = self.pool {
                    if std::ptr::eq(pool, &NORMAL) && normal_below_normal_enabled() {
                        set_normal_worker_priority();
                    }
                    POOL.set(Some(pool));
                }
                struct LiveGuard {
                    band: &'static WorkerBand,
                    retired: bool,
                }
                impl Drop for LiveGuard {
                    fn drop(&mut self) {
                        if !self.retired {
                            self.band.decrement_live();
                        }
                    }
                }
                let mut guard = LiveGuard { band: self, retired: false };
                let mut retired_info: Option<(u64, usize)> = None;
                if let Some(timeout) = idle_timeout {
                    if self.preload {
                        worker.run_until_idle_with_poll(
                            timeout,
                            PRELOAD_POLL_INTERVAL,
                            || poll_paused_preloads(queue()),
                            || self.note_busy_start(),
                            || self.note_busy_end(),
                            || {
                                let Some(info) = self.retire_one(self.keep_last()) else { return false };
                                guard.retired = true;
                                retired_info = Some(info);
                                true
                            },
                        );
                    } else {
                        worker.run_until_idle(
                            timeout,
                            || self.note_busy_start(),
                            || self.note_busy_end(),
                            || {
                                let Some(info) = self.retire_one(self.keep_last()) else { return false };
                                guard.retired = true;
                                retired_info = Some(info);
                                true
                            },
                        );
                    }
                } else if self.preload {
                    worker.run_tracked_with_poll(
                        PRELOAD_POLL_INTERVAL,
                        || poll_paused_preloads(queue()),
                        || self.note_busy_start(),
                        || self.note_busy_end(),
                    );
                } else {
                    worker.run_tracked(|| self.note_busy_start(), || self.note_busy_end());
                }
                drop(guard);
                if let Some((total, remaining)) = retired_info {
                    if total <= 4 || total.is_power_of_two() {
                        crate::xlog_info!(
                            "D3D12.X: retired idle pipeline worker {}{id} after {} s ({total} retired so far, {remaining} live)",
                            self.prefix,
                            idle_timeout.map_or(0, |d| d.as_secs()),
                        );
                    }
                }
            });
            if let Err(e) = spawned {
                self.note_not_created(id);
                worker_missing(&format!("{}{id}", self.prefix), &e);
            }
        }
        self.live_count()
    }
}

static NORMAL_BAND: WorkerBand = WorkerBand::new(
    Priority::BoundSoon,
    Priority::Blocking,
    "ucl-pso-",
    Some(&NORMAL),
    false,
);
static RESERVED_BAND: WorkerBand = WorkerBand::new(
    Priority::Blocking,
    Priority::Blocking,
    "ucl-pso-now-",
    Some(&RESERVED),
    false,
);
static PRELOAD_BAND: WorkerBand = WorkerBand::new(
    Priority::Speculative,
    Priority::Preload,
    "ucl-pso-pre-",
    None,
    true,
);

/// Default foreground/general PSO worker count when `UCL_PSO_THREADS` is unset: reserve 4 cores
/// for title threads and driver compiler threads, clamped to `2..=6` so background workers never
/// starve the title's simulation/render threads.
pub(super) fn default_pso_threads(logical_cores: usize) -> usize {
    logical_cores.saturating_sub(4).clamp(2, 6)
}

/// Parse `UCL_PSO_THREADS`, honoring explicit positive overrides (`1..=64`) and falling back to
/// `default_pso_threads(logical_cores)` when unset or invalid.
pub(super) fn parse_pso_threads(raw: Option<&str>, logical_cores: usize) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map(|n| n.clamp(1, 64))
        .unwrap_or_else(|| default_pso_threads(logical_cores))
}

pub(super) fn normal_target() -> usize {
    static TARGET: OnceLock<usize> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        parse_pso_threads(std::env::var("UCL_PSO_THREADS").ok().as_deref(), cores)
    })
}

/// Whether any blocking or bound/foreground PSO build is currently running or queued.
pub(super) fn foreground_builds_in_flight() -> bool {
    NORMAL_BAND.busy_count() > 0
        || RESERVED_BAND.busy_count() > 0
        || queue().has_foreground_queued()
}

fn reserved_target() -> usize {
    blocking_workers(crate::util::under_wine())
}

fn preload_target() -> usize {
    (crate::gpu::recomp::dxc::compile_threads() / 4).clamp(2, 4)
}

/// Cap `NORMAL_BAND` worker target under direct-memory pressure so fewer concurrent driver
/// compiles (and 64 MiB worker stacks) stay live at `Hard`/`Critical` while keeping blocking
/// builds moving.
pub(super) fn dmem_throttled_normal_target(
    base: usize,
    level: super::super::governor::Level,
    has_blocking: bool,
) -> usize {
    match level {
        super::super::governor::Level::Green | super::super::governor::Level::Soft => base,
        super::super::governor::Level::Hard => base.min(if has_blocking { 2 } else { 1 }),
        super::super::governor::Level::Critical => 1.min(base),
    }
}

/// A worker could not be started since the last `start_missing_workers`: what it was to build may
/// have nobody else, and nothing wakes the queue until the next submit.
static MISSING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn worker_missing(name: &str, why: &std::io::Error) {
    static TIMES: AtomicUsize = AtomicUsize::new(0);
    MISSING.store(true, Ordering::SeqCst);
    let n = TIMES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_warn!("D3D12.X: could not start pipeline worker {name}: {why} (#{n}); whoever waits for a pipeline tries again");
    }
}

/// For a thread that waits for a pipeline: start the workers that could not be started before.
pub(super) fn start_missing_workers() {
    if NORMAL_BAND.give_up_lost(WORKER_START_GRACE) + RESERVED_BAND.give_up_lost(WORKER_START_GRACE) > 0 {
        MISSING.store(true, Ordering::SeqCst);
    }
    retry_missing(&MISSING, || on_queue_wake(Priority::Blocking, queue().pending_counts()));
}

pub(super) fn retry_missing(missing: &std::sync::atomic::AtomicBool, wake: impl FnOnce()) {
    if missing.swap(false, Ordering::SeqCst) {
        wake();
    }
}

/// Respawn retired worker threads on demand whenever work is submitted, promoted, or lowered.
pub(super) fn on_queue_wake(priority: Priority, pending: [usize; Priority::COUNT]) {
    let q = queue();
    let timeout = worker_idle_timeout();
    let dmem = super::super::governor::level();
    if priority <= Priority::Preload {
        if dmem >= super::super::governor::Level::Soft {
            return;
        }
        let want = pending[Priority::Speculative.index()] + pending[Priority::Preload.index()];
        if want > 0 {
            let _ = PRELOAD_BAND.ensure(q, want, preload_target(), timeout);
        }
        return;
    }
    if priority == Priority::Blocking {
        let reserved_want = pending[Priority::Blocking.index()];
        if reserved_want > 0 {
            let _ = RESERVED_BAND.ensure(q, reserved_want, reserved_target(), timeout);
        }
    }
    let normal_want = pending[Priority::BoundSoon.index()]
        + pending[Priority::Foreground.index()]
        + pending[Priority::Blocking.index()];
    if normal_want > 0 {
        let target = dmem_throttled_normal_target(
            normal_target(),
            dmem,
            pending[Priority::Blocking.index()] > 0,
        );
        let _ = NORMAL_BAND.ensure(q, normal_want, target, timeout);
    }
}

pub(super) fn start_normal_workers() -> bool {
    let q = queue();
    let timeout = worker_idle_timeout();
    let dmem = super::super::governor::level();
    let has_blocking = q.pending_counts()[Priority::Blocking.index()] > 0;
    let target = dmem_throttled_normal_target(normal_target(), dmem, has_blocking);
    let live = NORMAL_BAND.ensure(q, 1, target, timeout);
    if live == 0 {
        return false;
    }
    if timeout.is_none() {
        let _ = RESERVED_BAND.ensure(q, 1, reserved_target(), None);
    }
    true
}

/// Workers of one priority band: those held up for long, and bounded replacements that serve the
/// band meanwhile. Preload workers have their own band and do not need foreground replacements.
pub(super) struct Pool {
    /// it serves the band from here up to `Blocking`
    low: Priority,
    /// in its replacements' thread names
    name: &'static str,
    /// Both under one lock: a helper that retires must not be the one a worker just held up counts on.
    counts: Mutex<PoolCounts>,
    started: AtomicUsize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PoolCounts {
    pub(super) parked: usize,
    pub(super) helpers: usize,
}

pub(super) static NORMAL: Pool = Pool::new(Priority::BoundSoon, "h");
/// The workers of `blocking_workers`. Their replacements, too, leave all other work alone.
pub(super) static RESERVED: Pool = Pool::new(Priority::Blocking, "now-h");

/// A normal or reserved pipeline worker is about to wait for a huge driver-compile slot. A bounded
/// helper serves its queue until workers return; calls from title and preload threads do nothing.
pub(in crate::hle::d3d12x) fn parked_for_big_compile() -> ParkedWorker {
    ParkedWorker(POOL.take().inspect(|pool| pool.park()))
}

/// A reserved worker is about to build a whole split program, which may take minutes: a
/// replacement stands ready for the next build a thread waits for. Any other thread: nothing.
pub(super) fn parked_for_pieces() -> ParkedWorker {
    if POOL.get().is_some_and(|pool| std::ptr::eq(pool, &RESERVED)) { parked_for_big_compile() } else { ParkedWorker(None) }
}

/// While it lives, its thread counts as held up in this pool (once: it is in none meanwhile).
pub(in crate::hle::d3d12x) struct ParkedWorker(pub(super) Option<&'static Pool>);

impl Drop for ParkedWorker {
    fn drop(&mut self) {
        if let Some(pool) = self.0 {
            pool.counts().parked -= 1;
            POOL.set(Some(pool));
        }
    }
}

impl Pool {
    const fn new(low: Priority, name: &'static str) -> Self {
        Pool { low, name, counts: Mutex::new(PoolCounts { parked: 0, helpers: 0 }), started: AtomicUsize::new(0) }
    }

    fn worker(&self, q: &BuildQueue) -> super::super::build_queue::Worker {
        q.worker_between(self.low, Priority::Blocking)
    }

    /// (its holders take no other lock)
    pub(super) fn counts(&self) -> std::sync::MutexGuard<'_, PoolCounts> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn park(&'static self) {
        let mut c = self.counts();
        c.parked += 1;
        let max_helpers = if std::ptr::eq(self, &RESERVED) {
            reserved_target()
        } else {
            normal_target()
        };
        if c.helpers >= c.parked.min(max_helpers) {
            return;
        }
        let k = c.helpers;
        c.helpers += 1;
        drop(c);
        self.spawn_helper(k);
    }

    fn spawn_helper(&'static self, k: usize) {
        let worker = self.worker(queue());
        let n = self.started.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a pipeline worker is held up (a huge compile's slot, a split program) – a helper serves its queue meanwhile ({n} helpers ucl-pso-{}* so far)", self.name);
        }
        let spawned = std::thread::Builder::new().name(format!("ucl-pso-{}{k}", self.name)).stack_size(WORKER_STACK).spawn(move || {
            disable_ecoqos_for_worker_thread();
            if std::ptr::eq(self, &NORMAL) && normal_below_normal_enabled() {
                set_normal_worker_priority();
            }
            POOL.set(Some(self));
            let mut retired = false;
            worker.run_while(|| {
                retired = self.retire_helper();
                !retired
            });
            if !retired {
                self.counts().helpers -= 1;
            }
        });
        if let Err(e) = spawned {
            self.counts().helpers -= 1;
            worker_missing(&format!("ucl-pso-{}{k}", self.name), &e);
        }
    }

    /// Reserve this helper's retirement once more helpers exist than parked workers.
    fn retire_helper(&self) -> bool {
        let mut c = self.counts();
        let retires = c.helpers > c.parked;
        c.helpers -= usize::from(retires);
        retires
    }
}

fn start_preload_workers() -> bool {
    let q = queue();
    PRELOAD_BAND.ensure(q, 1, preload_target(), worker_idle_timeout()) != 0
}

fn run_reserved_rebuild(build: Arc<Build>, recipe: Recipe) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    let _ticket = acquire_exec_ticket();
    let preload = PRELOAD_WORKER.get();
    BUILDING.with(|b| *b.borrow_mut() = Some(build.clone()));
    if preload {
        let mut demand = build.demand.lock().unwrap();
        demand.preload_thread = unsafe { GetCurrentThreadId() };
        if build.wanted.load(Ordering::Acquire) {
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
        }
    }
    let _running = RunningBuild::enter(&build, preload, false);
    let _ = rebuild_reserved(&build, &recipe);
}

fn run_reserved_rehydrate(build: Arc<Build>, reservation: RehydrateReservation) {
    let recipe = reservation.recipe.clone();
    run_reserved_rebuild(build, recipe);
    // `rebuild_reserved` completed the turn. Drop is intentionally still armed so an unwind or a
    // future early return cannot strand Rebuilding; it observes inactive after normal completion.
    drop(reservation);
}

pub(super) fn reserve_rehydrate_on(build: &Arc<Build>) -> Result<RehydrateReservation, RehydrateRequest> {
    if !build.completed.load(Ordering::Acquire) {
        return Err(RehydrateRequest::NotReady);
    }
    let done = build.done.lock().unwrap();
    if !*done { return Err(RehydrateRequest::NotReady) }
    if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
        return Err(RehydrateRequest::Abandoned);
    }
    if build.real.load(Ordering::Acquire) != 0 { return Err(RehydrateRequest::Resident) }
    let Some(recipe) = build.recipe.clone() else { return Err(RehydrateRequest::Unavailable) };
    let turn = recipe.reserve_rehydrate()?;
    Ok(RehydrateReservation { recipe, turn })
}

pub(super) fn request_rebuild_on(build: Arc<Build>, q: &BuildQueue) -> RebuildRequest {
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        return RebuildRequest::Unavailable;
    }
    if !build.completed.load(Ordering::Acquire) {
        return RebuildRequest::NotReady;
    }
    let recipe = {
        let done = build.done.lock().unwrap();
        if !*done {
            return RebuildRequest::NotReady;
        }
        if build.owners.load(Ordering::Acquire) == 0 || build.orphan.load(Ordering::Acquire) {
            return RebuildRequest::Abandoned;
        }
        let Some(recipe) = build.recipe.clone() else { return RebuildRequest::Unavailable };
        if !recipe.reserve_rebuild() {
            return RebuildRequest::Coalesced;
        }
        recipe
    };
    let failed_recipe = recipe.clone();
    if q.submit(Priority::Speculative, Box::new(move || run_reserved_rebuild(build, recipe))).is_none() {
        failed_recipe.finish_rebuild(RebuildResult::Failed);
        return RebuildRequest::Unavailable;
    }
    RebuildRequest::Queued
}

pub(super) fn request_rehydrate_on(build: Arc<Build>, q: &BuildQueue) -> RehydrateRequest {
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        return RehydrateRequest::Unavailable;
    }
    let reservation = match reserve_rehydrate_on(&build) {
        Ok(reservation) => reservation,
        Err(result) => return result,
    };
    if q.submit(Priority::Speculative, Box::new(move || run_reserved_rehydrate(build, reservation))).is_none() {
        // The refused work is dropped by `submit`, restoring Evicted/Failed before it returns.
        return RehydrateRequest::Unavailable;
    }
    RehydrateRequest::Queued
}

/// Queue one low-priority replacement build. This is intentionally uncalled until an eviction
/// policy has selected a pipeline; requesting never waits for driver work on the title thread.
#[allow(dead_code)]
fn request_rebuild(pso: usize) -> RebuildRequest {
    let Some(pending) = entry(pso) else { return RebuildRequest::Unavailable };
    if !start_preload_workers() {
        return RebuildRequest::Unavailable;
    }
    request_rebuild_on(pending.build.clone(), queue())
}

/// Queue low-priority reconstruction only for an absent recipe-backed generation. This is an
/// uncalled foundation: an eviction policy must decide when absence is acceptable before any bind
/// path may trigger it.
#[allow(dead_code)]
fn request_rehydrate(pso: usize) -> RehydrateRequest {
    let Some(pending) = entry(pso) else { return RehydrateRequest::Unavailable };
    if !start_preload_workers() {
        return RehydrateRequest::Unavailable;
    }
    request_rehydrate_on(pending.build.clone(), queue())
}

/// Bounded weak-reference holding set for ranked preloads paused under memory pressure.
/// Retaining `Weak<Build>` keyed by `(rank, seq)` avoids pinning released pipelines in RAM while
/// keeping earliest-needed (lowest-rank) builds resumable in ascending rank order once headroom
/// recovers.
pub(super) const PAUSED_PRELOAD_CAP: usize = 4096;
const PAUSED_PRELOAD_RESUME_BATCH: usize = 32;
const PRELOAD_POLL_INTERVAL: std::time::Duration = if cfg!(test) {
    std::time::Duration::from_millis(10)
} else {
    std::time::Duration::from_millis(250)
};
const PAUSED_PRELOAD_PRUNE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(2);

#[derive(Default)]
pub(super) struct PausedPreloads {
    entries: std::collections::BTreeMap<(usize, u64), Weak<Build>>,
    seq: u64,
    last_prune: Option<std::time::Instant>,
}

impl PausedPreloads {
    pub(super) fn push_bounded(&mut self, rank: Option<usize>, build: &Arc<Build>, cap: usize) {
        if cap == 0 {
            return;
        }
        let rank_key = rank.unwrap_or(usize::MAX);
        let seq = self.seq;
        self.seq = self.seq.wrapping_add(1);
        self.entries.insert((rank_key, seq), Arc::downgrade(build));
        if self.entries.len() > cap {
            // Reclaim dead weak references first without upgrading (never drops a `Build` under lock).
            self.entries.retain(|_, w| w.strong_count() > 0);
            while self.entries.len() > cap {
                // Evict the highest-rank (least urgent) entries so early boot/menu ranks survive.
                let _ = self.entries.pop_last();
            }
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Pop up to `max_batch` live paused builds in ascending rank order. Returns
    /// `(resumable, discarded_refs)` so callers drop `discarded_refs` strictly AFTER unlocking
    /// `PausedPreloads`.
    pub(super) fn drain_resumable(
        &mut self,
        max_batch: usize,
    ) -> (Vec<(Option<usize>, Arc<Build>)>, Vec<Arc<Build>>) {
        let mut resumable = Vec::new();
        let mut discarded = Vec::new();
        while resumable.len() < max_batch {
            let Some(((rank_key, _), weak)) = self.entries.pop_first() else {
                break;
            };
            let Some(build) = weak.upgrade() else {
                continue;
            };
            let still_paused = !build.completed.load(Ordering::Acquire)
                && !build.orphan.load(Ordering::Acquire)
                && !build.wanted.load(Ordering::Acquire)
                && !build.blocks()
                && !build.by_submit.load(Ordering::Acquire)
                && !build.used.load(Ordering::Acquire)
                && build.paused_preload.load(Ordering::Acquire);
            if still_paused {
                let rank = (rank_key != usize::MAX).then_some(rank_key);
                resumable.push((rank, build));
            } else {
                discarded.push(build);
            }
        }
        (resumable, discarded)
    }
}

pub(super) fn paused_preloads() -> &'static Mutex<PausedPreloads> {
    static PAUSED: OnceLock<Mutex<PausedPreloads>> = OnceLock::new();
    PAUSED.get_or_init(|| Mutex::new(PausedPreloads::default()))
}

pub(super) fn has_paused_preloads() -> bool {
    !paused_preloads().lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// Clear all paused speculative preloads when warm-mode cutoff begins.
pub(super) fn clear_paused_preloads_on_cutoff() {
    paused_preloads().lock().unwrap_or_else(|e| e.into_inner()).entries.clear();
}

/// Whether `schedule` / `enqueue_foreground` / `build_foreground` must seal brand-new external
/// build admissions once warm-mode cutoff is active (so still-running title threads cannot feed
/// new foreground or speculative work into `BuildQueue` during shutdown drain, while already
/// admitted / queued / in-flight builds continue to completion).
pub(super) fn should_seal_new_schedule_for_cutoff(cutoff: bool) -> bool {
    cutoff
}

/// Whether a queued speculative/preload job must bail out on pop under warm-mode cutoff.
pub(super) fn should_drop_schedule_for_cutoff(
    cutoff: bool,
    preload: bool,
    priority: Priority,
    wanted: bool,
    blocks: bool,
    by_submit: bool,
) -> bool {
    cutoff && (preload || priority <= Priority::Preload) && !wanted && !blocks && !by_submit
}

/// Remove dead, completed, orphaned, or already-demanded weak references from `paused`, dropping
/// any upgraded `Arc<Build>` handles strictly AFTER releasing the `paused` mutex.
pub(super) fn prune_paused_preloads_on(paused: &Mutex<PausedPreloads>, force: bool) -> bool {
    let mut dropped: Vec<Arc<Build>> = Vec::new();
    let non_empty = {
        let mut p = paused.lock().unwrap_or_else(|e| e.into_inner());
        if p.entries.is_empty() {
            return false;
        }
        let should_prune = force
            || cfg!(test)
            || p.last_prune.is_none_or(|at| at.elapsed() >= PAUSED_PRELOAD_PRUNE_INTERVAL);
        if should_prune {
            p.last_prune = Some(std::time::Instant::now());
            p.entries.retain(|_, weak| {
                if weak.strong_count() == 0 {
                    return false;
                }
                let Some(b) = weak.upgrade() else {
                    return false;
                };
                let keep = !b.completed.load(Ordering::Acquire)
                    && !b.orphan.load(Ordering::Acquire)
                    && !b.wanted.load(Ordering::Acquire)
                    && !b.blocks()
                    && !b.by_submit.load(Ordering::Acquire)
                    && !b.used.load(Ordering::Acquire)
                    && b.paused_preload.load(Ordering::Acquire);
                dropped.push(b);
                keep
            });
        }
        !p.entries.is_empty()
    };
    drop(dropped);
    non_empty
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PauseOutcome {
    /// Paused into the bounded weak set (`sent == false`, `paused_preload == true`,
    /// `QUEUED_BUILDS` released `QUEUE_ACTIVE -> QUEUE_IDLE`).
    Paused,
    /// A lock-free spared demand path (`resolve_spared` / spared `resolve_pending`) claimed
    /// `sent = true` across the Dekker window and now owns running `send_spared`.
    ClaimedByDemand,
    /// Demand or terminal state arrived and this worker retained/reclaimed ownership (`sent == true`)
    /// so it must execute `build_queued` immediately.
    BuildNow,
}

fn pause_blocked_by_demand_or_terminal(b: &Build) -> bool {
    b.wanted.load(Ordering::SeqCst)
        || b.blocks()
        || b.by_submit.load(Ordering::SeqCst)
        || b.used.load(Ordering::SeqCst)
        || b.completed.load(Ordering::Acquire)
        || b.orphan.load(Ordering::Acquire)
}

/// Attempt to pause a ranked preload under memory pressure into `paused_set` using a `SeqCst`
/// Dekker handoff against lock-free `resolve_spared` / spared `resolve_pending`
/// (`used.store(true, SeqCst)` -> `sent.swap(true, SeqCst)`), while releasing `QUEUED_BUILDS`
/// (`QUEUE_ACTIVE -> QUEUE_IDLE`) so paused or cap-evicted preloads never pin `CompilePhase::Idle`.
pub(super) fn try_pause_preload_with(
    queued_build: &Arc<Build>,
    preload_rank: Option<usize>,
    paused_set: &Mutex<PausedPreloads>,
    cap: usize,
    after_clear_sent: impl FnOnce(),
) -> PauseOutcome {
    let mut queued = queued_build.queued.lock().unwrap();
    if pause_blocked_by_demand_or_terminal(queued_build) {
        return PauseOutcome::BuildNow;
    }
    let released_queue = queued_build.note_paused_queued();
    // Dekker store: publish `sent = false` before re-checking `used` / demand with `SeqCst`.
    queued_build.sent.store(false, Ordering::SeqCst);
    after_clear_sent();
    if pause_blocked_by_demand_or_terminal(queued_build) {
        // Demand or terminal state arrived across the pause window. Reclaim `sent` if no
        // lock-free claimant (`resolve_spared` / spared `resolve_pending`) already took it.
        if !queued_build.sent.swap(true, Ordering::SeqCst) {
            if released_queue {
                queued_build.note_queued();
            }
            return PauseOutcome::BuildNow;
        }
        // A lock-free claimant won `sent = true` and is dispatching `send_spared`.
        let _ = queued_build.clear_queued_slot(&mut queued);
        return PauseOutcome::ClaimedByDemand;
    }
    let _ = queued_build.clear_queued_slot(&mut queued);
    queued_build.paused_preload.store(true, Ordering::Release);
    drop(queued);
    {
        let mut paused = paused_set.lock().unwrap_or_else(|e| e.into_inner());
        if !is_warm_cutoff() {
            paused.push_bounded(preload_rank, queued_build, cap);
        }
    }
    PauseOutcome::Paused
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BuildQueuedOutcome {
    Built,
    Skipped,
    Deferred,
}

pub(super) enum DeferOutcome {
    Deferred,
    RetryNow(Job),
}

#[cfg(test)]
thread_local! {
    static TEST_AFTER_CLEAR_SENT: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct AfterClearSentGuard(Option<Box<dyn FnOnce()>>);

#[cfg(test)]
impl Drop for AfterClearSentGuard {
    fn drop(&mut self) {
        TEST_AFTER_CLEAR_SENT.with(|h| *h.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
pub(super) fn set_after_clear_sent_for_test(hook: impl FnOnce() + 'static) -> AfterClearSentGuard {
    let prev = TEST_AFTER_CLEAR_SENT.with(|h| h.borrow_mut().replace(Box::new(hook)));
    AfterClearSentGuard(prev)
}

/// Return a deferred speculative preload job cleanly back to lazy state (`sent = false`,
/// `paused_preload = false`, `job = Some(retry_job)`) using a `SeqCst` Dekker handoff against
/// concurrent demand (`resolve` / `want`). Never queues into `PAUSED_PRELOADS` so preload workers
/// do not spin on large speculative builds; demand binds build immediately on first use.
pub(super) fn try_defer_speculative_build(
    build: &Arc<Build>,
    retry_job: Job,
    was_sent_queued: bool,
) -> DeferOutcome {
    try_defer_speculative_build_with(build, retry_job, was_sent_queued, || {
        #[cfg(test)]
        if let Some(hook) = TEST_AFTER_CLEAR_SENT.with(|h| h.borrow_mut().take()) {
            hook();
        }
    })
}

pub(super) fn try_defer_speculative_build_with(
    build: &Arc<Build>,
    retry_job: Job,
    was_sent_queued: bool,
    after_clear_sent: impl FnOnce(),
) -> DeferOutcome {
    *build.job.lock().unwrap() = Some(retry_job);
    if !was_sent_queued {
        if build.orphan.load(Ordering::Acquire) {
            drop_unstarted_job(build);
            return DeferOutcome::Deferred;
        }
        if build.sent.load(Ordering::SeqCst) || pause_blocked_by_demand_or_terminal(build) {
            if let Some(job) = build.job.lock().unwrap().take() {
                return DeferOutcome::RetryNow(job);
            }
        }
        return DeferOutcome::Deferred;
    }
    let mut queued = build.queued.lock().unwrap();
    if build.orphan.load(Ordering::Acquire) {
        let _ = build.clear_queued_slot(&mut queued);
        drop(queued);
        drop_unstarted_job(build);
        return DeferOutcome::Deferred;
    }
    if pause_blocked_by_demand_or_terminal(build) {
        drop(queued);
        return match build.job.lock().unwrap().take() {
            Some(job) => DeferOutcome::RetryNow(job),
            None => DeferOutcome::Deferred,
        };
    }
    let released_queue = build.note_paused_queued();
    build.sent.store(false, Ordering::SeqCst);
    after_clear_sent();
    if build.orphan.load(Ordering::Acquire) {
        let _ = build.clear_queued_slot(&mut queued);
        drop(queued);
        drop_unstarted_job(build);
        return DeferOutcome::Deferred;
    }
    if pause_blocked_by_demand_or_terminal(build) {
        if !build.sent.swap(true, Ordering::SeqCst) {
            if released_queue {
                build.note_queued();
            }
            drop(queued);
            return match build.job.lock().unwrap().take() {
                Some(job) => DeferOutcome::RetryNow(job),
                None => DeferOutcome::Deferred,
            };
        }
        // A lock-free demand claimant won `sent = true` and owns building `retry_job`.
        let _ = build.clear_queued_slot(&mut queued);
        return DeferOutcome::Deferred;
    }
    let _ = build.clear_queued_slot(&mut queued);
    DeferOutcome::Deferred
}

fn try_pause_preload(queued_build: &Arc<Build>, preload_rank: Option<usize>) -> PauseOutcome {
    try_pause_preload_with(
        queued_build,
        preload_rank,
        paused_preloads(),
        PAUSED_PRELOAD_CAP,
        || {},
    )
}

fn requeue_paused_preload(q: &BuildQueue, build: &Arc<Build>, rank: Option<usize>) -> bool {
    if is_warm_cutoff() {
        return false;
    }
    let mut queued = build.queued.lock().unwrap();
    if is_warm_cutoff()
        || build.completed.load(Ordering::Acquire)
        || build.orphan.load(Ordering::Acquire)
        || build.wanted.load(Ordering::SeqCst)
        || build.blocks()
        || build.by_submit.load(Ordering::SeqCst)
        || build.used.load(Ordering::SeqCst)
        || !build.paused_preload.load(Ordering::Acquire)
    {
        return false;
    }
    if !build.sent.swap(true, Ordering::SeqCst) {
        build.paused_preload.store(false, Ordering::Release);
        *queued = submit_job(q, build, Priority::Preload, true, rank);
        if queued.is_some() {
            build.note_queued();
            build.note_enqueue();
            return true;
        }
        build.sent.store(false, Ordering::SeqCst);
        build.paused_preload.store(true, Ordering::Release);
    }
    false
}

/// Re-enqueue up to `max_batch` paused ranked preloads onto `q` in ascending rank order once
/// memory headroom is healthy (`headroom_ok == true`). Skips dead, completed, orphaned, or
/// concurrently demanded builds so demand (`Build::want` / `resolve`) promotes exactly once
/// without duplicate builds.
pub(super) fn resume_paused_preloads_on(
    q: &BuildQueue,
    paused: &Mutex<PausedPreloads>,
    max_batch: usize,
    headroom_ok: bool,
) -> usize {
    if is_warm_cutoff() {
        paused.lock().unwrap_or_else(|e| e.into_inner()).entries.clear();
        return 0;
    }
    if max_batch == 0 || !headroom_ok {
        return 0;
    }
    let (batch, discarded) = {
        let mut p = paused.lock().unwrap_or_else(|e| e.into_inner());
        p.drain_resumable(max_batch)
    };
    drop(discarded);
    let mut resumed = 0usize;
    for (rank, build) in batch {
        if requeue_paused_preload(q, &build, rank) {
            resumed += 1;
        }
    }
    resumed
}

/// Periodic idle poll for `PRELOAD_BAND` workers: runs outside the `BuildQueue` lock so paused
/// ranked preloads automatically resume on healthy memory samples even when zero draws or demand
/// builds arrive. Returns `true` while paused work still requires keeping a preload worker alive.
fn poll_paused_preloads(q: &BuildQueue) -> bool {
    let paused = paused_preloads();
    if is_warm_cutoff() {
        paused.lock().unwrap_or_else(|e| e.into_inner()).entries.clear();
        return false;
    }
    if used_pipelines::preload_memory_headroom_ok() {
        if resume_paused_preloads_on(q, paused, PAUSED_PRELOAD_RESUME_BATCH, true) > 0 {
            return true;
        }
        return !paused.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
    }
    prune_paused_preloads_on(paused, false)
}

struct ClearQueuedTokenGuard<'a> {
    build: &'a Build,
    token: u64,
}

impl Drop for ClearQueuedTokenGuard<'_> {
    fn drop(&mut self) {
        self.build.clear_queued_if_token(self.token);
    }
}

fn submit_job(q: &BuildQueue, build: &Arc<Build>, priority: Priority, preload: bool, preload_rank: Option<usize>) -> Option<JobHandle> {
    static PRELOAD_BUILT: AtomicUsize = AtomicUsize::new(0);
    static PRELOAD_START_LOGGED: AtomicBool = AtomicBool::new(false);
    static PRELOAD_PAUSED_LOGGED: AtomicBool = AtomicBool::new(false);
    static PRELOAD_WAS_PAUSED: AtomicBool = AtomicBool::new(false);
    static PRELOAD_DRAIN_LOGGED: AtomicBool = AtomicBool::new(false);
    let queued_build = build.clone();
    let token = NEXT_QUEUED_SUBMIT_TOKEN.fetch_add(1, Ordering::Relaxed);
    let required_at_submit = !preload || priority >= Priority::BoundSoon;
    let mut initial_ticket = required_at_submit.then(acquire_exec_ticket);
    // Dekker seal: `acquire_exec_ticket()` incremented `OUTSTANDING_REQUIRED_TICKETS` (`SeqCst`)
    // BEFORE checking `is_warm_cutoff()` (`SeqCst`). If cutoff became active, drop the ticket and
    // refuse to admit this brand-new job so shutdown drain cannot miss a late foreground submit.
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        drop(initial_ticket);
        return None;
    }
    let handle = q.submit_ranked(priority, preload_rank, Box::new(move || {
        // Hold a required-build ticket across the entire job lifecycle (from before enqueue for
        // demand jobs, or from pop/entry for speculative jobs already started) until after build
        // execution, blob store, and `queued` slot cleanup finish. Reverse drop order drops
        // `_clear_token` BEFORE `_exec_ticket`.
        let _exec_ticket = initial_ticket.take().unwrap_or_else(acquire_exec_ticket);
        let _clear_token = ClearQueuedTokenGuard { build: &queued_build, token };
        let on_preload_worker = PRELOAD_WORKER.get();
        if should_drop_schedule_for_cutoff(
            is_warm_cutoff(),
            preload,
            priority,
            queued_build.wanted.load(Ordering::Acquire),
            queued_build.blocks(),
            queued_build.by_submit.load(Ordering::Acquire),
        ) {
            let mut q_guard = queued_build.queued.lock().unwrap();
            if should_drop_schedule_for_cutoff(
                is_warm_cutoff(),
                preload,
                priority,
                queued_build.wanted.load(Ordering::SeqCst),
                queued_build.blocks(),
                queued_build.by_submit.load(Ordering::SeqCst),
            ) {
                let _ = queued_build.clear_queued_slot(&mut q_guard);
                let _ = queued_build.note_paused_queued();
                queued_build.sent.store(false, Ordering::SeqCst);
                return;
            }
        }
        if preload
            && on_preload_worker
            && !queued_build.wanted.load(Ordering::Acquire)
            && !queued_build.used.load(Ordering::Acquire)
        {
            if !used_pipelines::preload_memory_headroom_ok() && !PRELOAD_WAS_PAUSED.load(Ordering::Acquire) {
                // Tolerate brief OS `avail_phys` dips (up to 3 s) on the healthy->low transition
                // before moving ranked preloads to the bounded weak paused set; once paused under
                // sustained pressure, remaining jobs drain immediately without sleeping 3 s each.
                if !cfg!(test) {
                    for _ in 0..12 {
                        if queued_build.wanted.load(Ordering::Acquire)
                            || queued_build.blocks()
                            || queued_build.used.load(Ordering::Acquire)
                            || queued_build.orphan.load(Ordering::Acquire)
                            || is_warm_cutoff()
                            || used_pipelines::preload_memory_headroom_ok()
                        {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                }
            }
            if is_warm_cutoff()
                && !queued_build.wanted.load(Ordering::Acquire)
                && !queued_build.blocks()
                && !queued_build.by_submit.load(Ordering::Acquire)
            {
                let mut q_guard = queued_build.queued.lock().unwrap();
                if is_warm_cutoff()
                    && !queued_build.wanted.load(Ordering::SeqCst)
                    && !queued_build.blocks()
                    && !queued_build.by_submit.load(Ordering::SeqCst)
                {
                    let _ = queued_build.clear_queued_slot(&mut q_guard);
                    let _ = queued_build.note_paused_queued();
                    queued_build.sent.store(false, Ordering::SeqCst);
                    return;
                }
            }
            if !used_pipelines::preload_memory_headroom_ok() {
                match try_pause_preload(&queued_build, preload_rank) {
                    PauseOutcome::Paused => {
                        PRELOAD_WAS_PAUSED.store(true, Ordering::Release);
                        if !PRELOAD_PAUSED_LOGGED.swap(true, Ordering::AcqRel) {
                            used_pipelines::log_preload_memory_snapshot(
                                "paused by memory headroom",
                                PRELOAD_BUILT.load(Ordering::Relaxed),
                            );
                        }
                        return;
                    }
                    PauseOutcome::ClaimedByDemand => return,
                    PauseOutcome::BuildNow => {}
                }
            }
            if !PRELOAD_START_LOGGED.swap(true, Ordering::AcqRel) {
                used_pipelines::log_preload_memory_snapshot("start", 0);
            }
        }
        match build_queued_outcome(&queued_build) {
            BuildQueuedOutcome::Deferred => return,
            BuildQueuedOutcome::Built => {
                if preload && on_preload_worker {
                    note_built_ahead();
                    let n = PRELOAD_BUILT.fetch_add(1, Ordering::Relaxed) + 1;
                    if PRELOAD_WAS_PAUSED.load(Ordering::Acquire)
                        && used_pipelines::preload_memory_headroom_ok()
                        && PRELOAD_WAS_PAUSED.swap(false, Ordering::AcqRel)
                    {
                        PRELOAD_PAUSED_LOGGED.store(false, Ordering::Release);
                        used_pipelines::log_preload_memory_snapshot("resumed", n);
                    } else if n % 256 == 0 {
                        used_pipelines::log_preload_memory_snapshot("checkpoint", n);
                    } else if n >= 16
                        && !queue().has_ranked_preloads_queued()
                        && !has_paused_preloads()
                        && !PRELOAD_DRAIN_LOGGED.swap(true, Ordering::AcqRel)
                    {
                        used_pipelines::log_preload_memory_snapshot("drained", n);
                    }
                }
            }
            BuildQueuedOutcome::Skipped => {}
        }
    }));
    if handle.is_some() {
        build.queued_token.store(token, Ordering::Release);
        build.queued_required.store(required_at_submit, Ordering::Release);
    }
    handle
}

#[cfg(test)]
pub(super) fn enqueue_on(q: &BuildQueue, build: &Arc<Build>, priority: Priority, preload: bool) {
    *build.queued.lock().unwrap() = submit_job(q, build, priority, preload, None);
}

/// Enqueue an already-sent build (e.g. parked in `Backlog::spared`) onto the normal worker queue
/// at `Foreground` priority if it does not yet have a handle on `queue()`.
pub(super) fn enqueue_foreground(build: &Arc<Build>) {
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        return;
    }
    if !start_normal_workers() {
        return;
    }
    let mut queued = build.queued.lock().unwrap();
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        return;
    }
    if queued.is_none() {
        *queued = submit_job(queue(), build, Priority::Foreground, false, None);
        if queued.is_some() {
            build.note_enqueue();
        }
    }
}

/// Under warm-mode cutoff, brand-new unsent builds are sealed from entering `BuildQueue`.
/// If a non-preload caller is actively blocked on `build.cv` (`build.blocks()`), claim the unsent
/// build and complete it with `0` (stand-in) so the waiting thread cannot deadlock; already-sent,
/// queued, or in-flight builds are left strictly untouched.
fn seal_unsent_blocking_build(build: &Arc<Build>, preload: bool) {
    if preload || !build.blocks() {
        return;
    }
    let queued = build.queued.lock().unwrap();
    if !build.sent.swap(true, Ordering::SeqCst) {
        drop(queued);
        fail_unrunnable_build(build);
    }
}

pub(super) fn schedule(build: &Arc<Build>, priority: Priority, preload: bool, preload_rank: Option<usize>) {
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        seal_unsent_blocking_build(build, preload);
        return;
    }
    if preload {
        if !start_preload_workers() {
            return;
        }
    } else if !start_normal_workers() {
        fail_unrunnable_build(build);
        return;
    }
    let mut queued = build.queued.lock().unwrap();
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        let fail_blocking = !preload && build.blocks() && !build.sent.swap(true, Ordering::SeqCst);
        drop(queued);
        if fail_blocking {
            fail_unrunnable_build(build);
        }
        return;
    }
    let mut refused = false;
    if !build.sent.swap(true, Ordering::SeqCst) {
        build.paused_preload.store(false, Ordering::Release);
        let priority = if build.blocks() {
            Priority::Blocking
        } else if build.wanted.load(Ordering::Acquire) || build.by_submit.load(Ordering::Acquire) {
            Priority::Foreground
        } else {
            priority
        };
        *queued = submit_job(queue(), build, priority, preload, preload_rank);
        if queued.is_some() {
            build.note_queued();
            build.note_enqueue();
        } else if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
            if !preload && build.blocks() {
                refused = true;
            } else {
                build.sent.store(false, Ordering::SeqCst);
            }
        } else {
            refused = true;
        }
    }
    drop(queued);
    if refused {
        fail_unrunnable_build(build);
    }
}

/// No normal worker can run this job, or its queue refused it. Fail instead of leaving title
/// waiters asleep on work which cannot make progress.
pub(super) fn fail_unrunnable_build(build: &Arc<Build>) {
    build.cancel_queued();
    let job = build.job.lock().unwrap().take();
    if let Some(job) = job {
        drop(job);
        complete(build, 0);
    }
}

pub(super) fn build_queued_outcome(build: &Arc<Build>) -> BuildQueuedOutcome {
    // (released by the title meanwhile)
    if build.orphan.load(Ordering::Acquire) {
        drop_unstarted_job(build);
        return BuildQueuedOutcome::Skipped;
    }
    // (None: an orphaned build was dropped before this queued work ran)
    let job = build.job.lock().unwrap().take();
    if let Some(job) = job {
        match run_build_with_sent(build, job, true) {
            RunBuildOutcome::Completed => BuildQueuedOutcome::Built,
            RunBuildOutcome::Deferred => BuildQueuedOutcome::Deferred,
        }
    } else {
        BuildQueuedOutcome::Skipped
    }
}

#[cfg(test)]
pub(super) fn build_queued(build: &Arc<Build>) -> bool {
    matches!(build_queued_outcome(build), BuildQueuedOutcome::Built)
}

/// This thread is a preload or backlog worker whose build nobody waits for (yet).
fn build_is_backlog_only() -> bool {
    BUILDING.with(|b| b.borrow().as_ref().is_some_and(|build| {
        build.demand.lock().unwrap().preload_thread != 0 && !build.wanted.load(Ordering::Acquire)
    }))
}

/// `f(0)` .. `f(count - 1)` on this thread and up to `width - 1` scoped helpers of their own (a PSO
/// worker's stack, this thread's priority, building for this thread's pipeline), in order. Helpers
/// that cannot be started leave their share to the others.
pub(in crate::hle::d3d12x) fn build_scoped<T: Send>(count: usize, width: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..count).map(|_| None).collect());
    let drain = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= count { return }
        let built = f(i);
        results.lock().unwrap()[i] = Some(built);
    };
    let parent = BUILDING.with(|b| b.borrow().clone());
    let parent_restoring = RESTORING.with(|r| r.borrow().clone());
    let priority = unsafe { GetThreadPriority(GetCurrentThread()) };
    std::thread::scope(|scope| {
        for _ in 1..width.min(count) {
            let (parent, parent_restoring, drain) = (parent.clone(), parent_restoring.clone(), &drain);
            let helper = std::thread::Builder::new().name("ucl-pso-piece".into()).stack_size(64 << 20).spawn_scoped(scope, move || {
                disable_ecoqos_for_worker_thread();
                unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                BUILDING.with(|b| *b.borrow_mut() = parent);
                RESTORING.with(|r| *r.borrow_mut() = parent_restoring);
                drain();
            });
            if helper.is_err() { break }
        }
        drain();
    });
    results.into_inner().unwrap().into_iter().map(|r| r.expect("every piece is built once")).collect()
}

/// The pieces of a program nobody has taken yet, and where the built ones go.
pub(super) struct Pieces {
    pub(super) jobs: Mutex<Vec<(usize, Job)>>,
    pub(super) built: mpsc::Sender<(usize, usize)>,
    /// the pipeline they belong to: the title waiting for it waits for them too
    pub(super) parent: Option<Arc<Build>>,
    /// active restoration attempt when rebuilding a split program
    pub(super) parent_restoring: Option<Arc<restoration::RestorationAttempt>>,
}

impl Pieces {
    /// Build one on this thread. False: none was left.
    fn build_one(&self) -> bool {
        let job = self.jobs.lock().unwrap().pop();
        let Some((i, job)) = job else { return false };
        let _ = self.built.send((i, run_job(job)));
        true
    }

    fn any_left(&self) -> bool {
        !self.jobs.lock().unwrap().is_empty()
    }
}

/// Registers a `NORMAL`-pool helper thread on `parent.demand.helper_threads` so wanted/blocking
/// piece builds run at `THREAD_PRIORITY_NORMAL` (including mid-piece promotion) and restore to
/// `THREAD_PRIORITY_BELOW_NORMAL` on exit.
struct HelperPriorityGuard<'a> {
    parent: &'a Build,
    tid: u32,
}

impl<'a> HelperPriorityGuard<'a> {
    fn enter(parent: Option<&'a Arc<Build>>) -> Option<Self> {
        if !is_normal_pool() || !normal_below_normal_enabled() {
            return None;
        }
        let parent = parent?;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_NORMAL};
        let tid = unsafe { GetCurrentThreadId() };
        let mut d = parent.demand.lock().unwrap();
        d.helper_threads.push(tid);
        if parent.wanted.load(Ordering::Acquire) {
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
        }
        Some(Self { parent, tid })
    }
}

impl Drop for HelperPriorityGuard<'_> {
    fn drop(&mut self) {
        let mut d = self.parent.demand.lock().unwrap();
        if let Some(pos) = d.helper_threads.iter().position(|&t| t == self.tid) {
            d.helper_threads.swap_remove(pos);
        }
        set_normal_worker_priority();
    }
}

/// A worker's help with `pieces`, until none is left or a build one of the title's threads stands
/// still for is queued: then this goes back to the queue behind it.
pub(super) fn queue_helper(q: &'static BuildQueue, pieces: Arc<Pieces>) {
    let parent = pieces.parent.clone();
    let restoring_blocking = pieces.parent_restoring.as_ref().is_some_and(|a| a.is_blocked());
    let ticket = acquire_exec_ticket();
    let work = Box::new(move || {
        let _ticket = ticket;
        let before = BUILDING.with(|b| b.replace(pieces.parent.clone()));
        let restore = RestoreBuilding(before);
        let before_restoring = RESTORING.with(|r| r.replace(pieces.parent_restoring.clone()));
        let restore_restoring = RestoreRestoring(before_restoring);
        let _prio = HelperPriorityGuard::enter(pieces.parent.as_ref());
        while pieces.build_one() {
            // (a reserved worker goes when nobody stands still for this program any more)
            let reserved = POOL.get().is_some_and(|pool| std::ptr::eq(pool, &RESERVED));
            let ours = !reserved
                || pieces.parent.as_ref().is_some_and(|b| b.blocks())
                || pieces.parent_restoring.as_ref().is_some_and(|a| a.is_blocked());
            if !ours || q.any_ready(Priority::Blocking) {
                break;
            }
        }
        drop(_prio);
        drop(restore_restoring);
        drop(restore);
        if pieces.any_left() {
            queue_helper(q, pieces);
        }
    });
    let Some(parent) = parent else {
        let priority = if restoring_blocking { Priority::Blocking } else { Priority::BoundSoon };
        let _ = q.submit(priority, work);
        return;
    };
    // (under the lock: a thread that starts to wait sees the helper here, or is seen)
    let mut helpers = parent.helpers.lock().unwrap();
    let priority = if parent.blocks() { Priority::Blocking } else { Priority::BoundSoon };
    let job = q.submit(priority, work);
    helpers.retain(|job| job.status() == super::super::build_queue::JobStatus::Queued);
    helpers.extend(job);
}

/// The caller also drains its batch. Multiple workers can therefore build
/// different chains without ever waiting for a free worker to start a piece.
/// A preload or backlog worker's build nobody waits for builds its pieces on threads of its own,
/// as many as the commit left allows (`real::piece_builds_at_once`, `largest`: the biggest
/// piece's DXIL): helpers from the queue would go to the workers whose builds binds wait for,
/// ahead of them, and on its one thread a retail title's preloaded split programs were built a
/// piece at a time.
pub(in crate::hle::d3d12x) fn build_pieces(jobs: Vec<Job>, largest: usize) -> Vec<usize> {
    let count = jobs.len();
    if build_is_backlog_only() {
        let width = super::super::real::piece_builds_at_once(count, largest);
        let jobs = Mutex::new(jobs.into_iter().map(Some).collect::<Vec<_>>());
        return build_scoped(count, width, |i| {
            let job = jobs.lock().unwrap()[i].take();
            job.map_or(0, run_job)
        });
    }
    let (built, recv) = mpsc::channel();
    // Reverse on push so `Pieces::build_one` (`Vec::pop`) starts index `0` first, matching
    // `build_scoped` and honoring LPT (largest-piece-first) ordering from `dispatch_chain::build`.
    let pieces = Arc::new(Pieces {
        jobs: Mutex::new(jobs.into_iter().enumerate().rev().collect()),
        built,
        parent: BUILDING.with(|b| b.borrow().clone()),
        parent_restoring: RESTORING.with(|r| r.borrow().clone()),
    });
    let width = super::super::real::piece_builds_at_once(count, largest);
    if width > 1 {
        let _ = start_normal_workers();
    }
    let _parked = parked_for_pieces();
    for _ in 1..width {
        queue_helper(queue(), pieces.clone());
    }
    while pieces.build_one() {}
    drop(pieces);
    let mut results = vec![0; count];
    for (i, result) in recv.iter().take(count) { results[i] = result; }
    results
}

/// Only a fixed tag may reach the log. Unrecognised or remapped caller files are safe.
fn slow_foreground_message(
    elapsed: std::time::Duration,
    caller_file: &str,
    ids: impl FnOnce() -> (u32, u64),
) -> Option<String> {
    if elapsed < std::time::Duration::from_millis(250) {
        return None;
    }
    let caller = match caller_file.rsplit(['/', '\\']).next() {
        Some("quad_mask_variant.rs") => "quad",
        Some("remap_fallback.rs") => "remap",
        _ => "other",
    };
    let (waiter_tid, seq) = ids();
    let drv_seq = if seq == 0 { "unknown".to_owned() } else { seq.to_string() };
    Some(format!(
        "D3D12.X: slow foreground PSO build elapsed_ms={} waiter_tid={waiter_tid} drv_seq={drv_seq} caller={caller}",
        elapsed.as_millis()
    ))
}

/// Run one demanded auxiliary pipeline build on the foreground worker queue and wait for it.
/// Unlike `build_pieces`, the caller never drains or executes the job itself.
#[track_caller]
pub(in crate::hle::d3d12x) fn build_foreground(job: Job) -> usize {
    if should_seal_new_schedule_for_cutoff(is_warm_cutoff()) {
        drop(job);
        return 0;
    }
    let build = Arc::new(Build::new(job, false));
    // Caller wall time from requesting the build through completion, including queueing.
    let start = std::time::Instant::now();
    let (result, elapsed) = {
        let _want = build.want_guard();
        schedule(&build, Priority::Blocking, false, None);
        let _held = Held::new();
        let _stall = crate::stall::span(crate::stall::StallKind::PipelineWait);
        let mut done = build.done.lock().unwrap();
        while !*done {
            done = build.cv.wait(done).unwrap();
        }
        (build.real.load(Ordering::Acquire), start.elapsed())
    };
    // Report after dropping the completion lock and all demand and wait guards.
    if let Some(line) = slow_foreground_message(elapsed, std::panic::Location::caller().file(), || {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        (tid, build.timeline.driver_seq())
    }) {
        crate::xlog_info!("{line}");
    }
    result
}

#[cfg(all(test, feature = "t-d3d12x-bind-pso"))]
#[test]
fn foreground_message_filters_short_builds_and_discloses_only_known_tags() {
    use std::time::Duration;

    assert!(slow_foreground_message(Duration::from_micros(249_999), "quad_mask_variant.rs", || {
        panic!("no id lookup for a short build")
    }).is_none());
    for (file, ms, seq, expected) in [
        (r"private\quad_mask_variant.rs", 250, 42, "drv_seq=42 caller=quad"),
        ("private/remap_fallback.rs", 1450, 0, "drv_seq=unknown caller=remap"),
        ("private/other_quad_mask_variant.rs", 300, 7, "drv_seq=7 caller=other"),
    ] {
        let message = slow_foreground_message(Duration::from_millis(ms), file, || (17, seq)).unwrap();
        assert_eq!(message, format!("D3D12.X: slow foreground PSO build elapsed_ms={ms} waiter_tid=17 {expected}"));
    }
}

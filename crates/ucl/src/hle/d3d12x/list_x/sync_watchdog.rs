//! GPU sync watchdog, queue progress tracking, and causal sync diagnostics.
use super::*;

/// Bounded wait timeout for Wait32BitValueX / Wait64BitValueX so an unsatisfied wait never hangs.
/// Overridable via `UCL_WAIT_TIMEOUT_MS` for diagnostics.
const WAIT_TIMEOUT: Duration = Duration::from_secs(2);

/// Watchdog timeout for GPU `queue.Wait` so a genuinely hung GPU cycle never triggers a 30 s
/// hang, while giving heavy initial 3D frames (>1 s of dispatches) plenty of room to finish
/// cleanly without prematurely breaking synchronization. Overridable via `UCL_GPU_WAIT_TIMEOUT_MS`
/// for diagnostics.
const GPU_WAIT_WATCHDOG_TIMEOUT: Duration = Duration::from_millis(5000);

/// Maximum wall-clock duration without shader compile progress that `pso_async::title_held()`
/// (pipeline builds or `pc_call`) may hold back an armed GPU `queue.Wait`'s watchdog clock
/// (`armed_at`). While `pso_async::build_completions()` keeps advancing at least once per
/// `GPU_WAIT_HELD_CAP`, `armed_at` keeps resetting up to `GPU_WAIT_HELD_CEILING`; after either
/// `GPU_WAIT_HELD_CAP` with zero completions or `GPU_WAIT_HELD_CEILING` total wait age, `armed_at`
/// stops being reset and the watchdog dumps `edges_of`, sync trace, and compile summary once even
/// while `title_held` remains true, so a driver wedge can never silence the watchdog forever.
/// Overridable via `UCL_GPU_WAIT_HELD_CAP_MS`.
pub(super) const GPU_WAIT_HELD_CAP: Duration = Duration::from_secs(60);

/// Absolute upper bound on how long `pso_async::title_held()` may extend an armed GPU
/// `queue.Wait`'s watchdog clock during gameplay / idle phases even while shader builds keep
/// making progress. Overridable via `UCL_GPU_WAIT_HELD_CEILING_MS` (default 300 s).
pub(super) const GPU_WAIT_HELD_CEILING: Duration = Duration::from_secs(300);

/// Absolute upper bound during `CompilePhase::BulkCompile` when cold multi-minute huge shaders
/// compile back-to-back while the compile progress overlay is visible (default 900 s = 15 min).
/// Explicit `UCL_GPU_WAIT_HELD_CEILING_MS` overrides both phases.
pub(super) const GPU_WAIT_BULK_HELD_CEILING: Duration = Duration::from_secs(900);

pub(super) fn wait_timeout() -> Duration {
    static T: OnceLock<Duration> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("UCL_WAIT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
            .unwrap_or(WAIT_TIMEOUT)
    })
}

pub(super) fn gpu_wait_watchdog_timeout() -> Duration {
    static T: OnceLock<Duration> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("UCL_GPU_WAIT_TIMEOUT_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
            .unwrap_or(GPU_WAIT_WATCHDOG_TIMEOUT)
    })
}

pub(super) fn parse_gpu_wait_held_cap(raw: Option<&str>) -> Duration {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(GPU_WAIT_HELD_CAP)
}

fn gpu_wait_held_cap() -> Duration {
    static CAP: OnceLock<Duration> = OnceLock::new();
    *CAP.get_or_init(|| parse_gpu_wait_held_cap(std::env::var("UCL_GPU_WAIT_HELD_CAP_MS").ok().as_deref()))
}

#[cfg(test)]
pub(super) fn parse_gpu_wait_held_ceiling(raw: Option<&str>) -> Duration {
    parse_gpu_wait_held_ceiling_for_phase(raw, false)
}

pub(super) fn parse_gpu_wait_held_ceiling_for_phase(raw: Option<&str>, bulk: bool) -> Duration {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(if bulk { GPU_WAIT_BULK_HELD_CEILING } else { GPU_WAIT_HELD_CEILING })
}

fn gpu_wait_held_ceiling_env_raw() -> Option<&'static str> {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::var("UCL_GPU_WAIT_HELD_CEILING_MS").ok())
        .as_deref()
}

#[cfg(test)]
fn gpu_wait_held_ceiling() -> Duration {
    gpu_wait_held_ceiling_for_phase(false)
}

fn gpu_wait_held_ceiling_for_phase(bulk: bool) -> Duration {
    parse_gpu_wait_held_ceiling_for_phase(gpu_wait_held_ceiling_env_raw(), bulk)
}

/// Recent `Write32/64BitValue*` call for timeout diagnostics.
#[derive(Clone, Copy)]
pub(super) struct WriteTraceEntry {
    pub(super) va: u64,
    pub(super) value: u64,
    pub(super) flags: u32,
    pub(super) list_type: i32,
    pub(super) what: &'static str,
}

pub(super) struct WriteTraceRing {
    pub(super) entries: [Option<WriteTraceEntry>; 32],
    pub(super) next: usize,
    pub(super) total: u64,
}

impl WriteTraceRing {
    pub(super) const fn new() -> Self {
        Self { entries: [None; 32], next: 0, total: 0 }
    }

    pub(super) fn push(&mut self, e: WriteTraceEntry) {
        self.entries[self.next] = Some(e);
        self.next = (self.next + 1) % self.entries.len();
        self.total += 1;
    }

    pub(super) fn snapshot(&self) -> (u64, Vec<WriteTraceEntry>) {
        let mut out = Vec::with_capacity(self.entries.len());
        for i in 0..self.entries.len() {
            let idx = (self.next + i) % self.entries.len();
            if let Some(e) = self.entries[idx] {
                out.push(e);
            }
        }
        (self.total, out)
    }
}

pub(super) static WRITE_TRACE: Mutex<WriteTraceRing> = Mutex::new(WriteTraceRing::new());

pub(super) fn record_write_trace(list: *mut c_void, va: u64, value: u64, flags: u32, what: &'static str) {
    let ty = LISTS.tracked_type(list as usize).map_or(-1, |t| t.0);
    WRITE_TRACE.lock().unwrap().push(WriteTraceEntry { va, value, flags, list_type: ty, what });
}

static SYNC_STATE_TRACING: AtomicBool = AtomicBool::new(false);

/// Enable recording-level causal detail only when at least one scheduled sync dump will use it.
pub fn enable_sync_state_tracing() {
    SYNC_STATE_TRACING.store(true, Ordering::Release);
}

#[inline]
pub(super) fn sync_state_tracing() -> bool {
    SYNC_STATE_TRACING.load(Ordering::Acquire)
}

/// What became of a recording of a PC list that recorded a `Write64BitValue*`: when it was last
/// executed, and the Reset or Release that ended it (the sync-state dump; a cell recorded and
/// never submitted names its list).
#[derive(Default, Clone, Copy)]
pub(super) struct ListTrace {
    pub(super) executed: Option<Instant>,
    pub(super) reset: Option<Instant>,
    pub(super) released: Option<Instant>,
}

#[derive(Clone, Copy)]
pub(super) enum ListEvent {
    Executed,
    Reset,
    Released,
}

/// Notes `event` on the recording `list` has open, when it recorded a `Write64BitValue*`. A Reset
/// or a Release ends the recording: what comes to the list (or its address) after is another's.
pub(super) fn trace_list(list: usize, event: ListEvent) {
    if !sync_state_tracing() {
        return;
    }
    let t = LISTS
        .with_if_present(list, |state| match event {
            ListEvent::Executed => state.write64_trace.clone(),
            ListEvent::Reset | ListEvent::Released => state.write64_trace.take(),
        })
        .flatten();
    if let Some(t) = t {
        mark_trace(&t, event);
    }
}

pub(super) fn mark_trace(trace: &Mutex<ListTrace>, event: ListEvent) {
    let mut trace = trace.lock().unwrap();
    let at = Some(Instant::now());
    match event {
        ListEvent::Executed => trace.executed = at,
        ListEvent::Reset => trace.reset = at,
        ListEvent::Released => trace.released = at,
    }
}

/// `by <list> <age> ms ago (executed …, reset …, released …)`: each as its time after the
/// recording `t`, or `no` when it has not come to it.
fn recording_trace(list: usize, at: Instant, t: &Mutex<ListTrace>) -> String {
    let Ok(t) = t.try_lock().map(|t| *t) else { return format!("by {list:#x} {} ms ago", at.elapsed().as_millis()) };
    let after = |e: Option<Instant>| e.map_or("no".to_string(), |e| format!("+{} ms", e.saturating_duration_since(at).as_millis()));
    format!("by {list:#x} {} ms ago (executed {}, reset {}, released {})", at.elapsed().as_millis(), after(t.executed), after(t.reset), after(t.released))
}

static SYNC_WATCHDOG_WAKE: OnceLock<(Mutex<()>, Condvar)> = OnceLock::new();

static QUEUE_IDS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// A `queue.Wait` UCL itself put on a queue (sparse uploads and readbacks, texture page
/// mappings). These are not in `SYNC_GRAPH`; the GPU wait watchdog lists the unmet ones, so a
/// producer queue that stands behind one of them shows in the log.
pub(super) struct InternalWait {
    pub(super) what: &'static str,
    /// the cell's address for a bridged `Wait64BitValueX` (0: not one)
    pub(super) va: u64,
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) at: Instant,
}

/// queue → its private progress fence, the submits signalled on it, and when each of the
/// last ones was signalled (diagnostic: how far behind a queue is, and since when)
struct Progress {
    fence: ID3D12Fence,
    submitted: u64,
    recent: std::collections::VecDeque<(u64, Instant)>,
    /// the value the fence had when it was last looked at (not the one a removed device gives)
    done: u64,
    last: Instant,
}

impl Progress {
    fn look(&mut self) {
        let done = unsafe { super::super::real::fence_completed(&self.fence) };
        if done != u64::MAX {
            self.done = done;
        }
        while self.recent.front().is_some_and(|&(n, _)| n <= self.done) {
            self.recent.pop_front();
        }
    }
}

unsafe impl Send for Progress {}

static PROGRESS: Mutex<Option<HashMap<usize, Progress>>> = Mutex::new(None);

/// After a submit to `queue`: a Signal of its private progress fence.
pub(in crate::hle::d3d12x) unsafe fn note_submitted(queue: *mut c_void) {
    if queue.is_null() {
        return;
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let mut g = PROGRESS.lock().unwrap();
    let m = g.get_or_insert_with(HashMap::new);
    if !m.contains_key(&(queue as usize)) {
        let mut dev: Option<ID3D12Device> = None;
        if q.GetDevice(&mut dev).is_err() {
            return;
        }
        let Some(dev) = dev else { return };
        let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return };
        m.insert(queue as usize, Progress { fence, submitted: 0, recent: Default::default(), done: 0, last: Instant::now() });
    }
    let p = m.get_mut(&(queue as usize)).unwrap();
    p.submitted += 1;
    p.last = Instant::now();
    if super::super::real::native_queue_signal(q, &p.fence, p.submitted).is_ok() {
        p.recent.push_back((p.submitted, Instant::now()));
        while p.recent.len() > 4096 {
            p.recent.pop_front();
        }
    }
}

/// `q<id> <done>/<submitted> submits, the last <ms> ms ago` for every queue, and for one behind
/// `(oldest unfinished for <ms> ms)`. At a device removal `done` is what was seen last.
pub(in crate::hle::d3d12x) fn progress_summary() -> String {
    // (a submit's Signal is made with the lock held: one that stands in the driver keeps it)
    let Some(mut g) = (0..50).find_map(|_| PROGRESS.try_lock().map_err(|_| std::thread::sleep(Duration::from_millis(2))).ok()) else {
        return "not known (a submit has hold of them)".into();
    };
    let mut rows: Vec<String> = g
        .iter_mut()
        .flat_map(|m| m.iter_mut())
        .map(|(&q, p)| {
            p.look();
            let behind = p.recent.front().map_or(String::new(), |&(_, t)| format!(" (oldest unfinished for {} ms)", t.elapsed().as_millis()));
            format!("q{} {}/{} submits, the last {} ms ago{behind}", queue_id(q), p.done, p.submitted, p.last.elapsed().as_millis())
        })
        .collect();
    drop(g);
    if rows.is_empty() {
        return "none has a submit".into();
    }
    rows.sort();
    rows.join(", ")
}

/// For the watch thread (`watch`), ten times a second: how far each queue the title submitted to has
/// come, and one line of it when no submit has come for 5 s although there were some: whether the GPU
/// or the title stands.
pub(in crate::hle::d3d12x) fn watch_queues() {
    /// submits in all when that was last logged
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        /// looks in a row at which a submit had hold of `PROGRESS`
        static HELD: AtomicU64 = AtomicU64::new(0);
        let Ok(mut g) = PROGRESS.try_lock() else {
            if HELD.fetch_add(1, Ordering::Relaxed) + 1 == 50 {
                crate::xlog_warn!("D3D12.X: a submit's Signal of its queue has not returned for 5 s: how far the queues are is not known");
            }
            return;
        };
        HELD.store(0, Ordering::Relaxed);
        let Some(m) = g.as_mut() else { return };
        m.values_mut().for_each(Progress::look);
        let submits = m.values().map(|p| p.submitted).sum();
        if m.values().any(|p| p.last.elapsed() < Duration::from_secs(5)) || SAID.swap(submits, Ordering::Relaxed) == submits {
            return;
        }
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: no submit for 5 s (#{n}); queues: {}", progress_summary());
    }
}

/// Diagnostic: the wait-for edges of the sync graph, one per GPU wait not yet met: who waits
/// for which value of which cell (or title fence), and which submitted signal (queue, its
/// place among that queue's calls) will meet it. A wait for a value no signal has been submitted
/// for says what was recorded instead.
fn edges_summary() -> String {
    let g = SYNC_GRAPH.lock().unwrap();
    g.as_ref().map_or("none".into(), edges_of)
}

fn edges_of(graph: &SyncGraph) -> String {
    let mut rows: Vec<String> = Vec::new();
    for (&va, cell) in &graph.cells {
        let done = cell.fence.as_ref().map_or(0, |f| unsafe { super::super::real::fence_completed(f) });
        for aw in &cell.armed_waits {
            if aw.val <= done {
                continue;
            }
            let met = cell.submitted_signals.iter().find(|s| s.val >= aw.val);
            let by = match met {
                Some(s) => format!("q{}@{} (signal {:#x})", queue_id(s.queue), s.seq, s.val),
                None => format!("none submitted (recorded up to {:#x}, submitted up to {:#x} by {:?})", cell.recorded_max, cell.submitted_max, cell.submitted_queue.map(queue_id)),
            };
            rows.push(format!("q{}@{} waits {va:#x} >= {:#x} (done {done:#x}) <- {by}", queue_id(aw.waiting_queue), aw.wait_seq, aw.val));
        }
    }
    for (&f, tf) in &graph.title_fences {
        for &(val, q, seq) in &tf.waits {
            let met = tf.signals.iter().find(|s| s.val >= val);
            let by = match met {
                Some(s) => format!("q{}@{} (signal {:#x})", queue_id(s.queue), s.seq, s.val),
                None => "none submitted".to_string(),
            };
            rows.push(format!("q{}@{seq} waits title fence {f:#x} >= {val:#x} <- {by}", queue_id(q)));
        }
    }
    rows.extend(super::super::deferred_queue::held_edges(queue_id));
    rows.sort();
    let n = rows.len();
    rows.truncate(140);
    format!("{n} waits: {}", rows.join("; "))
}

/// `queue` was made to wait for the fence of the cell at `va` to reach `value` (a bridged
/// `Wait64BitValueX`): listed with UCL's own waits while it is unmet, whatever the sync graph
/// has done with it since.
pub(super) fn note_cell_wait(queue: usize, va: u64, fence: &ID3D12Fence, value: u64) {
    let mut g = INTERNAL_WAITS.lock().unwrap();
    let waits = g.get_or_insert_with(HashMap::new).entry(queue).or_default();
    waits.retain(|w| unsafe { super::super::real::fence_completed(&w.fence) } < w.value);
    waits.push(InternalWait { what: "Wait64 cell", va, fence: fence.clone(), value, at: Instant::now() });
}

pub(super) static INTERNAL_WAITS: Mutex<Option<HashMap<usize, Vec<InternalWait>>>> = Mutex::new(None);

/// `queue` was made to wait for `fence` >= `value` by UCL (`what` says for what).
pub(in crate::hle::d3d12x) fn note_internal_wait(queue: usize, what: &'static str, fence: &ID3D12Fence, value: u64) {
    let mut g = INTERNAL_WAITS.lock().unwrap();
    let waits = g.get_or_insert_with(HashMap::new).entry(queue).or_default();
    waits.retain(|w| unsafe { super::super::real::fence_completed(&w.fence) } < w.value);
    waits.push(InternalWait { what, va: 0, fence: fence.clone(), value, at: Instant::now() });
}

/// The internal waits not yet met: `q<id>: <what> >= <value> (done <completed>, <age> ms)`.
pub(super) fn internal_waits_summary() -> String {
    let unmet: Vec<(usize, String)> = {
        let g = INTERNAL_WAITS.lock().unwrap();
        g.iter()
            .flat_map(|m| m.iter())
            .flat_map(|(&q, waits)| waits.iter().map(move |w| (q, w)))
            .filter_map(|(q, w)| {
                let done = unsafe { super::super::real::fence_completed(&w.fence) };
                let what = if w.va != 0 { format!("{} {:#x}", w.what, w.va) } else { w.what.to_string() };
                (done < w.value).then(|| (q, format!("{what} >= {:#x} (done {done:#x}, {} ms)", w.value, w.at.elapsed().as_millis())))
            })
            .collect()
    };
    if unmet.is_empty() {
        return "none".into();
    }
    unmet.into_iter().map(|(q, s)| format!("q{}: {s}", queue_id(q))).collect::<Vec<_>>().join(", ")
}

/// The `Wait64BitValueX` cells not yet at their highest recorded value, or with armed GPU waits:
/// `rec` above `sub` with nothing armed is a list that writes the value, recorded and never
/// submitted (its submitting thread is held). `try_lock`: a dump can come while a submitting
/// thread holds the graph. (@GreemSC's diagnostic, from #2244's review.)
pub(super) fn cells_behind_summary() -> String {
    let mut parts = Vec::new();
    if let Ok(g) = SYNC_GRAPH.try_lock() {
        for (&va, c) in g.iter().flat_map(|gr| gr.cells.iter()) {
            let done = c.fence.as_ref().map_or(0, |f| unsafe { f.GetCompletedValue() });
            if c.armed_waits.is_empty() && done >= c.recorded_max {
                continue;
            }
            // (the title can decommit the cell's page at any moment: a read that cannot fault)
            let mut v = 0u64;
            let mem = if unsafe { crate::hle::dstorage::read_own(va as usize, &mut v as *mut u64 as *mut u8, 8) } { format!("{v:#x}") } else { "unreadable".into() };
            let armed: Vec<String> = c.armed_waits.iter().map(|a| format!("{:#x}@q{} {} ms", a.val, queue_id(a.waiting_queue), a.first_armed_at.elapsed().as_millis())).collect();
            parts.push(format!(
                "{va:#x}: mem {mem} done {done:#x} sub {:#x}@q{:?} rec {:#x}{} cpu {:#x}{} armed [{}]",
                c.submitted_max,
                c.submitted_queue.map(queue_id),
                c.recorded_max,
                c.recorded_by.as_ref().map_or(String::new(), |(l, at, t)| format!(" {}", recording_trace(*l, *at, t))),
                c.cpu_signaled_max,
                if c.non_monotonic { " non-monotonic" } else { "" },
                armed.join(", ")
            ));
        }
    } else {
        parts.push("(sync graph locked)".into());
    }
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join("; ")
    }
}

/// What the GPU wait watchdog logs at a time-out, logged on request (`UCL_THREAD_DUMP_AT`), so a
/// title that stops with no time-out shows whether a fence or a queue is behind, and which
/// `Wait64BitValueX` cells are behind what was recorded for them. On a thread of its own: a lock
/// the stall holds does not hold up the next thread dump.
pub fn log_sync_state(at: &str) {
    let at = at.to_string();
    let _ = std::thread::Builder::new().name("ucl-sync-state".into()).spawn(move || {
        crate::xlog_info!("D3D12.X: sync state at {at}: pending title ID3D12Fences: {}", super::super::fence_x::pending_summary());
        crate::xlog_info!("D3D12.X: sync state at {at}: UCL's own queue waits unmet: {}", internal_waits_summary());
        crate::xlog_info!("D3D12.X: sync state at {at}: {} GPU waits armed", ARMED_GPU_WAITS.load(Ordering::Acquire));
        crate::xlog_info!("D3D12.X: sync state at {at}: Wait64 cells behind: {}", cells_behind_summary());
        if super::super::deferred_queue::enabled() {
            let held = super::super::deferred_queue::held_edges(queue_id);
            crate::xlog_info!(
                "D3D12.X: sync state at {at}: deferred waits: {} ({})",
                super::super::deferred_queue::stats_summary(),
                if held.is_empty() { "none".to_string() } else { held.join("; ") }
            );
        }
    });
}

/// Diagnostic (`UCL_SYNC_TRACE=1`): the last sync events in the order UCL made them.
static SYNC_TRACE: Mutex<std::collections::VecDeque<(u64, String)>> = Mutex::new(std::collections::VecDeque::new());

fn sync_trace_on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("UCL_SYNC_TRACE").is_ok_and(|v| v.trim() == "1"));
    *ON
}

pub(super) fn sync_trace(what: impl FnOnce() -> String) {
    if !sync_trace_on() {
        return;
    }
    static T0: LazyLock<Instant> = LazyLock::new(Instant::now);
    let t = T0.elapsed().as_micros() as u64;
    let w = what();
    let mut g = SYNC_TRACE.lock().unwrap();
    if g.len() >= 1500 {
        g.pop_front();
    }
    g.push_back((t, w));
}

/// Log the ring (`why`), `times` times in all for each reason's counter.
pub(super) fn dump_sync_trace(why: &str, n: &AtomicU64, times: u64) {
    if !sync_trace_on() || n.fetch_add(1, Ordering::Relaxed) >= times {
        return;
    }
    let g = SYNC_TRACE.lock().unwrap();
    let last = g.back().map_or(0, |e| e.0);
    crate::xlog_warn!("SYNC TRACE ({why}): {} events, the last at 0:", g.len());
    for (t, w) in g.iter() {
        crate::xlog_warn!("SYNC {:>9.3} {w}", (*t as f64 - last as f64) / 1000.0);
    }
}

pub(in crate::hle::d3d12x) fn queue_id(q: usize) -> usize {
    let mut g = QUEUE_IDS.lock().unwrap();
    if let Some(pos) = g.iter().position(|&x| x == q) {
        pos
    } else {
        let id = g.len();
        g.push(q);
        id
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaitWatchdogStep {
    /// First tick where this wait exceeded `held_cap` while `title_held()` was true: dump
    /// `edges_of` and `dump_sync_trace` once even while `title_held()` remains true.
    dump_held_cap: bool,
    /// Wait exceeded `timeout` without `title_held()` extending it past `held_cap`.
    expired: bool,
}

fn wait_held_still_extending(
    aw: &ArmedGpuWait,
    now: Instant,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
) -> bool {
    let last_progress_at = if completions > aw.last_completions { now } else { aw.last_progress_at };
    now.saturating_duration_since(last_progress_at) < held_cap
        && now.saturating_duration_since(aw.first_armed_at) < held_ceiling
}

/// Evaluate one watchdog tick for an armed GPU wait at `now`.
///
/// While `held` (`pso_async::title_held()`) is true, `armed_at` is refreshed only while:
/// - time since the latest compile completion (`last_progress_at`) stays strictly below `held_cap`, AND
/// - total wait age since `first_armed_at` stays strictly below `held_ceiling`.
/// Once either bound is reached, `armed_at` stops resetting and `dump_held_cap` fires once so a
/// driver wedge inside `pc_call()` or stalled compiles can never silence the watchdog indefinitely.
fn wait_watchdog_step(
    aw: &mut ArmedGpuWait,
    held: bool,
    now: Instant,
    timeout: Duration,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
) -> WaitWatchdogStep {
    let mut dump_held_cap = false;
    if held {
        if completions > aw.last_completions {
            aw.last_completions = completions;
            aw.last_progress_at = now;
        }
        if now.saturating_duration_since(aw.last_progress_at) < held_cap
            && now.saturating_duration_since(aw.first_armed_at) < held_ceiling
        {
            aw.armed_at = now;
        } else if !aw.held_cap_dumped {
            aw.held_cap_dumped = true;
            dump_held_cap = true;
        }
    }
    let expired = now.saturating_duration_since(aw.armed_at) >= timeout;
    WaitWatchdogStep { dump_held_cap, expired }
}

#[cfg(test)]
pub(super) fn wait_expired(aw: &mut ArmedGpuWait, held: bool) -> bool {
    wait_watchdog_step(
        aw,
        held,
        Instant::now(),
        gpu_wait_watchdog_timeout(),
        gpu_wait_held_cap(),
        gpu_wait_held_ceiling(),
        super::super::pso_async::build_completions(),
    )
    .expired
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpiredGpuWait {
    pub(super) val: u64,
    pub(super) waiting_queue: usize,
    pub(super) waiting_queue_ty: i32,
}

#[cfg(test)]
pub(super) fn take_expired_gpu_wait_at(
    cell: &mut SyncCell, held: bool, now: Instant, timeout: Duration, held_cap: Duration,
    held_ceiling: Duration, completions: u64,
) -> (Option<ExpiredGpuWait>, bool) {
    visit_expired_gpu_waits(cell, held, now, timeout, held_cap, held_ceiling, completions, |_, _| {})
}

/// Remove elapsed waits for diagnostics without advancing any fence state. An elapsed wall-clock
/// timeout does not prove that the producer's work completed and must never synthesize completion.
/// Also reports whether any wait crossed `held_cap` / `held_ceiling` while `title_held()` was true
/// for the first time.
pub(super) fn visit_expired_gpu_waits(
    cell: &mut SyncCell,
    held: bool,
    now: Instant,
    timeout: Duration,
    held_cap: Duration,
    held_ceiling: Duration,
    completions: u64,
    mut observe: impl FnMut(&ArmedGpuWait, Option<SubmittedSignal>),
) -> (Option<ExpiredGpuWait>, bool) {
    let mut expired = None;
    let mut dump_held_cap = false;
    let signals = &cell.submitted_signals;
    cell.armed_waits.retain_mut(|aw| {
        let step = wait_watchdog_step(aw, held, now, timeout, held_cap, held_ceiling, completions);
        if step.dump_held_cap {
            dump_held_cap = true;
        }
        if !step.expired {
            return true;
        }
        // The largest value is only the optional CPU release target. Earlier
        // waits on this same address can depend on entirely different queues.
        observe(aw, signals.iter().find(|s| s.val >= aw.val).copied());
        if expired.is_none_or(|old: ExpiredGpuWait| aw.val >= old.val) {
            expired = Some(ExpiredGpuWait {
                val: aw.val,
                waiting_queue: aw.waiting_queue,
                waiting_queue_ty: aw.waiting_queue_ty,
            });
        }
        false
    });
    (expired, dump_held_cap)
}

#[cfg(test)]
pub(super) fn take_expired_gpu_wait(cell: &mut SyncCell, held: bool) -> Option<ExpiredGpuWait> {
    take_expired_gpu_wait_at(
        cell,
        held,
        Instant::now(),
        gpu_wait_watchdog_timeout(),
        gpu_wait_held_cap(),
        gpu_wait_held_ceiling(),
        super::super::pso_async::build_completions(),
    )
    .0
}

/// `UCL_WAIT_TIMEOUT_CONTINUE=1` (off unless set): a wait that times out with no proven producer
/// does not stop the title. The GPU queue wait is released on the CPU (its fence is signalled to
/// the value waited for, nvidia-dev's watchdog before the merge) and a CPU fallback wait goes on;
/// what the title then reads may be stale. Default: the title stops (`stop_for_unresolved_wait`).
pub(super) fn wait_timeout_continues() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wait_timeout_continues_from(std::env::var("UCL_WAIT_TIMEOUT_CONTINUE").ok().as_deref()))
}

pub(super) fn wait_timeout_continues_from(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

/// `UCL_WAIT_TIMEOUT_CONTINUE`: the expired wait at `val` on `cell` counts as signalled on the
/// CPU (a later GPU signal at or below it no longer stands, and a rewind is guarded against);
/// the fence to signal to `val`, if the cell has one.
pub(super) fn release_expired_on_cpu(cell: &mut SyncCell, val: u64) -> Option<ID3D12Fence> {
    cell.cpu_signaled_max = cell.cpu_signaled_max.max(val);
    cell.submitted_signals.retain(|s| s.val > val);
    cell.fence.clone()
}

pub(super) fn stop_for_unresolved_wait(reason: &str) -> ! {
    let message = format!("{reason} – the title is stopped before its remaining GPU submission");
    crate::xlog_error!("{message}");
    super::super::submit_markers::log_wait_timeout_report();
    crate::report::write_final(Some(message));
    super::super::real::end_title(0x8000_4005)
}

pub(in crate::hle::d3d12x) fn wake_sync_watchdog_for_deferred() {
    wake_sync_watchdog();
}

pub(super) fn wake_sync_watchdog() {
    let pair = sync_watchdog_pair(&SYNC_WATCHDOG_WAKE, || {
        let _ = std::thread::Builder::new().name("ucl-sync-watchdog".into()).spawn(|| loop {
            let pair = SYNC_WATCHDOG_WAKE.get().unwrap();
            let Some(guard) = sync_watchdog_sleep_if_idle_with(
                pair,
                &ARMED_GPU_WAITS,
                super::super::deferred_queue::has_held_queues,
                || {},
            ) else {
                continue;
            };
            let _ = pair.1.wait_timeout(guard, Duration::from_millis(50)).unwrap();
            // Sample `title_held()`, active compile progress (`build_completions()` +
            // `GetThreadTimes` CPU ticks of threads inside driver compiles), and compile phase
            // before locking `SYNC_GRAPH` to avoid nesting locks and keep the tick consistent.
            let held = super::super::pso_async::title_held();
            let completions = super::super::pso_async::compile_progress_token();
            let held_cap = gpu_wait_held_cap();
            let bulk = super::super::pso_async::compile_phase()
                == super::super::pso_async::COMPILE_PHASE_BULK_COMPILE;
            let held_ceiling = gpu_wait_held_ceiling_for_phase(bulk);
            let (mut expired, rewinds, held_cap_edges) = {
                let mut g = SYNC_GRAPH.lock().unwrap();
                let now = Instant::now();
                let timeout = gpu_wait_watchdog_timeout();
                // Capture pre-mutation graph edges before `take_expired_gpu_wait_at` removes any
                // wait (including the same-tick held_cap + expiry case).
                static BEFORE: AtomicU64 = AtomicU64::new(0);
                static HELD_CAP_WARNINGS: AtomicU64 = AtomicU64::new(0);
                let mut held_cap_edges = None;
                if let Some(graph) = g.as_ref() {
                    let late = graph.cells.values().any(|c| {
                        let done = c.fence.as_ref().map_or(0, |f| unsafe { super::super::real::fence_completed(f) });
                        c.armed_waits.iter().any(|w| {
                            w.val > done
                                && (!held || !wait_held_still_extending(w, now, held_cap, held_ceiling, completions))
                                && now.saturating_duration_since(w.armed_at) >= timeout
                        })
                    });
                    if late && BEFORE.fetch_add(1, Ordering::Relaxed) < 3 {
                        crate::xlog_warn!("D3D12.X: wait edges before the release: {}", edges_of(graph));
                        static DUMPS: AtomicU64 = AtomicU64::new(0);
                        dump_sync_trace("before the watchdog's release", &DUMPS, 2);
                    }
                    let hitting_held_cap = held
                        && graph.cells.values().any(|c| {
                            let done = c.fence.as_ref().map_or(0, |f| unsafe { super::super::real::fence_completed(f) });
                            c.armed_waits.iter().any(|w| {
                                w.val > done
                                    && !w.held_cap_dumped
                                    && !wait_held_still_extending(w, now, held_cap, held_ceiling, completions)
                            })
                        });
                    if hitting_held_cap && HELD_CAP_WARNINGS.fetch_add(1, Ordering::Relaxed) < 3 {
                        held_cap_edges = Some(edges_of(graph));
                    }
                }
                let mut out = Vec::new();
                let mut rew: Vec<(ID3D12Fence, u64)> = Vec::new();
                let continues = wait_timeout_continues();
                if let Some(graph) = g.as_mut() {
                    for (&va, cell) in graph.cells.iter_mut() {
                        if cell.armed_waits.is_empty() && cell.cpu_signaled_max == 0 {
                            continue;
                        }
                        let completed = unsafe { prune_completed_waits(cell) };
                        if completed == u64::MAX {
                            continue;
                        }
                        // Guard against vkd3d-proton rewinding `fence->virtual_value` when an older
                        // in-flight GPU signal retires after a CPU cycle-break/watchdog signal.
                        if cell.cpu_signaled_max > completed {
                            if let Some(ref f) = cell.fence {
                                rew.push((f.clone(), cell.cpu_signaled_max));
                            }
                        }
                        if cell.armed_waits.is_empty() {
                            continue;
                        }
                        let before = cell.armed_waits.len();
                        let (rec, sub) = (cell.recorded_max, cell.submitted_max);
                        let (expired, _dump_held_cap) = visit_expired_gpu_waits(
                            cell, held, now, timeout, held_cap, held_ceiling, completions,
                            |aw, signal| out.push((aw.first_armed_at, va, aw.val, aw.waiting_queue,
                                aw.waiting_queue_ty, aw.wait_seq, signal, rec, sub, completed)),
                        );
                        let removed = before - cell.armed_waits.len();
                        if removed > 0 {
                            ARMED_GPU_WAITS.fetch_sub(removed, Ordering::AcqRel);
                        }
                        if let Some(expired) = expired {
                            if continues {
                                if let Some(f) = release_expired_on_cpu(cell, expired.val) {
                                    rew.push((f, expired.val));
                                }
                            }
                        }
                    }
                }
                (out, rew, held_cap_edges)
            };
            if let Some(edges) = held_cap_edges {
                static HELD_CAP_DUMPS: AtomicU64 = AtomicU64::new(0);
                crate::xlog_warn!(
                    "D3D12.X: GPU queue.Wait held past {} ms no-progress cap / {} ms ceiling (stopping armed_at reset); wait edges: {}; queues: {}; compiles: {}",
                    held_cap.as_millis(),
                    held_ceiling.as_millis(),
                    edges,
                    progress_summary(),
                    super::super::pso_async::watchdog_compile_summary(),
                );
                dump_sync_trace("held past watchdog cap", &HELD_CAP_DUMPS, 3);
            }
            for (fence, val) in rewinds {
                unsafe {
                    let _ = fence.Signal(val);
                }
                super::super::deferred_queue::note_cpu_signal(fence.as_raw() as usize, val);
            }
            let had_expired = !expired.is_empty();
            if had_expired {
                super::super::indirect_guard::report_now();
            }
            expired.sort_by_key(|e| e.0);
            for &(_, va, val, waiter_q, waiter_ty, seq, signal, rec, sub, done) in expired.iter().take(32) {
                let wq = queue_id(waiter_q);
                let producer = signal.map_or_else(|| "none submitted".into(), |s|
                    format!("q{}@{} signal={:#x}", queue_id(s.queue), s.seq, s.val));
                crate::xlog_error!(
                    "D3D12.X: GPU queue.Wait at {va:#x} >= {val:#x} did not complete within {} ms (waiter=q{wq}@{seq}/ty{waiter_ty}, prod={producer}, recorded={rec:#x}, submitted={sub:#x}, completed={done:#x})",
                    gpu_wait_watchdog_timeout().as_millis()
                );
            }
            if expired.len() > 32 {
                crate::xlog_warn!("D3D12.X: showing oldest 32 of {} expired GPU waits", expired.len());
            }
            if had_expired {
                crate::xlog_warn!("D3D12.X: pending title ID3D12Fences during GPU wait timeout: {}", super::super::fence_x::pending_summary());
                crate::xlog_warn!("D3D12.X: UCL's own queue waits unmet during GPU wait timeout: {}", internal_waits_summary());
                crate::xlog_warn!("D3D12.X: queues during GPU wait timeout: {}", progress_summary());
                crate::xlog_warn!("D3D12.X: shader compiles during GPU wait timeout: {}", super::super::pso_async::watchdog_compile_summary());
                static PRINTED: AtomicU64 = AtomicU64::new(0);
                if PRINTED.fetch_add(1, Ordering::Relaxed) < 3 {
                    crate::xlog_warn!("D3D12.X: wait edges at that time-out: {}", edges_summary());
                }
                if wait_timeout_continues() {
                    crate::xlog_warn!("D3D12.X: UCL_WAIT_TIMEOUT_CONTINUE=1 – the timed-out GPU queue waits were released on the CPU and the title goes on");
                } else {
                    stop_for_unresolved_wait("a GPU queue wait exceeded its watchdog without a graph-proven cycle");
                }
            }
            super::super::deferred_queue::poll_watchdog(
                gpu_wait_watchdog_timeout(),
                held,
                held_cap,
                held_ceiling,
                completions,
                queue_id,
                edges_summary,
            );
        });
    });
    notify_sync_watchdog(pair);
}

/// The watchdog's check for armed waits: none (`armed` is 0) – it sleeps until a
/// `notify_sync_watchdog` and returns `None`; some – the pair's lock, still held. The lock is held
/// from the check until `cv.wait` releases it; `after_check` runs in between (a test's pause).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn sync_watchdog_sleep_if_idle<'a>(
    pair: &'a (Mutex<()>, Condvar),
    armed: &AtomicUsize,
    after_check: impl FnOnce(),
) -> Option<std::sync::MutexGuard<'a, ()>> {
    sync_watchdog_sleep_if_idle_with(pair, armed, || false, after_check)
}

fn sync_watchdog_sleep_if_idle_with<'a>(
    pair: &'a (Mutex<()>, Condvar),
    armed: &AtomicUsize,
    extra_active: impl FnOnce() -> bool,
    after_check: impl FnOnce(),
) -> Option<std::sync::MutexGuard<'a, ()>> {
    let guard = pair.0.lock().unwrap();
    if armed.load(Ordering::Acquire) != 0 || extra_active() {
        return Some(guard);
    }
    after_check();
    let _g = pair.1.wait(guard).unwrap();
    None
}

/// Wake the watchdog after a wait was armed. The notify takes the pair's lock: without it, it can
/// fall between the watchdog's check (still 0) and its `cv.wait`, and the watchdog sleeps with the
/// wait armed and never releases it (the lock is a leaf: the watchdog takes no other lock with it).
pub(super) fn notify_sync_watchdog(pair: &(Mutex<()>, Condvar)) {
    let _g = pair.0.lock().unwrap();
    pair.1.notify_one();
}

/// The watchdog's wake pair. The first call makes it and then starts the thread with `spawn`:
/// the thread may run before `spawn` returns, and it needs the pair first.
pub(super) fn sync_watchdog_pair(wake: &OnceLock<(Mutex<()>, Condvar)>, spawn: impl FnOnce()) -> &(Mutex<()>, Condvar) {
    let mut first = false;
    let pair = wake.get_or_init(|| {
        first = true;
        (Mutex::new(()), Condvar::new())
    });
    if first {
        spawn();
    }
    pair
}

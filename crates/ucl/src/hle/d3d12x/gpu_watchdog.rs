//! What UCL does when a call into the graphics driver does not return or the driver reports an
//! error, and what it was doing when that began.
//!
//! A retail title's world ended twice in a driver error whose cause the log did not hold: the
//! process was killed from outside seconds after the driver's first event, before the device was
//! reported removed, and the second time it then hung half-terminated in the driver for five
//! minutes with the desktop behind it. Three things, all cheap enough to be always on:
//!
//! - a ring of the last draws and dispatches (pipeline, kind, size, frame), written when one is
//!   recorded on a list (an index and two stores) and read only for a report: which programs the
//!   title recorded last (not necessarily submitted, and a list submitted again is not in it twice);
//! - a thread (`ucl-gpu-watch`) that looks for a removed device ten times a second (a title
//!   whose threads all wait submits nothing and would never notice), and times the calls into
//!   the driver that return at once on a working system: an ExecuteCommandLists or a Present that
//!   has not returned after `UCL_GPU_STALL_MS` (2 000) is logged with the ring, again every 5 s
//!   while it lasts, and when it returns. Nothing is held for it: a call that waits for GPU work
//!   another submit brings would wait for ever. A call that took a quarter of a second and
//!   returned is logged too (video memory being paged shows there first);
//! - `UCL_STOP_FILE=<path>`, read by a thread of its own (`ucl-stop-file`) that calls nothing in
//!   the driver: when that file has content the title ends itself in order (`real::end_title`:
//!   its threads suspended, its fences signalled, the queues drained) – a process killed from
//!   outside with GPU work in flight can hang in the driver. A file that begins with `fault` (the
//!   driver reported an error) first gives the driver its time-out to say whether the device is
//!   removed, with the title's command lists held meanwhile; the watch thread's poll then writes
//!   the reason and DRED's report and ends the process.
//!
//! `UCL_GPU_WATCH=0`: no watch thread (the ring is still written, the stop file still read).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------
// the ring
// ---------------------------------------------------------------------------------------

/// draws and dispatches kept (about two frames of a retail title's world)
const RING: usize = 1 << 14;

static AT: AtomicUsize = AtomicUsize::new(0);
static RING_PSO: [AtomicUsize; RING] = [const { AtomicUsize::new(0) }; RING];
/// frame (28 bits) << 36 | work (32 bits) << 4 | kind
static RING_INFO: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];

/// kinds of work in the ring (`gpu_profile::Kind` + 1, then the mesh draws; 4 bits)
pub(super) const MESH: u8 = 6;
pub(super) const INDIRECT_MESH: u8 = 7;
/// a DispatchMesh with a PC pipeline (a translated pass-through one)
pub(super) const PC_MESH: u8 = 8;
pub(super) const DIRECT_MESH: u8 = 9;
pub(super) const INDIRECT_DIRECT_MESH: u8 = 10;

fn kind_name(kind: u8) -> &'static str {
    match kind {
        1 => "Dispatch",
        2 => "ExecuteIndirect (dispatches)",
        3 => "draw",
        4 => "ExecuteIndirect (draws)",
        5 => "ExecuteIndirect with a PC pipeline",
        MESH => "DispatchMesh in two passes",
        INDIRECT_MESH => "ExecuteIndirect (DispatchMesh) in two passes",
        PC_MESH => "DispatchMesh",
        DIRECT_MESH => "DispatchMesh (direct)",
        INDIRECT_DIRECT_MESH => "ExecuteIndirect (DispatchMesh direct)",
        _ => "?",
    }
}

fn dispatches(kind: u8) -> bool {
    kind == 1 || kind == 2
}

/// the product of a size's parts that are not 0 (a dispatch's groups, a draw's vertices x
/// instances, an ExecuteIndirect's largest count), at most `u32::MAX`
fn work_of(size: [u32; 3]) -> u32 {
    size.iter().filter(|&&d| d != 0).fold(1u64, |a, &d| a.saturating_mul(d as u64)).min(u32::MAX as u64) as u32
}

fn pack(kind: u8, work: u32, frame: u64) -> u64 {
    (frame & 0x0FFF_FFFF) << 36 | (work as u64) << 4 | (kind & 15) as u64
}

fn unpack(info: u64) -> (u8, u32, u32) {
    ((info & 15) as u8, (info >> 4) as u32, (info >> 36) as u32)
}

/// A draw or dispatch with pipeline `pso` (the title's handle) is recorded on a list.
pub(super) fn note(pso: usize, kind: u8, size: [u32; 3]) {
    let i = AT.fetch_add(1, Ordering::Relaxed) & (RING - 1);
    RING_PSO[i].store(pso, Ordering::Relaxed);
    RING_INFO[i].store(pack(kind, work_of(size), super::present::activity().0), Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    pso: usize,
    kind: u8,
    work: u32,
    frame: u32,
}

/// the ring, oldest first (entries never written left out)
fn snapshot() -> Vec<Entry> {
    let at = AT.load(Ordering::Relaxed);
    let n = at.min(RING);
    (at - n..at)
        .map(|k| {
            let i = k & (RING - 1);
            let (kind, work, frame) = unpack(RING_INFO[i].load(Ordering::Relaxed));
            Entry { pso: RING_PSO[i].load(Ordering::Relaxed), kind, work, frame }
        })
        .filter(|e| e.kind != 0)
        .collect()
}

/// The lines of a report of `entries` (oldest first): the dispatching pipelines by the groups
/// they were given, the drawing ones by their calls, and the last ones in order. `name`: what is
/// known of a pipeline.
fn summarise(entries: &[Entry], name: impl Fn(usize) -> String) -> Vec<String> {
    if entries.is_empty() {
        return vec!["recorded last: no draw or dispatch recorded yet".into()];
    }
    // (pipeline, kind) → calls, work in all, largest, last frame
    let mut by: std::collections::HashMap<(usize, u8), (u64, u64, u32, u32)> = std::collections::HashMap::new();
    for e in entries {
        let s = by.entry((e.pso, e.kind)).or_default();
        s.0 += 1;
        s.1 += e.work as u64;
        s.2 = s.2.max(e.work);
        s.3 = e.frame;
    }
    let (first, last) = (entries[0].frame, entries[entries.len() - 1].frame);
    let mut lines = vec![format!("recorded last: the last {} draws and dispatches (frames {first} to {last}), {} pipelines", entries.len(), by.len())];
    let mut all: Vec<((usize, u8), (u64, u64, u32, u32))> = by.into_iter().collect();
    // dispatches by the groups given (a program that runs long runs on every one of them),
    // then draws by calls; ties by address, for a stable order
    all.sort_by(|a, b| {
        dispatches(b.0 .1)
            .cmp(&dispatches(a.0 .1))
            .then(if dispatches(a.0 .1) { b.1 .1.cmp(&a.1 .1) } else { b.1 .0.cmp(&a.1 .0) })
            .then(a.0.cmp(&b.0))
    });
    let (mut shown_dispatch, mut shown_draw) = (0, 0);
    for ((pso, kind), (calls, work, largest, frame)) in &all {
        let shown = if dispatches(*kind) { &mut shown_dispatch } else { &mut shown_draw };
        *shown += 1;
        if *shown > if dispatches(*kind) { 24 } else { 12 } {
            continue;
        }
        lines.push(format!("recorded last:   {} {pso:#x} ({}): {calls} calls, {work} in all, largest {largest}, last in frame {frame}", kind_name(*kind), name(*pso)));
    }
    let tail: Vec<String> = entries[entries.len().saturating_sub(24)..].iter().map(|e| format!("{} {:#x} {}", kind_name(e.kind), e.pso, e.work)).collect();
    lines.push(format!("recorded last: the last {} in order: {}", tail.len(), tail.join("; ")));
    lines
}

/// What is known of the pipeline behind the title's handle `pso`: its console shaders (no side
/// effects: a report must not start a pipeline build). Graphics pipelines are in `pso_shaders`
/// only while profiling; DRED's label names them otherwise.
fn pipeline_name(pso: usize) -> String {
    let real = super::pso_async::peek(pso);
    match super::real::pso_shaders(real) {
        Some((cs, 0)) => format!("cs {cs:016x}"),
        Some((vs, ps)) => format!("vs {vs:016x} ps {ps:016x}"),
        None => super::dred::on().then(|| super::dred::label_of(real)).flatten().unwrap_or_else(|| "no console shader known".into()),
    }
}

/// The ring into the log (`why`: what happened), at most once a second.
pub(super) fn report(why: &str) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 1000 {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    crate::xlog_error!("recorded last ({why}):");
    for line in summarise(&snapshot(), pipeline_name) {
        crate::xlog_error!("{line}");
    }
}

// ---------------------------------------------------------------------------------------
// calls into the driver
// ---------------------------------------------------------------------------------------

/// threads whose calls are timed (a title submits from a handful)
const SLOTS: usize = 64;

/// when the thread of slot k entered the driver (`now_ms`; 0: it is not in it)
static SINCE: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static WHAT: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static TID: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// this thread's slot (`usize::MAX`: none yet; `SLOTS`: none left)
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
    /// what this thread waited on UCL's own account since it last entered the driver (`own_wait`)
    static OWN_WAIT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// UCL waited `d` on this thread, maybe inside a call into the driver: a Present submits a list of
/// Windows' own through the title's hooks, where UCL waits for that list's previous submit.
pub(super) fn own_wait(d: Duration) {
    OWN_WAIT.set(OWN_WAIT.get() + d);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Call {
    Execute = 1,
    Present = 2,
}

fn call_name(what: u32) -> &'static str {
    match what {
        1 => "ExecuteCommandLists",
        2 => "Present",
        _ => "a call",
    }
}

/// milliseconds since the first use, never 0
fn now_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// How long ago the watch thread's last poll of the device returned; `None`: no such thread runs.
pub(super) fn poll_age_ms() -> Option<u64> {
    WATCHING.load(Ordering::Acquire).then(|| now_ms().saturating_sub(BEAT.load(Ordering::Relaxed)))
}

/// a call that returned after this long is logged
const SLOW_MS: u64 = 250;

/// The thread is inside a driver call until this is dropped.
pub(super) struct InDriver {
    slot: usize,
    since: u64,
}

/// The calling thread enters `call` (one the driver returns from at once when it works).
pub(super) fn in_driver(call: Call) -> InDriver {
    let slot = SLOT.with(|s| {
        if s.get() == usize::MAX {
            s.set(NEXT_SLOT.fetch_add(1, Ordering::Relaxed).min(SLOTS));
            if s.get() < SLOTS {
                TID[s.get()].store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
            } else {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!("D3D12: {SLOTS} threads have called into the driver – the calls of further threads are not timed");
                }
            }
        }
        s.get()
    });
    // (a call inside a call of the same thread is the outer one's time)
    if slot >= SLOTS || SINCE[slot].load(Ordering::Relaxed) != 0 {
        return InDriver { slot: SLOTS, since: 0 };
    }
    let since = now_ms();
    OWN_WAIT.set(Duration::ZERO);
    WHAT[slot].store(call as u32, Ordering::Relaxed);
    SINCE[slot].store(since, Ordering::Release);
    InDriver { slot, since }
}

impl Drop for InDriver {
    fn drop(&mut self) {
        if self.slot >= SLOTS {
            return;
        }
        SINCE[self.slot].store(0, Ordering::Release);
        let took = now_ms().saturating_sub(self.since);
        if took >= SLOW_MS {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                let own = (OWN_WAIT.get().as_millis() as u64).min(took);
                crate::xlog_warn!(
                    "D3D12: {} took {took} ms: {} ms in the driver, {own} ms of UCL's own wait for a list submitted again ({n} such calls so far)",
                    call_name(WHAT[self.slot].load(Ordering::Relaxed)),
                    took - own
                );
            }
        }
    }
}

/// The call that has been in the driver longest: (milliseconds, which, thread).
fn longest_call(now: u64) -> Option<(u64, u32, u32)> {
    (0..SLOTS)
        .filter_map(|k| {
            let since = SINCE[k].load(Ordering::Acquire);
            (since != 0).then(|| (now.saturating_sub(since), WHAT[k].load(Ordering::Relaxed), TID[k].load(Ordering::Relaxed)))
        })
        .max()
}

/// a stop for a graphics driver error is being handled (`stop_asked`): the title's command lists
/// wait
static HOLD: AtomicBool = AtomicBool::new(false);

/// The title submits command lists: not while a stop for a driver error is being handled.
pub(super) fn wait_while_held() {
    wait_while(&HOLD);
}

/// `wait_while_held` on `hold`. A thread inside a timed call (a submit made from within it)
/// goes on: it would wait on itself.
fn wait_while(hold: &AtomicBool) {
    if !hold.load(Ordering::Acquire) || in_timed_call() {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_warn!("D3D12: a submit is held – a stop for a graphics driver error is being handled");
    }
    while hold.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The calling thread is inside a timed call (`in_driver`).
fn in_timed_call() -> bool {
    let slot = SLOT.with(|s| s.get());
    slot < SLOTS && SINCE[slot].load(Ordering::Relaxed) != 0
}

fn stall_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("UCL_GPU_STALL_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&ms| ms >= 100).unwrap_or(2000))
}

/// A call that stands still, as the watch knows it between polls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stall {
    /// when it entered the driver (`now_ms`; 0: no call stands still)
    since: u64,
    /// when it was last logged
    said: u64,
}

/// What the watch logs after a poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Say {
    Nothing,
    /// a call passed the limit: (ms, which, thread)
    Stalled(u64, u32, u32),
    /// it still has not returned, 5 s after it was last logged: (ms, which, thread)
    Still(u64, u32, u32),
    /// it returned: how long it stood in the driver (ms)
    Returned(u64),
}

/// One poll of the watch: the stall before it, the time, the call in the driver longest
/// (`longest_call`) and the stall time in; the stall after it and what to log out.
fn watch_step(s: Stall, now: u64, longest: Option<(u64, u32, u32)>, limit: u64) -> (Stall, Say) {
    match longest {
        // (the call that stands still is the oldest in the driver until it returns)
        Some((ms, what, tid)) if s.since != 0 && now.saturating_sub(ms) == s.since => {
            if now.saturating_sub(s.said) >= 5000 {
                (Stall { said: now, ..s }, Say::Still(ms, what, tid))
            } else {
                (s, Say::Nothing)
            }
        }
        _ if s.since != 0 => (Stall::default(), Say::Returned(now.saturating_sub(s.since))),
        Some((ms, what, tid)) if ms >= limit => (Stall { since: now.saturating_sub(ms), said: now }, Say::Stalled(ms, what, tid)),
        _ => (s, Say::Nothing),
    }
}

/// the watch thread runs (`UCL_GPU_WATCH` is not 0)
static WATCHING: AtomicBool = AtomicBool::new(false);
/// Windows thread ID of `ucl-gpu-watch` while it is alive (`0` otherwise)
static WATCH_TID: AtomicU32 = AtomicU32::new(0);
/// the watch thread's heartbeat: when its last poll of the device returned (`now_ms`; when it
/// was started, before the first)
static BEAT: AtomicU64 = AtomicU64::new(0);

fn matches_tid(recorded: u32, current: u32) -> bool {
    recorded != 0 && recorded == current
}

/// Whether the calling thread is `ucl-gpu-watch` itself (it cannot wait for its own device poll).
pub(super) fn is_watch_thread() -> bool {
    let tid = WATCH_TID.load(Ordering::Acquire);
    matches_tid(tid, unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() })
}

/// Whether `ucl-gpu-watch` is currently running.
pub(super) fn running() -> bool {
    WATCHING.load(Ordering::Acquire)
}

/// Clears watch-thread state if `ucl-gpu-watch` ever returns or unwinds.
struct WatchThreadGuard;

impl WatchThreadGuard {
    fn enter() -> Self {
        WATCH_TID.store(
            unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            Ordering::Release,
        );
        Self
    }
}

impl Drop for WatchThreadGuard {
    fn drop(&mut self) {
        WATCH_TID.store(0, Ordering::Release);
        WATCHING.store(false, Ordering::Release);
    }
}

/// The watching thread and the stop file's, once the device is made.
pub(super) fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    start_stop_file();
    if std::env::var("UCL_GPU_WATCH").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    BEAT.store(now_ms(), Ordering::Relaxed);
    WATCHING.store(true, Ordering::Release);
    let watch = std::thread::Builder::new().name("ucl-gpu-watch".into()).spawn(move || {
        let _watch_guard = WatchThreadGuard::enter();
        let limit = stall_ms();
        let mut stall = Stall::default();
        loop {
            std::thread::sleep(Duration::from_millis(100));
            super::late_release::say_standing();
            super::list_x::watch_queues();
            super::real::stop_if_device_removed();
            let now = now_ms();
            BEAT.store(now, Ordering::Relaxed);
            let (next, say) = watch_step(stall, now, longest_call(now), limit);
            stall = next;
            match say {
                Say::Nothing => {}
                Say::Stalled(ms, what, tid) => {
                    crate::xlog_warn!("D3D12: {} on thread {tid} has not returned for {ms} ms – a call the driver returns from at once when it works", call_name(what));
                    crate::log::flush();
                    report("a call into the driver stands still");
                    crate::log::flush();
                }
                Say::Still(ms, what, tid) => {
                    crate::xlog_error!("D3D12: {} on thread {tid} still has not returned ({ms} ms)", call_name(what));
                    crate::log::flush();
                }
                Say::Returned(ms) => {
                    crate::xlog_warn!("D3D12: the graphics driver answers again – the call returned after {ms} ms");
                    crate::log::flush();
                }
            }
        }
    });
    if watch.is_err() {
        WATCHING.store(false, Ordering::Release);
    }
}

// Only this read uses the host path. Shutdown itself must run with normal VFS rules.
fn read_stop_file(path: impl AsRef<std::path::Path>) -> std::io::Result<Vec<u8>> {
    crate::vfs_hooks::without_vfs(|| std::fs::read(path))
}

/// `UCL_STOP_FILE`: read on a thread of its own, which calls nothing in the driver or DXGI before
/// the title ends – a call that does not return (one on another thread never did in a driver
/// error) must not keep the stop from being taken.
fn start_stop_file() {
    let Some(path) = std::env::var_os("UCL_STOP_FILE").map(std::path::PathBuf::from) else { return };
    let _ = std::thread::Builder::new().name("ucl-stop-file".into()).spawn(move || {
        // polls in a row that found the file there and empty
        let mut empty = 0;
        loop {
            std::thread::sleep(Duration::from_millis(100));
            let Ok(bytes) = read_stop_file(&path) else {
                empty = 0;
                continue;
            };
            match stop_wanted(&bytes) {
                Some(fault) => stop_asked(fault),
                // (its writer may have made it and not written yet; one that stays empty: end)
                None => {
                    empty += 1;
                    if empty >= 10 {
                        stop_asked(false);
                    }
                }
            }
        }
    });
}

/// What a stop file's bytes ask for: None – nothing yet (empty or white space); Some(true) –
/// `fault…` (any case), the driver reported an error; Some(false) – anything else, end now.
/// UTF-8 (a BOM stripped) or UTF-16 LE (a BOM, or a NUL as the second byte), decoded lossily.
fn stop_wanted(bytes: &[u8]) -> Option<bool> {
    let text = if bytes.starts_with(&[0xFF, 0xFE]) || bytes.get(1) == Some(&0) {
        let units: Vec<u16> = bytes.strip_prefix(&[0xFF, 0xFE]).unwrap_or(bytes).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes)).into_owned()
    };
    let text = text.trim();
    (!text.is_empty()).then(|| text.get(..5).is_some_and(|w| w.eq_ignore_ascii_case("fault")))
}

/// A stop was asked for from outside (`fault`: the driver reported an error): the title ends
/// itself.
fn stop_asked(fault: bool) -> ! {
    crate::xlog_warn!("UCL_STOP_FILE: a stop was asked for from outside ({}) – the title ends itself", if fault { "the graphics driver reported an error" } else { "end" });
    crate::log::flush();
    report("a stop was asked for");
    crate::log::flush();
    if fault {
        // the driver gets its time-out to say whether the device is removed: the watch thread's
        // poll (`real::stop_if_device_removed`) then writes the reason and DRED's report and ends
        // the process; this thread calls nothing in the driver meanwhile. Only the title's
        // command lists are held (`q_execute_command_lists`): queue Signal and Wait, tile
        // mappings and pipeline creation go on. The hold stays into `end_title`, whose drain
        // signals and submits no list.
        HOLD.store(true, Ordering::Release);
        for _ in 0..120 {
            std::thread::sleep(Duration::from_millis(100));
        }
        // (since the last poll that returned, which may be before the stop was asked)
        let quiet = now_ms().saturating_sub(BEAT.load(Ordering::Relaxed));
        let check = if !WATCHING.load(Ordering::Acquire) {
            " – no check of the device runs (UCL_GPU_WATCH=0)".to_string()
        } else if quiet > 1000 {
            format!(" – the check of the device has itself not returned ({quiet} ms since the last one)")
        } else {
            String::new()
        };
        crate::xlog_warn!("UCL_STOP_FILE: the device was not reported removed within 12 s{check}");
        crate::log::flush();
    }
    crate::report::write_final(Some("stopped from outside (UCL_STOP_FILE)".into()));
    crate::log::flush();
    super::real::end_title(0)
}

#[cfg(test)]
mod tests;

//! Diagnostic: what the two dearest things UCL does for a title's textures are made of. `submit_cost`
//! logs both with its own line, over the same submits: the texture stage of the submits
//! (`title_textures::refresh_parts`), and the textures the title placed meanwhile
//! (`device_x::create_placed_resource_x`).
//!
//! Each part is counted without the parts inside it, so the parts add up to the whole; what no
//! part names is `Rest`. A part counts only on a thread that is in one of the two (`whole`).
//! Anywhere else the functions below cost one look at a thread's own variable.

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// What the parts are parts of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Whole {
    /// the texture stage of a submit, from the choice of the textures on
    Submit,
    /// a texture placed by the title
    Place,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    /// what no other part names (first: the part a whole begins with)
    Rest,
    /// the wait for the table of the title's textures, and the work on it
    TableWait,
    Table,
    /// where the pages of a texture are kept: page tables of GPU views, mirrors
    Pages,
    PageMirror,
    PagePhysical,
    PageRegion,
    PageTouched,
    /// regions asked of the system before title memory is read (a query walks the whole region)
    Regions,
    /// the write watch asked again for textures only partly looked at
    Watch,
    /// what changed under a texture with no write to it
    Moved,
    /// written pages compared with what they held
    Compare,
    /// levels read for a byte that is not zero
    Zeros,
    /// the pages of a texture found to be zeros noted as such
    ZeroHashes,
    /// a texture with levels without memory that goes up whole at its next write, since a write to it
    /// may go unseen
    Unseen,
    /// samples of textures the write watch does not see whole
    Samples,
    /// the wait for `vram`'s page lock
    PagesWait,
    /// the waits for `vram`'s other locks (deferred textures, views, placements, arenas)
    OtherWait,
    /// the bookkeeping of levels and their tiles under the page lock
    Levels,
    // Submit detail. Keep contiguous and fold back into Levels.
    LevelAlias,
    LevelPool,
    LevelBudget,
    LevelSignal,
    LevelPriority,
    LevelWait,
    /// idle pages swept before a texture is bound
    Sweep,
    /// where the title's physical pages have their homes
    Homes,
    /// tile mappings sent to the driver
    Tiles,
    /// resources and heaps made by the driver, and its questions about sizes and tilings
    Driver,
    // Replace an existing Driver scope with its category, without adding a timer.
    DriverReserved,
    DriverCommitted,
    DriverTiling,
    DriverAllocation,
    /// memory taken back after the driver had none
    Reclaim,
    /// the rest of a deferred texture becoming real: its views looked up and noted
    Deferred,
    /// the sparse window's tiles under the texture (waits for that module's lock)
    Sparse,
    /// the console's layout of the texture worked out
    Layout,
    /// the copies to the GPU, recorded and sent
    Send,
    // Submit-only detail. Keep these last to fold them back into copies sent.
    SendTitle,
    SendOwn,
    SendSync,
    SendPlan,
    SendSlot,
    SendCheck,
    SendTake,
    SendCreate,
    SendFill,
    SendReset,
    SendRecord,
    SendClose,
    SendTurn,
    SendValidate,
    SendExecute,
    SendSignal,
    SendRetire,
    SendCap,
    SendAba,
}

const PARTS: [(Part, &str); 57] = [
    (Part::Rest, "rest"),
    (Part::TableWait, "table wait"),
    (Part::Table, "table"),
    (Part::Pages, "pages looked up"),
    (Part::PageMirror, "mirror"),
    (Part::PagePhysical, "physical"),
    (Part::PageRegion, "region"),
    (Part::PageTouched, "touched"),
    (Part::Regions, "regions asked"),
    (Part::Watch, "write watch"),
    (Part::Moved, "memory moved"),
    (Part::Compare, "compare"),
    (Part::Zeros, "zero scan"),
    (Part::ZeroHashes, "zero hashes"),
    (Part::Unseen, "not all writes seen"),
    (Part::Samples, "samples"),
    (Part::PagesWait, "page lock wait"),
    (Part::OtherWait, "other lock waits"),
    (Part::Levels, "levels"),
    (Part::LevelAlias, "alias"),
    (Part::LevelPool, "pool"),
    (Part::LevelBudget, "budget"),
    (Part::LevelSignal, "signal"),
    (Part::LevelPriority, "priority"),
    (Part::LevelWait, "wait"),
    (Part::Sweep, "sweep"),
    (Part::Homes, "page homes"),
    (Part::Tiles, "tile mappings"),
    (Part::Driver, "driver objects"),
    (Part::DriverReserved, "reserved"),
    (Part::DriverCommitted, "committed"),
    (Part::DriverTiling, "tiling"),
    (Part::DriverAllocation, "allocation"),
    (Part::Reclaim, "reclaim"),
    (Part::Deferred, "deferred made real"),
    (Part::Sparse, "sparse tiles"),
    (Part::Layout, "layout"),
    (Part::Send, "copies sent"),
    (Part::SendTitle, "title"),
    (Part::SendOwn, "own"),
    (Part::SendSync, "sync"),
    (Part::SendPlan, "plan"),
    (Part::SendSlot, "slot"),
    (Part::SendCheck, "check"),
    (Part::SendTake, "take"),
    (Part::SendCreate, "create"),
    (Part::SendFill, "fill"),
    (Part::SendReset, "reset"),
    (Part::SendRecord, "record"),
    (Part::SendClose, "close"),
    (Part::SendTurn, "turn"),
    (Part::SendValidate, "validate"),
    (Part::SendExecute, "execute"),
    (Part::SendSignal, "signal"),
    (Part::SendRetire, "retire"),
    (Part::SendCap, "cap"),
    (Part::SendAba, "aba"),
];

/// [how often, nanoseconds] of each part
type Sums = [[u64; 2]; PARTS.len()];
static SUM: [[[AtomicU64; 2]; PARTS.len()]; 2] = [const { [const { [AtomicU64::new(0), AtomicU64::new(0)] }; PARTS.len()] }; 2];

thread_local! {
    /// the part this thread is in, and since when it has not been counted
    static IN: Cell<Option<(Whole, Part, Instant)>> = const { Cell::new(None) };
}

/// Ends its part, and goes on with the one around it.
#[must_use]
pub(super) struct Timer {
    /// None: this one counts nothing. The part around it; none around a whole.
    around: Option<Option<(Whole, Part)>>,
    /// (the thread's own state: it ends where it began)
    _here: PhantomData<*const ()>,
}

impl Timer {
    const NONE: Timer = Timer { around: None, _here: PhantomData };
}

#[cfg(test)]
thread_local! {
    /// what this thread counted: the sums are those of all tests that run
    static MINE: Cell<[Sums; 2]> = const { Cell::new([[[0; 2]; PARTS.len()]; 2]) };
}

fn add(whole: Whole, part: Part, times: u64, d: Duration) {
    #[cfg(test)]
    MINE.with(|m| {
        let mut all = m.get();
        let mine = &mut all[whole as usize][part as usize];
        *mine = [mine[0] + times, mine[1] + d.as_nanos() as u64];
        m.set(all);
    });
    let s = &SUM[whole as usize][part as usize];
    s[0].fetch_add(times, Ordering::Relaxed);
    s[1].fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}

/// The calling thread begins `w`. Inside another whole it stays part of that one.
pub(super) fn whole(w: Whole) -> Timer {
    if IN.get().is_some() {
        return Timer::NONE;
    }
    add(w, Part::Rest, 1, Duration::ZERO);
    IN.set(Some((w, Part::Rest, Instant::now())));
    Timer { around: Some(None), _here: PhantomData }
}

/// The calling thread is in `p` from now on, if it is in a whole.
pub(super) fn part(p: Part) -> Timer {
    let Some((w, around, since)) = IN.get() else { return Timer::NONE };
    let now = Instant::now();
    add(w, around, 0, now - since);
    add(w, p, 1, Duration::ZERO);
    IN.set(Some((w, p, now)));
    Timer { around: Some(Some((w, around))), _here: PhantomData }
}

/// `f`, counted as `p`.
pub(super) fn within<R>(p: Part, f: impl FnOnce() -> R) -> R {
    let _t = part(p);
    f()
}

impl Drop for Timer {
    fn drop(&mut self) {
        let Some(around) = self.around else { return };
        let Some((w, p, since)) = IN.get() else { return };
        let now = Instant::now();
        add(w, p, 0, now - since);
        IN.set(around.map(|(w, p)| (w, p, now)));
    }
}

// An opt-in breakdown of the submitting thread's wall time, using the existing
// exclusive timer. No work-item timers, driver queries, or extra synchronisation.
fn send_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_TEXTURE_SEND_COST").as_deref() == Ok("1"))
}

fn inside_send() -> bool {
    matches!(IN.get(), Some((Whole::Submit, p, _)) if p as usize >= Part::Send as usize)
}

fn send_if(p: Part, enabled: bool) -> Timer {
    debug_assert!((p as usize) > Part::Send as usize);
    if enabled && inside_send() {
        part(p)
    } else {
        Timer::NONE
    }
}

pub(super) fn send_part(p: Part) -> Timer {
    send_if(p, send_enabled())
}

#[derive(Clone, Copy)]
pub(super) enum SendCount {
    FillBytes,
    FillPieces,
    FillTasks,
    Shared,
    Barriers,
    IssuedBytes,
    IssuedPieces,
    Aborted,
    PoolTasks,
    CallerTasks,
    WorkerTasks,
    WorkerBatches,
    TimedBatches,
    FirstNs,
}

const COUNT_NAMES: [&str; 14] = [
    "fillbytes",
    "fillpieces",
    "filltasks",
    "shared",
    "barriers",
    "issuedbytes",
    "issuedpieces",
    "aborted",
    "pooltasks",
    "callertasks",
    "workertasks",
    "workerbatches",
    "timedbatches",
    "firstns",
];
type Counts = [u64; COUNT_NAMES.len()];
static COUNTS: [AtomicU64; COUNT_NAMES.len()] = [const { AtomicU64::new(0) }; COUNT_NAMES.len()];

pub(super) fn send_note<const N: usize>(values: [(SendCount, u64); N]) {
    if send_enabled() && inside_send() {
        for (c, x) in values {
            COUNTS[c as usize].fetch_add(x, Ordering::Relaxed);
        }
    }
}

// Counts from the result that worker_pool::run already computes. No per-task
// instrumentation. A pool request can legitimately run entirely on the caller.
pub(super) fn send_pool(tasks: usize, caller: usize, workers: usize, first: Option<Duration>) {
    if send_enabled() && inside_send() {
        send_note(pool_counts(tasks, caller, workers, first));
    }
}

fn pool_counts(
    tasks: usize,
    caller: usize,
    workers: usize,
    first: Option<Duration>,
) -> [(SendCount, u64); 6] {
    [
        (SendCount::PoolTasks, tasks as u64),
        (SendCount::CallerTasks, caller as u64),
        (SendCount::WorkerTasks, workers as u64),
        (SendCount::WorkerBatches, (workers > 0) as u64),
        (SendCount::TimedBatches, first.is_some() as u64),
        (SendCount::FirstNs, first.map_or(0, |d| d.as_nanos() as u64)),
    ]
}

// Optional exclusive subparts of Levels on the submitting thread. Ignore
// unrelated callers, including nested work charged to a different parent.
fn level_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_TEXTURE_LEVEL_COST").as_deref() == Ok("1"))
}

fn level_detail(p: Part) -> bool {
    (p as usize) > Part::Levels as usize && (p as usize) < Part::Sweep as usize
}

fn level_if(p: Part, enabled: bool) -> Timer {
    debug_assert!(level_detail(p));
    if enabled && matches!(IN.get(), Some((Whole::Submit, parent, _)) if parent == Part::Levels || level_detail(parent))
    {
        part(p)
    } else {
        Timer::NONE
    }
}

pub(super) fn level_part(p: Part) -> Timer {
    level_if(p, level_enabled())
}

fn level_ns(now: &Sums, before: &Sums) -> u64 {
    (Part::Levels as usize..Part::Sweep as usize)
        .map(|k| now[k][1].saturating_sub(before[k][1]))
        .sum()
}

fn level_line(a: &Sums, b: &Sums) -> String {
    use std::fmt::Write;
    let delta = |p: Part, k: usize| a[p as usize][k].saturating_sub(b[p as usize][k]);
    let mut line = format!(
        "calls={} ns={} other={}",
        delta(Part::Levels, 0),
        level_ns(a, b),
        delta(Part::Levels, 1)
    );
    for &(p, name) in &PARTS[Part::Levels as usize + 1..Part::Sweep as usize] {
        let _ = write!(line, " {name}={}/{}", delta(p, 0), delta(p, 1));
    }
    line
}

fn driver_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_TEXTURE_DRIVER_COST").as_deref() == Ok("1"))
}

// Keep the original aggregate and count. Each invocation belongs to exactly one category.
fn driver_delta(now: &Sums, before: &Sums, k: usize) -> u64 {
    (Part::Driver as usize..Part::Reclaim as usize)
        .map(|p| now[p][k].saturating_sub(before[p][k]))
        .sum()
}

fn driver_line(now: &Sums, before: &Sums) -> String {
    use std::fmt::Write;
    let mut line = format!("calls={} ns={}", driver_delta(now, before, 0), driver_delta(now, before, 1));
    for &(p, label) in &PARTS[Part::Driver as usize..Part::Reclaim as usize] {
        let name = if p == Part::Driver { "other" } else { label };
        let delta = |k: usize| now[p as usize][k].saturating_sub(before[p as usize][k]);
        let _ = write!(line, " {name}={}/{}", delta(0), delta(1));
    }
    line
}

fn send_ns(now: &Sums, before: &Sums) -> u64 {
    (Part::Send as usize..PARTS.len())
        .map(|k| now[k][1].saturating_sub(before[k][1]))
        .sum()
}

fn send_line(now: &Last, before: &Last) -> String {
    use std::fmt::Write;
    let (a, b) = (
        &now.0[Whole::Submit as usize],
        &before.0[Whole::Submit as usize],
    );
    let delta = |p: Part, k: usize| a[p as usize][k].saturating_sub(b[p as usize][k]);
    let mut line = format!(
        "calls={} ns={} other={}",
        delta(Part::Send, 0),
        send_ns(a, b),
        delta(Part::Send, 1)
    );
    for &(p, name) in &PARTS[Part::Send as usize + 1..] {
        let _ = write!(line, " {name}={}/{}", delta(p, 0), delta(p, 1));
    }
    for (i, name) in COUNT_NAMES.iter().enumerate() {
        let _ = write!(line, " {name}={}", now.1[i].saturating_sub(before.1[i]));
    }
    line
}

fn page_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("UCL_TEXTURE_PAGE_COST").as_deref() == Ok("1"))
}

fn page_if(op: super::barrier_stats::page_gap::Op, enabled: bool) -> Timer {
    use super::barrier_stats::page_gap::Op;
    if !enabled || !matches!(IN.get(), Some((_, Part::Pages, _))) {
        return Timer::NONE;
    }
    part(match op {
        Op::Mirror => Part::PageMirror,
        Op::Physical => Part::PagePhysical,
        Op::Region => Part::PageRegion,
        Op::Touched => Part::PageTouched,
    })
}

/// Count the same region of work as Pages, split on the thread doing the
/// placement. Nested work must not inflate the existing parent measurement.
#[inline]
pub(super) fn page_part(op: super::barrier_stats::page_gap::Op) -> Timer {
    page_if(op, page_enabled())
}

fn page_ns(now: &Sums, before: &Sums) -> u64 {
    (Part::Pages as usize..Part::Regions as usize)
        .map(|k| now[k][1].saturating_sub(before[k][1]))
        .sum()
}

fn page_line(now: &Sums, before: &Sums) -> String {
    use std::fmt::Write;
    let d = |p: Part, k: usize| now[p as usize][k].saturating_sub(before[p as usize][k]);
    let mut line = format!("calls={} ns={} other={}", d(Part::Pages, 0), page_ns(now, before), d(Part::Pages, 1));
    for &(p, name) in &PARTS[Part::PageMirror as usize..Part::Regions as usize] {
        let _ = write!(line, " {name}={}/{}", d(p, 0), d(p, 1));
    }
    line
}

fn sums(w: Whole) -> Sums {
    std::array::from_fn(|p| std::array::from_fn(|k| SUM[w as usize][p][k].load(Ordering::Relaxed)))
}

/// What came to `before` until `now`: how often the whole began, its ms, and the parts with the
/// dearest first. None if nothing did.
fn parts_line(now: &Sums, before: &Sums) -> Option<(u64, f64, String)> {
    let mut d: Vec<(&str, u64, f64)> = PARTS[..=Part::Send as usize]
        .iter()
        .filter(|&&(p, _)| !level_detail(p)
            && !(Part::DriverReserved as usize..Part::Reclaim as usize).contains(&(p as usize))
            && !(Part::PageMirror as usize..Part::Regions as usize).contains(&(p as usize)))
        .map(|&(p, name)| {
            if p == Part::Driver {
                return (name, driver_delta(now, before, 0), driver_delta(now, before, 1) as f64 / 1e6);
            }
            let x = |k: usize| now[p as usize][k].saturating_sub(before[p as usize][k]);
            let ns = match p {
                Part::Send => send_ns(now, before),
                Part::Pages => page_ns(now, before),
                Part::Levels => level_ns(now, before),
                _ => x(1),
            };
            (name, x(0), ns as f64 / 1e6)
        })
        .collect();
    let (times, ms) = (d[0].1, d.iter().map(|x| x.2).sum::<f64>());
    if times == 0 && ms == 0.0 {
        return None;
    }
    d.retain(|x| x.1 != 0 || x.2 != 0.0);
    d.sort_by(|a, b| b.2.total_cmp(&a.2));
    let line = d.iter().map(|(name, n, ms)| format!("{name} {ms:.1} ({n})")).collect::<Vec<_>>().join(", ");
    Some((times, ms, line))
}

/// The sums `log` was called with last.
#[derive(Clone, Copy)]
pub(super) struct Last([Sums; 2], Counts);

pub(super) fn totals() -> Last {
    let counts = std::array::from_fn(|i| COUNTS[i].load(Ordering::Relaxed));
    Last([sums(Whole::Submit), sums(Whole::Place)], counts)
}

/// The lines for what came since `before`, over `submits` submits.
pub(super) fn log(now: &Last, before: &Last, submits: u64) {
    for (w, what) in [(Whole::Submit, format!("texture stage of these {submits}, ms (times)")), (Whole::Place, "textures placed meanwhile by all threads, ms (times)".to_string())] {
        if let Some((times, ms, line)) = parts_line(&now.0[w as usize], &before.0[w as usize]) {
            crate::xlog_info!("submit cost, {what}: {times} in {ms:.1} ms = {line}");
            if page_enabled() {
                let detail = page_line(&now.0[w as usize], &before.0[w as usize]);
                crate::xlog_info!("submit cost, texture page operations {w:?} over {submits} submits: {detail}");
            }
            if w == Whole::Submit && send_enabled() {
                let detail = send_line(now, before);
                crate::xlog_info!("submit cost, texture send v2 of these {submits}: {detail}");
            }
            if w == Whole::Submit && level_enabled() {
                let detail = level_line(&now.0[w as usize], &before.0[w as usize]);
                crate::xlog_info!("submit cost, texture levels v1 of these {submits}: {detail}");
            }
            if w == Whole::Submit && driver_enabled() {
                let detail = driver_line(&now.0[w as usize], &before.0[w as usize]);
                crate::xlog_info!("submit cost, texture driver v1 of these {submits}: {detail}");
            }
        }
    }
}

#[cfg(test)]
mod tests;

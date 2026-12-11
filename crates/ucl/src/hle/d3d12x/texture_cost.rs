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
    /// idle pages swept before a texture is bound
    Sweep,
    /// where the title's physical pages have their homes
    Homes,
    /// tile mappings sent to the driver
    Tiles,
    /// resources and heaps made by the driver, and its questions about sizes and tilings
    Driver,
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
}

const PARTS: [(Part, &str); 24] = [
    (Part::Rest, "rest"),
    (Part::TableWait, "table wait"),
    (Part::Table, "table"),
    (Part::Pages, "pages looked up"),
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
    (Part::Sweep, "sweep"),
    (Part::Homes, "page homes"),
    (Part::Tiles, "tile mappings"),
    (Part::Driver, "driver objects"),
    (Part::Reclaim, "reclaim"),
    (Part::Deferred, "deferred made real"),
    (Part::Sparse, "sparse tiles"),
    (Part::Layout, "layout"),
    (Part::Send, "copies sent"),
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

fn sums(w: Whole) -> Sums {
    std::array::from_fn(|p| std::array::from_fn(|k| SUM[w as usize][p][k].load(Ordering::Relaxed)))
}

/// What came to `before` until `now`: how often the whole began, its ms, and the parts with the
/// dearest first. None if nothing did.
fn parts_line(now: &Sums, before: &Sums) -> Option<(u64, f64, String)> {
    let mut d: Vec<(&str, u64, f64)> = PARTS
        .iter()
        .map(|&(p, name)| {
            let x = |k: usize| now[p as usize][k].saturating_sub(before[p as usize][k]);
            (name, x(0), x(1) as f64 / 1e6)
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
pub(super) struct Last([Sums; 2]);

pub(super) fn totals() -> Last {
    Last([sums(Whole::Submit), sums(Whole::Place)])
}

/// The lines for what came since `before`, over `submits` submits.
pub(super) fn log(now: &Last, before: &Last, submits: u64) {
    for (w, what) in [(Whole::Submit, format!("texture stage of these {submits}, ms (times)")), (Whole::Place, "textures placed meanwhile by all threads, ms (times)".to_string())] {
        if let Some((times, ms, line)) = parts_line(&now.0[w as usize], &before.0[w as usize]) {
            crate::xlog_info!("submit cost, {what}: {times} in {ms:.1} ms = {line}");
        }
    }
}

#[cfg(test)]
mod tests;

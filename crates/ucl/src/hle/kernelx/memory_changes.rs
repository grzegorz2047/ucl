//! Where the title's memory may hold other bytes though nobody wrote them: pages mapped or
//! unmapped there, decommitted or released.
//!
//! The write watch tells which pages were written. It says nothing about a page that is another one
//! now, or none, so who keeps in mind what memory held (`d3d12x::texture_upload`) asks here as well.
//! A change is noted once it is done: who read `now` before it looked at the memory sees every
//! change its look may have missed.
//!
//! The lock is a leaf: nothing is called with it held.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// the changes kept
const KEPT: usize = 8192;

#[derive(Default)]
struct Log {
    /// (its number, from, to), oldest first
    changes: VecDeque<(u64, usize, usize)>,
    /// the number of the newest one dropped
    dropped: u64,
}

static LOG: Mutex<Log> = Mutex::new(Log { changes: VecDeque::new(), dropped: 0 });
/// the number of the newest change
static NOW: AtomicU64 = AtomicU64::new(0);

#[cfg(all(test, feature = "t-core-host"))]
thread_local! {
    /// The changes this thread noted, as in `Log::changes`.
    static NOTED_HERE: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The changes so far, to ask for later ones (`after`).
pub fn now() -> u64 {
    NOW.load(Ordering::Acquire)
}

/// What is in these `[from, to)` changed just now.
pub(super) fn note(ranges: impl IntoIterator<Item = (usize, usize)>) {
    let mut g = LOG.lock().unwrap_or_else(|e| e.into_inner());
    for (from, to) in ranges.into_iter().filter(|r| r.0 < r.1) {
        let n = NOW.load(Ordering::Relaxed) + 1;
        g.changes.push_back((n, from, to));
        if g.changes.len() > KEPT {
            g.dropped = g.changes.pop_front().map_or(g.dropped, |c| c.0);
        }
        NOW.store(n, Ordering::Release);
        #[cfg(all(test, feature = "t-core-host"))]
        NOTED_HERE.with(|c| c.borrow_mut().push((n, from, to)));
    }
}

/// The parts of `[from, to)` changed after `now` was `then`, sorted and joined; None when that is
/// not known any more.
pub fn after(then: u64, from: usize, to: usize) -> Option<Vec<(usize, usize)>> {
    if now() == then {
        return Some(Vec::new());
    }
    let found = {
        let g = LOG.lock().unwrap_or_else(|e| e.into_inner());
        if g.dropped > then {
            return None;
        }
        let first = g.changes.partition_point(|c| c.0 <= then);
        parts_in(g.changes.range(first..), from, to)
    };
    Some(joined(found))
}

/// `after`, but only what the calling thread noted. A test that asks what its own call changed needs
/// this: a change is noted once it is done, so memory another test released can be this test's by
/// the time that release is noted.
#[cfg(all(test, feature = "t-core-host"))]
pub(super) fn after_by_this_thread(then: u64, from: usize, to: usize) -> Vec<(usize, usize)> {
    joined(NOTED_HERE.with(|c| parts_in(c.borrow().iter().filter(|c| c.0 > then), from, to)))
}

/// The parts of `changes` in `[from, to)`.
fn parts_in<'a>(changes: impl Iterator<Item = &'a (u64, usize, usize)>, from: usize, to: usize) -> Vec<(usize, usize)> {
    changes.filter(|c| c.1 < to && from < c.2).map(|c| (c.1.max(from), c.2.min(to))).collect()
}

/// `found` sorted, what touches made one.
fn joined(mut found: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    found.sort_unstable();
    found.dedup_by(|next, last| {
        let joins = next.0 <= last.1;
        if joins {
            last.1 = last.1.max(next.1);
        }
        joins
    });
    found
}

#[cfg(test)]
mod tests;

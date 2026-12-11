//! Per-command-queue ordering for title and UCL submissions.
//!
//! UCL sometimes issues setup work from inside a title queue call. The lease is therefore
//! re-entrant on one thread, but excludes another thread until the whole ordered operation ends.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::ThreadId;

thread_local! {
    /// Number of command-queue submit leases currently held by this thread (across all queues,
    /// counting re-entrant entries). Used by view reclamation so a thread holding a queue's lease
    /// never waits on unmarked batches for that queue.
    static HELD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Whether the calling thread currently holds any command-queue submit lease.
pub(super) fn holding_any() -> bool {
    HELD_DEPTH.with(|d| d.get() > 0)
}

#[derive(Default)]
struct State {
    owner: Option<ThreadId>,
    depth: usize,
    #[cfg(test)]
    waiters: usize,
}

#[derive(Default)]
struct Lease {
    state: Mutex<State>,
    changed: Condvar,
}

impl Lease {
    fn enter(self: &Arc<Self>) -> Guard {
        let me = std::thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let _stall = state.owner.is_some_and(|owner| owner != me)
            .then(|| crate::stall::span(crate::stall::StallKind::LockContention))
            .flatten();
        while state.owner.is_some_and(|owner| owner != me) {
            #[cfg(test)]
            {
                state.waiters += 1;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            {
                state.waiters -= 1;
            }
        }
        state.owner = Some(me);
        state.depth += 1;
        drop(state);
        Guard::new(Arc::clone(self))
    }

    fn try_enter(self: &Arc<Self>) -> Option<Guard> {
        let me = std::thread::current().id();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.owner.is_some_and(|owner| owner != me) {
            return None;
        }
        state.owner = Some(me);
        state.depth += 1;
        drop(state);
        Some(Guard::new(Arc::clone(self)))
    }
}

struct Guard(Arc<Lease>);

impl Guard {
    fn new(lease: Arc<Lease>) -> Self {
        HELD_DEPTH.with(|d| d.set(d.get() + 1));
        Self(lease)
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        HELD_DEPTH.with(|d| {
            let cur = d.get();
            debug_assert!(cur > 0);
            d.set(cur.saturating_sub(1));
        });
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert_eq!(state.owner, Some(std::thread::current().id()));
        debug_assert!(state.depth > 0);
        state.depth -= 1;
        if state.depth == 0 {
            state.owner = None;
            self.0.changed.notify_one();
        }
    }
}

fn leases() -> &'static RwLock<HashMap<usize, Arc<Lease>>> {
    static LEASES: OnceLock<RwLock<HashMap<usize, Arc<Lease>>>> = OnceLock::new();
    LEASES.get_or_init(|| RwLock::new(HashMap::new()))
}

fn lease(queue: usize) -> Arc<Lease> {
    if let Some(lease) = leases().read().unwrap_or_else(|e| e.into_inner()).get(&queue).cloned() {
        return lease;
    }
    let mut leases = leases().write().unwrap_or_else(|e| e.into_inner());
    Arc::clone(leases.entry(queue).or_default())
}

/// Start a new raw-address generation before the newly created queue is returned to its caller.
pub(super) fn created(queue: usize) {
    if queue != 0 {
        leases().write().unwrap_or_else(|e| e.into_inner()).insert(queue, Arc::new(Lease::default()));
    }
}

/// Run one ordered queue operation. Calls made recursively by UCL setup work retain the same turn.
pub(super) fn with<R>(queue: usize, f: impl FnOnce() -> R) -> R {
    if queue == 0 {
        return f();
    }
    let _guard = lease(queue).enter();
    f()
}

/// Non-blocking `with`: returns `None` immediately when another thread holds `queue`'s submit
/// lease, or runs `f` re-entrantly when uncontended or already owned by this thread.
pub(super) fn try_with<R>(queue: usize, f: impl FnOnce() -> R) -> Option<R> {
    if queue == 0 {
        return Some(f());
    }
    let _guard = lease(queue).try_enter()?;
    Some(f())
}

/// Run `f` with the submit leases of all `queues`, or return `None` at once when another thread holds
/// one of them. It never waits with a lease in hand, so the order of `queues` does not matter.
pub(super) fn try_with_all<R>(queues: impl Iterator<Item = usize>, f: impl FnOnce() -> R) -> Option<R> {
    let _guards = queues.filter(|&q| q != 0).map(|q| lease(q).try_enter()).collect::<Option<Vec<_>>>()?;
    Some(f())
}

/// Forward Release and discard the raw-address lease after a final native release. Pointer
/// identity prevents a newly created generation at the same address from being removed.
pub(super) fn release(queue: usize, f: impl FnOnce() -> u32) -> u32 {
    let old = leases().read().unwrap_or_else(|e| e.into_inner()).get(&queue).cloned();
    let n = f();
    if n == 0 {
        let mut leases = leases().write().unwrap_or_else(|e| e.into_inner());
        if old.as_ref().is_some_and(|old| leases.get(&queue).is_some_and(|current| Arc::ptr_eq(old, current))) {
            leases.remove(&queue);
        }
    }
    n
}

#[cfg(test)]
mod tests;

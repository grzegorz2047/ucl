//! Per-command-queue ordering for title and UCL submissions.
//!
//! UCL sometimes issues setup work from inside a title queue call. The lease is therefore
//! re-entrant on one thread, but excludes another thread until the whole ordered operation ends.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Fence, D3D12_FENCE_FLAG_NONE};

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

/// Shut once the process is about to end: nothing more goes to the GPU then, but for the thread
/// that waits for what is there.
#[derive(Default)]
struct Gate(Mutex<Option<ThreadId>>, AtomicBool);

impl Gate {
    fn shut_but_for_me(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::thread::current().id());
        self.1.store(true, Ordering::SeqCst);
    }

    fn shut_for_me(&self) -> bool {
        self.1.load(Ordering::SeqCst) && *self.0.lock().unwrap_or_else(|e| e.into_inner()) != Some(std::thread::current().id())
    }
}

static GATE: Gate = Gate(Mutex::new(None), AtomicBool::new(false));

/// The process ends: send nothing more to the GPU and give it until `limit` for what it has. The
/// PS5's GPU faults when a process's memory goes while it still reads there; the console then
/// resets the GPU, which can take its own menu down. Returns how many queues there are and how
/// many got done. Every other thread that submits from now on stays there for good.
pub(crate) fn finish_for_the_end(limit: Duration) -> (usize, usize) {
    // (before the gate shuts: a thread it stops may hold a lock this takes)
    let mut queues = super::present::known_queues_held();
    queues.extend(super::sparse::queue());
    finish(&GATE, queues, limit)
}

fn finish(gate: &'static Gate, queues: Vec<ID3D12CommandQueue>, limit: Duration) -> (usize, usize) {
    let (all, until) = (queues.len(), Instant::now() + limit);
    let (tx, rx) = std::sync::mpsc::channel();
    // (a thread of its own: a call that hangs must not keep the process)
    let queues = Queues(queues);
    let started = std::thread::Builder::new().name("ucl-last-submits".into()).spawn(move || {
        let queues = queues;
        gate.shut_but_for_me();
        let marks: Vec<_> = queues.0.iter().filter_map(|q| unsafe { mark(q) }).collect();
        for fence in &marks {
            while unsafe { super::real::fence_completed(fence) } < 1 {
                if Instant::now() >= until {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            if unsafe { super::real::fence_completed(fence) } >= 1 {
                let _ = tx.send(());
            }
        }
        // (nothing is released: the process ends)
        std::mem::forget((queues, marks));
    });
    if started.is_err() {
        return (all, 0);
    }
    let mut done = 0;
    while done < all && rx.recv_timeout(until.saturating_duration_since(Instant::now()) + Duration::from_millis(20)).is_ok() {
        done += 1;
    }
    (all, done)
}

struct Queues(Vec<ID3D12CommandQueue>);
// SAFETY: command queues are free-threaded COM objects
unsafe impl Send for Queues {}

/// A fence `queue` sets to 1 once all it was given is done.
unsafe fn mark(queue: &ID3D12CommandQueue) -> Option<ID3D12Fence> {
    super::title_textures::own_work(|| {
        let mut dev: Option<ID3D12Device> = None;
        queue.GetDevice(&mut dev).ok()?;
        let fence: ID3D12Fence = dev?.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        super::real::native_queue_signal(queue, &fence, 1).ok()?;
        Some(fence)
    })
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
    let first = !holding_any();
    let guard = lease(queue).enter();
    // (looked at with the turn in hand: who had it before the gate closed is let finish)
    if first && GATE.shut_for_me() {
        drop(guard);
        loop {
            std::thread::park();
        }
    }
    let _guard = guard;
    f()
}

/// Non-blocking `with`: returns `None` immediately when another thread holds `queue`'s submit
/// lease, or runs `f` re-entrantly when uncontended or already owned by this thread.
pub(super) fn try_with<R>(queue: usize, f: impl FnOnce() -> R) -> Option<R> {
    if queue == 0 {
        return Some(f());
    }
    let first = !holding_any();
    let _guard = lease(queue).try_enter()?;
    if first && GATE.shut_for_me() {
        return None;
    }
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

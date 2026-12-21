//! ERA execution contexts can request priorities above the desktop variable range.
use super::{c_void, fnd, thr, HANDLE};
use crate::tls::ThreadBasicInformation;
use std::collections::HashMap;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

const ACTUAL_BASE_PRIORITY: u32 = 25;
const RUNNABLE: i32 = 6;
const PARKED: i32 = 2;
const INHERIT_PRIORITY: i32 = 15;

static TABLE_BOOSTED_TID: AtomicU32 = AtomicU32::new(0);

// Only the thread currently holding the table lock cannot be suspended.
// Acquiring the lock and publishing the owner TID happen in one atomic CAS,
// leaving zero window where a thread holds the table lock while appearing idle.
struct TableLock {
    owner: AtomicU32,
    inner: std::cell::UnsafeCell<Option<Priorities>>,
}

unsafe impl Sync for TableLock {}

impl TableLock {
    const fn new() -> Self {
        Self { owner: AtomicU32::new(0), inner: std::cell::UnsafeCell::new(None) }
    }

    fn lock(&self, tid: u32) -> TableLockGuard<'_> {
        debug_assert!(tid != 0);
        let mut spins = 0u32;
        while self
            .owner
            .compare_exchange_weak(0, tid, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            spins = spins.wrapping_add(1);
            if spins & 63 == 0 {
                unsafe { thr::SwitchToThread() };
            } else {
                std::hint::spin_loop();
            }
        }
        TableLockGuard(self)
    }

    fn held_by(&self, tid: u32) -> bool {
        tid != 0 && self.owner.load(Ordering::SeqCst) == tid
    }
}

struct TableLockGuard<'a>(&'a TableLock);

impl TableLockGuard<'_> {
    fn get_or_init(&mut self) -> &mut Priorities {
        // SAFETY: `self` owns exclusive access via `TableLock::owner`.
        unsafe { (*self.0.inner.get()).get_or_insert_with(Priorities::default) }
    }
}

impl Drop for TableLockGuard<'_> {
    fn drop(&mut self) {
        self.0.owner.store(0, Ordering::SeqCst);
    }
}

static TABLE: TableLock = TableLock::new();

fn restore_priority(target: &AtomicI32) -> i32 {
    let p = target.load(Ordering::SeqCst);
    if p > 0 { variable_priority(p) } else { PARKED }
}

fn clear_table_boost_priority(boosted: &AtomicU32, cur_tid: u32, restore: Option<i32>) -> Option<i32> {
    if boosted.compare_exchange(cur_tid, 0, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
        restore
    } else {
        None
    }
}

struct Active<'a> {
    count: &'a AtomicU32,
    boosted: Option<&'a AtomicBool>,
    target_native: Option<&'a AtomicI32>,
}

impl<'a> Active<'a> {
    fn enter(owner: &'a GuestPriority) -> Self {
        owner.in_priority_rs.fetch_add(1, Ordering::SeqCst);
        Self {
            count: &owner.in_priority_rs,
            boosted: Some(&owner.boosted_for_park),
            target_native: Some(&owner.target_native),
        }
    }

    fn release_for_wait(mut self) {
        self.boosted = None;
        self.target_native = None;
        drop(self);
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        if self.count.fetch_sub(1, Ordering::SeqCst) == 1 {
            if let (Some(flag), Some(target)) = (self.boosted, self.target_native) {
                if flag.swap(false, Ordering::SeqCst) {
                    let p = restore_priority(target);
                    unsafe {
                        native_set(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
                    }
                }
            }
        }
    }
}

// Optional lock-free ring buffer (`UCL_TRACE_ERA_SCHED=1`) for post-mortem
// scheduler diagnostics without perturbing timing or taking locks.
const TRACE_LEN: usize = 4096;

#[repr(C)]
#[derive(Copy, Clone)]
struct TraceEntry {
    qpc: u64,
    kind: u32,
    caller_tid: u32,
    target_tid: u32,
    old_prio: i32,
    new_prio: i32,
    flags: u32,
}

const EMPTY_TRACE: TraceEntry = TraceEntry {
    qpc: 0, kind: 0, caller_tid: 0, target_tid: 0, old_prio: 0, new_prio: 0, flags: 0,
};

struct TraceRing(std::cell::UnsafeCell<[TraceEntry; TRACE_LEN]>);
unsafe impl Sync for TraceRing {}

static TRACE_RING: TraceRing = TraceRing(std::cell::UnsafeCell::new([EMPTY_TRACE; TRACE_LEN]));
static TRACE_IDX: AtomicUsize = AtomicUsize::new(0);
static TRACE_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[inline]
fn trace_enabled() -> bool {
    *TRACE_ENABLED.get_or_init(|| {
        let on = std::env::var_os("UCL_TRACE_ERA_SCHED").is_some_and(|v| v != "0" && !v.is_empty());
        if on {
            crate::xlog_info!(
                "ERA: priority trace ring @ {:#x} idx @ {:#x} len={}",
                TRACE_RING.0.get() as usize,
                (&TRACE_IDX as *const AtomicUsize) as usize,
                TRACE_LEN
            );
        }
        on
    })
}

#[inline]
fn trace_event(kind: u32, caller_tid: u32, target_tid: u32, old_prio: i32, new_prio: i32, flags: u32) {
    if !trace_enabled() {
        return;
    }
    if kind == 3 && (old_prio == 29 || new_prio == 29) {
        return;
    }
    let mut qpc = 0i64;
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut qpc) };
    let slot = TRACE_IDX.fetch_add(1, Ordering::Relaxed) & (TRACE_LEN - 1);
    let entry = TraceEntry { qpc: qpc as u64, kind, caller_tid, target_tid, old_prio, new_prio, flags };
    unsafe {
        std::ptr::write_volatile((TRACE_RING.0.get() as *mut TraceEntry).add(slot), entry);
    }
}

#[derive(Default)]
struct Assignment {
    issued: u64,
    applied: u64,
    priority: Option<i32>,
    startup_wait: bool,
    startup_park: bool,
    condvar_parked: bool,
    park_requested: bool,
    suspended_by_ucl: bool,
    changing: bool,
    handoff_held: bool,
    handoff_holder: u32,
    deferred_resume: bool,
}

#[derive(Default)]
struct GuestPriority {
    tid: u32,
    assignment: Mutex<Assignment>,
    changed: Condvar,
    deferred_wake: Mutex<Vec<Arc<GuestPriority>>>,
    has_deferred: AtomicBool,
    entered_voluntary_swap: AtomicBool,
    in_priority_rs: AtomicU32,
    boosted_for_park: AtomicBool,
    target_native: AtomicI32,
}

unsafe fn resume_thread_by_tid(tid: u32) -> bool {
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    let h = thr::OpenThread(THREAD_SUSPEND_RESUME, 0, tid);
    if h.is_null() {
        return false;
    }
    let ok = thr::ResumeThread(h) != u32::MAX;
    fnd::CloseHandle(h);
    ok
}

const BUSY_STOP_BUDGET: Duration = Duration::from_millis(100);

fn wait_for_unbusy_step(attempt: u32, started: std::time::Instant, budget: Duration, sleep_ms: impl FnOnce(u32), yield_now: impl FnOnce()) -> bool {
    if attempt < 512 {
        std::hint::spin_loop();
        true
    } else if attempt < 2048 {
        if attempt & 63 == 63 {
            yield_now();
        } else {
            std::hint::spin_loop();
        }
        true
    } else if started.elapsed() < budget {
        sleep_ms(1);
        true
    } else {
        false
    }
}

impl GuestPriority {
    fn release_deferred_wakes(&self) {
        self.release_deferred_wakes_with(|tid| unsafe { resume_thread_by_tid(tid) });
    }

    fn release_deferred_wakes_with(&self, mut resume_tid: impl FnMut(u32) -> bool) {
        if !self.has_deferred.swap(false, Ordering::SeqCst) {
            return;
        }
        let wakes = std::mem::take(&mut *self.deferred_wake.lock().unwrap());
        for target in wakes {
            let need_resume = {
                let mut a = target.assignment.lock().unwrap();
                if !(a.handoff_held && a.handoff_holder == self.tid) {
                    continue;
                }
                a.handoff_held = false;
                a.handoff_holder = 0;
                if a.deferred_resume {
                    a.deferred_resume = false;
                    if a.suspended_by_ucl && !a.park_requested && !a.changing {
                        a.changing = true;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if need_resume {
                let ok = resume_tid(target.tid);
                let mut a = target.assignment.lock().unwrap();
                trace_event(
                    4,
                    self.tid,
                    target.tid,
                    0,
                    ok as i32,
                    0x20 | (a.park_requested as u32) | ((a.suspended_by_ucl as u32) << 1),
                );
                if ok {
                    a.suspended_by_ucl = false;
                } else {
                    crate::xlog_warn!(
                        "ERA: deferred resume(tid={}) failed",
                        target.tid
                    );
                }
                a.changing = false;
            }
            target.changed.notify_all();
        }
    }

    #[cfg(all(test, feature = "t-core-host"))]
    #[allow(clippy::too_many_arguments)]
    fn assign_from(
        &self, caller: &Self, value: i32, external: bool, park_self: bool,
        apply: impl FnOnce() -> i32,
        restore: impl FnOnce(i32),
        transition: impl FnMut(bool) -> bool,
    ) -> i32 {
        self.assign_with_handoff(caller, value, external, park_self, false, None, apply, restore, transition)
    }

    #[allow(clippy::too_many_arguments)]
    fn assign_with_handoff(
        &self, caller: &Self, value: i32, external: bool, park_self: bool,
        same_single_core: bool, target_arc: Option<&Arc<GuestPriority>>,
        apply: impl FnOnce() -> i32,
        restore: impl FnOnce(i32),
        mut transition: impl FnMut(bool) -> bool,
    ) -> i32 {
        if park_self && !external && value <= PARKED {
            // Self-demoting directly into a Condvar wait avoids lowering the
            // host priority first and sitting READY at priority 2 (where the
            // Windows balance-set manager eventually boosts ready threads to
            // priority 15). Blocking on the Condvar yields the core immediately
            // to the already-runnable peer; the peer's later wake applies the
            // new native priority before notifying us.
            let active = Active::enter(self);
            let mut a = self.assignment.lock().unwrap();
            if !(a.changing && a.park_requested) {
                if a.issued != a.applied {
                    // Wait for an in-flight assignment (e.g. a concurrent external wake)
                    // to commit instead of overtaking its serial and losing its notify.
                    active.release_for_wait();
                    a = self
                        .changed
                        .wait_timeout_while(a, Duration::from_millis(5), |a| a.issued != a.applied)
                        .unwrap()
                        .0;
                    if a.priority.is_some_and(|p| p >= RUNNABLE) && a.issued == a.applied {
                        drop(a);
                        self.release_deferred_wakes();
                        return fnd::STATUS_SUCCESS;
                    }
                    let active = Active::enter(self);
                    if !(a.changing && a.park_requested) && a.issued == a.applied {
                        let prev = a.priority.unwrap_or(-1);
                        a.issued += 1;
                        a.applied = a.issued;
                        a.priority = Some(value);
                        self.target_native.store(value, Ordering::SeqCst);
                        self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                        trace_event(1, caller.tid, self.tid, prev, value, 0x10);
                        let _ = self.wait_parked(active, a, None);
                        trace_event(2, caller.tid, self.tid, value, self.assignment.lock().unwrap().priority.unwrap_or(-1), 0x10);
                        return fnd::STATUS_SUCCESS;
                    }
                } else {
                    let prev = a.priority.unwrap_or(-1);
                    a.issued += 1;
                    a.applied = a.issued;
                    a.priority = Some(value);
                    self.target_native.store(value, Ordering::SeqCst);
                    self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                    trace_event(1, caller.tid, self.tid, prev, value, 0x10);
                    let _ = self.wait_parked(active, a, None);
                    trace_event(2, caller.tid, self.tid, value, self.assignment.lock().unwrap().priority.unwrap_or(-1), 0x10);
                    return fnd::STATUS_SUCCESS;
                }
            }
        }
        let serial = {
            let _active = Active::enter(caller);
            let mut a = self.assignment.lock().unwrap();
            a.issued += 1;
            a.issued
        };
        // A self-demotion can spend seconds descheduled inside the syscall.
        // No priority lock is held there. A peer can still preempt us, and
        // a later successful wake takes precedence over this return.
        let status = apply();
        if status < 0 {
            let _active = Active::enter(caller);
            let mut a = self.assignment.lock().unwrap();
            if serial > a.applied {
                a.applied = serial;
                self.changed.notify_all();
            }
            return status;
        }
        let mut stop = {
            let active = Active::enter(caller);
            let mut a = self.assignment.lock().unwrap();
            let prev = a.priority.unwrap_or(-1);
            if serial <= a.applied {
                // Re-apply the winning priority so a late out-of-order native
                // priority change cannot leave the OS priority stale.
                if let Some(winning) = a.priority {
                    if winning != value {
                        restore(winning);
                    }
                }
                self.changed.notify_all();
                return status;
            }
            let mut defer_handoff = false;
            let mut defer_resume = false;
            if value >= RUNNABLE {
                a.startup_park = false;
                a.park_requested = false;
                let caller_is_swapping = external
                    && same_single_core
                    && value == RUNNABLE
                    && !a.handoff_held
                    && target_arc.is_some()
                    && caller.tid != 0
                    && self.tid != 0
                    && caller.tid != self.tid
                    && caller.entered_voluntary_swap.load(Ordering::SeqCst)
                    && caller.target_native.load(Ordering::SeqCst) == RUNNABLE + 1;
                if caller_is_swapping && a.condvar_parked && !a.suspended_by_ucl {
                    // Voluntary same-core swap raises the target to RUNNABLE (6) while
                    // the caller is at priority 7, then raises itself to 31, clears the
                    // swap-active flag, and finally parks itself at 2. Defer waking the
                    // condvar-parked target until the caller actually yields the core.
                    a.handoff_held = true;
                    a.handoff_holder = caller.tid;
                    defer_handoff = true;
                    // Wake the condvar waiter out of its unbounded idle wait so it
                    // enters the bounded HANDOFF_HOLD_MAX wait inside wait_parked
                    // without returning to guest code.
                    self.changed.notify_all();
                } else if caller_is_swapping && !a.condvar_parked && a.suspended_by_ucl && !a.changing {
                    // Peer was previously preempted via SuspendThread: defer ResumeThread
                    // until the caller finishes clearing swap-active and yields at 2.
                    a.handoff_held = true;
                    a.handoff_holder = caller.tid;
                    a.deferred_resume = true;
                    defer_handoff = true;
                    defer_resume = true;
                } else {
                    if a.handoff_held && a.handoff_holder != caller.tid {
                        a.handoff_held = false;
                        a.handoff_holder = 0;
                        a.deferred_resume = false;
                    }
                    if !a.handoff_held {
                        self.changed.notify_all();
                    }
                }
            } else if value <= PARKED {
                a.handoff_held = false;
                a.handoff_holder = 0;
                a.deferred_resume = false;
                if external {
                    // A new worker may still be waiting for its creator's event.
                    // A single prior assignment alone does not prove that the
                    // worker is still at startup. It may already be executing.
                    if a.condvar_parked {
                        // A context inspection can temporarily raise a waiting
                        // worker and restore its priority before it can run.
                        a.park_requested = false;
                    } else if a.startup_wait && a.applied == 1 && a.priority.is_some_and(|p| p >= RUNNABLE) {
                        a.startup_park = true;
                    } else if !a.startup_park {
                        a.park_requested = true;
                    }
                }
            }
            if !external && prev == RUNNABLE && value == RUNNABLE + 1 {
                self.entered_voluntary_swap.store(true, Ordering::SeqCst);
            } else if (!external && value != RUNNABLE + 1 && value != 31) || value <= PARKED {
                self.entered_voluntary_swap.store(false, Ordering::SeqCst);
            }
            a.applied = serial;
            a.priority = Some(value);
            self.target_native.store(value, Ordering::SeqCst);
            if a.issued == a.applied && !a.handoff_held {
                self.changed.notify_all();
            }
            let flags = (external as u32)
                | ((a.condvar_parked as u32) << 1)
                | ((a.startup_park as u32) << 2)
                | ((a.park_requested as u32) << 3)
                | ((a.suspended_by_ucl as u32) << 4)
                | ((defer_handoff as u32) << 5)
                | ((defer_resume as u32) << 6);
            trace_event(3, caller.tid, self.tid, prev, value, flags);
            let should_release_self_deferred = (!external && value != RUNNABLE + 1 && value != 31) || value <= PARKED;
            let must_wait_for_stop = external
                && value <= PARKED
                && a.changing
                && a.park_requested
                && !a.suspended_by_ucl
                && !a.condvar_parked;
            let skip_transition = defer_resume
                || (a.park_requested && !external)
                || a.changing
                || a.park_requested == a.suspended_by_ucl;
            let next_stop = if skip_transition { None } else { a.changing = true; Some(a.park_requested) };
            drop(a);
            if defer_handoff {
                if let Some(t) = target_arc {
                    caller.deferred_wake.lock().unwrap().push(Arc::clone(t));
                    caller.has_deferred.store(true, Ordering::SeqCst);
                }
            }
            if should_release_self_deferred {
                self.release_deferred_wakes();
            }
            let final_stop = if must_wait_for_stop {
                // Do not return to an external preemptor (e.g. an interrupt dispatcher)
                // while another caller is still mid-transition and the target may still
                // be executing guest code. If the prior owner finishes without stopping
                // the target (e.g. deferred resume completed), take ownership and stop it.
                active.release_for_wait();
                let mut a = self.assignment.lock().unwrap();
                a = self
                    .changed
                    .wait_timeout_while(a, Duration::from_millis(50), |a| {
                        a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked
                    })
                    .unwrap()
                    .0;
                if !a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked {
                    a.changing = true;
                    Some(true)
                } else {
                    None
                }
            } else {
                next_stop
            };
            let Some(s) = final_stop else { return status; };
            s
        };

        // One caller owns the transition, never the mutex. A concurrent
        // request can reverse it before the native operation completes.
        loop {
            let ok = transition(stop);
            let _active = Active::enter(caller);
            let mut a = self.assignment.lock().unwrap();
            trace_event(4, caller.tid, self.tid, stop as i32, ok as i32, (a.park_requested as u32) | ((a.suspended_by_ucl as u32) << 1));
            if !ok {
                a.changing = false;
                self.changed.notify_all();
                let tid = self.tid;
                drop(a);
                crate::xlog_warn!("ERA: priority transition(tid={tid}, stop={stop}) failed");
                return fnd::STATUS_UNSUCCESSFUL;
            }
            a.suspended_by_ucl = stop;
            if a.park_requested == stop {
                a.changing = false;
                self.changed.notify_all();
                return status;
            }
            stop = a.park_requested;
        }
    }

    #[cfg(all(test, feature = "t-core-host"))]
    fn assign(
        &self, value: i32, external: bool, apply: impl FnOnce() -> i32,
        transition: impl FnMut(bool) -> bool,
    ) -> i32 {
        let caller = GuestPriority::default();
        self.assign_from(if external { &caller } else { self }, value, external, false, apply, |_| {}, transition)
    }

    #[cfg(all(test, feature = "t-core-host"))]
    fn set(&self, value: i32, external: bool, apply: impl FnOnce() -> i32) -> i32 {
        self.assign(value, external, apply, |_| true)
    }

    // The target may be updating a third thread's assignment. Check only the
    // target's own activity and whether this target holds the table lock.
    fn busy(&self) -> bool {
        self.in_priority_rs.load(Ordering::SeqCst) != 0 || TABLE.held_by(self.tid)
    }

    unsafe fn transition(&self, thread: HANDLE, stop: bool) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64};
        if !stop {
            // Release exactly one count, even if the guest also suspended it.
            return thr::ResumeThread(thread) != u32::MAX;
        }
        #[repr(align(16))]
        struct Aligned(CONTEXT);
        let mut context: Aligned = std::mem::zeroed();
        context.0.ContextFlags = CONTEXT_CONTROL_AMD64;
        let mut boosted = false;
        let finish = |ok: bool, boosted: bool| {
            if boosted {
                self.boosted_for_park.store(false, Ordering::SeqCst);
                if self.tid != 0 {
                    let _ = TABLE_BOOSTED_TID.compare_exchange(self.tid, 0, Ordering::SeqCst, Ordering::SeqCst);
                }
                let p = restore_priority(&self.target_native);
                let _ = native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
            }
            ok
        };
        let started = std::time::Instant::now();
        let mut attempt = 0u32;
        loop {
            if !self.busy() {
                let previous = thr::SuspendThread(thread);
                if previous == u32::MAX { return finish(false, boosted); }
                // Suspension is asynchronous. A control-context read confirms
                // the stop before the last counter check, but GetThreadContext
                // waits for a kernel APC on the target's pinned core. Because
                // assign_from already lowered the target's host priority to
                // PARKED (2) while a newly dispatched sibling may be READY at
                // 6, calling GetThreadContext at priority 2 blocks us and hands
                // the core to that sibling while the target's APC starves for
                // ~2.5s. Temporarily boost the already-suspending target to 15
                // (matching the Suspend -> raise -> GetThreadContext -> restore
                // pattern) so its suspend/context APC completes in microseconds.
                let stopped = if previous != 0 {
                    true
                } else {
                    let p = INHERIT_PRIORITY;
                    let _ = native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
                    let ok = GetThreadContext(thread, &mut context.0) != 0;
                    let p = restore_priority(&self.target_native);
                    let _ = native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
                    ok
                };
                if stopped && !self.busy() { return finish(true, boosted); }
                if thr::ResumeThread(thread) == u32::MAX {
                    // Retain ownership if undo failed, so a wake can retry it.
                    return finish(true, boosted);
                }
                if !stopped { return finish(false, boosted); }
            }
            // If the target was preempted while inside priority.rs on the same
            // pinned core, its host priority was already lowered to PARKED (2)
            // while a newly dispatched sibling may already be READY at 6.
            // Yielding with SwitchToThread would hand the core to that sibling
            // and starve the target. Temporarily inherit priority 15 onto the
            // target so it immediately preempts us, exits its ~200ns critical
            // section, and drops itself back to PARKED (2) on guard exit.
            if !boosted && self.busy() {
                boosted = true;
                self.boosted_for_park.store(true, Ordering::SeqCst);
                if self.tid != 0 && TABLE.held_by(self.tid) {
                    TABLE_BOOSTED_TID.store(self.tid, Ordering::SeqCst);
                }
                if self.busy() {
                    trace_event(5, thr::GetCurrentThreadId(), self.tid, PARKED, INHERIT_PRIORITY, 0);
                    let p = INHERIT_PRIORITY;
                    let _ = native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
                }
            }
            if !wait_for_unbusy_step(attempt, started, BUSY_STOP_BUDGET, |ms| thr::Sleep(ms), || { thr::SwitchToThread(); }) {
                crate::xlog_warn!(
                    "ERA: priority transition(tid={}) busy timeout after {}ms (attempts={}, in_priority_rs={}, table_held={})",
                    self.tid,
                    started.elapsed().as_millis(),
                    attempt,
                    self.in_priority_rs.load(Ordering::SeqCst),
                    TABLE.held_by(self.tid)
                );
                return finish(false, boosted);
            }
            attempt = attempt.saturating_add(1);
        }
    }

    fn begin_startup_wait(&self, event: impl FnOnce() -> bool) -> bool {
        let _active = Active::enter(self);
        let mut a = self.assignment.lock().unwrap();
        let initial = a.applied == 1 && a.priority.is_some_and(|p| p >= RUNNABLE);
        let already_parked = a.applied <= 2 && !a.suspended_by_ucl && a.priority.is_some_and(|p| p <= PARKED);
        if (initial || already_parked) && event() {
            if already_parked {
                a.startup_park = true;
            } else {
                a.startup_wait = true;
            }
            true
        } else {
            a.startup_wait = false;
            false
        }
    }

    fn finish_startup_wait(&self, signaled: bool) {
        let active = Active::enter(self);
        let mut a = self.assignment.lock().unwrap();
        a.startup_wait = false;
        if !signaled {
            a.startup_park = false;
            return;
        }
        if a.startup_park {
            self.wait_parked(active, a, None);
        }
    }

    #[cfg(all(test, feature = "t-core-host"))]
    fn query(&self, park: bool, limit: Duration) -> Option<i32> {
        self.query_from(self, park, Some(limit))
    }

    fn query_from(&self, caller: &Self, park: bool, limit: Option<Duration>) -> Option<i32> {
        let active = Active::enter(caller);
        let a = self.assignment.lock().unwrap();
        if !park || !a.priority.is_some_and(|p| p < RUNNABLE) || (a.changing && a.park_requested) {
            return a.priority;
        }
        let effective_limit = if a.priority.is_some_and(|p| p <= PARKED) { limit } else { Some(Duration::from_millis(4)) };
        self.wait_parked(active, a, effective_limit)
    }

    fn wait_parked<'a>(&'a self, active: Active<'_>, mut a: MutexGuard<'a, Assignment>, limit: Option<Duration>) -> Option<i32> {
        // Publish the cooperative park under the same mutex used by a
        // demotion. No peer can decide to suspend the worker in the gap
        // between dropping the counter and releasing the mutex in wait.
        a.condvar_parked = true;
        active.release_for_wait();
        if self.has_deferred.load(Ordering::SeqCst) {
            drop(a);
            self.release_deferred_wakes();
            a = self.assignment.lock().unwrap();
            if !a.handoff_held && a.priority.is_some_and(|p| p >= RUNNABLE) {
                a.condvar_parked = false;
                return a.priority;
            }
        }
        const HANDOFF_HOLD_MAX: Duration = Duration::from_millis(25);
        let parked = |a: &mut Assignment| !a.handoff_held && a.priority.is_some_and(|p| p < RUNNABLE);
        loop {
            if a.handoff_held {
                let (guard, timeout) = self.changed.wait_timeout_while(a, HANDOFF_HOLD_MAX, |a| a.handoff_held).unwrap();
                a = guard;
                if timeout.timed_out() && a.handoff_held {
                    a.handoff_held = false;
                    a.handoff_holder = 0;
                    trace_event(6, self.tid, self.tid, a.priority.unwrap_or(-1), a.priority.unwrap_or(-1), 0x20);
                }
                if a.priority.is_some_and(|p| p >= RUNNABLE) {
                    break;
                }
                continue;
            }
            if !a.priority.is_some_and(|p| p < RUNNABLE) {
                break;
            }
            a = match limit {
                Some(timeout) => self.changed.wait_timeout_while(a, timeout, parked).unwrap().0,
                None => self.changed.wait_while(a, parked).unwrap(),
            };
            if a.handoff_held {
                continue;
            }
            if limit.is_some() || a.priority.is_some_and(|p| p >= RUNNABLE) {
                break;
            }
        }
        let _active = Active::enter(self);
        a.condvar_parked = false;
        let value = a.priority;
        drop(a);
        value
    }
}

#[derive(Default)]
struct Priorities(HashMap<u32, (u64, Arc<GuestPriority>)>);

impl Priorities {
    fn entry(&mut self, tid: u32, created: u64, create: bool) -> Option<Arc<GuestPriority>> {
        if let Some((stamp, state)) = self.0.get(&tid) {
            if *stamp == created {
                return Some(Arc::clone(state));
            }
        }
        // Windows recycles thread IDs. Do not inherit a dead thread's park.
        if !create { return None; }
        let state = Arc::new(GuestPriority { tid, ..GuestPriority::default() });
        self.0.insert(tid, (created, Arc::clone(&state)));
        Some(state)
    }
}

thread_local! {
    static SELF_ENTRY: std::cell::RefCell<Option<(u32, Arc<GuestPriority>)>> = const { std::cell::RefCell::new(None) };
}

unsafe fn lookup_self(create: bool) -> Option<(u32, Arc<GuestPriority>)> {
    let tid = thr::GetCurrentThreadId();
    if let Some(hit) = SELF_ENTRY.with(|c| {
        c.borrow().as_ref().filter(|(t, _)| *t == tid).map(|(t, s)| (*t, Arc::clone(s)))
    }) {
        return Some(hit);
    }
    let found = lookup(thr::GetCurrentThread(), create)?;
    SELF_ENTRY.with(|c| *c.borrow_mut() = Some((found.0, Arc::clone(&found.1))));
    Some(found)
}

unsafe fn lookup(thread: HANDLE, create: bool) -> Option<(u32, Arc<GuestPriority>)> {
    let cur_tid = thr::GetCurrentThreadId();
    if thread == thr::GetCurrentThread() {
        if let Some(hit) = SELF_ENTRY.with(|c| {
            c.borrow().as_ref().filter(|(t, _)| *t == cur_tid).map(|(t, s)| (*t, Arc::clone(s)))
        }) {
            return Some(hit);
        }
    }
    if thr::GetProcessIdOfThread(thread) != thr::GetCurrentProcessId() {
        return None;
    }
    let tid = thr::GetThreadId(thread);
    let mut created = fnd::FILETIME::default();
    if tid == 0 || thr::GetThreadTimes(thread, &mut created, &mut Default::default(),
        &mut Default::default(), &mut Default::default()) == 0 {
        return None;
    }
    let stamp = ((created.dwHighDateTime as u64) << 32) | created.dwLowDateTime as u64;
    let (state, cur_restore) = {
        let mut guard = TABLE.lock(cur_tid);
        let table = guard.get_or_init();
        let st = table.entry(tid, stamp, create);
        let restore = if tid == cur_tid {
            st.as_ref().map(|s| restore_priority(&s.target_native))
        } else {
            table.0.get(&cur_tid).map(|(_, s)| restore_priority(&s.target_native))
        };
        (st, restore)
    };
    if let Some(p) = clear_table_boost_priority(&TABLE_BOOSTED_TID, cur_tid, cur_restore) {
        let _ = native_set(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
    }
    let state = state?;
    if tid == cur_tid {
        SELF_ENTRY.with(|c| *c.borrow_mut() = Some((tid, Arc::clone(&state))));
    }
    Some((tid, state))
}

fn virtualized(active: bool, worker: bool) -> bool {
    active || worker
}

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    #[link_name = "NtSetInformationThread"]
    fn native_set(thread: HANDLE, class: u32, data: *const c_void, len: u32) -> i32;
    #[link_name = "NtQueryInformationThread"]
    fn native_query(thread: HANDLE, class: u32, data: *mut c_void, len: u32, ret: *mut u32) -> i32;
    #[link_name = "NtQueryInformationProcess"]
    fn query_process(process: HANDLE, class: u32, data: *mut c_void, len: u32, ret: *mut u32) -> i32;
    fn NtQueryEvent(event: HANDLE, class: u32, info: *mut c_void, len: u32, ret: *mut u32) -> i32;
}

// Workers can enter guest code directly after an infinite startup event.
// The native wait must run outside all activity guards and locks.
pub(crate) unsafe extern "system" fn WaitForSingleObject(handle: HANDLE, timeout: u32) -> u32 {
    if timeout != thr::INFINITE || !super::super::era32::active() {
        return thr::WaitForSingleObject(handle, timeout);
    }
    let saved = fnd::GetLastError();
    let worker = lookup_self(false).filter(|(_, state)| {
        state.begin_startup_wait(|| {
            let mut basic = [0i32; 2];
            NtQueryEvent(handle, 0, basic.as_mut_ptr().cast(), 8, std::ptr::null_mut()) >= 0
        })
    });
    fnd::SetLastError(saved);
    let result = thr::WaitForSingleObject(handle, timeout);
    if let Some((_, state)) = worker {
        let saved = fnd::GetLastError();
        state.finish_startup_wait(result == fnd::WAIT_OBJECT_0);
        fnd::SetLastError(saved);
    }
    result
}

// Some guest syscall thunks place their input in the caller's home area and
// enter with only 8-byte stack alignment. Give Rust its own aligned home area.
#[unsafe(naked)]
pub(crate) unsafe extern "system" fn NtSetInformationThread(
    _thread: HANDLE, _class: u32, _data: *const c_void, _len: u32,
) -> i32 {
    core::arch::naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "and rsp, -16",
        "sub rsp, 32",
        "call {}",
        "mov rsp, rbp",
        "pop rbp",
        "ret",
        sym set_thread,
    )
}

// Leave space above runnable workers for dispatch and inspection. Preserve
// the highest three levels without requesting real-time scheduling.
fn variable_priority(value: i32) -> i32 {
    match value {
        7 => 10,
        8 => 11,
        9..=28 => 12,
        29..=31 => value - 16,
        _ => value,
    }
}

unsafe fn thread_affinity(thread: HANDLE) -> usize {
    #[repr(C)]
    struct BasicAffinity {
        exit_status: i32,
        teb: *mut c_void,
        client_id: [usize; 2],
        affinity: usize,
        priority: i32,
        base_priority: i32,
    }
    let mut info = MaybeUninit::<BasicAffinity>::zeroed();
    if native_query(
        thread,
        0,
        info.as_mut_ptr().cast(),
        size_of::<BasicAffinity>() as u32,
        std::ptr::null_mut(),
    ) >= 0 {
        info.assume_init().affinity
    } else {
        0
    }
}

unsafe extern "system" fn set_thread(thread: HANDLE, class: u32, data: *const c_void, len: u32) -> i32 {
    let era32 = super::super::era32::active();
    if class != ACTUAL_BASE_PRIORITY || len != 4 || !virtualized(era32, super::is_child()) {
        return native_set(thread, class, data, len);
    }
    let mut value = 0i32;
    if windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
        thr::GetCurrentProcess(), data, (&mut value as *mut i32).cast(), 4, std::ptr::null_mut(),
    ) == 0 {
        return fnd::STATUS_ACCESS_VIOLATION;
    }
    let mapped = variable_priority(value);
    let Some((tid, state)) = lookup(thread, true) else {
        return native_set(thread, class, (&mapped as *const i32).cast(), 4);
    };
    let external = tid != thr::GetCurrentThreadId();
    let current = if external {
        let Some((_, caller)) = lookup_self(true) else {
            return fnd::STATUS_UNSUCCESSFUL;
        };
        caller
    } else { Arc::clone(&state) };
    let same_single_core = external
        && era32
        && value == RUNNABLE
        && {
            let ca = thread_affinity(thr::GetCurrentThread());
            let ta = thread_affinity(thread);
            ca != 0 && ca.is_power_of_two() && ca == ta
        };
    state.assign_with_handoff(&current, value, external, era32, same_single_core, Some(&state),
        || native_set(thread, class, (&mapped as *const i32).cast(), 4),
        |winning| {
            let m = variable_priority(winning);
            let _ = native_set(thread, class, (&m as *const i32).cast(), 4);
        },
        |stop| state.transition(thread, stop))
}

// A four-byte base-priority query works on native Windows. If the host
// rejects this layout, reconstruct it from the thread and process priorities.
pub(crate) unsafe extern "system" fn NtQueryInformationThread(
    thread: HANDLE, class: u32, data: *mut c_void, len: u32, ret: *mut u32,
) -> i32 {
    let status = native_query(thread, class, data, len, ret);
    if class != ACTUAL_BASE_PRIORITY || len != 4 {
        return status;
    }
    let status = if status == fnd::STATUS_INFO_LENGTH_MISMATCH && thr::GetProcessIdOfThread(thread) == thr::GetCurrentProcessId() {
        basic_priority(thread, data, ret)
    } else { status };
    let active = super::super::era32::active();
    if status < 0 || !virtualized(active, super::is_child()) {
        return status;
    }
    if let Some((tid, state)) = lookup(thread, false) {
        let local = tid == thr::GetCurrentThreadId();
        let current = if local {
            Arc::clone(&state)
        } else {
            let Some((_, caller)) = lookup_self(true) else { return status };
            caller
        };
        let value = state.query_from(&current, active && local, None);
        if let Some(p) = value {
            if !crate::util::write_current_process_checked(data as usize, &p.to_ne_bytes()) {
                return fnd::STATUS_ACCESS_VIOLATION;
            }
        }
    }
    status
}

unsafe fn basic_priority(thread: HANDLE, data: *mut c_void, ret: *mut u32) -> i32 {
    let mut info = MaybeUninit::<ThreadBasicInformation>::zeroed();
    let status = native_query(thread, 0, info.as_mut_ptr().cast(), size_of::<ThreadBasicInformation>() as u32, std::ptr::null_mut());
    if status < 0 {
        return status;
    }
    // ThreadBasicInformation reports a signed offset, including zero for
    // normal priority. Its other priority field includes temporary boosts.
    let mut process = MaybeUninit::<thr::PROCESS_BASIC_INFORMATION>::zeroed();
    let status = query_process(thr::GetCurrentProcess(), 0, process.as_mut_ptr().cast(),
        size_of::<thr::PROCESS_BASIC_INFORMATION>() as u32, std::ptr::null_mut());
    if status < 0 {
        return status;
    }
    let base = process.assume_init().BasePriority;
    let (low, high) = if base < 16 { (1, 15) } else { (16, 31) };
    let value = (base + info.assume_init().base_priority).clamp(low, high);
    if !crate::util::write_current_process_checked(data as usize, &value.to_ne_bytes())
        || (!ret.is_null() && !crate::util::write_current_process_checked(ret as usize, &4u32.to_ne_bytes()))
    {
        return fnd::STATUS_ACCESS_VIOLATION;
    }
    fnd::STATUS_SUCCESS
}

#[cfg(all(test, feature = "t-core-host"))]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    #[test]
    fn tracked_priority_survives_host_boosts_and_expires_on_tid_reuse() {
        let mut table = Priorities::default();
        let state = table.entry(101, 42, true).unwrap();
        assert_eq!(state.set(2, false, || 0), 0);
        let reported = |host: i32| state.query(false, Duration::ZERO).unwrap_or(host);
        assert_eq!(reported(15), 2);
        assert_eq!(state.set(6, true, || fnd::STATUS_INVALID_HANDLE), fnd::STATUS_INVALID_HANDLE);
        assert_eq!(reported(15), 2);
        assert!(table.entry(102, 42, false).is_none());
        assert!(table.entry(101, 43, false).is_none());
        let new = table.entry(101, 43, true).unwrap();
        assert_eq!(new.query(false, Duration::ZERO), None);
        assert!(virtualized(false, true));
        assert!(virtualized(true, false));
        assert!(!virtualized(false, false));
    }

    #[test]
    fn self_query_can_time_out_and_a_runnable_assignment_wakes_it() {
        let state = Arc::<GuestPriority>::default();
        state.set(2, false, || 0);
        assert_eq!(state.query(true, Duration::from_millis(1)), Some(2));
        let (send, receive) = std::sync::mpsc::channel();
        let other = Arc::clone(&state);
        let guard = state.assignment.lock().unwrap();
        let waiter = std::thread::spawn(move || {
            send.send(other.query(true, Duration::from_secs(10))).unwrap();
        });
        drop(guard);
        assert!(receive.recv_timeout(Duration::from_millis(20)).is_err());
        state.set(RUNNABLE, true, || 0);
        assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), Some(RUNNABLE));
        waiter.join().unwrap();
    }

    #[test]
    fn inspecting_a_suspended_condvar_waiter_never_acquires_a_second_stop() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64};
        for startup in [false, true] {
            let state = Arc::<GuestPriority>::default();
            state.set(6, true, || 0);
            if startup { assert!(state.begin_startup_wait(|| true)); }
            state.set(2, startup, || 0);
            let other = state.clone();
            let worker = std::thread::spawn(move || {
                if startup {
                    other.finish_startup_wait(true);
                    other.query(false, Duration::ZERO)
                } else {
                    other.query(true, Duration::from_secs(10))
                }
            });
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !state.assignment.lock().unwrap().condvar_parked {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
            let h = worker.as_raw_handle();
            let mut transitions = 0;
            unsafe {
                #[repr(align(16))]
                struct Aligned(CONTEXT);
                let mut ctx: Aligned = std::mem::zeroed();
                ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64;
                let before = thr::SuspendThread(h);
                let sync = GetThreadContext(h, &mut ctx.0);
                let original = state.query(false, Duration::ZERO);
                let raised = state.assign(8, true, || 0, |_| { transitions += 1; true });
                let inspected = GetThreadContext(h, &mut ctx.0);
                let restored = state.assign(2, true, || 0, |_| { transitions += 1; true });
                let count = thr::ResumeThread(h);
                assert_eq!((before, count), (0, 1));
                assert_ne!(sync, 0);
                assert_ne!(inspected, 0);
                assert_eq!(original, Some(2));
                assert_eq!((raised, restored, transitions), (0, 0, 0));
            }
            std::thread::sleep(Duration::from_millis(10));
            assert!(state.assignment.lock().unwrap().condvar_parked);
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
            state.assign(6, true, || 0, |_| panic!("no stop to release"));
            assert_eq!(worker.join().unwrap(), Some(6));
            assert!(!state.assignment.lock().unwrap().condvar_parked);
        }
    }

    #[test]
    fn event_startup_parks_cooperatively_then_preemption_uses_one_native_count() {
        let state = Arc::<GuestPriority>::default();
        state.set(8, true, || 0);
        assert!(!state.begin_startup_wait(|| false));
        assert!(state.begin_startup_wait(|| true));
        for _ in 0..2 {
            state.assign(2, true, || 0, |_| panic!("already waiting for dispatch"));
        }
        let (send, receive) = std::sync::mpsc::channel();
        let other = Arc::clone(&state);
        let worker = std::thread::spawn(move || {
            send.send(false).unwrap();
            other.finish_startup_wait(true);
            send.send(true).unwrap();
        });
        assert!(!receive.recv_timeout(Duration::from_secs(2)).unwrap());
        assert!(receive.recv_timeout(Duration::from_millis(20)).is_err());
        state.assign(6, true, || 0, |_| panic!("no native count"));
        assert!(receive.recv_timeout(Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
        assert!(!state.begin_startup_wait(|| panic!("startup complete")));
        let mut calls = Vec::new();
        for p in [2, 2, 6] {
            state.assign(p, true, || 0, |stop| { calls.push(stop); true });
        }
        assert_eq!(calls, [true, false]);
    }

    #[test]
    fn a_completed_event_or_non_event_cannot_exempt_a_running_worker_from_preemption() {
        for event in [true, false] {
            let state = GuestPriority::default();
            state.set(6, true, || 0);
            if state.begin_startup_wait(|| event) { state.finish_startup_wait(true); }
            let mut calls = Vec::new();
            state.assign(2, true, || 0, |stop| {
                calls.push(stop);
                assert_eq!(state.query(true, Duration::from_secs(1)), Some(2));
                true
            });
            state.assign(6, true, || 0, |stop| { calls.push(stop); true });
            assert_eq!(calls, [true, false]);
        }
    }

    #[test]
    fn external_park_owns_one_count_and_preserves_a_guest_suspend() {
        let state = GuestPriority::default();
        let mut count = 1;
        let mut calls = Vec::new();
        for (p, foreign) in [(8, true), (4, true), (2, true), (2, true), (1, true), (4, true), (6, true), (7, true), (2, false)] {
            assert_eq!(state.assign(p, foreign, || 0, |stop| {
                assert!(state.assignment.try_lock().is_ok());
                count += if stop { 1 } else { -1 };
                calls.push((p, count));
                true
            }), 0);
        }
        assert_eq!(calls, [(2, 2), (6, 1)]);
        assert_eq!(count, 1);
    }

    #[test]
    fn wake_during_a_stop_is_reconciled_without_an_extra_count() {
        let state = GuestPriority::default();
        let mut calls = Vec::new();
        state.assign(2, true, || 0, |stop| {
            calls.push(stop);
            if stop { state.assign(6, true, || 0, |_| panic!("already changing")); }
            true
        });
        assert_eq!(calls, [true, false]);
        assert_eq!(state.query(false, Duration::ZERO), Some(6));
        assert!(!state.assignment.lock().unwrap().suspended_by_ucl);
    }

    #[test]
    fn failed_suspend_never_resumes_a_guest_stop_and_failed_wake_can_retry() {
        let state = GuestPriority::default();
        assert!(state.assign(2, true, || 0, |_| false) < 0);
        state.assign(2, false, || 0, |_| panic!("must never suspend self"));
        state.assign(6, true, || 0, |_| panic!("no count owned"));
        state.set(2, true, || 0);
        assert!(state.assign(6, true, || 0, |_| false) < 0);
        assert!(state.assignment.lock().unwrap().suspended_by_ucl);
        assert_eq!(state.assign(6, true, || 0, |stop| !stop), 0);
        assert!(!state.assignment.lock().unwrap().suspended_by_ucl);
        let _active = Active::enter(&state);
        assert!(state.busy());
    }

    #[test]
    fn preemption_stops_an_active_worker_until_a_runnable_assignment() {
        use std::os::windows::io::AsRawHandle;
        use std::sync::atomic::AtomicBool;
        let ticks = Arc::new(AtomicU32::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let (counter, exit) = (ticks.clone(), done.clone());
        let (send, receive) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            send.send(()).unwrap();
            while !exit.load(Ordering::Acquire) {
                counter.fetch_add(1, Ordering::Relaxed);
                std::hint::spin_loop();
            }
        });
        receive.recv().unwrap();
        let handle = worker.as_raw_handle();
        let state = GuestPriority::default();
        let assign = |p| state.assign(p, true, || 0, |stop| unsafe { state.transition(handle, stop) });
        assign(6);
        assign(8);
        let stop = assign(2);
        let before = ticks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(12));
        let after = ticks.load(Ordering::Relaxed);
        let wake = assign(6);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while ticks.load(Ordering::Relaxed) == after && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        done.store(true, Ordering::Release);
        assert_eq!((stop, wake), (0, 0));
        assert_eq!(before, after);
        assert_ne!(ticks.load(Ordering::Relaxed), after);
        worker.join().unwrap();
    }

    #[test]
    fn native_suspend_pairs_with_a_worker_and_leaves_existing_counts_alone() {
        use std::os::windows::io::AsRawHandle;
        let (send, receive) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || { let _ = receive.recv_timeout(Duration::from_secs(5)); });
        let handle = worker.as_raw_handle();
        unsafe {
            let state = GuestPriority::default();
            let original = thr::SuspendThread(handle);
            assert_eq!(original, 0);
            let stop = state.assign(2, true, || 0, |s| state.transition(handle, s));
            let wake = state.assign(6, true, || 0, |s| state.transition(handle, s));
            let count = thr::ResumeThread(handle);
            assert_eq!((stop, wake, count), (0, 0, 1));
        }
        let _ = send.send(());
        worker.join().unwrap();
    }

    #[test]
    fn preemption_can_arrive_during_a_native_self_demotion() {
        let state = GuestPriority::default();
        let caller = GuestPriority::default();
        state.set(8, true, || 0);
        let mut calls = Vec::new();
        state.set(2, false, || {
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
            for value in [2, 6] {
                state.assign_from(&caller, value, true, false, || 0, |_| {}, |stop| {
                    assert_eq!(caller.in_priority_rs.load(Ordering::SeqCst), 0);
                    assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
                    calls.push(stop);
                    true
                });
            }
            0
        });
        assert_eq!(calls, [true, false]);
        assert_eq!(state.query(false, Duration::ZERO), Some(6));
    }

    #[test]
    fn a_late_return_from_a_self_demotion_cannot_undo_a_wake() {
        let state = GuestPriority::default();
        state.set(2, false, || state.set(31, true, || 0));
        assert_eq!(state.query(true, Duration::ZERO), Some(31));
        assert_eq!(variable_priority(31), 15);
    }

    #[test]
    fn guest_dispatch_priorities_stay_in_the_variable_band() {
        assert_eq!([2, 4, 6, 7, 8, 15, 16, 29, 30, 31].map(variable_priority), [2, 4, 6, 10, 11, 12, 12, 13, 14, 15]);
        assert!((16..=31).all(|p| (12..=15).contains(&variable_priority(p))));
        assert!((1..31).all(|p| variable_priority(p) <= variable_priority(p + 1)));
        assert_eq!([-1, 0, 32].map(variable_priority), [-1, 0, 32]);
    }

    #[test]
    fn four_byte_base_priority_agrees_with_basic_info_and_optional_length() {
        unsafe {
            let thread = thr::GetCurrentThread();
            let mut out = [0i32, 0x1234];
            let mut len = 0;
            assert_eq!(NtQueryInformationThread(thread, ACTUAL_BASE_PRIORITY, out.as_mut_ptr().cast(), 4, &mut len), 0);
            assert_eq!((len, out[1]), (4, 0x1234));
            let mut base = 0i32;
            let ptr = (&mut base as *mut i32).cast();
            assert_eq!(basic_priority(thread, ptr, null_mut()), 0);
            assert_eq!(base, out[0]);
            len = 0;
            assert_eq!(basic_priority(thread, ptr, &mut len), 0);
            assert_eq!(len, 4);
        }
    }

    #[test]
    fn table_lock_marks_only_its_holder_busy() {
        let holder = GuestPriority { tid: 4001, ..GuestPriority::default() };
        let bystander = GuestPriority { tid: 4002, ..GuestPriority::default() };
        assert!(!holder.busy());
        assert!(!bystander.busy());
        {
            let _guard = TABLE.lock(holder.tid);
            assert!(holder.busy());
            assert!(!bystander.busy());
        }
        assert!(!holder.busy());
        assert!(!bystander.busy());
    }

    #[test]
    fn self_demotion_parks_cooperatively_until_external_wake() {
        let state = Arc::<GuestPriority>::default();
        state.set(31, false, || 0);
        let (send, receive) = std::sync::mpsc::channel();
        let other = Arc::clone(&state);
        let worker = std::thread::spawn(move || {
            let status = other.assign_from(&other, PARKED, false, true, || panic!("must park without native demotion"), |_| {}, |_| panic!("must not suspend self"));
            send.send((status, other.query(false, Duration::ZERO))).unwrap();
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !state.assignment.lock().unwrap().condvar_parked {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
        assert_eq!(state.query(false, Duration::ZERO), Some(PARKED));
        assert!(receive.recv_timeout(Duration::from_millis(20)).is_err());
        state.assign(RUNNABLE, true, || 0, |_| panic!("no native count"));
        assert_eq!(receive.recv_timeout(Duration::from_secs(2)).unwrap(), (0, Some(RUNNABLE)));
        worker.join().unwrap();
    }

    #[test]
    fn startup_wait_after_unapplied_demotion_still_parks_cooperatively() {
        let state = Arc::<GuestPriority>::default();
        state.set(8, true, || 0);
        // Simulate a failed native suspend during early demotion before the
        // worker reaches its startup event wait.
        assert!(state.assign(2, true, || 0, |_| false) < 0);
        assert!(state.begin_startup_wait(|| true));
        let (send, receive) = std::sync::mpsc::channel();
        let other = Arc::clone(&state);
        let worker = std::thread::spawn(move || {
            send.send(false).unwrap();
            other.finish_startup_wait(true);
            send.send(true).unwrap();
        });
        assert!(!receive.recv_timeout(Duration::from_secs(2)).unwrap());
        assert!(receive.recv_timeout(Duration::from_millis(20)).is_err());
        state.assign(6, true, || 0, |_| panic!("no native count"));
        assert!(receive.recv_timeout(Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
    }

    #[test]
    fn late_stale_assignment_restores_winning_priority_and_boost_respects_wake() {
        let state = GuestPriority::default();
        let caller = GuestPriority::default();
        let mut restored = Vec::new();
        assert_eq!(restore_priority(&state.target_native), PARKED);
        // Simulate an earlier demotion to PARKED completing after a newer wake to RUNNABLE.
        state.assign_from(
            &caller,
            PARKED,
            true,
            false,
            || {
                assert_eq!(state.set(RUNNABLE, true, || 0), 0);
                0
            },
            |winning| restored.push(winning),
            |_| panic!("stale demotion must not suspend"),
        );
        assert_eq!(restored, [RUNNABLE]);
        assert_eq!(state.query(false, Duration::ZERO), Some(RUNNABLE));
        assert_eq!(restore_priority(&state.target_native), variable_priority(RUNNABLE));

        // A later wake to priority 31 maps to variable band 15 when restoring from a boost.
        assert_eq!(state.set(31, true, || 0), 0);
        assert_eq!(restore_priority(&state.target_native), variable_priority(31));
    }

    #[test]
    fn park_self_does_not_lose_concurrent_in_flight_wake() {
        let state = Arc::<GuestPriority>::default();
        let caller = Arc::<GuestPriority>::default();
        let (in_apply_tx, in_apply_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let target = Arc::clone(&state);
        let waker = std::thread::spawn(move || {
            target.assign_from(
                &caller,
                RUNNABLE,
                true,
                false,
                || {
                    in_apply_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                    0
                },
                |_| {},
                |_| panic!("wake must not suspend"),
            )
        });

        in_apply_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let self_state = Arc::clone(&state);
        let parker = std::thread::spawn(move || {
            let st = self_state.assign_from(
                &self_state,
                PARKED,
                false,
                true,
                || 0,
                |_| {},
                |_| panic!("park_self must not suspend self"),
            );
            done_tx.send((st, self_state.query(false, Duration::ZERO))).unwrap();
        });

        std::thread::sleep(Duration::from_millis(1));
        release_tx.send(()).unwrap();
        assert_eq!(waker.join().unwrap(), 0);
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), (0, Some(RUNNABLE)));
        parker.join().unwrap();
    }

    #[test]
    fn clearing_table_boost_restores_target_native_instead_of_clobbering_to_parked() {
        let boosted = AtomicU32::new(777);
        assert_eq!(clear_table_boost_priority(&boosted, 888, Some(RUNNABLE)), None);
        assert_eq!(boosted.load(Ordering::SeqCst), 777);
        assert_eq!(
            clear_table_boost_priority(&boosted, 777, Some(variable_priority(31))),
            Some(variable_priority(31))
        );
        assert_eq!(boosted.load(Ordering::SeqCst), 0);
        assert_eq!(clear_table_boost_priority(&boosted, 777, Some(PARKED)), None);
        boosted.store(777, Ordering::SeqCst);
        assert_eq!(clear_table_boost_priority(&boosted, 777, None), None);
        assert_eq!(boosted.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn voluntary_same_core_swap_defers_target_wake_until_caller_parks() {
        let old = Arc::new(GuestPriority { tid: 10, ..GuestPriority::default() });
        let new = Arc::new(GuestPriority { tid: 20, ..GuestPriority::default() });
        old.set(RUNNABLE, false, || 0);
        old.set(RUNNABLE + 1, false, || 0);
        new.set(RUNNABLE, false, || 0);

        let (woke_tx, woke_rx) = std::sync::mpsc::channel();
        let new_worker = Arc::clone(&new);
        let waiter = std::thread::spawn(move || {
            new_worker.assign_from(&new_worker, PARKED, false, true, || 0, |_| {}, |_| panic!("no self suspend"));
            woke_tx.send(new_worker.query(false, Duration::ZERO)).unwrap();
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !new.assignment.lock().unwrap().condvar_parked {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }

        // Pre-spawn parker so thread creation cannot push us past the 2 ms handoff bound.
        let (go_park_tx, go_park_rx) = std::sync::mpsc::channel();
        let old_worker = Arc::clone(&old);
        let parker = std::thread::spawn(move || {
            go_park_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            old_worker.assign_from(&old_worker, PARKED, false, true, || 0, |_| {}, |_| panic!("no self suspend"));
        });

        // Caller at priority 7 raises condvar-parked peer on the same single core to 6:
        // peer must remain held until caller actually yields in park_self.
        new.assign_with_handoff(&old, RUNNABLE, true, true, true, Some(&new), || 0, |_| {}, |_| panic!("no suspend"));
        assert!(new.assignment.lock().unwrap().handoff_held);
        assert_eq!(new.query(false, Duration::ZERO), Some(RUNNABLE));
        old.set(31, false, || 0);
        assert!(woke_rx.try_recv().is_err());

        // Once caller parks itself, the deferred wake fires immediately.
        go_park_tx.send(()).unwrap();
        assert_eq!(woke_rx.recv_timeout(Duration::from_secs(2)).unwrap(), Some(RUNNABLE));
        assert!(!new.assignment.lock().unwrap().handoff_held);
        waiter.join().unwrap();

        let park_deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !old.assignment.lock().unwrap().condvar_parked {
            assert!(std::time::Instant::now() < park_deadline);
            std::thread::yield_now();
        }
        old.set(RUNNABLE, true, || 0);
        parker.join().unwrap();
    }

    #[test]
    fn handoff_hold_expires_after_bounded_deadline_if_caller_never_parks() {
        let holder = Arc::new(GuestPriority { tid: 30, ..GuestPriority::default() });
        let peer = Arc::new(GuestPriority { tid: 40, ..GuestPriority::default() });
        holder.set(RUNNABLE, false, || 0);
        holder.set(RUNNABLE + 1, false, || 0);
        peer.set(RUNNABLE, false, || 0);

        let (woke_tx, woke_rx) = std::sync::mpsc::channel();
        let peer_worker = Arc::clone(&peer);
        let waiter = std::thread::spawn(move || {
            peer_worker.assign_from(&peer_worker, PARKED, false, true, || 0, |_| {}, |_| panic!("no self suspend"));
            woke_tx.send(peer_worker.query(false, Duration::ZERO)).unwrap();
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !peer.assignment.lock().unwrap().condvar_parked {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }

        // Holder raises peer on the same single core and never parks itself:
        // the bounded 25 ms handoff window must expire and let peer proceed.
        peer.assign_with_handoff(&holder, RUNNABLE, true, true, true, Some(&peer), || 0, |_| {}, |_| panic!("no suspend"));
        assert!(peer.assignment.lock().unwrap().handoff_held);
        assert_eq!(woke_rx.recv_timeout(Duration::from_millis(200)).unwrap(), Some(RUNNABLE));
        assert!(!peer.assignment.lock().unwrap().handoff_held);
        waiter.join().unwrap();
    }

    #[test]
    fn voluntary_same_core_swap_defers_suspended_peer_resume_until_caller_parks() {
        let old = Arc::new(GuestPriority { tid: 50, ..GuestPriority::default() });
        let new = Arc::new(GuestPriority { tid: 60, ..GuestPriority::default() });
        old.set(RUNNABLE, false, || 0);
        old.set(RUNNABLE + 1, false, || 0);
        assert!(old.entered_voluntary_swap.load(Ordering::SeqCst));

        // Preempt peer externally so it is suspended_by_ucl (not condvar_parked).
        assert_eq!(new.assign(RUNNABLE, true, || 0, |_| true), 0);
        assert_eq!(new.assign(PARKED, true, || 0, |stop| stop), 0);
        assert!(new.assignment.lock().unwrap().suspended_by_ucl);

        // Voluntary 6 -> 7 caller waking suspended same-core peer to 6 must defer ResumeThread.
        let mut immediate_transitions = 0u32;
        assert_eq!(
            new.assign_with_handoff(
                &old,
                RUNNABLE,
                true,
                true,
                true,
                Some(&new),
                || 0,
                |_| {},
                |_| { immediate_transitions += 1; true },
            ),
            0
        );
        assert_eq!(immediate_transitions, 0);
        {
            let a = new.assignment.lock().unwrap();
            assert!(a.handoff_held);
            assert!(a.deferred_resume);
            assert!(a.suspended_by_ucl);
        }

        // Raising self from 7 -> 31 must keep the suspended peer deferred.
        old.set(31, false, || 0);
        assert!(new.assignment.lock().unwrap().suspended_by_ucl);

        // Releasing deferred wakes (as park_self does) resumes the peer exactly once.
        let mut resumed = Vec::new();
        old.release_deferred_wakes_with(|tid| { resumed.push(tid); true });
        assert_eq!(resumed, [60]);
        {
            let a = new.assignment.lock().unwrap();
            assert!(!a.handoff_held);
            assert!(!a.deferred_resume);
            assert!(!a.suspended_by_ucl);
            assert!(!a.changing);
        }
    }

    #[test]
    fn external_demotion_waits_for_in_flight_transition_before_returning() {
        let target = Arc::new(GuestPriority { tid: 70, ..GuestPriority::default() });
        let caller_a = Arc::new(GuestPriority { tid: 71, ..GuestPriority::default() });
        let caller_b = Arc::new(GuestPriority { tid: 72, ..GuestPriority::default() });
        target.set(RUNNABLE, true, || 0);

        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();

        // Thread A starts an external demotion (SuspendThread in flight).
        let t_a = Arc::clone(&target);
        let c_a = Arc::clone(&caller_a);
        let a_handle = std::thread::spawn(move || {
            t_a.assign_from(
                &c_a,
                PARKED,
                true,
                true,
                || 0,
                |_| {},
                |stop| {
                    assert!(stop);
                    in_tx.send(()).unwrap();
                    go_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                    true
                },
            )
        });
        in_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Thread B issues an external demotion while A is mid-transition:
        // B must NOT return until A finishes and marks suspended_by_ucl = true.
        let (b_done_tx, b_done_rx) = std::sync::mpsc::channel();
        let t_b = Arc::clone(&target);
        let c_b = Arc::clone(&caller_b);
        let b_handle = std::thread::spawn(move || {
            let st = t_b.assign_from(&c_b, PARKED, true, true, || 0, |_| {}, |_| true);
            b_done_tx.send((st, t_b.assignment.lock().unwrap().suspended_by_ucl)).unwrap();
        });
        assert!(b_done_rx.recv_timeout(Duration::from_millis(10)).is_err());

        go_tx.send(()).unwrap();
        assert_eq!(a_handle.join().unwrap(), 0);
        assert_eq!(b_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), (0, true));
        b_handle.join().unwrap();
    }

    #[test]
    fn transition_busy_backoff_waits_past_multi_ms_busy_window_before_giving_up() {
        let state = Arc::new(GuestPriority { tid: 80, ..GuestPriority::default() });
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let worker_state = Arc::clone(&state);
        let holder = std::thread::spawn(move || {
            let _active = Active::enter(&worker_state);
            std::thread::sleep(Duration::from_millis(8));
        });
        let checker = Arc::clone(&state);
        let waiter = std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let mut attempt = 0u32;
            let mut slept = 0u32;
            let mut yielded = 0u32;
            let ok = loop {
                if !checker.busy() {
                    break true;
                }
                if !wait_for_unbusy_step(
                    attempt,
                    started,
                    Duration::from_millis(100),
                    |ms| { slept += 1; std::thread::sleep(Duration::from_millis(ms as u64)); },
                    || { yielded += 1; std::thread::yield_now(); },
                ) {
                    break false;
                }
                attempt = attempt.saturating_add(1);
            };
            done_tx.send((ok, slept, yielded, attempt)).unwrap();
        });
        let (ok, slept, _yielded, _attempt) = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(ok, "busy backoff should wait for an 8 ms critical section instead of giving up");
        assert!(slept >= 1, "expected Sleep(1) backoff after spin/yield phase");
        holder.join().unwrap();
        waiter.join().unwrap();
    }

    #[test]
    fn unrelated_classes_and_sizes_keep_native_status() {
        unsafe {
            let thread = thr::GetCurrentThread();
            for (class, len) in [(u32::MAX, 4), (ACTUAL_BASE_PRIORITY, 1)] {
                assert_eq!(NtQueryInformationThread(thread, class, null_mut(), len, null_mut()),
                    native_query(thread, class, null_mut(), len, null_mut()));
                assert_eq!(NtSetInformationThread(thread, class, null_mut(), len),
                    native_set(thread, class, null_mut(), len));
            }
        }
    }
}

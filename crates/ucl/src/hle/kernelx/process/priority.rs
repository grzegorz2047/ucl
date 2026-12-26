//! ERA execution contexts can request priorities above the desktop variable range.
use super::{c_void, fnd, thr, HANDLE};
use crate::tls::ThreadBasicInformation;
use std::collections::HashMap;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

const ACTUAL_BASE_PRIORITY: u32 = 25;
const RUNNABLE: i32 = 6;
const PARKED: i32 = 2;
const HELPER_PRIORITY: i32 = variable_priority(RUNNABLE) + 1;
const MAX_HELPER_LOGS: u32 = 32;
const INHERIT_PRIORITY: i32 = 15;

// `active_site` of a thread inside a `NoSuspendGuard`.
const NO_SUSPEND_SITE: u32 = 20;

static TABLE_BOOSTED_TID: AtomicU32 = AtomicU32::new(0);
static TABLE_GEN: AtomicU64 = AtomicU64::new(0);
// Tracks guest/host threads holding a short critical lock outside priority.rs
// before they have a GuestPriority entry in TABLE.
static UNTRACKED_ACTIVE: [AtomicU32; 32] = [const { AtomicU32::new(0) }; 32];

thread_local! {
    static LAST_TABLE_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn untracked_active_has(tid: u32) -> bool {
    tid != 0 && UNTRACKED_ACTIVE.iter().any(|s| s.load(Ordering::SeqCst) == tid)
}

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
        let mut stepped_down = None;
        while self
            .owner
            .compare_exchange_weak(0, tid, Ordering::SeqCst, Ordering::Relaxed)
            .is_err()
        {
            spins = spins.wrapping_add(1);
            if spins & 1023 == 64 {
                // The owner may be a guest thread that was preempted on this
                // very processor. SwitchToThread does not let it run there.
                unsafe {
                    let owner = self.owner.load(Ordering::SeqCst);
                    if owner != 0 && owner != tid && lend_table_owner(self, owner) && stepped_down.is_none() {
                        stepped_down = step_below_ceiling();
                    }
                }
            } else if spins & 63 == 0 {
                unsafe { thr::SwitchToThread() };
            } else {
                std::hint::spin_loop();
            }
        }
        if let Some(own) = stepped_down { unsafe { set_own_native(own) }; }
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

unsafe fn set_own_native(priority: i32) {
    native_set(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&priority as *const i32).cast(), 4);
}

/// Steps an interrupt thread one level below the ceiling, so that a thread
/// raised to the ceiling on the same processor runs at once. It still outranks
/// every other thread there. Returns the priority to go back to.
unsafe fn step_below_ceiling() -> Option<i32> {
    let mut own = 0i32;
    let status = native_query(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&mut own as *mut i32).cast(), 4, std::ptr::null_mut());
    if status < 0 || own != INHERIT_PRIORITY { return None; }
    set_own_native(INHERIT_PRIORITY - 1);
    Some(own)
}

/// Opens a thread that is pinned to the caller's own single processor.
unsafe fn open_same_processor(tid: u32, affinity: usize) -> Option<HANDLE> {
    const ACCESS: u32 = 0x0020 | 0x0040 | 0x0800;
    let thread = thr::OpenThread(ACCESS, 0, tid);
    if thread.is_null() { return None; }
    if affinity.is_power_of_two() && thread_affinity(thread) == affinity { return Some(thread); }
    fnd::CloseHandle(thread);
    None
}

/// The owner cannot run while we do, so it cannot leave the lock between the
/// check and the raise. It restores itself in `lookup` after the release.
unsafe fn lend_table_owner(table: &TableLock, owner: u32) -> bool {
    let Some(thread) = open_same_processor(owner, thread_affinity(thr::GetCurrentThread())) else { return false };
    let held = table.held_by(owner);
    if held {
        TABLE_BOOSTED_TID.store(owner, Ordering::SeqCst);
        let p = INHERIT_PRIORITY;
        native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
    }
    fnd::CloseHandle(thread);
    held
}

/// Ends a boost of the current thread. An interrupt thread of the same processor can
/// assign it between the read and the change: then the newer priority must win.
fn step_down(target: &AtomicI32) {
    loop {
        let p = restore_priority(target);
        unsafe { set_own_native(p) };
        if restore_priority(target) == p { return; }
    }
}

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
    site: &'a AtomicU32,
    boosted: Option<&'a AtomicBool>,
    target_native: Option<&'a AtomicI32>,
    waiting: &'a AtomicBool,
}

impl<'a> Active<'a> {
    fn enter(owner: &'a GuestPriority, site: u32) -> Self {
        owner.active_site.store(site, Ordering::SeqCst);
        owner.in_priority_rs.fetch_add(1, Ordering::SeqCst);
        owner.waiting.store(false, Ordering::SeqCst);
        Self {
            count: &owner.in_priority_rs,
            site: &owner.active_site,
            boosted: Some(&owner.boosted_for_park),
            target_native: Some(&owner.target_native),
            waiting: &owner.waiting,
        }
    }

    fn release_for_wait(mut self) {
        self.boosted = None;
        self.target_native = None;
        // The wake takes the mutex again before the next guard is entered.
        self.waiting.store(true, Ordering::SeqCst);
        drop(self);
    }
}

impl Drop for Active<'_> {
    fn drop(&mut self) {
        if self.count.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.site.store(0, Ordering::SeqCst);
            if let (Some(flag), Some(target)) = (self.boosted, self.target_native) {
                if flag.swap(false, Ordering::SeqCst) {
                    step_down(target);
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
    woken_in_swap: bool,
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
    active_site: AtomicU32,
    waiting: AtomicBool,
    boosted_for_park: AtomicBool,
    boost_disabled: AtomicBool,
    target_native: AtomicI32,
}

unsafe fn resume_thread_by_tid(tid: u32) -> bool {
    const THREAD_SUSPEND_RESUME: u32 = 0x0002;
    let h = thr::OpenThread(THREAD_SUSPEND_RESUME, 0, tid);
    if h.is_null() {
        return false;
    }
    let prev = thr::ResumeThread(h);
    fnd::CloseHandle(h);
    if prev != u32::MAX && prev > 1 {
        static WARNED: AtomicU32 = AtomicU32::new(0);
        if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!("ERA: deferred resume(tid={tid}) left thread suspended (prev_count={prev})");
        }
    }
    prev != u32::MAX
}

const BUSY_STOP_BUDGET: Duration = Duration::from_millis(1500);
const BUSY_WARN_AFTER: Duration = Duration::from_millis(200);

fn wait_for_unbusy_step(attempt: u32, started: std::time::Instant, budget: Duration, sleep_ms: impl FnOnce(u32), yield_now: impl FnOnce()) -> bool {
    if attempt < 32 {
        std::hint::spin_loop();
        true
    } else if attempt < 256 {
        if attempt & 15 == 15 {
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
    /// Takes the assignment. An interrupt thread first raises the soaker of its
    /// processor and then assigns the thread for software interrupts. That one can
    /// own its assignment at that moment, preempted behind the raised soaker. It must
    /// run now, or both wait until Windows boosts a starved thread after seconds.
    /// The help is repeated: another assignment can lower the owner again.
    fn lock_assignment(&self) -> MutexGuard<'_, Assignment> {
        if let Ok(a) = self.assignment.try_lock() { return a; }
        let affinity = unsafe { thread_affinity(thr::GetCurrentThread()) };
        let interrupt = affinity.is_power_of_two()
            && unsafe { actual_base_priority(thr::GetCurrentThread()) }.is_some_and(|own| own >= variable_priority(RUNNABLE + 2));
        if !interrupt { return self.assignment.lock().unwrap(); }
        for attempt in 0u32.. {
            unsafe {
                if attempt % 16 == 0 || attempt > 64 {
                    // A thread that only holds a graphics lock owns no assignment.
                    let_preempted_peers_finish(affinity, |s| s.active_site.load(Ordering::SeqCst) != NO_SUSPEND_SITE);
                    // A woken thread takes its mutex again at whatever priority it has.
                    if self.tid != thr::GetCurrentThreadId() {
                        lend_preempted(self.tid, self, affinity, |s| s.waiting.load(Ordering::SeqCst));
                    }
                }
                // The owner is raised to our priority at least, so this lets it run.
                if attempt > 64 { thr::Sleep(1) } else { thr::SwitchToThread(); }
            }
            match self.assignment.try_lock() {
                Ok(a) => return a,
                Err(std::sync::TryLockError::WouldBlock) => {}
                Err(std::sync::TryLockError::Poisoned(_)) => break,
            }
        }
        self.assignment.lock().unwrap()
    }

    /// True while the thread may own a lock of this module. A thread that was
    /// woken takes the mutex again before it enters the next guard.
    fn inside(&self) -> bool {
        self.in_priority_rs.load(Ordering::SeqCst) != 0
            || untracked_active_has(self.tid)
            || self.waiting.load(Ordering::SeqCst) && self.target_native.load(Ordering::SeqCst) > PARKED
    }

    fn release_deferred_wakes(&self) {
        self.release_deferred_wakes_retry_with(self, |tid| unsafe { resume_thread_by_tid(tid) });
    }

    fn release_deferred_wakes_retry_with(&self, caller: &Self, mut resume_tid: impl FnMut(u32) -> bool) {
        // A transient failure must not strand the sole runnable peer as its
        // holder goes to sleep. Retry once without spinning on a dead handle.
        for _ in 0..2 {
            self.release_deferred_wakes_with(caller, &mut resume_tid);
            if !self.has_deferred.load(Ordering::Acquire) { break; }
        }
    }

    /// `caller` is the state of the running thread. It releases the wakes of `self`,
    /// a thread that it has stopped, or its own.
    fn release_deferred_wakes_with(&self, caller: &Self, mut resume_tid: impl FnMut(u32) -> bool) {
        if !self.has_deferred.swap(false, Ordering::SeqCst) {
            return;
        }
        let wakes = std::mem::take(&mut *self.deferred_wake.lock().unwrap());
        for target in wakes {
            let (need_resume, skipped_suspended) = {
                let _active = Active::enter(caller, 15);
                let mut a = target.lock_assignment();
                if !(a.handoff_held && a.handoff_holder == self.tid) {
                    continue;
                }
                a.handoff_held = false;
                a.handoff_holder = 0;
                if a.deferred_resume {
                    a.deferred_resume = false;
                    if a.suspended_by_ucl && !a.park_requested && !a.changing {
                        a.changing = true;
                        (true, None)
                    } else if a.suspended_by_ucl && !a.park_requested {
                        (false, Some((a.changing, a.condvar_parked, a.priority.unwrap_or(-1))))
                    } else {
                        (false, None)
                    }
                } else {
                    (false, None)
                }
            };
            if let Some((changing, condvar_parked, prio)) = skipped_suspended {
                trace_event(7, self.tid, target.tid, prio, changing as i32, condvar_parked as u32);
                static WARNED: AtomicU32 = AtomicU32::new(0);
                if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "ERA: deferred resume(tid={}) skipped while suspended (changing={}, condvar_parked={}, prio={prio})",
                        target.tid, changing, condvar_parked
                    );
                }
            }
            if need_resume {
                let ok = resume_tid(target.tid);
                let mut retry = false;
                {
                    let _active = Active::enter(caller, 16);
                    let mut a = target.lock_assignment();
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
                    } else if a.suspended_by_ucl && !a.park_requested
                        && a.priority.is_some_and(|p| p >= RUNNABLE)
                    {
                        a.handoff_held = true;
                        a.handoff_holder = self.tid;
                        a.deferred_resume = true;
                        retry = true;
                    }
                    a.changing = false;
                }
                if retry {
                    let _active = Active::enter(caller, 17);
                    self.deferred_wake.lock().unwrap().push(Arc::clone(&target));
                    self.has_deferred.store(true, Ordering::Release);
                }
                if !ok {
                    crate::xlog_warn!(
                        "ERA: deferred resume(tid={}) failed",
                        target.tid
                    );
                }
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
        transition: impl FnMut(bool) -> bool,
    ) -> i32 {
        self.assign_with_handoff_and_resumer(
            caller, value, external, park_self, same_single_core, target_arc,
            apply, restore, transition, |tid| unsafe { resume_thread_by_tid(tid) },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assign_with_handoff_and_resumer(
        &self, caller: &Self, value: i32, external: bool, park_self: bool,
        same_single_core: bool, target_arc: Option<&Arc<GuestPriority>>,
        apply: impl FnOnce() -> i32,
        restore: impl FnOnce(i32),
        mut transition: impl FnMut(bool) -> bool,
        mut resume_tid: impl FnMut(u32) -> bool,
    ) -> i32 {
        let mut apply = Some(apply);
        let mut restore = Some(restore);
        if park_self && !external && value <= PARKED {
            // Self-demoting directly into a Condvar wait avoids lowering the
            // host priority first and sitting READY at priority 2 (where the
            // Windows balance-set manager eventually boosts ready threads to
            // priority 15). Blocking on the Condvar yields the core immediately
            // to the already-runnable peer; the peer's later wake applies the
            // new native priority before notifying us.
            loop {
                let active = Active::enter(self, 1);
                let mut a = self.lock_assignment();
                if a.changing && a.park_requested {
                    // Mark condvar_parked while waiting so an external demotion
                    // cannot suspend self right as Condvar::wait re-acquires `a`.
                    a.condvar_parked = true;
                    active.release_for_wait();
                    a = self
                        .changed
                        .wait_while(a, |a| a.changing && a.park_requested)
                        .unwrap();
                    let active = Active::enter(self, 1);
                    a.condvar_parked = false;
                    if a.priority.is_some_and(|p| p >= RUNNABLE) && a.issued == a.applied {
                        a.woken_in_swap = false;
                        self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                        if a.handoff_held {
                            self.wait_parked(active, a, None);
                            return fnd::STATUS_SUCCESS;
                        }
                        drop(a);
                        drop(active);
                        self.release_deferred_wakes();
                        return fnd::STATUS_SUCCESS;
                    }
                    drop(a);
                    continue;
                }
                if a.issued != a.applied {
                    // Wait for an in-flight assignment (e.g. a concurrent external wake)
                    // to commit instead of overtaking its serial and losing its notify.
                    a.condvar_parked = true;
                    active.release_for_wait();
                    a = self
                        .changed
                        .wait_timeout_while(a, Duration::from_millis(5), |a| a.issued != a.applied)
                        .unwrap()
                        .0;
                    let active = Active::enter(self, 2);
                    a.condvar_parked = false;
                    if a.priority.is_some_and(|p| p >= RUNNABLE) && a.issued == a.applied {
                        a.woken_in_swap = false;
                        self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                        if a.handoff_held {
                            self.wait_parked(active, a, None);
                            return fnd::STATUS_SUCCESS;
                        }
                        drop(a);
                        drop(active);
                        self.release_deferred_wakes();
                        return fnd::STATUS_SUCCESS;
                    }
                    drop(a);
                    continue;
                }
                if std::mem::take(&mut a.woken_in_swap) && a.priority.is_some_and(|p| p >= RUNNABLE) {
                    // This park ends a swap that began before the wake.
                    self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                    let raised = a.priority != Some(RUNNABLE);
                    a.priority = Some(RUNNABLE);
                    self.target_native.store(RUNNABLE, Ordering::SeqCst);
                    drop(a);
                    drop(active);
                    if raised { restore.take().unwrap()(RUNNABLE); }
                    self.release_deferred_wakes();
                    return fnd::STATUS_SUCCESS;
                }
                let prev = a.priority.unwrap_or(-1);
                a.issued += 1;
                a.applied = a.issued;
                a.priority = Some(value);
                self.target_native.store(value, Ordering::SeqCst);
                self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                trace_event(1, caller.tid, self.tid, prev, value, 0x10);
                // Do not take the mutex again for the trace: nothing would mark
                // this thread as its owner while it is preempted there.
                let woke = self.wait_parked(active, a, None);
                trace_event(2, caller.tid, self.tid, value, woke.unwrap_or(-1), 0x10);
                return fnd::STATUS_SUCCESS;
            }
        }
        // Suspend-first on external demotion: if the target is currently runnable
        // and was temporarily boosted by the OS (e.g. balance-set manager), lowering
        // its base priority before SuspendThread lets it preempt the caller on
        // syscall exit before the caller can suspend it.
        let (suspend_first_serial, waited_already_stopped) = if external && value <= PARKED {
            let active = Active::enter(caller, 3);
            // Declared before `a`: the mark must outlive the mutex.
            let _woken;
            let mut a = self.lock_assignment();
            if a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked {
                active.release_for_wait();
                a = self
                    .changed
                    .wait_timeout_while(a, Duration::from_millis(50), |a| {
                        a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked
                    })
                    .unwrap()
                    .0;
                _woken = Active::enter(caller, 4);
                let startup_exempt = a.startup_park
                    || (a.startup_wait && a.applied == 1 && a.priority.is_some_and(|p| p >= RUNNABLE));
                if !a.condvar_parked && !startup_exempt && !a.suspended_by_ucl && !a.changing {
                    let prev = a.priority.unwrap_or(-1);
                    a.issued += 1;
                    let s = a.issued;
                    a.applied = s;
                    let prior = (a.priority, self.entered_voluntary_swap.load(Ordering::SeqCst));
                    a.priority = Some(value);
                    a.handoff_held = false;
                    a.handoff_holder = 0;
                    a.deferred_resume = false;
                    a.park_requested = true;
                    a.changing = true;
                    self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                    trace_event(3, caller.tid, self.tid, prev, value, 1u32 | (1u32 << 3));
                    (Some((s, prior)), false)
                } else if a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked {
                    // Timed out before the prior transition stopped the target: do not
                    // return success while the target may still execute guest code.
                    return fnd::STATUS_UNSUCCESSFUL;
                } else {
                    (None, true)
                }
            } else {
                let startup_exempt = a.startup_park
                    || (a.startup_wait && a.applied == 1 && a.priority.is_some_and(|p| p >= RUNNABLE));
                if !a.condvar_parked && !startup_exempt && !a.suspended_by_ucl && !a.changing {
                    let prev = a.priority.unwrap_or(-1);
                    a.issued += 1;
                    let s = a.issued;
                    a.applied = s;
                    let prior = (a.priority, self.entered_voluntary_swap.load(Ordering::SeqCst));
                    a.priority = Some(value);
                    a.handoff_held = false;
                    a.handoff_holder = 0;
                    a.deferred_resume = false;
                    a.park_requested = true;
                    a.changing = true;
                    self.entered_voluntary_swap.store(false, Ordering::SeqCst);
                    trace_event(3, caller.tid, self.tid, prev, value, 1u32 | (1u32 << 3));
                    (Some((s, prior)), false)
                } else {
                    (None, false)
                }
            }
        } else {
            (None, false)
        };
        let (mut stop, mut pending_apply) = if let Some((s, _)) = suspend_first_serial {
            (true, apply.take().map(|f| (s, f)))
        } else {
            let serial = {
                let _active = Active::enter(caller, 5);
                let mut a = self.lock_assignment();
                a.issued += 1;
                a.issued
            };
            // A self-demotion can spend seconds descheduled inside the syscall.
            // No priority lock is held there. A peer can still preempt us, and
            // a later successful wake takes precedence over this return.
            let status = apply.take().unwrap()();
            if status < 0 {
                let release_self = (!external && value != RUNNABLE + 1 && value != 31) || value <= PARKED;
                {
                    let _active = Active::enter(caller, 6);
                    let mut a = self.lock_assignment();
                    if serial > a.applied {
                        a.applied = serial;
                        self.changed.notify_all();
                    }
                }
                if release_self && self.has_deferred.load(Ordering::Acquire) {
                    self.release_deferred_wakes_retry_with(caller, &mut resume_tid);
                }
                return status;
            }
            let s = {
                let active = Active::enter(caller, 7);
                let mut a = self.lock_assignment();
                let prev = a.priority.unwrap_or(-1);
                if serial <= a.applied {
                    // Re-apply the winning priority outside the mutex and activity
                    // guard so a late out-of-order native priority change cannot
                    // leave the OS priority stale or hold Active across a syscall.
                    let winning = a.priority.filter(|&w| w != value);
                    let release_self = (!external && value != RUNNABLE + 1 && value != 31) || value <= PARKED;
                    self.changed.notify_all();
                    drop(a);
                    drop(active);
                    if let Some(winning) = winning {
                        restore.take().unwrap()(winning);
                    }
                    if release_self && self.has_deferred.load(Ordering::Acquire) {
                        self.release_deferred_wakes_retry_with(caller, &mut resume_tid);
                    }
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
                    } else if caller_is_swapping && !a.condvar_parked && (a.suspended_by_ucl || a.changing) {
                        // Peer was previously preempted via SuspendThread (or a stop is in flight):
                        // defer ResumeThread until the caller finishes clearing swap-active and yields at 2.
                        a.handoff_held = true;
                        a.handoff_holder = caller.tid;
                        a.deferred_resume = true;
                        defer_handoff = true;
                        defer_resume = true;
                    } else {
                        if a.handoff_held && (a.handoff_holder != caller.tid || value != RUNNABLE) {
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
                // A thread that gives up its processor goes 6 -> 7 -> 31 -> 2. On the
                // console no interrupt gets in before the 2, so one that picks this
                // thread again comes after it. Here it can come first: the 2 is then
                // the older request and must not undo the wake.
                if !external && value != 31 {
                    a.woken_in_swap = false;
                } else if external && value == RUNNABLE && self.entered_voluntary_swap.load(Ordering::SeqCst) {
                    a.woken_in_swap = true;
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
                // A deferred ResumeThread owns the old count until it returns.
                // Its completion may consume that count after this demotion.
                let must_wait_for_stop = (!waited_already_stopped || a.suspended_by_ucl)
                    && external
                    && value <= PARKED
                    && a.changing
                    && a.park_requested
                    && !a.condvar_parked;
                let skip_transition = defer_resume
                    || (a.handoff_held && a.deferred_resume)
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
                let mut active = Some(active);
                if should_release_self_deferred {
                    drop(active.take());
                    self.release_deferred_wakes_retry_with(caller, &mut resume_tid);
                }
                let final_stop = if must_wait_for_stop {
                    // Do not return to an external preemptor (e.g. an interrupt dispatcher)
                    // while another caller is still mid-transition and the target may still
                    // be executing guest code. If the prior owner finishes without stopping
                    // the target (e.g. deferred resume completed), take ownership and stop it.
                    drop(active.take());
                    let guard = Active::enter(caller, 18);
                    let a = self.lock_assignment();
                    guard.release_for_wait();
                    let (mut a, _) = self.changed.wait_timeout_while(a, Duration::from_millis(50), |a| {
                        a.changing && a.park_requested && !a.condvar_parked
                    }).unwrap();
                    let guard = Active::enter(caller, 19);
                    let unresolved = a.changing && a.park_requested && !a.condvar_parked;
                    let need_stop = !a.changing && a.park_requested && !a.suspended_by_ucl && !a.condvar_parked;
                    if need_stop { a.changing = true; }
                    drop(a);
                    drop(guard);
                    if unresolved { return fnd::STATUS_UNSUCCESSFUL; }
                    need_stop.then_some(true)
                } else {
                    next_stop
                };
                let Some(s) = final_stop else { return status; };
                s
            };
            (s, None)
        };

        // One caller owns the transition, never the mutex. A concurrent
        // request can reverse it before the native operation completes.
        let mut status = fnd::STATUS_SUCCESS;
        loop {
            let ok = transition(stop);
            let mut active = Some(Active::enter(caller, 8));
            let mut a = self.lock_assignment();
            trace_event(4, caller.tid, self.tid, stop as i32, ok as i32, (a.park_requested as u32) | ((a.suspended_by_ucl as u32) << 1));
            if !ok {
                if stop {
                    // Early startup still needs the low priority for the event wait.
                    // A running holder must keep its peer until a confirmed stop.
                    if let Some((serial, (priority, swapping))) = suspend_first_serial {
                        if a.applied == serial && serial > 2 {
                            a.priority = priority;
                            a.park_requested = false;
                            self.entered_voluntary_swap.store(swapping, Ordering::SeqCst);
                        }
                    }
                    a.handoff_held = false;
                    a.handoff_holder = 0;
                    a.deferred_resume = false;
                }
                a.changing = false;
                self.changed.notify_all();
                let tid = self.tid;
                let release = !stop && external && value <= PARKED && self.has_deferred.load(Ordering::Acquire);
                drop(a);
                drop(active.take());
                if release {
                    self.release_deferred_wakes_retry_with(caller, &mut resume_tid);
                }
                crate::xlog_warn!("ERA: priority transition(tid={tid}, stop={stop}) failed");
                return fnd::STATUS_UNSUCCESSFUL;
            }
            a.suspended_by_ucl = stop;
            if stop {
                if let Some((serial, apply_fn)) = pending_apply.take() {
                    if a.park_requested && serial == a.applied {
                        drop(a);
                        drop(active.take());
                        let st = apply_fn();
                        active = Some(Active::enter(caller, 9));
                        a = self.lock_assignment();
                        if st < 0 {
                            status = st;
                            // Reconcile exactly our suspend count in the loop below.
                            if let Some((_, (priority, swapping))) = suspend_first_serial {
                                if serial == a.applied {
                                    a.priority = priority;
                                    a.park_requested = false;
                                    self.entered_voluntary_swap.store(swapping, Ordering::SeqCst);
                                }
                            }
                        } else if serial == a.applied {
                            self.target_native.store(value, Ordering::SeqCst);
                        } else if let Some(winning) = a.priority {
                            if winning != value {
                                if let Some(r) = restore.take() {
                                    drop(a);
                                    drop(active.take());
                                    r(winning);
                                    active = Some(Active::enter(caller, 10));
                                    a = self.lock_assignment();
                                }
                            }
                        }
                    }
                }
            }
            if a.park_requested == stop
                || (stop && !a.park_requested && a.handoff_held && a.deferred_resume)
            {
                if !stop && !a.park_requested {
                    a.handoff_held = false;
                    a.handoff_holder = 0;
                    a.deferred_resume = false;
                }
                a.changing = false;
                self.changed.notify_all();
                let release = stop && external && value <= PARKED && self.has_deferred.load(Ordering::Acquire);
                drop(a);
                drop(active.take());
                if release {
                    self.release_deferred_wakes_retry_with(caller, &mut resume_tid);
                }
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

    // Disable Windows dynamic wait/I/O boosts once per tracked guest thread so
    // transient wake boosts cannot elevate a worker above its core dispatcher.
    fn disable_boost_once(&self, thread: HANDLE) {
        if !self.boost_disabled.swap(true, Ordering::SeqCst) {
            unsafe { thr::SetThreadPriorityBoost(thread, 1) };
        }
    }

    // The target may be updating a third thread's assignment. Check only the
    // target's own activity and whether this target holds the table lock.
    fn busy(&self) -> bool {
        self.in_priority_rs.load(Ordering::SeqCst) != 0
            || TABLE.held_by(self.tid)
            || untracked_active_has(self.tid)
    }

    unsafe fn transition(&self, thread: HANDLE, stop: bool) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64};
        if !stop {
            // Release exactly one count, even if the guest also suspended it.
            let prev = thr::ResumeThread(thread);
            if prev != u32::MAX && prev > 1 {
                static WARNED: AtomicU32 = AtomicU32::new(0);
                if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "ERA: priority transition(tid={}, stop=false) left thread suspended (prev_count={prev})",
                        self.tid
                    );
                }
            }
            return prev != u32::MAX;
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
        let mut warned_slow = false;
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
            if !warned_slow && started.elapsed() >= BUSY_WARN_AFTER {
                warned_slow = true;
                static SLOW_WARNS: AtomicU32 = AtomicU32::new(0);
                if SLOW_WARNS.fetch_add(1, Ordering::Relaxed) < 8 {
                    crate::xlog_warn!(
                        "ERA: priority transition(tid={}) still busy after {}ms (attempts={}, in_priority_rs={}, active_site={}, table_held={}, target_native={}, boosted={})",
                        self.tid,
                        started.elapsed().as_millis(),
                        attempt,
                        self.in_priority_rs.load(Ordering::SeqCst),
                        self.active_site.load(Ordering::SeqCst),
                        TABLE.held_by(self.tid),
                        self.target_native.load(Ordering::SeqCst),
                        boosted
                    );
                }
            }
            if !wait_for_unbusy_step(attempt, started, BUSY_STOP_BUDGET, |ms| thr::Sleep(ms), || { thr::SwitchToThread(); }) {
                let elapsed_ms = started.elapsed().as_millis();
                let in_rs = self.in_priority_rs.load(Ordering::SeqCst);
                let site = self.active_site.load(Ordering::SeqCst);
                let table_held = TABLE.held_by(self.tid);
                let target_native = self.target_native.load(Ordering::SeqCst);
                let was_boosted = boosted;
                let ok = finish(false, boosted);
                crate::xlog_warn!(
                    "ERA: priority transition(tid={}) busy timeout after {}ms (attempts={}, in_priority_rs={}, active_site={}, table_held={}, target_native={}, boosted={})",
                    self.tid,
                    elapsed_ms,
                    attempt,
                    in_rs,
                    site,
                    table_held,
                    target_native,
                    was_boosted
                );
                return ok;
            }
            attempt = attempt.saturating_add(1);
        }
    }

    fn begin_startup_wait(&self, event: impl FnOnce() -> bool) -> bool {
        let _active = Active::enter(self, 11);
        let mut a = self.lock_assignment();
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
        let active = Active::enter(self, 12);
        let mut a = self.lock_assignment();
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
        let active = Active::enter(caller, 13);
        let a = self.lock_assignment();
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
            // Its guards ended the marking set by `release_for_wait`.
            self.waiting.store(true, Ordering::SeqCst);
            a = self.lock_assignment();
            if !a.handoff_held && a.priority.is_some_and(|p| p >= RUNNABLE) {
                let _active = Active::enter(self, 14);
                a.condvar_parked = false;
                let value = a.priority;
                drop(a);
                return value;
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
        let _active = Active::enter(self, 14);
        a.condvar_parked = false;
        let value = a.priority;
        drop(a);
        value
    }
}

#[derive(Default)]
struct Priorities(HashMap<u32, (u64, Arc<GuestPriority>)>);

// What the guest asked of a helper process's thread and what that thread really
// got. The interrupt threads read and write this between saving and restoring a
// soaker's priority. They must not block there: a lower interrupt level would
// run in between, and its request would be lost. Hence no lock.
struct RemoteSlot { tid: AtomicU32, created: AtomicU64, state: AtomicU64 }

struct RemotePriorities<const N: usize>([RemoteSlot; N]);

static REMOTE_PRIORITIES: RemotePriorities<64> = RemotePriorities::new();

impl<const N: usize> RemotePriorities<N> {
    const fn new() -> Self {
        Self([const { RemoteSlot { tid: AtomicU32::new(0), created: AtomicU64::new(0), state: AtomicU64::new(0) } }; N])
    }

    /// Returns true for the first request to this thread.
    fn record(&self, tid: u32, created: u64, value: i32, native: i32) -> bool {
        let Some(slot) = self.0.iter().find(|s| {
            let seen = s.tid.load(Ordering::SeqCst);
            seen == tid || seen == 0
                && s.tid.compare_exchange(0, tid, Ordering::SeqCst, Ordering::SeqCst).map_or_else(|now| now == tid, |_| true)
        }) else { return false };
        let first = slot.state.load(Ordering::SeqCst) == 0 || slot.created.load(Ordering::SeqCst) != created;
        if first {
            slot.state.store(0, Ordering::SeqCst);
            slot.created.store(created, Ordering::SeqCst);
        }
        slot.state.store(1 << 63 | (native as u8 as u64) << 32 | value as u32 as u64, Ordering::SeqCst);
        first
    }

    /// The guest value, unless the thread has since changed its own priority.
    fn query(&self, tid: u32, created: u64, native: i32) -> Option<i32> {
        let slot = self.0.iter().find(|s| s.tid.load(Ordering::SeqCst) == tid)?;
        let state = slot.state.load(Ordering::SeqCst);
        (state != 0 && slot.created.load(Ordering::SeqCst) == created && (state >> 32) as u8 == native as u8)
            .then_some(state as u32 as i32)
    }
}

unsafe fn thread_identity(thread: HANDLE) -> Option<(u32, u64)> {
    let tid = thr::GetThreadId(thread);
    let mut created = fnd::FILETIME::default();
    if tid == 0
        || thr::GetThreadTimes(
            thread,
            &mut created,
            &mut Default::default(),
            &mut Default::default(),
            &mut Default::default(),
        ) == 0
    {
        return None;
    }
    let stamp = ((created.dwHighDateTime as u64) << 32) | created.dwLowDateTime as u64;
    Some((tid, stamp))
}

// The emulator pins one spinning "soaker" thread of a helper process to every
// guest processor. Raised above the guest threads (6) around an interrupt, it
// keeps them off that processor even while the interrupt thread blocks. Lowered
// again, it only burns idle time and must give way to every host thread.
fn soaker_priority(value: i32) -> i32 {
    if value <= RUNNABLE { 1 } else { variable_priority(value) }
}

// A guest thread preempted inside this module can own a lock that the interrupt
// thread needs next, and behind a raised soaker it could never release it. Let
// such threads finish first. Each one steps down again when it leaves the module.
unsafe fn let_preempted_peers_finish(affinity: usize, owns: impl Fn(&GuestPriority) -> bool) {
    let me = thr::GetCurrentThreadId();
    // Threads of all processors count here, so leave room for more than ours.
    let mut inside: [Option<(u32, Arc<GuestPriority>)>; 16] = [const { None }; 16];
    let restore = {
        let mut table = TABLE.lock(me);
        let table = table.get_or_init();
        let peers = table.0.iter().filter(|(tid, (_, s))| **tid != me
            && s.inside() && owns(s));
        let mut free = inside.iter_mut();
        for (tid, (_, state)) in peers {
            let Some(slot) = free.next() else { break };
            *slot = Some((*tid, Arc::clone(state)));
        }
        table.0.get(&me).map(|(_, s)| Arc::clone(s))
    };
    // An interrupt thread can have lent us its priority for the table. With a boost
    // for our own section we keep it: the end of that section takes it back.
    if let Some(own) = restore.filter(|s| !s.boosted_for_park.load(Ordering::SeqCst)) {
        if clear_table_boost_priority(&TABLE_BOOSTED_TID, me, Some(0)).is_some() { step_down(&own.target_native); }
    }
    for (tid, state) in inside.iter().flatten() {
        lend_preempted(*tid, state, affinity, GuestPriority::inside);
    }
}

/// Raises a preempted thread of our own processor until it leaves the module. One
/// that has the priority already, or that we could not put back to its own, is left alone.
unsafe fn lend_preempted(tid: u32, state: &GuestPriority, affinity: usize, still: impl Fn(&GuestPriority) -> bool) {
    let Some(thread) = open_same_processor(tid, affinity) else { return };
    let below = actual_base_priority(thread).is_some_and(|p| p < INHERIT_PRIORITY);
    if below && state.target_native.load(Ordering::SeqCst) != 0 && still(state) {
        state.boosted_for_park.store(true, Ordering::SeqCst);
        let p = INHERIT_PRIORITY;
        native_set(thread, ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
    }
    fnd::CloseHandle(thread);
}

fn soaker_gate_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = std::env::var_os("UCL_ERA_SOAKER_GATE").is_none_or(|v| v != "0");
        crate::xlog_info!("ERA: soaker processor gate enabled={on}");
        on
    })
}

unsafe fn set_remote_priority(thread: HANDLE, value: i32) -> i32 {
    let native = if soaker_gate_enabled() { soaker_priority(value) } else { 1 };
    if native > 1 {
        let affinity = thread_affinity(thread);
        // A hardware interrupt thread (30) must not wait here, see REMOTE_PRIORITIES.
        // If it needs a lock after this, it helps the owner then, see `lock_assignment`.
        let mut own = 0i32;
        let known = native_query(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&mut own as *mut i32).cast(), 4, std::ptr::null_mut()) >= 0;
        if known && own < INHERIT_PRIORITY && affinity.is_power_of_two()
            && affinity == thread_affinity(thr::GetCurrentThread()) {
            let_preempted_peers_finish(affinity, |_| true);
        }
    }
    let status = native_set(thread, ACTUAL_BASE_PRIORITY, (&native as *const i32).cast(), 4);
    if status < 0 { return status; }
    if let Some((tid, created)) = thread_identity(thread) {
        let first = REMOTE_PRIORITIES.record(tid, created, value, native);
        if first {
            let _ = thr::SetThreadPriorityBoost(thread, 1);
            crate::xlog_info!("ERA: cross-process priority tid={tid} req={value} -> {native}");
        }
        trace_event(8, thr::GetCurrentThreadId(), tid, value, native, 1);
    }
    status
}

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
        TABLE_GEN.fetch_add(1, Ordering::SeqCst);
        Some(state)
    }
}

// Cache a borrowed pointer to the live thread's TABLE entry in a native
// Win32 TLS slot (never registers a Rust/FLS destructor and survives past
// Rust TLS teardown into `.CRT$XLY` / `DLL_THREAD_DETACH`).
static SELF_SLOT: AtomicU32 = AtomicU32::new(u32::MAX);

unsafe fn cache_self(state: &Arc<GuestPriority>) {
    let saved = fnd::GetLastError();
    let mut slot = SELF_SLOT.load(Ordering::Acquire);
    if slot == u32::MAX {
        let fresh = thr::TlsAlloc();
        if fresh != u32::MAX {
            slot = match SELF_SLOT.compare_exchange(u32::MAX, fresh, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => fresh,
                Err(other) => {
                    thr::TlsFree(fresh);
                    other
                }
            };
        }
    }
    if slot != u32::MAX {
        let _ = thr::TlsSetValue(slot, Arc::as_ptr(state).cast());
    }
    fnd::SetLastError(saved);
}

unsafe fn self_entry(take: bool) -> Option<Arc<GuestPriority>> {
    let slot = SELF_SLOT.load(Ordering::Acquire);
    if slot == u32::MAX {
        return None;
    }
    let saved = fnd::GetLastError();
    let p = thr::TlsGetValue(slot).cast::<GuestPriority>();
    if take && !p.is_null() {
        let _ = thr::TlsSetValue(slot, std::ptr::null());
    }
    fnd::SetLastError(saved);
    // SAFETY: `TABLE` keeps this `Arc<GuestPriority>` alive for as long as
    // this OS thread's TID cannot be recycled (including DLL_THREAD_DETACH).
    if p.is_null() || (*p).tid != thr::GetCurrentThreadId() {
        return None;
    }
    Arc::increment_strong_count(p);
    Some(Arc::from_raw(p))
}

unsafe fn lookup_self_cached() -> Option<Arc<GuestPriority>> {
    self_entry(false)
}

/// Prevents `priority.rs` from suspending the current guest thread while it
/// holds a cross-thread lock outside `priority.rs` (such as `memexport`).
pub(crate) struct NoSuspendGuard {
    state: Option<Arc<GuestPriority>>,
    untracked_slot: Option<usize>,
    seen_gen: u64,
}

impl NoSuspendGuard {
    fn empty() -> Self {
        Self { state: None, untracked_slot: None, seen_gen: 0 }
    }

    fn from_state(state: Arc<GuestPriority>, seen_gen: u64) -> Self {
        state.active_site.store(NO_SUSPEND_SITE, Ordering::SeqCst);
        state.in_priority_rs.fetch_add(1, Ordering::SeqCst);
        state.waiting.store(false, Ordering::SeqCst);
        Self { state: Some(state), untracked_slot: None, seen_gen }
    }
}

impl Drop for NoSuspendGuard {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            if state.in_priority_rs.fetch_sub(1, Ordering::SeqCst) == 1 {
                state.active_site.store(0, Ordering::SeqCst);
                if state.boosted_for_park.swap(false, Ordering::SeqCst) {
                    step_down(&state.target_native);
                }
            }
        } else if let Some(slot) = self.untracked_slot.take() {
            UNTRACKED_ACTIVE[slot].store(0, Ordering::SeqCst);
            if TABLE_GEN.load(Ordering::Acquire) != self.seen_gen {
                if let Some((_, state)) = unsafe { lookup_self(false) } {
                    if state.boosted_for_park.swap(false, Ordering::SeqCst) {
                        step_down(&state.target_native);
                    }
                }
            }
        }
    }
}

pub(crate) fn enter_no_suspend() -> NoSuspendGuard {
    if !virtualized(super::super::era32::active(), super::is_child()) {
        return NoSuspendGuard::empty();
    }
    let seen_gen = TABLE_GEN.load(Ordering::Acquire);
    if let Some(state) = unsafe { lookup_self_cached() } {
        return NoSuspendGuard::from_state(state, seen_gen);
    }
    let looked_up = LAST_TABLE_GEN.with(|cell| {
        if cell.get() == seen_gen {
            return None;
        }
        let found = unsafe { lookup_self(false) }.map(|(_, s)| s);
        cell.set(seen_gen);
        found
    });
    if let Some(state) = looked_up {
        return NoSuspendGuard::from_state(state, seen_gen);
    }
    let tid = unsafe { thr::GetCurrentThreadId() };
    if tid != 0 {
        for (i, slot) in UNTRACKED_ACTIVE.iter().enumerate() {
            if slot.compare_exchange(0, tid, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                return NoSuspendGuard {
                    state: None,
                    untracked_slot: Some(i),
                    seen_gen,
                };
            }
        }
    }
    if let Some((_, state)) = unsafe { lookup_self(true) } {
        return NoSuspendGuard::from_state(state, seen_gen);
    }
    NoSuspendGuard::empty()
}

pub(crate) unsafe fn on_thread_exit() {
    if let Some(state) = self_entry(true) {
        if state.has_deferred.load(Ordering::Acquire) {
            state.release_deferred_wakes();
        }
    }
}

unsafe fn lookup_self(create: bool) -> Option<(u32, Arc<GuestPriority>)> {
    let tid = thr::GetCurrentThreadId();
    if let Some(state) = lookup_self_cached() {
        return Some((tid, state));
    }
    lookup(thr::GetCurrentThread(), create)
}

unsafe fn lookup(thread: HANDLE, create: bool) -> Option<(u32, Arc<GuestPriority>)> {
    let cur_tid = thr::GetCurrentThreadId();
    if thread == thr::GetCurrentThread() {
        if let Some(state) = lookup_self_cached() {
            return Some((cur_tid, state));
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
        cache_self(&state);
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
    if super::super::era32::active() {
        if let Some(state) = lookup_self_cached() {
            if state.has_deferred.load(Ordering::Acquire) {
                let saved = fnd::GetLastError();
                state.release_deferred_wakes();
                fnd::SetLastError(saved);
            }
        }
    }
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

// Map runnable guest workers (6) to Windows normal priority (8) so they share
// 15 ms round-robin slices with host/driver threads without starving for 4 s
// and triggering Windows balance-set manager boosts to 15. Keep lower levels
// verbatim (<= 5 => value), brief swap entry (7) at 11 above normal
// I/O-boosted host threads, and the swap-critical and hardware interrupt
// levels (30, 31) at the desktop ceiling (15). The levels between them keep
// their order: the thread for software interrupts (8) must neither run beside
// a hardware interrupt thread (30) nor under a soaker raised for one (29).
const fn variable_priority(value: i32) -> i32 {
    match value {
        6 => 8,
        7 => 11,
        8 => 12,
        9..=29 => 13,
        30..=31 => 15,
        _ => value,
    }
}

unsafe fn actual_base_priority(thread: HANDLE) -> Option<i32> {
    let mut base = 0i32;
    let status = native_query(
        thread,
        ACTUAL_BASE_PRIORITY,
        (&mut base as *mut i32).cast(),
        size_of::<i32>() as u32,
        std::ptr::null_mut(),
    );
    if status >= 0 {
        return Some(base);
    }
    if status == fnd::STATUS_INFO_LENGTH_MISMATCH
        && (thread == thr::GetCurrentThread()
            || thr::GetProcessIdOfThread(thread) == thr::GetCurrentProcessId())
    {
        return basic_base_priority(thread).ok();
    }
    None
}

fn lift_untracked_in_table(
    table: &mut Priorities,
    tid: u32,
    stamp: u64,
    guest_base: i32,
    current_base: impl FnOnce() -> Option<i32>,
    apply: impl FnOnce() -> bool,
) -> bool {
    table.entry(tid, stamp, false).is_none()
        && current_base() == Some(guest_base)
        && apply()
}

// Guest runnable workers are mapped from 6 to Windows normal priority (8),
// tying the runtime's default-priority multi-core helper threads on the
// same cores while process priority boosts are disabled. Lift unmodified,
// untracked multi-core helpers one level above guest workers (9), keeping
// them below swap entry / soakers (11) and interrupt threads (12..=15).
// Perform the untracked check and native_set under TABLE so a concurrent
// guest priority assignment cannot race between lookup and the lift.
pub(crate) unsafe fn maybe_lift_helper_thread(thread: HANDLE, fitted_mask: usize) -> bool {
    maybe_lift_helper_thread_with_mode(thread, fitted_mask, super::super::era32::active())
}

unsafe fn maybe_lift_helper_thread_with_mode(thread: HANDLE, fitted_mask: usize, active: bool) -> bool {
    if !active || fitted_mask.count_ones() <= 1 || thread.is_null() {
        return false;
    }
    let is_current = thread == thr::GetCurrentThread();
    if !is_current && thr::GetProcessIdOfThread(thread) != thr::GetCurrentProcessId() {
        return false;
    }
    // The process may run in another priority class than the normal one.
    let Ok(default_base) = process_base_priority() else {
        return false;
    };
    if default_base >= HELPER_PRIORITY || actual_base_priority(thread) != Some(default_base) {
        return false;
    }
    if is_current && lookup_self_cached().is_some() {
        return false;
    }
    let Some((tid, stamp)) = thread_identity(thread) else {
        return false;
    };
    let cur_tid = thr::GetCurrentThreadId();
    let own_base = if tid == cur_tid {
        Some(default_base)
    } else {
        actual_base_priority(thr::GetCurrentThread())
    };
    let target = HELPER_PRIORITY;
    let (lifted, cur_restore) = {
        let mut guard = TABLE.lock(cur_tid);
        let table = guard.get_or_init();
        let lifted = lift_untracked_in_table(
            table,
            tid,
            stamp,
            default_base,
            || unsafe { actual_base_priority(thread) },
            || unsafe {
                native_set(
                    thread,
                    ACTUAL_BASE_PRIORITY,
                    (&target as *const i32).cast(),
                    size_of::<i32>() as u32,
                ) >= 0
            },
        );
        let restore = if lifted && tid == cur_tid {
            Some(target)
        } else {
            table
                .0
                .get(&cur_tid)
                .map(|(_, s)| restore_priority(&s.target_native))
                .or(own_base)
        };
        (lifted, restore)
    };
    if let Some(p) = clear_table_boost_priority(&TABLE_BOOSTED_TID, cur_tid, cur_restore) {
        let _ = native_set(thr::GetCurrentThread(), ACTUAL_BASE_PRIORITY, (&p as *const i32).cast(), 4);
    }
    if !lifted {
        return false;
    }
    static LOGGED: AtomicU32 = AtomicU32::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < MAX_HELPER_LOGS {
        crate::xlog_info!(
            "ERA: lifted helper thread tid={tid} mask={fitted_mask:#x} priority {default_base} -> {target}"
        );
    }
    true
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
    set_thread_with_mode(thread, class, data, len, super::super::era32::active(), super::is_child())
}

unsafe fn set_thread_with_mode(
    thread: HANDLE, class: u32, data: *const c_void, len: u32, era32: bool, worker: bool,
) -> i32 {
    if class != ACTUAL_BASE_PRIORITY || len != 4 || !virtualized(era32, worker) {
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
        let pid = thr::GetProcessIdOfThread(thread);
        if era32 && pid != 0 && pid != thr::GetCurrentProcessId() {
            return set_remote_priority(thread, value);
        }
        return native_set(thread, class, (&mapped as *const i32).cast(), 4);
    };
    state.disable_boost_once(thread);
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
    query_with_mode(thread, class, data, len, ret, super::super::era32::active(), super::is_child())
}

unsafe fn query_with_mode(
    thread: HANDLE, class: u32, data: *mut c_void, len: u32, ret: *mut u32, active: bool, worker: bool,
) -> i32 {
    let status = native_query(thread, class, data, len, ret);
    if class != ACTUAL_BASE_PRIORITY || len != 4 {
        return status;
    }
    let status = if status == fnd::STATUS_INFO_LENGTH_MISMATCH && thr::GetProcessIdOfThread(thread) == thr::GetCurrentProcessId() {
        basic_priority(thread, data, ret)
    } else { status };
    if status < 0 || !virtualized(active, worker) {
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
    } else if active {
        let pid = thr::GetProcessIdOfThread(thread);
        if pid != 0 && pid != thr::GetCurrentProcessId() {
            if let Some((rtid, stamp)) = thread_identity(thread) {
                let mut actual = 0i32;
                let known = native_query(thread, class, (&mut actual as *mut i32).cast(), 4, std::ptr::null_mut()) >= 0;
                let recorded = known.then(|| REMOTE_PRIORITIES.query(rtid, stamp, actual)).flatten();
                if let Some(p) = recorded {
                    if !crate::util::write_current_process_checked(data as usize, &p.to_ne_bytes()) {
                        return fnd::STATUS_ACCESS_VIOLATION;
                    }
                }
            }
        }
    }
    status
}

unsafe fn basic_base_priority(thread: HANDLE) -> Result<i32, i32> {
    let mut info = MaybeUninit::<ThreadBasicInformation>::zeroed();
    let status = native_query(thread, 0, info.as_mut_ptr().cast(), size_of::<ThreadBasicInformation>() as u32, std::ptr::null_mut());
    if status < 0 {
        return Err(status);
    }
    // ThreadBasicInformation reports a signed offset, including zero for
    // normal priority. Its other priority field includes temporary boosts.
    let base = process_base_priority()?;
    let (low, high) = if base < 16 { (1, 15) } else { (16, 31) };
    Ok((base + info.assume_init().base_priority).clamp(low, high))
}

// What a thread of this process has by default: 8 in the normal class.
unsafe fn process_base_priority() -> Result<i32, i32> {
    let mut process = MaybeUninit::<thr::PROCESS_BASIC_INFORMATION>::zeroed();
    let status = query_process(thr::GetCurrentProcess(), 0, process.as_mut_ptr().cast(),
        size_of::<thr::PROCESS_BASIC_INFORMATION>() as u32, std::ptr::null_mut());
    if status < 0 {
        return Err(status);
    }
    Ok(process.assume_init().BasePriority)
}

unsafe fn basic_priority(thread: HANDLE, data: *mut c_void, ret: *mut u32) -> i32 {
    let value = match basic_base_priority(thread) {
        Ok(value) => value,
        Err(status) => return status,
    };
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
        let _active = Active::enter(&state, 99);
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
        assert_eq!([2, 4, 5, 6, 7, 8, 15, 16, 29, 30, 31].map(variable_priority), [2, 4, 5, 8, 11, 12, 13, 13, 13, 15, 15]);
        assert_eq!(variable_priority(RUNNABLE), 8);
        assert!(variable_priority(4) < variable_priority(RUNNABLE));
        assert!(variable_priority(7) > 10);
        assert!(variable_priority(7) < variable_priority(8));
        assert_eq!(variable_priority(8), 12);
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
        // Simulate an earlier assignment to RUNNABLE completing after a newer boost to 31.
        state.assign_from(
            &caller,
            RUNNABLE,
            true,
            false,
            || {
                assert_eq!(state.set(31, true, || 0), 0);
                0
            },
            |winning| restored.push(winning),
            |_| panic!("non-demotion must not suspend"),
        );
        assert_eq!(restored, [31]);
        assert_eq!(state.query(false, Duration::ZERO), Some(31));
        assert_eq!(restore_priority(&state.target_native), variable_priority(31));

        // A later wake to RUNNABLE updates restore_priority cleanly.
        assert_eq!(state.set(RUNNABLE, true, || 0), 0);
        assert_eq!(restore_priority(&state.target_native), variable_priority(RUNNABLE));
    }

    #[test]
    fn external_demotion_suspends_before_lowering_native_priority() {
        let state = GuestPriority { tid: 90, ..GuestPriority::default() };
        let caller = GuestPriority { tid: 91, ..GuestPriority::default() };
        assert_eq!(state.set(RUNNABLE, true, || 0), 0);

        let events = std::cell::RefCell::new(Vec::new());
        let st = state.assign_from(
            &caller,
            PARKED,
            true,
            true,
            || {
                events.borrow_mut().push("apply");
                // Target must already be suspended before native priority drops.
                assert!(state.assignment.lock().unwrap().suspended_by_ucl);
                0
            },
            |_| {},
            |stop| {
                assert!(stop);
                events.borrow_mut().push("suspend");
                // target_native must remain RUNNABLE while SuspendThread/GetThreadContext runs.
                assert_eq!(state.target_native.load(Ordering::SeqCst), RUNNABLE);
                true
            },
        );
        assert_eq!(st, 0);
        assert_eq!(*events.borrow(), ["suspend", "apply"]);
        assert_eq!(state.target_native.load(Ordering::SeqCst), PARKED);
        assert_eq!(state.query(false, Duration::ZERO), Some(PARKED));
    }

    #[test]
    fn external_demotion_skips_lowering_native_priority_after_concurrent_wake() {
        let state = GuestPriority { tid: 92, ..GuestPriority::default() };
        let caller = GuestPriority { tid: 93, ..GuestPriority::default() };
        assert_eq!(state.set(RUNNABLE, true, || 0), 0);

        let mut applied = false;
        let mut transitions = Vec::new();
        let st = state.assign_from(
            &caller,
            PARKED,
            true,
            true,
            || {
                applied = true;
                0
            },
            |_| {},
            |stop| {
                transitions.push(stop);
                if stop {
                    assert_eq!(state.assign(RUNNABLE, true, || 0, |_| panic!("already changing")), 0);
                }
                true
            },
        );
        assert_eq!(st, 0);
        assert!(!applied, "stale demotion must not lower native priority after concurrent wake");
        assert_eq!(transitions, [true, false]);
        assert_eq!(state.target_native.load(Ordering::SeqCst), RUNNABLE);
        assert_eq!(state.query(false, Duration::ZERO), Some(RUNNABLE));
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

        // Without this a late start would park after the wake, and nothing wakes it again.
        let limit = std::time::Instant::now() + Duration::from_secs(2);
        while !state.assignment.lock().unwrap().condvar_parked {
            assert!(std::time::Instant::now() < limit, "the park did not wait for the wake");
            std::thread::yield_now();
        }
        release_tx.send(()).unwrap();
        assert_eq!(waker.join().unwrap(), 0);
        assert_eq!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), (0, Some(RUNNABLE)));
        parker.join().unwrap();
    }

    #[test]
    fn a_wake_inside_the_own_swap_outlives_the_park_that_ends_it() {
        let state = GuestPriority { tid: 10, ..GuestPriority::default() };
        let interrupt = GuestPriority { tid: 20, ..GuestPriority::default() };
        let wake = || state.assign_from(&interrupt, RUNNABLE, true, false, || 0, |_| {}, |_| panic!("no stop"));
        let park = || state.assign_from(&state, PARKED, false, true, || 0, |_| {}, |_| panic!("no self suspend"));
        let stop = || state.assign_from(&interrupt, PARKED, true, false, || 0, |_| {}, |_| true);
        for (early, stopped_again) in [(false, false), (true, false), (false, true)] {
            state.set(RUNNABLE, false, || 0);
            state.set(RUNNABLE + 1, false, || 0);
            if !early { state.set(31, false, || 0); }
            assert_eq!(state.assign_from(&interrupt, RUNNABLE, true, false, || 0, |_| {}, |_| true), 0);
            if stopped_again {
                assert_eq!(stop(), 0);
                assert_eq!(state.assign_from(&interrupt, RUNNABLE, true, false, || 0, |_| {}, |_| true), 0);
            }
            // The swap goes on after the interrupt.
            if early { state.set(31, false, || 0); }
            // Would wait here for ever.
            assert_eq!(park(), 0);
            assert_eq!(state.query(false, Duration::ZERO), Some(RUNNABLE));
            assert!(!state.assignment.lock().unwrap().woken_in_swap);
        }

        // Only that one park is skipped, and a wake outside a swap skips none.
        for swap in [true, false] {
            state.set(RUNNABLE, false, || 0);
            if swap {
                state.set(RUNNABLE + 1, false, || 0);
                state.set(31, false, || 0);
            } else {
                wake();
            }
            std::thread::scope(|s| {
                let parked = s.spawn(park);
                let end = std::time::Instant::now() + Duration::from_secs(5);
                while !state.assignment.lock().unwrap().condvar_parked {
                    assert!(std::time::Instant::now() < end && !parked.is_finished());
                    std::thread::yield_now();
                }
                wake();
            });
        }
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
        old.release_deferred_wakes_with(&old, |tid| { resumed.push(tid); true });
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
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (backoff_tx, backoff_rx) = std::sync::mpsc::channel();
        let worker_state = Arc::clone(&state);
        let holder = std::thread::spawn(move || {
            let _active = Active::enter(&worker_state, 99);
            ready_tx.send(()).unwrap();
            backoff_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            std::thread::sleep(Duration::from_millis(8));
        });
        let checker = Arc::clone(&state);
        let waiter = std::thread::spawn(move || {
            ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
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
                    |ms| {
                        if slept == 0 { backoff_tx.send(()).unwrap(); }
                        slept += 1;
                        std::thread::sleep(Duration::from_millis(ms as u64));
                    },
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
    fn remote_requests_survive_until_the_thread_changes_itself_or_its_id_is_reused() {
        let remote = RemotePriorities::<2>::new();
        assert!(remote.record(500, 1000, 8, 12));
        assert_eq!(remote.query(500, 1000, 12), Some(8));
        // The soaker lowers itself during startup. The guest must see that.
        assert_eq!(remote.query(500, 1000, 4), None);
        assert!(!remote.record(500, 1000, 4, 1));
        assert_eq!(remote.query(500, 1000, 1), Some(4));
        assert_eq!(remote.query(500, 1001, 1), None);
        assert!(remote.record(500, 2000, 29, 13));
        assert_eq!(remote.query(500, 2000, 13), Some(29));
    }

    #[test]
    fn a_raised_soaker_outranks_guest_threads_but_not_interrupt_threads() {
        for closed in [7, 8, 29] {
            assert!(soaker_priority(closed) > variable_priority(RUNNABLE));
            assert!(soaker_priority(closed) < variable_priority(30));
        }
        assert!(soaker_priority(7) < variable_priority(8));
        assert!(soaker_priority(29) > variable_priority(8));
        for open in [1, 4, RUNNABLE] {
            assert!(soaker_priority(open) < variable_priority(RUNNABLE));
        }
    }

    #[test]
    fn a_remote_query_follows_requests_and_the_threads_own_change() {
        let mut line: Vec<u16> = "cmd.exe /c exit 0\0".encode_utf16().collect();
        unsafe {
            let startup = thr::STARTUPINFOW { cb: size_of::<thr::STARTUPINFOW>() as u32, ..std::mem::zeroed() };
            let mut info: thr::PROCESS_INFORMATION = std::mem::zeroed();
            assert_ne!(thr::CreateProcessW(
                std::ptr::null(), line.as_mut_ptr(), std::ptr::null(), std::ptr::null(), 0,
                thr::CREATE_SUSPENDED | thr::CREATE_NO_WINDOW, std::ptr::null(), std::ptr::null(), &startup, &mut info,
            ), 0);
            let query = || {
                let mut value = 0i32;
                let status = query_with_mode(info.hThread, ACTUAL_BASE_PRIORITY,
                    (&mut value as *mut i32).cast(), 4, std::ptr::null_mut(), true, false);
                (status, value)
            };
            let mut seen = Vec::new();
            let native_control = |active, worker| {
                let mut value = 0i32;
                let status = query_with_mode(info.hThread, ACTUAL_BASE_PRIORITY,
                    (&mut value as *mut i32).cast(), 4, std::ptr::null_mut(), active, worker);
                let mut native = 0i32;
                let raw = native_query(info.hThread, ACTUAL_BASE_PRIORITY,
                    (&mut native as *mut i32).cast(), 4, std::ptr::null_mut());
                assert_eq!((status, value), (raw, native));
            };
            for value in [8, 29, 7, 4] {
                assert_eq!(set_remote_priority(info.hThread, value), 0);
                native_control(false, false);
                native_control(false, true);
                seen.push(query());
            }
            set_remote_priority(info.hThread, 8);
            let own = 4i32;
            native_set(info.hThread, ACTUAL_BASE_PRIORITY, (&own as *const i32).cast(), 4);
            seen.push(query());
            thr::TerminateProcess(info.hProcess, 0);
            fnd::CloseHandle(info.hThread);
            fnd::CloseHandle(info.hProcess);
            assert_eq!(seen, [(0, 8), (0, 29), (0, 7), (0, 4), (0, 4)]);
        }
    }

    /// Waits of a thread for a lock whose owner is preempted on the waiter's own
    /// processor, where the raised soaker outranks it. `own` runs its argument while
    /// it owns the lock. The priorities are those of the soaker, the owner and the waiter.
    fn waits_for_an_owner_behind_a_raised_soaker(own: fn(&dyn Fn()), take: fn(), [soaker, owner, waiter]: [i32; 3]) -> Vec<u64> {
        struct Shared { own: fn(&dyn Fn()), take: fn(), stop: AtomicBool, held: AtomicBool, waiting: AtomicBool, waited_us: AtomicU64 }
        unsafe extern "system" fn spin(s: *mut c_void) -> u32 {
            let s = &*s.cast::<Shared>();
            while !s.stop.load(Ordering::Relaxed) { std::hint::spin_loop(); }
            0
        }
        unsafe extern "system" fn hold(s: *mut c_void) -> u32 {
            let s = &*s.cast::<Shared>();
            (s.own)(&|| {
                s.held.store(true, Ordering::SeqCst);
                // From here on the waiter has to help: the soaker already runs.
                while !s.waiting.load(Ordering::SeqCst) { std::hint::spin_loop(); }
                let started = std::time::Instant::now();
                while started.elapsed() < Duration::from_millis(3) { std::hint::spin_loop(); }
            });
            0
        }
        unsafe extern "system" fn wait(s: *mut c_void) -> u32 {
            let s = &*s.cast::<Shared>();
            let started = std::time::Instant::now();
            s.waiting.store(true, Ordering::SeqCst);
            (s.take)();
            s.waited_us.store(started.elapsed().as_micros() as u64 + 1, Ordering::SeqCst);
            0
        }
        // The attempts of two tests would hold up each other on the one processor.
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let attempt = || unsafe {
            let shared = Shared { own, take, stop: AtomicBool::new(false), held: AtomicBool::new(false), waiting: AtomicBool::new(false), waited_us: AtomicU64::new(0) };
            let (mut process, mut system) = (0usize, 0usize);
            thr::GetProcessAffinityMask(thr::GetCurrentProcess(), &mut process, &mut system);
            let core = 1usize << (usize::BITS - 1 - process.leading_zeros());
            let start = |f, native: i32| {
                let h = thr::CreateThread(std::ptr::null(), 0, Some(f), (&shared as *const Shared).cast(), thr::CREATE_SUSPENDED, std::ptr::null_mut());
                assert_ne!(thr::SetThreadAffinityMask(h, core), 0);
                thr::SetThreadPriorityBoost(h, 1);
                assert_eq!(native_set(h, ACTUAL_BASE_PRIORITY, (&native as *const i32).cast(), 4), 0);
                h
            };
            let owner = start(hold, owner);
            let soaker = start(spin, soaker);
            let waiter = start(wait, waiter);
            thr::ResumeThread(owner);
            while !shared.held.load(Ordering::SeqCst) { std::hint::spin_loop(); }
            thr::ResumeThread(soaker);
            thr::ResumeThread(waiter);
            thr::WaitForSingleObject(waiter, 1_000);
            shared.stop.store(true, Ordering::Relaxed);
            for h in [soaker, owner, waiter] {
                // They use `shared`.
                thr::WaitForSingleObject(h, thr::INFINITE);
                fnd::CloseHandle(h);
            }
            shared.waited_us.load(Ordering::SeqCst)
        };
        // About 3 ms with the help, more than 100 ms without it. A busy machine can
        // delay a single attempt as long as that, so one quick attempt is enough.
        let mut waits = Vec::new();
        while waits.len() < 5 && !waits.iter().any(|w| (1..50_000).contains(w)) {
            waits.push(attempt());
        }
        waits
    }

    #[test]
    fn an_interrupt_thread_gets_the_table_from_an_owner_behind_a_raised_soaker() {
        let waits = waits_for_an_owner_behind_a_raised_soaker(
            |hold| unsafe {
                let guard = TABLE.lock(thr::GetCurrentThreadId());
                hold();
                drop(guard);
                clear_table_boost_priority(&TABLE_BOOSTED_TID, thr::GetCurrentThreadId(), None);
            },
            || unsafe { drop(TABLE.lock(thr::GetCurrentThreadId())) },
            [soaker_priority(7), variable_priority(RUNNABLE), variable_priority(8)],
        );
        assert!(waits.iter().any(|w| (1..50_000).contains(w)), "waited {waits:?} us");
    }

    #[test]
    fn a_hardware_interrupt_thread_gets_an_assignment_from_an_owner_behind_a_raised_soaker() {
        static OWNER: Mutex<Option<Arc<GuestPriority>>> = Mutex::new(None);
        let waits = waits_for_an_owner_behind_a_raised_soaker(
            |hold| {
                let (_, me) = unsafe { lookup_self(true) }.unwrap();
                me.target_native.store(8, Ordering::SeqCst);
                *OWNER.lock().unwrap() = Some(Arc::clone(&me));
                let _active = Active::enter(&me, 7);
                let _assignment = me.lock_assignment();
                hold();
            },
            || {
                let owner = OWNER.lock().unwrap().clone().unwrap();
                drop(owner.lock_assignment());
            },
            [soaker_priority(29), variable_priority(8), variable_priority(30)],
        );
        assert!(waits.iter().any(|w| (1..50_000).contains(w)), "waited {waits:?} us");
    }

    #[test]
    fn a_raised_soaker_keeps_a_guest_thread_off_its_processor() {
        // The spinner stands in for the soaker, the counter for a guest thread.
        // In its own process: a test that dumps threads suspends the spinner too.
        use std::sync::atomic::AtomicU64;
        const CHILD: &str = "UCL_TEST_RAISED_SOAKER";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::kernelx::process::priority::tests::a_raised_soaker_keeps_a_guest_thread_off_its_processor", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}{}", String::from_utf8_lossy(&out.stderr));
            return;
        }
        static STOP: AtomicBool = AtomicBool::new(false);
        static COUNT: AtomicU64 = AtomicU64::new(0);
        unsafe extern "system" fn spin(_: *mut c_void) -> u32 {
            while !STOP.load(Ordering::Relaxed) { std::hint::spin_loop(); }
            0
        }
        unsafe extern "system" fn count(_: *mut c_void) -> u32 {
            while !STOP.load(Ordering::Relaxed) { COUNT.fetch_add(1, Ordering::Relaxed); }
            0
        }
        unsafe {
            let (mut process, mut system) = (0usize, 0usize);
            thr::GetProcessAffinityMask(thr::GetCurrentProcess(), &mut process, &mut system);
            let core = 1usize << (usize::BITS - 1 - process.leading_zeros());
            let start = |f, native: i32| {
                let h = thr::CreateThread(std::ptr::null(), 0, Some(f), std::ptr::null(), thr::CREATE_SUSPENDED, std::ptr::null_mut());
                assert_ne!(thr::SetThreadAffinityMask(h, core), 0);
                thr::SetThreadPriorityBoost(h, 1);
                assert_eq!(native_set(h, ACTUAL_BASE_PRIORITY, (&native as *const i32).cast(), 4), 0);
                h
            };
            let guest = start(count, variable_priority(RUNNABLE));
            let soaker = start(spin, soaker_priority(4));
            thr::ResumeThread(guest);
            thr::ResumeThread(soaker);
            let progress = |value: i32| {
                let native = soaker_priority(value);
                assert_eq!(native_set(soaker, ACTUAL_BASE_PRIORITY, (&native as *const i32).cast(), 4), 0);
                std::thread::sleep(Duration::from_millis(20));
                let before = COUNT.load(Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(100));
                COUNT.load(Ordering::Relaxed) - before
            };
            // A busy machine can hold the soaker itself up for some microseconds. A soaker that does
            // not keep the guest off lets it run in every round, so one clean round is enough.
            let mut rounds = Vec::new();
            while rounds.len() < 5 && !rounds.last().is_some_and(|seen: &[u64; 5]| (seen[1], seen[3]) == (0, 0)) {
                rounds.push([4, 29, 4, 7, 4].map(progress));
            }
            STOP.store(true, Ordering::Relaxed);
            for h in [guest, soaker] {
                thr::WaitForSingleObject(h, 5_000);
                fnd::CloseHandle(h);
            }
            assert!(rounds.iter().all(|seen| seen[0] > 0 && seen[2] > 0 && seen[4] > 0), "{rounds:?}");
            let seen = rounds.last().unwrap();
            assert_eq!((seen[1], seen[3]), (0, 0), "{rounds:?}");
        }
    }

    #[test]
    fn cross_process_priority_leaves_a_worker_runnable() {
        let mut line: Vec<u16> = "cmd.exe /c exit 7\0".encode_utf16().collect();
        unsafe {
            let startup = thr::STARTUPINFOW { cb: size_of::<thr::STARTUPINFOW>() as u32, ..std::mem::zeroed() };
            let mut info: thr::PROCESS_INFORMATION = std::mem::zeroed();
            assert_ne!(thr::CreateProcessW(
                std::ptr::null(), line.as_mut_ptr(), std::ptr::null(), std::ptr::null(), 0,
                thr::CREATE_SUSPENDED | thr::CREATE_NO_WINDOW, std::ptr::null(), std::ptr::null(), &startup, &mut info,
            ), 0);
            let statuses = [8, 4, 8].map(|value| set_remote_priority(info.hThread, value));
            let (tid, stamp) = thread_identity(info.hThread).unwrap();
            let recorded = REMOTE_PRIORITIES.query(tid, stamp, soaker_priority(8));
            // Only the creator's own suspension may be outstanding.
            let suspensions = thr::ResumeThread(info.hThread);
            let wait = thr::WaitForSingleObject(info.hProcess, 20_000);
            let mut code = 0;
            thr::GetExitCodeProcess(info.hProcess, &mut code);
            if wait != 0 {
                thr::TerminateProcess(info.hProcess, 1);
            }
            fnd::CloseHandle(info.hThread);
            fnd::CloseHandle(info.hProcess);
            assert_eq!(statuses, [0; 3]);
            assert_eq!(recorded, Some(8));
            assert_eq!(suspensions, 1);
            assert_eq!((wait, code), (0, 7));
        }
    }

    #[test]
    fn a_failed_cross_process_priority_is_not_recorded() {
        const THREAD_QUERY_INFORMATION: u32 = 0x0040;
        unsafe {
            // The handle identifies the thread but may not change it.
            let thread = thr::OpenThread(THREAD_QUERY_INFORMATION, 0, thr::GetCurrentThreadId());
            let (tid, stamp) = thread_identity(thread).unwrap();
            let status = set_remote_priority(thread, 8);
            let recorded = REMOTE_PRIORITIES.0.iter().any(|s| s.tid.load(Ordering::SeqCst) == tid && s.created.load(Ordering::SeqCst) == stamp);
            fnd::CloseHandle(thread);
            assert_eq!(status, fnd::STATUS_ACCESS_DENIED);
            assert!(!recorded);
        }
    }

    #[test]
    fn active_site_tracks_entry_and_clears_on_drop() {
        let state = GuestPriority { tid: 95, ..GuestPriority::default() };
        assert_eq!(state.active_site.load(Ordering::SeqCst), 0);
        {
            let _a = Active::enter(&state, 7);
            assert_eq!(state.active_site.load(Ordering::SeqCst), 7);
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 1);
        }
        assert_eq!(state.active_site.load(Ordering::SeqCst), 0);
        assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn stale_restore_releases_active_and_assignment_lock() {
        let target = Arc::new(GuestPriority { tid: 90, ..GuestPriority::default() });
        let caller_a = Arc::new(GuestPriority { tid: 91, ..GuestPriority::default() });
        let caller_b = Arc::new(GuestPriority { tid: 92, ..GuestPriority::default() });
        target.set(RUNNABLE, true, || 0);
        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel();
        let t_a = Arc::clone(&target);
        let c_a = Arc::clone(&caller_a);
        let worker = std::thread::spawn(move || {
            t_a.assign_from(
                &c_a,
                PARKED,
                false,
                false,
                || {
                    in_tx.send(()).unwrap();
                    go_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                    0
                },
                |winning| {
                    seen_tx
                        .send((
                            winning,
                            c_a.in_priority_rs.load(Ordering::SeqCst),
                            t_a.assignment.try_lock().is_ok(),
                        ))
                        .unwrap();
                },
                |_| true,
            )
        });
        in_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(target.assign_from(&caller_b, 31, true, false, || 0, |_| {}, |_| true), 0);
        go_tx.send(()).unwrap();
        assert_eq!(worker.join().unwrap(), 0);
        assert_eq!(seen_rx.recv_timeout(Duration::from_secs(2)).unwrap(), (31, 0, true));
    }

    #[test]
    fn wait_for_unbusy_step_yields_promptly_for_equal_priority_targets() {
        let started = std::time::Instant::now();
        let mut yields = Vec::new();
        let mut slept = None;
        for attempt in 0..=256 {
            assert!(wait_for_unbusy_step(
                attempt,
                started,
                Duration::from_millis(100),
                |ms| { slept = Some((attempt, ms)); },
                || { yields.push(attempt); },
            ));
            if slept.is_some() {
                break;
            }
        }
        assert_eq!(yields.first().copied(), Some(47));
        assert!(yields.len() >= 10);
        assert_eq!(slept, Some((256, 1)));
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

    #[test]
    fn multi_core_helper_is_lifted_above_guests_and_below_swap_and_not_relifted() {
        let guest = variable_priority(RUNNABLE);
        let swap = variable_priority(RUNNABLE + 1);
        assert!(HELPER_PRIORITY > guest && HELPER_PRIORITY < swap);
        unsafe extern "system" fn noop(_: *mut c_void) -> u32 {
            0
        }
        unsafe {
            let h = thr::CreateThread(
                std::ptr::null(),
                0,
                Some(noop),
                std::ptr::null(),
                thr::CREATE_SUSPENDED,
                std::ptr::null_mut(),
            );
            assert!(!h.is_null());
            assert_eq!(actual_base_priority(h), process_base_priority().ok());
            assert!(maybe_lift_helper_thread_with_mode(h, 0x3, true));
            assert_eq!(actual_base_priority(h), Some(HELPER_PRIORITY));
            assert!(!maybe_lift_helper_thread_with_mode(h, 0x3, true));
            assert_eq!(actual_base_priority(h), Some(HELPER_PRIORITY));
            assert_ne!(thr::ResumeThread(h), u32::MAX);
            assert_eq!(thr::WaitForSingleObject(h, 5_000), fnd::WAIT_OBJECT_0);
            fnd::CloseHandle(h);
        }
    }

    #[test]
    fn single_processor_mask_leaves_thread_priority_untouched() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x1, true));
            let fitted = crate::hle::kernelx::fit_affinity_mask(0x5f, 0x1);
            assert_eq!(fitted, 0x1);
            assert!(!maybe_lift_helper_thread_with_mode(me, fitted, true));
            assert_eq!(actual_base_priority(me), process_base_priority().ok());
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_NORMAL);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn explicit_priority_and_tracked_guest_threads_stay_untouched() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert_ne!(thr::SetThreadPriority(me, thr::THREAD_PRIORITY_BELOW_NORMAL), 0);
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x3, true));
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_BELOW_NORMAL);

            assert_ne!(thr::SetThreadPriority(me, thr::THREAD_PRIORITY_HIGHEST), 0);
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x3, true));
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_HIGHEST);
        })
        .join()
        .unwrap();

        // A tracked guest thread mapped to native priority 8 must stay at 8.
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            let guest = RUNNABLE;
            assert_eq!(
                set_thread_with_mode(me, ACTUAL_BASE_PRIORITY, (&guest as *const i32).cast(), 4, true, false),
                0
            );
            assert_eq!(actual_base_priority(me), Some(variable_priority(RUNNABLE)));
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x3, true));
            assert_eq!(actual_base_priority(me), Some(variable_priority(RUNNABLE)));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn lift_under_table_lock_skips_thread_registered_by_concurrent_guest_set() {
        let mut table = Priorities::default();
        let guest_base = variable_priority(RUNNABLE);
        let mut applied = 0;
        assert!(lift_untracked_in_table(
            &mut table,
            701,
            55,
            guest_base,
            || Some(guest_base),
            || {
                applied += 1;
                true
            },
        ));
        assert_eq!(applied, 1);

        // Once another thread registers (tid, stamp) under TABLE before the lift
        // enters the lock, even if the native base still reads 8, the lift must
        // not call apply or overwrite the incoming guest priority.
        assert!(table.entry(701, 55, true).is_some());
        assert!(!lift_untracked_in_table(
            &mut table,
            701,
            55,
            guest_base,
            || Some(guest_base),
            || {
                applied += 1;
                true
            },
        ));
        assert_eq!(applied, 1);

        // A recycled TID with a new creation timestamp is untracked again.
        assert!(lift_untracked_in_table(
            &mut table,
            701,
            56,
            guest_base,
            || Some(guest_base),
            || {
                applied += 1;
                true
            },
        ));
        assert_eq!(applied, 2);
    }

    #[test]
    fn lifted_helper_later_assigned_guest_priority_ends_at_guest_priority() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert!(maybe_lift_helper_thread_with_mode(me, 0x3, true));
            assert_eq!(actual_base_priority(me), Some(HELPER_PRIORITY));

            let guest = RUNNABLE;
            assert_eq!(
                set_thread_with_mode(me, ACTUAL_BASE_PRIORITY, (&guest as *const i32).cast(), 4, true, false),
                0
            );
            assert_eq!(actual_base_priority(me), Some(variable_priority(RUNNABLE)));

            // Once tracked as a guest thread, another multi-core mask leaves it at 8.
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x3, true));
            assert_eq!(actual_base_priority(me), Some(variable_priority(RUNNABLE)));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn other_titles_leave_multi_core_thread_priority_untouched() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert!(!maybe_lift_helper_thread_with_mode(me, 0x3, false));
            assert_eq!(actual_base_priority(me), process_base_priority().ok());
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_NORMAL);

            let (mut process, mut system) = (0usize, 0usize);
            if thr::GetProcessAffinityMask(thr::GetCurrentProcess(), &mut process, &mut system) != 0
                && process.count_ones() >= 2
            {
                let first = process & process.wrapping_neg();
                let rest = process & !first;
                let second = rest & rest.wrapping_neg();
                let multi = first | second;
                fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
                let prev = crate::hle::kernelx::SetThreadAffinityMask(me, multi);
                assert_ne!(prev, 0);
                assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);
                assert_eq!(actual_base_priority(me), process_base_priority().ok());
                assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_NORMAL);
            }
        })
        .join()
        .unwrap();
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod deferred_review {
    use super::*;
    fn pending() -> (Arc<GuestPriority>, Arc<GuestPriority>) {
        let old = Arc::new(GuestPriority { tid: 50, ..Default::default() });
        let new = Arc::new(GuestPriority { tid: 60, ..Default::default() });
        old.set(RUNNABLE, false, || 0);
        old.set(RUNNABLE + 1, false, || 0);
        new.set(RUNNABLE, true, || 0);
        new.assign(PARKED, true, || 0, |stop| stop);
        new.assign_with_handoff(&old, RUNNABLE, true, true, true, Some(&new),
            || 0, |_| {}, |_| panic!("unexpected early transition"));
        assert!(new.assignment.lock().unwrap().deferred_resume);
        (old, new)
    }

    #[test]
    fn repark_during_deferred_resume_must_stop_the_target_again() {
        let (old, new) = pending();
        let (in_tx, in_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let first = std::thread::spawn(move || {
            old.release_deferred_wakes_with(&old, |_| {
                in_tx.send(()).unwrap();
                go_rx.recv_timeout(Duration::from_secs(2)).unwrap();
                true
            });
        });
        in_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let target = new.clone();
        let second = std::thread::spawn(move || {
            let caller = GuestPriority { tid: 70, ..Default::default() };
            let mut stops = 0;
            let status = target.assign_from(&caller, PARKED, true, true,
                || { entered_tx.send(()).unwrap(); 0 }, |_| {}, |stop| { if stop { stops += 1; } true });
            (status, stops)
        });
        let _ = entered_rx.recv_timeout(Duration::from_millis(8));
        let end = std::time::Instant::now() + Duration::from_millis(8);
        while !new.assignment.lock().unwrap().park_requested && std::time::Instant::now() < end {
            std::thread::yield_now();
        }
        go_tx.send(()).unwrap();
        first.join().unwrap();
        let result = second.join().unwrap();
        let a = new.assignment.lock().unwrap();
        assert_eq!((result, a.priority, a.park_requested, a.suspended_by_ucl, a.changing),
            ((0, 1), Some(PARKED), true, true, false));
    }

    #[test]
    fn releasing_the_wakes_of_a_stopped_thread_marks_the_running_one() {
        // The mark decides who is raised and who steps down again. On the stopped
        // thread it would lower the running one to the priority of the stopped one.
        let (old, new) = pending();
        let caller = Arc::new(GuestPriority { tid: 7_001, ..GuestPriority::default() });
        let owned = new.assignment.lock().unwrap();
        let running = {
            let (old, caller) = (Arc::clone(&old), Arc::clone(&caller));
            std::thread::spawn(move || old.release_deferred_wakes_with(&caller, |_| true))
        };
        let end = std::time::Instant::now() + Duration::from_secs(5);
        while !caller.inside() && !old.inside() && std::time::Instant::now() < end { std::thread::yield_now(); }
        let marked = (caller.inside(), old.inside());
        drop(owned);
        running.join().unwrap();
        assert_eq!(marked, (true, false));
        assert!(!caller.inside());
    }

    #[test]
    fn failed_resume_must_not_lose_the_only_retry() {
        let (old, new) = pending();
        old.release_deferred_wakes_with(&old, |_| false);
        let mut retries = 0;
        old.release_deferred_wakes_with(&old, |_| { retries += 1; true });
        let a = new.assignment.lock().unwrap();
        assert_eq!((retries, a.priority, a.suspended_by_ucl, a.handoff_held, a.deferred_resume),
            (1, Some(RUNNABLE), false, false, false));
    }

    #[test]
    fn repeated_same_holder_wake_must_not_release_before_handoff() {
        let (old, new) = pending();
        let mut early = 0;
        new.assign_with_handoff(&old, RUNNABLE, true, true, true, Some(&new),
            || 0, |_| {}, |_| { early += 1; true });
        let mut deferred = 0;
        old.release_deferred_wakes_with(&old, |_| { deferred += 1; true });
        assert_eq!((early, deferred), (0, 1));
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod audit_edges {
    use super::*;
    use std::{sync::mpsc::channel, time::Instant};

    fn blocked_stop() -> (Arc<GuestPriority>, std::sync::mpsc::Sender<()>, std::thread::JoinHandle<(i32, bool)>) {
        let target = Arc::new(GuestPriority { tid: 70, ..Default::default() });
        target.set(RUNNABLE, true, || 0);
        let (entered_tx, entered_rx) = channel();
        let (go_tx, go_rx) = channel();
        let worker = target.clone();
        let t = std::thread::spawn(move || {
            let caller = GuestPriority { tid: 71, ..Default::default() };
            let mut resumed = false;
            let status = worker.assign_from(&caller, PARKED, true, true, || 0, |_| {}, |stop| {
                if stop {
                    entered_tx.send(()).unwrap();
                    go_rx.recv_timeout(Duration::from_secs(3)).unwrap();
                } else {
                    resumed = true;
                }
                true
            });
            (status, resumed)
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        (target, go_tx, t)
    }

    #[test]
    fn concurrent_demotion_must_not_succeed_on_timeout_before_stop() {
        let (target, go, join) = blocked_stop();
        let other = GuestPriority { tid: 72, ..Default::default() };
        let start = Instant::now();
        let status = target.assign_from(&other, PARKED, true, true, || 0, |_| {}, |_| true);
        let a = target.assignment.lock().unwrap();
        let pending = a.changing && a.park_requested && !a.condvar_parked && !a.suspended_by_ucl;
        println!("elapsed={:?} status={} pending={} suspended={}", start.elapsed(), status, pending, a.suspended_by_ucl);
        drop(a);
        go.send(()).unwrap();
        join.join().unwrap();
        assert!(!(pending && status >= 0));
    }

    #[test]
    fn same_core_wake_during_stop_must_wait_for_holder_to_park() {
        let (target, go, join) = blocked_stop();
        let holder = GuestPriority { tid: 73, ..Default::default() };
        holder.set(RUNNABLE, false, || 0);
        holder.set(RUNNABLE + 1, false, || 0);
        let st = target.assign_with_handoff(&holder, RUNNABLE, true, true, true, Some(&target), || 0, |_| {}, |_| true);
        assert_eq!(st, 0);
        go.send(()).unwrap();
        let (status, resumed) = join.join().unwrap();
        let a = target.assignment.lock().unwrap();
        assert_eq!(status, 0);
        assert!(!resumed && a.handoff_held && a.deferred_resume && a.suspended_by_ucl && !a.changing);
    }

    #[test]
    fn same_core_wake_during_stop_resumes_immediately_if_holder_already_parked() {
        let (target, go, join) = blocked_stop();
        let holder = GuestPriority { tid: 74, ..Default::default() };
        holder.set(RUNNABLE, false, || 0);
        holder.set(RUNNABLE + 1, false, || 0);
        let st = target.assign_with_handoff(&holder, RUNNABLE, true, true, true, Some(&target), || 0, |_| {}, |_| true);
        assert_eq!(st, 0);
        let mut early = 0;
        holder.release_deferred_wakes_with(&holder, |_| { early += 1; true });
        assert_eq!(early, 0);
        go.send(()).unwrap();
        let (status, resumed) = join.join().unwrap();
        let a = target.assignment.lock().unwrap();
        assert_eq!(status, 0);
        assert!(resumed && !a.handoff_held && !a.deferred_resume && !a.suspended_by_ucl && !a.changing);
    }

    #[test]
    fn external_demotion_via_suspend_first_releases_targets_deferred_resume_peers() {
        let old = Arc::new(GuestPriority { tid: 80, ..Default::default() });
        let new = Arc::new(GuestPriority { tid: 81, ..Default::default() });
        let intr = Arc::new(GuestPriority { tid: 82, ..Default::default() });
        old.set(RUNNABLE, false, || 0);
        old.set(RUNNABLE + 1, false, || 0);
        new.set(RUNNABLE, true, || 0);
        new.assign(PARKED, true, || 0, |stop| stop);
        assert_eq!(
            new.assign_with_handoff(
                &old, RUNNABLE, true, true, true, Some(&new),
                || 0, |_| {}, |_| panic!("unexpected early transition"),
            ),
            0
        );
        assert!(new.assignment.lock().unwrap().deferred_resume);
        assert!(old.has_deferred.load(Ordering::Acquire));

        let mut resumed = Vec::new();
        let st = old.assign_with_handoff_and_resumer(
            &intr, PARKED, true, true, false, None,
            || 0, |_| {},
            |stop| {
                assert!(stop);
                assert_eq!(intr.in_priority_rs.load(Ordering::SeqCst), 0);
                true
            },
            |tid| {
                assert_eq!(intr.in_priority_rs.load(Ordering::SeqCst), 0);
                assert!(old.assignment.try_lock().is_ok());
                resumed.push(tid);
                true
            },
        );
        assert_eq!(st, 0);
        assert_eq!(resumed, [81]);
        assert!(!old.has_deferred.load(Ordering::Acquire));
        let a = new.assignment.lock().unwrap();
        assert!(!a.handoff_held && !a.deferred_resume && !a.suspended_by_ucl && !a.changing);
    }

    #[test]
    fn failed_apply_and_stale_demotion_release_deferred_resume_peers() {
        for fail_apply in [true, false] {
            let old = Arc::new(GuestPriority { tid: 83, ..Default::default() });
            let new = Arc::new(GuestPriority { tid: 84, ..Default::default() });
            let intr = Arc::new(GuestPriority { tid: 85, ..Default::default() });
            old.set(RUNNABLE, false, || 0);
            old.set(RUNNABLE + 1, false, || 0);
            new.set(RUNNABLE, true, || 0);
            new.assign(PARKED, true, || 0, |stop| stop);
            assert_eq!(
                new.assign_with_handoff(
                    &old, RUNNABLE, true, true, true, Some(&new),
                    || 0, |_| {}, |_| panic!("unexpected early transition"),
                ),
                0
            );
            // Force non-suspend_first path by marking old condvar_parked = false & suspended_by_ucl = true.
            old.assignment.lock().unwrap().suspended_by_ucl = true;
            let mut resumed = Vec::new();
            let st = old.assign_with_handoff_and_resumer(
                &intr, PARKED, true, true, false, None,
                || {
                    if fail_apply {
                        fnd::STATUS_UNSUCCESSFUL
                    } else {
                        old.set(RUNNABLE, true, || 0);
                        0
                    }
                },
                |_| {},
                |_| true,
                |tid| {
                    assert_eq!(intr.in_priority_rs.load(Ordering::SeqCst), 0);
                    resumed.push(tid);
                    true
                },
            );
            assert_eq!(st < 0, fail_apply);
            assert_eq!(resumed, [84]);
            let a = new.assignment.lock().unwrap();
            assert!(!a.handoff_held && !a.deferred_resume && !a.suspended_by_ucl);
        }
    }
}

#[cfg(all(test, feature = "t-core-host"))]
mod abort_review {
    use super::*;
    fn pending() -> (Arc<GuestPriority>,Arc<GuestPriority>) {
        let old = Arc::new(GuestPriority {tid:41,..Default::default()});
        let new = Arc::new(GuestPriority {tid:42,..Default::default()});
        old.set(RUNNABLE,false,||0);
        old.set(RUNNABLE+1,false,||0);
        new.set(RUNNABLE,true,||0);
        new.assign(PARKED,true,||0,|stop|stop);
        new.assign_with_handoff(&old,RUNNABLE,true,true,true,Some(&new),||0,|_|{},|_|panic!("early transition"));
        assert!(old.has_deferred.load(Ordering::Acquire));
        (old,new)
    }

    #[test]
    fn failed_first_stop_must_not_release_peer_of_still_running_holder() {
        let (old,new)=pending();
        let other=GuestPriority {tid:43,..Default::default()};
        let mut wakes=vec![];
        let st=old.assign_with_handoff_and_resumer(&other,PARKED,true,true,false,None,
            ||panic!("no priority applied"),|_|{},|stop| {assert!(stop);false},
            |tid|{wakes.push(tid);true});
        assert!(st<0);
        let a=old.assignment.lock().unwrap();
        let b=new.assignment.lock().unwrap();
        println!("failed stop: holder={:?} native={} stopped={} wake={wakes:?} peer_stopped={}",a.priority,
            old.target_native.load(Ordering::SeqCst),a.suspended_by_ucl,b.suspended_by_ucl);
        assert!(wakes.is_empty() && b.suspended_by_ucl && b.handoff_held);
    }

    #[test]
    fn failed_stop_of_running_worker_preserves_last_applied_priority() {
        let target=GuestPriority {tid:44,..Default::default()};
        target.set(8,true,||0);
        target.set(RUNNABLE,false,||0);
        assert!(target.assign(PARKED,true,||panic!("no priority applied"),|_|false)<0);
        let p=target.query(false,Duration::ZERO);
        let a=target.assignment.lock().unwrap();
        println!("failed stop: query={p:?} native={} requested={} suspended={}",
            target.target_native.load(Ordering::SeqCst),a.park_requested,a.suspended_by_ucl);
        assert_eq!((p,a.park_requested,a.suspended_by_ucl),(Some(RUNNABLE),false,false));
    }

    #[test]
    fn failed_priority_after_first_stop_must_settle_its_own_suspend() {
        let target=GuestPriority {tid:45,..Default::default()};
        target.set(RUNNABLE,false,||0);
        let mut transitions=Vec::new();
        let st=target.assign(PARKED,true,||fnd::STATUS_UNSUCCESSFUL,|stop|{transitions.push(stop);true});
        assert!(st<0);
        let a=target.assignment.lock().unwrap();
        println!("apply failed: transitions={transitions:?} query={:?} suspended={}",a.priority,a.suspended_by_ucl);
        assert_eq!((transitions,a.priority,a.suspended_by_ucl),(vec![true,false],Some(RUNNABLE),false));
    }

    #[test]
    fn failed_priority_must_not_overwrite_newer_wake() {
        let target=GuestPriority {tid:46,..Default::default()};
        target.set(RUNNABLE,false,||0);
        let mut transitions=vec![];
        let st=target.assign(PARKED,true,|| {
            target.set(8,true,||0);
            fnd::STATUS_UNSUCCESSFUL
        }, |stop| {transitions.push(stop);true});
        assert!(st<0);
        let a=target.assignment.lock().unwrap();
        assert_eq!((a.priority,a.suspended_by_ucl,transitions),(Some(8),false,vec![true,false]));
    }

    #[test]
    fn failed_undo_keeps_the_count_for_a_later_wake() {
        let target=GuestPriority {tid:47,..Default::default()};
        target.set(RUNNABLE,false,||0);
        let mut operations=vec![];
        assert!(target.assign(PARKED,true,||fnd::STATUS_UNSUCCESSFUL,|stop|{operations.push(stop);stop})<0);
        assert!(target.assignment.lock().unwrap().suspended_by_ucl);
        assert_eq!(target.assign(RUNNABLE,true,||0,|stop|{operations.push(stop);true}),0);
        assert_eq!(operations,[true,false,false]);
        assert!(!target.assignment.lock().unwrap().suspended_by_ucl);
    }

    #[test]
    fn native_cache_is_clearable_twice_and_preserves_last_error() {
        unsafe {
            let (_, state) = lookup_self(true).unwrap();
            fnd::SetLastError(123);
            cache_self(&state);
            assert_eq!(fnd::GetLastError(), 123);
            assert!(Arc::ptr_eq(&state, &lookup_self_cached().unwrap()));
            assert_eq!(fnd::GetLastError(), 123);
            on_thread_exit();
            on_thread_exit();
            assert!(lookup_self_cached().is_none());
            assert_eq!(fnd::GetLastError(), 123);
        }
    }

    #[test]
    fn win32_exit_thread_flushes_self_entry_deferred_resume() {
        use std::sync::atomic::AtomicU32;
        static PEER_DONE: AtomicU32 = AtomicU32::new(0);
        PEER_DONE.store(0, Ordering::SeqCst);

        unsafe extern "system" fn test_tls_callback(_h: *mut c_void, reason: u32, _r: *mut c_void) {
            if reason == 3 {
                on_thread_exit();
            }
        }
        #[used]
        #[link_section = ".CRT$XLY"]
        static TEST_TLS_CB: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) = test_tls_callback;
        unsafe { std::ptr::read_volatile(&TEST_TLS_CB) };

        unsafe extern "system" fn peer_proc(_: *mut c_void) -> u32 {
            PEER_DONE.store(1, Ordering::SeqCst);
            0
        }

        struct HolderArgs {
            peer: Arc<GuestPriority>,
        }

        unsafe extern "system" fn holder_proc(param: *mut c_void) -> u32 {
            let args = Box::from_raw(param.cast::<HolderArgs>());
            let (_tid, holder) = lookup_self(true).expect("holder self entry");
            holder.set(RUNNABLE, false, || 0);
            holder.set(RUNNABLE + 1, false, || 0);
            args.peer.set(RUNNABLE, true, || 0);
            args.peer.assign(PARKED, true, || 0, |stop| stop);
            args.peer.assign_with_handoff(
                &holder,
                RUNNABLE,
                true,
                true,
                true,
                Some(&args.peer),
                || 0,
                |_| {},
                |_| panic!("resume must be deferred until holder yields or exits"),
            );
            assert!(holder.has_deferred.load(Ordering::Acquire));
            // Simulate a terminating guest thread raising to 31 and exiting without parking at 2.
            holder.set(31, false, || 0);
            assert!(holder.has_deferred.load(Ordering::Acquire));
            thr::ExitThread(0);
        }

        unsafe {
            let peer_h = thr::CreateThread(
                std::ptr::null(),
                0,
                Some(peer_proc),
                std::ptr::null(),
                thr::CREATE_SUSPENDED,
                std::ptr::null_mut(),
            );
            assert!(!peer_h.is_null());
            let peer_tid = thr::GetThreadId(peer_h);
            let peer = Arc::new(GuestPriority { tid: peer_tid, ..Default::default() });
            let args = Box::new(HolderArgs { peer: Arc::clone(&peer) });
            let holder_h = thr::CreateThread(
                std::ptr::null(),
                0,
                Some(holder_proc),
                Box::into_raw(args).cast(),
                0,
                std::ptr::null_mut(),
            );
            assert!(!holder_h.is_null());
            assert_eq!(thr::WaitForSingleObject(holder_h, 5_000), fnd::WAIT_OBJECT_0);
            let peer_wait = thr::WaitForSingleObject(peer_h, 5_000);
            fnd::CloseHandle(holder_h);
            if peer_wait != fnd::WAIT_OBJECT_0 {
                thr::ResumeThread(peer_h);
                let _ = thr::WaitForSingleObject(peer_h, 2_000);
            }
            fnd::CloseHandle(peer_h);
            assert_eq!(peer_wait, fnd::WAIT_OBJECT_0, "exiting holder must resume deferred peer");
            assert_eq!(PEER_DONE.load(Ordering::SeqCst), 1);
            let a = peer.assignment.lock().unwrap();
            assert!(!a.suspended_by_ucl && !a.handoff_held && !a.deferred_resume);
        }
    }

    #[test]
    fn no_suspend_guard_blocks_busy_and_inside_for_tracked_and_untracked_threads() {
        let tid = unsafe { thr::GetCurrentThreadId() };
        let state = Arc::new(GuestPriority { tid, ..Default::default() });
        assert!(!state.busy() && !state.inside());

        {
            let _g1 = NoSuspendGuard::from_state(Arc::clone(&state), 0);
            assert!(state.busy() && state.inside());
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 1);
            {
                let _g2 = NoSuspendGuard::from_state(Arc::clone(&state), 0);
                assert!(state.busy() && state.inside());
                assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 2);
            }
            assert!(state.busy() && state.inside());
            assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 1);
        }
        assert!(!state.busy() && !state.inside());
        assert_eq!(state.in_priority_rs.load(Ordering::SeqCst), 0);

        let slot = UNTRACKED_ACTIVE
            .iter()
            .position(|s| s.compare_exchange(0, tid, Ordering::SeqCst, Ordering::SeqCst).is_ok())
            .expect("free untracked slot");
        let g = NoSuspendGuard { state: None, untracked_slot: Some(slot), seen_gen: 0 };
        assert!(state.busy() && state.inside());
        drop(g);
        assert!(!state.busy() && !state.inside());
    }

    #[test]
    fn handoff_held_during_self_demote_wait_does_not_lose_wake() {
        use std::sync::mpsc;

        for in_flight_branch in [false, true] {
            let holder = Arc::new(GuestPriority { tid: 500, ..Default::default() });
            let target = Arc::new(GuestPriority { tid: 501, ..Default::default() });
            holder.set(RUNNABLE, false, || 0);
            holder.set(RUNNABLE + 1, false, || 0);
            target.set(RUNNABLE, false, || 0);

            {
                let mut a = target.assignment.lock().unwrap();
                a.issued = 1;
                if in_flight_branch {
                    a.applied = 0;
                } else {
                    a.applied = 1;
                    a.changing = true;
                    a.park_requested = true;
                }
            }

            let (done_tx, done_rx) = mpsc::channel();
            let target_t = Arc::clone(&target);
            let worker = std::thread::spawn(move || {
                let st = target_t.assign_with_handoff_and_resumer(
                    &target_t, PARKED, false, true, true, None, || 0, |_| {}, |_| true, |_| true,
                );
                let _ = done_tx.send(st);
            });

            // Wait until the worker is parked inside the branch under test.
            let wait_start = std::time::Instant::now();
            loop {
                let parked = target.assignment.lock().unwrap().condvar_parked;
                if parked || wait_start.elapsed() > Duration::from_secs(2) {
                    assert!(parked, "worker never entered wait (in_flight={in_flight_branch})");
                    break;
                }
                std::thread::yield_now();
            }

            // Deliver a runnable wake while keeping handoff_held true, then release the wait condition.
            {
                let mut a = target.assignment.lock().unwrap();
                a.priority = Some(RUNNABLE);
                target.target_native.store(RUNNABLE, Ordering::SeqCst);
                a.handoff_held = true;
                a.handoff_holder = holder.tid;
                a.changing = false;
                a.park_requested = false;
                a.applied = a.issued;
                holder.deferred_wake.lock().unwrap().push(Arc::clone(&target));
                holder.has_deferred.store(true, Ordering::SeqCst);
                target.changed.notify_all();
            }

            // Give the worker a chance to re-enter wait_parked with handoff_held=true
            // (on the old code, it overwrites priority with PARKED and blocks forever).
            std::thread::sleep(Duration::from_millis(15));
            holder.release_deferred_wakes_with(&holder, |_| true);

            let res = done_rx.recv_timeout(Duration::from_secs(2));
            if res.is_err() {
                // Unblock the worker on failure so the test process does not hang.
                let mut a = target.assignment.lock().unwrap();
                a.handoff_held = false;
                a.priority = Some(RUNNABLE);
                target.changed.notify_all();
            }
            let st = res.expect("self-demote wait lost wake while handoff_held was true");
            worker.join().unwrap();
            assert_eq!(st, fnd::STATUS_SUCCESS);
            assert_eq!(target.query(false, Duration::ZERO), Some(RUNNABLE));
        }
    }

    #[test]
    fn external_demotion_during_handoff_wait_keeps_thread_parked() {
        // The worker gives up the handoff after 25 ms. On a busy machine that can be too early.
        assert!((0..5).any(|_| external_demotion_during_handoff_wait()), "the handoff ended early five times");
    }

    /// False if the worker gave up the handoff before the demotion.
    fn external_demotion_during_handoff_wait() -> bool {
        use std::sync::mpsc;

        let holder = Arc::new(GuestPriority { tid: 510, ..Default::default() });
        let target = Arc::new(GuestPriority { tid: 511, ..Default::default() });
        holder.set(RUNNABLE, false, || 0);
        holder.set(RUNNABLE + 1, false, || 0);
        target.set(RUNNABLE, false, || 0);

        {
            let mut a = target.assignment.lock().unwrap();
            a.issued = 1;
            a.applied = 1;
            a.changing = true;
            a.park_requested = true;
        }

        let (done_tx, done_rx) = mpsc::channel();
        let target_t = Arc::clone(&target);
        let worker = std::thread::spawn(move || {
            let st = target_t.assign_with_handoff_and_resumer(
                &target_t, PARKED, false, true, true, None, || 0, |_| {}, |_| true, |_| true,
            );
            let _ = done_tx.send(st);
        });

        let wait_start = std::time::Instant::now();
        loop {
            let parked = target.assignment.lock().unwrap().condvar_parked;
            if parked || wait_start.elapsed() > Duration::from_secs(2) {
                assert!(parked, "worker never entered park_requested wait");
                break;
            }
            std::thread::yield_now();
        }

        {
            let mut a = target.assignment.lock().unwrap();
            a.priority = Some(RUNNABLE);
            target.target_native.store(RUNNABLE, Ordering::SeqCst);
            a.handoff_held = true;
            a.handoff_holder = holder.tid;
            a.changing = false;
            a.park_requested = false;
            holder.deferred_wake.lock().unwrap().push(Arc::clone(&target));
            holder.has_deferred.store(true, Ordering::SeqCst);
            target.changed.notify_all();
        }

        // Wait until the worker has moved into wait_parked under handoff_held.
        let handoff_start = std::time::Instant::now();
        loop {
            let a = target.assignment.lock().unwrap();
            let in_handoff = a.condvar_parked && a.handoff_held;
            let given_up = !a.handoff_held;
            drop(a);
            if given_up {
                worker.join().unwrap();
                return false;
            }
            if in_handoff && handoff_start.elapsed() >= Duration::from_millis(5) {
                break;
            }
            assert!(handoff_start.elapsed() < Duration::from_secs(2), "worker never held at handoff");
            std::thread::yield_now();
        }

        // External demotion during handoff wait must park without invoking transition.
        let transition_called = Arc::new(AtomicBool::new(false));
        let tc = Arc::clone(&transition_called);
        let st = target.assign_with_handoff_and_resumer(
            &holder, PARKED, true, false, true, Some(&target), || 0, |_| {},
            |_| { tc.store(true, Ordering::SeqCst); true }, |_| true,
        );
        assert_eq!(st, fnd::STATUS_SUCCESS);
        if transition_called.load(Ordering::SeqCst) && done_rx.recv_timeout(Duration::from_secs(2)).is_ok() {
            worker.join().unwrap();
            return false;
        }
        assert!(!transition_called.load(Ordering::SeqCst), "condvar-parked target must not trigger suspend transition");

        holder.release_deferred_wakes_with(&holder, |_| true);
        assert!(
            done_rx.recv_timeout(Duration::from_millis(40)).is_err(),
            "externally demoted worker must remain parked after handoff release"
        );
        assert_eq!(target.query(false, Duration::ZERO), Some(PARKED));

        // Wake it externally to finish cleanly.
        assert_eq!(
            target.assign_with_handoff_and_resumer(
                &holder, RUNNABLE, true, false, true, Some(&target), || 0, |_| {}, |_| true, |_| true,
            ),
            fnd::STATUS_SUCCESS,
        );
        let worker_st = done_rx.recv_timeout(Duration::from_secs(2)).expect("worker did not wake after external RUNNABLE");
        worker.join().unwrap();
        assert_eq!(worker_st, fnd::STATUS_SUCCESS);
        assert_eq!(target.query(false, Duration::ZERO), Some(RUNNABLE));
        true
    }
}

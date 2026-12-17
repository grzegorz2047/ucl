//! The title's fences: making them, their values, and waiting for them.
use super::*;

/// fences created through the device (AddRef'd: they are released at the end only)
/// (a read-write lock: `end_title` reads it with the title's threads suspended – a reader that
/// holds it then blocks no other reader)
pub(super) static FENCES: std::sync::RwLock<Vec<usize>> = std::sync::RwLock::new(Vec::new());

const FAST_FENCES_CAP: usize = 256;

/// Append-only lock-free mirror of `FENCES` for O(1) hot-fence and out-of-envelope checks in
/// `is_fence` without acquiring `FENCES.read()` on every queue `Signal`/`Wait`.
struct FastFenceTable {
    count: AtomicUsize,
    min_ptr: AtomicUsize,
    max_ptr: AtomicUsize,
    overflowed: std::sync::atomic::AtomicBool,
    hot: AtomicUsize,
    ptrs: [AtomicUsize; FAST_FENCES_CAP],
}

impl FastFenceTable {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            min_ptr: AtomicUsize::new(usize::MAX),
            max_ptr: AtomicUsize::new(0),
            overflowed: std::sync::atomic::AtomicBool::new(false),
            hot: AtomicUsize::new(0),
            ptrs: [const { AtomicUsize::new(0) }; FAST_FENCES_CAP],
        }
    }

    /// Insert `p` while the caller holds `FENCES.write()`.
    fn insert(&self, p: usize) {
        if p == 0 {
            return;
        }
        self.min_ptr.fetch_min(p, Ordering::Relaxed);
        self.max_ptr.fetch_max(p, Ordering::Relaxed);
        let n = self.count.load(Ordering::Relaxed);
        if n < FAST_FENCES_CAP {
            self.ptrs[n].store(p, Ordering::Relaxed);
            self.count.store(n + 1, Ordering::Release);
            self.hot.store(p, Ordering::Relaxed);
        } else {
            self.overflowed.store(true, Ordering::Release);
        }
    }

    /// Lock-free lookup: returns `Some(true)` on hit, `Some(false)` on definitive miss when
    /// `!overflowed`, or `None` when more than `FAST_FENCES_CAP` fences exist and the caller must
    /// fall back to `FENCES.read()`.
    #[inline]
    fn contains(&self, p: usize) -> Option<bool> {
        if p == 0 {
            return Some(false);
        }
        if self.hot.load(Ordering::Relaxed) == p {
            return Some(true);
        }
        let n = self.count.load(Ordering::Acquire);
        if n == 0 {
            return Some(false);
        }
        let overflowed = self.overflowed.load(Ordering::Acquire);
        if !overflowed
            && (p < self.min_ptr.load(Ordering::Relaxed) || p > self.max_ptr.load(Ordering::Relaxed))
        {
            return Some(false);
        }
        for slot in &self.ptrs[..n] {
            if slot.load(Ordering::Relaxed) == p {
                if self.hot.load(Ordering::Relaxed) != p {
                    self.hot.store(p, Ordering::Relaxed);
                }
                return Some(true);
            }
        }
        if overflowed { None } else { Some(false) }
    }
}

static FAST_FENCES: FastFenceTable = FastFenceTable::new();

const PC_FENCE_FLAGS_MASK: u32 = (D3D12_FENCE_FLAG_SHARED.0
    | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER.0
    | D3D12_FENCE_FLAG_NON_MONITORED.0) as u32;

/// Strip console-only `D3D12_FENCE_FLAGS` bits outside PC's valid mask (`SHARED`,
/// `SHARED_CROSS_ADAPTER`, `NON_MONITORED`) and any upper-32-bit caller garbage.
fn pc_fence_flags(flags: usize) -> usize {
    ((flags as u32) & PC_FENCE_FLAGS_MASK) as usize
}

/// CreateFence: strip console-only fence flags for the PC runtime; the fence is remembered for `end_title`
pub(super) unsafe extern "system" fn dev_create_fence(this: *mut c_void, value: usize, flags: usize, riid: *const GUID, ppv: *mut *mut c_void) -> HRESULT {
    let pc_flags = pc_fence_flags(flags);
    if (flags as u32) & !PC_FENCE_FLAGS_MASK != 0 {
        static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SEEN.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("D3D12.X: fence flags {:#x} – console-only bits dropped (passing {pc_flags:#x})", flags as u32);
        }
    }
    let hr = dev_create_fence_pc(this, value, pc_flags, riid, ppv);
    if hr >= 0 && !ppv.is_null() && !(*ppv).is_null() {
        let add: RefFn = std::mem::transmute(*vt(*ppv).add(1));
        add(*ppv);
        let n = {
            let mut g = FENCES.write().unwrap();
            g.push(*ppv as usize);
            FAST_FENCES.insert(*ppv as usize);
            g.len()
        };
        // `UCL_WATCH_FENCE=n`: writes over the n-th fence's first 8 bytes (its vtable) are logged
        if std::env::var("UCL_WATCH_FENCE").ok().and_then(|v| v.parse::<usize>().ok()) == Some(n) {
            crate::xlog_info!("D3D12.X: fence #{n} {:p} (initial value {value:#x}, flags {flags:#x}) watched", *ppv);
            crate::eh::watch_writes(*ppv as usize);
        }
    }
    hr
}

/// Whether `p` is a fence the title created.
pub(super) fn is_fence(p: usize) -> bool {
    if p == 0 {
        return false;
    }
    #[cfg(not(test))]
    if let Some(hit) = FAST_FENCES.contains(p) {
        return hit;
    }
    FENCES.read().unwrap_or_else(|e| e.into_inner()).contains(&p)
}

/// GetCompletedValue of `fence` as the PC has it, without what the hook below does for the title
/// on the way (it lands copies back, which takes the sparse state's lock): for UCL's own queries,
/// the ones made with that lock held above all. With the hook, each such query stood ~2 ms
/// trying for the lock its own thread held, and a pass over the pending copies took seconds
/// with every submitting thread behind it.
pub(in crate::hle::d3d12x) unsafe fn fence_completed(fence: &ID3D12Fence) -> u64 {
    const PC_GET_COMPLETED_VALUE: usize = 8;
    let p = fence.as_raw();
    // (a fence UCL holds a reference to: no need to ask Windows whether it can be read, as
    // `is_adopted` does)
    let f: unsafe extern "system" fn(*mut c_void) -> u64 = if is_ext(vt(p) as usize) {
        std::mem::transmute(orig_fn(p, PC_GET_COMPLETED_VALUE))
    } else {
        std::mem::transmute(*vt(p).add(PC_GET_COMPLETED_VALUE))
    };
    f(p)
}

/// Fence::GetCompletedValue. What the title's lists wrote into its sparse memory comes back
/// asynchronously (`sparse::readback_after_execute`): the copies back the value covers land first.
pub(super) unsafe extern "system" fn fence_get_completed_value(this: *mut c_void) -> u64 {
    let _fence_span = super::super::barrier_stats::title_other_span(super::super::barrier_stats::TitleOtherPart::Fence);
    let f: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "GetCompletedValue")));
    let v = f(this);
    super::super::sparse::settle_readbacks_try();
    super::super::title_textures::safe_fence_value(this as usize, v)
}

/// Bounded wait slice when aligning `SetEventOnCompletion` wakeups with `safe_fence_value`.
/// If a slice expires while the device and `ucl-fences` worker are alive, the wait warns once
/// and keeps waiting in bounded slices rather than waking the title early with stale data.
const FENCE_WAIT_VISIBLE_SLICE: std::time::Duration = std::time::Duration::from_secs(5);

const HR_DEVICE_REMOVED: HRESULT = windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED.0;
const HR_E_FAIL: HRESULT = 0x8000_4005u32 as i32;
const HR_E_OUTOFMEMORY: HRESULT = 0x8007_000Eu32 as i32;

/// Map the visibility wait outcome on the blocking `SetEventOnCompletion(value, NULL)` path
/// onto an honest `HRESULT`. Never returns fake `S_OK` when the wait did not reach `Ready` with
/// `visible >= target`.
fn decide_blocking_fence_wait(
    target: u64,
    hr: HRESULT,
    outcome: super::super::title_textures::FenceVisibilityWait,
) -> HRESULT {
    use super::super::title_textures::FenceVisibilityWait;
    match outcome {
        FenceVisibilityWait::Ready { visible } if visible >= target => hr,
        FenceVisibilityWait::DeviceRemoved { .. } => HR_DEVICE_REMOVED,
        FenceVisibilityWait::Ready { .. }
        | FenceVisibilityWait::WorkerStopped { .. }
        | FenceVisibilityWait::Cancelled { .. }
        | FenceVisibilityWait::TimedOut { .. } => HR_E_FAIL,
    }
}

/// Decide whether the `SetEventOnCompletion(value, event)` callback should signal the title's
/// event. Only `Ready` with `visible >= target` and `DeviceRemoved` (which matches D3D12's
/// device-removal event signaling with `GetCompletedValue() == u64::MAX`) signal the title;
/// abnormal termination never wakes the title early with stale visibility.
fn should_signal_title_event(
    fence: usize,
    target: u64,
    outcome: super::super::title_textures::FenceVisibilityWait,
) -> bool {
    use super::super::title_textures::FenceVisibilityWait;
    match outcome {
        FenceVisibilityWait::Ready { visible } if visible >= target => true,
        FenceVisibilityWait::DeviceRemoved { .. } => true,
        FenceVisibilityWait::Cancelled { .. } => false,
        FenceVisibilityWait::Ready { visible }
        | FenceVisibilityWait::WorkerStopped { visible }
        | FenceVisibilityWait::TimedOut { visible } => {
            super::super::title_textures::note_fence_wait_withheld_event();
            crate::xlog_error!(
                "D3D12.X: withholding title fence event after abnormal visibility wait termination (fence={fence:#x}, target={target}, visible={visible}, outcome={outcome:?})"
            );
            false
        }
    }
}

/// Whether a non-null `SetEventOnCompletion(value, event)` may safely pass `event` directly to
/// D3D12 without the visibility wrapper. A future fence value (`value > native_completed`) MUST
/// NEVER bypass the wrapper even if no textures or async readbacks exist yet, because a texture
/// download or async readback can be tied to that future value before the GPU signals it.
fn can_bypass_event_wrapper(
    readbacks_async: bool,
    value: u64,
    native_completed: u64,
    visible_completed: u64,
) -> bool {
    if native_completed == u64::MAX {
        return true;
    }
    !readbacks_async && value <= native_completed && value <= visible_completed
}

/// Outcome of the fallback waiter thread waiting on UCL's internal `own` fence event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FallbackWaitOutcome {
    Signaled,
    Cancelled,
    Shutdown,
    /// Waiting on `own` failed during a live session (`!cancelled && !shutting_down`); caller must
    /// still run `complete_fence_wait` (which polls native + safe visibility safely) rather than
    /// stranding the title event as if shutting down.
    WaitFailed { err: u32 },
}

/// Pure, testable core for [`wait_fallback_own_event`]: distinguishes `WAIT_OBJECT_0` (`own`),
/// `WAIT_OBJECT_0 + 1` (`shutdown_ev`), and `WAIT_FAILED` / unexpected errors. A failed
/// `WaitForMultipleObjects` logs `GetLastError` and falls back to bounded `WaitForSingleObject`
/// slices on `own`; a failed `WaitForSingleObject` during a live session returns `WaitFailed`
/// rather than misclassifying as `Shutdown`.
fn wait_fallback_own_event_with(
    has_shutdown_ev: bool,
    cancelled: &std::sync::atomic::AtomicBool,
    is_shutting_down: impl Fn() -> bool,
    mut wait_both: impl FnMut() -> u32,
    mut wait_own_slice: impl FnMut(u32) -> u32,
    mut last_error: impl FnMut() -> u32,
) -> FallbackWaitOutcome {
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    if has_shutdown_ev {
        let r = wait_both();
        if r == WAIT_OBJECT_0 {
            return if cancelled.load(Ordering::Acquire) {
                FallbackWaitOutcome::Cancelled
            } else if is_shutting_down() {
                FallbackWaitOutcome::Shutdown
            } else {
                FallbackWaitOutcome::Signaled
            };
        }
        if r == WAIT_OBJECT_0 + 1 {
            return if cancelled.load(Ordering::Acquire) {
                FallbackWaitOutcome::Cancelled
            } else {
                FallbackWaitOutcome::Shutdown
            };
        }
        let err = last_error();
        if cancelled.load(Ordering::Acquire) {
            return FallbackWaitOutcome::Cancelled;
        }
        if is_shutting_down() {
            return FallbackWaitOutcome::Shutdown;
        }
        crate::xlog_error!(
            "D3D12.X: WaitForMultipleObjects failed in fence fallback waiter (status={r:#x}, err={err:#x}); falling back to bounded wait on own event"
        );
    }
    loop {
        if cancelled.load(Ordering::Acquire) {
            return FallbackWaitOutcome::Cancelled;
        }
        if is_shutting_down() {
            return FallbackWaitOutcome::Shutdown;
        }
        let r = wait_own_slice(50);
        if r == WAIT_OBJECT_0 {
            return if cancelled.load(Ordering::Acquire) {
                FallbackWaitOutcome::Cancelled
            } else if is_shutting_down() {
                FallbackWaitOutcome::Shutdown
            } else {
                FallbackWaitOutcome::Signaled
            };
        }
        if r != WAIT_TIMEOUT {
            let err = last_error();
            if cancelled.load(Ordering::Acquire) {
                return FallbackWaitOutcome::Cancelled;
            }
            if is_shutting_down() {
                return FallbackWaitOutcome::Shutdown;
            }
            crate::xlog_error!(
                "D3D12.X: WaitForSingleObject failed in fence fallback waiter (status={r:#x}, err={err:#x}); falling back to visibility poll"
            );
            return FallbackWaitOutcome::WaitFailed { err };
        }
    }
}

/// Wait on `own` while remaining immediately interruptible by `shutdown_ev` (or bounded slices
/// checking `is_shutting_down` if `shutdown_ev` could not be created or failed), so fallback
/// threads never strand inside `WaitForSingleObject(INFINITE)` at shutdown and never misclassify
/// wait failures as shutdown during a live session.
unsafe fn wait_fallback_own_event(
    own: *mut c_void,
    shutdown_ev: *mut c_void,
    cancelled: &std::sync::atomic::AtomicBool,
    is_shutting_down: impl Fn() -> bool,
) -> FallbackWaitOutcome {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Threading::{
        WaitForMultipleObjects, WaitForSingleObject, INFINITE,
    };
    let handles = [own, shutdown_ev];
    wait_fallback_own_event_with(
        !shutdown_ev.is_null(),
        cancelled,
        is_shutting_down,
        || WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE),
        |ms| WaitForSingleObject(own, ms),
        || GetLastError(),
    )
}

/// A `fence_set_event_on_completion` wait: an owned clone of the fence, the awaited value, the
/// title's event, UCL's own event the fence sets, and the thread-pool wait on it (0 until registered).
struct FenceWait {
    fence: ID3D12Fence,
    value: u64,
    own: *mut c_void,
    title: *mut c_void,
    wait: AtomicUsize,
}

/// Shared completion step for both thread-pool and fallback-thread fence waiters.
unsafe fn complete_fence_wait(w: *mut FenceWait) {
    use super::super::title_textures::FenceVisibilityWait;
    use windows_sys::Win32::System::Threading::SetEvent;
    super::super::sparse::settle_readbacks_try();
    let fence_key = (*w).fence.as_raw() as usize;
    let outcome = super::super::title_textures::wait_safe_fence_value(
        &(*w).fence,
        (*w).value,
        FENCE_WAIT_VISIBLE_SLICE,
    );
    let decision_visible = outcome.visible();
    if should_signal_title_event(fence_key, (*w).value, outcome) {
        let is_removed = matches!(outcome, FenceVisibilityWait::DeviceRemoved { .. });
        super::super::title_textures::audit_fence_wait_release(
            fence_key,
            (*w).value,
            decision_visible,
            is_removed,
            true,
        );
        SetEvent((*w).title);
    }
}

unsafe extern "system" fn fence_wait_fired(ctx: *mut c_void, _timed_out: bool) {
    use windows_sys::Win32::System::Threading::UnregisterWaitEx;
    let w = ctx as *mut FenceWait;
    complete_fence_wait(w);
    let mut wh = (*w).wait.load(Ordering::Acquire);
    while wh == 0 {
        std::hint::spin_loop();
        wh = (*w).wait.load(Ordering::Acquire);
    }
    // no completion event: the registration goes once this callback returns
    UnregisterWaitEx(wh as *mut c_void, std::ptr::null_mut());
    windows_sys::Win32::Foundation::CloseHandle((*w).own);
    drop(Box::from_raw(w));
}

/// Registration handoff between the thread calling D3D12's `SetEventOnCompletion` and the
/// one-shot fallback waiter thread (`Pending -> Registered | Cancelled`). Gating the worker on
/// `Registered` before waiting or consuming any wait outcome ensures a failed registration never
/// enters `complete_fence_wait`, polls indefinitely, or signals the title's event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FallbackRegState {
    Pending,
    Registered,
    Cancelled,
}

struct FallbackRegHandoff {
    state: Mutex<FallbackRegState>,
    cv: std::sync::Condvar,
}

impl FallbackRegHandoff {
    fn new() -> Self {
        Self {
            state: Mutex::new(FallbackRegState::Pending),
            cv: std::sync::Condvar::new(),
        }
    }

    fn finish(&self, registered: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *st = if registered {
            FallbackRegState::Registered
        } else {
            FallbackRegState::Cancelled
        };
        self.cv.notify_all();
    }

    fn wait_registered(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while *st == FallbackRegState::Pending {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        *st == FallbackRegState::Registered
    }
}

/// Actions returned by [`run_fallback_worker_with`] so handle cleanup and completion can be
/// exhaustively unit tested for registration failures before/during wait and `WaitFailed`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FallbackWorkerAction {
    completed: bool,
    close_own: bool,
}

fn run_fallback_worker_with(
    handoff: &FallbackRegHandoff,
    is_shutting_down: impl Fn() -> bool,
    wait_fn: impl FnOnce() -> FallbackWaitOutcome,
    complete_fn: impl FnOnce(),
) -> FallbackWorkerAction {
    if !handoff.wait_registered() {
        return FallbackWorkerAction { completed: false, close_own: true };
    }
    match wait_fn() {
        FallbackWaitOutcome::Signaled => {
            complete_fn();
            FallbackWorkerAction { completed: true, close_own: true }
        }
        FallbackWaitOutcome::Cancelled => {
            FallbackWorkerAction { completed: false, close_own: true }
        }
        FallbackWaitOutcome::Shutdown => {
            // `end_title` signals every fence to `u64::MAX` before `TerminateProcess`; leave
            // `own` open so D3D12 never signals a closed handle during teardown.
            FallbackWorkerAction { completed: false, close_own: false }
        }
        FallbackWaitOutcome::WaitFailed { err } => {
            // Live registered wait failure on `own`: recover via `complete_fence_wait` (which
            // polls `fence_completed` and `safe_fence_value` safely without stranding the
            // title event or waking early). Close `own` only after completion and not on
            // `ERROR_INVALID_HANDLE` (6) or active shutdown.
            complete_fn();
            let close_own = err != windows_sys::Win32::Foundation::ERROR_INVALID_HANDLE
                && !is_shutting_down();
            FallbackWorkerAction { completed: true, close_own }
        }
    }
}

/// Fallback waiter when `RegisterWaitForSingleObject` fails: keeps visibility alignment intact
/// on a dedicated one-shot thread instead of silently falling back to an unaligned raw wait,
/// gates work on `Pending -> Registered | Cancelled`, and wakes cleanly on process shutdown.
unsafe fn fence_set_event_fallback_thread(
    f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HRESULT,
    this: *mut c_void,
    value: u64,
    w: *mut FenceWait,
) -> HRESULT {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    super::super::title_textures::note_fence_wait_wrapper_fallback();
    let own_raw = (*w).own as usize;
    let w_raw = w as usize;
    let shutdown_raw = super::super::title_textures::fence_wait_shutdown_event() as usize;
    let handoff = Arc::new(FallbackRegHandoff::new());
    let handoff_bg = Arc::clone(&handoff);
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_bg = Arc::clone(&cancelled);
    let spawned = std::thread::Builder::new().name("ucl-fence-wait".into()).spawn(move || {
        let own = own_raw as *mut c_void;
        let shutdown_ev = shutdown_raw as *mut c_void;
        let w = w_raw as *mut FenceWait;
        let action = run_fallback_worker_with(
            &handoff_bg,
            super::super::title_textures::fence_wait_shutting_down,
            || {
                wait_fallback_own_event(
                    own,
                    shutdown_ev,
                    &cancelled_bg,
                    super::super::title_textures::fence_wait_shutting_down,
                )
            },
            || complete_fence_wait(w),
        );
        if action.close_own {
            windows_sys::Win32::Foundation::CloseHandle(own);
        }
        drop(Box::from_raw(w));
    });
    if let Err(err) = spawned {
        crate::xlog_error!(
            "D3D12.X: RegisterWaitForSingleObject and fallback waiter thread both failed for fence {:#x} value {value}: {err}",
            this as usize
        );
        windows_sys::Win32::Foundation::CloseHandle((*w).own);
        drop(Box::from_raw(w));
        return HR_E_OUTOFMEMORY;
    }
    let hr = f(this, value, own_raw as *mut c_void);
    if hr < 0 {
        cancelled.store(true, Ordering::Release);
    }
    handoff.finish(hr >= 0);
    hr
}

/// Fence::SetEventOnCompletion. Once copies back land asynchronously, the title's event is set
/// after the fence is reached, sparse readbacks settle, and `title_textures::safe_fence_value`
/// visibly reaches `value`: the fence sets an event of UCL's own, and a thread-pool wait on that
/// aligns visibility before setting the title's event. Future fence values are always wrapped even
/// if no texture or async readback exists at registration time. A null event (blocking wait)
/// settles and aligns visibility before returning.
pub(super) unsafe extern "system" fn fence_set_event_on_completion(this: *mut c_void, value: u64, event: *mut c_void) -> HRESULT {
    use super::super::title_textures::FenceVisibilityWait;
    use windows_sys::Win32::System::Threading::{CreateEventW, RegisterWaitForSingleObject, UnregisterWaitEx, INFINITE, WT_EXECUTEONLYONCE};
    let _fence_span = super::super::barrier_stats::title_other_span(super::super::barrier_stats::TitleOtherPart::Fence);
    let f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HRESULT = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "SetEventOnCompletion")));
    if event.is_null() {
        let hr = {
            let _t = crate::hle::api_cost::time_if(
                super::super::write_watch_stats::deep() && !super::super::title_textures::is_own_work() && !super::super::present::presenting(),
                crate::hle::api_cost::Call::FenceWait,
            );
            f(this, value, event)
        };
        if hr >= 0 {
            super::super::sparse::settle_readbacks_try();
            let Some(fence) = ID3D12Fence::from_raw_borrowed(&this) else {
                return HR_E_FAIL;
            };
            let outcome = super::super::title_textures::wait_safe_fence_value(
                fence,
                value,
                FENCE_WAIT_VISIBLE_SLICE,
            );
            let decision_visible = outcome.visible();
            let res = decide_blocking_fence_wait(value, hr, outcome);
            if res >= 0 {
                let is_removed = matches!(outcome, FenceVisibilityWait::DeviceRemoved { .. });
                super::super::title_textures::audit_fence_wait_release(
                    this as usize,
                    value,
                    decision_visible,
                    is_removed,
                    true,
                );
            }
            return res;
        }
        return hr;
    }
    let Some(fence) = ID3D12Fence::from_raw_borrowed(&this).cloned() else {
        super::super::title_textures::note_fence_wait_wrapper_fallback();
        crate::xlog_error!("D3D12.X: fence_set_event_on_completion could not borrow fence {:p}", this);
        return HR_E_FAIL;
    };
    let readbacks_async = super::super::sparse::readbacks_async();
    if !readbacks_async {
        let native = fence_completed(&fence);
        let visible = if native == u64::MAX {
            u64::MAX
        } else {
            super::super::title_textures::safe_fence_value(this as usize, native)
        };
        if can_bypass_event_wrapper(readbacks_async, value, native, visible) {
            return f(this, value, event);
        }
    }
    let own = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
    if own.is_null() {
        super::super::title_textures::note_fence_wait_wrapper_fallback();
        crate::xlog_error!("D3D12.X: CreateEventW failed for fence visibility wrapper on {:p}", this);
        return HR_E_OUTOFMEMORY;
    }
    let w = Box::into_raw(Box::new(FenceWait { fence, value, own, title: event, wait: AtomicUsize::new(0) }));
    let mut wh = std::ptr::null_mut();
    if RegisterWaitForSingleObject(&mut wh, own, Some(fence_wait_fired), w as *const c_void, INFINITE, WT_EXECUTEONLYONCE) == 0 {
        return fence_set_event_fallback_thread(f, this, value, w);
    }
    (*w).wait.store(wh as usize, Ordering::Release);
    let hr = f(this, value, own);
    if hr < 0 {
        // the event will not be set: take the wait back (waiting for a running callback)
        if UnregisterWaitEx(wh, windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE) != 0 {
            windows_sys::Win32::Foundation::CloseHandle(own);
            drop(Box::from_raw(w));
        }
    }
    hr
}

/// Fence::Signal (CPU)
pub(super) unsafe extern "system" fn fence_signal(this: *mut c_void, value: u64) -> HRESULT {
    let f: unsafe extern "system" fn(*mut c_void, u64) -> HRESULT = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "Signal")));
    // (work that waits for it may use memory committed since it was submitted)
    super::super::sparse::send_pending();
    let hr = f(this, value);
    super::super::fence_x::note_cpu_signal(this as usize);
    if hr >= 0 {
        super::super::deferred_queue::note_cpu_signal(this as usize, value);
    }
    hr
}

#[cfg(test)]
mod flags_tests;

#[cfg(test)]
mod wait_caller_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;
    use super::super::super::title_textures::{FenceVisibilityWait, fence_wait_withheld_count_for_test};

    #[test]
    fn blocking_wait_outcome_propagates_device_removal_and_never_fakes_success() {
        assert_eq!(decide_blocking_fence_wait(7, 0, FenceVisibilityWait::Ready { visible: 7 }), 0);
        assert_eq!(decide_blocking_fence_wait(7, 0, FenceVisibilityWait::Ready { visible: 8 }), 0);
        assert_eq!(
            decide_blocking_fence_wait(7, 0, FenceVisibilityWait::Ready { visible: 6 }),
            HR_E_FAIL
        );
        assert_eq!(
            decide_blocking_fence_wait(7, 0, FenceVisibilityWait::DeviceRemoved { visible: u64::MAX }),
            HR_DEVICE_REMOVED
        );
        assert_eq!(
            decide_blocking_fence_wait(7, 0, FenceVisibilityWait::WorkerStopped { visible: 6 }),
            HR_E_FAIL
        );
        assert_eq!(
            decide_blocking_fence_wait(7, 0, FenceVisibilityWait::Cancelled { visible: 6 }),
            HR_E_FAIL
        );
        assert_eq!(
            decide_blocking_fence_wait(7, 0, FenceVisibilityWait::TimedOut { visible: 6 }),
            HR_E_FAIL
        );
    }

    #[test]
    fn event_callback_signals_only_ready_or_device_removed_and_counts_withheld() {
        let before = fence_wait_withheld_count_for_test();
        assert!(should_signal_title_event(0x1000, 7, FenceVisibilityWait::Ready { visible: 7 }));
        assert!(should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::DeviceRemoved { visible: u64::MAX }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::Cancelled { visible: 6 }
        ));
        assert_eq!(fence_wait_withheld_count_for_test(), before);

        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::WorkerStopped { visible: 6 }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::TimedOut { visible: 6 }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::Ready { visible: 6 }
        ));
        assert!(
            fence_wait_withheld_count_for_test() >= before + 3,
            "withheld abnormal outcomes must increment FENCE_WAIT_WITHHELD_EVENTS"
        );
    }

    #[test]
    fn future_fence_values_never_bypass_visibility_wrapper() {
        // Future value with no async readbacks and no textures MUST still be wrapped.
        assert!(!can_bypass_event_wrapper(false, 1, 0, 0));
        assert!(!can_bypass_event_wrapper(false, 10, 9, 9));
        // Completed natively, but visibility is still behind -> MUST wrap.
        assert!(!can_bypass_event_wrapper(false, 10, 10, 9));
        // Async sparse readbacks active -> MUST wrap even if completed.
        assert!(!can_bypass_event_wrapper(true, 10, 10, 10));
        // Already visibly complete with no async readbacks -> safe raw fast path.
        assert!(can_bypass_event_wrapper(false, 0, 0, 0));
        assert!(can_bypass_event_wrapper(false, 10, 10, 10));
        assert!(can_bypass_event_wrapper(false, 8, 10, 10));
        // Device removed -> immediate raw signaling matches DeviceRemoved semantics.
        assert!(can_bypass_event_wrapper(true, 10, u64::MAX, 0));
    }

    #[test]
    fn fallback_wait_wakes_on_shutdown_and_cancel_without_stranding() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

        unsafe {
            // 1. Event-driven shutdown wakeup via WaitForMultipleObjects.
            let own = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            let shut = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert!(!own.is_null() && !shut.is_null());
            let own_raw = own as usize;
            let shut_raw = shut as usize;
            let cancelled = Arc::new(AtomicBool::new(false));
            let c_bg = Arc::clone(&cancelled);
            let h = std::thread::spawn(move || {
                wait_fallback_own_event(own_raw as *mut c_void, shut_raw as *mut c_void, &c_bg, || false)
            });
            std::thread::sleep(std::time::Duration::from_millis(5));
            SetEvent(shut);
            assert_eq!(h.join().unwrap(), FallbackWaitOutcome::Shutdown);
            CloseHandle(own);
            CloseHandle(shut);

            // 2. Null shutdown-event polling fallback wakes on shutdown flag.
            let own2 = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            assert!(!own2.is_null());
            let own2_raw = own2 as usize;
            let shut_flag = Arc::new(AtomicBool::new(false));
            let s_bg = Arc::clone(&shut_flag);
            let c2 = Arc::new(AtomicBool::new(false));
            let c2_bg = Arc::clone(&c2);
            let h2 = std::thread::spawn(move || {
                wait_fallback_own_event(
                    own2_raw as *mut c_void,
                    std::ptr::null_mut(),
                    &c2_bg,
                    move || s_bg.load(Ordering::Acquire),
                )
            });
            std::thread::sleep(std::time::Duration::from_millis(10));
            shut_flag.store(true, Ordering::Release);
            assert_eq!(h2.join().unwrap(), FallbackWaitOutcome::Shutdown);
            CloseHandle(own2);

            // 3. Normal signal path and cancel path.
            let own3 = CreateEventW(std::ptr::null(), 0, 1, std::ptr::null());
            let shut3 = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert_eq!(
                wait_fallback_own_event(own3, shut3, &AtomicBool::new(false), || false),
                FallbackWaitOutcome::Signaled
            );
            SetEvent(own3);
            assert_eq!(
                wait_fallback_own_event(own3, shut3, &AtomicBool::new(true), || false),
                FallbackWaitOutcome::Cancelled
            );
            CloseHandle(own3);
            CloseHandle(shut3);
        }
    }

    #[test]
    fn fallback_wait_distinguishes_wait_failed_from_shutdown_and_recovers() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};

        // 1. WaitForMultipleObjects WAIT_FAILED while live MUST fall back to bounded own wait and recover.
        let mut own_polls = 0u32;
        let recovered = wait_fallback_own_event_with(
            true,
            &AtomicBool::new(false),
            || false,
            || WAIT_FAILED,
            |_ms| {
                own_polls += 1;
                if own_polls == 1 { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }
            },
            || 6,
        );
        assert_eq!(recovered, FallbackWaitOutcome::Signaled);
        assert_eq!(own_polls, 2);

        // 2. Both WaitForMultipleObjects and WaitForSingleObject WAIT_FAILED while live MUST return
        // WaitFailed (never Shutdown!).
        let failed = wait_fallback_own_event_with(
            true,
            &AtomicBool::new(false),
            || false,
            || WAIT_FAILED,
            |_ms| WAIT_FAILED,
            || 87,
        );
        assert_eq!(failed, FallbackWaitOutcome::WaitFailed { err: 87 });

        // 3. Explicit WAIT_OBJECT_0 + 1 still classifies cleanly as Shutdown.
        let shut = wait_fallback_own_event_with(
            true,
            &AtomicBool::new(false),
            || false,
            || WAIT_OBJECT_0 + 1,
            |_ms| panic!("must not poll own after shutdown event fired"),
            || 0,
        );
        assert_eq!(shut, FallbackWaitOutcome::Shutdown);
    }

    #[test]
    fn fallback_worker_gates_on_registration_handoff_before_wait_or_completion() {
        use std::sync::Arc;
        use windows_sys::Win32::Foundation::ERROR_INVALID_HANDLE;

        // 1. Registration fails BEFORE worker runs -> neither wait nor completion runs; own closes.
        let h_fail_early = FallbackRegHandoff::new();
        h_fail_early.finish(false);
        let mut waited = false;
        let mut completed = false;
        let act = run_fallback_worker_with(
            &h_fail_early,
            || false,
            || {
                waited = true;
                FallbackWaitOutcome::WaitFailed { err: 87 }
            },
            || completed = true,
        );
        assert_eq!(act, FallbackWorkerAction { completed: false, close_own: true });
        assert!(!waited && !completed);

        // 2. Worker blocks on Pending until registration fails asynchronously -> still never runs
        // wait or completion (even if wait would have returned WaitFailed).
        let h_fail_async = Arc::new(FallbackRegHandoff::new());
        let h_bg = Arc::clone(&h_fail_async);
        let worker = std::thread::spawn(move || {
            let mut ran_wait = false;
            let mut ran_complete = false;
            let a = run_fallback_worker_with(
                &h_bg,
                || false,
                || {
                    ran_wait = true;
                    FallbackWaitOutcome::WaitFailed { err: 87 }
                },
                || ran_complete = true,
            );
            (a, ran_wait, ran_complete)
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
        h_fail_async.finish(false);
        let (a2, w2, c2) = worker.join().unwrap();
        assert_eq!(a2, FallbackWorkerAction { completed: false, close_own: true });
        assert!(!w2 && !c2);

        // 3. Registration succeeds, then own wait fails -> recovers via completion once.
        let h_ok = FallbackRegHandoff::new();
        h_ok.finish(true);
        let mut comp_count = 0u32;
        let a3 = run_fallback_worker_with(
            &h_ok,
            || false,
            || FallbackWaitOutcome::WaitFailed { err: 87 },
            || comp_count += 1,
        );
        assert_eq!(a3, FallbackWorkerAction { completed: true, close_own: true });
        assert_eq!(comp_count, 1);

        // 4. Registered WaitFailed with ERROR_INVALID_HANDLE still completes, without double-closing own.
        let a4 = run_fallback_worker_with(
            &h_ok,
            || false,
            || FallbackWaitOutcome::WaitFailed { err: ERROR_INVALID_HANDLE },
            || comp_count += 1,
        );
        assert_eq!(a4, FallbackWorkerAction { completed: true, close_own: false });
        assert_eq!(comp_count, 2);

        // 5. Registered Shutdown skips completion and leaves own open for teardown.
        let a5 = run_fallback_worker_with(
            &h_ok,
            || true,
            || FallbackWaitOutcome::Shutdown,
            || panic!("must not complete on shutdown"),
        );
        assert_eq!(a5, FallbackWorkerAction { completed: false, close_own: false });
    }
}

#[cfg(test)]
mod fast_fence_tests {
    #![cfg(feature = "t-d3d12x-real")]
    use super::*;

    #[test]
    fn fast_fence_table_handles_empty_hot_envelope_and_overflow() {
        let t = FastFenceTable::new();
        assert_eq!(t.contains(0), Some(false));
        assert_eq!(t.contains(0x1000), Some(false));

        t.insert(0x2000);
        t.insert(0x4000);
        assert_eq!(t.contains(0x1000), Some(false)); // below min_ptr
        assert_eq!(t.contains(0x5000), Some(false)); // above max_ptr
        assert_eq!(t.contains(0x3000), Some(false)); // inside envelope, absent
        assert_eq!(t.contains(0x4000), Some(true));  // hot hit
        assert_eq!(t.contains(0x2000), Some(true));  // table scan hit + promotes hot
        assert_eq!(t.hot.load(Ordering::Relaxed), 0x2000);

        for k in 2..FAST_FENCES_CAP {
            t.insert(0x1_0000 + k * 0x100);
        }
        assert!(!t.overflowed.load(Ordering::Acquire));
        assert_eq!(t.contains(0x9_9999), Some(false));

        // Inserting past capacity sets overflowed: known entries still hit, unknown returns None.
        t.insert(0x8_0000);
        assert!(t.overflowed.load(Ordering::Acquire));
        assert_eq!(t.contains(0x2000), Some(true));
        assert_eq!(t.contains(0x8_0000), None);
        assert_eq!(t.contains(0x9_9999), None);
    }
}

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
/// onto an honest `HRESULT`. Never returns fake `S_OK` when the wait did not reach `Ready`.
fn decide_blocking_fence_wait(hr: HRESULT, outcome: super::super::title_textures::FenceVisibilityWait) -> HRESULT {
    use super::super::title_textures::FenceVisibilityWait;
    match outcome {
        FenceVisibilityWait::Ready { .. } => hr,
        FenceVisibilityWait::DeviceRemoved { .. } => HR_DEVICE_REMOVED,
        FenceVisibilityWait::WorkerStopped { .. }
        | FenceVisibilityWait::Cancelled { .. }
        | FenceVisibilityWait::TimedOut { .. } => HR_E_FAIL,
    }
}

/// Decide whether the `SetEventOnCompletion(value, event)` callback should signal the title's
/// event. Only `Ready` and `DeviceRemoved` (which matches D3D12's device-removal event signaling
/// with `GetCompletedValue() == u64::MAX`) signal the title; abnormal termination never wakes
/// the title early with stale visibility.
fn should_signal_title_event(
    fence: usize,
    target: u64,
    outcome: super::super::title_textures::FenceVisibilityWait,
) -> bool {
    use super::super::title_textures::FenceVisibilityWait;
    match outcome {
        FenceVisibilityWait::Ready { .. } | FenceVisibilityWait::DeviceRemoved { .. } => true,
        FenceVisibilityWait::Cancelled { .. } => false,
        FenceVisibilityWait::WorkerStopped { visible } | FenceVisibilityWait::TimedOut { visible } => {
            crate::xlog_error!(
                "D3D12.X: withholding title fence event after abnormal visibility wait termination (fence={fence:#x}, target={target}, visible={visible}, outcome={outcome:?})"
            );
            false
        }
    }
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
    use windows_sys::Win32::System::Threading::SetEvent;
    super::super::sparse::settle_readbacks_try();
    let fence_key = (*w).fence.as_raw() as usize;
    let outcome = super::super::title_textures::wait_safe_fence_value(
        &(*w).fence,
        (*w).value,
        FENCE_WAIT_VISIBLE_SLICE,
    );
    if should_signal_title_event(fence_key, (*w).value, outcome) {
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

/// Fallback waiter when `RegisterWaitForSingleObject` fails: keeps visibility alignment intact
/// on a dedicated one-shot thread instead of silently falling back to an unaligned raw wait.
unsafe fn fence_set_event_fallback_thread(
    f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HRESULT,
    this: *mut c_void,
    value: u64,
    w: *mut FenceWait,
) -> HRESULT {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use windows_sys::Win32::System::Threading::{SetEvent, WaitForSingleObject, INFINITE};
    super::super::title_textures::note_fence_wait_wrapper_fallback();
    let own_raw = (*w).own as usize;
    let w_raw = w as usize;
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancelled_bg = Arc::clone(&cancelled);
    let spawned = std::thread::Builder::new().name("ucl-fence-wait".into()).spawn(move || {
        let own = own_raw as *mut c_void;
        let w = w_raw as *mut FenceWait;
        WaitForSingleObject(own, INFINITE);
        if !cancelled_bg.load(Ordering::Acquire) {
            complete_fence_wait(w);
        }
        windows_sys::Win32::Foundation::CloseHandle(own);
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
        SetEvent(own_raw as *mut c_void);
    }
    hr
}

/// Fence::SetEventOnCompletion. Once copies back land asynchronously, the title's event is set
/// after the fence is reached, sparse readbacks settle, and `title_textures::safe_fence_value`
/// visibly reaches `value`: the fence sets an event of UCL's own, and a thread-pool wait on that
/// aligns visibility before setting the title's event. A null event (blocking wait) settles and
/// aligns visibility before returning.
pub(super) unsafe extern "system" fn fence_set_event_on_completion(this: *mut c_void, value: u64, event: *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Threading::{CreateEventW, RegisterWaitForSingleObject, UnregisterWaitEx, INFINITE, WT_EXECUTEONLYONCE};
    let _fence_span = super::super::barrier_stats::title_other_span(super::super::barrier_stats::TitleOtherPart::Fence);
    let f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HRESULT = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "SetEventOnCompletion")));
    if event.is_null() || (!super::super::sparse::readbacks_async() && !super::super::title_textures::any()) {
        let hr = {
            let _t = crate::hle::api_cost::time_if(
                event.is_null() && super::super::write_watch_stats::deep() && !super::super::title_textures::is_own_work() && !super::super::present::presenting(),
                crate::hle::api_cost::Call::FenceWait,
            );
            f(this, value, event)
        };
        if event.is_null() && hr >= 0 {
            super::super::sparse::settle_readbacks_try();
            let Some(fence) = ID3D12Fence::from_raw_borrowed(&this) else {
                return HR_E_FAIL;
            };
            let outcome = super::super::title_textures::wait_safe_fence_value(
                fence,
                value,
                FENCE_WAIT_VISIBLE_SLICE,
            );
            return decide_blocking_fence_wait(hr, outcome);
        }
        return hr;
    }
    let Some(fence) = ID3D12Fence::from_raw_borrowed(&this).cloned() else {
        super::super::title_textures::note_fence_wait_wrapper_fallback();
        crate::xlog_error!("D3D12.X: fence_set_event_on_completion could not borrow fence {:p}", this);
        return HR_E_FAIL;
    };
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
    use super::super::super::title_textures::FenceVisibilityWait;

    #[test]
    fn blocking_wait_outcome_propagates_device_removal_and_never_fakes_success() {
        assert_eq!(decide_blocking_fence_wait(0, FenceVisibilityWait::Ready { visible: 7 }), 0);
        assert_eq!(
            decide_blocking_fence_wait(0, FenceVisibilityWait::DeviceRemoved { visible: u64::MAX }),
            HR_DEVICE_REMOVED
        );
        assert_eq!(
            decide_blocking_fence_wait(0, FenceVisibilityWait::WorkerStopped { visible: 6 }),
            HR_E_FAIL
        );
        assert_eq!(
            decide_blocking_fence_wait(0, FenceVisibilityWait::Cancelled { visible: 6 }),
            HR_E_FAIL
        );
        assert_eq!(
            decide_blocking_fence_wait(0, FenceVisibilityWait::TimedOut { visible: 6 }),
            HR_E_FAIL
        );
    }

    #[test]
    fn event_callback_signals_only_ready_or_device_removed() {
        assert!(should_signal_title_event(0x1000, 7, FenceVisibilityWait::Ready { visible: 7 }));
        assert!(should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::DeviceRemoved { visible: u64::MAX }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::WorkerStopped { visible: 6 }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::Cancelled { visible: 6 }
        ));
        assert!(!should_signal_title_event(
            0x1000,
            7,
            FenceVisibilityWait::TimedOut { visible: 6 }
        ));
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

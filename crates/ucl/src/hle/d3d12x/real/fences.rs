//! The title's fences: making them, their values, and waiting for them.
use super::*;

/// fences created through the device (AddRef'd: they are released at the end only)
/// (a read-write lock: `is_fence` reads it on every queue call, and `end_title` reads it with
/// the title's threads suspended – a reader that holds it then blocks no other reader)
pub(super) static FENCES: std::sync::RwLock<Vec<usize>> = std::sync::RwLock::new(Vec::new());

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
    p != 0 && FENCES.read().unwrap_or_else(|e| e.into_inner()).contains(&p)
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
    let f: unsafe extern "system" fn(*mut c_void) -> u64 = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "GetCompletedValue")));
    let v = f(this);
    super::super::sparse::settle_readbacks_try();
    super::super::title_textures::safe_fence_value(this as usize, v)
}

/// A `fence_set_event_on_completion` wait: the title's event, UCL's own event the fence sets, and
/// the thread-pool wait on it (0 until registered)
struct FenceWait {
    own: *mut c_void,
    title: *mut c_void,
    wait: AtomicUsize,
}

unsafe extern "system" fn fence_wait_fired(ctx: *mut c_void, _timed_out: bool) {
    use windows_sys::Win32::System::Threading::{SetEvent, UnregisterWaitEx};
    let w = ctx as *mut FenceWait;
    super::super::sparse::settle_readbacks_try();
    SetEvent((*w).title);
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

/// Fence::SetEventOnCompletion. Once copies back land asynchronously, the title's event is set
/// after the fence is reached and the copies back it covers landed: the fence sets an event of
/// UCL's own, and a thread-pool wait on that settles them and sets the title's. A null event
/// (a blocking wait) settles them after it.
pub(super) unsafe extern "system" fn fence_set_event_on_completion(this: *mut c_void, value: u64, event: *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Threading::{CreateEventW, RegisterWaitForSingleObject, UnregisterWaitEx, INFINITE, WT_EXECUTEONLYONCE};
    let f: unsafe extern "system" fn(*mut c_void, u64, *mut c_void) -> HRESULT = std::mem::transmute(orig_fn(this, pc_slot!("ID3D12Fence", "SetEventOnCompletion")));
    if event.is_null() || !super::super::sparse::readbacks_async() {
        let hr = {
            let _t = crate::hle::api_cost::time_if(
                event.is_null() && super::super::look_stats::deep() && !super::super::title_textures::is_own_work() && !super::super::present::presenting(),
                crate::hle::api_cost::Call::FenceWait,
            );
            f(this, value, event)
        };
        if event.is_null() {
            super::super::sparse::settle_readbacks_try();
        }
        return hr;
    }
    let own = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
    if own.is_null() {
        return f(this, value, event);
    }
    let w = Box::into_raw(Box::new(FenceWait { own, title: event, wait: AtomicUsize::new(0) }));
    let mut wh = std::ptr::null_mut();
    if RegisterWaitForSingleObject(&mut wh, own, Some(fence_wait_fired), w as *const c_void, INFINITE, WT_EXECUTEONLYONCE) == 0 {
        windows_sys::Win32::Foundation::CloseHandle(own);
        drop(Box::from_raw(w));
        return f(this, value, event);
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
mod fence_flags_tests;

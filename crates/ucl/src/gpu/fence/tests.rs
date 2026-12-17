#![cfg(feature = "t-core-host")]
use super::*;
use std::cell::Cell;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use windows::core::{Interface, HRESULT};
use windows::Win32::Foundation::{E_OUTOFMEMORY, S_OK};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device_Vtbl, ID3D12Fence_Vtbl};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_HUNG;
use windows::Win32::System::Threading::SetEvent;

#[repr(C)]
struct MockFence {
    vtable: *const usize,
    value: Cell<u64>,
    on_arm: Option<(u64, bool)>,
    arm_result: HRESULT,
    arms: Cell<u32>,
}

#[repr(C)]
struct MockDevice {
    vtable: *const usize,
    reason: HRESULT,
}

unsafe extern "system" fn value(this: *mut c_void) -> u64 {
    (*this.cast::<MockFence>()).value.get()
}

unsafe extern "system" fn arm(this: *mut c_void, _target: u64, event: HANDLE) -> HRESULT {
    let fence = &*this.cast::<MockFence>();
    fence.arms.set(fence.arms.get() + 1);
    if let Some((value, wake)) = fence.on_arm {
        fence.value.set(value);
        if wake {
            let _ = SetEvent(event);
        }
    }
    fence.arm_result
}

unsafe extern "system" fn reason(this: *mut c_void) -> HRESULT {
    (*this.cast::<MockDevice>()).reason
}

extern "system" fn unexpected_call() {
    std::process::abort();
}

fn mock_wait(
    initial: u64, target: u64, on_arm: Option<(u64, bool)>, arm_result: HRESULT, removal_reason: HRESULT,
) -> (Result<(), FenceError>, u32) {
    // Back the full vtables and implement the three methods used by wait.
    const SLOT: usize = size_of::<usize>();
    let mut fence_vtable = [unexpected_call as usize; size_of::<ID3D12Fence_Vtbl>() / SLOT];
    fence_vtable[offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / SLOT] = value as usize;
    fence_vtable[offset_of!(ID3D12Fence_Vtbl, SetEventOnCompletion) / SLOT] = arm as usize;
    let mut device_vtable = [unexpected_call as usize; size_of::<ID3D12Device_Vtbl>() / SLOT];
    device_vtable[offset_of!(ID3D12Device_Vtbl, GetDeviceRemovedReason) / SLOT] = reason as usize;
    let mut mock_fence = MockFence {
        vtable: fence_vtable.as_ptr(),
        value: Cell::new(initial),
        on_arm,
        arm_result,
        arms: Cell::new(0),
    };
    let mut mock_device = MockDevice { vtable: device_vtable.as_ptr(), reason: removal_reason };
    let fence_raw = std::ptr::from_mut(&mut mock_fence).cast();
    let device_raw = std::ptr::from_mut(&mut mock_device).cast();
    let result = unsafe {
        let fence = ID3D12Fence::from_raw_borrowed(&fence_raw).unwrap();
        let dev = ID3D12Device::from_raw_borrowed(&device_raw).unwrap();
        wait(fence, target, dev, None, 0)
    };
    (result, mock_fence.arms.get())
}

#[test]
fn completed_fence_skips_event_registration() {
    for value in [7, 8, u64::MAX - 1] {
        let (result, arms) = mock_wait(value, 7, None, E_OUTOFMEMORY, S_OK);
        assert!(result.is_ok());
        assert_eq!(arms, 0);
    }
}

#[test]
fn removal_precedes_completion_even_for_zero_target() {
    let (result, arms) = mock_wait(u64::MAX, 0, None, S_OK, DXGI_ERROR_DEVICE_HUNG);
    assert!(matches!(result, Err(FenceError::Removed(e)) if e.code() == DXGI_ERROR_DEVICE_HUNG));
    assert_eq!(arms, 0);

    let (result, _) = mock_wait(u64::MAX, 7, None, S_OK, S_OK);
    assert!(matches!(result, Err(FenceError::Removed(e)) if e.code() == DXGI_ERROR_DEVICE_REMOVED));
}

#[test]
fn event_wake_requires_a_valid_completed_value() {
    let (result, arms) = mock_wait(6, 7, Some((7, true)), S_OK, S_OK);
    assert!(result.is_ok());
    assert_eq!(arms, 1);

    let (result, arms) = mock_wait(6, 7, Some((u64::MAX, true)), S_OK, DXGI_ERROR_DEVICE_HUNG);
    assert!(matches!(result, Err(FenceError::Removed(e)) if e.code() == DXGI_ERROR_DEVICE_HUNG));
    assert_eq!(arms, 1);

    // An event can already be signalled for an earlier wait on the reused handle.
    let (result, _) = mock_wait(6, 7, Some((6, true)), S_OK, S_OK);
    assert!(matches!(result, Err(FenceError::Timeout(0))));
}

#[test]
fn timeout_resamples_the_fence() {
    let (result, _) = mock_wait(6, 7, Some((7, false)), S_OK, S_OK);
    assert!(result.is_ok());

    let (result, _) = mock_wait(6, 7, Some((u64::MAX, false)), S_OK, S_OK);
    assert!(matches!(result, Err(FenceError::Removed(e)) if e.code() == DXGI_ERROR_DEVICE_REMOVED));
}

#[test]
fn pending_and_registration_failure_keep_their_own_errors() {
    let (result, arms) = mock_wait(6, 7, None, S_OK, S_OK);
    assert!(matches!(result, Err(FenceError::Timeout(0))));
    assert_eq!(arms, 1);

    let (result, _) = mock_wait(6, 7, None, E_OUTOFMEMORY, S_OK);
    assert!(matches!(result, Err(FenceError::Api("SetEventOnCompletion", e)) if e.code() == E_OUTOFMEMORY));

    let (result, _) = mock_wait(6, 7, Some((u64::MAX, true)), E_OUTOFMEMORY, DXGI_ERROR_DEVICE_HUNG);
    assert!(matches!(result, Err(FenceError::Removed(e)) if e.code() == DXGI_ERROR_DEVICE_HUNG));
}

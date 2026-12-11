//! Completion checks for UCL-owned D3D12 fences.

use std::fmt;
use std::time::Instant;

use windows::core::Error;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

#[derive(Debug)]
pub(crate) enum FenceError {
    Removed(Error),
    Timeout(u32),
    Api(&'static str, Error),
    UnexpectedWait(u32),
}

impl fmt::Display for FenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Removed(e) => write!(f, "D3D12 device removed ({:#010x}: {})", e.code().0 as u32, e.message()),
            Self::Timeout(ms) => write!(f, "GPU fence still pending after {ms} ms"),
            Self::Api(op, e) => write!(f, "{op} failed: {e}"),
            Self::UnexpectedWait(status) => write!(f, "WaitForSingleObject returned {status:#x}"),
        }
    }
}

pub(crate) unsafe fn api_error(dev: &ID3D12Device, op: &'static str, error: Error) -> FenceError {
    dev.GetDeviceRemovedReason().err().map_or(FenceError::Api(op, error), FenceError::Removed)
}

pub(crate) unsafe fn completed_value(fence: &ID3D12Fence, dev: &ID3D12Device) -> Result<u64, FenceError> {
    let value = fence.GetCompletedValue();
    // Removal signals monitored fences to UINT64_MAX and can wake their waiters.
    if value == u64::MAX {
        let reason = dev.GetDeviceRemovedReason().err().unwrap_or_else(|| Error::from_hresult(DXGI_ERROR_DEVICE_REMOVED));
        return Err(FenceError::Removed(reason));
    }
    Ok(value)
}

struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

/// Wait for a valid completion sample. A reused event can also wake for an earlier registration.
pub(crate) unsafe fn wait(
    fence: &ID3D12Fence, target: u64, dev: &ID3D12Device, event: Option<HANDLE>, timeout_ms: u32,
) -> Result<(), FenceError> {
    if completed_value(fence, dev)? >= target {
        return Ok(());
    }
    let owned;
    let event = match event {
        Some(event) => event,
        None => {
            owned = Event(CreateEventW(None, false, false, None).map_err(|e| api_error(dev, "CreateEventW", e))?);
            owned.0
        }
    };
    if let Err(e) = fence.SetEventOnCompletion(target, event) {
        completed_value(fence, dev)?;
        return Err(api_error(dev, "SetEventOnCompletion", e));
    }
    let start = Instant::now();
    let mut remaining = timeout_ms;
    let wait_stall = crate::stall::span(crate::stall::StallKind::GpuWait);
    loop {
        let status = WaitForSingleObject(event, remaining);
        let error = (status == WAIT_FAILED).then(Error::from_thread);
        let completed = completed_value(fence, dev)?;
        if let Some(e) = error {
            return Err(api_error(dev, "WaitForSingleObject", e));
        }
        if status != WAIT_OBJECT_0 && status != WAIT_TIMEOUT {
            return Err(FenceError::UnexpectedWait(status.0));
        }
        if completed >= target {
            return Ok(());
        }
        let elapsed = start.elapsed().as_millis();
        if status == WAIT_TIMEOUT || elapsed >= u128::from(timeout_ms) {
            drop(wait_stall);
            return Err(dev.GetDeviceRemovedReason().err().map_or(FenceError::Timeout(timeout_ms), FenceError::Removed));
        }
        remaining = timeout_ms - elapsed as u32;
    }
}

#[cfg(test)]
mod tests;

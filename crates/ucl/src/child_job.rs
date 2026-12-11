//! RAII Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
//!
//! Assigning child processes (the host process and shader/pipeline preparation workers) to a
//! [`KillOnCloseJob`] guarantees that when the job is dropped — or when the owning process
//! crashes or is forcibly terminated — Windows immediately terminates all assigned child
//! processes and their descendants.

use std::ffi::c_void;
use std::os::windows::io::AsRawHandle;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

/// Owned Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
///
/// The handle is created non-inheritable (`lpJobAttributes = NULL`), so child processes spawned
/// with `bInheritHandles = TRUE` never inherit a duplicate handle that would keep the job alive
/// after the owning process exits.
#[derive(Debug)]
pub struct KillOnCloseJob {
    handle: HANDLE,
}

// SAFETY: A Windows Job Object kernel handle is valid process-wide and safe to pass to
// `AssignProcessToJobObject` concurrently from any thread; `CloseHandle` runs exclusively in
// `Drop::drop(&mut self)`.
unsafe impl Send for KillOnCloseJob {}
unsafe impl Sync for KillOnCloseJob {}

impl KillOnCloseJob {
    /// Create an anonymous, non-inheritable Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
    ///
    /// Returns `None` if the host OS/runtime does not permit creating or configuring the job
    /// object, allowing callers to fall back gracefully without breaking launch.
    pub fn new() -> Option<Self> {
        // SAFETY: Both arguments may be null (non-inheritable default security, unnamed job).
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return None;
        }
        let mut info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `handle` is a valid job handle from `CreateJobObjectW`, and `info` matches
        // the exact struct and byte size required for `JobObjectExtendedLimitInformation`.
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            // SAFETY: `handle` is non-null and owned exclusively here.
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }
        Some(Self { handle })
    }

    /// Assign a Windows process handle (`HANDLE`) to this job object.
    ///
    /// Returns `false` if `process_handle` is null or if assignment is rejected (for example,
    /// on an older host that does not support nested jobs).
    pub fn assign_handle(&self, process_handle: *mut c_void) -> bool {
        if process_handle.is_null() {
            return false;
        }
        // SAFETY: `self.handle` is a live job handle owned by `self`.
        unsafe { AssignProcessToJobObject(self.handle, process_handle) != 0 }
    }

    /// Assign a [`std::process::Child`] process to this job object.
    pub fn assign_child(&self, child: &std::process::Child) -> bool {
        self.assign_handle(child.as_raw_handle())
    }
}

impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        // SAFETY: `self.handle` is a non-null handle owned exclusively by `self`. Closing the
        // last handle triggers `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` for any remaining members.
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
mod tests;

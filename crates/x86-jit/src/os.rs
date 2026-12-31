//! Memory that can be written and executed.

use std::io;

pub struct CodeBuffer {
    pub base: *mut u8,
    pub len: usize,
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(address: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    }

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    pub unsafe fn alloc(len: usize) -> *mut u8 {
        VirtualAlloc(std::ptr::null_mut(), len, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE).cast()
    }

    pub unsafe fn free(base: *mut u8, _len: usize) {
        VirtualFree(base.cast(), 0, MEM_RELEASE);
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use std::ffi::c_void;

    extern "C" {
        fn mmap(address: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn munmap(address: *mut c_void, len: usize) -> i32;
    }

    const PROT_READ_WRITE_EXEC: i32 = 7;
    const MAP_PRIVATE_ANONYMOUS_NORESERVE: i32 = 0x4022;

    pub unsafe fn alloc(len: usize) -> *mut u8 {
        let base = mmap(std::ptr::null_mut(), len, PROT_READ_WRITE_EXEC, MAP_PRIVATE_ANONYMOUS_NORESERVE, -1, 0);
        if base as isize == -1 {
            std::ptr::null_mut()
        } else {
            base.cast()
        }
    }

    pub unsafe fn free(base: *mut u8, len: usize) {
        munmap(base.cast(), len);
    }
}

impl CodeBuffer {
    pub fn new(len: usize) -> io::Result<Self> {
        let base = unsafe { sys::alloc(len) };
        if base.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { base, len })
    }

    pub fn write(&mut self, at: usize, code: &[u8]) {
        assert!(at <= self.len && code.len() <= self.len - at);
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.base.add(at), code.len()) }
    }
}

impl Drop for CodeBuffer {
    fn drop(&mut self) {
        unsafe { sys::free(self.base, self.len) }
    }
}

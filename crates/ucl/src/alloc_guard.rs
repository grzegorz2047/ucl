//! UCL's global allocator: the system's, plus what happens when it fails.
//!
//! On the PS5 every committed page comes out of one pool of direct memory that the title, Wine,
//! UCL and the GPU driver share. When it runs out, an allocation of UCL's fails and Rust ends the
//! process with only "memory allocation of N bytes failed". This wrapper:
//! - keeps a ballast (committed and touched while memory is plentiful, `set_ballast`) and frees
//!   it at the first failure, then asks again, so one failure is not the end;
//! - says what failed and where from (return addresses as module+offset, written to stderr from
//!   a buffer on the stack: the heap is what just failed).
//!
//! Nothing here allocates on the failure path.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};

pub mod sites;

/// What the wrapper does when the inner allocator fails (a seam for the tests).
pub trait OnFailure {
    /// Give memory back so the allocation can be asked again: true when the ballast was freed for
    /// this call (or by an in-flight release this call waited on).
    fn release(&self) -> bool;
    /// The allocation of `layout` failed; `freed`: `release` gave the ballast back for this call;
    /// `ok`: the second attempt got memory.
    fn failed(&self, layout: Layout, freed: bool, ok: bool);
}

/// The system allocator behind `OnFailure`.
pub struct UclAlloc<A, H> {
    pub inner: A,
    pub hook: H,
}

impl<A: GlobalAlloc, H: OnFailure> UclAlloc<A, H> {
    #[cold]
    #[inline(never)]
    fn after_failure(&self, layout: Layout, again: impl FnOnce() -> *mut u8) -> *mut u8 {
        let freed = self.hook.release();
        // Always try once more even when `release()` returned `false`: another thread may have
        // finished releasing the ballast moments earlier between the first failure and `release()`.
        let p = again();
        self.hook.failed(layout, freed, !p.is_null());
        p
    }
}

unsafe impl<A: GlobalAlloc, H: OnFailure> GlobalAlloc for UclAlloc<A, H> {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { self.inner.alloc(layout) };
        if !p.is_null() {
            sites::made(p, layout.size());
            return p;
        }
        let p = self.after_failure(layout, || unsafe { self.inner.alloc(layout) });
        if !p.is_null() {
            sites::made(p, layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { self.inner.alloc_zeroed(layout) };
        if !p.is_null() {
            sites::made(p, layout.size());
            return p;
        }
        let p = self.after_failure(layout, || unsafe { self.inner.alloc_zeroed(layout) });
        if !p.is_null() {
            sites::made(p, layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        sites::gone(ptr, layout.size());
        unsafe { self.inner.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        sites::gone(ptr, layout.size());
        let p = unsafe { self.inner.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            sites::made(p, new_size);
            return p;
        }
        // (a failed realloc leaves `ptr` as it was, so it can be asked again)
        let wanted = Layout::from_size_align(new_size, layout.align()).unwrap_or(layout);
        let p = self.after_failure(wanted, || unsafe { self.inner.realloc(ptr, layout, new_size) });
        if !p.is_null() {
            sites::made(p, new_size);
        } else {
            sites::made(ptr, layout.size());
        }
        p
    }
}

/// The ballast: (address, bytes) of a committed region, 0 when there is none (any more).
static BALLAST_AT: AtomicUsize = AtomicUsize::new(0);
static BALLAST_LEN: AtomicUsize = AtomicUsize::new(0);
/// Ballast lifecycle state so concurrent OOM callers wait for an in-flight `VirtualFree` of the
/// ballast to actually return memory to the OS before retrying (lock-free, allocation-free).
const BALLAST_NONE: u8 = 0;
const BALLAST_HELD: u8 = 1;
const BALLAST_RELEASING: u8 = 2;
const BALLAST_RELEASED: u8 = 3;
static BALLAST_STATE: AtomicU8 = AtomicU8::new(BALLAST_NONE);
#[cfg(test)]
static TEST_HOLD_BALLAST_FREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TEST_IN_BALLAST_FREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
static TEST_IN_BALLAST_WAIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Allocations that failed and were then got after freeing the ballast, and their sizes.
static RECOVERED: AtomicU64 = AtomicU64::new(0);
static RECOVERED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The process's hook: frees the ballast and reports.
pub struct Ballast;

impl OnFailure for Ballast {
    fn release(&self) -> bool {
        match BALLAST_STATE.compare_exchange(BALLAST_HELD, BALLAST_RELEASING, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                #[cfg(test)]
                if TEST_HOLD_BALLAST_FREE.load(Ordering::Acquire) {
                    TEST_IN_BALLAST_FREE.store(true, Ordering::Release);
                    while TEST_HOLD_BALLAST_FREE.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                }
                let at = BALLAST_AT.swap(0, Ordering::AcqRel);
                let freed = at != 0
                    && unsafe {
                        windows_sys::Win32::System::Memory::VirtualFree(
                            at as *mut _,
                            0,
                            windows_sys::Win32::System::Memory::MEM_RELEASE,
                        ) != 0
                    };
                BALLAST_STATE.store(BALLAST_RELEASED, Ordering::Release);
                freed
            }
            Err(BALLAST_RELEASING) => {
                // Another thread won the release and is inside `VirtualFree`; spin briefly (no
                // lock, no allocation, bounded) until its `VirtualFree` returns memory to the OS.
                #[cfg(test)]
                TEST_IN_BALLAST_WAIT.store(true, Ordering::Release);
                let t0 = std::time::Instant::now();
                let limit = std::time::Duration::from_secs(2);
                while BALLAST_STATE.load(Ordering::Acquire) == BALLAST_RELEASING && t0.elapsed() < limit {
                    std::thread::yield_now();
                }
                BALLAST_STATE.load(Ordering::Acquire) == BALLAST_RELEASED
            }
            Err(_) => false,
        }
    }

    fn failed(&self, layout: Layout, freed: bool, ok: bool) {
        if ok {
            if freed {
                // (the governor's thread logs it: logging allocates)
                RECOVERED.fetch_add(1, Ordering::Relaxed);
                RECOVERED_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
            }
            return;
        }
        let mut frames = [std::ptr::null_mut(); 12];
        let n = unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut())
        } as usize;
        let mut line = StackText::<1024>::new();
        report(&mut line, layout, freed, BALLAST_LEN.load(Ordering::Relaxed), &frames[..n], module_of);
        write_stderr(line.as_bytes());
    }
}

/// Commit `bytes` now, touch them, and keep them to give back at the first failed allocation.
/// Once: a second call does nothing.
pub fn set_ballast(bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::*;
    if BALLAST_LEN.load(Ordering::Relaxed) != 0 {
        return false;
    }
    let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if at == 0 {
        return false;
    }
    // (memory that is only committed may not be there yet: touch every page)
    for off in (0..bytes).step_by(4096) {
        unsafe { std::ptr::write_volatile((at + off) as *mut u8, 1) };
    }
    BALLAST_LEN.store(bytes, Ordering::Relaxed);
    BALLAST_AT.store(at, Ordering::Release);
    BALLAST_STATE.store(BALLAST_HELD, Ordering::Release);
    true
}

/// Free the ballast now for memory UCL needs that is not on its heap (a lazy page's commit):
/// returns `true` when the ballast was freed by this call or by a concurrent release whose
/// `VirtualFree` just finished; `false` when no ballast was held or it was already released.
pub fn release_ballast() -> bool {
    Ballast.release()
}

/// `bytes` were got after freeing the ballast by `release_ballast`.
pub fn note_recovered(bytes: usize) {
    RECOVERED.fetch_add(1, Ordering::Relaxed);
    RECOVERED_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Write a line to stderr from a buffer on the stack (up to 1 KiB): for when the heap may be out
/// of memory.
pub fn say(args: std::fmt::Arguments<'_>) {
    let mut line = StackText::<1024>::new();
    let _ = std::fmt::Write::write_fmt(&mut line, args);
    write_stderr(line.as_bytes());
}

/// (allocations got after freeing the ballast, their bytes) so far.
pub fn recovered() -> (u64, u64) {
    (RECOVERED.load(Ordering::Relaxed), RECOVERED_BYTES.load(Ordering::Relaxed))
}

/// One atomic snapshot for a failed lazy commit, outside its page lock.
pub(crate) fn ballast_phase() -> &'static str {
    match BALLAST_STATE.load(Ordering::Acquire) {
        BALLAST_NONE => "none",
        BALLAST_HELD => "held",
        BALLAST_RELEASING => "releasing",
        BALLAST_RELEASED => "released",
        _ => "unknown",
    }
}

/// Whether the ballast is still held.
pub fn ballast_held() -> bool {
    BALLAST_STATE.load(Ordering::Acquire) == BALLAST_HELD
}

/// `(base, size)` of the ballast allocation while it is still held (`None` once released or unset).
pub(crate) fn ballast_range() -> Option<(usize, usize)> {
    if BALLAST_STATE.load(Ordering::Acquire) != BALLAST_HELD {
        return None;
    }
    let at = BALLAST_AT.load(Ordering::Acquire);
    let len = BALLAST_LEN.load(Ordering::Relaxed);
    (at != 0 && len > 0).then_some((at, len))
}

/// Whether a configured ballast has finished being released in this process (used so callers
/// outside `LAZY` retry once if another thread just released the ballast moments earlier).
pub fn ballast_was_released() -> bool {
    BALLAST_STATE.load(Ordering::Acquire) == BALLAST_RELEASED
}

/// The line said when an allocation fails for good: its size and the return addresses, as
/// module+offset when `module_of` knows the module (its base and file name).
fn report<W: std::fmt::Write>(
    w: &mut W,
    layout: Layout,
    retried: bool,
    ballast: usize,
    frames: &[*mut std::ffi::c_void],
    module_of: impl Fn(usize, &mut dyn FnMut(usize, &[u16])) -> bool,
) {
    let _ = write!(w, "ucl: memory: allocating {} bytes (align {}) failed", layout.size(), layout.align());
    let _ = if retried {
        write!(w, " again after freeing the {} MiB ballast", ballast >> 20)
    } else if ballast != 0 {
        write!(w, " and the {} MiB ballast is already spent", ballast >> 20)
    } else {
        write!(w, " (no ballast)")
    };
    let _ = write!(w, "; called from");
    for &f in frames {
        let addr = f as usize;
        let mut named = false;
        module_of(addr, &mut |base, path| {
            let name = path.rsplit(|&c| c == b'\\' as u16 || c == b'/' as u16).next().unwrap_or(path);
            let _ = w.write_char(' ');
            for c in char::decode_utf16(name.iter().copied()) {
                let _ = w.write_char(c.unwrap_or('?'));
            }
            let _ = write!(w, "+{:#x}", addr - base);
            named = true;
        });
        if !named {
            let _ = write!(w, " {addr:#x}");
        }
    }
    let _ = w.write_char('\n');
}

/// The module holding `addr`: calls `f` with its base and file name.
fn module_of(addr: usize, f: &mut dyn FnMut(usize, &[u16])) -> bool {
    use windows_sys::Win32::System::LibraryLoader::*;
    let mut h = std::ptr::null_mut();
    let found = unsafe {
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, addr as *const u16, &mut h)
    };
    if found == 0 || h.is_null() {
        return false;
    }
    let mut path = [0u16; 260];
    let len = unsafe { GetModuleFileNameW(h, path.as_mut_ptr(), path.len() as u32) } as usize;
    f(h as usize, &path[..len.min(path.len())]);
    true
}

fn write_stderr(bytes: &[u8]) {
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
    unsafe {
        let h = GetStdHandle(STD_ERROR_HANDLE);
        let mut done = 0u32;
        windows_sys::Win32::Storage::FileSystem::WriteFile(h, bytes.as_ptr(), bytes.len() as u32, &mut done, std::ptr::null_mut());
    }
}

/// Text in a fixed buffer; what does not fit is cut off.
struct StackText<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackText<N> {
    fn new() -> Self {
        StackText { buf: [0; N], len: 0 }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl<const N: usize> std::fmt::Write for StackText<N> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let room = N - self.len;
        // (cut at a character boundary)
        let mut take = s.len().min(room);
        while !s.is_char_boundary(take) {
            take -= 1;
        }
        self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
        self.len += take;
        Ok(())
    }
}

/// UCL's allocator.
pub type Global = UclAlloc<System, Ballast>;
pub const GLOBAL: Global = UclAlloc { inner: System, hook: Ballast };

#[cfg(test)]
mod tests;

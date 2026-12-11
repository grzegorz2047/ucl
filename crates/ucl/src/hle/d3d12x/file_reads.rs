//! What file reads put into the title's graphics memory.
//!
//! An unbuffered read arrives by DMA: the CPU writes nothing, and the write watch reports at most
//! that the pages were locked for it – before the bytes are there. A look that takes that report in
//! between leaves the bytes out for good. So the range of a read into graphics memory is a write
//! UCL knows of (`title_textures::note_known_write`) once it is finished: at once when ReadFile says
//! so, else at the first look that finds its OVERLAPPED done.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const ERROR_IO_PENDING: u32 = 997;
const STATUS_PENDING: u64 = 0x103;
/// a read that looks unfinished for longer is taken to be done (its OVERLAPPED may be another's)
const GIVE_UP: Duration = Duration::from_secs(10);

struct Pending {
    overlapped: usize,
    at: usize,
    len: usize,
    since: Instant,
}

static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);

/// ReadFile of `len` bytes to `at` returned `ok` (with `got`, and `error` when it did not).
pub unsafe fn returned(ok: bool, error: u32, at: *mut c_void, len: u32, got: *const u32, overlapped: *const c_void) {
    if at.is_null() || len == 0 {
        return;
    }
    let (a, n) = (at as usize, len as usize);
    let graphics = crate::gpu::uma::get().is_some_and(|u| u.contains(a)) || crate::hle::kernelx::in_graphics_reservation(a);
    if !graphics {
        return;
    }
    if ok {
        let got = if got.is_null() { n } else { (got.read_unaligned() as usize).min(n) };
        super::title_textures::note_known_write(a, got);
    } else if error == ERROR_IO_PENDING && !overlapped.is_null() {
        PENDING.lock().unwrap().push(Pending { overlapped: overlapped as usize, at: a, len: n, since: Instant::now() });
        ANY.store(true, Ordering::Release);
    }
}

/// The reads that finished since the last look are known writes.
pub unsafe fn take_finished() {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let mut g = PENDING.lock().unwrap();
    g.retain(|p| {
        let pending = crate::gpu::shader::readable(p.overlapped, 8) && (p.overlapped as *const u64).read_volatile() == STATUS_PENDING;
        if pending && p.since.elapsed() < GIVE_UP {
            return true;
        }
        super::title_textures::note_known_write(p.at, p.len);
        false
    });
    ANY.store(!g.is_empty(), Ordering::Release);
}

#[cfg(test)]
mod tests;

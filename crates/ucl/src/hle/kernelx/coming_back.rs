//! A page on its way back to an address the title still has it at (`page_map::bring_back`).
//!
//! The title's threads use that address meanwhile: on the console the page is there all the time.
//! Two moments were open to them. Before the address had memory again a second thread's use was a
//! fault nobody took, as the address was no longer named as given up: `wait` lets it wait for the
//! call. After that the address read as zeros, and took stores the copy then wrote over, until
//! the bytes had come: with `UCL_BRING_BACK_CLOSED=1` it has memory that nobody may touch, is
//! opened for the copy a piece at a time and lets the title read what has come; stores wait.
//!
//! One page at a time comes back, by who holds `AWAY`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use windows_sys::Win32::System::Memory as mem;

use super::PHYS_PAGE;

/// The page's address (0: none is coming back)
static AT: AtomicUsize = AtomicUsize::new(0);
/// It has memory that is not open to the title yet
static CLOSED: AtomicBool = AtomicBool::new(false);
/// Uses by the title that waited, and UCL's own that opened the page before its bytes had come
static WAITED: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);

/// The console's CPU page: a smaller piece has no protection of its own there.
const PIECE: usize = 16 * 1024;

fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = ENABLED_FOR_TEST.with(|c| c.get()) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("UCL_BRING_BACK_CLOSED").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    pub(super) static ENABLED_FOR_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The page comes back to `at` until this is dropped, which must be before `AWAY` is let go.
#[must_use]
pub(super) struct ComingBack(());

impl ComingBack {
    pub(super) fn to(at: usize) -> ComingBack {
        AT.store(at, Ordering::SeqCst);
        ComingBack(())
    }
}

impl Drop for ComingBack {
    fn drop(&mut self) {
        unsafe { arrived(AT.load(Ordering::SeqCst)) };
        AT.store(0, Ordering::SeqCst);
    }
}

/// The protection `[start, start + len)` is to be committed with now.
pub(super) fn commit_protection(start: usize, len: usize) -> u32 {
    if start != 0 && len == PHYS_PAGE && AT.load(Ordering::SeqCst) == start && enabled() {
        // (before the memory is there: a use of it finds the page closed, not lost)
        CLOSED.store(true, Ordering::SeqCst);
        mem::PAGE_NOACCESS
    } else {
        mem::PAGE_READWRITE
    }
}

/// There was no memory for it. The error stays for who asks `GetLastError`.
pub(super) fn commit_failed(protection: u32) {
    if protection == mem::PAGE_NOACCESS {
        CLOSED.store(false, Ordering::SeqCst);
    }
}

unsafe fn protect(at: usize, len: usize, protection: u32) -> bool {
    let mut was = 0;
    mem::VirtualProtect(at as *const c_void, len, protection, &mut was) != 0
}

/// The page's bytes from `from` to `to`; the title can read each piece of a closed page once it
/// has come.
pub(super) unsafe fn copy(from: usize, to: usize) {
    let mut done = 0;
    while done < PHYS_PAGE {
        // (asked for every piece: UCL's own use may have opened the page meanwhile)
        let closed = AT.load(Ordering::SeqCst) == to && CLOSED.load(Ordering::SeqCst);
        let n = if closed { PIECE } else { PHYS_PAGE - done };
        if closed {
            protect(to + done, n, mem::PAGE_READWRITE);
        }
        std::ptr::copy_nonoverlapping((from + done) as *const u8, (to + done) as *mut u8, n);
        if closed && CLOSED.load(Ordering::SeqCst) {
            protect(to + done, n, mem::PAGE_READONLY);
            if !CLOSED.load(Ordering::SeqCst) {
                protect(to + done, n, mem::PAGE_READWRITE);
            }
        }
        done += n;
    }
}

/// All bytes of the page at `at` are there: the title may store to it.
pub(super) unsafe fn arrived(at: usize) {
    if at != 0 && AT.load(Ordering::SeqCst) == at && CLOSED.swap(false, Ordering::SeqCst) {
        protect(at, PHYS_PAGE, mem::PAGE_READWRITE);
    }
}

/// The title used an address in `[p, p + n)`: if the page is on its way there, true once it is
/// there. Asks `AWAY`, so never with one of its inner locks held.
pub(super) fn wait(p: usize, n: usize) -> bool {
    let at = AT.load(Ordering::SeqCst);
    if at == 0 || at >= p.saturating_add(n.max(1)) || p >= at + PHYS_PAGE {
        return false;
    }
    drop(super::AWAY.lock().unwrap_or_else(|e| e.into_inner()));
    let k = WAITED.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() {
        crate::xlog_info!("kernelx: the title used an address while its page was coming back there ({p:#x}), and waited; {k} so far");
    }
    true
}

/// UCL's own code faulted at `at`, perhaps with a lock held the move needs: it cannot wait. The
/// page is open from here on, as it was without `UCL_BRING_BACK_CLOSED`. Another thread may have
/// said so and not have changed the protection yet, or `copy` may just close a piece again: the
/// page is opened every time. False: it has no memory yet, or is not coming back.
pub(super) unsafe fn open_for_own(at: usize) -> bool {
    let page = at & !(PHYS_PAGE - 1);
    if page == 0 || AT.load(Ordering::SeqCst) != page {
        return false;
    }
    let first = CLOSED.swap(false, Ordering::SeqCst);
    if !protect(page, PHYS_PAGE, mem::PAGE_READWRITE) {
        return false;
    }
    if !first {
        return true;
    }
    let k = OPENED.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() {
        crate::xlog_warn!("kernelx: UCL's own code used a page before its bytes had come back ({at:#x}); {k} so far");
    }
    true
}

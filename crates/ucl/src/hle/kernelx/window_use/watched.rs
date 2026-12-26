//! Wine on the PS5: the stores of the CPU in the coherent window stay in the write watch once the GPU
//! has the window.
//!
//! The driver's import gives the memory rights for the CPU and the GPU behind Wine's back. Wine
//! remembers the pages as closed for stores and skips closing them again as if nothing changed, so
//! after the import no store there was noted any more: the title's writes under placed textures, too.
//! Wine is told of the import here (`Ps5GpuToo`), and the log says whether a store is noted before
//! and after. `UCL_WINDOW_WATCH=0`: Wine is not told, as before.

use super::{PAGE, PIECE};
use std::ffi::c_void;
use windows_sys::Win32::System::Memory::GetWriteWatch;

/// Whether a store at `at` is in the write watch after a look took all from it. None: cannot be told.
/// The page is the caller's own.
unsafe fn noted(at: usize) -> Option<bool> {
    const RESET: u32 = 1;
    let look = || {
        let (mut pages, mut n, mut grain) = ([std::ptr::null_mut::<c_void>(); 16], 16usize, 0u32);
        let rc = GetWriteWatch(RESET, at as *const c_void, PAGE, pages.as_mut_ptr(), &mut n, &mut grain);
        (rc == 0).then_some(n)
    };
    look()?;
    // twice: the first store may be the one that a fresh page is noted for anyway
    let mut all = true;
    for value in 1..3u64 {
        ((at + 0x5008) as *mut u64).write_volatile(value);
        all &= look()? > 0;
    }
    ((at + 0x5008) as *mut u64).write_volatile(0);
    Some(all)
}

fn check(base: usize, size: usize) -> Option<bool> {
    let u = crate::gpu::uma::get()?;
    let at = u.alloc(PAGE, PAGE)? as usize;
    let out = (at >= base && at + PAGE <= base + size).then(|| unsafe { noted(at) }).flatten();
    u.free(at);
    out
}

/// The GPU has the window `[base, base + size)` now.
pub(crate) fn imported(base: usize, size: usize) {
    let words = |o: Option<bool>| match o {
        Some(true) => "is noted",
        Some(false) => "is NOT NOTED",
        None => "could not be checked",
    };
    let before = check(base, size);
    if std::env::var("UCL_WINDOW_WATCH").is_ok_and(|v| v.trim() == "0") {
        crate::xlog_info!("write watch of the coherent window at {base:#x}: a store {} (Wine is not told of the import)", words(before));
        return;
    }
    let from = base.next_multiple_of(PIECE);
    let told = super::idle::ask_wine(0x5057_0013, from, (base + size) / PIECE * PIECE - from);
    let after = check(base, size);
    let line = format!("write watch of the coherent window at {base:#x}: a store {} after the import, and {} once Wine knows of it (answer {told})", words(before), words(after));
    if after == Some(false) {
        crate::xlog_error!("{line}");
    } else {
        crate::xlog_info!("{line}");
    }
}

#[cfg(all(test, feature = "t-core-host"))]
#[test]
fn a_store_in_the_window_is_noted() {
    let Some(u) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
    let Some(k) = u.committed_window() else { return crate::gpu::recomp::runner::skip_test("no coherent window") };
    let (base, size) = u.window(k);
    assert_ne!(check(base, size), Some(false));
    // (Windows does not know the request: nothing changes)
    imported(base, size);
    assert_ne!(check(base, size), Some(false));
}

//! Inline hooks on real Windows functions (via `retour`), used where calls into Windows
//! do not go through the game's import table: file APIs called by the CRT, exception
//! machinery, etc.

use std::sync::atomic::{AtomicUsize, Ordering};

use retour::RawDetour;

use crate::util::wide;

/// Detour `module!func` to `detour`; the trampoline (call-original) address is stored
/// in `orig`. The detour object is leaked on purpose – hooks live for the process.
pub unsafe fn hook(module: &str, func: &str, detour: usize, orig: &AtomicUsize) -> Result<(), String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
    let mut h = GetModuleHandleW(wide(module).as_ptr());
    if h.is_null() {
        h = LoadLibraryW(wide(module).as_ptr());
    }
    if h.is_null() {
        return Err(format!("hook {module}!{func}: module not found"));
    }
    let cname = std::ffi::CString::new(func).unwrap();
    let target = GetProcAddress(h, cname.as_ptr() as *const u8).ok_or_else(|| format!("hook: {module}!{func} not found"))?;
    if crate::util::under_wine() {
        static POOL: std::sync::Once = std::sync::Once::new();
        POOL.call_once(|| {
            if pool_below(target as usize).is_none() {
                crate::xlog_debug!("hook {module}!{func}: no place for the code of hooks found below the module");
            }
        });
    }
    let d = RawDetour::new(target as *const (), detour as *const ()).map_err(|e| format!("hook {module}!{func}: {e}"))?;
    orig.store(d.trampoline() as *const () as usize, Ordering::Release);
    d.enable().map_err(|e| format!("hook {module}!{func}: {e}"))?;
    Box::leak(Box::new(d));
    crate::xlog_debug!("hook {module}!{func} active");
    Ok(())
}

/// Make `retour`'s memory for trampolines in the first 64 KiB hole below the module of `target`.
/// None: no hole within 1 GiB, or the detour was refused (nothing is lost: a hook then finds its
/// memory as before).
///
/// `retour` puts a hook's code within 2 GiB of the function. Without memory there yet it tries
/// every free page above the function first, one `VirtualAlloc` for each 4 KiB, and only then goes
/// down. Wine on the PS5 has its DLLs at the top of the range the kernel lets it use, so all of
/// the 521,297 tries above them fail: 3.3 s at the start of every title. A detour of a function
/// of our own below the DLLs, with the block above it free, finds its memory at the first try,
/// and the hooks of the system DLLs share that memory afterwards.
unsafe fn pool_below(target: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE,
    };
    const BLOCK: usize = 0x1_0000;
    /// xor rax, rax; xor rax, rax; ret: never run, long enough for a detour's jump
    const CODE: [u8; 7] = [0x48, 0x31, 0xC0, 0x48, 0x31, 0xC0, 0xC3];
    let query = |at: usize| {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        (VirtualQuery(at as *const _, &mut m, std::mem::size_of_val(&m)) != 0).then_some(m)
    };
    let mut at = (query(target)?.AllocationBase as usize & !(BLOCK - 1)).checked_sub(2 * BLOCK)?;
    while target - at < 0x4000_0000 {
        let m = query(at)?;
        if m.State != MEM_FREE {
            // (what is mapped here: go on below all of it)
            at = (m.AllocationBase as usize & !(BLOCK - 1)).checked_sub(2 * BLOCK)?;
            continue;
        }
        // (a free region is told from the address asked for upwards)
        if m.RegionSize >= 2 * BLOCK {
            let code = VirtualAlloc(at as *const _, BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize;
            if code != 0 {
                std::ptr::copy_nonoverlapping(CODE.as_ptr(), code as *mut u8, CODE.len());
                return match RawDetour::new(code as *const (), pool_below as *const ()) {
                    // (leaked: the memory stays as long as a detour uses it)
                    Ok(d) => Some(Box::leak(Box::new(d)).trampoline() as *const () as usize),
                    Err(_) => {
                        VirtualFree(code as *mut _, 0, MEM_RELEASE);
                        None
                    }
                };
            }
        }
        at = at.checked_sub(BLOCK)?;
    }
    None
}

#[cfg(test)]
mod tests;

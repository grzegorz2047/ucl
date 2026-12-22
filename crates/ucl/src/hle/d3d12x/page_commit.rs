//! Placement and registration only ask if one address is committed. A full query
//! in Wine can scan the rest of a multi-GiB view. Always ask again at registration.
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE};

const INFO: u32 = 0x5057_5601;
const MAGIC: u32 = 0x5057_5053;
type Query = unsafe extern "system" fn(isize, *const c_void, u32, *mut c_void, usize, *mut usize) -> i32;

fn resolve() -> Option<Query> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    if !crate::util::under_wine() || std::env::var("UCL_WINE_PAGE_STATE").as_deref() != Ok("1") {
        return None;
    }
    // SAFETY: ntdll stays loaded for the lifetime of this process. Query has the ABI
    // of NtQueryVirtualMemory. Only a valid response enables the private query.
    unsafe {
        let module = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        if module.is_null() { return None; }
        GetProcAddress(module, c"NtQueryVirtualMemory".as_ptr().cast())
            .map(|f| std::mem::transmute::<_, Query>(f))
    }
}

fn one(va: usize, query: Query, unsupported: &AtomicBool) -> Option<bool> {
    if unsupported.load(Ordering::Relaxed) { return None; }
    let mut reply = [0u32; 4];
    let len = std::mem::size_of_val(&reply);
    let mut returned = 0;
    // SAFETY: -1 is the current process. The address identifies the page and is
    // never dereferenced here. Both writable buffers remain valid for the call.
    let status = unsafe { query(-1, va as *const _, INFO, reply.as_mut_ptr().cast(), len, &mut returned) };
    if matches!(status as u32, 0xc0000002 | 0xc0000003) {
        unsupported.store(true, Ordering::Relaxed);
    }
    if status != 0 || returned != len { return None; }
    match reply {
        [MAGIC, 1, 16, MEM_COMMIT] => Some(true),
        [MAGIC, 1, 16, MEM_RESERVE] => Some(false),
        _ => None,
    }
}

fn full(va: usize) -> (bool, bool) {
    // SAFETY: VirtualQuery writes into this local structure or returns zero.
    unsafe {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let ok = VirtualQuery(va as *const _, &mut m, std::mem::size_of_val(&m)) != 0;
        (ok, m.State == MEM_COMMIT)
    }
}

pub(super) fn query(va: usize) -> (bool, bool) {
    static QUERY: OnceLock<Option<Query>> = OnceLock::new();
    static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    static OBSERVED: AtomicBool = AtomicBool::new(false);
    if let Some(q) = *QUERY.get_or_init(resolve) {
        if let Some(committed) = one(va, q, &UNSUPPORTED) {
            if !OBSERVED.load(Ordering::Relaxed) && !OBSERVED.swap(true, Ordering::Relaxed) {
                crate::xlog_info!("D3D12.X: Wine private page state active for texture placement");
            }
            return (true, committed);
        }
    }
    full(va)
}

#[cfg(all(test, feature = "t-d3d12x-misc"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_DECOMMIT, MEM_RELEASE, PAGE_READWRITE};

    unsafe extern "system" fn sample(proc: isize, addr: *const c_void, class: u32, out: *mut c_void, n: usize, size: *mut usize) -> i32 {
        if proc != -1 || class != 0x50575601 || n != 16 || out.is_null() || size.is_null() { return -1; }
        let mut msg = [0x50575053u32, 1, 16, MEM_RESERVE];
        let mut len = n;
        match addr as usize {
            0 => return 0xc0000003u32 as i32,
            1 => msg[0] = 0,
            2 => msg[1] = 2,
            3 => msg[2] = 12,
            4 => msg[3] = 0,
            5 => len = 12,
            6 => return 0xc00000bbu32 as i32,
            7 => msg[3] = MEM_COMMIT,
            8 => (),
            _ => msg[3] = if full(addr as usize).1 { MEM_COMMIT } else { MEM_RESERVE },
        }
        unsafe { out.cast::<[u32; 4]>().write(msg); size.write(len); }
        0
    }

    #[test]
    fn short_corrupt_and_section_replies_fall_back_per_address() {
        let off = AtomicBool::new(false);
        for va in 1..=6 { assert_eq!(one(va, sample, &off), None); }
        assert_eq!(one(7, sample, &off), Some(true));
        assert_eq!(one(8, sample, &off), Some(false));
    }

    #[test]
    fn invalid_class_turns_off_the_extension() {
        let off = AtomicBool::new(false);
        assert_eq!(one(0, sample, &off), None);
        assert_eq!(one(7, sample, &off), None);
    }

    #[test]
    fn both_paths_see_commit_and_decommit_without_a_generation_hint() {
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE, PAGE_READWRITE);
            assert!(!at.is_null());
            let va = at as usize + 11;
            let off = AtomicBool::new(false);
            let check = |expected| {
                assert_eq!(query(va), (true, expected));
                assert_eq!(one(va, sample, &off), Some(expected));
            };
            check(false);
            assert_eq!(VirtualAlloc(at, 65536, MEM_COMMIT, PAGE_READWRITE), at);
            check(true);
            assert_ne!(VirtualFree(at, 65536, MEM_DECOMMIT), 0);
            check(false);
            assert_ne!(VirtualFree(at, 0, MEM_RELEASE), 0);
        }
    }
}

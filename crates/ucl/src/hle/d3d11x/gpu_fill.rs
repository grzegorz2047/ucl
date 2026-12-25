//! FillMemory is a GPU operation. A graphics allocation may be read-only
//! to the guest CPU even though the GPU can clear it.
use super::*;
use windows_sys::Win32::System::Memory::{
    VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_PRIVATE,
    PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
};

pub(super) unsafe fn fill(dst: *mut u32, bytes: usize, value: u32) -> bool {
    let len = bytes & !3;
    if dst.is_null() || !dst.is_aligned() || len == 0 || len > isize::MAX as usize { return false; }
    let mut at = dst as usize;
    let Some(end) = at.checked_add(len) else { return false };
    // Two simultaneous fills must not restore a page while the other is writing it.
    static FILL: Mutex<()> = Mutex::new(());
    let _guard = FILL.lock().unwrap();
    while at < end {
        let p = at as *mut c_void;
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let found = tex_watch::unwatched(at, end - at, || {
            VirtualQuery(p, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        });
        if found == 0
            || info.State != MEM_COMMIT || info.Protect & PAGE_GUARD != 0
        {
            return false;
        }
        let next = end.min((info.BaseAddress as usize).saturating_add(info.RegionSize));
        if next <= at { return false; }
        let n = next - at;
        let mut old = 0;
        if info.Protect == PAGE_READONLY {
            if info.Type != MEM_PRIVATE || !crate::hle::kernelx::in_graphics_reservation(at)
                || !crate::hle::kernelx::in_graphics_reservation(next - 1)
                || VirtualProtect(p, n, PAGE_READWRITE, &mut old) == 0
            {
                return false;
            }
        } else if !matches!(info.Protect & 0xff, PAGE_READWRITE | PAGE_WRITECOPY) {
            return false;
        }
        if value == 0 {
            ptr::write_bytes(p.cast::<u8>(), 0, n);
        } else {
            std::slice::from_raw_parts_mut(p.cast::<u32>(), n / 4).fill(value);
        }
        if old != 0 {
            let mut ignored = 0;
            if VirtualProtect(p, n, old, &mut ignored) == 0 {
                crate::xlog_error!("d3d11x: failed to restore graphics page protection at {p:p}");
                return false;
            }
        }
        at = next;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RESERVE, MEM_RELEASE};

    unsafe fn protection(p: *const c_void) -> u32 {
        let mut info = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
        assert_ne!(VirtualQuery(p, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        info.Protect
    }

    #[test]
    fn gpu_fill_restores_cpu_read_only_and_preserves_neighbors() {
        unsafe {
            use crate::hle::kernelx;
            // Use the GPU-visible write-watched fallback even if another test initialized sparse UMA.
            let p = kernelx::VirtualAlloc(ptr::null(), 65536, MEM_RESERVE | 0x2000_0000, PAGE_READWRITE);
            assert!(kernelx::in_graphics_reservation(p as usize));
            assert!(!p.is_null());
            assert_eq!(kernelx::VirtualAlloc(p, 65536, MEM_COMMIT, PAGE_READONLY), p);
            let dst = p.cast::<u32>();
            assert_eq!(protection(p), PAGE_READONLY);
            ctx_fill_mem_u32(ptr::null_mut(), dst.add(1), 8192, 0x12345678);
            assert_eq!(protection(p), PAGE_READONLY);
            assert_eq!(dst.read(), 0);
            assert_eq!(dst.add(1).read(), 0x12345678);
            assert_eq!(dst.add(2048).read(), 0x12345678);
            assert_eq!(dst.add(2049).read(), 0);
            assert!(fill(dst, 65536, 0));
            assert_eq!(dst.add(2048).read(), 0);
            assert_eq!(protection(p), PAGE_READONLY);
            assert_ne!(kernelx::VirtualFree(p, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn cpu_only_read_only_pages_are_never_made_writable() {
        unsafe {
            let p = VirtualAlloc(ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
            assert!(!p.is_null());
            assert!(!fill(p.cast(), 65536, 1));
            assert_eq!(p.cast::<u32>().read(), 0);
            assert_eq!(protection(p), PAGE_READONLY);
            assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
        }
    }
}

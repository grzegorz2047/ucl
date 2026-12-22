//! ERA ESRAM backed by ordinary committed pages in the caller's reservation.
//! The page list describes console physical placement. Separate virtual pages
//! retain independent backing even when the caller repeats an index.
use super::*;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE,
    PAGE_READWRITE,
};

const SMALL: usize = 64 * 1024;
const LARGE: usize = 4 * 1024 * 1024;

fn page_size(flags: u32) -> usize {
    if flags & 3 == 2 { LARGE } else { SMALL }
}

fn repeated_index(pages: &[u32]) -> bool {
    let mut seen = std::collections::HashSet::new();
    pages.iter().any(|&page| !seen.insert(page))
}

pub(super) unsafe fn map(flags: u32, va: *mut c_void, count: u32, pages: *const u32) -> HRESULT {
    // Removing a console mapping must not decommit storage owned by the caller.
    if count == 0 || pages.is_null() { return S_OK; }
    let count = count as usize;
    let Some(bytes) = count.checked_mul(page_size(flags)) else { return E_INVALIDARG };
    let Some(list_bytes) = count.checked_mul(size_of::<u32>()) else { return E_INVALIDARG };
    let mut at = va as usize;
    let Some(end) = at.checked_add(bytes) else { return E_INVALIDARG };
    if va.is_null() || !at.is_multiple_of(SMALL)
        || !pages.is_aligned() || readable_cpu_bytes(pages.cast()) < list_bytes
    {
        return E_INVALIDARG;
    }

    // A remap can straddle live pages. Validate the entire allocation range
    // before committing any holes so an invalid tail leaves the prefix intact.
    let mut allocation = ptr::null_mut::<c_void>();
    let mut reserved = Vec::new();
    while at < end {
        let p = at as *mut c_void;
        let mut region = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
        if VirtualQuery(p, &mut region, size_of::<MEMORY_BASIC_INFORMATION>()) == 0
            || region.Type != MEM_PRIVATE || region.AllocationBase.is_null()
            || (!allocation.is_null() && region.AllocationBase != allocation)
        {
            return E_INVALIDARG;
        }
        allocation = region.AllocationBase;
        let base = region.BaseAddress as usize;
        let Some(limit) = base.checked_add(region.RegionSize) else { return E_INVALIDARG };
        let next = limit.min(end);
        if base > at || next <= at { return E_INVALIDARG; }
        match region.State {
            MEM_RESERVE => reserved.push((p, next - at)),
            MEM_COMMIT if region.Protect == PAGE_READWRITE => {}
            MEM_COMMIT => return E_ACCESSDENIED,
            _ => return E_INVALIDARG,
        }
        at = next;
    }

    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.load(Ordering::Relaxed) && repeated_index(std::slice::from_raw_parts(pages, count))
        && !WARNED.swap(true, Ordering::Relaxed)
    {
        crate::xlog_warn!("d3d11x: D3DMapEsramMemory repeated page index at {va:p}, ESRAM aliasing is unsupported");
    }
    for (p, len) in reserved {
        if VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE) != p {
            return E_OUTOFMEMORY;
        }
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READONLY};

    struct Reservation(*mut c_void);

    impl Reservation {
        unsafe fn new(len: usize) -> Self {
            let va = kernelx::VirtualAlloc(ptr::null(), len, MEM_RESERVE | 0x2000_0000, PAGE_READWRITE);
            assert!(!va.is_null() && kernelx::in_graphics_reservation(va as usize));
            Self(va)
        }
    }

    impl Drop for Reservation {
        fn drop(&mut self) {
            unsafe { kernelx::VirtualFree(self.0, 0, MEM_RELEASE); }
        }
    }

    unsafe fn query(va: *const c_void) -> MEMORY_BASIC_INFORMATION {
        let mut info = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
        assert_ne!(VirtualQuery(va, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        info
    }

    #[test]
    fn commits_only_the_prefix_before_a_gpu_fill_across_a_read_only_tail() {
        unsafe {
            for (first, count) in [(0, 160u32), (480, 32)] {
                let pages: Vec<_> = (first..first + count).collect();
                let prefix = count as usize * SMALL;
                let allocation = Reservation::new(prefix + SMALL);
                let va = allocation.0;
                let tail = va.add(prefix);
                assert_eq!(D3DMapEsramMemory(1, va, count, pages.as_ptr()), S_OK);
                assert_eq!(query(va).RegionSize, prefix);
                assert_eq!(query(va).Protect, PAGE_READWRITE);
                assert_eq!(query(tail).State, MEM_RESERVE);
                assert_eq!(kernelx::VirtualAlloc(tail, SMALL, MEM_COMMIT, PAGE_READONLY), tail);
                assert!(gpu_fill::fill(va.cast(), prefix + SMALL, 0x1234_5678));
                for at in [0, prefix - 4, prefix, prefix + SMALL - 4] {
                    assert_eq!(va.add(at).cast::<u32>().read(), 0x1234_5678);
                }
                assert_eq!(query(tail).Protect, PAGE_READONLY);
            }
        }
    }

    #[test]
    fn page_flags_choose_the_commit_size_and_prefer_small_pages() {
        assert_eq!(page_size(0), SMALL);
        assert_eq!(page_size(1), SMALL);
        assert_eq!(page_size(2), LARGE);
        assert_eq!(page_size(3), SMALL);
        unsafe {
            let allocation = Reservation::new(LARGE + SMALL);
            assert_eq!(D3DMapEsramMemory(2, allocation.0, 1, &0), S_OK);
            assert_eq!(query(allocation.0).RegionSize, LARGE);
            assert_eq!(query(allocation.0.add(LARGE)).State, MEM_RESERVE);
        }
    }

    #[test]
    fn invalid_ranges_and_lists_preserve_the_reservation_and_live_protection() {
        unsafe {
            let allocation = Reservation::new(2 * SMALL);
            let va = allocation.0;
            let pages = [0, 1, 2];
            let list = pages.as_ptr();
            assert_eq!(map(1, ptr::null_mut(), 1, list), E_INVALIDARG);
            assert_eq!(map(1, va.add(1), 1, list), E_INVALIDARG);
            assert_eq!(map(1, va, 3, list), E_INVALIDARG);
            assert_eq!(map(1, va, 1, ptr::dangling()), E_INVALIDARG);
            assert_eq!(map(1, va, u32::MAX, list), E_INVALIDARG);
            assert_eq!(query(va).State, MEM_RESERVE);
            let tail = va.add(SMALL);
            assert_eq!(kernelx::VirtualAlloc(tail, SMALL, MEM_COMMIT, PAGE_READONLY), tail);
            assert_eq!(map(1, va, 2, list), E_ACCESSDENIED);
            assert_eq!(map(1, tail, 1, list), E_ACCESSDENIED);
            assert_eq!(query(va).State, MEM_RESERVE);
            assert_eq!(query(tail).Protect, PAGE_READONLY);
        }
    }

    #[test]
    fn overlapping_ring_remaps_keep_the_committed_prefix() {
        unsafe {
            let allocation = Reservation::new(4 * SMALL);
            let va = allocation.0;
            assert_eq!(map(1, va, 2, [478, 479].as_ptr()), S_OK);
            let next = va.add(SMALL);
            next.cast::<u32>().write(77);
            assert_eq!(map(1, next, 2, [479, 160].as_ptr()), S_OK);
            assert_eq!(next.cast::<u32>().read(), 77);
            assert_eq!(query(next.add(SMALL)).Protect, PAGE_READWRITE);
            assert_eq!(query(next.add(2 * SMALL)).State, MEM_RESERVE);
        }
    }

    #[test]
    fn mixed_remap_fills_only_the_requested_holes_and_preserves_live_bytes() {
        unsafe {
            let allocation = Reservation::new(5 * SMALL);
            let start = allocation.0.add(SMALL);
            // A host page boundary can split a single ESRAM page.
            let live = start.add(SMALL + 4096);
            assert_eq!(VirtualAlloc(live, 4096, MEM_COMMIT, PAGE_READWRITE), live);
            live.cast::<u32>().write(0x1234_5678);
            let pages = [7, 8, 9];
            assert_eq!(map(1, start, 3, pages.as_ptr()), S_OK);
            assert_eq!(query(allocation.0).State, MEM_RESERVE);
            assert_eq!(query(start.add(3 * SMALL)).State, MEM_RESERVE);
            for at in [0, SMALL, SMALL + 8192, 3 * SMALL - 4] {
                let p = start.add(at).cast::<u32>();
                assert_eq!(query(p.cast()).Protect, PAGE_READWRITE);
                assert_eq!(p.read(), 0);
            }
            assert_eq!(live.cast::<u32>().read(), 0x1234_5678);
        }
    }

    #[test]
    fn protected_tail_rejects_a_mixed_remap_before_committing_any_holes() {
        unsafe {
            let allocation = Reservation::new(4 * SMALL);
            let va = allocation.0;
            let live = va.add(SMALL);
            let tail = va.add(3 * SMALL);
            assert_eq!(VirtualAlloc(live, SMALL, MEM_COMMIT, PAGE_READWRITE), live);
            assert_eq!(VirtualAlloc(tail, SMALL, MEM_COMMIT, PAGE_READONLY), tail);
            live.cast::<u32>().write(42);
            assert_eq!(map(1, va, 4, [1, 2, 3, 4].as_ptr()), E_ACCESSDENIED);
            assert_eq!(query(va).State, MEM_RESERVE);
            assert_eq!(query(va.add(2 * SMALL)).State, MEM_RESERVE);
            assert_eq!(query(tail).Protect, PAGE_READONLY);
            assert_eq!(live.cast::<u32>().read(), 42);
        }
    }

    #[test]
    fn repeated_indices_do_not_alias_and_unmap_preserves_live_pages() {
        unsafe {
            let allocation = Reservation::new(2 * SMALL);
            let va = allocation.0;
            let pages = [7, 7];
            assert!(!repeated_index(&[7, 8]));
            assert!(repeated_index(&pages));
            assert_eq!(map(1, va, 2, pages.as_ptr()), S_OK);
            va.cast::<u32>().write(123);
            assert_eq!(va.add(SMALL).cast::<u32>().read(), 0);
            assert_eq!(map(1, va, 2, pages.as_ptr()), S_OK);
            assert_eq!(map(1, va, 2, ptr::null()), S_OK);
            assert_eq!(map(1, va, 0, pages.as_ptr()), S_OK);
            assert_eq!(query(va).State, MEM_COMMIT);
            assert_eq!(va.cast::<u32>().read(), 123);
        }
    }
}

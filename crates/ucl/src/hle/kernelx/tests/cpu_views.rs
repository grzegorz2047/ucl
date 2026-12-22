use super::*;

/// The title's decommit and release of its CPU view are told to sparse while the pages are
/// still committed (a submit's scan reads the pages tiles of the GPU view show, and faulted
/// on one decommitted under it), the release as the whole view; memory of no pair is not
/// told. The release ends the pair, and sparse forgets the tiles over either view (their
/// addresses may be handed out again).
#[test]
fn a_decommit_or_release_of_a_cpu_view_is_told_to_sparse_first() {
    const SIZE: usize = 61 * PHYS_PAGE;
    let g = 0x7230_0000_0000usize;
    unsafe {
        let c = cpu_view(SIZE, g);
        let other = reserve_watched(SIZE, 0x2000, mem::PAGE_READWRITE) as usize;
        for at in [c, c + 3 * PHYS_PAGE, other + PHYS_PAGE] {
            assert_eq!(VirtualAlloc(at as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, at);
        }
        SOURCES_GOING.with(|s| s.borrow_mut().clear());
        FORGOTTEN.with(|f| f.borrow_mut().clear());
        assert_eq!(VirtualFree((c + 3 * PHYS_PAGE + 0x4000) as *mut c_void, 0x2000, mem::MEM_DECOMMIT), 1);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(c + 3 * PHYS_PAGE + 0x4000, 0x2000, true)], "told while it was still committed");
        assert!(!committed_page(c + 3 * PHYS_PAGE + 0x4000) && committed_page(c + 3 * PHYS_PAGE));
        // through VirtualFreeEx too
        assert_eq!(VirtualFreeEx(thr::GetCurrentProcess(), (c + 3 * PHYS_PAGE) as *mut c_void, 0x1000, mem::MEM_DECOMMIT), 1);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(c + 3 * PHYS_PAGE, 0x1000, true)]);
        assert_eq!(VirtualFree((other + PHYS_PAGE) as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty(), "memory of no pair");
        // a release that names no reservation's start does nothing
        assert_eq!(VirtualFree(c as *mut c_void, PHYS_PAGE, mem::MEM_RELEASE), 0);
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty());
        // size 0 past the first 4 KiB fails with ERROR_INVALID_ADDRESS (487) without touching state
        assert_eq!(VirtualFree((c + 0x1000) as *mut c_void, 0, mem::MEM_DECOMMIT), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_ADDRESS);
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty());
        assert!(committed_page(c));
        // size 0 inside the first 4 KiB (`base + 8`) acts on the whole reservation
        assert_eq!(VirtualFree((c + 8) as *mut c_void, 0, mem::MEM_DECOMMIT), 1);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(c, SIZE, true)], "whole view decommit via base + 8");
        assert!(!committed_page(c));
        assert_eq!(VirtualAlloc(c as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, c);
        let gen_before = GRAPHICS_RESERVATIONS_GEN.load(std::sync::atomic::Ordering::Acquire);
        assert_eq!(VirtualFree((c + 8) as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(c, SIZE, true)], "the whole view, before Windows releases it");
        assert_eq!(FORGOTTEN.with(|f| f.take()), vec![(g, SIZE), (c, SIZE)]);
        assert_eq!(mirrors::source(g), None);
        assert!(
            GRAPHICS_RESERVATIONS_GEN.load(std::sync::atomic::Ordering::Acquire) > gen_before,
            "release via base + 8 did not advance GRAPHICS_RESERVATIONS_GEN"
        );
        assert!(
            !matches!(TITLE_REGIONS.lock().unwrap().get(&c), Some(r) if r.size == SIZE),
            "release via base + 8 left TITLE_REGIONS entry"
        );
        assert_ne!(
            GRAPHICS_RESERVATIONS.lock().unwrap().get(&c),
            Some(&SIZE),
            "release via base + 8 left GRAPHICS_RESERVATIONS entry"
        );
        assert_eq!(VirtualFree(other as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty() && FORGOTTEN.with(|f| f.take()).is_empty());
    }
}

/// A physical page mapped never used into the CPU view of a pair is left lazy; the title's
/// first write commits it – the tiles of the GPU view may have been asked for before, with a
/// hole there – and the look finds the page written, which is how sparse clears the hole and
/// sends the page. Moved to another address, or unmapped, the page is told to sparse while it
/// is still committed (`release_at`).
#[test]
fn a_lazy_page_of_a_cpu_view_is_found_written_and_told_to_sparse_when_it_goes() {
    const SIZE: usize = 59 * PHYS_PAGE;
    let g = 0x7240_0000_0000usize;
    unsafe {
        let Some(mut pages) = sparse_pages(1) else { return };
        let c = cpu_view(SIZE, g);
        let at = c + 2 * PHYS_PAGE;
        assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, at);
        assert!(lazy::is_marked(at) && !committed_page(at), "never used: left lazy");
        let mut buf = [std::ptr::null_mut::<c_void>(); 16];
        let (mut n, mut gran) = (buf.len(), 0u32);
        assert_eq!(mem::GetWriteWatch(1, c as *const c_void, SIZE, buf.as_mut_ptr(), &mut n, &mut gran), 0);
        ((at + 0x1238) as *mut u32).write_volatile(0xC0FF_EE00);
        assert!(committed_page(at) && !lazy::is_marked(at), "committed by the write");
        n = buf.len();
        assert_eq!(mem::GetWriteWatch(1, c as *const c_void, SIZE, buf.as_mut_ptr(), &mut n, &mut gran), 0);
        assert_eq!(&buf[..n], &[(at + 0x1000) as *mut c_void], "the look finds the page written");

        SOURCES_GOING.with(|s| s.borrow_mut().clear());
        let to = c + 5 * PHYS_PAGE;
        assert_eq!(MapTitlePhysicalPages(to as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, to);
        assert_eq!(*((to + 0x1238) as *const u32), 0xC0FF_EE00);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(at, PHYS_PAGE, true)], "the address it moved from, before it was decommitted");
        assert!(!committed_page(at));
        let mut none = [0usize];
        assert_eq!(MapTitlePhysicalPages(to as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, to);
        assert_eq!(SOURCES_GOING.with(|s| s.take()), vec![(to, PHYS_PAGE, true)], "unmapped");
        assert!(!committed_page(to));
        // a page of no pair goes untold
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, r);
        *(r as *mut u32) = 1;
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r);
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        assert_eq!(VirtualFree(c as *mut c_void, 0, mem::MEM_RELEASE), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

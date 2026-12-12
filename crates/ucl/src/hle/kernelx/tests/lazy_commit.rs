use super::*;

#[test]
fn sparse_cpu_defaults_only_on_ps5_and_respects_explicit_settings() {
    assert!(lazy::sparse_cpu_policy(None, true));
    assert!(!lazy::sparse_cpu_policy(None, false));
    for ps5 in [false, true] {
        assert!(lazy::sparse_cpu_policy(Some(" 1 "), ps5));
        for value in ["0", " off ", "", "invalid"] {
            assert!(!lazy::sparse_cpu_policy(Some(value), ps5));
        }
    }
}

#[test]
fn sparse_cpu_default_commits_only_touched_pages_on_ps5() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        if crate::gpu::uma::get().is_none_or(|u| !u.has_sparse()) {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const PAGES: usize = 256;
        const P: usize = PHYS_PAGE;
        for ps5 in [false, true] {
            lazy::set_sparse_cpu_for_tests(Some(lazy::sparse_cpu_policy(None, ps5)));
            let block = crate::hle::d3d12x::sparse::alloc_lazy(PAGES * P, P);
            lazy::set_sparse_cpu_for_tests(None);
            let (base, len) = block.expect("sparse block");
            let committed = || (0..PAGES).filter(|i| committed_page(base + i * P)).count();
            let initial = committed();
            for i in (0..PAGES).step_by(4) {
                let ptr = (base + i * P) as *mut u32;
                assert_eq!(std::ptr::read_volatile(ptr), 0);
                std::ptr::write_volatile(ptr, 42);
            }
            let touched = committed();
            assert!(crate::hle::d3d12x::sparse::free(base));
            assert!(!lazy::sparse_any(base, len));
            eprintln!("sparse CPU ps5={ps5}: {initial} -> {touched} committed pages of {PAGES}");
            assert_eq!(initial, if ps5 { 0 } else { PAGES });
            assert_eq!(touched, if ps5 { PAGES / 4 } else { PAGES });
        }
    }
}

/// The title's graphics memory in the sparse windows, committed on first use
/// (`UCL_SPARSE_LAZY_CPU`): to the title it is committed read-write memory – queried,
/// protected read-write, read, written by a kernel call – while only what it uses is.
#[test]
fn lazily_committed_sparse_memory_is_committed_memory_to_the_title() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        if crate::gpu::uma::get().is_none_or(|u| !u.has_sparse()) {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const P: usize = PHYS_PAGE;
        lazy::set_sparse_cpu_for_tests(Some(true));
        // Reserve a 5th trailing guard page and decommit it so an adjacent lazy allocation cannot
        // coalesce with our 4-page lazy run in `VirtualQuery`.
        let q = VirtualAlloc(std::ptr::null(), 5 * P, MEM_GRAPHICS | mem::MEM_COMMIT | mem::MEM_RESERVE, mem::PAGE_READWRITE);
        lazy::set_sparse_cpu_for_tests(None);
        assert!(!q.is_null());
        let a = q as usize;
        assert_eq!(VirtualFree((a + 4 * P) as *mut c_void, P, mem::MEM_DECOMMIT), 1);
        assert!(crate::gpu::uma::get().unwrap().is_sparse(a) && lazy::sparse_all(a, 4 * P) && !lazy::sparse_is_marked(a + 4 * P), "reserved, marked");
        // committed read-write to the title, reserved to the OS
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(q, &mut m, std::mem::size_of_val(&m)), 0);
        assert_eq!((m.State, m.Protect, m.RegionSize), (mem::MEM_COMMIT, mem::PAGE_READWRITE, 4 * P));
        let mut r: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(mem::VirtualQuery(q, &mut r, std::mem::size_of_val(&r)), 0);
        assert_eq!(r.State, mem::MEM_RESERVE);
        // read-write protection is what it is: nothing committed
        let mut old = 0u32;
        assert_eq!(VirtualProtect(q, 4 * P, mem::PAGE_READWRITE, &mut old), 1);
        assert_eq!(old, mem::PAGE_READWRITE);
        assert!(lazy::sparse_all(a, 4 * P));
        // readable, without committing it
        assert!(crate::gpu::shader::readable(a + 0x10, 0x100));
        assert!(crate::gpu::shader::readable(a, 4 * P));
        assert!(lazy::sparse_all(a, 4 * P));
        // a kernel-style write commits the page it lands on, and only that one
        assert!(crate::util::write_current_process_checked(a + P + 8, &[1, 2, 3, 4]));
        assert!(!lazy::sparse_is_marked(a + P) && lazy::sparse_is_marked(a) && lazy::sparse_is_marked(a + 2 * P));
        assert_eq!(std::slice::from_raw_parts((a + P + 8) as *const u8, 4), &[1, 2, 3, 4]);
        assert!(crate::gpu::shader::readable(a, 4 * P), "partly committed, still readable");
        // another protection commits the pages first
        assert_eq!(VirtualProtect((a + 2 * P) as *const c_void, P, mem::PAGE_READONLY, &mut old), 1);
        assert!(!lazy::sparse_is_marked(a + 2 * P));
        assert_eq!(VirtualProtect((a + 2 * P) as *const c_void, P, mem::PAGE_READWRITE, &mut old), 1);
        // first use commits zeros
        assert_eq!(std::ptr::read_volatile((a + 3 * P + 64) as *const u64), 0);
        assert!(!lazy::sparse_is_marked(a + 3 * P));
        // a commit over a lazy page commits it as a whole first
        assert!(lazy::sparse_is_marked(a));
        assert_eq!(VirtualAlloc((a + 0x2000) as *const c_void, 0x1000, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, a + 0x2000);
        assert!(!lazy::sparse_is_marked(a));
        let mut w: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(mem::VirtualQuery(q, &mut w, std::mem::size_of_val(&w)), 0);
        assert_eq!(w.State, mem::MEM_COMMIT, "the whole 64 KiB page");
        // released: no mark is left behind
        assert_eq!(VirtualFree(q, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::sparse_any(a, 5 * P));
    }
}

/// A page of lazily committed sparse memory the title decommits is left to the OS as it is
/// (reserved) and unmarked; a query of it ends where the lazy pages after it start, and those
/// read as zeros through `read_own` without being committed.
#[test]
fn a_decommitted_lazy_page_ends_its_region_where_the_lazy_ones_start() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        if crate::gpu::uma::get().is_none_or(|u| !u.has_sparse()) {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const P: usize = PHYS_PAGE;
        lazy::set_sparse_cpu_for_tests(Some(true));
        // Reserve a 5th trailing guard page and decommit it so an adjacent lazy allocation cannot
        // coalesce with our 3-page lazy run in `VirtualQuery`.
        let q = VirtualAlloc(std::ptr::null(), 5 * P, MEM_GRAPHICS | mem::MEM_COMMIT | mem::MEM_RESERVE, mem::PAGE_READWRITE);
        lazy::set_sparse_cpu_for_tests(None);
        assert!(!q.is_null());
        let a = q as usize;
        assert_eq!(VirtualFree(q, P, mem::MEM_DECOMMIT), 1);
        assert_eq!(VirtualFree((a + 4 * P) as *mut c_void, P, mem::MEM_DECOMMIT), 1);
        assert!(!lazy::sparse_is_marked(a) && lazy::sparse_all(a + P, 3 * P) && !lazy::sparse_is_marked(a + 4 * P));
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(q, &mut m, std::mem::size_of_val(&m)), 0);
        assert_eq!((m.State, m.RegionSize), (mem::MEM_RESERVE, P), "the reserved page alone");
        assert_ne!(VirtualQuery((a + P) as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
        assert_eq!((m.State, m.Protect, m.RegionSize), (mem::MEM_COMMIT, mem::PAGE_READWRITE, 3 * P));
        let mut buf = [0xAAu8; 16];
        assert!(crate::hle::dstorage::read_own(a + P + 8, buf.as_mut_ptr(), 16));
        assert_eq!(buf, [0u8; 16]);
        assert!(lazy::sparse_all(a + P, 3 * P), "read without committing");
        assert!(!crate::hle::dstorage::read_own(a + 8, buf.as_mut_ptr(), 16), "the decommitted page is not readable");
        // a range over a page in use and one still lazy: its bytes and zeros, nothing committed
        std::ptr::write_volatile((a + 2 * P - 4) as *mut u32, 0x1234_5678);
        let mut two = [0xAAu8; 8];
        assert!(crate::hle::dstorage::read_own(a + 2 * P - 4, two.as_mut_ptr(), 8));
        assert_eq!(two, [0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0]);
        assert!(lazy::sparse_is_marked(a + 2 * P), "the lazy page read, not committed");
        assert_eq!(VirtualFree(q, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::sparse_any(a, 5 * P));
    }
}

/// A sparse block of `alloc_lazy` given back with `sparse::free` (XMemFree, UCL's heaps)
/// leaves no marks for the next owner of its addresses; with the switch off it is committed.
#[test]
fn a_lazy_sparse_block_freed_leaves_no_marks_and_the_switch_off_commits() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        if crate::gpu::uma::get().is_none_or(|u| !u.has_sparse()) {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const P: usize = PHYS_PAGE;
        lazy::set_sparse_cpu_for_tests(Some(true));
        let (a, n) = crate::hle::d3d12x::sparse::alloc_lazy(3 * P, P).expect("sparse block");
        lazy::set_sparse_cpu_for_tests(Some(false));
        let (b, _) = crate::hle::d3d12x::sparse::alloc_lazy(P, P).expect("sparse block");
        lazy::set_sparse_cpu_for_tests(None);
        assert!(lazy::sparse_all(a, n) && !lazy::sparse_any(b, P));
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(mem::VirtualQuery(b as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
        assert_eq!(m.State, mem::MEM_COMMIT, "switch off: committed as before");
        std::ptr::write_volatile((a + P) as *mut u32, 5);
        assert!(crate::hle::d3d12x::sparse::free(a));
        assert!(!lazy::sparse_any(a, n));
        assert!(crate::hle::d3d12x::sparse::free(b));
    }
}

#[test]
fn sparse_commit_defers_cpu_pages_until_first_touch_and_reports_write_watch() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const P: usize = PHYS_PAGE;
        let base = VirtualAlloc(std::ptr::null(), 3 * P, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        if !u.is_sparse(base) {
            assert_eq!(VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE), 1);
            return crate::gpu::recomp::runner::skip_test("reservation did not land in sparse window");
        }
        let (p0, p1, p2) = (base, base + P, base + 2 * P);
        lazy::set_sparse_cpu_for_tests(Some(true));
        let q = VirtualAlloc(base as *const c_void, 3 * P, mem::MEM_COMMIT, mem::PAGE_READWRITE);
        lazy::set_sparse_cpu_for_tests(None);
        assert_eq!(q as usize, base);
        assert!(lazy::sparse_all(base, 3 * P));
        for p in [p0, p1, p2] {
            assert!(!committed_page(p), "commit_sparse must defer OS commit for {p:#x}");
        }
        // First read on p0 commits ONLY p0 with zeros.
        assert_eq!(std::ptr::read_volatile((p0 + 0x100) as *const u64), 0);
        assert!(committed_page(p0) && !lazy::sparse_is_marked(p0));
        assert!(!committed_page(p1) && lazy::sparse_is_marked(p1));
        // First write to a specific 4 KiB page of p1 commits p1 and appears in GetWriteWatch.
        let target_4k = p1 + 3 * 0x1000;
        let (read_back, p1_comm, p1_lazy, watch_rc, dirty) = {
            let _refresh = crate::hle::d3d12x::title_textures::hold_refresh_for_test();
            std::ptr::write_volatile((target_4k + 16) as *mut u32, 0x5A5A_A5A5);
            let read_back = std::ptr::read_volatile((target_4k + 16) as *const u32);
            let p1_comm = committed_page(p1);
            let p1_lazy = lazy::sparse_is_marked(p1);
            let mut watch = [std::ptr::null_mut::<c_void>(); 32];
            let mut count = watch.len();
            let mut gran = 0u32;
            let watch_rc = mem::GetWriteWatch(1, p1 as *const c_void, P, watch.as_mut_ptr(), &mut count, &mut gran);
            let dirty: Vec<usize> = watch[..count].iter().map(|&w| w as usize).collect();
            (read_back, p1_comm, p1_lazy, watch_rc, dirty)
        };
        assert_eq!(read_back, 0x5A5A_A5A5);
        assert!(p1_comm && !p1_lazy);
        assert_eq!(watch_rc, 0);
        assert!(dirty.contains(&target_4k), "GetWriteWatch must report {target_4k:#x}; got {dirty:#x?}");
        // Decommit & release clear remaining lazy mark on p2.
        assert_eq!(VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::sparse_any(base, 3 * P));
    }
}

#[test]
fn sparse_physical_page_mappings_and_homes_commit_lazily_and_preserve_copy_back() {
    let _lazy_lock = lazy_sparse_test_guard();
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        const P: usize = PHYS_PAGE;
        let sp = VirtualAlloc(std::ptr::null(), 3 * P, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert_ne!(sp, 0);
        if !u.is_sparse(sp) {
            assert_eq!(VirtualFree(sp as *mut c_void, 0, mem::MEM_RELEASE), 1);
            return crate::gpu::recomp::runner::skip_test("reservation did not land in sparse window");
        }
        let (sp0, sp1, sp2) = (sp, sp + P, sp + 2 * P);
        let mut n = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home0 = page_home(pages[0]).unwrap();
        let (home1, home2) = (home0 + P, home0 + 2 * P);
        if !u.is_sparse(home0) {
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
            assert_eq!(VirtualFree(sp as *mut c_void, 0, mem::MEM_RELEASE), 1);
            return crate::gpu::recomp::runner::skip_test("physical home did not land in sparse window");
        }

        lazy::set_sparse_cpu_for_tests(Some(true));
        // 1) Map 3 fresh physical pages into sparse reservation `sp`: all 3 stay lazy in `sparse_phys`.
        assert_eq!(MapTitlePhysicalPages(sp as *mut c_void, 3, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize, sp);
        for p in [sp0, sp1, sp2] {
            assert!(!committed_page(p), "mapped sparse page {p:#x} must stay uncommitted");
            assert!(lazy::is_marked(p) && lazy::sparse_is_marked(p), "{p:#x} must be in sparse_phys");
        }
        // VirtualFree(MEM_DECOMMIT) must NOT strip `sparse_phys` from AWAY-owned `sp0`.
        assert_eq!(VirtualFree(sp0 as *mut c_void, P, mem::MEM_DECOMMIT), 1);
        assert!(lazy::is_marked(sp0) && lazy::sparse_is_marked(sp0));

        // 2) Touch ONLY `sp0` with non-zero bytes; `sp1` and `sp2` stay lazy.
        std::ptr::write_volatile((sp0 + 0x40) as *mut u32, 0xCAFE_BABE);
        assert!(committed_page(sp0) && !lazy::is_marked(sp0) && !lazy::sparse_is_marked(sp0));
        assert!(!committed_page(sp1) && lazy::is_marked(sp1));
        assert!(!committed_page(sp2) && lazy::is_marked(sp2));

        // 3) Map all 3 back to their sparse home: `home0` gets copied bytes, `home1`/`home2` stay lazy!
        let mapped_home = MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize;
        assert_eq!(mapped_home, home0);
        assert!(committed_page(home0) && !lazy::sparse_is_marked(home0));
        assert_eq!(std::ptr::read_volatile((home0 + 0x40) as *const u32), 0xCAFE_BABE);
        assert!(!committed_page(home1) && !lazy::is_marked(home1) && lazy::sparse_is_marked(home1));
        assert!(!committed_page(home2) && !lazy::is_marked(home2) && lazy::sparse_is_marked(home2));

        // 4) Map `pages[1]` away from lazy `home1` to `sp1`: `home1` is unmarked, `sp1` is lazy in `sparse_phys`.
        assert_eq!(MapTitlePhysicalPages(sp1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, &mut pages[1]) as usize, sp1);
        assert!(!lazy::sparse_is_marked(home1), "lazy sparse home must be unmarked when mapped away");
        assert!(!committed_page(sp1) && lazy::is_marked(sp1) && lazy::sparse_is_marked(sp1));
        lazy::set_sparse_cpu_for_tests(None);

        // 5) Free physical pages while `pages[1]` is mapped at `sp1`: `sp1` detaches to `sparse`, `home2` clears.
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
        assert!(!lazy::is_marked(sp1) && lazy::sparse_is_marked(sp1), "freed away page must detach to sparse");
        assert!(!lazy::sparse_any(home0, 3 * P), "freed sparse home must have no lazy marks");

        // 6) Release `sp`: all marks gone.
        assert_eq!(VirtualFree(sp as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::sparse_any(sp, 3 * P) && !lazy::phys_any(sp, 3 * P));
    }
}

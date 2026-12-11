use super::*;

/// `VirtualFree(MEM_DECOMMIT)` on a mapped physical page must preserve the invariant that every
/// unmarked `away.at` page is committed as a whole 64 KiB page:
/// - Whole-page decommit of a foreign page Q at P's home H drops `away.at[H]` so
///   `FreeTitlePhysicalPages([P])` and remapping Q do not fault.
/// - Partial 4 KiB decommit of Q at H (or at any reservation) zeroes the cut 4 KiB sub-range
///   in place without punching a hole, so both `FreeTitlePhysicalPages([P])` and moving Q copy
///   zeros in the cut sub-page and the original bytes in the surviving 15 sub-pages.
/// - A range cutting the end of page 0, covering all of page 1, and cutting the start of page 2
///   zeroes the cut ends in place and drops whole page 1.
#[test]
fn decommit_whole_and_partial_mapped_pages_preserves_invariant_on_free_and_move() {
    const CHILD: &str = "UCL_TEST_DECOMMIT_PARTIAL_AND_HOME_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::decommit::decommit_whole_and_partial_mapped_pages_preserves_invariant_on_free_and_move",
            CHILD,
            "MEM_DECOMMIT on mapped physical page caused fault or corrupted surviving sub-pages",
        );
        return;
    }
    unsafe {
        const SUB: usize = 0x1000;
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(false));

        // 1) Whole 64 KiB MEM_DECOMMIT of foreign Q at P's home H, then FreeTitlePhysicalPages([P]).
        let Some(p1_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let Some(q1_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let (p1, q1) = (p1_vec[0], q1_vec[0]);
        let hp1 = page_home(p1).unwrap();
        let x1 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y1 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let mut one_p1 = [p1];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p1.as_mut_ptr()) as usize, hp1);
        std::ptr::write_volatile(hp1 as *mut u32, 0x1111_0001);
        let addrs1 = [x1 as *mut c_void, hp1 as *mut c_void];
        let mut sp1 = [p1 as u64, q1 as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs1.as_ptr(), 2, sp1.as_mut_ptr()), 1);
        std::ptr::write_volatile(hp1 as *mut u32, 0x2222_0002);
        assert_eq!(VirtualFree(hp1 as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, one_p1.as_mut_ptr()), 1);
        let mut one_q1 = [q1];
        assert_eq!(MapTitlePhysicalPages(y1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q1.as_mut_ptr()) as usize, y1);
        assert_eq!(std::ptr::read_volatile(y1 as *const u32), 0);

        // 2) Partial 4 KiB MEM_DECOMMIT of Q at P's home H -> FreeTitlePhysicalPages([P]) ->
        //    map Q at Y: second 4 KiB is zeros, other 15 sub-pages keep their patterns.
        let Some(p2_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let Some(q2_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let (p2, q2) = (p2_vec[0], q2_vec[0]);
        let hp2 = page_home(p2).unwrap();
        let x2 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y2 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let mut one_p2 = [p2];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p2.as_mut_ptr()) as usize, hp2);
        std::ptr::write_volatile(hp2 as *mut u32, 0x3333_0003);
        let addrs2 = [x2 as *mut c_void, hp2 as *mut c_void];
        let mut sp2 = [p2 as u64, q2 as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs2.as_ptr(), 2, sp2.as_mut_ptr()), 1);
        for k in 0..16usize {
            std::ptr::write_volatile((hp2 + k * SUB) as *mut u32, 0xA000_0000 | (k as u32));
        }
        assert_eq!(VirtualFree((hp2 + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, one_p2.as_mut_ptr()), 1);
        let mut one_q2 = [q2];
        assert_eq!(MapTitlePhysicalPages(y2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q2.as_mut_ptr()) as usize, y2);
        for k in 0..16usize {
            let got = std::ptr::read_volatile((y2 + k * SUB) as *const u32);
            let want = if k == 1 { 0 } else { 0xA000_0000 | (k as u32) };
            assert_eq!(got, want, "partial decommit + block free: sub-page {k} mismatch");
        }

        // 3 & 4) Loop single-page cut (`os_range == None`) and 3-page head-cut / whole-middle /
        //    tail-cut span (`trimmed` `da/dn`) across sparse, plain (`reserve_watched`), and
        //    replaced-placeholder destinations, asserting each lands in its intended branch.
        const RESERVE_PLACEHOLDER: u32 = 0x40000;
        const REPLACE_PLACEHOLDER: u32 = 0x4000;
        const PRESERVE: u32 = mem::MEM_RELEASE | 2;
        const GRAIN: usize = crate::gpu::uma::GRAIN;
        let y3 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let dst3 = mem::VirtualAlloc(std::ptr::null(), 3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(y3 != 0 && dst3 != 0);

        for &kind in &["sparse", "plain", "placeholder"] {
            // Single-page 4 KiB cut + move (exercises `plan.os_range == None`).
            let Some(q3_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
            let q3 = q3_vec[0];
            let x3 = match kind {
                "sparse" => {
                    let a = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
                    assert!(a != 0 && u.is_sparse(a), "{kind}: expected sparse branch");
                    a
                }
                "plain" => {
                    let a = reserve_watched(PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                    assert!(a != 0 && in_graphics_reservation(a) && !u.is_sparse(a), "{kind}: expected plain branch");
                    a
                }
                "placeholder" => {
                    let a = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
                    assert_ne!(a, 0);
                    assert_eq!(VirtualAlloc(a as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, a);
                    a
                }
                _ => unreachable!(),
            };
            let mut one_q3 = [q3];
            assert_eq!(MapTitlePhysicalPages(x3 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q3.as_mut_ptr()) as usize, x3);
            for k in 0..16usize {
                std::ptr::write_volatile((x3 + k * SUB) as *mut u32, 0xB000_0000 | (k as u32));
            }
            assert_eq!(VirtualFree((x3 + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1, "{kind}: single-page cut");
            assert_eq!(MapTitlePhysicalPages(y3 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q3.as_mut_ptr()) as usize, y3);
            for k in 0..16usize {
                let got = std::ptr::read_volatile((y3 + k * SUB) as *const u32);
                let want = if k == 1 { 0 } else { 0xB000_0000 | (k as u32) };
                assert_eq!(got, want, "{kind}: partial decommit + move: sub-page {k} mismatch");
            }
            assert_eq!(MapTitlePhysicalPages(y3 as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, y3);
            assert_eq!(VirtualFree(x3 as *mut c_void, 0, mem::MEM_RELEASE), 1);

            // 3-page span covering end of page 0 (sub-pages 12..16), whole page 1, and start
            // of page 2 (sub-pages 0..3): cut ends zeroed in place, middle page dropped & decommitted.
            let Some(mut p3_vec) = sparse_pages(3) else { child_skip("no sparse homes") };
            let r3 = match kind {
                "sparse" => {
                    let a = VirtualAlloc(std::ptr::null(), 3 * PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
                    assert!(a != 0 && u.is_sparse(a), "{kind}: expected sparse branch");
                    a
                }
                "plain" => {
                    let a = reserve_watched(3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                    assert!(a != 0 && in_graphics_reservation(a) && !u.is_sparse(a), "{kind}: expected plain branch");
                    a
                }
                "placeholder" => {
                    let a = VirtualAlloc(std::ptr::null(), 3 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
                    assert_ne!(a, 0);
                    assert_eq!(VirtualAlloc(a as *const c_void, 3 * GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, a);
                    a
                }
                _ => unreachable!(),
            };
            assert_eq!(MapTitlePhysicalPages(r3 as *mut c_void, 3, 0, mem::PAGE_READWRITE, p3_vec.as_mut_ptr()) as usize, r3);
            for page_i in 0..3usize {
                for k in 0..16usize {
                    std::ptr::write_volatile(
                        (r3 + page_i * PHYS_PAGE + k * SUB) as *mut u32,
                        0xC000_0000 | ((page_i as u32) << 8) | (k as u32),
                    );
                }
            }
            let span_start = r3 + 12 * SUB;
            let span_len = 4 * SUB + PHYS_PAGE + 3 * SUB;
            assert_eq!(VirtualFree(span_start as *mut c_void, span_len, mem::MEM_DECOMMIT), 1, "{kind}: 3-page span decommit");
            {
                let g = AWAY.lock().unwrap();
                let a = g.as_ref().unwrap();
                assert_eq!(a.at.get(&r3), Some(&p3_vec[0]), "{kind}: head cut page 0 must stay mapped");
                assert!(!a.at.contains_key(&(r3 + PHYS_PAGE)), "{kind}: whole middle page 1 must be dropped");
                assert!(!a.page.contains_key(&p3_vec[1]), "{kind}: whole middle page 1 must leave away.page");
                assert_eq!(a.at.get(&(r3 + 2 * PHYS_PAGE)), Some(&p3_vec[2]), "{kind}: tail cut page 2 must stay mapped");
            }
            assert!(!committed_page(r3 + PHYS_PAGE), "{kind}: whole middle page 1 must be decommitted");
            assert_eq!(MapTitlePhysicalPages(dst3 as *mut c_void, 3, 0, mem::PAGE_READWRITE, p3_vec.as_mut_ptr()) as usize, dst3);
            for k in 0..16usize {
                let want0 = if k >= 12 { 0 } else { 0xC000_0000 | (k as u32) };
                assert_eq!(std::ptr::read_volatile((dst3 + k * SUB) as *const u32), want0, "{kind}: span head page 0 sub {k}");
                assert_eq!(std::ptr::read_volatile((dst3 + PHYS_PAGE + k * SUB) as *const u32), 0, "{kind}: span middle page 1 sub {k}");
                let want2 = if k < 3 { 0 } else { 0xC000_0200 | (k as u32) };
                assert_eq!(std::ptr::read_volatile((dst3 + 2 * PHYS_PAGE + k * SUB) as *const u32), want2, "{kind}: span tail page 2 sub {k}");
            }
            assert_eq!(MapTitlePhysicalPages(dst3 as *mut c_void, 3, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst3);
            if kind == "placeholder" {
                // Confirms `r3` really lived in `placeholders::REGIONS`.
                assert_eq!(VirtualFree(r3 as *mut c_void, 3 * GRAIN, PRESERVE), 1, "placeholder PRESERVE check");
            }
            assert_eq!(VirtualFree(r3 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }

        // 4) Size-0 `MEM_DECOMMIT` at `base + 8` on a plain `VirtualAlloc` (`TITLE_REGIONS`)
        //    reservation drops `AWAY.at` and `AWAY.page` cleanly so moving the page reads zeros.
        let Some(mut p_sz0) = sparse_pages(1) else { child_skip("no sparse homes") };
        let x_sz0 = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y_sz0 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x_sz0 != 0 && y_sz0 != 0);
        assert_eq!(MapTitlePhysicalPages(x_sz0 as *mut c_void, 1, 0, mem::PAGE_READWRITE, p_sz0.as_mut_ptr()) as usize, x_sz0);
        std::ptr::write_volatile(x_sz0 as *mut u32, 0xD00D_F00D);
        assert_eq!(VirtualFree((x_sz0 + 8) as *mut c_void, 0, mem::MEM_DECOMMIT), 1);
        {
            let g = AWAY.lock().unwrap();
            let a = g.as_ref().unwrap();
            assert!(!a.at.contains_key(&x_sz0), "size-0 decommit via base + 8 left away.at");
            assert!(!a.page.contains_key(&p_sz0[0]), "size-0 decommit via base + 8 left away.page");
        }
        assert_eq!(MapTitlePhysicalPages(y_sz0 as *mut c_void, 1, 0, mem::PAGE_READWRITE, p_sz0.as_mut_ptr()) as usize, y_sz0);
        assert_eq!(std::ptr::read_volatile(y_sz0 as *const u32), 0);
        assert_eq!(MapTitlePhysicalPages(y_sz0 as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, y_sz0);
        assert_eq!(VirtualFree(x_sz0 as *mut c_void, 0, mem::MEM_RELEASE), 1);

        // 5) Reservation length not a multiple of 4 KiB (`0x11234`): range check rounds the end
        //    up to 4 KiB (`0x12000`) like Windows, so decommitting `0x12000` drops the mapping.
        let x_odd = VirtualAlloc(std::ptr::null(), 0x1_1234, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(x_odd, 0);
        assert_eq!(MapTitlePhysicalPages(x_odd as *mut c_void, 1, 0, mem::PAGE_READWRITE, p_sz0.as_mut_ptr()) as usize, x_odd);
        std::ptr::write_volatile(x_odd as *mut u32, 0x1234_ABCD);
        assert_eq!(VirtualFree(x_odd as *mut c_void, 0x1_2000, mem::MEM_DECOMMIT), 1);
        assert!(!physical_page_at(x_odd), "non-4K-multiple reservation decommit did not drop away.at");
        assert_eq!(VirtualFree(x_odd as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(mem::VirtualFree(y_sz0 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p_sz0.as_mut_ptr()), 1);
    }
}

/// Consecutive page numbers from two separate `AllocateTitlePhysicalPages` blocks whose homes
/// are separated by another allocation (spacer) must NOT take the contiguous at-home fast path:
/// `MapTitlePhysicalPages(NULL, [pa, pb])` must return `ERROR_NOT_SUPPORTED` without touching
/// the spacer, while an explicit VA uses the normal per-page path and reads both pages' bytes.
#[test]
fn map_pages_verifies_contiguous_homes_across_allocations_and_preserves_spacer() {
    struct Guard {
        pages: Vec<usize>,
        spacer: usize,
        dst: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            lazy::set_sparse_cpu_for_tests(None);
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if self.dst != 0 {
                    let _ = MapTitlePhysicalPages(self.dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                    let _ = mem::VirtualFree(self.dst as *mut c_void, 0, mem::MEM_RELEASE);
                }
                if !self.pages.is_empty() {
                    let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                }
                if self.spacer != 0 {
                    let _ = mem::VirtualFree(self.spacer as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT);
                    if let Some(u) = crate::gpu::uma::get() {
                        u.sparse_release(self.spacer);
                    }
                }
            }
        }
    }

    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() {
            return crate::gpu::recomp::runner::skip_test("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(false));

        // Allocate A, place a spacer block in the sparse window right behind A (without
        // advancing `NEXT_PAGE_INDEX`), then allocate B so `pb == pa + FRAMES` while
        // `page_home(pb) != page_home(pa) + PHYS_PAGE`. Retry up to 8 times in case a parallel
        // test allocates a page number between A and B.
        let mut found = None;
        for _ in 0..8 {
            let Some(mut a_vec) = sparse_pages(1) else {
                return crate::gpu::recomp::runner::skip_test("no sparse homes");
            };
            let pa = a_vec[0];
            let ha = page_home(pa).unwrap();
            let Some((spacer, _)) = u.sparse_alloc_above(PHYS_PAGE, PHYS_PAGE) else {
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, a_vec.as_mut_ptr());
                return crate::gpu::recomp::runner::skip_test("no sparse room for spacer");
            };
            let Some(mut b_vec) = sparse_pages(1) else {
                u.sparse_release(spacer);
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, a_vec.as_mut_ptr());
                return crate::gpu::recomp::runner::skip_test("no sparse homes");
            };
            let pb = b_vec[0];
            let hb = page_home(pb).unwrap();
            if pb == pa + FRAMES && hb != ha + PHYS_PAGE {
                found = Some((pa, ha, pb, hb, spacer));
                break;
            }
            u.sparse_release(spacer);
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, a_vec.as_mut_ptr());
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, b_vec.as_mut_ptr());
        }
        let (pa, ha, pb, hb, spacer) = found.expect("could not obtain consecutive page numbers with non-adjacent homes");
        let dst = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        let _guard = Guard { pages: vec![pa, pb], spacer, dst };

        // Commit the spacer and fill it with a sentinel pattern.
        assert!(!mem::VirtualAlloc(spacer as *mut c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        const SPACER_PAT: u32 = 0x5A5A_A5A5;
        std::ptr::write_volatile(spacer as *mut u32, SPACER_PAT);

        // Populate distinct bytes in A and B at their own homes.
        const PAT_A: u32 = 0x1111_2222;
        const PAT_B: u32 = 0x3333_4444;
        let mut one_a = [pa];
        let mut one_b = [pb];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_a.as_mut_ptr()) as usize, ha);
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_b.as_mut_ptr()) as usize, hb);
        std::ptr::write_volatile(ha as *mut u32, PAT_A);
        std::ptr::write_volatile(hb as *mut u32, PAT_B);

        // Mapping `[pa, pb]` with NULL must fail with ERROR_NOT_SUPPORTED (not run into spacer).
        let mut pair = [pa, pb];
        let null_mapped = MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, pair.as_mut_ptr());
        assert!(
            null_mapped.is_null(),
            "MapTitlePhysicalPages(NULL, [pa, pb]) accepted non-adjacent homes ha={ha:#x}, hb={hb:#x} (returned {null_mapped:?})"
        );
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_SUPPORTED);
        assert_eq!(std::ptr::read_volatile(spacer as *const u32), SPACER_PAT, "spacer bytes were modified");

        // Mapping `[pa, pb]` at an explicit VA takes the normal per-page path and preserves both pages.
        let mapped = MapTitlePhysicalPages(dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, pair.as_mut_ptr()) as usize;
        assert_eq!(mapped, dst);
        assert_eq!(std::ptr::read_volatile(dst as *const u32), PAT_A);
        assert_eq!(std::ptr::read_volatile((dst + PHYS_PAGE) as *const u32), PAT_B);
        assert_eq!(std::ptr::read_volatile(spacer as *const u32), SPACER_PAT, "spacer bytes changed after explicit map");
    }
}

/// Partial `MEM_DECOMMIT` zeroing a cut mapped page must disarm `PAGE_GUARD` (both RW and ERW),
/// upgrade `PAGE_READONLY` and `PAGE_NOACCESS` to `PAGE_READWRITE` before zeroing, and skip
/// writing without faulting if `VirtualProtect` fails.
#[test]
fn partial_decommit_handles_guard_readonly_noaccess_and_protect_failure() {
    run_child_test(
        "hle::kernelx::tests::decommit::partial_decommit_handles_guard_readonly_noaccess_and_protect_failure_child",
        "UCL_TEST_CUT_PROTECT",
        "partial decommit cut protection (GUARD/RO/NOACCESS/protect fail)",
    );
}

#[test]
fn partial_decommit_handles_guard_readonly_noaccess_and_protect_failure_child() {
    if std::env::var_os("UCL_TEST_CUT_PROTECT").is_none() {
        return;
    }
    const SUB: usize = 0x1000;
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        lazy::set_sparse_cpu_for_tests(Some(false));
        let dst = VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);

        // 1) Leading cut with PAGE_READWRITE | PAGE_GUARD, PAGE_READONLY (whole page), and
        //    PAGE_NOACCESS (cut 4 KiB only).
        for &(label, prot, whole_page) in &[
            ("RW|GUARD", mem::PAGE_READWRITE | mem::PAGE_GUARD, false),
            ("ERW|GUARD", mem::PAGE_EXECUTE_READWRITE | mem::PAGE_GUARD, false),
            ("READONLY", mem::PAGE_READONLY, true),
            ("NOACCESS", mem::PAGE_NOACCESS, false),
        ] {
            let mut n = 1usize;
            let mut p = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p.as_mut_ptr()), 1);
            let r = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
            assert_ne!(r, 0);
            assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, r);
            for k in 0..16usize {
                std::ptr::write_volatile((r + k * SUB) as *mut u32, 0x5100_0000 | k as u32);
            }
            let mut old = 0u32;
            let (pa, plen) = if whole_page { (r, PHYS_PAGE) } else { (r + SUB, SUB) };
            assert_eq!(VirtualProtect(pa as *const c_void, plen, prot, &mut old), 1, "{label}: VirtualProtect");
            assert_eq!(VirtualFree((r + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1, "{label}: cut decommit");

            let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery((r + SUB) as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)), 0);
            assert_eq!(mbi.State, mem::MEM_COMMIT, "{label}: cut sub-page must stay committed");
            assert_eq!(mbi.Protect, mem::PAGE_READWRITE, "{label}: cut sub-page must be RW without GUARD");

            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, dst);
            for k in 0..16usize {
                let want = if k == 1 { 0 } else { 0x5100_0000 | k as u32 };
                assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), want, "{label}: sub {k}");
            }
            assert_eq!(VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE), 1);
            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p.as_mut_ptr()), 1);
        }

        // 2) Trailing cut with PAGE_READWRITE | PAGE_GUARD across a 2-page span.
        let mut n = 2usize;
        let mut p2 = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p2.as_mut_ptr()), 1);
        let r2 = VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert_ne!(r2, 0);
        assert_eq!(MapTitlePhysicalPages(r2 as *mut c_void, 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, r2);
        for k in 0..16usize {
            std::ptr::write_volatile((r2 + k * SUB) as *mut u32, 0x6100_0000 | k as u32);
            std::ptr::write_volatile((r2 + PHYS_PAGE + k * SUB) as *mut u32, 0x6200_0000 | k as u32);
        }
        let mut old = 0u32;
        assert_eq!(VirtualProtect((r2 + PHYS_PAGE) as *const c_void, SUB, mem::PAGE_READWRITE | mem::PAGE_GUARD, &mut old), 1);
        assert_eq!(VirtualFree(r2 as *mut c_void, PHYS_PAGE + SUB, mem::MEM_DECOMMIT), 1);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, dst);
        for k in 0..16usize {
            assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), 0, "whole page 0 sub {k}");
            let want = if k == 0 { 0 } else { 0x6200_0000 | k as u32 };
            assert_eq!(std::ptr::read_volatile((dst + PHYS_PAGE + k * SUB) as *const u32), want, "tail guard sub {k}");
        }
        assert_eq!(VirtualFree(r2 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, p2.as_mut_ptr()), 1);

        // 3) Failing `VirtualProtect` inside `zero_cut_mapped_range` must skip `write_bytes` without faulting.
        let mut n = 1usize;
        let mut pf = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pf.as_mut_ptr()), 1);
        let rf = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert_ne!(rf, 0);
        assert_eq!(MapTitlePhysicalPages(rf as *mut c_void, 1, 0, mem::PAGE_READWRITE, pf.as_mut_ptr()) as usize, rf);
        std::ptr::write_volatile((rf + SUB) as *mut u32, 0x7777_8888);
        let mut old = 0u32;
        assert_eq!(VirtualProtect((rf + SUB) as *const c_void, SUB, mem::PAGE_NOACCESS, &mut old), 1);
        FAIL_ZERO_CUT_PROTECT.with(|f| f.set(true));
        assert_eq!(VirtualFree((rf + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        assert!(!FAIL_ZERO_CUT_PROTECT.with(|f| f.get()), "FAIL_ZERO_CUT_PROTECT hook was not consumed");
        assert_eq!(VirtualProtect((rf + SUB) as *const c_void, SUB, mem::PAGE_READWRITE, &mut old), 1);
        assert_eq!(std::ptr::read_volatile((rf + SUB) as *const u32), 0x7777_8888, "write_bytes ran despite VirtualProtect failure");
        assert_eq!(VirtualFree(rf as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pf.as_mut_ptr()), 1);

        assert_eq!(VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Partial `MEM_DECOMMIT` of a physical page mapped at its own home (`away.title` only, not in
/// `away.at`) must zero the cut sub-range in place rather than punching a hole so a later map
/// elsewhere, `read_physical_pages`, or lazy re-map never faults or loses the remaining 60 KiB.
#[test]
fn partial_decommit_at_own_home_zeroes_in_place_without_hole() {
    run_child_test(
        "hle::kernelx::tests::decommit::partial_decommit_at_own_home_zeroes_in_place_without_hole_child",
        "UCL_TEST_HOME_CUT",
        "partial decommit at own home zeroes in place",
    );
}

#[test]
fn partial_decommit_at_own_home_zeroes_in_place_without_hole_child() {
    if std::env::var_os("UCL_TEST_HOME_CUT").is_none() {
        return;
    }
    const SUB: usize = 0x1000;
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        lazy::set_sparse_cpu_for_tests(Some(false));

        // 1) Interior 4 KiB cut (`H + 4K`) + `read_physical_pages` + move to X.
        let Some(mut p1) = sparse_pages(1) else {
            child_skip("no sparse homes");
        };
        let h1 = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p1.as_mut_ptr()) as usize;
        assert_ne!(h1, 0);
        assert!(!physical_page_at(h1), "at-home map must not populate away.at");
        for k in 0..16usize {
            std::ptr::write_volatile((h1 + k * SUB) as *mut u32, 0x1100_0000 | k as u32);
        }
        assert_eq!(VirtualFree((h1 + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        let mut rb = vec![0u8; PHYS_PAGE];
        assert!(read_physical_pages(&p1, 0, &mut rb));
        let dst = VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1.as_mut_ptr()) as usize, dst);
        for k in 0..16usize {
            let want = if k == 1 { 0 } else { 0x1100_0000 | k as u32 };
            assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), want, "interior cut sub {k}");
            let rb_word = u32::from_le_bytes(rb[k * SUB..k * SUB + 4].try_into().unwrap());
            assert_eq!(rb_word, want, "read_physical_pages sub {k}");
        }
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p1.as_mut_ptr()), 1);

        // 2) Leading 4 KiB cut (`H + 0`): remaining 60 KiB must NOT be lost on move to X.
        let Some(mut p2) = sparse_pages(1) else {
            child_skip("no sparse homes");
        };
        let h2 = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize;
        assert_ne!(h2, 0);
        for k in 0..16usize {
            std::ptr::write_volatile((h2 + k * SUB) as *mut u32, 0x2200_0000 | k as u32);
        }
        assert_eq!(VirtualFree(h2 as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, dst);
        for k in 0..16usize {
            let want = if k == 0 { 0 } else { 0x2200_0000 | k as u32 };
            assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), want, "leading cut sub {k}");
        }
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p2.as_mut_ptr()), 1);

        // 3) Trailing cut across two contiguous pages at home.
        let Some(mut p3) = sparse_pages(2) else {
            child_skip("no sparse homes");
        };
        let h3 = MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, p3.as_mut_ptr()) as usize;
        assert_ne!(h3, 0);
        for pi in 0..2usize {
            for k in 0..16usize {
                std::ptr::write_volatile((h3 + pi * PHYS_PAGE + k * SUB) as *mut u32, 0x3000_0000 | ((pi as u32) << 8) | k as u32);
            }
        }
        assert_eq!(VirtualFree((h3 + 12 * SUB) as *mut c_void, 4 * SUB + 3 * SUB, mem::MEM_DECOMMIT), 1);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, p3.as_mut_ptr()) as usize, dst);
        for k in 0..16usize {
            let want0 = if k >= 12 { 0 } else { 0x3000_0000 | k as u32 };
            let want1 = if k < 3 { 0 } else { 0x3000_0100 | k as u32 };
            assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), want0, "2-page cut p0 sub {k}");
            assert_eq!(std::ptr::read_volatile((dst + PHYS_PAGE + k * SUB) as *const u32), want1, "2-page cut p1 sub {k}");
        }
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 2, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, p3.as_mut_ptr()), 1);

        // 4) Lazy mode: untouched lazy home stays marked on partial decommit; once committed,
        //    partial decommit zeroes in place so a second at-home map (`touch_pages_dirty`) succeeds.
        lazy::set_sparse_cpu_for_tests(Some(true));
        let Some(mut p4) = sparse_pages(1) else {
            child_skip("no sparse homes");
        };
        let h4 = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p4.as_mut_ptr()) as usize;
        assert_ne!(h4, 0);
        assert!(lazy::uncommitted(h4), "lazy at-home page must be marked in sparse");
        assert_eq!(VirtualFree((h4 + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        assert!(lazy::uncommitted(h4), "partial decommit on untouched lazy home must keep mark");
        // Touch to commit all 64 KiB, write pattern, cut-decommit sub-page 1, then re-map at home.
        for k in 0..16usize {
            std::ptr::write_volatile((h4 + k * SUB) as *mut u32, 0x4400_0000 | k as u32);
        }
        assert!(!lazy::uncommitted(h4));
        assert_eq!(VirtualFree((h4 + SUB) as *mut c_void, SUB, mem::MEM_DECOMMIT), 1);
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p4.as_mut_ptr()) as usize, h4);
        assert_eq!(std::ptr::read_volatile((h4 + SUB) as *const u32), 0);
        assert_eq!(std::ptr::read_volatile(h4 as *const u32), 0x4400_0000);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p4.as_mut_ptr()), 1);
        assert_eq!(VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Whole-page `MEM_DECOMMIT` of a page recorded in `away.at` at its own home must keep the
/// GPU view's place pointing at that home (`page_placed(p, home, true, false)` rather than
/// `place_gone`) so re-mapping or re-committing at the home still shows through the GPU view.
#[test]
fn whole_decommit_of_page_recorded_at_own_home_keeps_gpu_view_place() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    struct LazyGuard;
    impl Drop for LazyGuard {
        fn drop(&mut self) {
            lazy::set_sparse_cpu_for_tests(None);
        }
    }
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        lazy::set_sparse_cpu_for_tests(Some(false));
        let _lazy = LazyGuard;

        let Some(mut blk1) = sparse_pages(2) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let Some(mut blk2) = sparse_pages(1) else {
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, blk1.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p, r) = (blk1[0], blk2[0]);
        let home_p = page_home(p).unwrap();
        let home_r = page_home(r).unwrap();
        assert_ne!(home_r, home_p + PAGE, "separate blocks must not have contiguous homes");

        let g = 0x7310_0000_0000usize;
        let cv = cpu_view(239 * PAGE, g);

        // Commit P at its own home, then map `[P, R]` at `home_p` so non-contiguous homes take
        // the slow path and record `away.at[home_p] = P`.
        let mut one_p = [p];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p.as_mut_ptr()) as usize, home_p);
        std::ptr::write_volatile(home_p as *mut u32, 0x1234_5678);
        let mut mixed = [p, r];
        assert_eq!(MapTitlePhysicalPages(home_p as *mut c_void, 2, 0, mem::PAGE_READWRITE, mixed.as_mut_ptr()) as usize, home_p);
        assert!(physical_page_at(home_p), "mixed map at own home must record away.at[home_p]");

        let ranges = [[0, 0, 1]];
        assert!(apply_batches(1, [batch(g + PAGE, &ranges)].as_ptr() as usize, home_p, 1).is_some());
        assert_eq!(shows(g + PAGE), Shows::Page { at: home_p, tile: true });

        // Whole-page decommit at `home_p` followed by re-mapping at `home_p` / NULL / VirtualAlloc.
        assert_eq!(VirtualFree(home_p as *mut c_void, PAGE, mem::MEM_DECOMMIT), 1);
        assert_eq!(shows(g + PAGE), Shows::Page { at: home_p, tile: true }, "GPU view lost home place on decommit");
        assert_eq!(MapTitlePhysicalPages(home_p as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_p.as_mut_ptr()) as usize, home_p);
        assert_eq!(shows(g + PAGE), Shows::Page { at: home_p, tile: true });
        assert_eq!(VirtualFree(home_p as *mut c_void, PAGE, mem::MEM_DECOMMIT), 1);
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p.as_mut_ptr()) as usize, home_p);
        assert_eq!(shows(g + PAGE), Shows::Page { at: home_p, tile: true });

        // Clean up R from `home_p + PAGE`.
        assert_eq!(MapTitlePhysicalPages((home_p + PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, home_p + PAGE);
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, blk1.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, blk2.as_mut_ptr()), 1);
    }
}

/// `VirtualFree(MEM_DECOMMIT)` on a page inside a paired GPU view must raise `gpu_view_map_gen`
/// and record the decommitted range after the OS decommit succeeds, and must NOT raise it when
/// the decommit is refused.
#[test]
fn decommit_in_gpu_view_raises_gpu_view_map_gen_after_os_decommit() {
    const SIZE: usize = 233 * PHYS_PAGE;
    const OFF: usize = 2 * PHYS_PAGE;
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        let gpu = reserve_watched(SIZE, 0x2040_2000, mem::PAGE_NOACCESS | 0x800) as usize;
        assert_ne!(gpu, 0);
        let cpu = cpu_view(SIZE, gpu);
        let va = gpu + OFF;
        assert_eq!(mirrors::source(va), Some(cpu + OFF));

        let mut n = 1usize;
        let mut p = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p.as_mut_ptr()), 1);
        assert_eq!(MapTitlePhysicalPages(va as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, va);
        std::ptr::write_volatile(va as *mut u32, 0xDEAD_BEEF);

        // Refused decommit (starting inside the reservation, running past its end) must leave
        // the mapped page and bytes untouched and log no range overlapping `[gpu, gpu + SIZE)`.
        let g_before_refused = gpu_view_map_gen();
        assert_eq!(VirtualFree(va as *mut c_void, SIZE, mem::MEM_DECOMMIT), 0);
        assert!(physical_page_at(va), "refused decommit dropped away.at[va]");
        assert_eq!(std::ptr::read_volatile(va as *const u32), 0xDEAD_BEEF);
        let refused_changes = gpu_view_map_changes(g_before_refused).expect("change log");
        assert!(
            !refused_changes.iter().any(|&(lo, hi)| lo < gpu + SIZE && hi > gpu),
            "refused decommit logged a change overlapping [{gpu:#x}, {:#x}): {refused_changes:x?}",
            gpu + SIZE
        );

        // Exact 64 KiB decommit: `note_mapping_range` must run AFTER `mem::VirtualFree` succeeds.
        let g0 = gpu_view_map_gen();
        let hook_ran = std::rc::Rc::new(std::cell::Cell::new(false));
        let hook_ran_cb = std::rc::Rc::clone(&hook_ran);
        {
            let _hook = set_after_plain_virtual_free_hook(move |freed, ok| {
                hook_ran_cb.set(true);
                assert_eq!(freed, va);
                assert_ne!(ok, 0);
                assert!(!committed_page(va), "OS decommit should already have run before hook");
                let mid = gpu_view_map_changes(g0).expect("change log during exact decommit");
                assert!(
                    !mid.iter().any(|&(lo, hi)| lo < va + PHYS_PAGE && hi > va),
                    "note_mapping_range ran before OS decommit returned: {mid:x?}"
                );
            });
            assert_eq!(VirtualFree(va as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        }
        assert!(hook_ran.get(), "after-plain-VirtualFree hook did not run for exact decommit");
        assert!(!physical_page_at(va));
        let changes = gpu_view_map_changes(g0).expect("change log must contain exact decommit");
        assert!(
            changes.iter().any(|&(lo, hi)| lo <= va && hi >= va + PHYS_PAGE),
            "gpu_view_map_changes({g0}) = {changes:x?} did not cover [{va:#x}, {:#x})",
            va + PHYS_PAGE
        );

        // Trimmed decommit (`64K + 4K` across two mapped pages): whole page 0 is decommitted,
        // page 1 stays mapped with its leading 4 KiB zeroed, and `note_mapping_range` logs
        // `[va2, va2 + PHYS_PAGE)` AFTER `mem::VirtualFree` succeeds.
        let va2 = gpu + 4 * PHYS_PAGE;
        let mut n2 = 2usize;
        let mut p2 = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n2, p2.as_mut_ptr()), 1);
        assert_eq!(MapTitlePhysicalPages(va2 as *mut c_void, 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, va2);
        std::ptr::write_volatile(va2 as *mut u32, 0xAAAA_0001);
        std::ptr::write_volatile((va2 + PHYS_PAGE) as *mut u32, 0xAAAA_0002);
        std::ptr::write_volatile((va2 + PHYS_PAGE + 0x1000) as *mut u32, 0xAAAA_0003);

        let g2 = gpu_view_map_gen();
        let trim_ran = std::rc::Rc::new(std::cell::Cell::new(false));
        let trim_ran_cb = std::rc::Rc::clone(&trim_ran);
        {
            let _hook = set_after_plain_virtual_free_hook(move |freed, ok| {
                trim_ran_cb.set(true);
                assert_eq!(freed, va2);
                assert_ne!(ok, 0);
                assert!(!committed_page(va2), "OS trimmed decommit should already have run before hook");
                let mid = gpu_view_map_changes(g2).expect("change log during trimmed decommit");
                assert!(
                    !mid.iter().any(|&(lo, hi)| lo < va2 + PHYS_PAGE && hi > va2),
                    "trimmed note_mapping_range ran before OS decommit returned: {mid:x?}"
                );
            });
            assert_eq!(VirtualFree(va2 as *mut c_void, PHYS_PAGE + 0x1000, mem::MEM_DECOMMIT), 1);
        }
        assert!(trim_ran.get(), "after-plain-VirtualFree hook did not run for trimmed decommit");
        assert!(!physical_page_at(va2), "trimmed decommit did not drop whole first page");
        assert!(physical_page_at(va2 + PHYS_PAGE), "trimmed decommit dropped cut second page");
        assert_eq!(std::ptr::read_volatile((va2 + PHYS_PAGE) as *const u32), 0);
        assert_eq!(std::ptr::read_volatile((va2 + PHYS_PAGE + 0x1000) as *const u32), 0xAAAA_0003);
        let trim_changes = gpu_view_map_changes(g2).expect("change log must contain trimmed decommit");
        assert!(
            trim_changes.iter().any(|&(lo, hi)| lo <= va2 && hi >= va2 + PHYS_PAGE),
            "gpu_view_map_changes({g2}) = {trim_changes:x?} did not cover [{va2:#x}, {:#x})",
            va2 + PHYS_PAGE
        );

        assert_eq!(VirtualFree(gpu as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(cpu as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, p2.as_mut_ptr()), 1);
    }
}

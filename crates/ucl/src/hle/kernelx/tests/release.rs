use super::*;

/// Freeing a physical-page block while foreign pages sit at its homes must evict every foreign
/// page back to its own home (including multi-page blocks via `commit_homes_ahead`) before
/// releasing the block, so reusing the block neither faults nor loses any foreign page's bytes.
#[test]
fn free_title_physical_pages_evicts_foreign_page_before_releasing_block() {
    const CHILD: &str = "UCL_TEST_FREE_BLOCK_EVICT_FOREIGN_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::release::free_title_physical_pages_evicts_foreign_page_before_releasing_block",
            CHILD,
            "FreeTitlePhysicalPages left stale away.at entry when releasing block",
        );
        return;
    }
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(false));

        // 1) Single-page block with foreign Q at Hp, followed by block reuse for R.
        let Some(p_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let Some(q_vec) = sparse_pages(1) else { child_skip("no sparse homes") };
        let (p, q) = (p_vec[0], q_vec[0]);
        let hp = page_home(p).unwrap();
        let x = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x != 0 && y != 0);

        let mut one_p = [p];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p.as_mut_ptr()) as usize, hp);
        std::ptr::write_volatile(hp as *mut u32, 0x1111_2222);
        let addrs = [x as *mut c_void, hp as *mut c_void];
        let mut sp = [p as u64, q as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);
        const PAT_Q: u32 = 0x5566_7788;
        std::ptr::write_volatile(hp as *mut u32, PAT_Q);

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, one_p.as_mut_ptr()), 1);

        let mut r = 0usize;
        for _ in 0..8 {
            let Some(cand) = sparse_pages(1) else { child_skip("no sparse homes") };
            if page_home(cand[0]) == Some(hp) {
                r = cand[0];
                break;
            }
        }
        assert_ne!(r, 0, "expected single-page allocation to reuse freed block Hp ({hp:#x})");

        let mut one_r = [r];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_r.as_mut_ptr()) as usize, hp);
        let mut one_q = [q];
        assert_eq!(MapTitlePhysicalPages(y as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q.as_mut_ptr()) as usize, y);
        assert_eq!(std::ptr::read_volatile(y as *const u32), PAT_Q, "Q lost its bytes when P's block was freed");

        // 2) Two-page block [P1, P2] with two foreign pages [Q1, Q2] at [HP1, HP2]: exercises
        //    `commit_homes_ahead`, evicts both pages, leaves `away.at`/`title`/`ready`/`gone`
        //    clean for the block, and preserves both patterns when mapped elsewhere.
        let Some(mut p2_vec) = sparse_pages(2) else { child_skip("no sparse homes") };
        let Some(q2_vec) = sparse_pages(2) else { child_skip("no sparse homes") };
        let (p1, p2) = (p2_vec[0], p2_vec[1]);
        let (q1, q2) = (q2_vec[0], q2_vec[1]);
        let hp1 = page_home(p1).unwrap();
        let hp2 = page_home(p2).unwrap();
        assert_eq!(hp2, hp1 + PHYS_PAGE);
        let x2 = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y2 = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x2 != 0 && y2 != 0);

        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, p2_vec.as_mut_ptr()) as usize, hp1);
        std::ptr::write_volatile(hp1 as *mut u32, 0xAAAA_0001);
        std::ptr::write_volatile(hp2 as *mut u32, 0xAAAA_0002);
        let addrs2 = [x2 as *mut c_void, (x2 + PHYS_PAGE) as *mut c_void, hp1 as *mut c_void, hp2 as *mut c_void];
        let mut sp2 = [p1 as u64, p2 as u64, q1 as u64, q2 as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs2.as_ptr(), 4, sp2.as_mut_ptr()), 1);
        const PAT_Q1: u32 = 0x1357_2468;
        const PAT_Q2: u32 = 0x2468_1357;
        std::ptr::write_volatile(hp1 as *mut u32, PAT_Q1);
        std::ptr::write_volatile(hp2 as *mut u32, PAT_Q2);

        let runs_before = HOME_RUNS.with(|c| c.get());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, p2_vec.as_mut_ptr()), 1);
        assert!(HOME_RUNS.with(|c| c.get()) > runs_before, "expected commit_homes_ahead for 2 foreign pages");
        {
            let g = AWAY.lock().unwrap();
            let a = g.as_ref().unwrap();
            assert!(a.at.range(hp1..hp1 + 2 * PHYS_PAGE).next().is_none(), "stale away.at in freed 2-page block");
            assert!(!a.title.contains(hp1) && !a.title.contains(hp2), "stale away.title in freed 2-page block");
            assert!(a.ready.is_empty() && a.gone.is_empty(), "away.ready/gone not drained after block free");
        }
        let mut map_q = [q1, q2];
        assert_eq!(MapTitlePhysicalPages(y2 as *mut c_void, 2, 0, mem::PAGE_READWRITE, map_q.as_mut_ptr()) as usize, y2);
        assert_eq!(std::ptr::read_volatile(y2 as *const u32), PAT_Q1);
        assert_eq!(std::ptr::read_volatile((y2 + PHYS_PAGE) as *const u32), PAT_Q2);
    }
}

/// `VirtualFree(MEM_RELEASE)` drops `away.at`/`away.page`, `own_home_tiles`, and lazy marks
/// (both `sparse_phys` and plain `phys`) without copying bytes home. Whole-page `MEM_DECOMMIT`
/// drops unmarked mapped pages without copying home while preserving lazily marked pages.
#[test]
fn virtual_free_release_drops_away_mappings_without_copying_home() {
    const CHILD: &str = "UCL_TEST_VFREE_RELEASE_DROP_AWAY_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::release::virtual_free_release_drops_away_mappings_without_copying_home",
            CHILD,
            "VirtualFree(MEM_RELEASE/MEM_DECOMMIT) left stale away.at/away.page, own_home_tiles, or lazy mark",
        );
        return;
    }
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        let Some(pages) = sparse_pages(5) else { child_skip("no sparse homes") };
        let (q1, q2, q2_plain, q3, q4) = (pages[0], pages[1], pages[2], pages[3], pages[4]);
        let hq1 = page_home(q1).unwrap();
        let hq3 = page_home(q3).unwrap();

        // 1) Committed page Q1 mapped in sparse reservation X1 + own_home_tile entry at X1,
        //    then VirtualFree(MEM_RELEASE).
        lazy::set_sparse_cpu_for_tests(Some(false));
        let x1 = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        let y1 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x1 != 0 && y1 != 0 && u.is_sparse(x1));
        let mut one1 = [q1];
        assert_eq!(MapTitlePhysicalPages(x1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, x1);
        std::ptr::write_volatile(x1 as *mut u32, 0xAABB_CCDD);
        assert!(!committed_page(hq1));
        AWAY.lock().unwrap().as_mut().unwrap().add_own_home_tiles(x1, x1 + PHYS_PAGE);
        assert!(AWAY.lock().unwrap().as_ref().unwrap().has_own_home_tile(x1));

        assert_eq!(VirtualFree(x1 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(!committed_page(hq1), "MEM_RELEASE must drop without copying bytes home");
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&x1) || a.page.contains_key(&q1)),
            "MEM_RELEASE left stale away.at/away.page entry for X1"
        );
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.has_own_home_tile(x1)),
            "MEM_RELEASE left stale own_home_tiles entry for X1"
        );
        assert_eq!(MapTitlePhysicalPages(y1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, y1);
        assert_eq!(std::ptr::read_volatile(y1 as *const u32), 0);

        // 2a) Lazily marked page Q2 in sparse reservation X2 (`sparse_phys`), then MEM_RELEASE.
        lazy::set_sparse_cpu_for_tests(Some(true));
        let x2 = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert!(x2 != 0 && u.is_sparse(x2));
        let mut one2 = [q2];
        assert_eq!(MapTitlePhysicalPages(x2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one2.as_mut_ptr()) as usize, x2);
        assert!(lazy::is_marked(x2));
        assert_eq!(VirtualFree(x2 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::is_marked(x2), "MEM_RELEASE left stale sparse_phys mark on X2");
        assert!(!AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&x2) || a.page.contains_key(&q2)));

        // 2b) Never-used lazily marked page Q2_plain in a plain reservation (`phys` set), then
        //     MEM_RELEASE: `forget_title_mappings` must clear the `phys` mark (not `unmark_sparse_all`).
        let x2p = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x2p != 0 && !u.is_sparse(x2p));
        let mut one2p = [q2_plain];
        assert_eq!(MapTitlePhysicalPages(x2p as *mut c_void, 1, 0, mem::PAGE_READWRITE, one2p.as_mut_ptr()) as usize, x2p);
        assert!(lazy::is_marked(x2p) && lazy::phys_any(x2p, PHYS_PAGE) && !lazy::sparse_is_marked(x2p));
        assert_eq!(VirtualFree(x2p as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(!lazy::is_marked(x2p) && !lazy::phys_any(x2p, PHYS_PAGE), "MEM_RELEASE left stale lazy::phys mark on plain reservation");
        assert!(!AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&x2p) || a.page.contains_key(&q2_plain)));

        // 3a) Whole-page MEM_DECOMMIT of a committed/unmarked mapped page Q3 drops away.at/page/title
        //     without copying home.
        lazy::set_sparse_cpu_for_tests(Some(false));
        let x3 = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert!(x3 != 0 && u.is_sparse(x3));
        let mut one3 = [q3];
        assert_eq!(MapTitlePhysicalPages(x3 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one3.as_mut_ptr()) as usize, x3);
        std::ptr::write_volatile(x3 as *mut u32, 0xCAFE_1234);
        assert_eq!(VirtualFree(x3 as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        assert!(!committed_page(hq3), "MEM_DECOMMIT must drop without copying bytes home");
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&x3) || a.page.contains_key(&q3) || a.title.contains(x3)),
            "whole-page MEM_DECOMMIT left stale away.at/page/title for unmarked page X3"
        );

        // 3b) Whole-page MEM_DECOMMIT of a lazily marked mapped page Q4 preserves away.at/page
        //     and its lazy mark.
        lazy::set_sparse_cpu_for_tests(Some(true));
        let x4 = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert!(x4 != 0 && u.is_sparse(x4));
        let mut one4 = [q4];
        assert_eq!(MapTitlePhysicalPages(x4 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one4.as_mut_ptr()) as usize, x4);
        assert!(lazy::is_marked(x4));
        assert_eq!(VirtualFree(x4 as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        assert!(lazy::is_marked(x4), "MEM_DECOMMIT must preserve lazy mark on marked page X4");
        assert!(
            AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.get(&x4) == Some(&q4)),
            "MEM_DECOMMIT must preserve away.at for lazily marked page X4"
        );
        assert_eq!(VirtualFree(x3 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(x4 as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Plain graphics reservations must drop `GRAPHICS_RESERVATIONS`, `TITLE_REGIONS`, `away.at`/
/// `away.page`, and lazy marks BEFORE `mem::VirtualFree` frees the address so a concurrent
/// reservation+mapping reusing the same address is never wiped; fixed-address plain
/// reservations must drop `away.at` through both `VirtualFree` and `VirtualFreeEx`.
#[test]
fn virtual_free_plain_graphics_fixed_and_ex_drop_away_before_os_free() {
    const CHILD: &str = "UCL_TEST_VFREE_PLAIN_GRAPHICS_FIXED_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::release::virtual_free_plain_graphics_fixed_and_ex_drop_away_before_os_free",
            CHILD,
            "plain graphics / fixed-address / VirtualFreeEx release left or clobbered away.at",
        );
        return;
    }
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        let Some(pages) = sparse_pages(5) else {
            child_skip("no sparse homes");
        };
        let (q_lazy, q_used, q_reused, q_fixed1, q_fixed2) = (pages[0], pages[1], pages[2], pages[3], pages[4]);

        // 1) Plain graphics reservation (fallback path): verify bookkeeping is gone BEFORE
        //    `mem::VirtualFree` returns, and a new reservation + lazy mapping reusing the exact
        //    same address inside the post-OS-free window survives `VirtualFree` returning.
        //    Retry a few times if another thread grabs the freed address; never pass silently.
        let mut part1_reused = false;
        for _ in 0..4 {
            let gfx = reserve_watched(2 * PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
            assert!(gfx != 0 && in_graphics_reservation(gfx) && !u.is_sparse(gfx));
            note_title_region(gfx, 2 * PHYS_PAGE, TitleRegionKind::GpuFallback);
            let mut two = [q_lazy, q_used];
            assert_eq!(MapTitlePhysicalPages(gfx as *mut c_void, 2, 0, mem::PAGE_READWRITE, two.as_mut_ptr()) as usize, gfx);
            assert!(lazy::is_marked(gfx));
            std::ptr::write_volatile((gfx + PHYS_PAGE) as *mut u32, 0x1234_5678);
            assert!(!lazy::is_marked(gfx + PHYS_PAGE));

            let hook_ran = std::rc::Rc::new(std::cell::Cell::new(false));
            let hook_ran_cb = std::rc::Rc::clone(&hook_ran);
            let reused_ok = std::rc::Rc::new(std::cell::Cell::new(false));
            let reused_ok_cb = std::rc::Rc::clone(&reused_ok);
            {
                let _hook = set_after_plain_virtual_free_hook(move |freed_addr, ok| {
                    assert_eq!(freed_addr, gfx);
                    assert_ne!(ok, 0);
                    hook_ran_cb.set(true);
                    // Old mappings, lazy mark, and reservation entries must ALREADY be gone.
                    assert!(!in_graphics_reservation(gfx), "GRAPHICS_RESERVATIONS still held released address after OS free");
                    assert!(!TITLE_REGIONS.lock().unwrap().contains_key(&gfx), "TITLE_REGIONS still held released address after OS free");
                    assert!(!lazy::is_marked(gfx), "lazy mark still present after OS free");
                    assert!(
                        !AWAY.lock().unwrap().as_ref().is_some_and(|a| {
                            a.at.contains_key(&gfx)
                                || a.at.contains_key(&(gfx + PHYS_PAGE))
                                || a.page.contains_key(&q_lazy)
                                || a.page.contains_key(&q_used)
                        }),
                        "away.at/away.page still held old graphics mappings after OS free"
                    );
                    // Simulate another thread immediately reserving the same address and mapping a fresh page.
                    let again = mem::VirtualAlloc(
                        gfx as *const c_void,
                        PHYS_PAGE,
                        mem::MEM_RESERVE | MEM_WRITE_WATCH,
                        mem::PAGE_READWRITE,
                    ) as usize;
                    if again == gfx {
                        GRAPHICS_RESERVATIONS.lock().unwrap().insert(gfx, PHYS_PAGE);
                        GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
                        note_title_region(gfx, PHYS_PAGE, TitleRegionKind::GpuFallback);
                        let mut one_new = [q_reused];
                        assert_eq!(
                            MapTitlePhysicalPages(gfx as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_new.as_mut_ptr()) as usize,
                            gfx
                        );
                        assert!(lazy::is_marked(gfx));
                        reused_ok_cb.set(true);
                    }
                });
                assert_eq!(VirtualFree(gfx as *mut c_void, 0, mem::MEM_RELEASE), 1);
            }
            assert!(hook_ran.get(), "after-OS-free hook did not run");
            if reused_ok.get() {
                assert!(in_graphics_reservation(gfx), "VirtualFree clobbered reused GRAPHICS_RESERVATIONS entry");
                assert!(TITLE_REGIONS.lock().unwrap().contains_key(&gfx), "VirtualFree clobbered reused TITLE_REGIONS entry");
                assert!(lazy::is_marked(gfx), "VirtualFree clobbered reused lazy mark");
                assert!(
                    AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.get(&gfx) == Some(&q_reused) && a.page.get(&q_reused) == Some(&gfx)),
                    "VirtualFree clobbered reused away.at/away.page entry"
                );
                assert_eq!(VirtualFree(gfx as *mut c_void, 0, mem::MEM_RELEASE), 1);
                part1_reused = true;
                break;
            }
        }

        // 1b) Refused plain MEM_RELEASE (non-base address) must restore both GRAPHICS_RESERVATIONS
        //     and TITLE_REGIONS entries.
        let host = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(host, 0);
        let non_base = host + PHYS_PAGE;
        GRAPHICS_RESERVATIONS.lock().unwrap().insert(non_base, PHYS_PAGE);
        GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
        note_title_region(non_base, PHYS_PAGE, TitleRegionKind::GpuFallback);
        assert_eq!(VirtualFree(non_base as *mut c_void, 0, mem::MEM_RELEASE), 0);
        assert!(in_graphics_reservation(non_base), "refused release did not restore GRAPHICS_RESERVATIONS");
        assert!(TITLE_REGIONS.lock().unwrap().contains_key(&non_base), "refused release did not restore TITLE_REGIONS");
        GRAPHICS_RESERVATIONS.lock().unwrap().remove(&non_base);
        GRAPHICS_RESERVATIONS_GEN.fetch_add(1, Ordering::Release);
        forget_title_region(non_base);
        assert_eq!(mem::VirtualFree(host as *mut c_void, 0, mem::MEM_RELEASE), 1);

        // 2) Fixed-address plain reservations (in TITLE_REGIONS only, not GRAPHICS_RESERVATIONS)
        //    released via both `VirtualFree` and `VirtualFreeEx`.
        let dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        for (use_ex, q) in [(false, q_fixed1), (true, q_fixed2)] {
            let probe = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
            assert!(!probe.is_null());
            assert_ne!(mem::VirtualFree(probe, 0, mem::MEM_RELEASE), 0);
            let fixed = VirtualAlloc(probe, PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
            assert_eq!(fixed, probe as usize);
            assert!(!u.is_sparse(fixed) && !in_graphics_reservation(fixed));
            assert!(TITLE_REGIONS.lock().unwrap().contains_key(&fixed));

            let mut one = [q];
            assert_eq!(MapTitlePhysicalPages(fixed as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, fixed);
            std::ptr::write_volatile(fixed as *mut u32, 0xDEAD_BEEF);
            let ok = if use_ex {
                VirtualFreeEx(thr::GetCurrentProcess(), fixed as *mut c_void, 0, mem::MEM_RELEASE)
            } else {
                VirtualFree(fixed as *mut c_void, 0, mem::MEM_RELEASE)
            };
            assert_eq!(ok, 1);
            assert!(
                !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&fixed) || a.page.contains_key(&q)),
                "use_ex={use_ex}: fixed-address release left stale away.at/away.page"
            );
            // Remapping Q elsewhere must not fault reading the released fixed address.
            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, dst);
            assert_eq!(std::ptr::read_volatile(dst as *const u32), 0);
            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        }
        if !part1_reused {
            child_skip("freed graphics address not handed out again");
        }
    }
}

/// `placeholders::free` must drop `away.at`/`away.page` for `MEM_RELEASE`,
/// `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` of a replaced region, and `MEM_DECOMMIT` so later
/// remaps of the page (or re-replacing the placeholder for another page) never fault.
#[test]
fn virtual_free_placeholder_paths_drop_away_mappings() {
    const CHILD: &str = "UCL_TEST_VFREE_PLACEHOLDER_DROP_AWAY_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::release::virtual_free_placeholder_paths_drop_away_mappings",
            CHILD,
            "placeholders::free left stale away.at/away.page entry",
        );
        return;
    }
    unsafe {
        const RESERVE_PLACEHOLDER: u32 = 0x40000;
        const REPLACE_PLACEHOLDER: u32 = 0x4000;
        const PRESERVE: u32 = mem::MEM_RELEASE | 2;
        const GRAIN: usize = crate::gpu::uma::GRAIN;

        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(false));
        let Some(pages) = sparse_pages(4) else {
            child_skip("no sparse homes");
        };
        let (q_rel, q_pres, q_dec, r_reuse) = (pages[0], pages[1], pages[2], pages[3]);
        let dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);

        // 1) Replaced placeholder -> map Q -> write -> MEM_RELEASE -> map Q elsewhere.
        let p1 = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        assert_ne!(p1, 0);
        assert_eq!(VirtualAlloc(p1 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, p1);
        let mut one_rel = [q_rel];
        assert_eq!(MapTitlePhysicalPages(p1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_rel.as_mut_ptr()) as usize, p1);
        std::ptr::write_volatile(p1 as *mut u32, 0x1111_AAAA);
        assert_eq!(VirtualFree(p1 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&p1) || a.page.contains_key(&q_rel)),
            "placeholder MEM_RELEASE left stale away.at/away.page"
        );
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_rel.as_mut_ptr()) as usize, dst);
        assert_eq!(std::ptr::read_volatile(dst as *const u32), 0);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);

        // 2) Replaced placeholder -> map Q -> write -> MEM_RELEASE | PRESERVE -> map Q
        //    elsewhere AND replace again + map R at the same placeholder address.
        let p2 = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        assert_ne!(p2, 0);
        assert_eq!(VirtualAlloc(p2 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, p2);
        let mut one_pres = [q_pres];
        assert_eq!(MapTitlePhysicalPages(p2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_pres.as_mut_ptr()) as usize, p2);
        std::ptr::write_volatile(p2 as *mut u32, 0x2222_BBBB);
        assert_eq!(VirtualFree(p2 as *mut c_void, GRAIN, PRESERVE), 1);
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&p2) || a.page.contains_key(&q_pres)),
            "placeholder PRESERVE left stale away.at/away.page"
        );
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_pres.as_mut_ptr()) as usize, dst);
        assert_eq!(std::ptr::read_volatile(dst as *const u32), 0);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
        assert_eq!(VirtualAlloc(p2 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, p2);
        let mut one_r = [r_reuse];
        assert_eq!(MapTitlePhysicalPages(p2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_r.as_mut_ptr()) as usize, p2);
        std::ptr::write_volatile(p2 as *mut u32, 0x3333_CCCC);
        assert_eq!(VirtualFree(p2 as *mut c_void, 0, mem::MEM_RELEASE), 1);

        // 3) Replaced placeholder -> map Q -> write -> MEM_DECOMMIT -> map Q elsewhere.
        let p3 = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        assert_ne!(p3, 0);
        assert_eq!(VirtualAlloc(p3 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, p3);
        let mut one_dec = [q_dec];
        assert_eq!(MapTitlePhysicalPages(p3 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_dec.as_mut_ptr()) as usize, p3);
        std::ptr::write_volatile(p3 as *mut u32, 0x4444_DDDD);
        assert_eq!(VirtualFree(p3 as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 1);
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.at.contains_key(&p3) || a.page.contains_key(&q_dec)),
            "placeholder MEM_DECOMMIT left stale away.at/away.page"
        );
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_dec.as_mut_ptr()) as usize, dst);
        assert_eq!(std::ptr::read_volatile(dst as *const u32), 0);
        assert_eq!(VirtualFree(p3 as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Releasing plain `TITLE_REGIONS`-only memory must NOT go through `sparse::source_release`
/// (`KEPT_GOING`) or walk `PHYS_BLOCKS` (`log_if_phys_home_free`), while still dropping any
/// `away.at` / GPU-view mappings, and graphics reservations still skip `PHYS_BLOCKS` while
/// notifying `source_release`.
#[test]
fn plain_release_skips_sparse_source_release_and_phys_home_scan() {
    run_child_test(
        "hle::kernelx::tests::release::plain_release_skips_sparse_source_release_and_phys_home_scan_child",
        "UCL_TEST_PLAIN_RELEASE_ROUTE",
        "plain release route / PHYS_BLOCKS scan",
    );
}

#[test]
fn plain_release_skips_sparse_source_release_and_phys_home_scan_child() {
    if std::env::var_os("UCL_TEST_PLAIN_RELEASE_ROUTE").is_none() {
        return;
    }
    use mirrors::{apply_batches, shows, Shows, PAGE};
    let g = 0x72C0_0000_0000usize;
    let null = std::ptr::null_mut();
    let kept = || KEPT_GOING.with(|s| s.take());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let [pa, pb] = pages;

        // Enable `mirrors::any_mapped()` by showing `pa` in a paired view.
        let cv = cpu_view(8 * PAGE, g);
        let gfx = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert_ne!(gfx, 0);
        let mut one_a = [pa];
        assert_eq!(MapTitlePhysicalPages(gfx as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_a.as_mut_ptr()) as usize, gfx);
        *(gfx as *mut u32) = 0x1111_2222;
        let ranges = [[0, 0, 1]];
        assert!(apply_batches(1, [batch(g + PAGE, &ranges)].as_ptr() as usize, gfx, 1).is_some());
        assert_eq!(shows(g + PAGE), Shows::Page { at: gfx, tile: true });

        // 1) Plain `VirtualAlloc` (`TITLE_REGIONS`-only) released via `VirtualFree` and
        // `VirtualFreeEx`: must NOT enter `source_part`/`KEPT_GOING` and must NOT scan `PHYS_BLOCKS`.
        let plain1 = VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
        let plain2 = VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
        assert!(!plain1.is_null() && !plain2.is_null());
        assert!(TITLE_REGIONS.lock().unwrap().contains_key(&(plain1 as usize)));
        assert!(!GRAPHICS_RESERVATIONS.lock().unwrap().contains_key(&(plain1 as usize)));

        kept();
        let scans0 = PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed);
        assert_eq!(VirtualFree(plain1, 0, mem::MEM_RELEASE), 1);
        assert!(kept().is_empty(), "plain VirtualFree entered source_release");
        assert_eq!(PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed), scans0, "plain VirtualFree scanned PHYS_BLOCKS");

        assert_eq!(VirtualFreeEx(thr::GetCurrentProcess(), plain2, 0, mem::MEM_RELEASE), 1);
        assert!(kept().is_empty(), "plain VirtualFreeEx entered source_release");
        assert_eq!(PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed), scans0, "plain VirtualFreeEx scanned PHYS_BLOCKS");

        // 2) `TITLE_REGIONS`-only reservation with a mapped physical page shown via `apply_batches`:
        // releasing it still skips `KEPT_GOING` and `PHYS_BLOCKS`, yet drops `away.at` and
        // clears `shows` to `Nothing`.
        let plain_res = VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(plain_res, 0);
        assert!(TITLE_REGIONS.lock().unwrap().contains_key(&plain_res));
        assert!(!GRAPHICS_RESERVATIONS.lock().unwrap().contains_key(&plain_res));
        let mut one_b = [pb];
        assert_eq!(MapTitlePhysicalPages(plain_res as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_b.as_mut_ptr()) as usize, plain_res);
        *(plain_res as *mut u32) = 0x3333_4444;
        assert!(apply_batches(1, [batch(g + 2 * PAGE, &ranges)].as_ptr() as usize, plain_res, 1).is_some());
        assert_eq!(shows(g + 2 * PAGE), Shows::Page { at: plain_res, tile: false });
        kept();
        assert_eq!(VirtualFree(plain_res as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(kept().is_empty(), "TITLE_REGIONS-only release entered source_release");
        assert_eq!(PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed), scans0, "TITLE_REGIONS-only release scanned PHYS_BLOCKS");
        assert!(!physical_page_at(plain_res), "away.at survived plain release");
        assert_eq!(shows(g + 2 * PAGE), Shows::Nothing, "GPU view still pointed at released plain region");

        // 3) Control: graphics reservation release still reports to `KEPT_GOING`, yet skips `PHYS_BLOCKS`.
        kept();
        assert_eq!(VirtualFree(gfx as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(kept(), vec![(gfx, PAGE, true)], "graphics release must still notify source_release");
        assert_eq!(PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed), scans0, "graphics release scanned PHYS_BLOCKS");

        // 4) Control: untracked raw reservation release still reaches `log_if_phys_home_free`.
        let raw = mem::VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        assert!(!raw.is_null());
        assert_eq!(VirtualFree(raw, 0, mem::MEM_RELEASE), 1);
        assert_eq!(PHYS_HOME_FREE_SCANS.load(Ordering::Relaxed), scans0 + 1, "untracked release did not check PHYS_BLOCKS");

        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(null, 2, pages.as_mut_ptr()), 1);
    }
}

/// `placeholders::free` must lock `AWAY` before `REGIONS` (never wait on `AWAY` while holding
/// `REGIONS`): while another thread holds `AWAY` in `FreeTitlePhysicalPages`, a placeholder
/// `MEM_DECOMMIT`, `PRESERVE`, or `MEM_RELEASE` must not block unrelated `VirtualAlloc` commits.
#[test]
fn placeholders_free_does_not_hold_regions_while_waiting_for_away() {
    run_child_test(
        "hle::kernelx::tests::release::placeholders_free_does_not_hold_regions_while_waiting_for_away_child",
        "UCL_TEST_PH_LOCK_ORDER",
        "placeholders::free AWAY->REGIONS lock order",
    );
}

#[test]
fn placeholders_free_does_not_hold_regions_while_waiting_for_away_child() {
    if std::env::var_os("UCL_TEST_PH_LOCK_ORDER").is_none() {
        return;
    }
    const RESERVE_PLACEHOLDER: u32 = 0x40000;
    const REPLACE_PLACEHOLDER: u32 = 0x4000;
    const PRESERVE: u32 = mem::MEM_RELEASE | 2;
    const GRAIN: usize = crate::gpu::uma::GRAIN;

    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);

        // Prepare three replaced, committed placeholder regions (one per free mode), one
        // unreplaced 2*GRAIN placeholder to verify split/coalesce/release never take AWAY,
        // and two split 2*GRAIN placeholders whose second halves test racing release/preserve.
        let mut phs = [0usize; 3];
        for slot in &mut phs {
            let p = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS);
            assert!(!p.is_null());
            assert_eq!(VirtualAlloc(p, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER | mem::MEM_COMMIT, mem::PAGE_READWRITE), p);
            *slot = p as usize;
        }
        let unrep = VirtualAlloc(std::ptr::null(), 2 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        assert_ne!(unrep, 0);
        let b1 = VirtualAlloc(std::ptr::null(), 2 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        let b2 = VirtualAlloc(std::ptr::null(), 2 * GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
        assert!(b1 != 0 && b2 != 0);
        assert_eq!(VirtualFree(b1 as *mut c_void, GRAIN, PRESERVE), 1);
        assert_eq!(VirtualFree(b2 as *mut c_void, GRAIN, PRESERVE), 1);
        let (p1, p2) = (b1 + GRAIN, b2 + GRAIN);
        assert_eq!(VirtualAlloc(p1 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, p1);
        assert_eq!(VirtualAlloc(p2 as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, p2);

        let plain = VirtualAlloc(std::ptr::null(), 4 * 0x1000, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(plain, 0);

        let modes = [
            ("MEM_DECOMMIT", phs[0], GRAIN, mem::MEM_DECOMMIT),
            ("PRESERVE", phs[1], GRAIN, PRESERVE),
            ("MEM_RELEASE", phs[2], 0usize, mem::MEM_RELEASE),
        ];
        let waiters = std::rc::Rc::new(std::cell::RefCell::new(Vec::<std::thread::JoinHandle<BOOL>>::new()));
        let race_rel = std::rc::Rc::new(std::cell::RefCell::new(Vec::<std::thread::JoinHandle<BOOL>>::new()));
        let race_pres = std::rc::Rc::new(std::cell::RefCell::new(Vec::<std::thread::JoinHandle<(BOOL, u32)>>::new()));
        let w_hook = waiters.clone();
        let rr_hook = race_rel.clone();
        let rp_hook = race_pres.clone();

        BEFORE_BLOCKS_GO.set(Some(Box::new(move || {
            // 1) Each replaced-region free mode must reach `AWAY_WAITS` without holding REGIONS.
            for (i, &(label, ph_addr, sz, fl)) in modes.iter().enumerate() {
                let waits_before = placeholders::AWAY_WAITS.load(Ordering::SeqCst);
                let b = std::thread::spawn(move || VirtualFree(ph_addr as *mut c_void, sz, fl));
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while placeholders::AWAY_WAITS.load(Ordering::SeqCst) == waits_before {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "placeholders::free({label}) did not reach AWAY.lock()"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                let c_addr = plain + i * 0x1000;
                let (c_done_tx, c_done_rx) = std::sync::mpsc::channel();
                let c = std::thread::spawn(move || {
                    let ptr = VirtualAlloc(c_addr as *const c_void, 0x1000, mem::MEM_COMMIT, mem::PAGE_READWRITE);
                    let _ = c_done_tx.send(!ptr.is_null());
                });
                let ok = c_done_rx
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .unwrap_or_else(|_| panic!("unrelated VirtualAlloc blocked on REGIONS while placeholders::free({label}) waited for AWAY"));
                assert!(ok, "unrelated VirtualAlloc failed during {label}");
                c.join().unwrap();
                w_hook.borrow_mut().push(b);
            }

            // 2) Splits, coalesces, and releasing an unreplaced placeholder never need AWAY.
            let (u_tx, u_rx) = std::sync::mpsc::channel();
            let u_thr = std::thread::spawn(move || {
                let s_ok = VirtualFree(unrep as *mut c_void, GRAIN, PRESERVE);
                let c_ok = VirtualFree(unrep as *mut c_void, 2 * GRAIN, mem::MEM_RELEASE | 1);
                let r_ok = VirtualFree(unrep as *mut c_void, 0, mem::MEM_RELEASE);
                let _ = u_tx.send((s_ok, c_ok, r_ok));
            });
            let (s_ok, c_ok, r_ok) = u_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("unreplaced placeholder split/coalesce/release blocked on AWAY");
            assert_eq!((s_ok, c_ok, r_ok), (1, 1, 1));
            u_thr.join().unwrap();

            // 3) Racing double MEM_RELEASE on `p1` and double PRESERVE on `p2`: all four
            //    reach AWAY before the hook returns, testing the second REGIONS re-check and
            //    the restart when a region became a placeholder during the wait.
            let base_waits = placeholders::AWAY_WAITS.load(Ordering::SeqCst);
            for _ in 0..2 {
                rr_hook.borrow_mut().push(std::thread::spawn(move || VirtualFree(p1 as *mut c_void, 0, mem::MEM_RELEASE)));
                rp_hook.borrow_mut().push(std::thread::spawn(move || {
                    fnd::SetLastError(0);
                    let ok = VirtualFree(p2 as *mut c_void, GRAIN, PRESERVE);
                    (ok, fnd::GetLastError())
                }));
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while placeholders::AWAY_WAITS.load(Ordering::SeqCst) < base_waits + 4 {
                assert!(std::time::Instant::now() < deadline, "racing placeholder frees did not reach AWAY");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        })));

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        assert_eq!(waiters.borrow().len(), 3, "BEFORE_BLOCKS_GO hook did not run");
        for (i, b) in waiters.borrow_mut().drain(..).enumerate() {
            assert_eq!(b.join().unwrap(), 1, "placeholder free mode {} failed", modes[i].0);
        }
        let rel_res: Vec<BOOL> = race_rel.borrow_mut().drain(..).map(|h| h.join().unwrap()).collect();
        assert_eq!(rel_res.iter().filter(|&&r| r == 1).count(), 1, "expected 1 success from racing MEM_RELEASE, got {rel_res:?}");
        assert_eq!(rel_res.iter().filter(|&&r| r == 0).count(), 1, "expected 1 refusal from racing MEM_RELEASE, got {rel_res:?}");

        let pres_res: Vec<(BOOL, u32)> = race_pres.borrow_mut().drain(..).map(|h| h.join().unwrap()).collect();
        assert_eq!(pres_res.iter().filter(|&&(r, _)| r == 1).count(), 1, "expected 1 success from racing PRESERVE, got {pres_res:?}");
        let failed_pres: Vec<u32> = pres_res.iter().filter(|&&(r, _)| r == 0).map(|&(_, e)| e).collect();
        assert_eq!(failed_pres, vec![fnd::ERROR_INVALID_ADDRESS], "racing second PRESERVE must fail with ERROR_INVALID_ADDRESS");

        // Confirm REGIONS is not poisoned and `b2` can coalesce and release cleanly.
        assert!(!VirtualAlloc((plain + 3 * 0x1000) as *const c_void, 0x1000, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        assert_eq!(VirtualFree(b2 as *mut c_void, 2 * GRAIN, mem::MEM_RELEASE | 1), 1);
        assert_eq!(VirtualFree(b2 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(b1 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(phs[0] as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(phs[1] as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(VirtualFree(plain as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Releasing or preserving a replaced placeholder holding a never-touched lazy physical page
/// must run `sparse::decommitted` BEFORE `forget_title_mappings_locked` removes the lazy mark
/// so no concurrent landing or scan under `STATE` can touch an unmarked reserved page.
#[test]
fn placeholder_release_keeps_lazy_marks_until_tiles_have_holes() {
    run_child_test(
        "hle::kernelx::tests::release::placeholder_release_keeps_lazy_marks_until_tiles_have_holes_child",
        "UCL_TEST_PH_LAZY_ORDER",
        "placeholder release/PRESERVE removed lazy mark before sparse::decommitted",
    );
}

#[test]
fn placeholder_release_keeps_lazy_marks_until_tiles_have_holes_child() {
    if std::env::var_os("UCL_TEST_PH_LAZY_ORDER").is_none() {
        return;
    }
    const RESERVE_PLACEHOLDER: u32 = 0x40000;
    const REPLACE_PLACEHOLDER: u32 = 0x4000;
    const PRESERVE: u32 = mem::MEM_RELEASE | 2;
    const GRAIN: usize = crate::gpu::uma::GRAIN;
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(true));

        for &(label, flags, sz) in &[
            ("MEM_RELEASE", mem::MEM_RELEASE, 0usize),
            ("PRESERVE", PRESERVE, GRAIN),
        ] {
            let Some(mut pages) = sparse_pages(1) else {
                child_skip("no sparse homes");
            };
            let ph = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
            assert_ne!(ph, 0);
            assert_eq!(VirtualAlloc(ph as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, ph);
            assert_eq!(MapTitlePhysicalPages(ph as *mut c_void, 1, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize, ph);
            assert!(lazy::is_marked(ph), "{label}: mapped never-used page must be lazily marked");
            assert!(!committed_page(ph), "{label}: mapped never-used page must remain MEM_RESERVE");

            let saw_ph = std::rc::Rc::new(std::cell::Cell::new(false));
            let safe_at_decommit = std::rc::Rc::new(std::cell::Cell::new(false));
            let saw_cb = std::rc::Rc::clone(&saw_ph);
            let safe_cb = std::rc::Rc::clone(&safe_at_decommit);
            crate::hle::d3d12x::sparse::set_before_decommitted_hook(Some(Box::new(move |a, n| {
                if a <= ph && ph < a.saturating_add(n) {
                    saw_cb.set(true);
                    safe_cb.set(lazy::uncommitted(ph) || committed_page(ph));
                }
            })));
            let ok = VirtualFree(ph as *mut c_void, sz, flags);
            crate::hle::d3d12x::sparse::set_before_decommitted_hook(None);

            assert_eq!(ok, 1, "{label}: VirtualFree failed");
            assert!(saw_ph.get(), "{label}: sparse::decommitted did not run for placeholder range");
            assert!(
                safe_at_decommit.get(),
                "{label}: lazy mark was removed before sparse::decommitted ran (reserved page exposed to STATE landing)"
            );
            assert!(!lazy::is_marked(ph), "{label}: lazy mark must be cleared after release/PRESERVE");
            assert!(!physical_page_at(ph), "{label}: away.at must be cleared after release/PRESERVE");
            if flags == PRESERVE {
                assert_eq!(VirtualFree(ph as *mut c_void, 0, mem::MEM_RELEASE), 1);
            }
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        }
    }
}

/// Plain `VirtualFree` calls that Windows refuses (decommit past end of reservation / across
/// two neighbouring reservations, or release/decommit with extra flag bits) must leave AWAY
/// entries, lazy marks, and mapped bytes untouched.
#[test]
fn plain_virtual_free_refused_by_windows_leaves_away_and_bytes_untouched() {
    run_child_test(
        "hle::kernelx::tests::release::plain_virtual_free_refused_by_windows_leaves_away_and_bytes_untouched_child",
        "UCL_TEST_PLAIN_REFUSED",
        "refused plain VirtualFree leaves AWAY and bytes untouched",
    );
}

#[test]
fn plain_virtual_free_refused_by_windows_leaves_away_and_bytes_untouched_child() {
    if std::env::var_os("UCL_TEST_PLAIN_REFUSED").is_none() {
        return;
    }
    const SUB: usize = 0x1000;
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        // Helper: reserve two adjacent plain reservations `a` (2*64K) and `b = a + 2*64K` (64K).
        let reserve_pair = || -> Option<(usize, usize)> {
            for _ in 0..8 {
                let probe = mem::VirtualAlloc(std::ptr::null(), 3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                if probe.is_null() {
                    return None;
                }
                let base = probe as usize;
                assert_eq!(mem::VirtualFree(probe, 0, mem::MEM_RELEASE), 1);
                let a = VirtualAlloc(base as *const c_void, 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                if a != base {
                    if a != 0 {
                        let _ = VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                    continue;
                }
                let b = VirtualAlloc((base + 2 * PHYS_PAGE) as *const c_void, PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                if b == base + 2 * PHYS_PAGE {
                    return Some((a, b));
                }
                let _ = VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE);
                if b != 0 {
                    let _ = VirtualFree(b as *mut c_void, 0, mem::MEM_RELEASE);
                }
            }
            None
        };

        let Some((a1, b1)) = reserve_pair() else {
            child_skip("could not reserve adjacent plain pair");
        };
        assert_eq!(VirtualAlloc(a1 as *const c_void, 2 * PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, a1);
        std::ptr::write_volatile(a1 as *mut u32, 0xA1A1_A1A1);

        let mut n = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let [q1, q2, p_lazy] = pages;

        // 1) Cross-reservation whole decommit `[a1, a1 + 3*64K)` fails cleanly and keeps B1 mapped.
        let mut one_q1 = [q1];
        assert_eq!(MapTitlePhysicalPages(b1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q1.as_mut_ptr()) as usize, b1);
        for k in 0..16usize {
            std::ptr::write_volatile((b1 + k * SUB) as *mut u32, 0xB100_0000 | k as u32);
        }
        assert_eq!(VirtualFree(a1 as *mut c_void, 3 * PHYS_PAGE, mem::MEM_DECOMMIT), 0);
        assert_eq!(VirtualFree((a1 + PHYS_PAGE) as *mut c_void, 2 * PHYS_PAGE, mem::MEM_DECOMMIT), 0);
        assert!(physical_page_at(b1), "refused cross-reservation decommit dropped away.at[b1]");
        assert_eq!(std::ptr::read_volatile(a1 as *const u32), 0xA1A1_A1A1);
        let dst = VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q1.as_mut_ptr()) as usize, dst);
        for k in 0..16usize {
            assert_eq!(std::ptr::read_volatile((dst + k * SUB) as *const u32), 0xB100_0000 | k as u32);
        }

        // 2) Cross-reservation cut decommit `[a2, a2 + 2*64K + 4K)` must fail (not trim & succeed)
        //    and must leave A2 committed and B2's first 4 KiB unzeroed.
        let Some((a2, b2)) = reserve_pair() else {
            child_skip("could not reserve second adjacent plain pair");
        };
        assert_eq!(VirtualAlloc(a2 as *const c_void, 2 * PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, a2);
        std::ptr::write_volatile(a2 as *mut u32, 0xA2A2_A2A2);
        let mut one_q2 = [q2];
        assert_eq!(MapTitlePhysicalPages(b2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q2.as_mut_ptr()) as usize, b2);
        std::ptr::write_volatile(b2 as *mut u32, 0xB2B2_B2B2);
        assert_eq!(VirtualFree(a2 as *mut c_void, 2 * PHYS_PAGE + SUB, mem::MEM_DECOMMIT), 0);
        assert!(committed_page(a2), "refused cross-reservation cut decommit decommitted A2");
        assert_eq!(std::ptr::read_volatile(a2 as *const u32), 0xA2A2_A2A2);
        assert_eq!(std::ptr::read_volatile(b2 as *const u32), 0xB2B2_B2B2, "refused cut decommit zeroed B2");
        assert!(physical_page_at(b2));

        // 3) Single tracked reservation: decommit past end, decommit with stray flag bit, and
        //    release with stray flag bits (`MEM_RELEASE | 2` and `MEM_RELEASE | 0x20`) all return 0
        //    and preserve lazy marks, `away.at`, and mapped bytes.
        let x = reserve_watched(2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(x, 0);
        let mut pair = [p_lazy, q2];
        assert_eq!(MapTitlePhysicalPages(x as *mut c_void, 2, 0, mem::PAGE_READWRITE, pair.as_mut_ptr()) as usize, x);
        assert!(lazy::is_marked(x), "never-used p_lazy must be marked lazy");
        assert_eq!(std::ptr::read_volatile((x + PHYS_PAGE) as *const u32), 0xB2B2_B2B2);
        for k in 1..16usize {
            std::ptr::write_volatile((x + PHYS_PAGE + k * SUB) as *mut u32, 0xB200_0000 | k as u32);
        }

        assert_eq!(VirtualFree(x as *mut c_void, 3 * PHYS_PAGE, mem::MEM_DECOMMIT), 0);
        assert_eq!(VirtualFree((x + PHYS_PAGE + SUB) as *mut c_void, 2 * PHYS_PAGE, mem::MEM_DECOMMIT), 0);
        assert_eq!(VirtualFree(x as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT | 1), 0);
        assert_eq!(VirtualFree((x + PHYS_PAGE) as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT | 1), 0);
        assert_eq!(VirtualFree(x as *mut c_void, 0, mem::MEM_RELEASE | 2), 0);
        assert_eq!(VirtualFree(x as *mut c_void, 0, mem::MEM_RELEASE | 0x20), 0);

        assert!(lazy::is_marked(x), "refused release/decommit dropped lazy mark on x");
        assert!(physical_page_at(x) && physical_page_at(x + PHYS_PAGE), "refused call dropped away.at");
        assert_eq!(std::ptr::read_volatile((x + PHYS_PAGE) as *const u32), 0xB2B2_B2B2);
        for k in 1..16usize {
            assert_eq!(
                std::ptr::read_volatile((x + PHYS_PAGE + k * SUB) as *const u32),
                0xB200_0000 | k as u32,
                "refused call zeroed sub-page {k} of q2 in place"
            );
        }
        assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q2.as_mut_ptr()) as usize, dst);
        assert_eq!(std::ptr::read_volatile(dst as *const u32), 0xB2B2_B2B2, "q2 lost its bytes after refused calls");
        for k in 1..16usize {
            assert_eq!(
                std::ptr::read_volatile((dst + k * SUB) as *const u32),
                0xB200_0000 | k as u32,
                "q2 lost sub-page {k} after move"
            );
        }

        for addr in [a1, b1, a2, b2, x, dst] {
            assert_eq!(VirtualFree(addr as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
    }
}

/// `XMemFreeDefault`'s plain fallback branch must remove its `TITLE_REGIONS` entry BEFORE
/// `mem::VirtualFree` (and restore it on refusal) so a concurrent reservation reusing the same
/// address is never stripped of its `TITLE_REGIONS` entry.
#[test]
fn xmem_free_default_removes_title_region_before_os_free() {
    run_child_test(
        "hle::kernelx::tests::release::xmem_free_default_removes_title_region_before_os_free_child",
        "UCL_TEST_XMEM_FREE_ORDER",
        "XMemFreeDefault TITLE_REGIONS removal order",
    );
}

#[test]
fn xmem_free_default_removes_title_region_before_os_free_child() {
    if std::env::var_os("UCL_TEST_XMEM_FREE_ORDER").is_none() {
        return;
    }
    const GRAPHICS_ATTRS: u64 = 1u64 << 29; // memory_type = 1
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let q = pages[0];

        let mut reused = false;
        for _ in 0..6 {
            let p = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            note_title_region(p, PHYS_PAGE, TitleRegionKind::GpuFallback);

            let got_same = std::rc::Rc::new(std::cell::Cell::new(false));
            let got_same_cb = std::rc::Rc::clone(&got_same);
            {
                let _hook = set_after_plain_virtual_free_hook(move |freed, ok| {
                    assert_eq!(freed, p);
                    assert_ne!(ok, 0);
                    assert!(
                        !TITLE_REGIONS.lock().unwrap().contains_key(&p),
                        "XMemFreeDefault still held TITLE_REGIONS entry after OS VirtualFree"
                    );
                    let again = VirtualAlloc(p as *const c_void, PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                    if again == p {
                        let mut one = [q];
                        assert_eq!(MapTitlePhysicalPages(p as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, p);
                        std::ptr::write_volatile(p as *mut u32, 0xCAFE_F00D);
                        got_same_cb.set(true);
                    } else if again != 0 {
                        let _ = VirtualFree(again as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                });
                XMemFreeDefault(p as *mut c_void, GRAPHICS_ATTRS);
            }
            if got_same.get() {
                assert!(
                    TITLE_REGIONS.lock().unwrap().contains_key(&p),
                    "XMemFreeDefault removed new owner's TITLE_REGIONS entry after OS free"
                );
                assert_eq!(VirtualFree(p as *mut c_void, 0, mem::MEM_RELEASE), 1);
                assert!(!physical_page_at(p), "away.at survived plain release after XMemFreeDefault reuse");
                let dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
                assert_ne!(dst, 0);
                let mut one = [q];
                assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, dst);
                assert_eq!(std::ptr::read_volatile(dst as *const u32), 0);
                assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize, dst);
                assert_eq!(mem::VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE), 1);
                reused = true;
                break;
            }
        }
        // Refusal case: non-base pointer fails `mem::VirtualFree` and restores `TITLE_REGIONS`.
        let host = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(host, 0);
        let non_base = host + PHYS_PAGE;
        note_title_region(non_base, PHYS_PAGE, TitleRegionKind::GpuFallback);
        XMemFreeDefault(non_base as *mut c_void, GRAPHICS_ATTRS);
        assert!(
            TITLE_REGIONS.lock().unwrap().contains_key(&non_base),
            "refused XMemFreeDefault did not restore TITLE_REGIONS entry"
        );
        forget_title_region(non_base);
        assert_eq!(mem::VirtualFree(host as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        if !reused {
            child_skip("freed XMemFreeDefault address not handed out again");
        }
    }
}

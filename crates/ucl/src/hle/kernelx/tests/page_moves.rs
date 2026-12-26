use super::*;

unsafe fn scatter_reusing_moved_home(give_back_limit: Option<usize>) {
    struct Guard {
        pages: Vec<usize>,
        x: usize,
        h: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            GIVE_BACK_PAGES_OVERRIDE.with(|v| v.set(None));
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if self.h != 0 && !committed_page(self.h) {
                    let _ = mem::VirtualAlloc(self.h as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
                }
                let addrs = [self.h as *mut c_void, self.x as *mut c_void];
                let _ = XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), std::ptr::null_mut());
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                if self.x != 0 {
                    let _ = mem::VirtualFree(self.x as *mut c_void, 0, mem::MEM_RELEASE);
                }
            }
        }
    }

    let Some(mut pages) = sparse_pages(2) else {
        return crate::gpu::recomp::runner::skip_test("no sparse homes");
    };
    let (p, q) = (pages[0], pages[1]);
    let h = page_home(p).unwrap();
    let hq = page_home(q).unwrap();
    let x = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    assert_ne!(x, 0);
    let _guard = Guard { pages: pages.clone(), x, h };

    assert_eq!(
        MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize,
        h
    );
    std::ptr::write_volatile(h as *mut u32, 0xAAAA_1111);
    std::ptr::write_volatile(hq as *mut u32, 0xBBBB_2222);

    GIVE_BACK_PAGES_OVERRIDE.with(|v| v.set(give_back_limit));
    let addrs = [x as *mut c_void, h as *mut c_void];
    let mut scatter_pages = [p as u64, q as u64];
    assert_eq!(
        XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), scatter_pages.as_mut_ptr()),
        1
    );

    assert!(
        committed_page(h),
        "Q's destination address H ({h:#x}) was decommitted by give_back_homes"
    );
    assert_eq!(
        std::ptr::read_volatile(h as *const u32),
        0xBBBB_2222,
        "Q's bytes at H were lost"
    );
    assert!(committed_page(x), "P's destination address X ({x:#x}) is not committed");
    assert_eq!(
        std::ptr::read_volatile(x as *const u32),
        0xAAAA_1111,
        "P's bytes at X were lost"
    );
}

/// Scatter `[(X, P), (H, Q)]` with P starting at its sparse home H must not decommit H
/// when `give_back_homes` runs at the end of the call.
#[test]
fn scatter_reusing_moved_home_keeps_both_pages_bytes() {
    unsafe { scatter_reusing_moved_home(None) }
}

/// The same scatter with `GIVE_BACK_PAGES = 2` triggers `give_back_homes` while mapping Q
/// at H; `away.at.insert` must happen before `move_home_away` so Q's bytes at H survive.
#[test]
fn scatter_reusing_moved_home_survives_mid_call_give_back() {
    unsafe { scatter_reusing_moved_home(Some(2)) }
}

/// A mixed `MapTitlePhysicalPages` that maps `[p2, p1]` at `H0` (so only `p1` is at its
/// own home `H1`), followed by unmapping `[H0, H1]`, must keep `p1`'s bytes after both steps.
#[test]
fn mixed_map_at_own_home_and_unmap_preserves_home_bytes() {
    struct Guard {
        pages: Vec<usize>,
        h0: usize,
        h1: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if !committed_page(self.h1) {
                    let _ = mem::VirtualAlloc(self.h1 as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
                }
                let _ = MapTitlePhysicalPages(
                    self.h0 as *mut c_void,
                    2,
                    0,
                    mem::PAGE_READWRITE,
                    std::ptr::null_mut(),
                );
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
            }
        }
    }

    unsafe {
        let Some(mut pages) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let h0 = page_home(p0).unwrap();
        let h1 = page_home(p1).unwrap();
        let h2 = page_home(p2).unwrap();
        assert_eq!(h1, h0 + PHYS_PAGE, "expected contiguous physical homes");
        let _guard = Guard { pages: pages.clone(), h0, h1 };

        assert_eq!(
            MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, pages[1..3].as_mut_ptr()) as usize,
            h1
        );
        std::ptr::write_volatile(h1 as *mut u32, 0x2222_0001);
        std::ptr::write_volatile(h2 as *mut u32, 0x3333_0002);

        let mut mixed = [p2, p1];
        assert_eq!(
            MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, mixed.as_mut_ptr()) as usize,
            h0
        );
        assert!(
            committed_page(h1),
            "p1's home H1 ({h1:#x}) was decommitted during mixed MapTitlePhysicalPages"
        );
        assert_eq!(
            std::ptr::read_volatile(h1 as *const u32),
            0x2222_0001,
            "p1's bytes at H1 were lost after mixed map"
        );
        assert!(committed_page(h0), "p2's destination H0 ({h0:#x}) is not committed");
        assert_eq!(
            std::ptr::read_volatile(h0 as *const u32),
            0x3333_0002,
            "p2's bytes at H0 were lost after mixed map"
        );

        assert_eq!(
            MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize,
            h0
        );
        assert!(
            committed_page(h1),
            "p1's home H1 ({h1:#x}) was decommitted when unmapping mixed range"
        );
        assert_eq!(
            std::ptr::read_volatile(h1 as *const u32),
            0x2222_0001,
            "p1's bytes at H1 were lost after unmap"
        );
        assert!(committed_page(h2), "p2's home H2 ({h2:#x}) was not restored after unmap");
        assert_eq!(
            std::ptr::read_volatile(h2 as *const u32),
            0x3333_0002,
            "p2's bytes at H2 were lost after unmap"
        );
    }
}

/// With `UCL_SPARSE_LAZY_CPU=1`, a never-used page mapped at its own sparse home in a mixed
/// call must keep its lazy sparse mark after both an explicit unmap and a direct remap at
/// home, so a subsequent CPU write faults in and commits the home cleanly.
#[test]
fn mixed_map_unmap_and_remap_at_own_sparse_home_keeps_lazy_mark() {
    let _lazy_lock = lazy_sparse_test_guard();
    struct Guard {
        pages: Vec<usize>,
        h0: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            lazy::set_sparse_cpu_for_tests(None);
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                let _ = MapTitlePhysicalPages(
                    self.h0 as *mut c_void,
                    2,
                    0,
                    mem::PAGE_READWRITE,
                    std::ptr::null_mut(),
                );
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
            }
        }
    }

    unsafe {
        let Some(pages) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let h0 = page_home(p0).unwrap();
        let h1 = page_home(p1).unwrap();
        assert_eq!(h1, h0 + PHYS_PAGE, "expected contiguous physical homes");
        let _guard = Guard { pages: pages.clone(), h0 };

        lazy::set_sparse_cpu_for_tests(Some(true));

        // 1) Mixed map [p2, p1] at H0 while p1 was never touched: p1 lands lazily at H1.
        let mut mixed = [p2, p1];
        assert_eq!(
            MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, mixed.as_mut_ptr()) as usize,
            h0
        );
        assert!(!committed_page(h1), "p1 at own home H1 should stay uncommitted");
        assert!(lazy::is_marked(h1) && lazy::sparse_is_marked(h1), "H1 should be marked in sparse_phys");

        // 2) Unmap [H0, H1]: H1 must keep its lazy sparse mark (detached to `sparse`, not stripped).
        assert_eq!(
            MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize,
            h0
        );
        assert!(!committed_page(h1), "H1 should remain uncommitted after unmap");
        assert!(
            lazy::sparse_is_marked(h1),
            "never-used page at own sparse home H1 ({h1:#x}) lost its lazy mark on unmap"
        );

        // 3) Mixed map again, then map p1 directly at its home without an intermediate unmap.
        let mut mixed2 = [p2, p1];
        assert_eq!(
            MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, mixed2.as_mut_ptr()) as usize,
            h0
        );
        assert!(lazy::is_marked(h1) && lazy::sparse_is_marked(h1));
        let mut one = [p1];
        assert_eq!(
            MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
            h1
        );
        assert!(
            lazy::sparse_is_marked(h1),
            "never-used page at own sparse home H1 ({h1:#x}) lost its lazy mark on map-at-home"
        );

        // 4) First CPU write to H1 must commit via the lazy handler without faulting.
        std::ptr::write_volatile((h1 + 0x20) as *mut u32, 0xDEAD_BEEF);
        assert!(committed_page(h1));
        assert_eq!(std::ptr::read_volatile((h1 + 0x20) as *const u32), 0xDEAD_BEEF);
    }
}

/// A cold committed sparse home mapped at its own address in a mixed `MapTitlePhysicalPages`
/// call skips the self-copy and must still mark its 4 KiB pages dirty in write-watch so the
/// next GPU upload does not leave the tile at zeros.
#[test]
fn mixed_map_cold_home_at_own_address_marks_write_watch_dirty() {
    struct Guard {
        pages: Vec<usize>,
        h0: usize,
        r: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                let _ = MapTitlePhysicalPages(
                    self.h0 as *mut c_void,
                    2,
                    0,
                    mem::PAGE_READWRITE,
                    std::ptr::null_mut(),
                );
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                if self.r != 0 {
                    let _ = mem::VirtualFree(self.r as *mut c_void, 0, mem::MEM_RELEASE);
                }
            }
        }
    }

    unsafe {
        let Some(pages) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let h0 = page_home(p0).unwrap();
        let h1 = page_home(p1).unwrap();
        assert_eq!(h1, h0 + PHYS_PAGE, "expected contiguous physical homes");
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        let _guard = Guard { pages: pages.clone(), h0, r };

        // Put p1's data in cold committed storage at H1 (via away write + unmap), then clear
        // H1's write-watch dirty bits to simulate a cold home whose tile was not yet uploaded.
        let mut one = [p1];
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, r);
        std::ptr::write_volatile(r as *mut u32, 0xCAFE_1234);
        assert_eq!(
            MapTitlePhysicalPages(r as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut()) as usize,
            r
        );
        assert!(committed_page(h1));
        assert_eq!(std::ptr::read_volatile(h1 as *const u32), 0xCAFE_1234);
        let (reset_rc, mapped_at, watch_rc, count) = {
            let _refresh = crate::hle::d3d12x::title_textures::hold_refresh_for_test();
            let reset_rc = mem::ResetWriteWatch(h1 as *const c_void, PHYS_PAGE);
            let mut mixed = [p2, p1];
            let mapped_at = MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, mem::PAGE_READWRITE, mixed.as_mut_ptr()) as usize;
            let mut watch = [std::ptr::null_mut::<c_void>(); 32];
            let mut count = watch.len();
            let mut gran = 0u32;
            let watch_rc = mem::GetWriteWatch(0, h1 as *const c_void, PHYS_PAGE, watch.as_mut_ptr(), &mut count, &mut gran);
            (reset_rc, mapped_at, watch_rc, count)
        };
        assert_eq!(reset_rc, 0);
        assert_eq!(mapped_at, h0);
        assert_eq!(watch_rc, 0);
        assert_eq!(
            count,
            PHYS_PAGE / 4096,
            "cold home H1 ({h1:#x}) mapped at its own address did not dirty all 4 KiB pages for GPU upload"
        );
    }
}

/// Mapping page P back at its own home H via the consecutive at-home path while foreign page Q
/// is recorded at `away.at[H]` must evict Q to Q's own home first; otherwise P overwrites Q's
/// only copy and a later move of Q to Y decommits H while P is mapped there.
#[test]
fn at_home_map_evicts_foreign_page_recorded_at_home_before_committing() {
    struct Guard {
        pages: Vec<usize>,
        x: usize,
        y: usize,
        hp: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                for &va in &[self.x, self.y, self.hp] {
                    if va != 0 {
                        let _ = MapTitlePhysicalPages(
                            va as *mut c_void,
                            1,
                            0,
                            mem::PAGE_READWRITE,
                            std::ptr::null_mut(),
                        );
                    }
                }
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                for &va in &[self.x, self.y] {
                    if va != 0 {
                        let _ = mem::VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                }
            }
        }
    }

    unsafe {
        let Some(pages) = sparse_pages(2) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p, q) = (pages[0], pages[1]);
        let hp = page_home(p).unwrap();
        let hq = page_home(q).unwrap();
        let x = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let y = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x != 0 && y != 0);
        let _guard = Guard { pages: pages.clone(), x, y, hp };

        const PAT_P: u32 = 0x1111_2222;
        const PAT_Q: u32 = 0x3333_4444;
        let mut both = [p, q];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, both.as_mut_ptr()) as usize, hp);
        std::ptr::write_volatile(hp as *mut u32, PAT_P);
        std::ptr::write_volatile(hq as *mut u32, PAT_Q);

        // Scatter [(X, P), (Hp, Q)]: P moves to X, Q occupies Hp (P's home), Hq is given back.
        let addrs = [x as *mut c_void, hp as *mut c_void];
        let mut sp = [p as u64, q as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);
        assert_eq!(std::ptr::read_volatile(x as *const u32), PAT_P);
        assert_eq!(std::ptr::read_volatile(hp as *const u32), PAT_Q);

        // Map P back at its home Hp via the at-home path.
        let mut one_p = [p];
        assert_eq!(MapTitlePhysicalPages(hp as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_p.as_mut_ptr()) as usize, hp);
        assert_eq!(std::ptr::read_volatile(hp as *const u32), PAT_P);

        // Now map Q at Y: Q must keep PAT_Q, and Hp must remain committed with PAT_P.
        let mut one_q = [q];
        assert_eq!(MapTitlePhysicalPages(y as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_q.as_mut_ptr()) as usize, y);
        assert_eq!(
            std::ptr::read_volatile(y as *const u32),
            PAT_Q,
            "Q's bytes were lost when P was mapped back at its home Hp"
        );
        assert!(committed_page(hp), "moving Q to Y decommitted Hp while P was mapped at home");
        assert_eq!(std::ptr::read_volatile(hp as *const u32), PAT_P);
    }
}

/// Giving back a sparse home (`give_back_homes`) and freeing a sparse home block
/// (`FreeTitlePhysicalPages`) must both clear the home's entry from `Away::own_home_tiles`.
#[test]
fn own_home_tiles_removed_on_give_back_and_free() {
    struct Guard {
        pages: Vec<usize>,
        x: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if self.x != 0 {
                    let _ = MapTitlePhysicalPages(self.x as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                }
                if !self.pages.is_empty() {
                    let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                }
                if self.x != 0 {
                    let _ = mem::VirtualFree(self.x as *mut c_void, 0, mem::MEM_RELEASE);
                }
            }
        }
    }

    unsafe {
        let Some(p1_vec) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let Some(p2_vec) = sparse_pages(1) else {
            let mut p1_vec = p1_vec;
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), p1_vec.len(), p1_vec.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p1, p2) = (p1_vec[0], p2_vec[0]);
        let h1 = page_home(p1).unwrap();
        let h2 = page_home(p2).unwrap();
        let x = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(x, 0);
        let mut guard = Guard { pages: vec![p1, p2], x };

        // 1) Map p1 at its sparse home H1, write it, then move p1 away to X so give_back_homes
        //    decommits H1 and removes H1 from own_home_tiles.
        let mut one1 = [p1];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, h1);
        std::ptr::write_volatile(h1 as *mut u32, 0xABCD_1234);
        assert!(
            AWAY.lock().unwrap().as_ref().is_some_and(|a| a.has_own_home_tile(h1)),
            "mapping p1 at own sparse home H1 did not record own_home_tiles"
        );
        assert_eq!(MapTitlePhysicalPages(x as *mut c_void, 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, x);
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.has_own_home_tile(h1)),
            "give_back_homes left stale own_home_tiles entry for H1 ({h1:#x})"
        );

        // 2) Map p2 at its sparse home H2, then free p2's block so FreeTitlePhysicalPages
        //    removes H2 from own_home_tiles.
        let mut one2 = [p2];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one2.as_mut_ptr()) as usize, h2);
        assert!(
            AWAY.lock().unwrap().as_ref().is_some_and(|a| a.has_own_home_tile(h2)),
            "mapping p2 at own sparse home H2 did not record own_home_tiles"
        );
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, one2.as_mut_ptr()), 1);
        guard.pages.retain(|&p| p != p2);
        assert!(
            !AWAY.lock().unwrap().as_ref().is_some_and(|a| a.has_own_home_tile(h2)),
            "FreeTitlePhysicalPages left stale own_home_tiles entry for H2 ({h2:#x})"
        );
    }
}

/// Moving `N < 4096` pages away from their homes recovers from an earlier CPU commit failure
/// by giving back `away.gone` mid-call, keeping `away.ready` committed and preserving all
/// bytes across both `XMemMapPhysicalPagesScatter` and multi-page `MapTitlePhysicalPages`.
#[test]
fn scatter_commit_failure_recovers_by_giving_back_gone_homes_keeping_ready() {
    struct Guard {
        pages: Vec<usize>,
        vas: Vec<usize>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                for &va in &self.vas {
                    if va != 0 {
                        let _ = MapTitlePhysicalPages(va as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                    }
                }
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                for &va in &self.vas {
                    if va != 0 {
                        let _ = mem::VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                }
            }
        }
    }

    unsafe {
        // Part A: pure `XMemMapPhysicalPagesScatter` moving 6 < 4096 pages from their homes.
        let Some(mut pages) = sparse_pages(6) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let h0 = page_home(pages[0]).unwrap();
        let dst = mem::VirtualAlloc(std::ptr::null(), 6 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        let mut guard = Guard { pages: pages.clone(), vas: vec![dst] };
        for i in 1..6 {
            guard.vas.push(dst + i * PHYS_PAGE);
        }
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 6, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize, h0);
        for i in 0..6 {
            let h = page_home(pages[i]).unwrap();
            std::ptr::write_volatile(h as *mut u32, 0x1000_0000 | (i as u32));
        }
        let addrs: Vec<*mut c_void> = (0..6).map(|i| (dst + i * PHYS_PAGE) as *mut c_void).collect();
        let mut sp: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
        let base_given = HOMES_GIVEN_BACK.with(|c| c.get());
        let fail_va = dst + 3 * PHYS_PAGE;
        let scatter_ok = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                start <= fail_va && fail_va < start + len && HOMES_GIVEN_BACK.with(|c| c.get()) - base_given < 3
            });
            XMemMapPhysicalPagesScatter(addrs.as_ptr(), 6, sp.as_mut_ptr())
        };
        assert_eq!(scatter_ok, 1, "scatter failed instead of giving back away.gone mid-call");
        for i in 0..6 {
            assert_eq!(std::ptr::read_volatile((dst + i * PHYS_PAGE) as *const u32), 0x1000_0000 | (i as u32));
            assert!(!committed_page(page_home(pages[i]).unwrap()));
        }
        // Unmap cleanly before Part B.
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 6, std::ptr::null_mut()), 1);
        // Clear guard vas list to just base reservation so Drop frees once.
        guard.vas = vec![dst];

        // Part B: multi-page map where `away.ready` holds `h_old`; mid-call give-back must
        // NOT drain `away.ready`, leaving `h_old` committed for `unmap_away`.
        let Some(mut pages2) = sparse_pages(5) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let dst2 = mem::VirtualAlloc(std::ptr::null(), 5 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst2, 0);
        struct Guard2 {
            pages: Vec<usize>,
            dst: usize,
        }
        impl Drop for Guard2 {
            fn drop(&mut self) {
                if AWAY.is_poisoned() {
                    return;
                }
                unsafe {
                    let _ = MapTitlePhysicalPages(self.dst as *mut c_void, 5, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                    let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                    let _ = mem::VirtualFree(self.dst as *mut c_void, 0, mem::MEM_RELEASE);
                }
            }
        }
        let _guard2 = Guard2 { pages: pages2.clone(), dst: dst2 };

        let p_old = pages2[4];
        let h_old = page_home(p_old).unwrap();
        let mut one_old = [p_old];
        assert_eq!(
            MapTitlePhysicalPages((dst2 + 4 * PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_old.as_mut_ptr()) as usize,
            dst2 + 4 * PHYS_PAGE
        );
        const PAT_OLD: u32 = 0x5555_AAAA;
        std::ptr::write_volatile((dst2 + 4 * PHYS_PAGE) as *mut u32, PAT_OLD);
        assert!(!committed_page(h_old), "precondition: h_old decommitted while p_old is away");

        let h2_0 = page_home(pages2[0]).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 4, 0, mem::PAGE_READWRITE, pages2.as_mut_ptr()) as usize, h2_0);
        for i in 0..4 {
            let h = page_home(pages2[i]).unwrap();
            std::ptr::write_volatile(h as *mut u32, 0x2000_0000 | (i as u32));
        }
        let mut map_list = [pages2[0], pages2[1], pages2[2], pages2[3], 0];
        let base_given2 = HOMES_GIVEN_BACK.with(|c| c.get());
        let runs_before = HOME_RUNS.with(|c| c.get());
        let fail_va2 = dst2 + 2 * PHYS_PAGE;
        let mapped = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                let covers_target = start <= fail_va2 && fail_va2 < start + len;
                let covers_old = start <= h_old && h_old < start + len;
                (covers_target && HOMES_GIVEN_BACK.with(|c| c.get()) - base_given2 < 2)
                    || (covers_old && HOME_RUNS.with(|c| c.get()) > runs_before)
            });
            MapTitlePhysicalPages(dst2 as *mut c_void, 5, 0, mem::PAGE_READWRITE, map_list.as_mut_ptr()) as usize
        };
        assert_eq!(mapped, dst2, "multi-page map failed to recover via away.gone");
        assert!(HOME_RUNS.with(|c| c.get()) > runs_before, "expected commit_homes_ahead to populate away.ready");
        for i in 0..4 {
            assert_eq!(std::ptr::read_volatile((dst2 + i * PHYS_PAGE) as *const u32), 0x2000_0000 | (i as u32));
        }
        assert!(committed_page(h_old), "h_old in away.ready must remain committed");
        assert_eq!(std::ptr::read_volatile(h_old as *const u32), PAT_OLD, "p_old's bytes must land in h_old");
    }
}

/// When `home_again` fails its first commit while earlier moved homes sit in `away.gone` and
/// never-used sparse pages are queued in `sparse_run`, mid-call give-back recovers `home_again`
/// without ending the process, keeps the `sparse_run` pages and `at` intact, and copies all
/// bytes accurately.
#[test]
fn home_again_commit_failure_recovers_with_pages_in_sparse_run() {
    const CHILD: &str = "UCL_TEST_HOME_AGAIN_RECOVERY_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::page_moves::home_again_commit_failure_recovers_with_pages_in_sparse_run",
            CHILD,
            "home_again ended process instead of recovering via away.gone",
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
        let Some(pages) = sparse_pages(5) else {
            child_skip("no sparse homes");
        };
        let (p0, p1, p2, p3, p_old) = (pages[0], pages[1], pages[2], pages[3], pages[4]);
        let dst = VirtualAlloc(std::ptr::null(), 4 * PHYS_PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        if !u.is_sparse(dst) {
            child_skip("reservation did not land in sparse window");
        }

        // Move `p_old` away to `dst + 3*PHYS_PAGE` so its home `h_old` is uncommitted.
        let h_old = page_home(p_old).unwrap();
        let mut one_old = [p_old];
        assert_eq!(
            MapTitlePhysicalPages((dst + 3 * PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_old.as_mut_ptr()) as usize,
            dst + 3 * PHYS_PAGE
        );
        const PAT_OLD: u32 = 0x7777_8888;
        std::ptr::write_volatile((dst + 3 * PHYS_PAGE) as *mut u32, PAT_OLD);
        assert!(!committed_page(h_old));

        // Populate committed homes for `p0`, `p1`, and `p3`; leave `p2` never-used (uncommitted
        // home) so mapping `p2` in a sparse window queues `dst + 2*PHYS_PAGE` into `sparse_run`.
        let (h0, h1, h2, h3) = (
            page_home(p0).unwrap(),
            page_home(p1).unwrap(),
            page_home(p2).unwrap(),
            page_home(p3).unwrap(),
        );
        let mut p01 = [p0, p1];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, p01.as_mut_ptr()) as usize, h0);
        std::ptr::write_volatile(h0 as *mut u32, 0xAAAA_0001);
        std::ptr::write_volatile(h1 as *mut u32, 0xAAAA_0002);
        let mut one_p3 = [p3];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_p3.as_mut_ptr()) as usize, h3);
        std::ptr::write_volatile(h3 as *mut u32, 0xAAAA_0004);
        assert!(!committed_page(h2), "precondition: p2 must be never-used so it enters sparse_run");

        // Fail commits covering `h_old` (both `commit_homes_ahead` and first try of `home_again`)
        // until at least 2 homes (`h0`, `h1`) have been decommitted mid-call.
        let base_given = HOMES_GIVEN_BACK.with(|c| c.get());
        let mut map_list = [p0, p1, p2, p3];
        let mapped = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                start <= h_old && h_old < start + len && HOMES_GIVEN_BACK.with(|c| c.get()) - base_given < 2
            });
            MapTitlePhysicalPages(dst as *mut c_void, 4, 0, mem::PAGE_READWRITE, map_list.as_mut_ptr()) as usize
        };
        assert_eq!(mapped, dst);
        assert_eq!(std::ptr::read_volatile((dst) as *const u32), 0xAAAA_0001);
        assert_eq!(std::ptr::read_volatile((dst + PHYS_PAGE) as *const u32), 0xAAAA_0002);
        assert_eq!(std::ptr::read_volatile((dst + 2 * PHYS_PAGE) as *const u32), 0);
        assert_eq!(std::ptr::read_volatile((dst + 3 * PHYS_PAGE) as *const u32), 0xAAAA_0004);
        assert!(committed_page(h_old));
        assert_eq!(std::ptr::read_volatile(h_old as *const u32), PAT_OLD);
        assert!(!committed_page(h0) && !committed_page(h1));
    }
}

/// `move_away`, `commit_homes_with_aliases`, and the thread-local view-reclaim recovery hook
/// each recover from a condition-gated CPU commit failure while keeping `old`/`home`/`at` and
/// target homes out of mid-call give-back.
#[test]
fn move_away_commit_homes_and_reclaim_hook_recover_after_commit_failure() {
    struct Guard {
        pages: Vec<usize>,
        vas: Vec<usize>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                for &va in &self.vas {
                    if va != 0 {
                        let _ = MapTitlePhysicalPages(va as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                    }
                }
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                for &va in &self.vas {
                    if va != 0 {
                        let _ = mem::VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                }
            }
        }
    }

    unsafe {
        let Some(pages) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let (h0, _h1, h2) = (
            page_home(p0).unwrap(),
            page_home(p1).unwrap(),
            page_home(p2).unwrap(),
        );
        let a = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let b = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let c = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(a != 0 && b != 0 && c != 0);
        let _guard = Guard { pages: pages.clone(), vas: vec![a, b, c] };

        // 1) `move_away` recovery: p1 is already away at `b`, p0 moves from h0 -> `a` (putting
        //    h0 in `away.gone`), then p1 moves `b -> c` with commit gated on giving back h0.
        let mut p0_arr = [p0];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr()) as usize, h0);
        std::ptr::write_volatile(h0 as *mut u32, 0x1111_0001);
        let mut p1_arr = [p1];
        assert_eq!(MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr()) as usize, b);
        std::ptr::write_volatile(b as *mut u32, 0x2222_0002);

        let base_given = HOMES_GIVEN_BACK.with(|x| x.get());
        let addrs = [a as *mut c_void, c as *mut c_void];
        let mut sp = [p0 as u64, p1 as u64];
        let ok = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                start <= c && c < start + len && HOMES_GIVEN_BACK.with(|x| x.get()) - base_given < 1
            });
            XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr())
        };
        assert_eq!(ok, 1, "move_away did not recover by giving back away.gone");
        assert_eq!(std::ptr::read_volatile(a as *const u32), 0x1111_0001);
        assert_eq!(std::ptr::read_volatile(c as *const u32), 0x2222_0002);

        // 2) `commit_homes_with_aliases` + `commit_cpu_with_away` 2-drop loop: p2 is mapped
        //    away at `b` (h2 uncommitted), then mapped back at h2 while commits fail until
        //    the fake reclaim hook reports 2 drops.
        let mut p2_arr = [p2];
        assert_eq!(MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p2_arr.as_mut_ptr()) as usize, b);
        std::ptr::write_volatile(b as *mut u32, 0x3333_0003);
        assert!(!committed_page(h2));

        let fake_drops = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let drops_pred = std::rc::Rc::clone(&fake_drops);
        let drops_rec = std::rc::Rc::clone(&fake_drops);
        let mapped = {
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= h2 && h2 < start + len && drops_pred.get() < 2
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                drops_rec.set(drops_rec.get() + 1);
                true
            });
            MapTitlePhysicalPages(h2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, p2_arr.as_mut_ptr()) as usize
        };
        assert_eq!(mapped, h2, "commit_homes_with_aliases did not loop across 2 reclaim drops");
        assert_eq!(fake_drops.get(), 2);
        assert_eq!(std::ptr::read_volatile(h2 as *const u32), 0x3333_0003);

        // 3) `move_away` 2-drop reclaim loop with empty `away.gone`: p1 is currently away at `c`;
        //    move `c -> b` (plain reserved) while commits covering `b` fail until 2 drops.
        let d_move = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let d_move_fail = std::rc::Rc::clone(&d_move);
        let d_move_rec = std::rc::Rc::clone(&d_move);
        let mut p1_again = [p1];
        let moved_to = {
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= b && b < start + len && d_move_fail.get() < 2
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                d_move_rec.set(d_move_rec.get() + 1);
                true
            });
            MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_again.as_mut_ptr()) as usize
        };
        assert_eq!(moved_to, b, "move_away did not loop across 2 reclaim drops");
        assert_eq!(d_move.get(), 2);
        assert_eq!(std::ptr::read_volatile(b as *const u32), 0x2222_0002);

        // 4) `commit_cpu_alloc` 2-drop reclaim loop on a plain reserved page.
        let plain = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(plain, 0);
        let d_alloc = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let d_alloc_fail = std::rc::Rc::clone(&d_alloc);
        let d_alloc_rec = std::rc::Rc::clone(&d_alloc);
        let got = {
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= plain && plain < start + len && d_alloc_fail.get() < 2
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                d_alloc_rec.set(d_alloc_rec.get() + 1);
                true
            });
            commit_cpu_alloc(plain as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize
        };
        assert_eq!(got, plain, "commit_cpu_alloc did not loop across 2 reclaim drops");
        assert_eq!(d_alloc.get(), 2);
        assert!(committed_page(plain));
        assert_ne!(mem::VirtualFree(plain as *mut c_void, 0, mem::MEM_RELEASE), 0);
    }
}

/// `home_again` loops view reclamation across multiple drops before spending ballast or ending
/// the process. Runs in a child process with no ballast so ballast cannot hide a broken loop.
#[test]
fn home_again_recovers_after_multiple_reclaim_drops() {
    const CHILD: &str = "UCL_TEST_HOME_AGAIN_MULTI_DROP";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::page_moves::home_again_recovers_after_multiple_reclaim_drops",
            CHILD,
            "home_again did not loop across 2 view reclaim drops",
        );
        return;
    }
    unsafe {
        assert!(!crate::alloc_guard::ballast_held());
        let Some(pages) = sparse_pages(1) else {
            child_skip("no sparse homes");
        };
        let p = pages[0];
        let home = page_home(p).unwrap();
        let dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        let mut one = [p];
        assert_eq!(
            MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
            dst
        );
        std::ptr::write_volatile(dst as *mut u32, 0x9988_7766);
        assert!(!committed_page(home));

        let drops = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let d_fail = std::rc::Rc::clone(&drops);
        let d_rec = std::rc::Rc::clone(&drops);
        let mut zero = [0usize];
        {
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= home && home < start + len && d_fail.get() < 2
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                d_rec.set(d_rec.get() + 1);
                true
            });
            assert_eq!(
                MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, zero.as_mut_ptr()) as usize,
                dst
            );
        }
        assert_eq!(drops.get(), 2, "home_again must loop across 2 drops");
        assert!(committed_page(home));
        assert_eq!(std::ptr::read_volatile(home as *const u32), 0x9988_7766);
        let mut free_arr = [p];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, free_arr.as_mut_ptr());
        let _ = mem::VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Time-limit expiry tests for all three `kernelx` error-site reclaim loops
/// (`commit_cpu_alloc`, `commit_cpu_with_away`, and `move_away` in `map_pages`), with a 10 s
/// safety stop in the hook so a lost limit fails the test instead of hanging.
#[test]
fn reclaim_time_limits_stop_kernelx_error_loops() {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering as AOrd},
        Arc,
    };
    use std::time::{Duration, Instant};

    unsafe {
        let Some(pages) = sparse_pages(2) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1) = (pages[0], pages[1]);
        let h0 = page_home(p0).unwrap();
        let a = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let b = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let c = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(a != 0 && b != 0 && c != 0);

        let make_rec = || {
            let calls = Arc::new(AtomicUsize::new(0));
            let safety = Arc::new(AtomicBool::new(false));
            let t0 = Instant::now();
            let c_cb = Arc::clone(&calls);
            let s_cb = Arc::clone(&safety);
            let guard = lazy::set_reclaim_views_hook(move || {
                c_cb.fetch_add(1, AOrd::AcqRel);
                if t0.elapsed() >= Duration::from_secs(10) {
                    s_cb.store(true, AOrd::Release);
                    return false;
                }
                std::thread::sleep(Duration::from_millis(5));
                true
            });
            (calls, safety, guard)
        };

        // 1) `commit_cpu_alloc` (100 ms limit)
        {
            let (calls, safety, _rec) = make_rec();
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= a && a < start + len);
            let q = commit_cpu_alloc(a as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(q.is_null(), "commit_cpu_alloc must return null when commit keeps failing");
            assert!(!safety.load(AOrd::Acquire), "commit_cpu_alloc safety stop tripped");
            assert!(calls.load(AOrd::Acquire) > 1, "commit_cpu_alloc must loop until limit");
        }

        // 2) `commit_cpu_with_away` via map at home (100 ms limit; raise call budget so only the page limit ends the loop)
        let mut p0_arr = [p0];
        assert_eq!(MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr()) as usize, b);
        std::ptr::write_volatile(b as *mut u32, 0x1010_2020);
        assert!(!committed_page(h0));
        {
            let _budget = set_away_call_budget_for_test(Duration::from_secs(60));
            let (calls, safety, _rec) = make_rec();
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= h0 && h0 < start + len);
            let q = MapTitlePhysicalPages(h0 as *mut c_void, 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr());
            assert!(q.is_null(), "map at home must return null on persistent failure");
            assert!(!safety.load(AOrd::Acquire), "commit_cpu_with_away safety stop tripped");
            assert!(calls.load(AOrd::Acquire) > 1, "commit_cpu_with_away must loop until limit");
        }

        // 3) `move_away` loop in `map_pages` (100 ms limit; raise call budget so only the page limit ends the loop)
        let mut p1_arr = [p1];
        assert_eq!(MapTitlePhysicalPages(a as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr()) as usize, a);
        std::ptr::write_volatile(a as *mut u32, 0x3030_4040);
        {
            let _budget = set_away_call_budget_for_test(Duration::from_secs(60));
            let (calls, safety, _rec) = make_rec();
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= c && c < start + len);
            let q = MapTitlePhysicalPages(c as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr());
            assert!(q.is_null(), "move_away must return null on persistent failure");
            assert!(!safety.load(AOrd::Acquire), "move_away safety stop tripped");
            assert!(calls.load(AOrd::Acquire) > 1, "move_away must loop until limit");
        }

        let _ = MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
        let _ = MapTitlePhysicalPages(a as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
        let mut free_arr = [p0, p1];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, free_arr.as_mut_ptr());
        let _ = mem::VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(b as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(c as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Per-outer-call reclaim budget in `Away`:
/// - Part A (child with ballast): a multi-page scatter unmap where each reclaim frees `k = 2`
///   pages spends the ballast once the call budget runs out instead of looping unboundedly
///   with `AWAY` held, and finishes with every page's bytes intact at home.
/// - Part B (error site): `map_pages` stops once the call budget expires and resets `Away`'s
///   budget on the error return so the next call gets a fresh budget.
#[test]
fn away_call_reclaim_budget_caps_scatter_and_spends_ballast_in_home_again() {
    const CHILD: &str = "UCL_TEST_AWAY_CALL_BUDGET_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::page_moves::away_call_reclaim_budget_caps_scatter_and_spends_ballast_in_home_again",
            CHILD,
            "Away call reclaim budget test failed",
        );
        return;
    }
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    use std::time::Duration;

    unsafe {
        assert!(crate::alloc_guard::set_ballast(PHYS_PAGE), "child must get fresh ballast");
        const N: usize = 12;
        const K: usize = 2;
        let Some(pages) = sparse_pages(N + 1) else {
            child_skip("no sparse homes");
        };
        let dst = mem::VirtualAlloc(std::ptr::null(), (N + 1) * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);

        // Part A: map N pages away from their sparse homes, write distinct patterns, then
        // unmap all N in one scatter where each reclaim round takes 6 ms and frees `K = 2`
        // page credits. With a 20 ms call budget, after ~4 rounds (~8 pages), the budget runs
        // out and `home_again` spends the ballast so the remaining pages finish immediately.
        let mut homes = Vec::with_capacity(N);
        let mut addrs = Vec::with_capacity(N);
        for i in 0..N {
            let mut one = [pages[i]];
            let at = dst + i * PHYS_PAGE;
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, at);
            std::ptr::write_volatile(at as *mut u32, 0xCAFE_0000 + i as u32);
            let h = page_home(pages[i]).unwrap();
            assert!(!committed_page(h));
            homes.push(h);
            addrs.push(at as *mut c_void);
        }

        let credits = Arc::new(AtomicUsize::new(0));
        let rounds = Arc::new(AtomicUsize::new(0));
        let homes_clone = homes.clone();
        let c_fail = Arc::clone(&credits);
        let c_rec = Arc::clone(&credits);
        let r_rec = Arc::clone(&rounds);
        let ok = {
            let _budget = set_away_call_budget_for_test(Duration::from_millis(20));
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                // Reject `commit_homes_ahead` multi-page runs and any home commit when
                // ballast is still held and no freed page credit is available.
                let touches_home = homes_clone.iter().any(|&h| start <= h && h < start + len);
                if !touches_home {
                    return false;
                }
                if len > PHYS_PAGE {
                    return true;
                }
                if !crate::alloc_guard::ballast_held() {
                    return false;
                }
                let mut cur = c_fail.load(AOrd::Acquire);
                loop {
                    if cur == 0 {
                        return true;
                    }
                    match c_fail.compare_exchange_weak(cur, cur - 1, AOrd::AcqRel, AOrd::Acquire) {
                        Ok(_) => return false,
                        Err(next) => cur = next,
                    }
                }
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                r_rec.fetch_add(1, AOrd::AcqRel);
                std::thread::sleep(Duration::from_millis(6));
                c_rec.fetch_add(K, AOrd::AcqRel);
                true
            });
            XMemMapPhysicalPagesScatter(addrs.as_ptr(), N, std::ptr::null_mut())
        };
        assert_eq!(ok, 1, "scatter unmap must succeed after spending ballast");
        let total_rounds = rounds.load(AOrd::Acquire);
        assert!(
            (1..N / K).contains(&total_rounds),
            "expected call budget to trip before all {} rounds (got {total_rounds} rounds)",
            N / K
        );
        assert!(!crate::alloc_guard::ballast_held(), "home_again must spend ballast once call budget runs out");
        let (logged_rounds, logged_spent) = LAST_AWAY_RECLAIM_CALL.with(|c| c.get());
        assert_eq!(logged_rounds, total_rounds as u64);
        assert!(logged_spent >= Duration::from_millis(6));
        for i in 0..N {
            assert!(committed_page(homes[i]));
            assert_eq!(std::ptr::read_volatile(homes[i] as *const u32), 0xCAFE_0000 + i as u32);
        }

        // Part B: error site (`map_pages`) respects the call budget and resets on error return.
        let p_err = pages[N];
        let err_va = dst + N * PHYS_PAGE;
        let mut p_err_arr = [p_err];
        let h_err = page_home(p_err).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p_err_arr.as_mut_ptr()) as usize, h_err);
        std::ptr::write_volatile(h_err as *mut u32, 0x55AA_1234);
        for attempt in 0..2 {
            let err_rounds = Arc::new(AtomicUsize::new(0));
            let er_cb = Arc::clone(&err_rounds);
            let _budget = set_away_call_budget_for_test(Duration::from_millis(18));
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= err_va && err_va < start + len);
            let _rec = lazy::set_reclaim_views_hook(move || {
                er_cb.fetch_add(1, AOrd::AcqRel);
                std::thread::sleep(Duration::from_millis(6));
                true
            });
            let q = MapTitlePhysicalPages(err_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, p_err_arr.as_mut_ptr());
            assert!(q.is_null(), "attempt {attempt}: must fail");
            let r = err_rounds.load(AOrd::Acquire);
            assert!(
                (1..=6).contains(&r),
                "attempt {attempt}: expected fresh call budget reset on error return (got {r} rounds)"
            );
        }

        let mut all_pages = pages;
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), all_pages.len(), all_pages.as_mut_ptr());
        let _ = mem::VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Before a page's bytes are copied away from an address, the address is named as given up and
/// `times_given_up` has changed: a write that lands behind the copy is seen by who made it.
#[test]
fn a_move_is_counted_before_its_copy() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
        }
    }
    unsafe {
        let mut page = [0usize];
        let mut n = 1;
        assert_ne!(AllocateTitlePhysicalPages(usize::MAX as *mut c_void, 0x2000_0000, &mut n, page.as_mut_ptr()), 0);
        let va = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(va, 0);
        let (a, b) = (va, va + PHYS_PAGE);
        let map = |at: usize| MapTitlePhysicalPages(at as *mut c_void, 1, 0, mem::PAGE_READWRITE, [page[0]].as_mut_ptr()) as usize;
        assert_eq!(map(a), a);
        std::ptr::write_volatile(a as *mut u32, 0x1234_5678);
        let before = times_given_up(a + 0x100, 0x200);
        let seen = std::rc::Rc::new(std::cell::Cell::new(None));
        let _reset = Reset;
        let to = seen.clone();
        BEFORE_MOVE_COPY.with(|h| {
            *h.borrow_mut() = Some(Box::new(move |from, _| {
                if from == a {
                    to.set(Some((times_given_up(a + 0x100, 0x200) != before, title_pages::given_up_in(a, a + 1).len())));
                }
            }))
        });
        assert_eq!(map(b), b);
        assert_eq!(seen.get(), Some((true, 1)), "counted and named before the copy");
        assert_eq!(std::ptr::read_volatile(b as *const u32), 0x1234_5678);
        assert_ne!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, page.as_mut_ptr()), 0);
        let _ = mem::VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Moving-page copies (`map_pages`, `move_away`, `unmap_away`) must copy the 64 KiB bytes BEFORE
/// publishing `at` via `mirrors::page_at`, must hold `STATE` during `copy_nonoverlapping` when
/// `SOURCES` shows `from`, must finish WITHOUT waiting for `STATE` when `SOURCES` does not show
/// `from`, must fall back to a second copy under `STATE` when a tile is linked (or linked and
/// unlinked) during the unlocked copy, and must queue `remapped(&relink)` and
/// `note_known_write` only after the copy and publish. (In a process of its own: it holds the
/// process's `STATE` while a move of its own must get `AWAY`, which another test can hold while
/// it waits for `STATE`.)
#[test]
fn copy_and_move_holds_state_across_copy_and_retarget() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        mpsc, Arc, Mutex,
    };
    struct ResetMoveHooks;
    impl Drop for ResetMoveHooks {
        fn drop(&mut self) {
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            crate::hle::d3d12x::sparse::set_before_copy_and_move_state(None);
        }
    }
    const CHILD: &str = "UCL_TEST_COPY_AND_MOVE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return run_child_test(
            "hle::kernelx::tests::page_moves::copy_and_move_holds_state_across_copy_and_retarget",
            CHILD,
            "copy and move child failed",
        );
    }
    unsafe {
        let Some(_) = crate::gpu::uma::get() else {
            child_skip("no UMA");
        };
        let Some(pages) = sparse_pages(1) else {
            child_skip("no sparse homes");
        };
        let _reset = ResetMoveHooks;
        let p = pages[0];
        let home = page_home(p).unwrap();

        // Reserve two 64 KiB addresses inside a graphics reservation (`freeing_is_seen == true`)
        // and pair a GPU view `g_buf` so `page_placed_with_copy` follows `p` on every move.
        let c_buf = reserve_watched(2 * PHYS_PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let g_buf = 0x7291_0000_0000usize;
        let cv = cpu_view(2 * PHYS_PAGE, g_buf);
        assert!(c_buf != 0 && cv != 0);
        let mut one = [p];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, home);
        std::ptr::write_volatile(home as *mut u32, 0xABCD_EF01);
        let ranges = [[0u32, 0, 1]];
        assert_eq!(
            mirrors::apply_batches(1, [batch(g_buf, &ranges)].as_ptr() as usize, home, 1),
            Some(mirrors::Mapped { mapped: 1, ..mirrors::Mapped::default() })
        );
        assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: home, tile: true });

        // Part 1: For all three callers (`map_pages`, `move_away`, `unmap_away`), when `SOURCES`
        // shows `from`, `copy_moving_page` must run twice per move: first a warm copy WITHOUT
        // `STATE`, then the authoritative copy WITH `STATE` held. On both calls `mirrors::shows(g_buf)`
        // must still name `from` (not `to`), and bytes written to `from` between the two copies
        // must survive into `to`. Record inside the hook and assert after locks are released so a
        // failure never poisons `AWAY`/`STATE`.
        {
            let _src_guard = crate::hle::d3d12x::sparse::register_test_source_run(home, home + PHYS_PAGE);
            let _src_guard2 = crate::hle::d3d12x::sparse::register_test_source_run(c_buf, c_buf + 2 * PHYS_PAGE);

            let observed: Arc<Mutex<Vec<(usize, mirrors::Shows, bool, u32)>>> = Arc::new(Mutex::new(Vec::new()));
            let obs_cb = Arc::clone(&observed);
            let between_marker = Arc::new(AtomicUsize::new(0xBEEF_0001));
            let marker_cb = Arc::clone(&between_marker);
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |from, to| {
                    let held_now = crate::hle::d3d12x::sparse::state_held_by_current_thread();
                    let dst_word0 = std::ptr::read_volatile(to as *const u32);
                    if held_now {
                        // Runs after the warm copy (outside STATE) and before the authoritative
                        // copy (inside STATE): write fresh bytes to `from + 12` to prove the
                        // second copy is authoritative.
                        let m = marker_cb.fetch_add(1, AOrd::AcqRel) as u32;
                        std::ptr::write_volatile((from + 12) as *mut u32, m);
                    }
                    obs_cb.lock().unwrap().push((from, mirrors::shows(g_buf), held_now, dst_word0));
                }));
            });

            // 1a) `map_pages` (`home -> c_buf`)
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            assert_eq!(
                MapTitlePhysicalPages(c_buf as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
                c_buf
            );
            assert_eq!(std::ptr::read_volatile(c_buf as *const u32), 0xABCD_EF01);
            assert_eq!(std::ptr::read_volatile((c_buf + 12) as *const u32), 0xBEEF_0001);
            assert_eq!(LAST_MOVE_COPY_HELD_STATE.with(|c| c.get()), Some(true), "map_pages must hold STATE during authoritative copy");
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: c_buf, tile: true });

            // 1b) `move_away` (`c_buf -> c_buf + PHYS_PAGE`)
            std::ptr::write_volatile((c_buf + 4) as *mut u32, 0x1357_2468);
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            assert_eq!(
                MapTitlePhysicalPages((c_buf + PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
                c_buf + PHYS_PAGE
            );
            assert_eq!(std::ptr::read_volatile((c_buf + PHYS_PAGE + 4) as *const u32), 0x1357_2468);
            assert_eq!(std::ptr::read_volatile((c_buf + PHYS_PAGE + 12) as *const u32), 0xBEEF_0002);
            assert_eq!(LAST_MOVE_COPY_HELD_STATE.with(|c| c.get()), Some(true), "move_away must hold STATE during authoritative copy");
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: c_buf + PHYS_PAGE, tile: true });

            // 1c) `unmap_away` (`c_buf + PHYS_PAGE -> home`)
            let mut zero = [0usize];
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            assert_eq!(
                MapTitlePhysicalPages((c_buf + PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, zero.as_mut_ptr()) as usize,
                c_buf + PHYS_PAGE
            );
            assert_eq!(std::ptr::read_volatile((home + 4) as *const u32), 0x1357_2468);
            assert_eq!(std::ptr::read_volatile((home + 12) as *const u32), 0xBEEF_0003);
            assert_eq!(LAST_MOVE_COPY_HELD_STATE.with(|c| c.get()), Some(true), "unmap_away must hold STATE during authoritative copy");
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: home, tile: true });

            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            let obs = observed.lock().unwrap();
            assert_eq!(obs.len(), 6, "each of the 3 shown moves must copy once without STATE and once with STATE");
            for (move_idx, pair) in obs.chunks_exact(2).enumerate() {
                let (from0, shown0, held0, _) = pair[0];
                let (from1, shown1, held1, dst_word0_before_second) = pair[1];
                assert_eq!(from0, from1, "move {move_idx}: both copies must read from the same source");
                assert!(!held0, "move {move_idx}: first (warm) copy must run without STATE");
                assert!(held1, "move {move_idx}: second (authoritative) copy must run with STATE held");
                assert_eq!(
                    dst_word0_before_second, 0xABCD_EF01,
                    "move {move_idx}: destination must already hold warm-copied bytes before second copy under STATE"
                );
                assert_eq!(
                    shown0,
                    mirrors::Shows::Page { at: from0, tile: true },
                    "move {move_idx}: mirrors::shows must still name old place {from0:#x} before warm copy"
                );
                assert_eq!(
                    shown1,
                    mirrors::Shows::Page { at: from1, tile: true },
                    "move {move_idx}: mirrors::shows must still name old place {from1:#x} before authoritative copy"
                );
            }
        }

        // Part 2: Hold `STATE` on this thread while a mover thread moves `home -> c_buf` with
        // `home` shown in `SOURCES`. Wait deterministically via the mover's pre-STATE hook (not
        // global `AWAY.try_lock`), record observations while `STATE` is held, and assert only
        // after releasing `STATE` so a failure cannot poison `STATE`.
        {
            let _src_guard = crate::hle::d3d12x::sparse::register_test_source_run(home, home + PHYS_PAGE);
            let hold = crate::hle::d3d12x::sparse::hold_state_for_test();
            let (at_state_tx, at_state_rx) = mpsc::channel();
            let mover = std::thread::spawn(move || {
                crate::hle::d3d12x::sparse::set_before_copy_and_move_state(Some(Box::new(move || {
                    let _ = at_state_tx.send(());
                })));
                let mut arr = [p];
                let got = MapTitlePhysicalPages(c_buf as *mut c_void, 1, 0, mem::PAGE_READWRITE, arr.as_mut_ptr()) as usize;
                crate::hle::d3d12x::sparse::set_before_copy_and_move_state(None);
                got
            });
            let reached_state_wait = at_state_rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
            std::thread::sleep(std::time::Duration::from_millis(5));
            let shown_while_waiting = mirrors::shows(g_buf);
            let dst_va = crate::hle::d3d12x::sparse::cpu_of(g_buf + 8);
            if dst_va == home + 8 {
                std::ptr::write_volatile(dst_va as *mut u32, 0xDEAD_C0DE);
            }
            drop(hold);
            let mapped_at = mover.join().unwrap();
            assert!(reached_state_wait, "mover did not reach STATE wait");
            assert_eq!(mapped_at, c_buf);
            assert_eq!(
                shown_while_waiting,
                mirrors::Shows::Page { at: home, tile: true },
                "mover waiting for STATE must not publish c_buf before copying"
            );
            assert_eq!(dst_va, home + 8);
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: c_buf, tile: true });
            assert_eq!(
                std::ptr::read_volatile((c_buf + 8) as *const u32),
                0xDEAD_C0DE,
                "write through cpu_of while mover waited for STATE must survive into c_buf"
            );
        }

        // Part 3: With NO `SOURCES` entry for `c_buf`, moving `c_buf -> c_buf + PHYS_PAGE` must
        // finish WHILE `STATE` is held by this thread (fast path publishes under `SOURCES` without
        // waiting for `STATE`). Also verify a no-copy move (`page_placed`, never-used page) ends
        // while `STATE` is held.
        {
            let hold = crate::hle::d3d12x::sparse::hold_state_for_test();
            let (done_tx, done_rx) = mpsc::channel();
            let mover = std::thread::spawn(move || {
                let mut arr = [p];
                LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
                let got = MapTitlePhysicalPages((c_buf + PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, arr.as_mut_ptr()) as usize;
                let held = LAST_MOVE_COPY_HELD_STATE.with(|c| c.get());
                let _ = done_tx.send((got, held));
            });
            let result_while_held = done_rx.recv_timeout(std::time::Duration::from_secs(5));
            let shown_while_held = mirrors::shows(g_buf);
            drop(hold);
            mover.join().unwrap();
            let (got, held) = result_while_held.expect("unshown move must finish while STATE is held");
            assert_eq!(got, c_buf + PHYS_PAGE);
            assert_eq!(held, Some(false), "unshown move must copy without holding STATE");
            assert_eq!(shown_while_held, mirrors::Shows::Page { at: c_buf + PHYS_PAGE, tile: true });
            assert_eq!(std::ptr::read_volatile((c_buf + PHYS_PAGE + 8) as *const u32), 0xDEAD_C0DE);

            // 3b) No-copy move (`page_placed`, never-used lazy page unmapped back home) also
            // finishes while `STATE` is held when `SOURCES` does not show `from`.
            if let Some(mut extra) = sparse_pages(1) {
                let p2 = extra[0];
                let h2 = page_home(p2).unwrap();
                let mut arr2 = [p2];
                assert_eq!(
                    MapTitlePhysicalPages(c_buf as *mut c_void, 1, 0, mem::PAGE_READWRITE, arr2.as_mut_ptr()) as usize,
                    c_buf
                );
                let r2 = [[0u32, 0, 1]];
                assert_eq!(
                    mirrors::apply_batches(1, [batch(g_buf + PHYS_PAGE, &r2)].as_ptr() as usize, c_buf, 1),
                    Some(mirrors::Mapped { mapped: 1, ..mirrors::Mapped::default() })
                );
                assert_eq!(mirrors::shows(g_buf + PHYS_PAGE), mirrors::Shows::Page { at: c_buf, tile: true });

                let hold2 = crate::hle::d3d12x::sparse::hold_state_for_test();
                let (d2_tx, d2_rx) = mpsc::channel();
                let mover2 = std::thread::spawn(move || {
                    let mut z = [0usize];
                    let got = MapTitlePhysicalPages(c_buf as *mut c_void, 1, 0, mem::PAGE_READWRITE, z.as_mut_ptr()) as usize;
                    let _ = d2_tx.send(got);
                });
                let res2 = d2_rx.recv_timeout(std::time::Duration::from_secs(5));
                let shown2 = mirrors::shows(g_buf + PHYS_PAGE);
                drop(hold2);
                mover2.join().unwrap();
                assert_eq!(res2.expect("no-copy page_placed must finish while STATE is held"), c_buf);
                assert_eq!(shown2, mirrors::Shows::Page { at: h2, tile: true });
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, extra.as_mut_ptr());
            }
        }

        // Part 4: No initial `SOURCES` entry, then a tile is linked over `from` during the
        // unlocked copy (`BEFORE_MOVE_COPY`) and bytes land in `from`. The second `SOURCES` check
        // must detect the link, fall back to a second copy under `STATE`, and preserve the landed
        // bytes in the destination.
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let held_log: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
            let late_guard: Arc<Mutex<Option<crate::hle::d3d12x::sparse::TestSourceRunGuard>>> = Arc::new(Mutex::new(None));
            let calls_cb = Arc::clone(&calls);
            let held_cb = Arc::clone(&held_log);
            let guard_cb = Arc::clone(&late_guard);
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |from, _to| {
                    let idx = calls_cb.fetch_add(1, AOrd::AcqRel);
                    let held_now = crate::hle::d3d12x::sparse::state_held_by_current_thread();
                    held_cb.lock().unwrap().push(held_now);
                    if idx == 0 {
                        *guard_cb.lock().unwrap() = Some(crate::hle::d3d12x::sparse::register_test_source_run(from, from + PHYS_PAGE));
                        std::ptr::write_volatile((from + 16) as *mut u32, 0x7788_99AA);
                    }
                }));
            });
            let mut zero = [0usize];
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            assert_eq!(
                MapTitlePhysicalPages((c_buf + PHYS_PAGE) as *mut c_void, 1, 0, mem::PAGE_READWRITE, zero.as_mut_ptr()) as usize,
                c_buf + PHYS_PAGE
            );
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            drop(late_guard.lock().unwrap().take());
            assert_eq!(calls.load(AOrd::Acquire), 2, "link during copy must trigger a second copy under STATE");
            assert_eq!(*held_log.lock().unwrap(), vec![false, true]);
            assert_eq!(LAST_MOVE_COPY_HELD_STATE.with(|c| c.get()), Some(true));
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: home, tile: true });
            assert_eq!(
                std::ptr::read_volatile((home + 16) as *const u32),
                0x7788_99AA,
                "bytes landed after link during unlocked copy must survive into destination"
            );
        }

        // Part 5: A tile is BOTH linked AND unlinked over `from` during the unlocked copy (with
        // bytes landing in between). `Sources::link_gen` must detect the transient link and force
        // a second copy under `STATE` even though `from` is unshown again at the second look.
        {
            let calls = Arc::new(AtomicUsize::new(0));
            let held_log: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(Vec::new()));
            let calls_cb = Arc::clone(&calls);
            let held_cb = Arc::clone(&held_log);
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |from, _to| {
                    let idx = calls_cb.fetch_add(1, AOrd::AcqRel);
                    let held_now = crate::hle::d3d12x::sparse::state_held_by_current_thread();
                    held_cb.lock().unwrap().push(held_now);
                    if idx == 0 {
                        let transient = crate::hle::d3d12x::sparse::register_test_source_run(from, from + PHYS_PAGE);
                        std::ptr::write_volatile((from + 20) as *mut u32, 0x3344_5566);
                        drop(transient);
                    }
                }));
            });
            LAST_MOVE_COPY_HELD_STATE.with(|c| c.set(None));
            assert_eq!(
                MapTitlePhysicalPages(c_buf as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
                c_buf
            );
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            assert_eq!(calls.load(AOrd::Acquire), 2, "link+unlink during copy must trip link_gen and recopy under STATE");
            assert_eq!(*held_log.lock().unwrap(), vec![false, true]);
            assert_eq!(LAST_MOVE_COPY_HELD_STATE.with(|c| c.get()), Some(true));
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: c_buf, tile: true });
            assert_eq!(
                std::ptr::read_volatile((c_buf + 20) as *const u32),
                0x3344_5566,
                "bytes landed during transient link+unlink must survive into destination"
            );
        }

        // Part 6: Relink-only move (`c_buf` -> plain non-graphics, non-UMA `plain_dst`, where
        // `tile == false` so `follow` is empty and `relink` contains `g_buf`): `remapped(&relink)`
        // and `note_known_write` must NOT have fired yet at the time of `copy_nonoverlapping`,
        // and MUST both be visible once the move returns.
        {
            let _refresh = crate::hle::d3d12x::title_textures::hold_refresh_for_test();
            let plain_dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            assert!(plain_dst != 0);
            crate::hle::d3d12x::title_textures::forget_known_in(plain_dst, PHYS_PAGE);
            crate::hle::d3d12x::sparse::clear_test_remap(g_buf);
            let _ = crate::hle::d3d12x::sparse::map_mirror(g_buf, PHYS_PAGE);

            let snap: Arc<Mutex<Vec<(bool, bool, mirrors::Shows)>>> = Arc::new(Mutex::new(Vec::new()));
            let snap_cb = Arc::clone(&snap);
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |_from, to| {
                    let in_remaps = crate::hle::d3d12x::sparse::remaps_contains(g_buf);
                    let known_empty = crate::hle::d3d12x::title_textures::known_in(to, PHYS_PAGE).is_empty();
                    let shown = mirrors::shows(g_buf);
                    snap_cb.lock().unwrap().push((in_remaps, known_empty, shown));
                }));
            });
            assert_eq!(
                MapTitlePhysicalPages(plain_dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize,
                plain_dst
            );
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);

            let s = snap.lock().unwrap();
            assert_eq!(s.len(), 1);
            assert_eq!(s[0], (false, true, mirrors::Shows::Page { at: c_buf, tile: true }), "remapped and note_known_write must not run before copy and publish");
            assert!(crate::hle::d3d12x::sparse::remaps_contains(g_buf), "relinked tile must be queued in REMAPS after move");
            assert_eq!(
                crate::hle::d3d12x::title_textures::known_in(plain_dst, PHYS_PAGE),
                vec![(plain_dst, PHYS_PAGE)],
                "whole move must record note_known_write at destination after copy and publish"
            );
            assert_eq!(mirrors::shows(g_buf), mirrors::Shows::Page { at: plain_dst, tile: false });

            let mut zero = [0usize];
            let _ = MapTitlePhysicalPages(plain_dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, zero.as_mut_ptr());
            crate::hle::d3d12x::sparse::clear_test_remap(g_buf);
            crate::hle::d3d12x::title_textures::forget_known_in(plain_dst, PHYS_PAGE);
            let _ = mem::VirtualFree(plain_dst as *mut c_void, 0, mem::MEM_RELEASE);
        }

        // Unmap cleanly before releasing test resources.
        let _ = mirrors::place_gone(g_buf, 2 * PHYS_PAGE);
        mirrors::released(g_buf);
        mirrors::released(cv);
        let mut free_arr = [p];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, free_arr.as_mut_ptr());
        let _ = VirtualFree(c_buf as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// When `unmap_away` removes `at` from `away.at` and calls `home_again(away, home, at)` while
/// `at` is ALSO sitting in `away.gone` (because `at`'s original home page moved away earlier
/// in the same scatter), `keep_out` must keep `at` committed until `copy_nonoverlapping`
/// finishes copying the unmapped page's bytes home.
#[test]
fn home_again_keep_out_preserves_source_page_when_it_sits_in_away_gone() {
    const CHILD: &str = "UCL_TEST_HOME_AGAIN_KEEP_OUT_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::page_moves::home_again_keep_out_preserves_source_page_when_it_sits_in_away_gone",
            CHILD,
            "home_again decommitted source page `at` in away.gone before copying its bytes",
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
        let Some(pages) = sparse_pages(3) else {
            child_skip("no sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let (h0, h1, h2) = (page_home(p0).unwrap(), page_home(p1).unwrap(), page_home(p2).unwrap());
        let x0 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let x1 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x0 != 0 && x1 != 0);

        // Commit p0 at H0, then map foreign page p2 at H1 (p1's home) so H1 holds p2's only
        // bytes (`0x5566_7788`) while p2's own home H2 is uncommitted (`MEM_RESERVE`).
        let mut one0 = [p0];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one0.as_mut_ptr()) as usize, h0);
        std::ptr::write_volatile(h0 as *mut u32, 0x1111_2222);
        let mut one2 = [p2];
        assert_eq!(MapTitlePhysicalPages(h1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, one2.as_mut_ptr()) as usize, h1);
        const PAT_P2: u32 = 0x5566_7788;
        std::ptr::write_volatile(h1 as *mut u32, PAT_P2);
        assert!(!committed_page(h2));

        // Scatter `[(x0, p0), (x1, p1), (h1, 0)]`:
        // 1) p0 moves away -> H0 enters `away.gone`.
        // 2) p1 (not in `away.page`, H1 committed) moves away -> H1 enters `away.gone` while
        //    `away.at[H1] == p2`.
        // 3) Unmapping H1 removes H1 from `away.at` and calls `home_again(away, H2, H1)`.
        //    Fail H2's commit until H0 is given back: `keep_out = &[H2, H1]` must keep H1
        //    committed so `copy_nonoverlapping(H1 -> H2)` copies PAT_P2 without faulting.
        let base_given = HOMES_GIVEN_BACK.with(|c| c.get());
        let addrs = [x0 as *mut c_void, x1 as *mut c_void, h1 as *mut c_void];
        let mut sp = [p0 as u64, p1 as u64, 0u64];
        let ok = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                start <= h2 && h2 < start + len && HOMES_GIVEN_BACK.with(|c| c.get()) - base_given < 1
            });
            XMemMapPhysicalPagesScatter(addrs.as_ptr(), 3, sp.as_mut_ptr())
        };
        assert_eq!(ok, 1);
        assert!(committed_page(h2));
        assert_eq!(std::ptr::read_volatile(h2 as *const u32), PAT_P2);
    }
}

/// During a scatter, `commit_homes_with_aliases`'s `keep_range` must prevent mid-call
/// `give_back_homes_except` from stripping a target lazy sparse home that is currently waiting
/// in `away.gone` if the target commit fails.
#[test]
fn commit_homes_with_aliases_keep_range_preserves_target_home_in_gone() {
    struct Guard {
        pages: Vec<usize>,
        vas: Vec<usize>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            lazy::set_sparse_cpu_for_tests(None);
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                for &va in &self.vas {
                    if va != 0 {
                        let _ = MapTitlePhysicalPages(va as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                    }
                }
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                for &va in &self.vas {
                    if va != 0 {
                        let _ = mem::VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
                    }
                }
            }
        }
    }

    unsafe {
        let Some(pages) = sparse_pages(2) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p0, p1) = (pages[0], pages[1]);
        let (h0, h1) = (page_home(p0).unwrap(), page_home(p1).unwrap());
        let x0 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let x1 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(x0 != 0 && x1 != 0);
        let _guard = Guard { pages: pages.clone(), vas: vec![x0, x1] };

        lazy::set_sparse_cpu_for_tests(Some(true));
        let mut one0 = [p0];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one0.as_mut_ptr()) as usize, h0);
        assert!(lazy::sparse_is_marked(h0) && !committed_page(h0));
        let mut one1 = [p1];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, h1);
        std::ptr::write_volatile(h1 as *mut u32, 0x2222_3333);
        assert!(committed_page(h1));

        // Scatter:
        // 0) (x1, p1): H1 (committed) enters `away.gone`.
        // 1) (x0, p0): x0 is plain memory (`defer_cpu`), p0 maps lazily, H0 (lazy) enters `away.gone`.
        //    In `after_each(1)`, touch x0 so p0 is committed (forces `copy_back_homes` to include H0).
        // 2) (h0, p0): `commit_homes_with_aliases` tries to commit H0 while the hook rejects H0;
        //    `give_back_homes_except` decommits H1 but `keep_range` must keep H0's lazy mark intact.
        let addrs = [x1 as *mut c_void, x0 as *mut c_void, h0 as *mut c_void];
        let mut sp = [p1 as u64, p0 as u64, p0 as u64];
        let mut h0_marked_after_fail = false;
        let ok = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| start <= h0 && h0 < start + len);
            test_scatter_with_hook(&addrs, &mut sp, |step| {
                if step == 1 {
                    std::ptr::write_volatile(x0 as *mut u32, 0xCAFE_5555);
                } else if step == 2 {
                    h0_marked_after_fail = lazy::sparse_is_marked(h0);
                }
            })
        };
        assert!(!ok, "expected step 2 to fail under persistent commit-fail hook");
        assert!(
            h0_marked_after_fail,
            "give_back_homes_except stripped target home H0 ({h0:#x}) despite keep_range"
        );
    }
}

/// When a mid-call `commit_cpu_with_away` inside a multi-page `MapTitlePhysicalPages` gives
/// back `away.gone`, it must invalidate `cached_states` and `(at_run, home_run)` so a later
/// page targeting a just-decommitted address sees `fresh = true` (lazy mark) rather than the
/// stale pre-call `at_comm = true`.
#[test]
fn multi_page_map_mid_call_give_back_invalidates_cached_states() {
    struct Guard {
        pages: Vec<usize>,
        ha: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            lazy::set_sparse_cpu_for_tests(None);
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if self.ha != 0 {
                    let _ = MapTitlePhysicalPages(self.ha as *mut c_void, 4, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
                }
                let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
            }
        }
    }

    unsafe {
        let Some(block) = sparse_pages(4) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let Some(extra) = sparse_pages(2) else {
            let mut block = block;
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), block.len(), block.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (pa, _pb, _pc, p0) = (block[0], block[1], block[2], block[3]);
        let (p1, p2) = (extra[0], extra[1]);
        let ha = page_home(pa).unwrap();
        let hc = ha + 2 * PHYS_PAGE;
        let h0 = page_home(p0).unwrap();
        assert_eq!(h0, ha + 3 * PHYS_PAGE, "expected contiguous 4-page home block");
        let h1 = page_home(p1).unwrap();
        let h2 = page_home(p2).unwrap();
        let mut all_pages = block;
        all_pages.extend(extra);
        let _guard = Guard { pages: all_pages, ha };

        // Commit H0 (p0) and H1 (p1); leave Ha, Hb, Hc, and H2 (never-used p2) uncommitted.
        lazy::set_sparse_cpu_for_tests(Some(false));
        let mut one0 = [p0];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one0.as_mut_ptr()) as usize, h0);
        std::ptr::write_volatile(h0 as *mut u32, 0x1111_2222);
        let mut one1 = [p1];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one1.as_mut_ptr()) as usize, h1);
        std::ptr::write_volatile(h1 as *mut u32, 0x3333_4444);
        assert!(!committed_page(ha) && !committed_page(hc) && !committed_page(h2));

        // Switch on `UCL_SPARSE_LAZY_CPU=1` and run 4-page `MapTitlePhysicalPages(ha, [p0, 0, p1, p2])`:
        // - Pre-loop snapshots `cached_states[3].0 = true` (H0 committed) and does not pre-commit
        //   `i = 0` or `i = 2` (run length 1 separated by page 0).
        // - `i = 0` maps p0 at Ha and moves H0 into `away.gone`.
        // - `i = 2` maps p1 at Hc; hook fails Hc until H0 is given back, decommitting H0 mid-call.
        // - `i = 3` maps never-used p2 at H0: with `cache_valid` invalidated, H0 is seen as
        //   uncommitted (`fresh = true`) and lazily marked instead of eagerly committed.
        lazy::set_sparse_cpu_for_tests(Some(true));
        let base_given = HOMES_GIVEN_BACK.with(|c| c.get());
        let mut map_list = [p0, 0, p1, p2];
        let mapped = {
            let _hook = lazy::set_commit_fail_hook(move |start, len| {
                start <= hc && hc < start + len && HOMES_GIVEN_BACK.with(|c| c.get()) - base_given < 1
            });
            MapTitlePhysicalPages(ha as *mut c_void, 4, 0, mem::PAGE_READWRITE, map_list.as_mut_ptr()) as usize
        };
        assert_eq!(mapped, ha);
        assert_eq!(std::ptr::read_volatile(ha as *const u32), 0x1111_2222);
        assert_eq!(std::ptr::read_volatile(hc as *const u32), 0x3333_4444);
        assert!(
            !committed_page(h0) && lazy::sparse_is_marked(h0),
            "stale cached_states survived mid-call give_back_homes: H0 ({h0:#x}) was eagerly committed instead of lazy-marked"
        );
    }
}

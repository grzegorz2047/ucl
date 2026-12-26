use super::*;

/// The page-mapping method's batches decode to (GPU-view page, pool page or unmapped) in the
/// call's order, from the destination's page on; a call with anything wrong in it gives
/// nothing at all.
#[test]
fn the_page_mapping_batches_are_decoded_whole() {
    use mirrors::{decode_batches, PAGE};
    let (d, d2, pool, pool_pages) = (0x7100_0004_0000usize, 0x7300_0000_0000usize, 0x7200_0000_0000usize, 64u32);
    unsafe {
        // two pool pages from 10 on, one page kept, pool page 5 three times, one unmapped;
        // then a second batch of two pages
        let r1 = [[0, 10, 2], [3, 0, 1], [1, 5, 3], [2, 0, 1]];
        let r2 = [[0, 0, 2]];
        let b = [batch(d + 0x1234, &r1), batch(d2, &r2)];
        let want = vec![
            (d, Some(pool + 10 * PAGE)),
            (d + PAGE, Some(pool + 11 * PAGE)),
            (d + 3 * PAGE, Some(pool + 5 * PAGE)),
            (d + 4 * PAGE, Some(pool + 5 * PAGE)),
            (d + 5 * PAGE, Some(pool + 5 * PAGE)),
            (d + 6 * PAGE, None),
            (d2, Some(pool)),
            (d2 + PAGE, Some(pool + PAGE)),
        ];
        assert_eq!(decode_batches(2, b.as_ptr() as usize, pool, pool_pages), Some(want));
        // a batch with no ranges gives nothing and refuses nothing
        let none = Batch { dest: d as u64, ranges_n: 0, _pad: 0, ranges: 0 };
        assert_eq!(decode_batches(1, [none].as_ptr() as usize, pool, pool_pages), Some(Vec::new()));
        assert_eq!(decode_batches(0, 0, pool, pool_pages), Some(Vec::new()), "no batches");

        // bad calls: a range leaving the pool (after a good one), an unknown kind, ranges and
        // batches that are not readable, more than MOST pages
        let leaves = [[0, 0, 1], [0, 63, 2]];
        assert_eq!(decode_batches(1, [batch(d, &leaves)].as_ptr() as usize, pool, pool_pages), None);
        let one_out = [[1, 64, 1]];
        assert_eq!(decode_batches(1, [batch(d, &one_out)].as_ptr() as usize, pool, pool_pages), None);
        let unknown = [[7, 0, 1]];
        assert_eq!(decode_batches(1, [batch(d, &unknown)].as_ptr() as usize, pool, pool_pages), None);
        let unreadable = Batch { dest: d as u64, ranges_n: 1, _pad: 0, ranges: 0 };
        assert_eq!(decode_batches(1, [unreadable].as_ptr() as usize, pool, pool_pages), None);
        assert_eq!(decode_batches(1, 0, pool, pool_pages), None, "batches not readable");
        let many = [[2, 0, (1 << 20) + 1]];
        assert_eq!(decode_batches(1, [batch(d, &many)].as_ptr() as usize, pool, pool_pages), None);
        assert_eq!(decode_batches((1 << 20) + 1, b.as_ptr() as usize, pool, pool_pages), None);
    }
}

/// GPU-view pages the page-mapping method names record the physical page the title had
/// mapped at their pool page, where UCL keeps it now and whether a tile may show it there –
/// also when the title mapped it elsewhere before the call; a pool page with no page, and an
/// unmapped page, show nothing; a page not named shows the CPU view. The same mapping named
/// again changes nothing, a bad call records nothing, the views' release drops their pages.
#[test]
fn gpu_view_pages_record_the_physical_page_mapped_into_them() {
    use mirrors::{apply_batches, resolve, shown_at, shows, touched, Mapped, Shows, PAGE};
    const SIZE: usize = 199 * PAGE;
    let g = 0x7270_0000_0000usize;
    let null = std::ptr::null_mut();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let [a, b, c] = pages;
        let cv = cpu_view(SIZE, g);
        // the pool, a graphics reservation: page a used at pool page 1, b never used at 2,
        // nothing at 0; c mapped at pool page 3, then kept in plain memory
        let pool = reserve_watched(4 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let plain = mem::VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(pool != 0 && plain != 0);
        for (at, page) in [(pool + PAGE, a), (pool + 2 * PAGE, b), (pool + 3 * PAGE, c), (plain, c)] {
            let mut one = [page];
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, at);
        }
        *((pool + PAGE) as *mut u32) = 0xA;

        // pool pages 0 to 2 at view pages 2 to 4, page 5 left as it is, 6 unmapped; and two
        // pages outside any view
        let r1 = [[0, 0, 3], [3, 0, 1], [2, 0, 1]];
        let r2 = [[1, 1, 2]];
        let bs = [batch(g + 2 * PAGE + 0x10, &r1), batch(pool, &r2)];
        assert_eq!(apply_batches(2, bs.as_ptr() as usize, pool, 4), Some(Mapped { mapped: 2, unmapped: 1, empty: 1, elsewhere: 2 }));
        assert_eq!(shows(g + 8), Shows::Same(cv + 8), "never named");
        assert_eq!(shows(g + 2 * PAGE), Shows::Nothing, "no page at pool page 0");
        assert_eq!(shows(g + 3 * PAGE + 8), Shows::Page { at: pool + PAGE + 8, tile: true });
        assert_eq!(shows(g + 4 * PAGE), Shows::Page { at: pool + 2 * PAGE, tile: true }, "a page never used is kept where it was mapped");
        assert_eq!(shows(g + 5 * PAGE + 8), Shows::Same(cv + 5 * PAGE + 8), "kind 3 leaves it");
        assert_eq!(shows(g + 6 * PAGE), Shows::Nothing, "unmapped");
        assert_eq!(shows(pool), Shows::NoView);
        assert!(shown_at(pool).is_none() && shown_at(pool + PAGE).is_none(), "outside any view: not recorded");
        assert_eq!(shown_at(g + 3 * PAGE).map(|e| e.page), Some(a));
        // one address a page, view pages 1 to 6
        let mut at = Vec::new();
        assert_eq!(resolve(g + PAGE + 0x10, 5 * PAGE, &mut at), Some([2, 0, 2, 2]));
        assert_eq!(crate::hle::kernelx::mirrors::unmapped_pages(g + PAGE + 0x10, 5 * PAGE), (2, 6));
        assert_eq!(at, vec![(cv + PAGE) | 1, 0, pool + PAGE, pool + 2 * PAGE, (cv + 5 * PAGE) | 1, 0]);
        assert_eq!(resolve(g + 20 * PAGE, PAGE, &mut at), None, "no page named");
        assert!(at.is_empty());
        assert!(touched(g + 3 * PAGE + 0x100, 4) && touched(g, 3 * PAGE));
        assert!(!touched(g, 2 * PAGE) && !touched(g + 7 * PAGE, 30 * PAGE));

        // the title maps a into the CPU view (its bytes move there); a call made after that
        // still finds a by its pool address, kept at the CPU view's same offset
        let mut one = [a];
        assert_eq!(MapTitlePhysicalPages((cv + 7 * PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, cv + 7 * PAGE);
        assert_eq!(*((cv + 7 * PAGE) as *const u32), 0xA);
        let r = [[0, 1, 1]];
        assert_eq!(apply_batches(1, [batch(g + 7 * PAGE, &r)].as_ptr() as usize, pool, 4), Some(Mapped { mapped: 1, ..Mapped::default() }));
        assert_eq!(shows(g + 7 * PAGE + 4), Shows::Page { at: cv + 7 * PAGE + 4, tile: true });
        assert_eq!(resolve(g + 7 * PAGE, PAGE, &mut at), Some([0, 1, 0, 0]));
        assert_eq!(at, vec![cv + 7 * PAGE]);
        // the same mapping named again changes nothing
        let before = shown_at(g + 7 * PAGE);
        assert_eq!(apply_batches(1, [batch(g + 7 * PAGE, &r)].as_ptr() as usize, pool, 4), Some(Mapped { mapped: 1, ..Mapped::default() }));
        assert_eq!(shown_at(g + 7 * PAGE), before, "neither its call nor its place in the log");
        // a bad call records nothing
        let bad = [[0, 1, 1], [0, 3, 2]];
        assert_eq!(apply_batches(1, [batch(g + 8 * PAGE, &bad)].as_ptr() as usize, pool, 4), None);
        assert_eq!(shows(g + 8 * PAGE), Shows::Same(cv + 8 * PAGE));
        // a page kept outside graphics memory: no tile may show it there
        let r = [[1, 3, 1]];
        assert_eq!(apply_batches(1, [batch(g + 9 * PAGE, &r)].as_ptr() as usize, pool, 4), Some(Mapped { mapped: 1, ..Mapped::default() }));
        assert_eq!(shows(g + 9 * PAGE), Shows::Page { at: plain, tile: false });
        // remapped to pool page 1: a, with a later call
        let call = shown_at(g + 9 * PAGE).unwrap().call;
        let r = [[0, 1, 1]];
        assert_eq!(apply_batches(1, [batch(g + 9 * PAGE, &r)].as_ptr() as usize, pool, 4), Some(Mapped { mapped: 1, ..Mapped::default() }));
        assert!(shown_at(g + 9 * PAGE).is_some_and(|e| e.page == a && e.call > call));
        assert_eq!(shows(g + 9 * PAGE), Shows::Page { at: cv + 7 * PAGE, tile: true });

        // the pages unmapped and freed, then the views released: their pages go with them
        let mut none = [0usize];
        for at in [pool + 2 * PAGE, plain, cv + 7 * PAGE] {
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, at);
        }
        assert_eq!(FreeTitlePhysicalPages(null, 3, pages.as_mut_ptr()), 1);
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(shows(g + 3 * PAGE), Shows::NoView);
        assert!((0..10).all(|k| shown_at(g + k * PAGE).is_none()), "released with its view");
        assert!(!touched(g, SIZE));
        assert_eq!(VirtualFree(pool as *mut c_void, 0, mem::MEM_RELEASE), 1);
        mem::VirtualFree(plain as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// A GPU-view page follows its physical page where UCL keeps it: mapped elsewhere (its bytes
/// move there), unmapped (home, with its bytes), mapped at the CPU view's same offset, and a
/// page never used mapped elsewhere (a place not committed yet). A move is no change of what
/// the page shows; a freed page shows nothing.
#[test]
fn a_gpu_view_page_follows_its_physical_page() {
    use mirrors::{apply_batches, resolve, shown_at, shows, Shown, Shows, PAGE};
    const SIZE: usize = 137 * PAGE;
    let g = 0x7280_0000_0000usize;
    let null = std::ptr::null_mut();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let [a, b] = pages;
        let (home_a, home_b) = (page_home(a).unwrap(), page_home(b).unwrap());
        let cv = cpu_view(SIZE, g);
        // the pool and another address, graphics reservations both
        let pool = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let r = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert!(pool != 0 && r != 0);
        for (at, page) in [(pool, a), (pool + PAGE, b)] {
            let mut one = [page];
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, at);
        }
        *((pool + 0x10) as *mut u32) = 0xA;
        // a at view pages 2 and 5, b (never used) at 3
        let (r1, r2) = ([[0, 0, 2]], [[0, 0, 1]]);
        let bs = [batch(g + 2 * PAGE, &r1), batch(g + 5 * PAGE, &r2)];
        assert!(apply_batches(2, bs.as_ptr() as usize, pool, 2).is_some());
        assert_eq!(shows(g + 2 * PAGE), Shows::Page { at: pool, tile: true });
        let first = shown_at(g + 2 * PAGE).unwrap();

        // mapped elsewhere: its bytes move, both view pages follow, what they show is unchanged
        let mut one = [a];
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r);
        assert_eq!(*((r + 0x10) as *const u32), 0xA);
        for k in [2, 5] {
            assert_eq!(shows(g + k * PAGE + 0x10), Shows::Page { at: r + 0x10, tile: true });
        }
        assert!(shown_at(g + 2 * PAGE).is_some_and(|e| e.page == a && e.call == first.call && e.seq == first.seq), "a move is no change");
        // unmapped there: home, with its bytes
        let mut none = [0usize];
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r);
        assert_eq!(shows(g + 5 * PAGE), Shows::Page { at: home_a, tile: true });
        assert_eq!(*((home_a + 0x10) as *const u32), 0xA);
        // mapped at the CPU view's offset of view page 2: kept at the same offset there, and
        // elsewhere for view page 5
        assert_eq!(MapTitlePhysicalPages((cv + 2 * PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, cv + 2 * PAGE);
        assert_eq!(*((cv + 2 * PAGE + 0x10) as *const u32), 0xA);
        let mut at = Vec::new();
        assert_eq!(resolve(g + 2 * PAGE, PAGE, &mut at), Some([0, 1, 0, 0]));
        assert_eq!(resolve(g + 5 * PAGE, PAGE, &mut at), Some([1, 0, 0, 0]));
        assert_eq!(at, vec![cv + 2 * PAGE]);
        // b, never used, mapped elsewhere: its place follows, not committed (unless its home
        // is committed memory: then its bytes were copied)
        let mut one = [b];
        assert_eq!(MapTitlePhysicalPages((r + PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r + PAGE);
        assert_eq!(shows(g + 3 * PAGE), Shows::Page { at: r + PAGE, tile: true });
        assert_eq!(committed_page(r + PAGE), !lazy_home(home_b));
        assert_eq!(first, shown_at(g + 2 * PAGE).map(|e| Shown { at: first.at, tile: first.tile, ..e }).unwrap(), "only the place changed");

        // freed (unmapped first): what the view pages showed is gone, a change of what they show
        for at in [cv + 2 * PAGE, r + PAGE] {
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, at);
        }
        assert_eq!(FreeTitlePhysicalPages(null, 2, pages.as_mut_ptr()), 1);
        for k in [2, 3, 5] {
            assert_eq!(shows(g + k * PAGE), Shows::Nothing);
        }
        assert!(shown_at(g + 2 * PAGE).is_some_and(|e| e.page == 0 && e.at == 0 && e.seq > first.seq));
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!((0..8).all(|k| shown_at(g + k * PAGE).is_none()));
        for q in [pool, r] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
    }
}

/// When a shown page moves, the tiles of its GPU-view pages follow it from a place a tile
/// could show to another such place (`sparse::moved`, from the place it left). They are linked
/// again when it goes to plain memory (no tile may show it there), and when it comes back
/// from there: no tile was linked over plain memory, so none can follow it.
#[test]
fn a_page_leaving_plain_memory_has_the_tiles_over_it_linked_again() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    const SIZE: usize = 223 * PAGE;
    let g = 0x72D0_0000_0000usize;
    let null = std::ptr::null_mut();
    let placed = || PLACED.with(|s| s.take());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let a = pages[0];
        let home = page_home(a).unwrap();
        let cv = cpu_view(SIZE, g);
        // the pool and another address, graphics reservations both; and plain memory
        let pool = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let r = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let plain = mem::VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(pool != 0 && r != 0 && plain != 0);
        let (mut one, mut none) = ([a], [0usize]);
        assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, pool);
        *(pool as *mut u32) = 0xA;
        // a at view pages 1 and 2
        let ranges = [[1, 0, 2]];
        assert!(apply_batches(1, [batch(g + PAGE, &ranges)].as_ptr() as usize, pool, 1).is_some());
        assert_eq!(shows(g + PAGE), Shows::Page { at: pool, tile: true });
        let views = vec![g + PAGE, g + 2 * PAGE];
        placed();

        // mapped in plain memory: linked again (to nothing there)
        assert_eq!(MapTitlePhysicalPages(plain as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, plain);
        assert_eq!(shows(g + 2 * PAGE), Shows::Page { at: plain, tile: false });
        assert_eq!(placed(), vec![(a, 0, plain, vec![], views.clone())]);
        // from there to a graphics reservation: linked again, to the new place
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r);
        assert_eq!(*(r as *const u32), 0xA);
        assert_eq!(shows(g + PAGE), Shows::Page { at: r, tile: true });
        assert_eq!(placed(), vec![(a, 0, r, vec![], views.clone())]);
        // from there to another: they follow it from the place it left
        assert_eq!(MapTitlePhysicalPages((r + PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r + PAGE);
        assert_eq!(placed(), vec![(a, r, r + PAGE, views.clone(), vec![])]);
        // unmapped: home, with its bytes; they follow it there
        assert_eq!(MapTitlePhysicalPages((r + PAGE) as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r + PAGE);
        assert_eq!(shows(g + PAGE), Shows::Page { at: home, tile: true });
        assert_eq!(placed(), vec![(a, r + PAGE, home, views.clone(), vec![])]);

        assert_eq!(FreeTitlePhysicalPages(null, 1, pages.as_mut_ptr()), 1);
        for q in [cv, pool, r] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
        mem::VirtualFree(plain as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// The title's release of a block of unified memory (MEM_GRAPHICS) that holds the place of a
/// shown page is told to sparse as the whole block; the page shows nothing from then on and
/// the title's mapping there is forgotten – before the block can be handed out again.
#[test]
fn the_release_of_unified_memory_under_a_shown_page_leaves_it_showing_nothing() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    const SIZE: usize = 227 * PAGE;
    let g = 0x72E0_0000_0000usize;
    let null = std::ptr::null_mut();
    let kept = || KEPT_GOING.with(|s| s.take());
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let Some(block) = u.alloc(2 * PAGE, PAGE).map(|p| p as usize) else { return crate::gpu::recomp::runner::skip_test("no room in unified memory") };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let cv = cpu_view(SIZE, g);
        // the page mapped in the block, at view page 1
        let mut one = [pages[0]];
        assert_eq!(MapTitlePhysicalPages((block + PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, block + PAGE);
        let ranges = [[0, 1, 1]];
        assert!(apply_batches(1, [batch(g + PAGE, &ranges)].as_ptr() as usize, block, 2).is_some());
        assert_eq!(shows(g + PAGE), Shows::Page { at: block + PAGE, tile: true });
        kept();

        assert_eq!(VirtualFree(block as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(kept(), vec![(block, 2 * PAGE, true)], "the whole block, still committed");
        assert_eq!(shows(g + PAGE), Shows::Nothing);
        assert!(AWAY.lock().unwrap().as_ref().is_some_and(|a| !a.title.contains(block + PAGE)), "the title's mapping there is forgotten");

        // (freed while mapped there: the address keeps its bytes)
        assert_eq!(FreeTitlePhysicalPages(null, 1, pages.as_mut_ptr()), 1);
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// The changed pages of a GPU view are told in the order of their last change, each once,
/// with the call that changed it last; a move is no change; `most` hands them out one by one
/// and the range keeps other pages out; the pages of a released view are not told.
#[test]
fn changed_gpu_view_pages_are_told_once_in_order() {
    use mirrors::{apply_batches, changes_since, shown_at, shows, Shows, PAGE};
    const SIZE: usize = 139 * PAGE;
    let g = 0x7290_0000_0000usize;
    let (lo, hi, all) = (g, g + SIZE, usize::MAX);
    let null = std::ptr::null_mut();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let cv = cpu_view(SIZE, g);
        let pool = reserve_watched(3 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let r = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert!(pool != 0 && r != 0);
        assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 3, 0, 4, pages.as_mut_ptr()) as usize, pool);
        let apply = |ranges: &[[u32; 3]], at: usize| assert!(apply_batches(1, [batch(at, ranges)].as_ptr() as usize, pool, 3).is_some());
        let call = |k: usize| shown_at(g + k * PAGE).unwrap().call;
        let (start, got) = changes_since(0, lo, hi, all);
        assert!(got.is_empty(), "a view of the test's own");

        // one call of three pages
        apply(&[[0, 0, 3]], g + PAGE);
        let c1 = call(1);
        let (s1, got) = changes_since(start, lo, hi, all);
        assert_eq!(got, vec![(g + PAGE, c1), (g + 2 * PAGE, c1), (g + 3 * PAGE, c1)]);
        assert!(changes_since(s1, lo, hi, all).1.is_empty(), "told once");
        // remapped: that page comes again, last, with its new call
        apply(&[[0, 2, 1]], g + PAGE);
        assert!(call(1) > c1);
        let (s2, got) = changes_since(s1, lo, hi, all);
        assert_eq!(got, vec![(g + PAGE, call(1))]);
        // a move is no change: the page of view page 2 mapped elsewhere
        let mut one = [pages[1]];
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r);
        assert_eq!(shows(g + 2 * PAGE), Shows::Page { at: r, tile: true });
        let (s3, got) = changes_since(s2, lo, hi, all);
        assert!(got.is_empty(), "a move");
        // view page 2 unmapped, then 3, then 2 mapped again: 3 and 2, once each
        apply(&[[2, 0, 1]], g + 2 * PAGE);
        apply(&[[2, 0, 1]], g + 3 * PAGE);
        apply(&[[0, 1, 1]], g + 2 * PAGE);
        assert_eq!(shows(g + 2 * PAGE), Shows::Page { at: r, tile: true });
        let want = vec![(g + 3 * PAGE, call(3)), (g + 2 * PAGE, call(2))];
        assert!(call(2) > call(3));
        assert_eq!(changes_since(s3, lo, hi, all).1, want);
        // one at a time
        let (t1, got) = changes_since(s3, lo, hi, 1);
        assert_eq!(got, want[..1]);
        let (t2, got) = changes_since(t1, lo, hi, 1);
        assert_eq!(got, want[1..]);
        assert!(changes_since(t2, lo, hi, 1).1.is_empty());
        // the range: view page 3 alone
        assert_eq!(changes_since(s3, g + 3 * PAGE, g + 4 * PAGE, all).1, want[..1]);

        // released with the view: none of them is told
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(changes_since(start, lo, hi, all).1.is_empty());
        assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 3, 0, 4, std::ptr::null_mut()) as usize, pool);
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, r);
        assert_eq!(FreeTitlePhysicalPages(null, 3, pages.as_mut_ptr()), 1);
        for q in [pool, r] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
    }
}

/// A write where a mapped page is kept reaches every GPU-view page that shows it, and none
/// once the page left that address; a write to the CPU view reaches the GPU-view page at the
/// same offset only while the page-mapping method never named that page. The 16 MiB blocks
/// of the places follow.
#[test]
fn a_write_where_a_page_is_kept_is_a_write_to_the_views_showing_it() {
    use mirrors::{apply_batches, shown_blocks, shown_blocks_for_gpu_blocks, shown_gen, views_of_written, PAGE, WATCH_BLOCK, WATCH_BLOCK_SHIFT};
    const SIZE: usize = 149 * PAGE;
    const BLOCK: usize = WATCH_BLOCK;
    let g = 0x72A0_0000_0000usize;
    let null = std::ptr::null_mut();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let cv = cpu_view(SIZE, g);
        // the pool in a 2 MiB block of the test's own
        let space = reserve_watched(2 * BLOCK, 0x2000, mem::PAGE_READWRITE) as usize;
        let r = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert!(space != 0 && r != 0);
        let pool = (space + BLOCK - 1) & !(BLOCK - 1);
        assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, pool);
        *(pool as *mut u32) = 1;
        let gen = shown_gen();
        // the page at view pages 1 and 4
        let ranges = [[0, 0, 1]];
        let bs = [batch(g + PAGE, &ranges), batch(g + 4 * PAGE, &ranges)];
        assert!(apply_batches(2, bs.as_ptr() as usize, pool, 1).is_some());
        assert!(shown_blocks().contains(&(pool, pool + BLOCK)) && shown_gen() > gen);
        let (matched, all_bytes) = shown_blocks_for_gpu_blocks(&[g >> WATCH_BLOCK_SHIFT]);
        assert!(matched.contains(&(pool, pool + BLOCK)), "matching GPU-view block must include pool block");
        assert!(all_bytes >= BLOCK);
        let (unrelated, _) = shown_blocks_for_gpu_blocks(&[(g >> WATCH_BLOCK_SHIFT) + 8]);
        assert!(!unrelated.contains(&(pool, pool + BLOCK)), "unwatched GPU-view block must exclude unrelated pool block");
        let twins = |dirty: &[usize]| {
            let mut v = Vec::new();
            views_of_written(dirty, &mut v);
            v.sort_unstable();
            v
        };
        assert_eq!(twins(&[pool + 0x1000, pool + 0x3000]), vec![g + PAGE + 0x1000, g + PAGE + 0x3000, g + 4 * PAGE + 0x1000, g + 4 * PAGE + 0x3000]);
        // moved: the address it left reaches none of them, its new place both
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, r);
        assert!(twins(&[pool + 0x1000]).is_empty());
        assert_eq!(twins(&[r + 0x2000]), vec![g + PAGE + 0x2000, g + 4 * PAGE + 0x2000]);
        let rb = r & !(BLOCK - 1);
        assert!(!shown_blocks().contains(&(pool, pool + BLOCK)) && shown_blocks().contains(&(rb, rb + BLOCK)));
        // the CPU view under a page never named reaches it; under a mapped or unmapped one, not
        assert_eq!(twins(&[cv + 6 * PAGE + 0x2000, cv + 6 * PAGE + 0x5000]), vec![g + 6 * PAGE + 0x2000, g + 6 * PAGE + 0x5000]);
        assert!(twins(&[cv + PAGE + 0x2000]).is_empty(), "mapped");
        assert!(apply_batches(1, [batch(g + 6 * PAGE, &[[2, 0, 1]])].as_ptr() as usize, pool, 1).is_some());
        assert!(twins(&[cv + 6 * PAGE + 0x2000]).is_empty(), "unmapped");

        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(twins(&[r + 0x2000]).is_empty(), "released with the view");
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, r);
        assert_eq!(FreeTitlePhysicalPages(null, 1, pages.as_mut_ptr()), 1);
        for q in [space, r] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
    }
}

/// While GPU views show mapped pages, memory of no pair is told to sparse before it goes (a
/// tile may show a page kept there): the address a page leaves, while still committed; the
/// home given back once the page was mapped away from it again; the release of the block's
/// home. The release of the pool leaves the page kept there showing nothing.
#[test]
fn memory_under_a_shown_page_is_told_to_sparse_before_it_goes() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    const SIZE: usize = 151 * PAGE;
    let g = 0x72B0_0000_0000usize;
    let null = std::ptr::null_mut();
    let kept = || KEPT_GOING.with(|s| s.take());
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let [a, b] = pages;
        let home = page_home(a).unwrap();
        let cv = cpu_view(SIZE, g);
        let pool = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        let r = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert!(pool != 0 && r != 0);
        for (at, page) in [(pool, a), (pool + PAGE, b)] {
            let mut one = [page];
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, at);
            *(at as *mut u32) = page as u32;
        }
        // a at view page 1, b at 2
        let ranges = [[0, 0, 2]];
        assert!(apply_batches(1, [batch(g + PAGE, &ranges)].as_ptr() as usize, pool, 2).is_some());
        assert_eq!(shows(g + PAGE), Shows::Page { at: pool, tile: true });
        SOURCES_GOING.with(|s| s.borrow_mut().clear());
        kept();

        // a mapped elsewhere: the address it leaves is told while still committed
        let (mut one, mut none) = ([a], [0usize]);
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r);
        assert_eq!(kept(), vec![(pool, PAGE, true)]);
        assert!(!committed_page(pool));
        // unmapped there (home), then mapped elsewhere again: the home is given back, told while
        // still committed (a home in committed memory stays)
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r);
        assert_eq!(kept(), vec![(r, PAGE, true)]);
        assert_eq!(shows(g + PAGE), Shows::Page { at: home, tile: true });
        assert_eq!(MapTitlePhysicalPages((r + PAGE) as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r + PAGE);
        assert_eq!(*((r + PAGE) as *const u32), a as u32);
        assert_eq!(kept(), if lazy_home(home) { vec![(home, PAGE, true)] } else { Vec::new() });
        assert_eq!(shows(g + PAGE), Shows::Page { at: r + PAGE, tile: true });
        assert!(SOURCES_GOING.with(|s| s.take()).is_empty(), "no pair");

        // the pool released: b, kept there, shows nothing; a is kept elsewhere
        assert_eq!(VirtualFree(pool as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!(kept(), vec![(pool, 2 * PAGE, false)]);
        assert_eq!(shows(g + 2 * PAGE), Shows::Nothing);
        assert_eq!(shows(g + PAGE), Shows::Page { at: r + PAGE, tile: true });
        // a home again, then both freed: the release of their home block is told
        assert_eq!(MapTitlePhysicalPages((r + PAGE) as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r + PAGE);
        kept();
        assert_eq!(FreeTitlePhysicalPages(null, 2, pages.as_mut_ptr()), 1);
        assert_eq!(kept(), vec![(home, 2 * PAGE, true)]);
        assert_eq!(shows(g + PAGE), Shows::Nothing);
        for q in [cv, r] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
    }
}

/// A page mapped at another page's home, then the whole allocation mapped back home: the
/// first page goes home and leaves that address committed, as the second one's home.
#[test]
fn a_page_away_at_another_home_goes_home_with_it() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let (q, p) = (pages[0], pages[1]);
        let h = page_home(p).unwrap();
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let s = r as *mut c_void;
        let mut one = [p as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(&s, 1, one.as_mut_ptr()), 1);
        *(s as *mut u32) = 7;
        let at = h as *mut c_void;
        let mut one = [q as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(&at, 1, one.as_mut_ptr()), 1);
        *(h as *mut u32) = 9;
        let home = MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pages.as_mut_ptr()) as usize;
        assert_eq!(home, page_home(q).unwrap());
        assert_eq!(*(home as *const u32), 9);
        assert_eq!(*(h as *const u32), 7);
        assert!(!committed_page(r));
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Timing (`--ignored --nocapture`; `UCL_SCATTER_PAGES=4096,8192`): pages written at their
/// home, scattered from there into a reservation in one call, scattered again in reverse,
/// and mapped back home.
#[test]
#[ignore]
fn scatter_timing() {
    let sizes: Vec<usize> = std::env::var("UCL_SCATTER_PAGES").ok().map_or(vec![4096, 8192, 16384], |v| v.split(',').map(|s| s.parse().unwrap()).collect());
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    for n in sizes {
        unsafe {
            let mut cnt = n;
            let mut pages = vec![0usize; n];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut cnt, pages.as_mut_ptr()), 1);
            let h = MapTitlePhysicalPages(std::ptr::null_mut(), n, 0, 4, pages.as_mut_ptr()) as usize;
            assert!(h != 0);
            for i in 0..n {
                *((h + i * PHYS_PAGE) as *mut u32) = i as u32 + 1;
            }
            let r = mem::VirtualAlloc(std::ptr::null(), n * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            let addrs: Vec<*mut c_void> = (0..n).map(|i| (r + i * PHYS_PAGE) as *mut c_void).collect();
            let mut ids: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
            let t = std::time::Instant::now();
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), n, ids.as_mut_ptr()), 1);
            let from_home = ms(t);
            ids.reverse();
            let t = std::time::Instant::now();
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), n, ids.as_mut_ptr()), 1);
            let reverse = ms(t);
            for i in (0..n).step_by(97) {
                assert_eq!(*((r + i * PHYS_PAGE) as *const u32), (n - i) as u32);
            }
            let t = std::time::Instant::now();
            assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), n, 0, 4, pages.as_mut_ptr()) as usize, h);
            let back = ms(t);
            for i in (0..n).step_by(97) {
                assert_eq!(*((h + i * PHYS_PAGE) as *const u32), i as u32 + 1);
            }
            eprintln!("scatter_timing pages={n} from_home={from_home:.1}ms reverse={reverse:.1}ms back_home={back:.1}ms");
            FreeTitlePhysicalPages(std::ptr::null_mut(), n, pages.as_mut_ptr());
            mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// A no-access graphics reservation of 64 KiB pages is the GPU view of the CPU-readable one
/// of its size before it: textures there read the CPU view (`title_textures`).
#[test]
fn gpu_view_reservations_name_their_cpu_view() {
    // (addresses far above anything Windows hands out: only the bookkeeping is tested)
    let (a, b, size) = (0x7000_0000_0000usize, 0x7006_0000_0000usize, 0x6_0000_0000usize);
    let other = 0x7010_0000_0000usize;
    mirrors::reserved(a, size, 0x2040_2000, mem::PAGE_READWRITE);
    mirrors::reserved(other, 0x1000_0000, 0x2040_2000, mem::PAGE_READWRITE); // another size
    assert_eq!(mirrors::source(b + 0x1234_0000), None, "no GPU view yet");
    mirrors::reserved(b, size, 0x2040_2000, 0x801);
    assert_eq!(mirrors::source(b), Some(a));
    assert_eq!(mirrors::source(b + 0x4524_0000), Some(a + 0x4524_0000));
    assert_eq!(mirrors::source(b + size), None, "past its end");
    assert_eq!(mirrors::source(a + 0x10), None, "the CPU view is no GPU view");
    // committed memory or other protections are no GPU views
    let c = 0x7020_0000_0000usize;
    mirrors::reserved(c, size, 0x2040_3000, 0x801);
    assert_eq!(mirrors::source(c), None);
    mirrors::released(a);
    assert_eq!(mirrors::source(b), None, "released with its CPU view");
    mirrors::released(other);
}

/// A pair that forms or goes is a change of what the GPU view shows: readers of GPU views
/// (`gpu_view_map_changes`) look at its range again – once paired, a texture placed there
/// before reads the CPU view, and once unpaired it no longer does.
#[test]
fn a_gpu_view_pair_that_forms_or_goes_is_a_change_of_the_view() {
    // (addresses far above anything Windows hands out: only the bookkeeping is tested)
    let (a, b, size) = (0x7100_0000_0000usize, 0x7106_0000_0000usize, 0x6_1000_0000usize);
    let seen = |since: u64| gpu_view_map_changes(since).unwrap_or_default().contains(&(b, b + size));
    assert!(!mirrors::would_pair(size));
    mirrors::reserved(a, size, 0x2040_2000, mem::PAGE_READWRITE);
    assert!(mirrors::would_pair(size), "a CPU view waits for its GPU view");
    let before = gpu_view_map_gen();
    assert!(mirrors::reserved(b, size, 0x2040_2000, 0x801));
    assert!(!mirrors::would_pair(size));
    assert!(gpu_view_map_gen() > before && seen(before), "the pair is a change of the view");
    let paired = gpu_view_map_gen();
    mirrors::released(b);
    assert_eq!(mirrors::source(b), None);
    assert!(gpu_view_map_gen() > paired && seen(paired), "the end of the pair is a change too");
    // the CPU view waits again; released with it, a GPU view goes too
    assert!(mirrors::would_pair(size));
    assert!(mirrors::reserved(b, size, 0x2040_2000, 0x801));
    let paired = gpu_view_map_gen();
    mirrors::released(a);
    assert!(seen(paired), "a GPU view whose CPU view went");
    assert!(!mirrors::would_pair(size) && !mirrors::reserved(b, size, 0x2040_2000, 0x801));
}

/// After a release drops a physical page's mapping (setting GPU-view places to `Nothing`),
/// mapping the page back at its home (`MapTitlePhysicalPages(NULL, ...)`) must restore the
/// GPU view's place to its home via `page_placed`.
#[test]
fn mapping_at_home_after_release_restores_gpu_view_place() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    const RESERVE_PLACEHOLDER: u32 = 0x40000;
    const REPLACE_PLACEHOLDER: u32 = 0x4000;
    const PRESERVE: u32 = mem::MEM_RELEASE | 2;
    const GRAIN: usize = crate::gpu::uma::GRAIN;
    let placed = || PLACED.with(|s| s.take());
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        let g_base = 0x7320_0000_0000usize;
        let cv = cpu_view(241 * PAGE, g_base);
        let ranges = [[0, 0, 1]];

        let cases = [
            ("watched-used", true),
            ("watched-lazy", false),
            ("uma-used", true),
            ("sparse-used", true),
            ("ph-release", true),
            ("ph-preserve", true),
            ("fixed-used", true),
        ];
        for (idx, &(label, touch)) in cases.iter().enumerate() {
            let mut n = 1usize;
            let mut p = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p.as_mut_ptr()), 1);
            let b = p[0];
            let home = page_home(b).unwrap();
            let g = g_base + (idx + 1) * PAGE;

            let (pool, is_ph_preserve) = match label {
                "watched-used" | "watched-lazy" => {
                    let a = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
                    assert_ne!(a, 0);
                    (a, false)
                }
                "uma-used" => {
                    let a = u.alloc(PAGE, PAGE).expect("uma alloc") as usize;
                    (a, false)
                }
                "sparse-used" => {
                    let a = VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
                    assert!(a != 0 && u.is_sparse(a));
                    (a, false)
                }
                "ph-release" | "ph-preserve" => {
                    let a = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
                    assert_ne!(a, 0);
                    assert_eq!(VirtualAlloc(a as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, a);
                    (a, label == "ph-preserve")
                }
                "fixed-used" => {
                    let a = (0..8)
                        .find_map(|_| {
                            let probe = mem::VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                            assert!(!probe.is_null());
                            assert_eq!(mem::VirtualFree(probe, 0, mem::MEM_RELEASE), 1);
                            // Another test thread in the shared process may claim `probe` in between.
                            let a = VirtualAlloc(probe, PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
                            (a != 0).then_some(a)
                        })
                        .expect("could not reserve a fixed address");
                    (a, false)
                }
                _ => unreachable!(),
            };

            assert_eq!(MapTitlePhysicalPages(pool as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, pool);
            if touch {
                std::ptr::write_volatile(pool as *mut u32, 0x4242_0000 | idx as u32);
            }
            assert!(apply_batches(1, [batch(g, &ranges)].as_ptr() as usize, pool, 1).is_some());
            assert!(matches!(shows(g), Shows::Page { at, .. } if at == pool), "{label}: initial show");

            if is_ph_preserve {
                assert_eq!(VirtualFree(pool as *mut c_void, GRAIN, PRESERVE), 1);
                assert_eq!(VirtualFree(pool as *mut c_void, 0, mem::MEM_RELEASE), 1);
            } else {
                assert_eq!(VirtualFree(pool as *mut c_void, 0, mem::MEM_RELEASE), 1);
            }
            assert_eq!(shows(g), Shows::Nothing, "{label}: release must clear show to Nothing");

            placed();
            let mapped_home = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize;
            assert_eq!(mapped_home, home, "{label}: Map(NULL) must return home");
            std::ptr::write_volatile(home as *mut u32, 0x9999_0000 | idx as u32);
            assert_eq!(shows(g), Shows::Page { at: home, tile: true }, "{label}: at-home map must restore GPU view place");
            assert!(
                placed().iter().any(|&(pg, from, at, ref follow, ref relink)| {
                    pg == b && from == 0 && at == home && follow.is_empty() && relink == &vec![g]
                }),
                "{label}: expected page_placed relink for g"
            );
            let mut views = Vec::new();
            mirrors::views_of_written(&[home], &mut views);
            assert!(
                views.contains(&g),
                "{label}: views_of_written must report g for home"
            );
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p.as_mut_ptr()), 1);
        }

        // Two contiguous pages mapped at home in one call: each GPU-view page receives its own
        // page's home (`home + i * PAGE`), and a second at-home map emits no duplicate move.
        let (mut n2, mut p2) = (2usize, [0usize; 2]);
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n2, p2.as_mut_ptr()), 1);
        let home2 = page_home(p2[0]).unwrap();
        assert_eq!(page_home(p2[1]), Some(home2 + PAGE));
        let pool2 = reserve_watched(2 * PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert_ne!(pool2, 0);
        assert_eq!(MapTitlePhysicalPages(pool2 as *mut c_void, 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, pool2);
        for i in 0..2usize {
            std::ptr::write_volatile((pool2 + i * PAGE) as *mut u32, 0x5151_0000 | i as u32);
        }
        let g2 = g_base + 16 * PAGE;
        let two = [[0, 0, 2]];
        assert!(apply_batches(1, [batch(g2, &two)].as_ptr() as usize, pool2, 2).is_some());
        assert_eq!(shows(g2 + PAGE), Shows::Page { at: pool2 + PAGE, tile: true });
        assert_eq!(VirtualFree(pool2 as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert_eq!((shows(g2), shows(g2 + PAGE)), (Shows::Nothing, Shows::Nothing));
        placed();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, home2);
        assert_eq!(shows(g2), Shows::Page { at: home2, tile: true });
        assert_eq!(shows(g2 + PAGE), Shows::Page { at: home2 + PAGE, tile: true });
        assert_eq!(
            placed(),
            vec![
                (p2[0], 0, home2, Vec::new(), vec![g2]),
                (p2[1], 0, home2 + PAGE, Vec::new(), vec![g2 + PAGE]),
            ]
        );
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, mem::PAGE_READWRITE, p2.as_mut_ptr()) as usize, home2);
        assert!(placed().is_empty(), "second at-home map should not emit another page_placed");
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, p2.as_mut_ptr()), 1);

        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Whole-page `MEM_DECOMMIT` and replaced-placeholder `MEM_RELEASE`/`PRESERVE` must notify
/// GPU views showing those pages (`page_placed` to home on decommit, `place_gone` to `Nothing`
/// on placeholder release/preserve).
#[test]
fn gpu_views_notified_on_decommit_and_placeholder_release() {
    use mirrors::{apply_batches, shows, Shows, PAGE};
    const RESERVE_PLACEHOLDER: u32 = 0x40000;
    const REPLACE_PLACEHOLDER: u32 = 0x4000;
    const PRESERVE: u32 = mem::MEM_RELEASE | 2;
    const GRAIN: usize = crate::gpu::uma::GRAIN;
    let placed = || PLACED.with(|s| s.take());
    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        let g_base = 0x72F0_0000_0000usize;
        let cv = cpu_view(251 * PAGE, g_base);
        let ranges = [[0, 0, 1]];

        // A) Whole-page decommit in both `reserve_watched` and sparse reservation moves view to home.
        for (idx, use_sparse) in [(0usize, false), (1usize, true)] {
            let mut n = 1usize;
            let mut p = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p.as_mut_ptr()), 1);
            let q = p[0];
            let home = page_home(q).unwrap();
            let r = if use_sparse {
                let a = VirtualAlloc(std::ptr::null(), PAGE, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE) as usize;
                assert!(a != 0 && u.is_sparse(a));
                a
            } else {
                let a = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
                assert!(a != 0 && !u.is_sparse(a));
                a
            };
            let dst = reserve_watched(PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
            assert_ne!(dst, 0);
            assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, r);
            std::ptr::write_volatile(r as *mut u32, 0x7777_0000 | idx as u32);
            let g = g_base + (idx + 1) * PAGE;
            assert!(apply_batches(1, [batch(g, &ranges)].as_ptr() as usize, r, 1).is_some());
            assert_eq!(shows(g), Shows::Page { at: r, tile: true });

            placed();
            assert_eq!(VirtualFree(r as *mut c_void, PAGE, mem::MEM_DECOMMIT), 1);
            assert_eq!(shows(g), Shows::Page { at: home, tile: true }, "use_sparse={use_sparse}: decommit did not move view to home");
            assert_eq!(placed(), vec![(q, r, home, vec![g], Vec::new())]);

            // Moving Q elsewhere afterwards updates `shows(g)` to the new destination.
            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, dst);
            assert_eq!(shows(g), Shows::Page { at: dst, tile: true });
            assert_eq!(VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE), 1);
            assert_eq!(VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE), 1);
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p.as_mut_ptr()), 1);
        }

        // B) Placeholder MEM_RELEASE and PRESERVE clear GPU views to `Nothing`.
        for (idx, use_preserve) in [(2usize, false), (3usize, true)] {
            let mut n = 1usize;
            let mut p = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, p.as_mut_ptr()), 1);
            let ph = VirtualAlloc(std::ptr::null(), GRAIN, mem::MEM_RESERVE | RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS) as usize;
            assert_ne!(ph, 0);
            assert_eq!(VirtualAlloc(ph as *const c_void, GRAIN, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE) as usize, ph);
            assert_eq!(MapTitlePhysicalPages(ph as *mut c_void, 1, 0, mem::PAGE_READWRITE, p.as_mut_ptr()) as usize, ph);
            std::ptr::write_volatile(ph as *mut u32, 0x8888_0000 | idx as u32);
            let g = g_base + (idx + 1) * PAGE;
            assert!(apply_batches(1, [batch(g, &ranges)].as_ptr() as usize, ph, 1).is_some());
            assert_eq!(shows(g), Shows::Page { at: ph, tile: true });

            if use_preserve {
                assert_eq!(VirtualFree(ph as *mut c_void, GRAIN, PRESERVE), 1);
                assert_eq!(shows(g), Shows::Nothing, "placeholder PRESERVE did not clear GPU view");
                assert_eq!(VirtualFree(ph as *mut c_void, 0, mem::MEM_RELEASE), 1);
            } else {
                assert_eq!(VirtualFree(ph as *mut c_void, 0, mem::MEM_RELEASE), 1);
                assert_eq!(shows(g), Shows::Nothing, "placeholder MEM_RELEASE did not clear GPU view");
            }
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, p.as_mut_ptr()), 1);
        }
        assert_eq!(VirtualFree(cv as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Exercises `home_again`'s own fallback reclaim loop after both the call budget and ballast
/// are spent: mode `"recovers"` loops across multiple rounds and restores every page's bytes;
/// mode `"ends"` stops at `reclaim_fatal_limit()` with `COMMIT_FAILED_STATUS` (and exits with
/// a distinct code if a 10 s safety stop trips).
#[test]
fn home_again_fallback_reclaim_recovers_and_stops_at_fatal_limit() {
    const MODE_ENV: &str = "UCL_TEST_HOME_AGAIN_FALLBACK_MODE";
    let Ok(mode) = std::env::var(MODE_ENV) else {
        for (m, expect_code) in [("recovers", 0), ("ends", lazy::COMMIT_FAILED_STATUS)] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "hle::kernelx::tests::gpu_views::home_again_fallback_reclaim_recovers_and_stops_at_fatal_limit",
                    "--nocapture",
                ])
                .env(MODE_ENV, m)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let code = out.status.code();
            if code == Some(0) {
                if let Some(reason) = stdout.lines().find_map(|l| l.strip_prefix("CHILD_SKIP: ")) {
                    return crate::gpu::recomp::runner::skip_test(reason);
                }
            }
            assert_eq!(
                code,
                Some(expect_code),
                "home_again fallback mode={m} unexpected exit (expected {expect_code}, got {code:?}): {stdout}\n{stderr}"
            );
            if expect_code == 0 {
                assert!(stdout.contains("1 passed"), "mode={m} did not pass: {stdout}\n{stderr}");
            }
        }
        return;
    };

    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    use std::time::{Duration, Instant};

    unsafe {
        assert!(crate::alloc_guard::set_ballast(PHYS_PAGE), "child must set ballast");
        assert!(crate::alloc_guard::release_ballast(), "child must spend ballast beforehand");
        assert!(!crate::alloc_guard::ballast_held());

        let Some(pages) = sparse_pages(2) else {
            child_skip("no sparse homes");
        };
        let dst = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(dst, 0);
        let mut homes = Vec::with_capacity(2);
        let mut addrs = Vec::with_capacity(2);
        for i in 0..2 {
            let mut one = [pages[i]];
            let at = dst + i * PHYS_PAGE;
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, at);
            std::ptr::write_volatile(at as *mut u32, 0xFACE_1000 + i as u32);
            let h = page_home(pages[i]).unwrap();
            assert!(!committed_page(h));
            homes.push(h);
            addrs.push(at as *mut c_void);
        }

        let _budget = set_away_call_budget_for_test(Duration::ZERO);
        let homes_clone = homes.clone();
        match mode.as_str() {
            "recovers" => {
                let credits = Arc::new(AtomicUsize::new(0));
                let rounds = Arc::new(AtomicUsize::new(0));
                let c_fail = Arc::clone(&credits);
                let c_rec = Arc::clone(&credits);
                let r_rec = Arc::clone(&rounds);
                let _fail = lazy::set_commit_fail_hook(move |start, len| {
                    let touches = homes_clone.iter().any(|&h| start <= h && h < start + len);
                    if !touches {
                        return false;
                    }
                    if len > PHYS_PAGE {
                        return true;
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
                    let r = r_rec.fetch_add(1, AOrd::AcqRel) + 1;
                    // Grant a credit only on every 2nd fallback round so the while-loop is exercised.
                    if r.is_multiple_of(2) {
                        c_rec.fetch_add(1, AOrd::AcqRel);
                    }
                    true
                });
                assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, std::ptr::null_mut()), 1);
                assert!(rounds.load(AOrd::Acquire) >= 4, "expected >= 2 fallback rounds per page");
                for i in 0..2 {
                    assert!(committed_page(homes[i]));
                    assert_eq!(std::ptr::read_volatile(homes[i] as *const u32), 0xFACE_1000 + i as u32);
                }
            }
            "ends" => {
                let _lim = lazy::set_reclaim_fatal_limit_for_test(Duration::from_millis(80));
                let t_start = Instant::now();
                let _fail = lazy::set_commit_fail_hook(move |start, len| {
                    homes_clone.iter().any(|&h| start <= h && h < start + len)
                });
                let _rec = lazy::set_reclaim_views_hook(move || {
                    if t_start.elapsed() >= Duration::from_secs(10) {
                        // Distinct non-COMMIT_FAILED_STATUS exit code so a lost limit is caught.
                        std::process::exit(99);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    true
                });
                let _ = XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, std::ptr::null_mut());
                std::process::exit(98);
            }
            other => panic!("unexpected mode {other}"),
        }
        let mut free_arr = [pages[0], pages[1]];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, free_arr.as_mut_ptr());
        let _ = mem::VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// `FreeTitlePhysicalPages` opens ONE `AwayReclaimScope` across all dying blocks freed in one
/// call rather than resetting the budget per block.
#[test]
fn free_title_physical_pages_shares_one_reclaim_budget_across_dying_blocks() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };

    unsafe {
        let Some(b1) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let Some(b2) = sparse_pages(1) else {
            let mut f = [b1[0]];
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, f.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let Some(foreign) = sparse_pages(2) else {
            let mut f = [b1[0], b2[0]];
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, f.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (p_b1, p_b2) = (b1[0], b2[0]);
        let (fp1, fp2) = (foreign[0], foreign[1]);
        let (h_b1, h_b2) = (page_home(p_b1).unwrap(), page_home(p_b2).unwrap());
        let (h_f1, h_f2) = (page_home(fp1).unwrap(), page_home(fp2).unwrap());

        let mut a1 = [fp1];
        let mut a2 = [fp2];
        assert_eq!(MapTitlePhysicalPages(h_b1 as *mut c_void, 1, 0, mem::PAGE_READWRITE, a1.as_mut_ptr()) as usize, h_b1);
        assert_eq!(MapTitlePhysicalPages(h_b2 as *mut c_void, 1, 0, mem::PAGE_READWRITE, a2.as_mut_ptr()) as usize, h_b2);
        std::ptr::write_volatile(h_b1 as *mut u32, 0x1111_AAAA);
        std::ptr::write_volatile(h_b2 as *mut u32, 0x2222_BBBB);
        assert!(!committed_page(h_f1) && !committed_page(h_f2));

        let credits = Arc::new(AtomicUsize::new(0));
        let hook_calls = Arc::new(AtomicUsize::new(0));
        let c_fail = Arc::clone(&credits);
        let c_rec = Arc::clone(&credits);
        let hc = Arc::clone(&hook_calls);
        {
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                let touches = (start <= h_f1 && h_f1 < start + len) || (start <= h_f2 && h_f2 < start + len);
                if !touches {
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
                hc.fetch_add(1, AOrd::AcqRel);
                c_rec.fetch_add(1, AOrd::AcqRel);
                true
            });
            let mut free_both = [p_b1, p_b2];
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, free_both.as_mut_ptr()), 1);
        }

        assert_eq!(hook_calls.load(AOrd::Acquire), 2, "expected 1 reclaim round per foreign home");
        let (logged_rounds, _) = LAST_AWAY_RECLAIM_CALL.with(|c| c.get());
        assert_eq!(
            logged_rounds, 2,
            "FreeTitlePhysicalPages must record combined rounds across all dying blocks in one scope"
        );
        assert_eq!(std::ptr::read_volatile(h_f1 as *const u32), 0x1111_AAAA);
        assert_eq!(std::ptr::read_volatile(h_f2 as *const u32), 0x2222_BBBB);

        let mut free_foreign = [fp1, fp2];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, free_foreign.as_mut_ptr());
    }
}

/// `write_physical_pages` (`resolve_physical_pages`) shares a single call reclaim budget across
/// all pages of the call (including when `Away` is `None`), spends ballast when the budget runs
/// out, and writes exact bytes.
#[test]
fn write_physical_pages_respects_call_reclaim_budget_and_spends_ballast() {
    const CHILD: &str = "UCL_TEST_WRITE_PHYS_BUDGET_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::gpu_views::write_physical_pages_respects_call_reclaim_budget_and_spends_ballast",
            CHILD,
            "write_physical_pages call budget test failed",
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
        let Some(pages) = sparse_pages(N) else {
            child_skip("no sparse homes");
        };
        let homes: Vec<usize> = pages.iter().map(|&p| page_home(p).unwrap()).collect();
        for &h in &homes {
            assert!(!committed_page(h));
        }
        let payload: Vec<u8> = (0..N * PHYS_PAGE).map(|i| ((i / PHYS_PAGE) as u8).wrapping_mul(17).wrapping_add(3)).collect();

        let credits = Arc::new(AtomicUsize::new(0));
        let rounds = Arc::new(AtomicUsize::new(0));
        let homes_clone = homes.clone();
        let c_fail = Arc::clone(&credits);
        let c_rec = Arc::clone(&credits);
        let r_rec = Arc::clone(&rounds);
        let wrote = {
            let _budget = set_away_call_budget_for_test(Duration::from_millis(20));
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                let touches = homes_clone.iter().any(|&h| start <= h && h < start + len);
                if !touches {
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
            write_physical_pages(&pages, 0, &payload)
        };
        assert!(wrote, "write_physical_pages must succeed after spending ballast");
        let total_rounds = rounds.load(AOrd::Acquire);
        assert!(
            (1..N / K).contains(&total_rounds),
            "resolve_physical_pages must stop reclaiming within call budget (got {total_rounds} of {} rounds)",
            N / K
        );
        assert!(!crate::alloc_guard::ballast_held(), "ballast must be spent after call budget runs out");
        let (logged_rounds, _) = LAST_AWAY_RECLAIM_CALL.with(|c| c.get());
        assert_eq!(logged_rounds, total_rounds as u64);

        let mut readback = vec![0u8; payload.len()];
        assert!(read_physical_pages(&pages, 0, &mut readback));
        assert_eq!(readback, payload);

        let mut free_arr = pages;
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), N, free_arr.as_mut_ptr());
    }
}

/// Every reclaim loop (`commit_cpu_alloc`, `commit_cpu_with_away`, `map_pages` move loop, and
/// `home_again` fallback) makes one unconditional commit attempt after the loop ends, so
/// memory freed just as reclaim returns `false` still succeeds.
#[test]
fn reclaim_loops_retry_commit_once_more_when_reclaim_returns_false() {
    const CHILD: &str = "UCL_TEST_FINAL_RETRY_HOME_AGAIN";
    if std::env::var(CHILD).is_ok() {
        use std::sync::{
            atomic::{AtomicBool, Ordering as AOrd},
            Arc,
        };
        use std::time::Duration;
        unsafe {
            assert!(crate::alloc_guard::set_ballast(PHYS_PAGE));
            assert!(crate::alloc_guard::release_ballast());
            let Some(pages) = sparse_pages(1) else {
                child_skip("no sparse homes");
            };
            let p = pages[0];
            let h = page_home(p).unwrap();
            let dst = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            assert_ne!(dst, 0);
            let mut one = [p];
            assert_eq!(MapTitlePhysicalPages(dst as *mut c_void, 1, 0, mem::PAGE_READWRITE, one.as_mut_ptr()) as usize, dst);
            std::ptr::write_volatile(dst as *mut u32, 0xABCD_4321);
            assert!(!committed_page(h));

            let fail_flag = Arc::new(AtomicBool::new(true));
            let ff_fail = Arc::clone(&fail_flag);
            let ff_rec = Arc::clone(&fail_flag);
            let _budget = set_away_call_budget_for_test(Duration::ZERO);
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= h && h < start + len && ff_fail.load(AOrd::Acquire)
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                ff_rec.store(false, AOrd::Release);
                false
            });
            let addrs = [dst as *mut c_void];
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, std::ptr::null_mut()), 1);
            assert!(committed_page(h));
            assert_eq!(std::ptr::read_volatile(h as *const u32), 0xABCD_4321);
            let mut free_arr = [p];
            let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 1, free_arr.as_mut_ptr());
            let _ = mem::VirtualFree(dst as *mut c_void, 0, mem::MEM_RELEASE);
        }
        return;
    }

    use std::sync::{
        atomic::{AtomicBool, Ordering as AOrd},
        Arc,
    };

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

        // 1) `commit_cpu_alloc`
        {
            let fail_flag = Arc::new(AtomicBool::new(true));
            let ff_fail = Arc::clone(&fail_flag);
            let ff_rec = Arc::clone(&fail_flag);
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= a && a < start + len && ff_fail.load(AOrd::Acquire)
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                ff_rec.store(false, AOrd::Release);
                false
            });
            let q = commit_cpu_alloc(a as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert_eq!(q as usize, a, "commit_cpu_alloc must succeed on unconditional final try");
        }

        // 2) `commit_cpu_with_away` (map at home)
        let mut p0_arr = [p0];
        assert_eq!(MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr()) as usize, b);
        std::ptr::write_volatile(b as *mut u32, 0x2244_6688);
        assert!(!committed_page(h0));
        {
            let fail_flag = Arc::new(AtomicBool::new(true));
            let ff_fail = Arc::clone(&fail_flag);
            let ff_rec = Arc::clone(&fail_flag);
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= h0 && h0 < start + len && ff_fail.load(AOrd::Acquire)
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                ff_rec.store(false, AOrd::Release);
                false
            });
            let q = MapTitlePhysicalPages(h0 as *mut c_void, 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr());
            assert_eq!(q as usize, h0, "commit_cpu_with_away must succeed on unconditional final try");
            assert_eq!(std::ptr::read_volatile(h0 as *const u32), 0x2244_6688);
        }

        // 3) `map_pages` move loop (`move_away`)
        let mut p1_arr = [p1];
        assert_eq!(MapTitlePhysicalPages(b as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr()) as usize, b);
        std::ptr::write_volatile(b as *mut u32, 0x9977_5533);
        {
            let fail_flag = Arc::new(AtomicBool::new(true));
            let ff_fail = Arc::clone(&fail_flag);
            let ff_rec = Arc::clone(&fail_flag);
            let _fail = lazy::set_commit_fail_hook(move |start, len| {
                start <= c && c < start + len && ff_fail.load(AOrd::Acquire)
            });
            let _rec = lazy::set_reclaim_views_hook(move || {
                ff_rec.store(false, AOrd::Release);
                false
            });
            let q = MapTitlePhysicalPages(c as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr());
            assert_eq!(q as usize, c, "map_pages move loop must succeed on unconditional final try");
            assert_eq!(std::ptr::read_volatile(c as *const u32), 0x9977_5533);
        }

        let _ = MapTitlePhysicalPages(c as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
        let mut free_arr = [p0, p1];
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, free_arr.as_mut_ptr());
        let _ = mem::VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(b as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(c as *mut c_void, 0, mem::MEM_RELEASE);

        // 4) `home_again` fallback loop (child with ballast spent)
        run_child_test(
            "hle::kernelx::tests::gpu_views::reclaim_loops_retry_commit_once_more_when_reclaim_returns_false",
            CHILD,
            "home_again fallback final retry failed",
        );
    }
}

/// `commit_cpu_alloc` returns immediately without reclaiming on bad-request errors
/// (`ERROR_INVALID_ADDRESS`) and preserves the real commit error instead of an error left
/// behind by the reclaim wait (`ERROR_TIMEOUT`).
#[test]
fn commit_cpu_alloc_skips_reclaim_on_bad_address_and_preserves_last_error() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };

    unsafe {
        let occupied =
            mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
        assert!(!occupied.is_null());
        // Reserve 4 KiB at a 64 KiB-aligned base and keep it held until the end of the test so
        // `[small_res + 4 KiB, small_res + 64 KiB)` stays unreserved and unreachable to parallel
        // `VirtualAlloc(NULL, ...)` callers.
        let small_res = mem::VirtualAlloc(std::ptr::null(), 0x1000, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        assert!(!small_res.is_null());
        let unreserved = (small_res as usize + 0x1000) as *const c_void;

        let reclaim_calls = Arc::new(AtomicUsize::new(0));
        let rc_cb = Arc::clone(&reclaim_calls);
        {
            let _rec = lazy::set_reclaim_views_hook(move || {
                rc_cb.fetch_add(1, AOrd::AcqRel);
                false
            });

            // (a) `MEM_RESERVE | MEM_COMMIT` at an already-occupied address -> no reclaim.
            let q1 = commit_cpu_alloc(occupied, PHYS_PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE);
            let err1 = fnd::GetLastError();
            assert!(q1.is_null());
            assert_eq!(err1, fnd::ERROR_INVALID_ADDRESS);

            // (b) `MEM_COMMIT` in an unreserved 4 KiB page inside our held 64 KiB granule -> no reclaim.
            let q2 = commit_cpu_alloc(unreserved, 0x1000, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            let err2 = fnd::GetLastError();
            assert!(q2.is_null());
            assert_eq!(err2, fnd::ERROR_INVALID_ADDRESS);
        }
        assert_eq!(reclaim_calls.load(AOrd::Acquire), 0, "bad-address commits must not trigger reclaim");

        // (c) Hooked OOM failure where reclaim overwrites thread last error with `ERROR_TIMEOUT`:
        //     `commit_cpu_alloc` must leave `ERROR_NOT_ENOUGH_MEMORY` from the real commit attempt.
        let target = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(target, 0);
        {
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= target && target < start + len);
            let _rec = lazy::set_reclaim_views_hook(move || {
                fnd::SetLastError(fnd::ERROR_TIMEOUT);
                false
            });
            let q3 = commit_cpu_alloc(target as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            let err3 = fnd::GetLastError();
            assert!(q3.is_null());
            assert_eq!(
                err3,
                fnd::ERROR_NOT_ENOUGH_MEMORY,
                "commit_cpu_alloc must preserve the commit's error instead of ERROR_TIMEOUT"
            );
        }

        let _ = mem::VirtualFree(target as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(small_res, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(occupied, 0, mem::MEM_RELEASE);
    }
}

/// When `resolve_physical_pages` fails on a later home after committing earlier GPU-visible
/// sparse homes (both in earlier runs and in earlier pages of the failing run), it must still
/// report those already-committed sparse homes to `sparse::committed` before returning `None`.
#[test]
fn resolve_physical_pages_reports_already_committed_homes_on_failure() {
    const CHILD: &str = "UCL_TEST_RESOLVE_PARTIAL_COMMIT_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::gpu_views::resolve_physical_pages_reports_already_committed_homes_on_failure",
            CHILD,
            "resolve_physical_pages failed to report already-committed sparse homes on failure",
        );
        return;
    }
    unsafe {
        lazy::set_sparse_cpu_for_tests(Some(false));
        let Some(pages) = sparse_pages(5) else {
            child_skip("no sparse homes");
        };
        let homes: Vec<usize> = pages.iter().map(|&p| page_home(p).unwrap()).collect();
        let tmp = VirtualAlloc(std::ptr::null(), 5 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(tmp, 0);

        // Map all 5 pages at their homes (`away.title[H]` set), write to them, map them away
        // to `tmp` (decommitting their homes), then release `tmp` so all 5 return home
        // uncommitted with `title[H]` still set and no sparse tile at `H`.
        let mut arr = pages.clone();
        assert_eq!(
            MapTitlePhysicalPages(std::ptr::null_mut(), 5, 0, mem::PAGE_READWRITE, arr.as_mut_ptr()) as usize,
            homes[0]
        );
        for &h in &homes {
            std::ptr::write_volatile(h as *mut u32, 0xCAFE_BEEF);
        }
        assert_eq!(
            MapTitlePhysicalPages(tmp as *mut c_void, 5, 0, mem::PAGE_READWRITE, arr.as_mut_ptr()) as usize,
            tmp
        );
        assert_eq!(VirtualFree(tmp as *mut c_void, 0, mem::MEM_RELEASE), 1);

        for &h in &homes {
            assert!(!committed_page(h), "home {h:#x} should be uncommitted before resolve");
            assert!(!crate::hle::d3d12x::sparse::is_tile_committed_for_test(h));
        }

        let payload = vec![0x5Au8; 2 * PHYS_PAGE];
        let _rec = lazy::set_reclaim_views_hook(|| false);

        // 1) Non-neighbouring homes (`homes[0]` and `homes[2]`): `homes[0]` succeeds in run 1,
        //    `homes[2]` fails in run 2 -> `homes[0]` must be reported to `sparse::committed`.
        let h0 = homes[0];
        let h2 = homes[2];
        {
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= h2 && h2 < start + len);
            assert!(!write_physical_pages(&[pages[0], pages[2]], 0, &payload));
        }
        assert!(committed_page(h0));
        assert!(
            crate::hle::d3d12x::sparse::is_tile_committed_for_test(h0),
            "first non-neighbouring sparse home must be reported to sparse::committed on later failure"
        );
        assert!(!committed_page(h2));

        // 2) Neighbouring homes (`homes[3]` and `homes[4]`): combined run fails, fallback
        //    commits `homes[3]` and fails on `homes[4]` -> `homes[3]` must be reported too.
        let h3 = homes[3];
        let h4 = homes[4];
        assert_eq!(h4, h3 + PHYS_PAGE);
        {
            let _fail = lazy::set_commit_fail_hook(move |start, len| start <= h4 && h4 < start + len);
            assert!(!write_physical_pages(&[pages[3], pages[4]], 0, &payload));
        }
        assert!(committed_page(h3));
        assert!(
            crate::hle::d3d12x::sparse::is_tile_committed_for_test(h3),
            "earlier page in failing neighbouring run must be reported to sparse::committed"
        );
        assert!(!committed_page(h4));

        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 5, arr.as_mut_ptr());
    }
}

/// `commit_cpu_with_away` and the `map_pages` move loop (`move_away`) must skip give-back and
/// view reclamation immediately when the destination fails with `ERROR_INVALID_ADDRESS`,
/// preserving both the page's bytes and its old mapping.
#[test]
fn away_commit_sites_skip_reclaim_on_bad_address() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        let Some(mut pages) = sparse_pages(2) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let p0 = pages[0];
        let p1 = pages[1];
        let h0 = page_home(p0).unwrap();

        // Reserve only 4 KiB at a 64 KiB-aligned base `bad_va`: `[bad_va + 4 KiB, bad_va + 64 KiB)`
        // stays free inside this test's own 64 KiB allocation granule (cannot be handed out to
        // parallel threads), so committing 64 KiB at `bad_va` always fails with ERROR_INVALID_ADDRESS.
        let bad_va = mem::VirtualAlloc(std::ptr::null(), 4096, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(bad_va != 0 && bad_va.is_multiple_of(PHYS_PAGE));
        let old_va = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(old_va, 0);

        // Commit p0 at its home and write a pattern (`commit_cpu_with_away` path).
        let mut p0_arr = [p0];
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr()) as usize, h0);
        assert!(!mem::VirtualAlloc(h0 as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        lazy::unmark_sparse(h0, PHYS_PAGE);
        std::ptr::write_volatile(h0 as *mut u32, 0x1122_3344);

        // Map p1 at `old_va` and touch it (`move_away` / `map_pages` move loop path).
        let mut p1_arr = [p1];
        assert_eq!(MapTitlePhysicalPages(old_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr()) as usize, old_va);
        std::ptr::write_volatile(old_va as *mut u32, 0x5566_7788);

        let reclaim_calls = Arc::new(AtomicUsize::new(0));
        let rc_cb = Arc::clone(&reclaim_calls);
        {
            let _rec = lazy::set_reclaim_views_hook(move || {
                rc_cb.fetch_add(1, AOrd::AcqRel);
                false
            });

            // 1) `commit_cpu_with_away`: mapping committed-home page at `bad_va` fails without reclaim.
            let r0 = MapTitlePhysicalPages(bad_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, p0_arr.as_mut_ptr());
            assert!(r0.is_null(), "commit_cpu_with_away at unreserved 64 KiB span must fail");

            // 2) `map_pages` move loop: moving used page from `old_va` to `bad_va` fails without reclaim.
            let r1 = MapTitlePhysicalPages(bad_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, p1_arr.as_mut_ptr());
            assert!(r1.is_null(), "move_away at unreserved 64 KiB span must fail");
        }
        assert_eq!(reclaim_calls.load(AOrd::Acquire), 0, "bad-address AWAY commits must never invoke reclaim");
        assert_eq!(std::ptr::read_volatile(h0 as *const u32), 0x1122_3344, "p0 bytes at home preserved");
        assert_eq!(std::ptr::read_volatile(old_va as *const u32), 0x5566_7788, "p1 bytes and mapping at old_va preserved");

        let _ = MapTitlePhysicalPages(old_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, std::ptr::null_mut());
        let _ = FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
        let _ = mem::VirtualFree(old_va as *mut c_void, 0, mem::MEM_RELEASE);
        let _ = mem::VirtualFree(bad_va as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

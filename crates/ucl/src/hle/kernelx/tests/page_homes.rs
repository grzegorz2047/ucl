use super::*;

/// Pages allocated and mapped one by one (page i at address `n - 1 - i` of a reservation),
/// each but those in `unused` written: (pages, their home, the reservation, its addresses in
/// page order).
unsafe fn pages_away(n: usize, unused: &[usize]) -> (Vec<usize>, usize, usize, Vec<*mut c_void>) {
    let mut count = n;
    let mut pages = vec![0usize; n];
    assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);
    let h = page_home(pages[0]).unwrap();
    let r = mem::VirtualAlloc(std::ptr::null(), n * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    assert!(r != 0);
    let addrs: Vec<*mut c_void> = (0..n).map(|i| (r + (n - 1 - i) * PHYS_PAGE) as *mut c_void).collect();
    let mut ids: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
    assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), n, ids.as_mut_ptr()), 1);
    for (i, &a) in addrs.iter().enumerate().filter(|(i, _)| !unused.contains(i)) {
        *(a as *mut u32) = i as u32 + 1;
        *((a as usize + PHYS_PAGE - 4) as *mut u32) = !(i as u32);
    }
    (pages, h, r, addrs)
}

unsafe fn check_home(pages: &mut [usize], h: usize, unused: &[usize]) {
    assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), pages.len(), 0, 4, pages.as_mut_ptr()) as usize, h);
    for i in 0..pages.len() {
        let a = h + i * PHYS_PAGE;
        let want = if unused.contains(&i) { (0, 0) } else { (i as u32 + 1, !(i as u32)) };
        assert_eq!((*(a as *const u32), *((a + PHYS_PAGE - 4) as *const u32)), want, "page {i}");
    }
}

/// A scatter that unmaps many pages commits their neighbouring homes together, whatever the
/// order of the addresses: a run per `HOMES_AHEAD` pages of the call and per gap (a page
/// never used has nothing to bring home). An address given twice, or with no page, changes
/// nothing; every page reads at home what was written to it.
#[test]
fn a_scatter_that_unmaps_commits_homes_in_runs() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let n = HOMES_AHEAD + 40;
        let unused = [100, 500];
        let (mut pages, h, r, mut addrs) = pages_away(n, &unused);
        assert!(lazy_home(h) && !committed_page(h));
        let free = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        addrs.push(addrs[n - 1]);
        addrs.push(free);
        let mut none = vec![0u64; addrs.len()];
        let (runs, copies) = (HOME_RUNS.with(|c| c.get()), HOME_COPIES.with(|c| c.get()));
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), none.as_mut_ptr()), 1);
        assert_eq!(HOME_COPIES.with(|c| c.get()) - copies, n - unused.len());
        // pages 0..1024 in three runs (two gaps), the other 40 in one
        assert_eq!(HOME_RUNS.with(|c| c.get()) - runs, 4);
        assert!(addrs.iter().all(|&a| !committed_page(a as usize)));
        check_home(&mut pages, h, &unused);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), n, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        mem::VirtualFree(free, 0, mem::MEM_RELEASE);
    }
}

/// A home at which another page is mapped is not committed ahead: that page's unmapping in
/// the same call decommits the address, and the home is asked again.
#[test]
fn a_home_another_page_is_mapped_at_is_not_committed_ahead() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let (mut pages, h, r, addrs) = pages_away(4, &[]);
        // page 0 goes to page 2's home
        let at = [(h + 2 * PHYS_PAGE) as *mut c_void];
        let mut one = [pages[0] as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 1, one.as_mut_ptr()), 1);
        let all = [at[0], addrs[1], addrs[2], addrs[3]];
        let mut none = [0u64; 4];
        let runs = HOME_RUNS.with(|c| c.get());
        assert_eq!(XMemMapPhysicalPagesScatter(all.as_ptr(), 4, none.as_mut_ptr()), 1);
        assert_eq!(HOME_RUNS.with(|c| c.get()) - runs, 2, "homes 0..2 and 3");
        check_home(&mut pages, h, &[]);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 4, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// A scatter refused part way gives back the homes committed ahead of the pages it did not
/// reach; those stay mapped with what they hold.
#[test]
fn a_scatter_refused_part_way_gives_its_homes_back() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let (mut pages, h, r, addrs) = pages_away(4, &[]);
        let bad = (addrs[2] as usize + 0x1000) as *mut c_void;
        let all = [addrs[0], bad, addrs[1], addrs[2], addrs[3]];
        let mut none = [0u64; 5];
        assert_eq!(XMemMapPhysicalPagesScatter(all.as_ptr(), 5, none.as_mut_ptr()), 0);
        assert!(committed_page(h) && (1..4).all(|i| !committed_page(h + i * PHYS_PAGE)));
        assert!(!committed_page(addrs[0] as usize));
        assert!((1..4).all(|i| *(addrs[i] as *const u32) == i as u32 + 1));
        check_home(&mut pages, h, &[]);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 4, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// A page mapped away that the title maps somewhere else goes there straight, with what it
/// holds, and not by way of its home; the address it left is given up.
#[test]
fn a_page_away_moves_on_without_going_home() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let mut n = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let r = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let (a, b) = (r as *mut c_void, (r + PHYS_PAGE) as *mut c_void);
        let mut one = [pages[0] as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(&a, 1, one.as_mut_ptr()), 1);
        *(a as *mut u32) = 7;
        *((r + PHYS_PAGE - 4) as *mut u32) = 8;
        let before = HOME_COPIES.with(|c| c.get());
        assert_eq!(XMemMapPhysicalPagesScatter(&b, 1, one.as_mut_ptr()), 1);
        assert_eq!(HOME_COPIES.with(|c| c.get()), before, "the page went by way of its home");
        assert_eq!(*(b as *const u32), 7);
        assert_eq!(*((r + 2 * PHYS_PAGE - 4) as *const u32), 8);
        assert!(!committed_page(r), "the address the page left stays committed");
        let mut zero = [0u64];
        assert_eq!(XMemMapPhysicalPagesScatter(&b, 1, zero.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// While a page moves on, the title cannot store to the address it leaves (it would go with it);
/// a store of UCL's own there lands and moves too. The address can be written once it is back.
#[test]
fn the_address_a_page_leaves_is_closed_before_the_copy() {
    unsafe fn right(at: usize) -> u32 {
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        mem::VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m));
        m.Protect
    }
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        for own_store in [false, true] {
            let mut n = 1usize;
            let mut pages = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let r = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            let (a, b) = (r as *mut c_void, (r + PHYS_PAGE) as *mut c_void);
            let mut one = [pages[0] as u64];
            assert_eq!(XMemMapPhysicalPagesScatter(&a, 1, one.as_mut_ptr()), 1);
            *(a as *mut u32) = 7;
            let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let log = seen.clone();
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |from, _| {
                    log.borrow_mut().push((from, right(from)));
                    if own_store {
                        std::ptr::write_volatile((from + 64) as *mut u32, 9);
                    }
                }));
            });
            let moved = XMemMapPhysicalPagesScatter(&b, 1, one.as_mut_ptr());
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            assert_eq!(moved, 1);
            assert_eq!(seen.borrow().first(), Some(&(r, mem::PAGE_READONLY)));
            assert_eq!((*(b as *const u32), *((b as usize + 64) as *const u32)), (7, if own_store { 9 } else { 0 }));
            assert!(bring_back(r + 12, 4) && right(r) == mem::PAGE_READWRITE);
            *(a as *mut u32) = 8;
            assert!(!lazy::is_marked(r) && *(a as *const u32) == 8);
            assert!(!page_map::reopen(r), "a page that is there is not one that leaves");
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
            mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// A page that comes back to an address in use shows no zeros there before its bytes have come:
/// another thread waits; UCL's own use, which cannot, opens it and the bytes still come.
#[test]
fn a_page_that_comes_back_is_closed_until_its_bytes_are_there() {
    unsafe fn right(at: usize) -> u32 {
        let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        mem::VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m));
        m.Protect
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            coming_back::ENABLED_FOR_TEST.with(|c| c.set(None));
        }
    }
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let _reset = Reset;
        for (closed, own_use) in [(false, false), (true, false), (true, true)] {
            coming_back::ENABLED_FOR_TEST.with(|c| c.set(Some(closed)));
            let mut n = 1usize;
            let mut pages = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let r = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            let (a, b) = (r as *mut c_void, (r + PHYS_PAGE) as *mut c_void);
            let mut one = [pages[0] as u64];
            assert_eq!(XMemMapPhysicalPagesScatter(&a, 1, one.as_mut_ptr()), 1);
            for i in 0..PHYS_PAGE / 4 {
                *(a as *mut u32).add(i) = 7 + i as u32;
            }
            assert_eq!(XMemMapPhysicalPagesScatter(&b, 1, one.as_mut_ptr()), 1);
            assert_eq!(right(b as usize), mem::PAGE_READWRITE, "the title's own call does not close");
            let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let threads = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let (log, started) = (seen.clone(), threads.clone());
            BEFORE_MOVE_COPY.with(|h| {
                *h.borrow_mut() = Some(Box::new(move |_, to| {
                    log.borrow_mut().push((to, right(to)));
                    if own_use {
                        assert_eq!(std::ptr::read_volatile((to + 64) as *const u32), 0);
                    }
                    if started.borrow().is_empty() {
                        started.borrow_mut().push(std::thread::spawn(move || (bring_back(to + 12, 4), *((to + 0xFFFC) as *const u32))));
                        std::thread::sleep(std::time::Duration::from_millis(30));
                    }
                }));
            });
            assert!(bring_back(r + 12, 4));
            BEFORE_MOVE_COPY.with(|h| *h.borrow_mut() = None);
            assert_eq!(seen.borrow().first(), Some(&(r, if closed { mem::PAGE_NOACCESS } else { mem::PAGE_READWRITE })));
            for t in threads.take() {
                assert_eq!(t.join().unwrap(), (true, 7 + 0x3FFF), "closed {closed}: the other thread waits for the bytes");
            }
            assert_eq!(right(r), mem::PAGE_READWRITE);
            assert!((0..PHYS_PAGE / 4).all(|i| *(a as *const u32).add(i) == 7 + i as u32), "closed {closed}, own use {own_use}");
            *(a as *mut u32) = 1;
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
            mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// The title maps one page at three addresses in one call and uses them in any order: each has
/// the page's bytes when it is used. An address the title unmapped stays without the page.
#[test]
fn a_page_mapped_at_several_addresses_comes_back_to_the_one_in_use() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        for used in [true, false] {
            let mut n = 1usize;
            let mut pages = [0usize; 1];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let r = mem::VirtualAlloc(std::ptr::null(), 3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            let at: Vec<*mut c_void> = (0..3).map(|i| (r + i * PHYS_PAGE) as *mut c_void).collect();
            let mut ids = [pages[0] as u64; 3];
            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 1, ids.as_mut_ptr()), 1);
            if used {
                *(at[0] as *mut u32) = 7;
            }
            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 3, ids.as_mut_ptr()), 1);
            let mut want = if used { 7 } else { 0 };
            for i in [1usize, 0, 2, 1] {
                let a = at[i] as usize;
                assert!(committed_page(a) || lazy::is_marked(a) || bring_back(a + 12, 4), "address {i}, used {used}");
                assert_eq!(*(a as *const u32), want, "address {i}, used {used}");
                want += 1;
                *(a as *mut u32) = want;
            }
            // unmapped at 0 by the title: nothing comes back there, the page stays at 1
            let mut zero = [0u64];
            assert_eq!(XMemMapPhysicalPagesScatter(&at[0], 1, zero.as_mut_ptr()), 1);
            assert!(!bring_back(at[0] as usize, 4) && !committed_page(at[0] as usize));
            assert_eq!(*(at[1] as *const u32), want);
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
            assert!(!bring_back(r, 3 * PHYS_PAGE), "a freed page came back");
            mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// A move whose destination cannot be committed fails with the page still mapped away where
/// it was: its bytes and both lookups are kept.
#[test]
fn a_page_whose_move_fails_stays_mapped_where_it_was() {
    unsafe {
        let old = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
        *(old as *mut u32) = 7;
        // an address with nothing reserved (Windows gives it nobody who asks for none, so no
        // parallel test has it): committing there fails
        let at = 0x3000_1000_0000usize;
        let page = 0x7E57_0000usize;
        let mut away = Away { at: Default::default(), page: Default::default(), gone: Default::default(), ready: Default::default(), ..Default::default() };
        away.at.insert(old, page);
        away.page.insert(page, old);
        assert!(move_away(&mut away, old, at, page, false).is_err());
        assert_eq!(away.page.get(&page), Some(&old), "the page lost where it is");
        assert_eq!(away.at.get(&old), Some(&page));
        assert_eq!(*(old as *const u32), 7);
        mem::VirtualFree(old as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// The page the title mapped at `at` last (`Away::title`).
fn title_at(at: usize) -> Option<usize> {
    AWAY.lock().unwrap().as_ref().and_then(|a| a.title.get(at))
}

/// An address keeps the page the title mapped there last, also once UCL moved the page's
/// bytes to another address the title mapped it at; an unmap, another page, a free, a failed
/// map and the release of the reservation each leave it right.
#[test]
fn an_address_keeps_the_page_the_title_mapped_there_last() {
    let null = std::ptr::null_mut();
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, pages.as_mut_ptr()), 1);
        let (p, q) = (pages[0], pages[1]);
        let h = page_home(p).unwrap();
        // a graphics reservation of the test's own
        let r = reserve_watched(4 * PHYS_PAGE, 0x2000, mem::PAGE_READWRITE) as usize;
        assert!(r != 0);
        let (r1, r2) = (r, r + PHYS_PAGE);
        let (mut one_p, mut one_q, mut none) = ([p], [q], [0usize]);
        assert_eq!(MapTitlePhysicalPages(r1 as *mut c_void, 1, 0, 4, one_p.as_mut_ptr()) as usize, r1);
        *(r1 as *mut u32) = 5;
        assert_eq!(title_at(r1), Some(p));
        // mapped at a second address: its bytes move there, the first address still names it
        assert_eq!(MapTitlePhysicalPages(r2 as *mut c_void, 1, 0, 4, one_p.as_mut_ptr()) as usize, r2);
        assert_eq!(*(r2 as *const u32), 5);
        assert!(AWAY.lock().unwrap().as_ref().is_some_and(|a| a.page.get(&p) == Some(&r2) && !a.at.contains_key(&r1)), "the bytes moved");
        assert_eq!((title_at(r1), title_at(r2)), (Some(p), Some(p)));
        // unmapped at the first
        assert_eq!(MapTitlePhysicalPages(r1 as *mut c_void, 1, 0, 4, none.as_mut_ptr()) as usize, r1);
        assert_eq!((title_at(r1), title_at(r2)), (None, Some(p)));
        // another page at the second: replaced (p goes home with its bytes)
        assert_eq!(MapTitlePhysicalPages(r2 as *mut c_void, 1, 0, 4, one_q.as_mut_ptr()) as usize, r2);
        assert_eq!(title_at(r2), Some(q));
        // a map that fails (MEM_MAPPED view cannot be committed with VirtualAlloc(MEM_COMMIT),
        // and stays mapped by this test so no parallel test can reserve `bad` in between) leaves
        // no entry
        let bad_map = mem::CreateFileMappingW(
            fnd::INVALID_HANDLE_VALUE,
            std::ptr::null(),
            mem::PAGE_READWRITE,
            0,
            PHYS_PAGE as u32,
            std::ptr::null(),
        );
        assert!(!bad_map.is_null());
        let bad = mem::MapViewOfFile(bad_map, mem::FILE_MAP_READ, 0, 0, PHYS_PAGE).Value as usize;
        assert!(bad != 0 && bad.is_multiple_of(PHYS_PAGE));
        assert!(MapTitlePhysicalPages(bad as *mut c_void, 1, 0, 4, one_p.as_mut_ptr()).is_null());
        assert_eq!(title_at(bad), None);
        mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: bad as *mut c_void });
        fnd::CloseHandle(bad_map);
        // both at their home: their homes name them
        assert_eq!(MapTitlePhysicalPages(null, 2, 0, 4, pages.as_mut_ptr()) as usize, h);
        assert_eq!(*(h as *const u32), 5);
        assert_eq!((title_at(h), title_at(h + PHYS_PAGE)), (Some(p), Some(q)));
        // the release of the reservation forgets what was mapped in it; a parallel test may
        // immediately re-reserve the freed VA `r` and map its own distinct pages, while `p` and `q`
        // stay exclusively allocated to this test until `FreeTitlePhysicalPages` below.
        assert_eq!(title_at(r2), Some(q));
        assert_eq!(VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE), 1);
        assert!(
            !matches!(title_at(r1), Some(v) if v == p || v == q)
                && !matches!(title_at(r2), Some(v) if v == p || v == q),
            "released reservation must forget p/q at r1/r2, got ({:?}, {:?})",
            title_at(r1),
            title_at(r2),
        );
        assert_eq!(title_at(h), Some(p), "outside the reservation");
        // freed: no address names them
        assert_eq!(FreeTitlePhysicalPages(null, 2, pages.as_mut_ptr()), 1);
        assert!(AWAY.lock().unwrap().as_ref().is_some_and(|a| a.title.pages().iter().all(|&v| v != p && v != q)));
    }
}

/// Three written pages mapped at `r`, `r + 64 KiB` and `r + 128 KiB` (the caller releases both).
unsafe fn three_mapped_pages() -> (usize, [usize; 3]) {
    let (mut n, mut pages) = (3usize, [0usize; 3]);
    assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
    assert!(pages.iter().all(|&p| write_physical_pages(&[p], 0, &[7; 16])));
    let r = reserve_watched(3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 3, 0, mem::PAGE_READWRITE, pages.as_mut_ptr()) as usize, r);
    (r, pages)
}

fn homes_from_another_thread(first: usize, count: usize) -> std::sync::mpsc::Receiver<Vec<usize>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(resolve_title_page_homes(first, count)));
    rx
}

/// A submit asks for the homes of pages while another thread's page call holds `AWAY`: it gets
/// them at once, unless the call changes one of them. Then it waits and gets what the call
/// leaves, never a part of it.
#[test]
fn homes_are_resolved_during_a_page_call_that_changes_others() {
    use std::time::Duration;
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let (r, pages) = three_mapped_pages();
        let home = |i: usize| page_home(pages[i]).unwrap();
        // a page freed meanwhile (`AWAY` is held for the whole call)
        let (mut n, mut other) = (1usize, 0usize);
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, &mut other), 1);
        let (want, ran) = (vec![home(0), home(1), home(2)], std::rc::Rc::new(std::cell::Cell::new(false)));
        let in_hook = std::rc::Rc::clone(&ran);
        BEFORE_BLOCKS_GO.set(Some(Box::new(move || {
            assert_eq!(homes_from_another_thread(r, 3).recv_timeout(Duration::from_secs(10)).ok(), Some(want), "waited for the call");
            in_hook.set(true);
        })));
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut other), 1);
        assert!(ran.get());

        // the first two change places in one call: neither is seen half done
        let (h0, h1, h2) = (home(0), home(1), home(2));
        let mut waits = None;
        let addrs = [r as *mut c_void, (r + PHYS_PAGE) as *mut c_void];
        assert!(test_scatter_with_hook(&addrs, &mut [pages[1] as u64, pages[0] as u64], |i| {
            if i == 0 {
                let rx = homes_from_another_thread(r, 2);
                assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "an answer from the middle of the call");
                waits = Some(rx);
            }
            assert_eq!(homes_from_another_thread(r + 2 * PHYS_PAGE, 1).recv_timeout(Duration::from_secs(10)).ok(), Some(vec![h2]));
        }));
        assert_eq!(waits.unwrap().recv_timeout(Duration::from_secs(10)).ok(), Some(vec![h1, h0]));
        let mut free = pages;
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, free.as_mut_ptr()), 1);
        assert_eq!(resolve_title_page_homes(r, 2), vec![r, r + PHYS_PAGE]);
        assert_eq!(VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
}

/// Each page call says which addresses it changes before it does anything, all of them at once,
/// and takes it back at its end. (Asked at the commits inside the calls.)
#[test]
fn page_calls_say_which_addresses_they_change() {
    use std::{cell::RefCell, rc::Rc};
    const P: usize = PHYS_PAGE;
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let (r, pages) = three_mapped_pages();
        let null = std::ptr::null_mut();
        let homes: Vec<usize> = pages.iter().map(|&p| page_home(p).unwrap()).collect();
        let to = reserve_watched(4 * P, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        // runs `call`, and at each commit in it: is each of `at` being changed?
        let during = |at: Vec<usize>, call: &mut dyn FnMut()| {
            let seen = Rc::new(RefCell::new(Vec::new()));
            let (s, watched) = (Rc::clone(&seen), at.clone());
            let hook = lazy::set_commit_fail_hook(move |_, _| {
                s.borrow_mut().push(watched.iter().all(|&at| title_pages::is_changing(at)));
                false
            });
            call();
            drop(hook);
            assert!(at.iter().all(|&at| !title_pages::is_changing(at)), "taken back at the end");
            seen.take()
        };
        let said = |seen: Vec<bool>, what: &str| assert!(!seen.is_empty() && seen.iter().all(|&s| s), "{what}: {seen:?}");
        let mut two = [pages[0], pages[1]];
        let then = memory_changes::now();
        said(during(vec![to, to + P], &mut || assert_eq!(MapTitlePhysicalPages(to as *mut c_void, 2, 0, 4, two.as_mut_ptr()) as usize, to)), "map");
        assert_eq!(memory_changes::after_by_this_thread(then, to, to + 4 * P), vec![(to, to + 2 * P)], "and noted as changed");
        let addrs = [(to + 3 * P) as *mut c_void, (to + 2 * P) as *mut c_void];
        let mut scattered = [pages[0] as u64, pages[2] as u64];
        said(during(vec![to + 2 * P, to + 3 * P], &mut || assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, scattered.as_mut_ptr()), 1)), "scatter");
        if lazy_home(homes[0]) {
            // (at no address: to their homes)
            let mut all = pages;
            said(during(homes.clone(), &mut || assert_eq!(MapTitlePhysicalPages(null, 3, 0, 4, all.as_mut_ptr()) as usize, homes[0])), "home");
            // a page kept at another one's home goes back when that one is freed
            let (mut n, mut other) = (1usize, 0usize);
            assert_eq!(AllocateTitlePhysicalPages(null, 0, &mut n, &mut other), 1);
            let at = page_home(other).unwrap();
            let mut one = [pages[1]];
            assert_eq!(MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, at);
            if !committed_page(homes[1]) {
                said(during(vec![at], &mut || assert_eq!(FreeTitlePhysicalPages(null, 1, &mut other), 1)), "free");
            }
        }
        let mut free = pages;
        assert_eq!(FreeTitlePhysicalPages(null, 3, free.as_mut_ptr()), 1);
        for q in [r, to] {
            assert_eq!(VirtualFree(q as *mut c_void, 0, mem::MEM_RELEASE), 1);
        }
    }
}

/// Memory the title decommits or releases is noted as changed, its size given or not.
#[test]
fn freed_memory_is_noted_as_changed() {
    const N: usize = 4 * PHYS_PAGE;
    unsafe {
        let null = std::ptr::null_mut();
        for graphics in [0, 0x400u32] {
            let p = VirtualAlloc(null, N, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE | graphics) as usize;
            if p == 0 {
                continue;
            }
            let then = memory_changes::now();
            assert_eq!(VirtualFree((p + 0x1000) as *mut c_void, 0x1800, mem::MEM_DECOMMIT), 1);
            assert_eq!(memory_changes::after_by_this_thread(then, p, p + N), vec![(p + 0x1000, p + 0x3000)], "{graphics:#x}");
            let then = memory_changes::now();
            assert_eq!(VirtualFree((p + 0x1001) as *mut c_void, 0, mem::MEM_RELEASE), 0);
            assert_eq!(memory_changes::after_by_this_thread(then, p, p + N), vec![], "nothing went");
            assert_eq!(VirtualFree(p as *mut c_void, 0, mem::MEM_RELEASE), 1);
            assert_eq!(memory_changes::after_by_this_thread(then, p, p + N), vec![(p, p + N)], "{graphics:#x}: all of it");
        }
        // (the attributes of graphics memory in `xmem_and_physical_page_overflows_fail_cleanly`)
        let attrs = 1u64 << 29;
        let p = XMemAllocDefault(N, attrs) as usize;
        if p != 0 && XAllocAttrs::decode(attrs).memory_type != 0 {
            let then = memory_changes::now();
            XMemFreeDefault(p as *mut c_void, attrs);
            assert_eq!(memory_changes::after_by_this_thread(then, p, p + N), vec![(p, p + N)]);
        }
    }
}

#[test]
fn resolve_title_page_homes_aliases_shared_physical_pages() {
    let first_idx = NEXT_PAGE_INDEX.fetch_add(3, Ordering::Relaxed);
    let p0 = page_number(first_idx);
    let p1 = page_number(first_idx + 1);
    let p2 = page_number(first_idx + 2);
    let fake_home: usize = 0x7_F000_0000;
    let va1: usize = 0x6_1000_0000;
    let va2: usize = 0x6_2000_0000;
    let va_scattered: usize = 0x6_3000_0000;
    let va_unmapped: usize = 0x6_4000_0000;
    PHYS_BLOCKS.lock().unwrap().insert(first_idx, PhysBlock::new(3, fake_home));
    {
        let mut g = AWAY.lock().unwrap();
        let a = g.get_or_insert_with(Away::default);
        a.title.insert(va1, p0);
        a.title.insert(va1 + PHYS_PAGE, p1);
        a.title.insert(va2, p0);
        a.title.insert(va2 + PHYS_PAGE, p1);
        a.title.insert(va_scattered, p2);
        a.title.insert(va_scattered + PHYS_PAGE, p0);
    }

    assert_eq!(resolve_title_page_homes(va1, 2), vec![fake_home, fake_home + PHYS_PAGE]);
    assert_eq!(resolve_title_page_homes(va2, 2), vec![fake_home, fake_home + PHYS_PAGE]);
    assert_eq!(resolve_title_page_homes(va_scattered, 2), vec![fake_home + 2 * PHYS_PAGE, fake_home]);
    assert_eq!(resolve_title_page_homes(va_unmapped, 2), vec![va_unmapped, va_unmapped + PHYS_PAGE]);
    assert_eq!(resolve_contiguous_physical_home(va1, 2 * PHYS_PAGE), Some(fake_home));
    assert_eq!(resolve_contiguous_physical_home(va2, 2 * PHYS_PAGE), Some(fake_home));
    assert_eq!(resolve_contiguous_physical_home(va_scattered, 2 * PHYS_PAGE), None);
    assert_eq!(resolve_contiguous_physical_home(va_unmapped, 2 * PHYS_PAGE), None);
    assert_eq!(resolve_contiguous_physical_home(va1 + 0x1000, PHYS_PAGE), None);

    {
        let mut g = AWAY.lock().unwrap();
        if let Some(a) = g.as_mut() {
            for addr in [va1, va1 + PHYS_PAGE, va2, va2 + PHYS_PAGE, va_scattered, va_scattered + PHYS_PAGE] {
                a.title.remove(addr);
            }
        }
    }
    PHYS_BLOCKS.lock().unwrap().remove(&first_idx);
}

#[test]
fn page_home_cached_matches_page_home_in_across_blocks() {
    let mut blocks = std::collections::BTreeMap::new();
    blocks.insert(10usize, PhysBlock::new(4, 0x1_0000_0000));
    blocks.insert(20usize, { let mut b = PhysBlock::new(3, 0x2_0000_0000); b.live = 0; b }); // freed (live == 0)
    blocks.insert(25usize, PhysBlock::new(2, 0x3_0000_0000));
    let mut cache = None;
    for idx in [9, 10, 11, 13, 14, 20, 21, 25, 26, 27, 12, 10] {
        let p = page_number(idx);
        assert_eq!(page_home_cached(&blocks, &mut cache, p), page_home_in(&blocks, p), "idx={idx}");
    }
    assert_eq!(page_home_cached(&blocks, &mut cache, 0), None);
}

/// Moving a physical page from a pinned sparse tile via either `MapTitlePhysicalPages` or
/// `XMemMapPhysicalPagesScatter` must flush its batched `DeferredSparseOps` alias/commit into
/// `sparse::STATE` strictly BEFORE dropping `TitlePages::changing`:
/// - While `sparse::STATE` is held (old sparse binding still in effect, destination not yet
///   aliased), `title_pages::pages_at(_, _, false)`, `title_pages::try_range_has_mappings`,
///   `try_resolve_title_page_homes_for`, and blocking `resolve_title_page_homes` must never
///   expose the new home key, whereas disjoint reads on unrelated VAs progress without blocking.
/// - Once `AWAY` drops and `AFTER_AWAY_DECOMMIT_DROP` pauses before `finish_give_back_and_deferred`,
///   the new home key is visible, `sparse::STATE` already carries the pinned aliased tile at the
///   destination, the old VA and old home remain committed until deferred decommit runs outside
///   `AWAY`, and disjoint reads + disjoint maps progress without blocking.
/// Runs in an isolated child process because it holds global `sparse::STATE` while a worker
/// thread acquires `AWAY` (`AWAY -> STATE`).
#[test]
fn sparse_alias_published_before_new_home_is_visible() {
    const CHILD: &str = "UCL_TEST_SPARSE_ALIAS_PUB_ORDER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        run_child_test(
            "hle::kernelx::tests::page_homes::sparse_alias_published_before_new_home_is_visible",
            CHILD,
            "sparse alias publication ordering child failed",
        );
        return;
    }

    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Resource,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (m, cv) = &*self.0;
            *m.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
    }

    struct CaseCleanup {
        placed_raw: usize,
        va_base: usize,
        pages: Vec<usize>,
    }
    impl Drop for CaseCleanup {
        fn drop(&mut self) {
            if AWAY.is_poisoned() {
                return;
            }
            unsafe {
                if self.placed_raw != 0 {
                    crate::hle::d3d12x::sparse::forget_buffer(self.placed_raw);
                    drop(ID3D12Resource::from_raw(self.placed_raw as *mut c_void));
                }
                if self.va_base != 0 {
                    let _ = MapTitlePhysicalPages(
                        self.va_base as *mut c_void,
                        5,
                        0,
                        mem::PAGE_READWRITE,
                        std::ptr::null_mut(),
                    );
                }
                if !self.pages.is_empty() {
                    let _ = FreeTitlePhysicalPages(
                        std::ptr::null_mut(),
                        self.pages.len(),
                        self.pages.as_mut_ptr(),
                    );
                }
            }
        }
    }

    unsafe {
        if crate::hle::d3d12x::backend() != crate::hle::d3d12x::Backend::Real {
            child_skip("non-real backend");
        }
        let dev_raw = crate::hle::d3d12x::real::device_raw();
        if dev_raw.is_null() {
            child_skip("no real D3D12 device");
        }
        let Some(u) = crate::gpu::uma::get() else {
            child_skip("no unified memory");
        };
        if !u.has_sparse() {
            child_skip("no sparse windows");
        }
        lazy::set_sparse_cpu_for_tests(Some(false));

        // Keep both cases' sparse reservations live until both cases finish so the second
        // case never lands on a VA whose old tile is still parked from the first case.
        let mut reserved_vas: Vec<usize> = Vec::with_capacity(2);

        for use_scatter in [false, true] {
            let label = if use_scatter { "XMemMapPhysicalPagesScatter" } else { "MapTitlePhysicalPages" };
            let Some(pages) = sparse_pages(4) else {
                child_skip("no sparse homes");
            };
            let (p_move, p_second, p_other, p_disjoint) = (pages[0], pages[1], pages[2], pages[3]);
            let (h_move, h_second, h_other, h_disjoint) = (
                page_home(p_move).unwrap(),
                page_home(p_second).unwrap(),
                page_home(p_other).unwrap(),
                page_home(p_disjoint).unwrap(),
            );
            let va_base = VirtualAlloc(
                std::ptr::null(),
                5 * PHYS_PAGE,
                mem::MEM_RESERVE | MEM_64K_PAGES,
                mem::PAGE_READWRITE,
            ) as usize;
            assert_ne!(va_base, 0, "{label}: sparse reservation failed");
            reserved_vas.push(va_base);
            let mut cleanup = CaseCleanup { placed_raw: 0, va_base, pages: pages.clone() };
            let old_va = va_base;
            let dst_va = va_base + PHYS_PAGE;
            let dst2_va = va_base + 2 * PHYS_PAGE;
            let unrelated_va = va_base + 3 * PHYS_PAGE;
            let disjoint_va = va_base + 4 * PHYS_PAGE;
            if !u.is_sparse(old_va) || !u.is_sparse(dst_va) || !u.is_sparse(dst2_va) || !u.is_sparse(disjoint_va) {
                child_skip("reservation did not land in sparse window");
            }

            // 1) Map `p_move` at `old_va`, `p_second` at its own sparse home `h_second`, and
            //    `p_other` at `unrelated_va`, writing distinct sentinels.
            const SENTINEL_MOVE: u32 = 0x5A1E_7711;
            const SENTINEL_SECOND: u32 = 0x2233_4455;
            const SENTINEL_OTHER: u32 = 0x6677_8899;
            let mut one_move = [p_move];
            assert_eq!(
                MapTitlePhysicalPages(old_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_move.as_mut_ptr()) as usize,
                old_va,
                "{label}: initial map of p_move at old_va"
            );
            std::ptr::write_volatile(old_va as *mut u32, SENTINEL_MOVE);

            let mut one_second = [p_second];
            assert_eq!(
                MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, mem::PAGE_READWRITE, one_second.as_mut_ptr()) as usize,
                h_second,
                "{label}: initial map of p_second at h_second"
            );
            std::ptr::write_volatile(h_second as *mut u32, SENTINEL_SECOND);

            let mut one_other = [p_other];
            assert_eq!(
                MapTitlePhysicalPages(unrelated_va as *mut c_void, 1, 0, mem::PAGE_READWRITE, one_other.as_mut_ptr()) as usize,
                unrelated_va,
                "{label}: initial map of p_other at unrelated_va"
            );
            std::ptr::write_volatile(unrelated_va as *mut u32, SENTINEL_OTHER);

            // 2) Pin `old_va`'s sparse tile with a real placed reserved buffer so moving `p_move`
            //    from `old_va` -> `dst_va` takes the `alias_physical_tile` path in `DeferredSparseOps`.
            let buf_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: PHYS_PAGE as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = crate::hle::d3d12x::sparse::place_buffer(
                dev_raw,
                old_va,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                &ID3D12Resource::IID as *const _ as *const windows_sys::core::GUID,
                &mut placed_raw,
            );
            if placed.is_none() || placed_raw.is_null() {
                child_skip("no sparse state for placed buffer");
            }
            cleanup.placed_raw = placed_raw as usize;

            {
                let snap = crate::hle::d3d12x::sparse::tile_states_snapshot();
                let old_flags = snap.get(old_va).expect("old_va must be mapped in sparse::STATE");
                assert_ne!(
                    old_flags & crate::hle::d3d12x::sparse::TILE_FLAG_PINNED,
                    0,
                    "{label}: old_va tile must be pinned before move"
                );
                assert_eq!(
                    old_flags & crate::hle::d3d12x::sparse::TILE_FLAG_ALIASED,
                    0,
                    "{label}: old_va tile must not yet be aliased before move"
                );
                assert_eq!(snap.get(dst_va), None, "{label}: dst_va must not be mapped before move");
                assert_eq!(snap.get(dst2_va), None, "{label}: dst2_va must not be mapped before move");
            }
            assert!(!crate::hle::d3d12x::sparse::is_tile_committed_for_test(dst_va));
            assert!(!crate::hle::d3d12x::sparse::is_tile_committed_for_test(dst2_va));

            // 3) Phase 1: hold `sparse::STATE` so the old sparse binding remains in effect and
            //    `sparse_ops.flush()` blocks before publishing the alias at `dst_va` / `dst2_va`.
            let after_drop_entered = Arc::new((Mutex::new(false), Condvar::new()));
            let after_drop_release = Arc::new((Mutex::new(false), Condvar::new()));
            let release_guard = ReleaseOnDrop(Arc::clone(&after_drop_release));

            let entered_hook = Arc::clone(&after_drop_entered);
            let release_hook = Arc::clone(&after_drop_release);

            let state_hold = crate::hle::d3d12x::sparse::hold_state_for_test();
            let mover = std::thread::spawn(move || {
                AFTER_AWAY_DECOMMIT_DROP.set(Some(Box::new(move || {
                    {
                        let (m, cv) = &*entered_hook;
                        *m.lock().unwrap() = true;
                        cv.notify_all();
                    }
                    let (m, cv) = &*release_hook;
                    let mut g = m.lock().unwrap();
                    while !*g {
                        g = cv.wait(g).unwrap();
                    }
                })));
                if use_scatter {
                    let addrs = [dst_va as *mut c_void, dst2_va as *mut c_void];
                    let mut sp = [p_move as u64, p_second as u64];
                    assert_eq!(
                        XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()),
                        1,
                        "scatter move failed"
                    );
                } else {
                    let mut arr = [p_move, p_second];
                    assert_eq!(
                        MapTitlePhysicalPages(
                            dst_va as *mut c_void,
                            2,
                            0,
                            mem::PAGE_READWRITE,
                            arr.as_mut_ptr(),
                        ) as usize,
                        dst_va,
                        "map move failed"
                    );
                }
            });

            // Wait until `mover` has recorded both new mappings in `away.title` (verified via
            // `held = true`, which only takes leaf `title_pages::MAP.read()`) and reached
            // `sparse_ops.flush()` while `sparse::STATE` is held.
            let t_wait = Instant::now();
            let mut title_populated = false;
            while t_wait.elapsed() < Duration::from_secs(5) {
                if title_pages::pages_at(dst_va, 2, true) == Some(vec![(0, p_move), (1, p_second)]) {
                    title_populated = true;
                    break;
                }
                std::thread::yield_now();
            }
            // Give `mover` a brief window to expose any premature `drop(changing)` / `drop(AWAY)`.
            std::thread::sleep(Duration::from_millis(30));

            let entered_while_state_held = *after_drop_entered.0.lock().unwrap();
            let changing_while_state_held =
                title_pages::is_changing(dst_va) && title_pages::is_changing(dst2_va);
            let pages_at_while_state_held = title_pages::pages_at(dst_va, 2, false);
            let try_has_while_state_held = title_pages::try_range_has_mappings(dst_va, 2);
            let try_resolve_while_state_held = try_resolve_title_page_homes_for(dst_va, dst_va, 2);

            let rx_dst = homes_from_another_thread(dst_va, 2);
            let dst_early_recv = rx_dst.recv_timeout(Duration::from_millis(60));

            // Disjoint reads on an unrelated VA must progress without blocking even while
            // `mover` holds `AWAY` and `changing` waiting for `sparse::STATE`.
            let disjoint_pages_at = title_pages::pages_at(unrelated_va, 1, false);
            let disjoint_try_resolve =
                try_resolve_title_page_homes_for(unrelated_va, unrelated_va, 1);
            let disjoint_resolve = homes_from_another_thread(unrelated_va, 1)
                .recv_timeout(Duration::from_secs(5))
                .ok();

            // Release `sparse::STATE` BEFORE asserting so a failure can never poison `STATE`.
            drop(state_hold);

            assert!(title_populated, "{label}: mover did not populate away.title within 5 s");
            assert!(
                !entered_while_state_held,
                "{label}: mover dropped AWAY and reached AFTER_AWAY_DECOMMIT_DROP before sparse_ops.flush() acquired STATE"
            );
            assert!(
                changing_while_state_held,
                "{label}: TitlePages::changing dropped before sparse_ops.flush() completed"
            );
            assert_eq!(
                pages_at_while_state_held, None,
                "{label}: title_pages::pages_at exposed new mapping while old sparse binding was still in effect"
            );
            assert_eq!(
                try_has_while_state_held, None,
                "{label}: title_pages::try_range_has_mappings did not fail closed while sparse alias was pending"
            );
            assert_eq!(
                try_resolve_while_state_held, None,
                "{label}: try_resolve_title_page_homes_for exposed new home while old sparse binding was still in effect"
            );
            assert!(
                dst_early_recv.is_err(),
                "{label}: resolve_title_page_homes observed new home {dst_early_recv:?} before sparse alias published"
            );
            assert_eq!(
                disjoint_pages_at,
                Some(vec![(0, p_other)]),
                "{label}: disjoint title_pages::pages_at blocked or returned wrong page"
            );
            assert_eq!(
                disjoint_try_resolve,
                Some(vec![h_other]),
                "{label}: disjoint try_resolve_title_page_homes_for failed while other VA was changing"
            );
            assert_eq!(
                disjoint_resolve,
                Some(vec![h_other]),
                "{label}: disjoint resolve_title_page_homes blocked while other VA was changing"
            );

            // 4) Phase 2: wait for `mover` to finish `sparse_ops.flush()`, drop `changing` & `AWAY`,
            //    and pause inside `AFTER_AWAY_DECOMMIT_DROP` BEFORE `finish_give_back_and_deferred`.
            {
                let (m, cv) = &*after_drop_entered;
                let mut g = m.lock().unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                while !*g {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    let (next, _) = cv.wait_timeout(g, rem).unwrap();
                    g = next;
                }
                assert!(*g, "{label}: mover did not enter AFTER_AWAY_DECOMMIT_DROP within 5 s");
            }

            // Now that the new homes are visible, `sparse::STATE` must already carry the pinned
            // aliased binding at `dst_va` and the committed tile at `dst2_va`, BEFORE deferred
            // OS/sparse decommits run outside `AWAY`.
            assert_eq!(
                rx_dst.recv_timeout(Duration::from_secs(5)).ok(),
                Some(vec![h_move, h_second]),
                "{label}: blocked resolve_title_page_homes did not receive new homes after sparse flush"
            );
            assert_eq!(
                title_pages::pages_at(dst_va, 2, false),
                Some(vec![(0, p_move), (1, p_second)]),
                "{label}: title_pages::pages_at mismatch at AFTER_AWAY_DECOMMIT_DROP"
            );
            assert_eq!(
                try_resolve_title_page_homes_for(dst_va, dst_va, 2),
                Some(vec![h_move, h_second]),
                "{label}: try_resolve_title_page_homes_for mismatch at AFTER_AWAY_DECOMMIT_DROP"
            );
            assert_eq!(
                resolve_title_page_homes_for(dst_va, dst_va, 2),
                vec![h_move, h_second],
                "{label}: resolve_title_page_homes_for mismatch at AFTER_AWAY_DECOMMIT_DROP"
            );
            assert!(
                crate::hle::d3d12x::sparse::is_tile_committed_for_test(dst_va),
                "{label}: dst_va sparse tile not committed when new home became visible at AFTER_AWAY_DECOMMIT_DROP"
            );
            assert!(
                crate::hle::d3d12x::sparse::is_tile_committed_for_test(dst2_va),
                "{label}: dst2_va sparse tile not committed when new home became visible at AFTER_AWAY_DECOMMIT_DROP"
            );
            {
                let snap = crate::hle::d3d12x::sparse::tile_states_snapshot();
                let dst_flags = snap
                    .get(dst_va)
                    .expect("dst_va must already be mapped in sparse::STATE at AFTER_AWAY_DECOMMIT_DROP");
                assert_ne!(
                    dst_flags & crate::hle::d3d12x::sparse::TILE_FLAG_PINNED,
                    0,
                    "{label}: dst_va must alias pinned pool tile before AFTER_AWAY_DECOMMIT_DROP"
                );
                assert_ne!(
                    dst_flags & crate::hle::d3d12x::sparse::TILE_FLAG_ALIASED,
                    0,
                    "{label}: dst_va must carry TILE_FLAG_ALIASED before AFTER_AWAY_DECOMMIT_DROP"
                );
                let old_flags = snap
                    .get(old_va)
                    .expect("old_va must still be mapped before finish_give_back_and_deferred");
                assert_ne!(
                    old_flags & crate::hle::d3d12x::sparse::TILE_FLAG_ALIASED,
                    0,
                    "{label}: old_va must share aliased tile with dst_va before deferred decommit"
                );
                assert!(
                    snap.get(dst2_va).is_some(),
                    "{label}: dst2_va must be mapped in sparse::STATE at AFTER_AWAY_DECOMMIT_DROP"
                );
            }
            // Verify deferred OS decommits (`old_va` and `h_second`) remain strictly outside `AWAY`.
            assert!(committed_page(old_va), "{label}: old_va decommitted before AFTER_AWAY_DECOMMIT_DROP");
            assert!(committed_page(h_second), "{label}: h_second decommitted before AFTER_AWAY_DECOMMIT_DROP");

            // Disjoint reads and a disjoint map on unrelated VAs still progress cleanly without blocking.
            assert_eq!(
                try_resolve_title_page_homes_for(unrelated_va, unrelated_va, 1),
                Some(vec![h_other]),
                "{label}: disjoint try_resolve failed during AFTER_AWAY_DECOMMIT_DROP"
            );
            assert_eq!(
                homes_from_another_thread(unrelated_va, 1).recv_timeout(Duration::from_secs(5)).ok(),
                Some(vec![h_other]),
                "{label}: disjoint resolve blocked during AFTER_AWAY_DECOMMIT_DROP"
            );
            let mut one_disjoint = [p_disjoint];
            assert_eq!(
                MapTitlePhysicalPages(
                    disjoint_va as *mut c_void,
                    1,
                    0,
                    mem::PAGE_READWRITE,
                    one_disjoint.as_mut_ptr(),
                ) as usize,
                disjoint_va,
                "{label}: disjoint MapTitlePhysicalPages blocked during AFTER_AWAY_DECOMMIT_DROP"
            );
            assert_eq!(resolve_title_page_homes(disjoint_va, 1), vec![h_disjoint]);

            // 5) Release `AFTER_AWAY_DECOMMIT_DROP` so `finish_give_back_and_deferred` completes.
            drop(release_guard);
            mover.join().unwrap();

            assert!(!committed_page(old_va), "{label}: old_va was not decommitted after mover finished");
            assert!(!committed_page(h_second), "{label}: h_second was not decommitted after mover finished");
            assert!(committed_page(dst_va) && committed_page(dst2_va));
            assert_eq!(std::ptr::read_volatile(dst_va as *const u32), SENTINEL_MOVE);
            assert_eq!(std::ptr::read_volatile(dst2_va as *const u32), SENTINEL_SECOND);
            assert_eq!(std::ptr::read_volatile(unrelated_va as *const u32), SENTINEL_OTHER);
            {
                let snap = crate::hle::d3d12x::sparse::tile_states_snapshot();
                let dst_flags = snap.get(dst_va).expect("dst_va must stay mapped after deferred decommit");
                assert_ne!(
                    dst_flags & crate::hle::d3d12x::sparse::TILE_FLAG_PINNED,
                    0,
                    "{label}: dst_va lost pinned tile after deferred decommit"
                );
                assert_ne!(
                    dst_flags & crate::hle::d3d12x::sparse::TILE_FLAG_ALIASED,
                    0,
                    "{label}: dst_va lost aliased tile after deferred decommit"
                );
            }
            drop(cleanup);
        }

        for va in reserved_vas {
            let _ = VirtualFree(va as *mut c_void, 0, mem::MEM_RELEASE);
        }
        lazy::set_sparse_cpu_for_tests(None);
    }
}

#[test]
fn home_scratch_shrinking_and_empty_queries_leave_no_locations_behind() {
    let mut scratch = PageHomeScratch::default();
    let a = 0x9000_1800_0000usize;
    let b = a + 0x1000_0000;
    for n in [16, 3, 7, 0, 1, 16, 4097, 0, 2] {
        let first = a + n * PHYS_PAGE;
        let expected: Vec<_> = (0..n).map(|i| first + i * PHYS_PAGE).collect();
        scratch.with_homes(b, first, n, |keys| assert_eq!(keys, expected.as_slice()));
        scratch.with_homes(first, first, n, |keys| assert_eq!(keys, expected.as_slice()));
    }
    scratch.with_homes(usize::MAX, usize::MAX, 2, |keys| {
        assert_eq!(keys, &[usize::MAX, usize::MAX])
    });
}

#[test]
fn home_scratch_rechecks_explicit_unmap_and_released_view() {
    let cpu = 0x9000_1a00_0000usize;
    let gpu = 0x9000_1b00_0000usize;
    let mut scratch = PageHomeScratch::default();
    scratch.with_homes(gpu, cpu, 2, |keys| assert_eq!(keys, &[cpu, cpu + PHYS_PAGE]));
    mirrors::set_for_watch_test(gpu + PHYS_PAGE, 0, 0);
    let observed = scratch.with_homes(gpu, cpu, 2, |keys| keys.to_vec());
    mirrors::unset_for_watch_test(gpu + PHYS_PAGE);
    assert_eq!(observed, &[cpu, gpu + PHYS_PAGE]);
    scratch.with_homes(gpu, cpu, 2, |keys| assert_eq!(keys, &[cpu, cpu + PHYS_PAGE]));
}

#[test]
fn home_scratch_gpu_replaces_cpu_hits_including_on_empty_ranges() {
    let gpu = 0x9000_1d00_0000usize;
    let mut pairs = vec![(3, 32), (5, 64)];
    mirrors::shown_pages_at_into(gpu, 2, &mut pairs);
    assert!(pairs.is_empty());
    pairs.push((0, 32));
    mirrors::set_for_watch_test(gpu + PHYS_PAGE, 0, 0);
    mirrors::shown_pages_at_into(gpu, 2, &mut pairs);
    mirrors::unset_for_watch_test(gpu + PHYS_PAGE);
    assert_eq!(pairs, &[(1, 0)]);
    mirrors::shown_pages_at_into(gpu, 0, &mut pairs);
    assert!(pairs.is_empty());
}

#[test]
fn home_scratch_conflicting_cpu_lookup_clears_previous_result() {
    let first = 0x9000_1c00_0000usize;
    let _guard = AWAY.lock().unwrap();
    let mut table = title_pages::TitlePages::default();
    table.insert(first, 32);
    let mut pairs = Vec::new();
    assert_eq!(title_pages::pages_at_into(first, 1, false, &mut pairs), Some(()));
    assert_eq!(pairs, &[(0, 32)]);
    {
        let _changing = table.changing([(first, first + PHYS_PAGE)]);
        assert_eq!(title_pages::pages_at_into(first, 1, false, &mut pairs), None);
        assert!(pairs.is_empty());
        assert_eq!(title_pages::pages_at_into(first, 1, true, &mut pairs), Some(()));
        assert_eq!(pairs, &[(0, 32)]);
    }
    table.remove(first);
    assert_eq!(title_pages::pages_at_into(first, 1, false, &mut pairs), Some(()));
    assert!(pairs.is_empty());
}

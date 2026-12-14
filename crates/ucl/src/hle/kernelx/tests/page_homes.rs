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

/// A move whose destination cannot be committed fails with the page still mapped away where
/// it was: its bytes and both lookups are kept.
#[test]
fn a_page_whose_move_fails_stays_mapped_where_it_was() {
    unsafe {
        let old = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
        *(old as *mut u32) = 7;
        // an address with nothing reserved: committing there fails
        let at = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        mem::VirtualFree(at as *mut c_void, 0, mem::MEM_RELEASE);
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
        assert_eq!(memory_changes::after(then, to, to + 4 * P), Some(vec![(to, to + 2 * P)]), "and noted as changed");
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
            assert_eq!(memory_changes::after(then, p, p + N), Some(vec![(p + 0x1000, p + 0x3000)]), "{graphics:#x}");
            let then = memory_changes::now();
            assert_eq!(VirtualFree((p + 0x1001) as *mut c_void, 0, mem::MEM_RELEASE), 0);
            assert_eq!(memory_changes::after(then, p, p + N), Some(vec![]), "nothing went");
            assert_eq!(VirtualFree(p as *mut c_void, 0, mem::MEM_RELEASE), 1);
            assert_eq!(memory_changes::after(then, p, p + N), Some(vec![(p, p + N)]), "{graphics:#x}: all of it");
        }
        // (the attributes of graphics memory in `xmem_and_physical_page_overflows_fail_cleanly`)
        let attrs = 1u64 << 29;
        let p = XMemAllocDefault(N, attrs) as usize;
        if p != 0 && XAllocAttrs::decode(attrs).memory_type != 0 {
            let then = memory_changes::now();
            XMemFreeDefault(p as *mut c_void, attrs);
            assert_eq!(memory_changes::after(then, p, p + N), Some(vec![(p, p + N)]));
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

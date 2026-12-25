use super::*;

#[test]
fn physical_pages_in_uma() {
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return };
        let mut n = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        // 4 KiB frame numbers: multiples of 16, consecutive pages 16 apart
        assert!(pages[0].is_multiple_of(16) && pages[1] == pages[0] + 16);
        let p = MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 4, pages.as_mut_ptr());
        assert!(!p.is_null() && u.contains(p as usize) && (p as usize - u.base()) % PHYS_PAGE == 0);
        *(p as *mut u32).add(PHYS_PAGE / 4) = 0x55AA; // page 1
        // the same pages mapped again: the same memory
        let q = MapTitlePhysicalPages(p, 3, 0, 4, pages.as_mut_ptr());
        assert_eq!(q, p);
        // a single page of the block maps to its own place
        let r = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages.as_mut_ptr().add(1));
        assert_eq!(*(r as *const u32), 0x55AA);
        // scattered pages: refused
        let mut scattered = [pages[2], pages[0]];
        assert!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, scattered.as_mut_ptr()).is_null());
        // … but one by one they go to addresses of their own
        let at = [page_home(pages[0]).unwrap(), page_home(pages[2]).unwrap()].map(|a| a as *mut c_void);
        let mut ids = [pages[0] as u64, pages[2] as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 2, ids.as_mut_ptr()), 1);
        ids[1] += 1;
        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 2, ids.as_mut_ptr()), 0, "not a page number");
        // Page numbers must refer to one registered allocation; arithmetic is checked before
        // constructing an address inside the reserved UMA region.
        let mut outside = [page_number(u.size() / PHYS_PAGE)];
        assert!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, outside.as_mut_ptr()).is_null());
        let mut wrapping = [usize::MAX];
        assert!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, wrapping.as_mut_ptr()).is_null());
        // freed: the block is gone (other tests use UMA at the same time, so not `u.used()`)
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, pages.as_mut_ptr()), 1);
        assert!(!PHYS_BLOCKS.lock().unwrap().contains_key(&page_index(pages[0]).unwrap()));
        assert!(MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 4, pages.as_mut_ptr()).is_null());
    }
}

#[test]
fn free_physical_pages_unmarks_lazy_away_mapping() {
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return };
        let mut n = 1usize;
        let mut page = 0usize;
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, &mut page), 1);
        let home = page_home(page).expect("page home");
        if !u.is_sparse(home) {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut page);
            return;
        }
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, &mut page) as usize, r);
        assert!(!committed_page(r), "fresh page mapped into reservation starts lazy");
        // Freeing the physical page directly must drop the lazy entry so `r` is not
        // silently committed later by `lazy::ensure` or the VEH handler.
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut page), 1);
        lazy::ensure(r, 4);
        assert!(!committed_page(r), "freed away-mapped page must not remain in lazy::LAZY");
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn free_physical_pages_stale_lazy_mark_does_not_lose_reused_reservation_writes() {
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home_a = page_home(pages[0]).expect("page A home");
        let home_b = page_home(pages[1]).expect("page B home");
        if !u.is_sparse(home_a) || !u.is_sparse(home_b) {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
            return;
        }
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(r, 0);

        // 1. Map untouched page A away at `r` (marks `r` lazy), then free A directly.
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, &mut pages[0]) as usize, r);
        assert!(!committed_page(r));
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut pages[0]), 1);

        // 2. Write page B at home, then map B away at `r` and overwrite at `r`.
        assert_eq!(MapTitlePhysicalPages(home_b as *mut c_void, 1, 0, 4, &mut pages[1]) as usize, home_b);
        *(home_b as *mut u32) = 0x1122_3344;
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, &mut pages[1]) as usize, r);
        assert_eq!(*(r as *const u32), 0x1122_3344);
        *(r as *mut u32) = 0xCAFE_BABE;

        // 3. Map B back home: `unmap_away(r)` must copy `r` back to `home_b` instead of
        //    skipping the copy on a stale lazy mark left behind by A.
        assert_eq!(MapTitlePhysicalPages(home_b as *mut c_void, 1, 0, 4, &mut pages[1]) as usize, home_b);
        assert_eq!(*(home_b as *const u32), 0xCAFE_BABE, "stale lazy mark must not drop writes on B");

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut pages[1]), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// A read by page number that comes while its pages are being freed finds them gone; it does not
/// read memory that is released meanwhile.
#[test]
fn a_read_by_page_number_waits_for_the_pages_being_freed() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return;
        }
        let (mut n, mut page) = (1usize, 0usize);
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, &mut page), 1);
        assert!(write_physical_pages(&[page], 0, &[7; 16]));
        let reader = std::rc::Rc::new(std::cell::RefCell::new(None));
        let r = reader.clone();
        BEFORE_BLOCKS_GO.set(Some(Box::new(move || {
            let (started, go) = std::sync::mpsc::channel();
            *r.borrow_mut() = Some(std::thread::spawn(move || {
                started.send(()).unwrap();
                let mut b = [0u8; 16];
                read_physical_pages(&[page], 0, &mut b)
            }));
            go.recv().unwrap();
            // (time for a read that does not wait; one that does needs none)
            std::thread::sleep(std::time::Duration::from_millis(100));
        })));
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut page), 1);
        let read = reader.borrow_mut().take().unwrap().join().unwrap();
        assert!(!read, "the page was read while its block was going");
    }
}

/// A page is unmapped while its home cannot be committed again: with UCL's ballast the home is
/// got after all and has the page's bytes; without, the process ends instead of going on with
/// a page that lost them. (In a process of its own: the ballast is one for all tests.)
#[test]
fn a_page_is_not_lost_when_its_home_cannot_be_committed() {
    const CHILD: &str = "UCL_TEST_HOME_COMMIT_CHILD";
    let Ok(mode) = std::env::var(CHILD) else {
        for (mode, code) in [("ballast", 0), ("spent", 0), ("none", lazy::COMMIT_FAILED_STATUS)] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::kernelx::tests::physical_pages::a_page_is_not_lost_when_its_home_cannot_be_committed", "--nocapture"])
                .env(CHILD, mode)
                .output()
                .unwrap();
            let (out, err) = (String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            assert_eq!(output.status.code(), Some(code), "{mode}: {out}\n{err}");
        }
        return;
    };
    unsafe {
        let skipped = || std::process::exit(if mode == "ballast" || mode == "spent" { 0 } else { lazy::COMMIT_FAILED_STATUS });
        if crate::gpu::uma::get().is_none() {
            skipped();
        }
        let (mut n, mut page) = (1usize, 0usize);
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, &mut page), 1);
        let home = page_home(page).unwrap();
        if !lazy_home(home) {
            skipped();
        }
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, &mut page) as usize, r);
        *(r as *mut u32) = 0x1234_5678;
        assert!(!committed_page(home), "a home is given back while its page is away");
        let rec0 = crate::alloc_guard::recovered();
        if mode == "ballast" {
            assert!(crate::alloc_guard::set_ballast(PHYS_PAGE));
        } else if mode == "spent" {
            assert!(crate::alloc_guard::set_ballast(PHYS_PAGE));
            assert!(crate::alloc_guard::release_ballast());
        }
        // Fail both `commit_cpu_with_away`'s initial try and its post-reclaim retry so
        // recovery reaches `try_commit_with_ballast` (and ends the process in `"none"`).
        lazy::FAIL_COMMITS.set(2);
        let mut none = 0usize;
        MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, &mut none);
        assert!(mode == "ballast" || mode == "spent", "the page was unmapped with no memory for its home");
        assert!(!crate::alloc_guard::ballast_held(), "freed for the home");
        if mode == "spent" {
            assert_eq!(lazy::FAIL_COMMITS.get(), 0);
            assert_eq!(crate::alloc_guard::recovered(), rec0, "spent-ballast retry must not increment recovered");
        }
        assert!(committed_page(home));
        assert_eq!(*(home as *const u32), 0x1234_5678);
    }
}

/// A page mapped away from a home in a sparse window is committed once: the home gives its
/// memory back while the page is away and has the page's contents again when it returns.
#[test]
fn a_page_away_from_home_is_committed_once() {
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home = page_home(pages[1]).unwrap();
        if !u.is_sparse(home) {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
            return;
        }
        assert!(!committed_page(home), "a sparse home is only reserved until it is used");
        let mut never = [pages[0]];
        let r0 = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_eq!(MapTitlePhysicalPages(r0 as *mut c_void, 1, 0, 4, never.as_mut_ptr()) as usize, r0);
        assert_eq!(*(r0 as *const u32), 0, "a page never used reads as zeros");
        assert!(!committed_page(home - PHYS_PAGE), "and its home stays reserved");
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pages.as_mut_ptr()) as usize + PHYS_PAGE, home);
        *(home as *mut u32) = 0x1234_5678;
        let r = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let mut one = [pages[1]];
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, r);
        assert_eq!(*(r as *const u32), 0x1234_5678);
        assert!(!committed_page(home), "the home is given back while the page is away");
        *(r as *mut u32) = 0x9ABC_DEF0;
        // back home (the whole allocation at its home): committed, with what was written away
        let p = MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pages.as_mut_ptr()) as usize;
        assert_eq!(p + PHYS_PAGE, home);
        assert!(committed_page(home));
        assert_eq!(*(home as *const u32), 0x9ABC_DEF0);
        assert!(!committed_page(r), "the other address is decommitted");
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        mem::VirtualFree(r0 as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Fresh pages mapped into a reservation in one call are left lazy with a few VirtualQuery
/// calls, not two per page (13 s under Wine for a title's 98,304 pages); a committed page
/// among them is still told from the reserved ones.
#[test]
fn mapping_fresh_pages_does_not_query_each_page() {
    const N: usize = 64;
    unsafe {
        let Some(u) = crate::gpu::uma::get() else { return };
        let mut n = N;
        let mut pages = [0usize; N];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let home = page_home(pages[0]).unwrap();
        if !u.is_sparse(home) {
            FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr());
            return;
        }
        let r = mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let used = r + 3 * PHYS_PAGE;
        assert!(!mem::VirtualAlloc(used as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        *(used as *mut u32) = 0xABAB_ABAB;
        let before = VIRTUAL_QUERIES.with(|q| q.get());
        assert_eq!(MapTitlePhysicalPages(r as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, r);
        let queries = VIRTUAL_QUERIES.with(|q| q.get()) - before;
        assert!(queries <= 8, "{queries} VirtualQuery calls for {N} pages");
        assert_eq!(*(used as *const u32), 0, "a committed page is told from the reserved ones: it is not left lazy");
        assert!(!committed_page(r + 2 * PHYS_PAGE) && !committed_page(r + 4 * PHYS_PAGE), "the others are left lazy");
        assert!(!committed_page(page_home(pages[N - 1]).unwrap()), "and their homes stay reserved");
        assert_eq!(*((r + 4 * PHYS_PAGE) as *const u32), 0);
        // back home: the pages left lazy are unmarked (a freed one stays marked, and the address
        // is another test's later)
        assert!(!MapTitlePhysicalPages(std::ptr::null_mut(), N, 0, 4, pages.as_mut_ptr()).is_null());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// `XMemMapPhysicalPagesScatter` with no page array unmaps each address, as page 0 does (a
/// retail game unmaps so while it streams; refused, it stopped on its own `int3`).
#[test]
fn scatter_without_pages_unmaps() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let mut n = 2;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let r = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(r != 0);
        let addrs = [r as *mut c_void, (r + PHYS_PAGE) as *mut c_void];
        let mut ids = [pages[0] as u64, pages[1] as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, ids.as_mut_ptr()), 1);
        (r as *mut u32).write_volatile(7);
        ((r + PHYS_PAGE) as *mut u32).write_volatile(9);
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, std::ptr::null_mut()), 1, "no page array: unmapped, not refused");
        for a in addrs {
            assert!(!crate::gpu::shader::readable(a as usize, 4), "{a:p} still mapped");
        }
        // the pages kept what was written: mapped again, they read it
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, ids.as_mut_ptr()), 1);
        assert_eq!(((r as *const u32).read_volatile(), ((r + PHYS_PAGE) as *const u32).read_volatile()), (7, 9));
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, std::ptr::null_mut()), 1);
        // no addresses: the same answer with and without a page array
        let mut none = [0u64; 1];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 0, std::ptr::null_mut()), XMemMapPhysicalPagesScatter(addrs.as_ptr(), 0, none.as_mut_ptr()));
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// Pages mapped, half of them written, then all mapped again in one call – at another
/// address or the same one: the written ones keep their contents. The first pages of the
/// call are never-used (nothing to move), the ones after them are moved: what a run of
/// the pages asked about before says is no longer true (the home they moved to is committed
/// by now, the address they left decommitted).
unsafe fn remap_keeps_what_was_written(same_address: bool) {
    const N: usize = 8;
    let Some(mut pages) = sparse_pages(N) else { return };
    let r1 = mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    let r2 = if same_address { r1 } else { mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize };
    assert_eq!(MapTitlePhysicalPages(r1 as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, r1);
    for i in N / 2..N {
        *((r1 + i * PHYS_PAGE) as *mut u32) = 0x100 + i as u32;
    }
    assert_eq!(MapTitlePhysicalPages(r2 as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, r2);
    for i in 0..N {
        let want = if i >= N / 2 { 0x100 + i as u32 } else { 0 };
        assert_eq!(*((r2 + i * PHYS_PAGE) as *const u32), want, "page {i} (same address: {same_address})");
    }
    // back home: the pages left lazy are unmarked (a freed one stays marked, and the address
    // is another test's later)
    assert!(!MapTitlePhysicalPages(std::ptr::null_mut(), N, 0, 4, pages.as_mut_ptr()).is_null());
    assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr()), 1);
    mem::VirtualFree(r1 as *mut c_void, 0, mem::MEM_RELEASE);
    if !same_address {
        mem::VirtualFree(r2 as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn pages_mapped_again_at_another_address_keep_what_was_written() {
    unsafe { remap_keeps_what_was_written(false) }
}

#[test]
fn pages_mapped_again_at_the_same_address_keep_what_was_written() {
    unsafe { remap_keeps_what_was_written(true) }
}

/// Pages never used, mapped again (they are only unmarked: memory is as it was) cost no
/// more queries than the first time.
#[test]
fn mapping_lazy_pages_again_does_not_query_each_page() {
    const N: usize = 64;
    unsafe {
        let Some(mut pages) = sparse_pages(N) else { return };
        let r1 = mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let r2 = mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_eq!(MapTitlePhysicalPages(r1 as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, r1);
        for to in [r1, r2] {
            let before = VIRTUAL_QUERIES.with(|q| q.get());
            assert_eq!(MapTitlePhysicalPages(to as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, to);
            let queries = VIRTUAL_QUERIES.with(|q| q.get()) - before;
            assert!(queries <= 8, "{queries} VirtualQuery calls for {N} pages mapped again");
        }
        // back home: the pages left lazy are unmarked (a freed one stays marked, and the address
        // is another test's later)
        assert!(!MapTitlePhysicalPages(std::ptr::null_mut(), N, 0, 4, pages.as_mut_ptr()).is_null());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r1 as *mut c_void, 0, mem::MEM_RELEASE);
        mem::VirtualFree(r2 as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

/// `XMemMapPhysicalPagesScatter` against a model of physical pages: random scatters of
/// pages to addresses (page 0: unmap), writes through the addresses and maps of the whole
/// allocation at its home. After each step every page reads what was last written to it
/// wherever it is mapped, a page never written reads zeros, and an address with no page is
/// not committed.
#[test]
fn scatter_matches_a_model_of_physical_pages() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        const PAGES: usize = 24;
        const SLOTS: usize = 32;
        for seed in 1..=4u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = move || {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                x.wrapping_mul(0x2545_F491_4F6C_DD1D)
            };
            let mut n = PAGES;
            let mut pages = [0usize; PAGES];
            assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let r = mem::VirtualAlloc(std::ptr::null(), SLOTS * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
            assert!(r != 0);
            let slot = |s: usize| r + s * PHYS_PAGE;
            // model: what each page holds (first and last dword), where it is (None: home)
            let mut value = [(0u32, 0u32); PAGES];
            let mut at: [Option<usize>; PAGES] = [None; PAGES];
            let mut held: [Option<usize>; SLOTS] = [None; SLOTS];
            let mut home: Option<usize> = None;
            let read = |a: usize| ((a as *const u32).read_volatile(), ((a + PHYS_PAGE - 4) as *const u32).read_volatile());
            for step in 0..600 {
                match next() % 8 {
                    // a scatter of 1–4 (slot, page or none)
                    0..=3 => {
                        let k = 1 + (next() % 4) as usize;
                        let mut addrs = Vec::new();
                        let mut ids = Vec::new();
                        for _ in 0..k {
                            let s = (next() % SLOTS as u64) as usize;
                            let p = if next() % 5 == 0 { None } else { Some((next() % PAGES as u64) as usize) };
                            addrs.push(slot(s) as *mut c_void);
                            ids.push(p.map_or(0, |p| pages[p] as u64));
                            // model, in call order: what the slot held goes home; the page leaves
                            // where it was
                            if let Some(q) = held[s].take() {
                                at[q] = None;
                            }
                            if let Some(p) = p {
                                if let Some(old) = at[p].take() {
                                    held[old] = None;
                                }
                                at[p] = Some(s);
                                held[s] = Some(p);
                            }
                        }
                        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), k, ids.as_mut_ptr()), 1, "seed {seed} step {step}");
                    }
                    // a write through a mapped slot
                    4..=6 => {
                        let s = (next() % SLOTS as u64) as usize;
                        if let Some(p) = held[s] {
                            let v = ((next() as u32) | 1, (next() as u32) | 1);
                            (slot(s) as *mut u32).write_volatile(v.0);
                            ((slot(s) + PHYS_PAGE - 4) as *mut u32).write_volatile(v.1);
                            value[p] = v;
                        }
                    }
                    // the whole allocation at its home: every page leaves its slot
                    _ => {
                        let h = MapTitlePhysicalPages(std::ptr::null_mut(), PAGES, 0, 4, pages.as_mut_ptr()) as usize;
                        assert!(h != 0);
                        home = Some(h);
                        at = [None; PAGES];
                        held = [None; SLOTS];
                        for (p, &v) in value.iter().enumerate() {
                            assert_eq!(read(h + p * PHYS_PAGE), v, "seed {seed} step {step}: page {p} at home");
                        }
                    }
                }
                for s in 0..SLOTS {
                    match held[s] {
                        Some(p) => assert_eq!(read(slot(s)), value[p], "seed {seed} step {step}: page {p} at slot {s}"),
                        None => assert!(!committed_page(slot(s)), "seed {seed} step {step}: slot {s} has no page but is committed"),
                    }
                }
            }
            let _ = home;
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), PAGES, pages.as_mut_ptr()), 1);
            mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}

/// A home a page went back to in a call, then decommitted in the same call because another
/// page was mapped at that address and unmapped again, is not taken as committed: mapping
/// its page away does not read decommitted memory.
#[test]
fn a_home_decommitted_in_the_same_call_is_asked_again() {
    unsafe {
        let Some(_) = crate::gpu::uma::get() else { return };
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
        let (p, q) = (pages[0], pages[1]);
        let h = page_home(p).unwrap();
        let r = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        let (s, t) = (r as *mut c_void, (r + PHYS_PAGE) as *mut c_void);
        let mut one = [p as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(&s, 1, one.as_mut_ptr()), 1);
        *(s as *mut u32) = 7;
        // one call: p home (h holds it), q at h, h unmapped (decommitted), p to t
        let at = [s, h as *mut c_void, h as *mut c_void, t];
        let mut ids = [0, q as u64, 0, p as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), 4, ids.as_mut_ptr()), 1);
        // (t reads: committed, or committed on first use)
        let _ = (t as *const u32).read_volatile();
        assert!(!committed_page(s as usize));
        let mut none = [0u64, 0];
        let both = [s, t];
        assert_eq!(XMemMapPhysicalPagesScatter(both.as_ptr(), 2, none.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

// Exercise the same MEM_RESERVE homes as the non-UMA fallback, without
// exhausting the adapter or asking the test machine for a multi-GiB block.
unsafe fn test_plain_pool(n: usize) -> (usize, Vec<usize>) {
    let u = crate::gpu::uma::get().expect("UMA required to exercise page maps");
    let base = mem::VirtualAlloc(std::ptr::null(), n * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
    assert_ne!(base, 0);
    assert!(!u.contains(base) && lazy_home(base));
    let first = NEXT_PAGE_INDEX.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    assert!(PHYS_BLOCKS.lock().unwrap().insert(first, PhysBlock::new(n, base)).is_none());
    (base, (first..first + n).map(page_number).collect())
}

unsafe fn test_committed_pages(base: usize, n: usize) -> usize {
    (0..n).filter(|i| committed_page(base + i * PHYS_PAGE)).count()
}

/// Runs a test that ends with the last free of a plain pool, and returns the pool. Its address
/// space is given back then, so another thread can have it already. If anything is there, the
/// test runs again with a new pool. A home that is never given back fails every time.
unsafe fn until_home_is_free(once: unsafe fn() -> Option<(usize, usize)>) {
    for _ in 0..8 {
        let Some((home, n)) = once() else { return };
        let free = |at: usize| {
            let mut m: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            mem::VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0 && m.State == mem::MEM_FREE
        };
        if (0..n).all(|i| free(home + i * PHYS_PAGE)) { return; }
    }
    panic!("the home of a freed pool is still there");
}

#[test]
fn verify_plain_home_fallback_rotations() {
    unsafe { until_home_is_free(plain_home_fallback_rotations_once) }
}

unsafe fn plain_home_fallback_rotations_once() -> Option<(usize, usize)> {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            crate::gpu::recomp::runner::skip_test("no unified memory");
            return None;
        }
        const N: usize = 256;
        let (home, mut pages) = test_plain_pool(N);
        let bytes = N * PHYS_PAGE;
        let away = mem::VirtualAlloc(std::ptr::null(), bytes * 2, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(away, 0);
        note_title_region(away, bytes * 2, TitleRegionKind::GpuFallback);
        let counts = || [home, away, away + bytes].map(|p| test_committed_pages(p, N));
        assert_eq!(counts(), [0, 0, 0]);
        let data: Vec<u8> = (0..bytes).map(|i| ((i / PHYS_PAGE) ^ (i % 251)) as u8).collect();
        let mut read = vec![0u8; bytes];
        assert!(write_physical_pages(&pages, 0, &data));
        assert_eq!(counts(), [N, 0, 0]);
        for cycle in 0..4 {
            for (addr, expected) in [(away, [0, N, 0]), (away + bytes, [0, 0, N])] {
                assert_eq!(MapTitlePhysicalPages(addr as *mut c_void, N, 0, 4, pages.as_mut_ptr()) as usize, addr);
                assert_eq!(counts(), expected, "cycle {cycle}");
                assert!(read_physical_pages(&pages, 0, &mut read));
                assert!(read == data);
            }
            let at: Vec<_> = (0..N).map(|i| (away + bytes + i * PHYS_PAGE) as *mut c_void).collect();
            let mut ids = vec![0u64; N];
            assert_eq!(XMemMapPhysicalPagesScatter(at.as_ptr(), N, ids.as_mut_ptr()), 1);
            assert_eq!(counts(), [N, 0, 0], "unmap cycle {cycle}");
            assert!(read_physical_pages(&pages, 0, &mut read));
            assert!(read == data);
            eprintln!("cycle={cycle} home/first/second={:?}, payload verified", counts());
        }
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr()), 1);
        assert!(!physical_pages_live(&pages));
        assert_eq!(counts()[1..], [0, 0]);
        forget_title_region(away);
        assert_ne!(mem::VirtualFree(away as *mut c_void, 0, mem::MEM_RELEASE), 0);
        Some((home, N))
    }
}

#[test]
fn verify_partial_free_removes_only_the_selected_pages() {
    unsafe { until_home_is_free(partial_free_removes_only_the_selected_pages_once) }
}

unsafe fn partial_free_removes_only_the_selected_pages_once() -> Option<(usize, usize)> {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            crate::gpu::recomp::runner::skip_test("no unified memory");
            return None;
        }
        const N: usize = 128;
        let (home, pages) = test_plain_pool(N);
        assert!(write_physical_pages(&pages, 0, &vec![0x51; N * PHYS_PAGE]));
        assert_eq!(test_committed_pages(home, N), N);
        let mut freed: Vec<_> = pages.iter().step_by(2).copied().collect();
        let mut kept: Vec<_> = pages.iter().skip(1).step_by(2).copied().collect();
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), freed.len(), freed.as_mut_ptr()), 1);
        let committed = test_committed_pages(home, N);
        let stale = freed.iter().filter(|&&id| physical_pages_live(&[id])).count();
        let mut sample = [0u8; 1];
        let accepts_read = read_physical_pages(&freed[0..1], 0, &mut sample);
        assert!(physical_pages_live(&kept));
        for id in &kept {
            assert!(read_physical_pages(&[*id], 0, &mut sample));
            assert_eq!(sample, [0x51]);
        }
        eprintln!("partial free: released={} live_siblings={} still_committed={committed} stale_live={stale} accepts_freed_read={accepts_read}", freed.len(), kept.len());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), kept.len(), kept.as_mut_ptr()), 1);
        assert_eq!((stale, accepts_read, committed), (0, false, N / 2));
        Some((home, N))
    }
}

#[test]
fn verify_public_allocator_rejects_released_page_number() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let mut n = 4;
        let mut ids = [0usize; 4];
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, ids.as_mut_ptr()), 1);
        assert_eq!(n, 4);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, ids.as_mut_ptr().add(1)), 1);
        let stale = physical_pages_live(&ids[1..2]);
        let mut rest = [ids[0], ids[2], ids[3]];
        assert!(physical_pages_live(&rest));
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, rest.as_mut_ptr()), 1);
        assert!(!physical_pages_live(&rest));
        assert!(!stale, "public allocation still accepts a released id");
    }
}

#[test]
fn verify_partial_free_duplicates_and_cached_lookup() {
    unsafe { until_home_is_free(partial_free_duplicates_and_cached_lookup_once) }
}

unsafe fn partial_free_duplicates_and_cached_lookup_once() -> Option<(usize, usize)> {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            crate::gpu::recomp::runner::skip_test("no unified memory");
            return None;
        }
        let (home, mut pages) = test_plain_pool(4);
        assert!(write_physical_pages(&pages, 0, &vec![0x31; 4 * PHYS_PAGE]));
        let mut duplicate = [pages[1], pages[1], pages[1]];
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, duplicate.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, duplicate.as_mut_ptr()), 1);
        let mut live = [pages[0], pages[2], pages[3]];
        assert!(physical_pages_live(&live));
        assert_eq!(test_committed_pages(home, 4), 3);
        {
            let blocks = PHYS_BLOCKS.lock().unwrap();
            let mut last = None;
            assert_eq!(page_home_cached(&blocks, &mut last, pages[0]), Some(home));
            assert_eq!(page_home_cached(&blocks, &mut last, pages[1]), None);
            assert_eq!(page_home_cached(&blocks, &mut last, pages[2]), Some(home + 2 * PHYS_PAGE));
        }
        assert!(!write_physical_pages(&pages[1..2], 0, &[0xFF]));
        assert!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages.as_mut_ptr().add(1)).is_null());
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, live.as_mut_ptr()), 1);
        Some((home, 4))
    }
}

#[test]
fn verify_partial_free_preserves_moved_and_foreign_data() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let (home, mut pages) = test_plain_pool(2);
        let (_, mut other) = test_plain_pool(1);
        let to = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        assert!(!to.is_null());
        assert!(write_physical_pages(&pages, 0, &[0xA1]));
        assert!(write_physical_pages(&other, 0, &[0xB2]));
        let addrs = [to, home as *mut c_void];
        let mut ids = [pages[0] as u64, other[0] as u64];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, ids.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr()), 1);
        assert!(!physical_pages_live(&pages[..1]));
        assert!(committed_page(home) && committed_page(to as usize));
        assert_eq!(std::ptr::read_volatile(to as *const u8), 0xA1);
        let mut read = [0u8; 1];
        assert!(read_physical_pages(&other, 0, &mut read));
        assert_eq!(read, [0xB2]);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr().add(1)), 1);
        read[0] = 0;
        assert!(read_physical_pages(&other, 0, &mut read));
        assert_eq!(read, [0xB2]);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, other.as_mut_ptr()), 1);
        assert_ne!(mem::VirtualFree(to, 0, mem::MEM_RELEASE), 0);
    }
}

#[test]
fn verify_partial_free_spans_blocks_and_sparse_home() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let Some(mut sparse) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no sparse homes");
        };
        let (plain_base, plain) = test_plain_pool(3);
        let sparse_base = page_home(sparse[0]).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 4, sparse.as_mut_ptr()) as usize, sparse_base);
        for p in [&plain, &sparse] {
            assert!(write_physical_pages(p, 0, &vec![0x61; 3 * PHYS_PAGE]));
        }
        let mut freed = [sparse[0], plain[2], plain[1], sparse[1]];
        let mut live = [sparse[2], plain[0]];
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), freed.len(), freed.as_mut_ptr()), 1);
        assert_eq!(test_committed_pages(sparse_base, 3), 1);
        assert_eq!(test_committed_pages(plain_base, 3), 1);
        for &id in &freed {
            assert!(!physical_pages_live(&[id]));
        }
        let mut read = [0u8; 1];
        for &id in &live {
            assert!(read_physical_pages(&[id], 0, &mut read));
            assert_eq!(read, [0x61]);
        }
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), live.len(), live.as_mut_ptr()), 1);
        assert!(!physical_pages_live(&live));
    }
}

#[test]
fn pending_decommits_unlocks_away_for_disjoint_map_and_blocks_overlapping_reuse() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let Some(mut pages_a) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let Some(mut pages_b) = sparse_pages(1) else {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_a.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let home_a = page_home(pages_a[0]).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages_a.as_mut_ptr()) as usize, home_a);
        *(home_a as *mut u32) = 0xDEAD_BEEF;

        let va_a = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        let va_b = mem::VirtualAlloc(std::ptr::null(), PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        assert!(!va_a.is_null() && !va_b.is_null());

        let entered = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let entered_hook = std::sync::Arc::clone(&entered);
        let release_hook = std::sync::Arc::clone(&release);

        let va_a_raw = va_a as usize;
        let va_b_raw = va_b as usize;
        let page_a = pages_a[0];
        let mut page_b = pages_b[0];

        let t1 = std::thread::spawn(move || {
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
            let mut pa = page_a;
            assert_eq!(MapTitlePhysicalPages(va_a_raw as *mut c_void, 1, 0, 4, &mut pa) as usize, va_a_raw);
        });

        // Wait until t1 has dropped AWAY and registered `home_a` in `PendingDecommits`.
        {
            let (m, cv) = &*entered;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }

        // Disjoint MapTitlePhysicalPages must complete immediately while t1 is stalled outside AWAY!
        assert_eq!(MapTitlePhysicalPages(va_b, 1, 0, 4, &mut page_b) as usize, va_b_raw);
        *(va_b as *mut u32) = 0x1357_2468;

        // Overlapping `MapTitlePhysicalPages(NULL, ..., [page_a])` / `write_physical_pages` MUST
        // block until t1 completes OS VirtualFree(home_a, MEM_DECOMMIT), then succeed cleanly.
        let overlap_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let overlap_done_w = std::sync::Arc::clone(&overlap_done);
        let t_overlap = std::thread::spawn(move || {
            let mut pa = page_a;
            let mapped = MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, &mut pa) as usize;
            assert_eq!(mapped, home_a);
            assert_eq!(*(home_a as *const u32), 0xDEAD_BEEF);
            overlap_done_w.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !overlap_done.load(Ordering::Acquire),
            "overlapping remap onto pending-decommit home must wait until decommit finishes"
        );

        // Unblock t1 and verify both threads finish cleanly with intact bytes.
        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        t1.join().unwrap();
        t_overlap.join().unwrap();
        assert!(overlap_done.load(Ordering::Acquire));

        let mut buf = [0u8; 4];
        assert!(read_physical_pages(&[page_b], 0, &mut buf));
        assert_eq!(u32::from_le_bytes(buf), 0x1357_2468);

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_a.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_b.as_mut_ptr()), 1);
        mem::VirtualFree(va_a, 0, mem::MEM_RELEASE);
        mem::VirtualFree(va_b, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn concurrent_map_partial_free_and_read_preserve_data() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let threads: Vec<_> = (0..4usize)
            .map(|tid| {
                std::thread::spawn(move || {
                    let Some(mut pages) = sparse_pages(4) else {
                        return;
                    };
                    let va = mem::VirtualAlloc(std::ptr::null(), 4 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE);
                    assert!(!va.is_null());
                    for round in 0..8u32 {
                        let pat = ((tid as u32) << 16) | round;
                        assert!(write_physical_pages(&pages, 0, &pat.to_le_bytes()));
                        assert_eq!(MapTitlePhysicalPages(va, 4, 0, 4, pages.as_mut_ptr()), va);
                        assert_eq!(*(va as *const u32), pat);
                        let moved_pat = pat ^ 0xA5A5_5A5A;
                        *(va as *mut u32) = moved_pat;
                        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 4, 0, 4, pages.as_mut_ptr()) as usize, page_home(pages[0]).unwrap());
                        let mut got = [0u8; 4];
                        assert!(read_physical_pages(&pages, 0, &mut got));
                        assert_eq!(u32::from_le_bytes(got), moved_pat);
                    }
                    assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
                    let mut live_got = [0u8; 4];
                    assert!(read_physical_pages(&pages[2..], 0, &mut live_got));
                    assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr().add(2)), 1);
                    mem::VirtualFree(va, 0, mem::MEM_RELEASE);
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
    }
}

#[test]
fn scatter_null_va_waits_for_pending_decommit_of_foreign_occupant_home() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let Some(mut pages_p) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let Some(mut pages_q) = sparse_pages(1) else {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_p.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let home_p = page_home(pages_p[0]).unwrap();
        let home_q = page_home(pages_q[0]).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages_q.as_mut_ptr()) as usize, home_q);
        *(home_q as *mut u32) = 0x5151_A1A1;

        let entered = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let entered_hook = std::sync::Arc::clone(&entered);
        let release_hook = std::sync::Arc::clone(&release);
        let q = pages_q[0];
        let p = pages_p[0];

        // t1 moves q onto p's home (H_p), queuing q's own home (H_q) for OS decommit outside AWAY.
        let t1 = std::thread::spawn(move || {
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
            let addrs = [home_p as *mut c_void];
            let mut ids = [q as u64];
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, ids.as_mut_ptr()), 1);
        });

        {
            let (m, cv) = &*entered;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }

        // t2 maps p to NULL (at home H_p), evicting foreign q back to H_q: must wait until
        // t1 finishes decommitting H_q before home_again commits/copies q back to H_q.
        let t2_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t2_done_w = std::sync::Arc::clone(&t2_done);
        let t2 = std::thread::spawn(move || {
            let addrs = [std::ptr::null_mut()];
            let mut ids = [p as u64];
            assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, ids.as_mut_ptr()), 1);
            t2_done_w.store(true, Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !t2_done.load(Ordering::Acquire),
            "NULL-VA scatter mapping onto home H_p holding foreign q MUST block until H_q's pending decommit completes"
        );

        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        t1.join().unwrap();
        t2.join().unwrap();
        assert!(t2_done.load(Ordering::Acquire));

        let mut buf = [0u8; 4];
        assert!(read_physical_pages(&[q], 0, &mut buf));
        assert_eq!(
            u32::from_le_bytes(buf),
            0x5151_A1A1,
            "q's sentinel bytes must survive eviction back to H_q after delayed decommit"
        );

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_p.as_mut_ptr()), 1);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_q.as_mut_ptr()), 1);
    }
}

#[test]
fn decommit_over_away_occupant_waits_for_pending_decommit_of_occupant_home() {
    const RESERVE_PLACEHOLDER: u32 = 0x40000;
    const REPLACE_PLACEHOLDER: u32 = 0x4000;
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let Some(mut pages_q) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let home_q = page_home(pages_q[0]).unwrap();
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages_q.as_mut_ptr()) as usize, home_q);
        *(home_q as *mut u32) = 0x2468_1357;

        let ph = super::super::VirtualAlloc(
            std::ptr::null(),
            PHYS_PAGE,
            mem::MEM_RESERVE | RESERVE_PLACEHOLDER,
            mem::PAGE_NOACCESS,
        );
        if ph.is_null() {
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_q.as_mut_ptr()), 1);
            return crate::gpu::recomp::runner::skip_test("placeholder reservation unavailable");
        }
        assert_eq!(
            super::super::VirtualAlloc(ph, PHYS_PAGE, mem::MEM_RESERVE | REPLACE_PLACEHOLDER, mem::PAGE_READWRITE),
            ph
        );

        let entered = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let entered_hook = std::sync::Arc::clone(&entered);
        let release_hook = std::sync::Arc::clone(&release);
        let ph_raw = ph as usize;
        let q = pages_q[0];

        let t1 = std::thread::spawn(move || {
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
            let mut pq = q;
            assert_eq!(MapTitlePhysicalPages(ph_raw as *mut c_void, 1, 0, 4, &mut pq) as usize, ph_raw);
        });

        {
            let (m, cv) = &*entered;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }

        // VirtualFree(MEM_DECOMMIT) on `ph` runs `placeholders::free` -> `prepare_away_decommit_locked`,
        // calling `page_placed(q, home_q, true, false)` and `forget_dropped_physical_homes`: must wait
        // until `home_q`'s pending decommit finishes.
        let decommit_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let decommit_done_w = std::sync::Arc::clone(&decommit_done);
        let t2 = std::thread::spawn(move || {
            assert_ne!(super::super::VirtualFree(ph_raw as *mut c_void, PHYS_PAGE, mem::MEM_DECOMMIT), 0);
            decommit_done_w.store(true, Ordering::Release);
        });

        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !decommit_done.load(Ordering::Acquire),
            "MEM_DECOMMIT over replaced placeholder holding q must wait until q's home decommit completes"
        );

        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        t1.join().unwrap();
        t2.join().unwrap();
        assert!(decommit_done.load(Ordering::Acquire));

        assert_ne!(super::super::VirtualFree(ph, 0, mem::MEM_RELEASE), 0);
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_q.as_mut_ptr()), 1);
    }
}

#[test]
fn batched_query_committed_pages_matches_per_page_queries() {
    unsafe {
        const N: usize = 8;
        let base = mem::VirtualAlloc(std::ptr::null(), N * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(base != 0);
        for idx in [1usize, 3, 6] {
            let at = (base + idx * PHYS_PAGE) as *const c_void;
            assert!(!mem::VirtualAlloc(at, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
            *(at as *mut u32) = 0x100 + idx as u32;
        }
        let addrs: Vec<usize> = vec![
            base,
            base + 1 * PHYS_PAGE,
            0,
            base + 2 * PHYS_PAGE,
            base + 3 * PHYS_PAGE,
            base + 6 * PHYS_PAGE,
            base + 7 * PHYS_PAGE,
            base + 3 * PHYS_PAGE,
        ];
        let batched = query_committed_pages(&addrs);
        let expected: Vec<bool> = addrs
            .iter()
            .map(|&a| a != 0 && committed_page(a))
            .collect();
        assert_eq!(batched, expected);
        assert_eq!(batched, vec![false, true, false, false, true, true, false, true]);
        mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn scatter_batched_decommits_and_reused_addrs_preserve_bytes_and_order() {
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let Some(pages) = sparse_pages(3) else {
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);
        let (h0, h1, h2) = (page_home(p0).unwrap(), page_home(p1).unwrap(), page_home(p2).unwrap());
        let r = mem::VirtualAlloc(std::ptr::null(), 3 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert!(r != 0);
        let a0 = r as *mut c_void;
        let a1 = (r + PHYS_PAGE) as *mut c_void;
        let a2 = (r + 2 * PHYS_PAGE) as *mut c_void;

        // Place all 3 pages into r[0..3], write sentinels, then also map foreign p1 at h0!
        let mut init_ids = [p0 as u64, p1 as u64, p2 as u64];
        assert_eq!(XMemMapPhysicalPagesScatter([a0, a1, a2].as_ptr(), 3, init_ids.as_mut_ptr()), 1);
        *(a0 as *mut u32) = 0xAAAA_0001;
        *(a1 as *mut u32) = 0xBBBB_0002;
        *(a2 as *mut u32) = 0xCCCC_0003;

        // Mixed scatter in one call:
        // - step 0: unmap a0 (cleanly deferred candidate -> copies p0 back to h0)
        // - step 1: unmap a1 (copies p1 back to h1)
        // - step 2: map a2 = p0 (overlaps h0 indirectly AND reuses a2 immediately!)
        // - step 3: unmap a2 = 0 (duplicate addr in same scatter: MUST NOT defer step 2 or leave stale!)
        let mut mixed_ids = [0u64, 0u64, p0 as u64, 0u64];
        let mixed_addrs = [a0, a1, a2, a2];
        assert_eq!(XMemMapPhysicalPagesScatter(mixed_addrs.as_ptr(), 4, mixed_ids.as_mut_ptr()), 1);
        for addr in [a0 as usize, a1 as usize, a2 as usize] {
            assert!(!crate::gpu::shader::readable(addr, 4), "unmapped scatter slot {addr:#x} remained readable");
        }
        // Remap back home and verify all 3 sentinels survived.
        assert_eq!(MapTitlePhysicalPages(std::ptr::null_mut(), 3, 0, 4, pages.as_ptr() as *mut usize) as usize, h0);
        assert_eq!(*(h0 as *const u32), 0xAAAA_0001);
        assert_eq!(*(h1 as *const u32), 0xBBBB_0002);
        assert_eq!(*(h2 as *const u32), 0xCCCC_0003);

        let mut free = pages;
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 3, free.as_mut_ptr()), 1);
        mem::VirtualFree(r as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn pending_decommits_guard_registers_home_ranges_and_blocks_concurrent_free_and_map() {
    let mut d = DeferredDecommits::default();
    d.push_sparse(0x10_0000, PHYS_PAGE, Some(0x80_0000));
    d.push_sparse(0x12_0000, PHYS_PAGE, None);
    d.push_sparse(0x14_0000, PHYS_PAGE, Some(0));
    let mut ranges = Vec::new();
    d.extend_pending_ranges(&mut ranges);
    page_map::coalesce_sorted_ranges(&mut ranges);
    assert_eq!(
        ranges,
        vec![
            (0x10_0000, 0x11_0000),
            (0x12_0000, 0x13_0000),
            (0x14_0000, 0x15_0000),
            (0x80_0000, 0x81_0000),
        ],
        "DeferredDecommits must include non-zero home ranges in PendingDecommitGuard"
    );

    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        let Some(mut pages_free) = sparse_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let Some(mut pages_map) = sparse_pages(1) else {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_free.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no lazy sparse homes");
        };
        let Some((va1, _)) = u.sparse_alloc(PHYS_PAGE, PHYS_PAGE) else {
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_free.as_mut_ptr());
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_map.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse VA");
        };
        let Some((va2, _)) = u.sparse_alloc(PHYS_PAGE, PHYS_PAGE) else {
            u.sparse_release(va1);
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_free.as_mut_ptr());
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_map.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse VA");
        };
        let Some((va_remap, _)) = u.sparse_alloc(PHYS_PAGE, PHYS_PAGE) else {
            u.sparse_release(va1);
            u.sparse_release(va2);
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_free.as_mut_ptr());
            FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_map.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no sparse VA");
        };

        // 1. Unmap sparse va1 (untouched lazy -> give_back_runs is empty; home enters defer.sparse).
        //    FreeTitlePhysicalPages on page_free touches only its home and MUST block until decommit finishes.
        assert_eq!(MapTitlePhysicalPages(va1 as *mut c_void, 1, 0, 4, pages_free.as_mut_ptr()) as usize, va1);
        let entered = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let entered_h = std::sync::Arc::clone(&entered);
        let release_h = std::sync::Arc::clone(&release);
        let t_unmap = std::thread::spawn(move || {
            AFTER_AWAY_DECOMMIT_DROP.set(Some(Box::new(move || {
                {
                    let (m, cv) = &*entered_h;
                    *m.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (m, cv) = &*release_h;
                let mut g = m.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            })));
            assert_eq!(MapTitlePhysicalPages(va1 as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, va1);
        });
        {
            let (m, cv) = &*entered;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }
        let free_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let free_done_w = std::sync::Arc::clone(&free_done);
        let p_free = pages_free[0];
        let t_free = std::thread::spawn(move || {
            let mut p = p_free;
            assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut p), 1);
            free_done_w.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !free_done.load(Ordering::Acquire),
            "FreeTitlePhysicalPages must wait on pending-decommit physical home range"
        );
        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        t_unmap.join().unwrap();
        t_free.join().unwrap();
        assert!(free_done.load(Ordering::Acquire));

        // 2. Unmap sparse va2 while MapTitlePhysicalPages maps page_map to disjoint va_remap:
        //    the map ONLY touches va_remap and home(page_map), so it MUST also block until decommit finishes.
        assert_eq!(MapTitlePhysicalPages(va2 as *mut c_void, 1, 0, 4, pages_map.as_mut_ptr()) as usize, va2);
        let entered2 = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let release2 = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let entered2_h = std::sync::Arc::clone(&entered2);
        let release2_h = std::sync::Arc::clone(&release2);
        let t_unmap2 = std::thread::spawn(move || {
            AFTER_AWAY_DECOMMIT_DROP.set(Some(Box::new(move || {
                {
                    let (m, cv) = &*entered2_h;
                    *m.lock().unwrap() = true;
                    cv.notify_all();
                }
                let (m, cv) = &*release2_h;
                let mut g = m.lock().unwrap();
                while !*g {
                    g = cv.wait(g).unwrap();
                }
            })));
            assert_eq!(MapTitlePhysicalPages(va2 as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, va2);
        });
        {
            let (m, cv) = &*entered2;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
        }
        let map_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let map_done_w = std::sync::Arc::clone(&map_done);
        let p_map = pages_map[0];
        let t_map = std::thread::spawn(move || {
            let mut p = p_map;
            assert_eq!(MapTitlePhysicalPages(va_remap as *mut c_void, 1, 0, 4, &mut p) as usize, va_remap);
            map_done_w.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(40));
        assert!(
            !map_done.load(Ordering::Acquire),
            "MapTitlePhysicalPages must wait on pending-decommit physical home range"
        );
        {
            let (m, cv) = &*release2;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        t_unmap2.join().unwrap();
        t_map.join().unwrap();
        assert!(map_done.load(Ordering::Acquire));

        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages_map.as_mut_ptr()), 1);
        u.sparse_release(va1);
        u.sparse_release(va2);
        u.sparse_release(va_remap);
    }
}

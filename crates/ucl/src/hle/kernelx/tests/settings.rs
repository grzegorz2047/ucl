use super::*;

/// At a crash: the history of the page last placed at an address (wherever its events
/// were), and what the address holds now.
#[test]
fn a_crash_report_names_the_page_last_placed_at_the_address_and_its_bytes() {
    // (addresses no other test notes; the log is shared by the whole process)
    let (old, home, at, other) = (0x7e10_0000_0000usize, 0x7e20_0000_0000usize, 0x7e30_0000_0000usize, 0x7e40_0000_0000usize);
    let (p, q) = (0x7e5a, 0x7e5b);
    page_log::reserve();
    page_log::note("page mapped (never used: zeros on first touch)", old, 0, p);
    // (the handler does not wait for the log either: while another test notes something its event is dropped)
    let noted = (0..500).any(|_| {
        page_log::note_from_handler("first touch by a write (committed zeros)", old + 0x40, 0, 0) || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            false
        }
    });
    assert!(noted, "the first touch is noted once nobody else holds the log");
    page_log::note("page unmapped (copied home)", old, 0, p);
    page_log::note("page mapped at its home", home, 0, p);
    page_log::note("page mapped elsewhere, was never used here", other, at, p);
    page_log::note("page mapped (never used: zeros on first touch)", other, 0, q);
    page_log::note("DirectStorage write", at - 0x100, 0, 0x200); // bytes, over the page's start
    page_log::note("DirectStorage write", 0x7e70_0000_0000, 0, p); // bytes that happen to equal the page number
    // (a crash report does not wait for the log: while another test notes something it says nothing)
    let history = |a: usize| {
        (0..500).find_map(|_| Some(page_log::page_history(a)).filter(|h| !h.is_empty()).or_else(|| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            None
        }))
    };
    let h = history(at + 0x40).expect("the page's history");
    assert!(h.starts_with(&format!("page {p:#x}: ")), "the page placed at the address last (moved there): {h}");
    for e in ["page mapped elsewhere", "page mapped at its home", "page unmapped (copied home)", "page mapped (never used", "first touch by a write", "DirectStorage write at 0x7e2fffffff00"] {
        assert!(h.contains(e), "{e} in {h}");
    }
    assert!(!h.contains("0x7e7000000000"), "a DirectStorage count of bytes is not a page number: {h}");
    assert!(history(other).is_some_and(|h| h.starts_with(&format!("page {q:#x}: "))), "the page placed there after the other one left");
    assert_eq!(page_log::page_history(0x7e60_0000_0000), "", "nothing was ever placed there");

    unsafe {
        // (here too: what the GPU saw is kept by address, and an address the system picks can be one
        // another test had a page at)
        let a = mem::VirtualAlloc(0x7e50_0000_0000usize as *const c_void, PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_eq!(a, 0x7e50_0000_0000);
        assert_eq!(page_log::page_bytes(a + 0x100), "not committed");
        assert!(!mem::VirtualAlloc(a as *const c_void, 0x1000, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        std::ptr::write_volatile((a + 0x100) as *mut u32, 0x0101_0101);
        assert_eq!(page_log::page_bytes(a + 0x100), "4 of 4096 readable bytes not zero (4 of the 256 around the address)");
        assert_eq!(page_log::page_bytes(a + 0xF00), "4 of 4096 readable bytes not zero (0 of the 256 around the address)");
        assert_eq!(page_log::gpu_landed_at(a), "no GPU results ever copied into its page");
        assert_eq!(page_log::page_views_at(a), "the GPU never saw its page itself");
        page_log::page_view(a, a + 0x7000_0000, page_log::ViewStep::Made);
        page_log::page_view(a, a, page_log::ViewStep::Leaving);
        page_log::page_view(a, a + 0x7000_0000, page_log::ViewStep::Made);
        let told = page_log::page_views_at(a + 0x100);
        assert!(told.starts_with("the GPU saw its page itself: 2 views, last made ") && told.contains(&format!(" ms ago at {:#x}, last leaving ", a + 0x7000_0000)) && told.ends_with(", last dropped never"), "{told}");
        assert_eq!(page_log::seen_at(a + 0x100), Some(a + 0x7000_0100));
        page_log::gpu_landed(a + 0x20, a + 0x20);
        page_log::gpu_landed(a, a);
        assert!(matches!(page_log::gpu_landed_in(a + 0x100, 0x10), Some((1, 2, _))), "the page it begins in counts");
        assert_eq!(page_log::gpu_landed_in(a + PHYS_PAGE, PHYS_PAGE), Some((0, 0, 0)));
        assert_eq!(page_log::parse_peek("0x1234000:3, 10, zz:2,20:900"), [(0x123_4000, 3), (0x10, 1), (0x20, 64)]);
        assert!(page_log::gpu_landed_at(a + 0x100).starts_with("GPU results copied into its page 2 times, last "));
        let words: Vec<String> = page_log::words_around(a + 0x100).split(' ').map(String::from).collect();
        assert_eq!(words.len(), 32);
        assert_eq!((words[7].as_str(), words[8].as_str(), words[9].as_str()), ("0", "[1010101]", "0"));
        assert_eq!(page_log::words_around(a + 0xFF8), "", "past the memory that is there");
        assert!(page_log::words_around(a).starts_with("[0] 0 "), "nothing before it: from its start");
        let mut lines = Vec::new();
        page_log::dump_page(a + 0x800, |at, words| lines.push((at, words)));
        assert_eq!(lines.len(), 1, "only the line that is not all zeros: {lines:?}");
        assert_eq!(lines[0].0, a + 0x100);
        assert!(lines[0].1.starts_with("1010101 0 "));
        mem::VirtualFree(a as *mut c_void, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn an_address_with_a_foreign_high_half_is_recognised() {
    let f = page_log::with_a_known_high_half;
    assert_eq!(f(0xcc45_de79_0980, &[0x2300_0000_00, 0x11_de75_0000]), Some(0x11_de79_0980));
    assert_eq!(f(0x11_de79_0980, &[0x11_de75_0000]), None, "a right address");
    assert_eq!(f(0xcc45_de79_0980, &[0x11_0000_0000]), None, "not near the block");
    assert_eq!(f(0x1000, &[0x11_0000_0000]), None, "a small number");
}

/// `UCL_COHERENT_HEAPS=sparse[:min_mb[:max_total_mb]]`: which heaps go to the sparse windows
#[test]
fn sparse_heaps_setting() {
    assert_eq!(parse_sparse_heaps("sparse"), Some(0), "every heap");
    assert_eq!(parse_sparse_heaps("sparse:1024"), Some(1024 << 20));
    assert_eq!(parse_sparse_heaps(" sparse: 512 "), Some(512 << 20));
    assert_eq!(
        parse_sparse_heaps_policy("sparse:16:1024"),
        Some(SparseCoherentPolicy { min_bytes: 16 << 20, max_total_bytes: Some(1024 << 20) })
    );
    assert_eq!(
        parse_sparse_heaps_policy(" sparse: 0 : 768 "),
        Some(SparseCoherentPolicy { min_bytes: 0, max_total_bytes: Some(768 << 20) })
    );
    assert_eq!(parse_sparse_heaps("0"), None, "heaps off the coherent window altogether: not this");
    assert_eq!(parse_sparse_heaps("1"), None);
    assert_eq!(parse_sparse_heaps("sparse:"), None);
    assert_eq!(parse_sparse_heaps("sparse:16:"), None);
    assert_eq!(parse_sparse_heaps("sparse::1024"), None);
    assert_eq!(parse_sparse_heaps("sparse:16:1024:2"), None);
    assert_eq!(parse_sparse_heaps("sparse:big"), None);
    assert_eq!(parse_sparse_heaps("sparsex"), None);
    assert_eq!(parse_sparse_heaps(&format!("sparse:{}", usize::MAX)), None, "no overflow");
    assert_eq!(parse_sparse_heaps_policy(&format!("sparse:16:{}", usize::MAX)), None, "no overflow on cap");
}

/// The setting the coherent window's size is kept for: what goes there
/// differs between them, and the same heaps' setting is one name however it is written.
#[test]
fn coherent_heaps_routes() {
    assert_eq!(heaps_route(None), crate::gpu::uma::ALL_HEAPS);
    assert_eq!(heaps_route(Some("1")), crate::gpu::uma::ALL_HEAPS, "not a setting: every heap, as VirtualAlloc reads it");
    assert_eq!(heaps_route(Some("0")), "off");
    assert_eq!(heaps_route(Some("sparse")), "sparse");
    assert_eq!(heaps_route(Some("sparse:0")), "sparse", "the same heaps as `sparse`");
    assert_eq!(heaps_route(Some(" sparse: 16 ")), "sparse:16");
    assert_eq!(heaps_route(Some(" sparse: 16 : 1024 ")), "sparse:16:1024");
    assert_eq!(heaps_route(Some("sparse:0:512")), "sparse:0:512");
}

/// Guard tracker for `UCL_COHERENT_HEAPS=sparse:min_mb:max_total_mb`: enforces cumulative live
/// byte caps, rejects new sparse routing while VRAM/RAM pressure is active, rolls back failed
/// allocations cleanly, and refunds budget on `VirtualFree`.
#[test]
fn sparse_coherent_tracker_enforces_cap_pressure_and_release() {
    let policy = parse_sparse_heaps_policy("sparse:16:64").unwrap();
    let mut tracker = SparseCoherentTracker::new();

    // First 32 MiB allocation succeeds.
    assert_eq!(tracker.try_reserve(32 << 20, policy, false), Ok(32 << 20));
    assert_eq!(tracker.confirm(0x1_0000_0000, 32 << 20, 32 << 20), 32 << 20);

    // Failed downstream allocation cancels reservation without leaking live_bytes.
    assert_eq!(tracker.try_reserve(32 << 20, policy, false), Ok(64 << 20));
    tracker.cancel(32 << 20);
    assert_eq!(tracker.stats().live_bytes, 32 << 20);

    // Pressure blocks sparse routing even when cap has room.
    assert_eq!(tracker.try_reserve(16 << 20, policy, true), Err(SparseRouteSkip::Pressure));
    assert_eq!(tracker.stats().pressure_skipped_heaps, 1);

    // A 48 MiB heap would exceed the 64 MiB cap (32 + 48 > 64) and falls back cleanly.
    assert_eq!(tracker.try_reserve(48 << 20, policy, false), Err(SparseRouteSkip::BudgetCap));
    assert_eq!(tracker.stats().capped_heaps, 1);

    // A 32 MiB heap fits right up to the 64 MiB cap.
    assert_eq!(tracker.try_reserve(32 << 20, policy, false), Ok(64 << 20));
    assert_eq!(tracker.confirm(0x2_0000_0000, 32 << 20, 32 << 20), 64 << 20);

    // Releasing the first heap refunds 32 MiB so another 32 MiB heap can be routed.
    assert_eq!(tracker.forget(0x1_0000_0000), Some(32 << 20));
    assert_eq!(tracker.try_reserve(32 << 20, policy, false), Ok(64 << 20));
    assert_eq!(tracker.confirm(0x3_0000_0000, 32 << 20, 32 << 20), 64 << 20);
    assert_eq!(tracker.stats().routed_heaps, 3);
}

/// Caller-level test over a real `Mutex<SparseCoherentTracker>` proving:
/// 1. `try_reserve -> confirm / cancel / stats` drops its mutex guard before matching (zero self-deadlock).
/// 2. Window-0 spill (`addr < 0x1_0000_0000` or `is_window0(addr)`) releases the VA, cancels budget,
///    and declines cleanly for coherent UMA fallback.
/// 3. Concurrent VA reuse during `VirtualFree(MEM_RELEASE)` (`take_alloc` -> `sparse_release` ->
///    concurrent `confirm` on the same VA -> `release_budget`) has zero ABA corruption.
#[test]
fn sparse_coherent_mutex_flow_avoids_deadlock_window0_spill_and_aba() {
    let policy = parse_sparse_heaps_policy("sparse:16:64").unwrap();
    let tracker = std::sync::Mutex::new(SparseCoherentTracker::new());
    let mut released = Vec::new();
    let va_a = 0x2_0000_0000usize;

    unsafe {
        // 1. Successful allocation + confirmation through the real mutex helper (must not deadlock).
        let out = try_alloc_sparse_coherent_with(
            &tracker,
            32 << 20,
            64 << 10,
            policy,
            false,
            |q| q < 0x1_0000_0000,
            |r, _| Some((va_a, r)),
            |_| panic!("valid allocation must not be released"),
        );
        assert_eq!(
            out,
            SparseCoherentOutcome::Allocated {
                addr: va_a,
                actual: 32 << 20,
                live_bytes: 32 << 20,
            }
        );

        // 2. Allocator returns None -> cancel branch runs without deadlocking or leaking live_bytes.
        let out_none = try_alloc_sparse_coherent_with(
            &tracker,
            16 << 20,
            64 << 10,
            policy,
            false,
            |_| false,
            |_, _| None,
            |_| {},
        );
        assert_eq!(out_none, SparseCoherentOutcome::Declined);
        assert_eq!(tracker.lock().unwrap().stats().live_bytes, 32 << 20);

        // 3. Window-0 spill (`va < 0x1_0000_0000`) immediately releases and cancels budget.
        let low_va = 0x1000_0000usize;
        let out_w0 = try_alloc_sparse_coherent_with(
            &tracker,
            16 << 20,
            64 << 10,
            policy,
            false,
            |q| q < 0x1_0000_0000,
            |r, _| Some((low_va, r)),
            |q| released.push(q),
        );
        assert_eq!(out_w0, SparseCoherentOutcome::Declined);
        assert_eq!(released, vec![low_va]);
        assert_eq!(tracker.lock().unwrap().stats().live_bytes, 32 << 20);

        // 4. Err(Pressure) / Err(BudgetCap) stats reads run without deadlocking.
        assert_eq!(
            try_alloc_sparse_coherent_with(
                &tracker,
                16 << 20,
                64 << 10,
                policy,
                true,
                |_| false,
                |_, _| panic!("pressure must skip allocator"),
                |_| {},
            ),
            SparseCoherentOutcome::Declined
        );
        assert_eq!(
            try_alloc_sparse_coherent_with(
                &tracker,
                48 << 20,
                64 << 10,
                policy,
                false,
                |_| false,
                |_, _| panic!("cap overflow must skip allocator"),
                |_| {},
            ),
            SparseCoherentOutcome::Declined
        );
        let stats = tracker.lock().unwrap().stats();
        assert_eq!((stats.pressure_skipped_heaps, stats.capped_heaps, stats.live_bytes), (1, 1, 32 << 20));

        // 5. ABA race simulation: while Thread 1 frees `va_a`, right inside `release_va(va_a)`
        //    Thread 2 reallocates the exact same `va_a` (24 MiB) before `release_budget(32 MiB)` runs.
        //    Result MUST keep Thread 2's live entry at `va_a` with exact `live_bytes == 24 MiB`.
        let freed = free_sparse_coherent_with(&tracker, va_a, |freed_addr| {
            let reuse = try_alloc_sparse_coherent_with(
                &tracker,
                24 << 20,
                64 << 10,
                policy,
                false,
                |q| q < 0x1_0000_0000,
                |r, _| Some((freed_addr, r)),
                |_| {},
            );
            assert_eq!(
                reuse,
                SparseCoherentOutcome::Allocated {
                    addr: va_a,
                    actual: 24 << 20,
                    live_bytes: 56 << 20,
                },
                "old freed budget remains reserved until release_va completes"
            );
        });
        assert_eq!(freed, Some(32 << 20));
        assert_eq!(tracker.lock().unwrap().stats().live_bytes, 24 << 20);
        // Reused `va_a` MUST still be tracked in `allocs` and return its 24 MiB when later freed.
        assert_eq!(tracker.lock().unwrap().take_alloc(va_a), Some(24 << 20));
    }
}

/// Neighbouring sparse pages a mapping call maps are committed as one run; a gap starts
/// another, and `holds` names the pages still waiting (they are flushed before a decommit).
#[test]
fn sparse_pages_are_committed_once_per_run() {
    static CALLS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    unsafe fn note(a: usize, n: usize) {
        CALLS.lock().unwrap().push((a, n));
    }
    let a = 0x10_0000_0000usize;
    let mut run = SparseRun::new(note);
    unsafe {
        for i in 0..3 {
            run.add(a + i * PHYS_PAGE);
        }
        assert!(CALLS.lock().unwrap().is_empty(), "nothing committed while the run grows");
        assert!(run.holds(a + PHYS_PAGE) && !run.holds(a + 3 * PHYS_PAGE));
        // a page past a gap: the run before it goes first
        run.add(a + 5 * PHYS_PAGE);
        run.flush();
        run.flush();
    }
    assert_eq!(*CALLS.lock().unwrap(), vec![(a, 3 * PHYS_PAGE), (a + 5 * PHYS_PAGE, PHYS_PAGE)], "one call per run, none for an empty run");
    assert!(!run.holds(a));
}

#[test]
fn late_small_stores_are_kept_by_address() {
    use super::super::page_log::{SmallWrite, SmallWrites};
    let w = |value, ms| SmallWrite { asked: 0x9000, value, bytes: 4, count: 0, ms, who: "a test" };
    let mut s = SmallWrites::default();
    assert_eq!(s.text(5), "0 addresses, 0 stores left out\n");
    s.note(0x2004, w(7, 1));
    s.note(0x1000, w(1, 2));
    s.note(0x2004, w(0x492d5, 30));
    assert_eq!(
        s.text(50),
        "2 addresses, 0 stores left out\n\
         0x1000 asked 0x9000 value 0x1 bytes 4 count 1 48 ms ago a test\n\
         0x2004 asked 0x9000 value 0x492d5 bytes 4 count 2 20 ms ago a test\n"
    );
    // full: known addresses go on, others are only counted
    for k in 0..200_000 {
        s.note(0x10_0000 + 4 * k, w(0, 60));
    }
    s.note(0x1000, w(9, 70));
    let text = s.text(70);
    assert!(text.starts_with("200000 addresses, 2 stores left out\n0x1000 asked 0x9000 value 0x9 bytes 4 count 2 0 ms ago"));
}

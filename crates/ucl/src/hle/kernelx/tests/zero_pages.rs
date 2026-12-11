use super::*;

#[test]
fn safe_page_zero_status_detects_nonzero_and_handles_inaccessible_pages() {
    let proc_ = unsafe { thr::GetCurrentProcess() };
    let mut scratch = vec![0u8; PHYS_PAGE];
    let mut page = vec![0u8; PHYS_PAGE];
    assert_eq!(unsafe { safe_page_zero_status(proc_, page.as_ptr() as usize, page.len(), &mut scratch) }, Some(true));
    for &pos in &[0usize, 7, 63, 64, 4095, 12345, PHYS_PAGE / 2 + 13, PHYS_PAGE - 9, PHYS_PAGE - 1] {
        page[pos] = 0x5A;
        assert_eq!(
            unsafe { safe_page_zero_status(proc_, page.as_ptr() as usize, page.len(), &mut scratch) },
            Some(false),
            "missed non-zero byte at {pos}"
        );
        page[pos] = 0;
    }
    assert_eq!(unsafe { safe_page_zero_status(proc_, page.as_ptr() as usize, 0, &mut scratch) }, None);

    // Uncommitted / PAGE_NOACCESS / freed pages return None cleanly without faulting.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), 2 * PHYS_PAGE, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert_eq!(safe_page_zero_status(proc_, base, PHYS_PAGE, &mut scratch), None);

        let c = mem::VirtualAlloc(base as *const c_void, PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_NOACCESS);
        assert!(!c.is_null());
        assert_eq!(safe_page_zero_status(proc_, base, PHYS_PAGE, &mut scratch), None);

        assert_ne!(mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE), 0);
        assert_eq!(safe_page_zero_status(proc_, base, PHYS_PAGE, &mut scratch), None);
    }
}

#[test]
fn merge_and_subtract_ranges_coalesce_overlaps() {
    assert_eq!(
        merge_ranges(&[(0x5000, 0x2000), (0x1000, 0x2000), (0x2000, 0x2000), (0x4000, 0x1000), (0x3000, 0)]),
        vec![(0x1000, 0x6000)]
    );
    let base = [(0x1000, 0x5000), (0x4000, 0x6000)]; // overlapping -> [0x1000, 0xA000)
    let sub = [(0x6000, 0x2000), (0x2000, 0x1000), (0x2800, 0x1800)]; // [0x2000,0x4000) and [0x6000,0x8000)
    assert_eq!(subtract_ranges(&base, &sub), vec![(0x1000, 0x1000), (0x4000, 0x2000), (0x8000, 0x2000)]);
    assert_eq!(subtract_ranges(&[(0x1000, 0x2000)], &[(0x0, 0x5000)]), Vec::<(usize, usize)>::new());
}

#[test]
fn scan_ranges_skips_uncommitted_guard_and_noaccess_and_deduplicates_overlaps() {
    unsafe {
        // Reserve 6 x 64 KiB:
        //   page 0: committed RW, zero
        //   page 1: committed RW, non-zero
        //   page 2: committed PAGE_NOACCESS (counted as unreadable, never read)
        //   page 3: committed PAGE_READWRITE | PAGE_GUARD (counted as unreadable, guard preserved)
        //   pages 4..6: MEM_RESERVE (never touched/committed)
        let total = 6 * PHYS_PAGE;
        let base = mem::VirtualAlloc(std::ptr::null(), total, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let c = mem::VirtualAlloc(base as *const c_void, 4 * PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
        assert!(!c.is_null());
        *((base + PHYS_PAGE + 123) as *mut u8) = 0x42;
        let mut old = 0u32;
        assert_ne!(mem::VirtualProtect((base + 2 * PHYS_PAGE) as *const c_void, PHYS_PAGE, mem::PAGE_NOACCESS, &mut old), 0);
        assert_ne!(
            mem::VirtualProtect(
                (base + 3 * PHYS_PAGE) as *const c_void,
                PHYS_PAGE,
                mem::PAGE_READWRITE | mem::PAGE_GUARD,
                &mut old
            ),
            0
        );

        // Pass overlapping duplicate intervals to ensure nothing is counted twice.
        let got = scan_ranges(&[(base, total), (base, 3 * PHYS_PAGE), (base + PHYS_PAGE, 2 * PHYS_PAGE)]);
        assert_eq!(got.committed, (2 * PHYS_PAGE) as u64);
        assert_eq!(got.zero, PHYS_PAGE as u64);
        assert_eq!(got.unreadable, (2 * PHYS_PAGE) as u64);
        assert_eq!(got.total_committed(), (4 * PHYS_PAGE) as u64);

        // Verify guard page stayed guarded and reserved tail stayed uncommitted.
        let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(mem::VirtualQuery((base + 3 * PHYS_PAGE) as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)), 0);
        assert_ne!(mbi.Protect & mem::PAGE_GUARD, 0, "guard page must remain intact");
        assert_ne!(mem::VirtualQuery((base + 4 * PHYS_PAGE) as *const c_void, &mut mbi, std::mem::size_of_val(&mbi)), 0);
        assert_eq!(mbi.State, mem::MEM_RESERVE);

        assert_ne!(mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE), 0);
    }
    assert!(verify_zero_scan_read_process_memory().is_ok());
    let r = ZeroScanReport {
        elapsed_ms: 17,
        coherent_title: ScanTotals { committed: 2896 << 20, unreadable: 0, zero: 400 << 20, read_failed: 0 },
        coherent_title_noaccess: 128 << 20,
        coherent_ucl_free: ScanTotals { committed: 255 << 20, unreadable: 0, zero: 150 << 20, read_failed: 0 },
        sparse_cpu: ScanTotals { committed: 676 << 20, unreadable: 0, zero: 200 << 20, read_failed: 2 << 20 },
        gpu_fallback: ScanTotals { committed: 500 << 20, unreadable: 10 << 20, zero: 100 << 20, read_failed: 1 << 20 },
        gpu_fallback_reserved: 24000 << 20,
        cpu_plain: ScanTotals { committed: 2000 << 20, unreadable: 5 << 20, zero: 900 << 20, read_failed: 0 },
        cpu_plain_reserved: 4000 << 20,
        phys_plain_home: ScanTotals { committed: 100 << 20, unreadable: 0, zero: 40 << 20, read_failed: 0 },
        phys_alloc: 1500 << 20,
        phys_mapped_away: 1200 << 20,
        phys_lazy_uncommitted: 600 << 20,
        va_census: VaCensus {
            private_readable: 7000 << 20,
            private_unreadable: 50 << 20,
            mapped_readable: 200 << 20,
            mapped_unreadable: 0,
            image_readable: 300 << 20,
            image_unreadable: 0,
            other_readable: 0,
            other_unreadable: 0,
        },
        untracked_private: ScanTotals { committed: 1000 << 20, unreadable: 0, zero: 250 << 20, read_failed: 1 << 20 },
        ..Default::default()
    };
    assert_eq!(r.tracked_readable(), 6427 << 20);
    assert_eq!(r.tracked_unreadable(), 15 << 20);
    assert_eq!(r.tracked_committed(), 6442 << 20);
    assert_eq!(r.total_read_failed(), 4 << 20);
    assert_eq!(r.untracked_committed(), (7550 - 6442) << 20);
    assert_eq!(r.untracked_readable(), (7500 - 6427) << 20);
    let line = r.format_line(2);
    assert!(line.contains("memory zero-scan (#2, 17 ms):"), "{line}");
    assert!(line.contains("coherent_title 400/2896 MB zero (noaccess 128 MB)"), "{line}");
    assert!(line.contains("title_plain 900/2000 MB zero (res 4000 MB)"), "{line}");
    assert!(line.contains("phys_alloc 1500 MB, mapped_away 1200 MB, lazy_uncommitted 600 MB"), "{line}");
    assert!(line.contains("read_failed 4 MB;"), "{line}");
    assert!(
        line.contains("va-census: committed 7550 MB (readable 7500 MB, unreadable 50 MB; priv 7050 MB, mapped 200 MB, image 300 MB), tracked 6442 MB (readable 6427 MB), untracked 1108 MB (readable 1073 MB, priv_zero 250/1000 MB)"),
        "{line}"
    );
}

#[test]
fn intersect_ranges_and_coherent_zero_attribution_splits_rt_sampled_and_tail() {
    assert_eq!(
        intersect_ranges(&[(0x1000, 0x5000), (0x8000, 0x3000)], &[(0x2000, 0x2000), (0x5000, 0x4000)]),
        vec![(0x2000, 0x2000), (0x5000, 0x1000), (0x8000, 0x1000)]
    );
    let mb = 1usize << 20;
    let allocs = [
        (
            0x23_0000_0000,
            CoherentAllocMeta { size: 100 * mb, noaccess_only: false, from_xmem: false, flags_or_attrs: 0x2004 },
        ),
        (
            0x23_1000_0000,
            CoherentAllocMeta { size: 50 * mb, noaccess_only: false, from_xmem: true, flags_or_attrs: 0x0041_0004 },
        ),
    ];
    // First alloc has 80 MB zero (30 MB RT/DS/UAV, 10 MB sampled, 40 MB tail).
    // Second alloc has 40 MB zero (all tail).
    let zeros = [(0x23_0000_0000, 80 * mb), (0x23_1000_0000, 40 * mb)];
    let rt_ds_uav = [(0x23_0000_0000, 30 * mb)];
    // Deliberately overlap sampled with rt_ds_uav by 5 MB to verify no double-counting.
    let sampled = [(0x23_0000_0000 + 25 * mb, 15 * mb)];

    let (g_rt, g_sm, g_tail, top) = attribute_coherent_zeros(&allocs, &zeros, &rt_ds_uav, &sampled);
    assert_eq!(g_rt, (30 * mb) as u64);
    assert_eq!(g_sm, (10 * mb) as u64);
    assert_eq!(g_tail, (80 * mb) as u64);
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].base, 0x23_0000_0000);
    assert_eq!(top[0].zero_total, (80 * mb) as u64);
    assert_eq!(top[0].zero_rt_ds_uav, (30 * mb) as u64);
    assert_eq!(top[0].zero_sampled, (10 * mb) as u64);
    assert_eq!(top[0].zero_tail, (40 * mb) as u64);
    assert_eq!(top[1].base, 0x23_1000_0000);
    assert_eq!(top[1].zero_tail, (40 * mb) as u64);

    let report = ZeroScanReport {
        coherent_title: ScanTotals { committed: (150 * mb) as u64, unreadable: 0, zero: (120 * mb) as u64, read_failed: 0 },
        coherent_alloc_count: 2,
        coherent_zero_rt_ds_uav: g_rt,
        coherent_zero_sampled: g_sm,
        coherent_zero_tail: g_tail,
        coherent_top_allocs: top,
        coherent_use: window_use::ZeroUse { never_named: window_use::Size { bytes: (70 * mb) as u64, pieces: (64 * mb) as u64 }, ..Default::default() },
        coherent_top_use: vec![window_use::ZeroUse { no_write_named: window_use::Size { bytes: (9 * mb) as u64, pieces: 0 }, ..Default::default() }; 2],
        ..Default::default()
    };
    let lines = report.format_coherent_alloc_lines(1);
    assert_eq!(lines.len(), 6);
    assert!(lines[3].contains("coherent use: ") && lines[3].contains("never a buffer nor a GPU write 70 MB (64 in whole 2 MiB pieces)"), "{}", lines[3]);
    assert!(lines[4].contains("coherent use at 0x2300000000: ") && lines[4].contains("no GPU write named 9 MB (0 in whole 2 MiB pieces)"), "{}", lines[4]);
    assert!(lines[5].contains("coherent use at 0x2310000000: "), "{}", lines[5]);
    assert!(lines[0].contains("zero 120/150 MB [not-kept-rt/ds/uav 30 MB, sampled-tex 10 MB, tail/other 80 MB]"), "{}", lines[0]);
    assert!(lines[1].contains("coherent top #1: va=0x2300000000 size=100 MB zero=80 MB [rt/ds/uav=30 MB, sampled=10 MB, tail=40 MB] VA prot=0x2004"), "{}", lines[1]);
    assert!(lines[2].contains("coherent top #2: va=0x2310000000 size=50 MB zero=40 MB [rt/ds/uav=0 MB, sampled=0 MB, tail=40 MB] XMem attrs=0x410004"), "{}", lines[2]);
}

#[test]
fn sparse_cpu_zero_breakdown_classifies_0049_tile_states_and_overlaps() {
    use crate::hle::d3d12x::sparse::{
        TILE_FLAG_ALIASED, TILE_FLAG_CPU_WRITTEN, TILE_FLAG_GPU_WRITTEN, TILE_FLAG_LAZY,
        TILE_FLAG_MIRRORED, TILE_FLAG_PINNED,
    };
    let mb = 1u64 << 20;
    let mut b = SparseCpuZeroBreakdown { gpu_telem_enabled: true, ..Default::default() };
    b.record(Some(TILE_FLAG_CPU_WRITTEN | TILE_FLAG_PINNED), 2 * mb, false);
    b.record(Some(TILE_FLAG_GPU_WRITTEN | TILE_FLAG_PINNED), 3 * mb, true);
    b.record(Some(TILE_FLAG_PINNED), 4 * mb, true);
    b.record(Some(TILE_FLAG_ALIASED), 1 * mb, true);
    b.record(Some(0), 5 * mb, true);
    b.record(Some(TILE_FLAG_LAZY), 6 * mb, true);
    b.record(Some(TILE_FLAG_MIRRORED), 7 * mb, false);
    b.record(None, 8 * mb, true);

    assert_eq!(b.cpu_written.committed, 2 * mb);
    assert_eq!(b.cpu_written.zero, 0);
    assert_eq!(b.unsent_gpu_written.zero, 3 * mb);
    assert_eq!(b.unsent_pinned_only.zero, 4 * mb);
    assert_eq!(b.unsent_aliased_only.zero, 1 * mb);
    assert_eq!(b.unsent_untouched.zero, 5 * mb);
    assert_eq!(b.lazy.zero, 6 * mb);
    assert_eq!(b.mirrored.committed, 7 * mb);
    assert_eq!(b.unmapped.zero, 8 * mb);
    assert_eq!(b.unsent_gpu_any.zero, 3 * mb);
    assert_eq!(b.unsent_pinned_any.zero, 7 * mb);
    assert_eq!(b.unsent_aliased_any.zero, 1 * mb);

    let r = ZeroScanReport { sparse_by_tile: b, ..Default::default() };
    let line = r.format_sparse_tile_line(3);
    assert!(line.contains("gpu_telem=on"), "{line}");
    assert!(line.contains("cpu-written 0/2 MB, gpu-written 3/3 MB, pinned-only 4/4 MB, aliased-only 1/1 MB, untouched 5/5 MB, lazy 6/6 MB, mirrored 0/7 MB, unmapped 8/8 MB"), "{line}");
    assert!(line.contains("unsent-overlaps: gpu_any 3/3 MB, pinned_any 7/7 MB, aliased_any 1/1 MB"), "{line}");
}

#[test]
fn va_census_with_private_ranges_captures_untracked_private_zeros() {
    unsafe {
        let total = 4 * PHYS_PAGE;
        // Direct OS VirtualAlloc (untracked by kernelx::TITLE_REGIONS): 3 pages committed (2 zero, 1 non-zero).
        let base = mem::VirtualAlloc(std::ptr::null(), total, mem::MEM_RESERVE, mem::PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        assert!(!mem::VirtualAlloc(base as *const c_void, 3 * PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
        *((base + 2 * PHYS_PAGE + 99) as *mut u8) = 0xCC;

        let (census, priv_ranges) = virtual_query_va_census_range_with_private(base, base + total, true);
        assert_eq!(census.private_readable, (3 * PHYS_PAGE) as u64);
        let scanned = scan_ranges(&priv_ranges);
        assert_eq!(scanned.committed, (3 * PHYS_PAGE) as u64);
        assert_eq!(scanned.zero, (2 * PHYS_PAGE) as u64);

        assert_ne!(mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE), 0);
    }
}

#[test]
fn virtual_alloc_and_free_track_cpu_plain_regions_and_va_census_in_zero_scan() {
    unsafe {
        let snap = scan_zero_memory_snapshot(false);
        assert!(snap.va_census.total_committed() > 0);
        assert!(snap.va_census.image_total() > 0);

        let total = 4 * PHYS_PAGE;
        let p = VirtualAlloc(std::ptr::null(), total, mem::MEM_RESERVE, mem::PAGE_READWRITE);
        assert!(!p.is_null());
        let base = p as usize;
        {
            let g = TITLE_REGIONS.lock().unwrap();
            let r = g.get(&base).expect("plain reservation must be tracked");
            assert_eq!(r.size, total);
            assert_eq!(r.kind, TitleRegionKind::CpuPlain);
        }
        let reserved_only = virtual_query_va_census_range(base, base + total);
        assert_eq!(reserved_only.total_committed(), 0);

        let c = VirtualAlloc(p, 2 * PHYS_PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE);
        assert_eq!(c, p);
        *((base + 17) as *mut u8) = 1;

        // Scope the VA census and scan strictly to [base, base + total) so concurrent
        // test threads allocating/freeing unrelated process memory never make this flaky.
        let range_census = virtual_query_va_census_range(base, base + total);
        assert_eq!(range_census.private_readable, (2 * PHYS_PAGE) as u64);
        assert_eq!(range_census.private_unreadable, 0);
        assert_eq!(range_census.total_committed(), (2 * PHYS_PAGE) as u64);

        let scanned = scan_ranges(&[(base, total)]);
        assert_eq!(scanned.committed, (2 * PHYS_PAGE) as u64);
        assert_eq!(scanned.zero, PHYS_PAGE as u64);
        assert_eq!(scanned.unreadable, 0);
        assert_eq!(scanned.read_failed, 0);

        assert_eq!(VirtualFree(p, 0, mem::MEM_RELEASE), 1);
        assert!(!TITLE_REGIONS.lock().unwrap().contains_key(&base));
    }
}

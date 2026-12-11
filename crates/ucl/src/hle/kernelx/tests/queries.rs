use super::*;

#[test]
fn title_memory_status_reports_budget() {
    let mut s: TitleMemoryStatusT = unsafe { std::mem::zeroed() };
    s.dw_length = std::mem::size_of::<TitleMemoryStatusT>() as u32;
    assert_eq!(std::mem::size_of::<TitleMemoryStatusT>(), 80);

    // Guest memory allocation counts toward title_used and reduces avail.
    const ONE_MIB: usize = 1 << 20;
    let block = unsafe { XMemAllocDefault(ONE_MIB, 0) };
    assert!(!block.is_null());
    assert_eq!(unsafe { TitleMemoryStatus(&mut s) }, 1);
    assert_eq!(s.total, 13_824 * 1024 * 1024);
    assert!(s.title_used >= ONE_MIB as u64, "expected >= 1 MiB guest usage, got {}", s.title_used);
    assert_eq!(s.avail, s.total - s.title_used);
    assert_eq!(s.title_avail, s.avail);
    unsafe { XMemFreeDefault(block, 0) };

    // Kill switch restores legacy host PrivateUsage reporting (Wine leaves PrivateUsage 0).
    {
        let _legacy = GuestMemoryStatusGuard::disable();
        assert_eq!(unsafe { TitleMemoryStatus(&mut s) }, 1);
        assert!(process_private_bytes() > 0 && s.avail < s.total);
    }

    s.dw_length = 8;
    assert_eq!(unsafe { TitleMemoryStatus(&mut s) }, 0);
}

#[test]
fn guest_memory_status_policy_and_bucket_math() {
    assert!(parse_guest_memory_status_enabled(None));
    assert!(parse_guest_memory_status_enabled(Some("")));
    assert!(parse_guest_memory_status_enabled(Some("1")));
    assert!(parse_guest_memory_status_enabled(Some("true")));
    assert!(!parse_guest_memory_status_enabled(Some("0")));
    assert!(!parse_guest_memory_status_enabled(Some(" 0 ")));
    assert!(!parse_guest_memory_status_enabled(Some("false")));
    assert!(!parse_guest_memory_status_enabled(Some("FALSE")));
    assert!(!parse_guest_memory_status_enabled(Some("off")));
    assert!(!parse_guest_memory_status_enabled(Some("Off")));

    assert_eq!(combine_guest_used_bytes(10, 20, 30, 40), 100);
    assert_eq!(combine_guest_used_bytes(u64::MAX - 5, 10, 0, 0), u64::MAX);
    assert_eq!(combine_guest_used_bytes(0, 0, u64::MAX, 1), u64::MAX);
}

#[test]
fn guest_memory_status_excludes_host_allocs_and_tracks_guest_buckets() {
    const CHILD: &str = "UCL_TEST_GUEST_MEMORY_STATUS_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::queries::guest_memory_status_excludes_host_allocs_and_tracks_guest_buckets",
            CHILD,
            "guest memory status accounting leaked host bytes or miscounted guest buckets",
        );
        return;
    }

    let query_all = || -> (u64, u64, u64, u64) {
        let mut tms: TitleMemoryStatusT = unsafe { std::mem::zeroed() };
        tms.dw_length = std::mem::size_of::<TitleMemoryStatusT>() as u32;
        assert_eq!(unsafe { TitleMemoryStatus(&mut tms) }, 1);
        assert_eq!(tms.avail, tms.total - tms.title_used);
        assert_eq!(tms.title_avail, tms.avail);

        let mut jtms: TitleMemoryStatusT = unsafe { std::mem::zeroed() };
        jtms.dw_length = std::mem::size_of::<TitleMemoryStatusT>() as u32;
        assert_eq!(unsafe { JobTitleMemoryStatus(&mut jtms) }, 1);
        assert_eq!(jtms.total, tms.total);
        assert_eq!(jtms.avail, jtms.total - jtms.title_used);

        let mut wss = [0u64; 4];
        assert_eq!(
            unsafe { XMemGetWorkingSetStatistics(0x1000_0001, wss.as_mut_ptr() as *mut u8) },
            1
        );
        assert_eq!(wss[0], tms.total);
        (tms.total, tms.title_used, jtms.title_used, wss[1])
    };

    unsafe {
        // 1) Fresh process with zero guest allocations reports 0 used and unchanged budget total.
        let (total, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!(total, 13_824 * 1024 * 1024);
        assert_eq!((u_tms, u_jtms, u_wss), (0, 0, 0));

        // 2) Big host-only allocation (simulating UCL D3D12/UMA/driver allocations) MUST NOT
        //    inflate guest-reported usage, while the kill switch still sees it via PrivateUsage.
        const HOST_BYTES: usize = 64 << 20;
        let priv_before = process_private_bytes();
        let host_buf = mem::VirtualAlloc(
            std::ptr::null(),
            HOST_BYTES,
            mem::MEM_COMMIT | mem::MEM_RESERVE,
            mem::PAGE_READWRITE,
        );
        assert!(!host_buf.is_null());
        for off in (0..HOST_BYTES).step_by(4096) {
            std::ptr::write_volatile((host_buf as *mut u8).add(off), 0xA5);
        }
        let priv_after = process_private_bytes();
        assert!(
            priv_after.saturating_sub(priv_before) >= (60 << 20),
            "host PrivateUsage did not grow as expected: {priv_before} -> {priv_after}"
        );
        let (_, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!(
            (u_tms, u_jtms, u_wss),
            (0, 0, 0),
            "host-only 64 MiB allocation leaked into guest memory status"
        );
        {
            let _legacy = GuestMemoryStatusGuard::disable();
            let (_, l_tms, l_jtms, l_wss) = query_all();
            assert!(
                l_tms >= (60 << 20) && l_jtms >= (60 << 20) && l_wss >= (60 << 20),
                "kill switch failed to restore legacy PrivateUsage reporting: ({l_tms}, {l_jtms}, {l_wss})"
            );
            {
                let _re_enabled = GuestMemoryStatusGuard::enable();
                assert_eq!(query_all().1, 0);
            }
            assert!(query_all().1 >= (60 << 20));
        }
        assert_eq!(mem::VirtualFree(host_buf, 0, mem::MEM_RELEASE), 1);

        // 3) Guest VirtualAlloc: uncommitted reserve = 0; commit = exact committed size; decommit = 0.
        const RES_BYTES: usize = 16 << 20;
        const COMMIT_BYTES: usize = 4 << 20;
        let res = VirtualAlloc(std::ptr::null(), RES_BYTES, mem::MEM_RESERVE, mem::PAGE_NOACCESS);
        assert!(!res.is_null());
        assert_eq!(query_all().1, 0, "uncommitted guest reservation must not count as used");

        let sub = VirtualAlloc(
            (res as *const u8).add(COMMIT_BYTES) as *const c_void,
            COMMIT_BYTES,
            mem::MEM_COMMIT,
            mem::PAGE_READWRITE,
        );
        assert!(!sub.is_null());
        let (_, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!((u_tms, u_jtms, u_wss), (COMMIT_BYTES as u64, COMMIT_BYTES as u64, COMMIT_BYTES as u64));
        // Clamp check when reported used exceeds limit.
        assert_eq!(reported_title_used_bytes(1 << 20), 1 << 20);

        assert_eq!(VirtualFree(sub, COMMIT_BYTES, mem::MEM_DECOMMIT), 1);
        assert_eq!(query_all().1, 0, "decommitted guest range must drop back to 0");
        assert_eq!(VirtualFree(res, 0, mem::MEM_RELEASE), 1);
        assert_eq!(query_all().1, 0);

        // 4) Guest XMemAllocDefault CPU heap (memory_type == 0) tracks live bytes and subtracts on free.
        const HEAP_BYTES: usize = 2 << 20;
        let heap = XMemAllocDefault(HEAP_BYTES, 0);
        assert!(!heap.is_null());
        assert_eq!(xmem_heap_live_bytes(), HEAP_BYTES as u64);
        let (_, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!((u_tms, u_jtms, u_wss), (HEAP_BYTES as u64, HEAP_BYTES as u64, HEAP_BYTES as u64));
        XMemFreeDefault(heap, 0);
        assert_eq!(xmem_heap_live_bytes(), 0);
        assert_eq!(query_all().1, 0);

        // 5) Guest AllocateTitlePhysicalPages + MapTitlePhysicalPages: counted ONCE (never double-counted).
        const PHYS_COUNT: usize = 64;
        const PHYS_BYTES: u64 = (PHYS_COUNT * PHYS_PAGE) as u64;
        let mut count = PHYS_COUNT;
        let mut pages = vec![0usize; PHYS_COUNT];
        assert_eq!(
            AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()),
            1
        );
        assert_eq!(count, PHYS_COUNT);
        let (_, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!((u_tms, u_jtms, u_wss), (PHYS_BYTES, PHYS_BYTES, PHYS_BYTES));

        let va = VirtualAlloc(
            std::ptr::null(),
            PHYS_COUNT * PHYS_PAGE,
            mem::MEM_RESERVE,
            mem::PAGE_READWRITE,
        );
        assert!(!va.is_null());
        assert_eq!(query_all().1, PHYS_BYTES);
        assert!(
            !MapTitlePhysicalPages(va, PHYS_COUNT, 0, mem::PAGE_READWRITE, pages.as_mut_ptr())
                .is_null()
        );
        // Touch mapped pages to fault-commit them into the guest VA and prove AWAY exclusion avoids 2x billing.
        for i in 0..PHYS_COUNT {
            std::ptr::write_volatile((va as *mut u8).add(i * PHYS_PAGE), (i & 0xFF) as u8);
        }
        let (_, u_tms, u_jtms, u_wss) = query_all();
        assert_eq!(
            (u_tms, u_jtms, u_wss),
            (PHYS_BYTES, PHYS_BYTES, PHYS_BYTES),
            "mapped physical pages were double-counted"
        );
        // Unmap back to their sparse homes (committing the sparse homes) and verify
        // PHYS_BLOCKS home subtraction prevents double-counting them in sparse windows.
        assert!(
            !MapTitlePhysicalPages(va, PHYS_COUNT, 0, 0, std::ptr::null_mut()).is_null()
        );
        assert_eq!(
            query_all().1,
            PHYS_BYTES,
            "committed physical-page homes in sparse window were double-counted"
        );
        assert_eq!(VirtualFree(va, 0, mem::MEM_RELEASE), 1);
        assert_eq!(query_all().1, PHYS_BYTES, "releasing VA must keep live physical pages billed");

        let half = PHYS_COUNT / 2;
        assert_eq!(FreeTitlePhysicalPages(std::ptr::null_mut(), half, pages.as_mut_ptr()), 1);
        assert_eq!(query_all().1, PHYS_BYTES / 2);
        assert_eq!(
            FreeTitlePhysicalPages(std::ptr::null_mut(), PHYS_COUNT - half, pages[half..].as_mut_ptr()),
            1
        );
        assert_eq!(query_all().1, 0);

        // 6) Lazy sparse pages in tracked reservations (including page == range base and partial clipping).
        let lazy_res = VirtualAlloc(
            std::ptr::null(),
            4 * PHYS_PAGE,
            mem::MEM_RESERVE,
            mem::PAGE_READWRITE,
        );
        assert!(!lazy_res.is_null());
        let lazy_base = lazy_res as usize;
        lazy::mark_sparse(lazy_base, 2 * PHYS_PAGE);
        assert_eq!(query_all().1, (2 * PHYS_PAGE) as u64);
        assert_eq!(
            lazy::sparse_bytes_in_ranges(&[(lazy_base + 0x1000, PHYS_PAGE)]),
            PHYS_PAGE as u64
        );
        lazy::unmark_sparse(lazy_base, 2 * PHYS_PAGE);
        assert_eq!(query_all().1, 0);
        assert_eq!(VirtualFree(lazy_res, 0, mem::MEM_RELEASE), 1);

        // 7) Coherent UMA tracking respects noaccess_only and PAGE_NOACCESS (UMA reserve) exclusion.
        let coh_len = 4 * PHYS_PAGE;
        let coh_buf = mem::VirtualAlloc(
            std::ptr::null(),
            coh_len,
            mem::MEM_COMMIT | mem::MEM_RESERVE,
            mem::PAGE_READWRITE,
        );
        assert!(!coh_buf.is_null());
        note_title_coherent_alloc(coh_buf as usize, coh_len, 0x2000, false, 0x2000);
        assert_eq!(query_all().1, coh_len as u64);
        let mut old_prot = 0u32;
        assert_ne!(mem::VirtualProtect(coh_buf, coh_len, mem::PAGE_NOACCESS, &mut old_prot), 0);
        assert_eq!(query_all().1, 0, "PAGE_NOACCESS committed UMA reserve must not count as used");
        assert_ne!(mem::VirtualProtect(coh_buf, coh_len, mem::PAGE_READWRITE, &mut old_prot), 0);
        assert_eq!(query_all().1, coh_len as u64);
        note_title_coherent_alloc(coh_buf as usize, coh_len, 0x800, false, 0x800);
        assert_eq!(query_all().1, 0, "noaccess_only coherent reservation must be excluded");
        forget_title_coherent_alloc(coh_buf as usize);
        assert_eq!(mem::VirtualFree(coh_buf, 0, mem::MEM_RELEASE), 1);
        assert_eq!(query_all().1, 0);

        // 8) Real UMA sparse-window allocations (not in TITLE_REGIONS/TITLE_COHERENT_ALLOCS):
        //    both eager-committed and UCL_SPARSE_LAZY_CPU=1 allocations must be billed once.
        if let Some(u) = crate::gpu::uma::get() {
            if u.has_sparse() {
                let sparse_len = 2 * PHYS_PAGE;
                lazy::set_sparse_cpu_for_tests(Some(false));
                let sp_eager = VirtualAlloc(
                    std::ptr::null(),
                    sparse_len,
                    mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_64K_PAGES,
                    mem::PAGE_READWRITE,
                );
                assert!(!sp_eager.is_null() && u.is_sparse(sp_eager as usize));
                assert_eq!(query_all().1, sparse_len as u64);
                assert_eq!(VirtualFree(sp_eager, 0, mem::MEM_RELEASE), 1);
                assert_eq!(query_all().1, 0);

                lazy::set_sparse_cpu_for_tests(Some(true));
                let sp_lazy = VirtualAlloc(
                    std::ptr::null(),
                    sparse_len,
                    mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_64K_PAGES,
                    mem::PAGE_READWRITE,
                );
                assert!(!sp_lazy.is_null() && u.is_sparse(sp_lazy as usize));
                assert_eq!(query_all().1, sparse_len as u64);
                assert_eq!(VirtualFree(sp_lazy, 0, mem::MEM_RELEASE), 1);
                lazy::set_sparse_cpu_for_tests(None);
                assert_eq!(query_all().1, 0);
            }
        }
    }
}

#[test]
fn memory_query_snapshot_tracks_counters_and_omits_unchanged_ticks() {
    let before = memory_query_snapshot();
    assert_eq!(before.summary_line(&before), None);

    let mut s: TitleMemoryStatusT = unsafe { std::mem::zeroed() };
    s.dw_length = std::mem::size_of::<TitleMemoryStatusT>() as u32;
    assert_eq!(unsafe { JobTitleMemoryStatus(&mut s) }, 1);
    let mut wss = [0u8; 32];
    assert_eq!(unsafe { XMemGetWorkingSetStatistics(0x1000_0001, wss.as_mut_ptr()) }, 1);
    let real_gms = windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx as usize;
    let wrapped = wrap_global_memory_status_ex(real_gms);
    assert_ne!(wrapped, 0);
    // Re-wrapping the hook address must be idempotent and never recurse onto itself.
    assert_eq!(wrap_global_memory_status_ex(wrapped), wrapped);
    let gms_fn: unsafe extern "system" fn(*mut windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX) -> BOOL =
        unsafe { std::mem::transmute(wrapped) };
    let mut ms: windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    ms.dwLength = std::mem::size_of_val(&ms) as u32;
    assert_ne!(unsafe { gms_fn(&mut ms) }, 0);
    assert!(ms.ullTotalPhys > 0);

    let after = memory_query_snapshot();
    assert!(after.job_title_memory_status.calls > before.job_title_memory_status.calls);
    assert!(after.working_set_stats.calls > before.working_set_stats.calls);
    assert!(after.global_memory_status_ex.calls > before.global_memory_status_ex.calls);
    assert_eq!(after.global_memory_status_ex.total_phys, ms.ullTotalPhys);
    assert_eq!(after.global_memory_status_ex.total_virtual, ms.ullTotalVirtual);
    assert_eq!(after.working_set_stats.extra, 0x1000_0001);
    let line = after.summary_line(&before).expect("summary line on changed counters");
    assert!(line.contains("JobTitleMemoryStatus"), "{line}");
    assert!(line.contains("XMemGetWorkingSetStatistics"), "{line}");
    assert!(line.contains("GlobalMemoryStatusEx"), "{line}");
    assert!(line.contains("total_phys"), "{line}");
    assert!(line.contains("total_virt"), "{line}");
    assert!(line.contains("flags 0x10000001"), "{line}");
    assert_eq!(after.summary_line(&after), None);
}

#[test]
fn xmem_is_tools_mem_available_returns_false() {
    assert_eq!(unsafe { XMemIsToolsMemAvailable() }, 0);
}

#[test]
fn get_proc_address_and_load_library_ex_reject_null_name() {
    unsafe {
        let k32 = ll::GetModuleHandleW(crate::util::wide("kernel32.dll").as_ptr()) as usize;
        assert_ne!(k32, 0);
        fnd::SetLastError(0);
        assert!(ll::GetProcAddress(k32 as _, std::ptr::null()).is_none());
        let win32_err = fnd::GetLastError();

        fnd::SetLastError(0);
        assert_eq!(GetProcAddress(k32, std::ptr::null()), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);
        // Windows' own answer; Wine's GetProcAddress says ERROR_PROC_NOT_FOUND instead
        if !crate::util::under_wine() {
            assert_eq!(win32_err, fnd::ERROR_INVALID_PARAMETER);
        }

        // Non-zero ordinal lookup still resolves when valid (ordinal #1 on kernel32).
        assert_ne!(GetProcAddress(k32, 1usize as *const u8), 0);

        fnd::SetLastError(0);
        assert_eq!(LoadLibraryExW(std::ptr::null(), std::ptr::null_mut(), LOAD_AS_DATA), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);

        fnd::SetLastError(0);
        assert_eq!(LoadLibraryExA(std::ptr::null(), std::ptr::null_mut(), LOAD_AS_DATA), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);
    }
}

#[test]
fn get_thread_name_sizing_truncation_and_errors() {
    std::thread::spawn(|| unsafe {
        let cur = thr::GetCurrentThread();

        // Empty thread name: capacity 0 fails with ERROR_INSUFFICIENT_BUFFER, capacity 1 writes NUL.
        let empty = crate::util::wide("");
        assert_eq!(SetThreadName(cur, empty.as_ptr()), 1);
        let mut ret = 99usize;
        fnd::SetLastError(0);
        assert_eq!(GetThreadName(cur, std::ptr::null_mut(), 0, &mut ret), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(ret, 0);
        let mut nul_only = [0xBEEFu16; 1];
        assert_eq!(GetThreadName(cur, nul_only.as_mut_ptr(), 1, &mut ret), 1);
        assert_eq!((ret, nul_only[0]), (0, 0));

        let want = crate::util::wide("ucl-worker-1");
        assert_eq!(SetThreadName(cur, want.as_ptr()), 1);

        // Null buffer with non-zero length -> ERROR_INVALID_PARAMETER.
        fnd::SetLastError(0);
        assert_eq!(GetThreadName(cur, std::ptr::null_mut(), 4, &mut ret), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);

        // Size query (null buffer, len == 0) -> FALSE + ERROR_INSUFFICIENT_BUFFER with ret_len = 12.
        fnd::SetLastError(0);
        assert_eq!(GetThreadName(cur, std::ptr::null_mut(), 0, &mut ret), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(ret, 12);

        // Buffer equal to char count (no room for NUL terminator) -> FALSE + ERROR_INSUFFICIENT_BUFFER.
        let mut exact = [0xBEEFu16; 12];
        fnd::SetLastError(0);
        assert_eq!(GetThreadName(cur, exact.as_mut_ptr(), exact.len(), &mut ret), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(ret, 12);

        // Buffer with room for chars + NUL -> TRUE and exact match (both with and without ret_len).
        let mut full = [0u16; 13];
        assert_eq!(GetThreadName(cur, full.as_mut_ptr(), full.len(), &mut ret), 1);
        assert_eq!(ret, 12);
        assert_eq!(&full[..], &want[..]);
        full.fill(0);
        assert_eq!(GetThreadName(cur, full.as_mut_ptr(), full.len(), std::ptr::null_mut()), 1);
        assert_eq!(&full[..], &want[..]);

        // Invalid thread handle -> FALSE + ERROR_INVALID_HANDLE (the HRESULT is HRESULT_FROM_NT).
        fnd::SetLastError(0);
        assert_eq!(GetThreadName(std::ptr::null_mut(), full.as_mut_ptr(), full.len(), &mut ret), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_HANDLE);
        fnd::SetLastError(0);
        assert_eq!(SetThreadName(std::ptr::null_mut(), want.as_ptr()), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_HANDLE);
    })
    .join()
    .unwrap();
}

#[test]
fn xmem_virtual_query_excludes_guard_pages() {
    unsafe {
        let proc_ = thr::GetCurrentProcess();
        let page = mem::VirtualAlloc(std::ptr::null(), 0x1000, mem::MEM_COMMIT | mem::MEM_RESERVE, mem::PAGE_READWRITE | mem::PAGE_GUARD);
        assert!(!page.is_null());
        let mut info = [0u64; 8];
        assert_eq!(XMemVirtualQuery(proc_, page, info.as_mut_ptr() as _), 1);
        assert_eq!((info[6] as u32) & 3, 0, "PAGE_GUARD page must not be marked CPU-readable");
        mem::VirtualFree(page, 0, mem::MEM_RELEASE);
    }
}

#[test]
fn xmem_and_physical_page_overflows_fail_cleanly() {
    unsafe {
        // CPU heap allocation overflow -> null + ERROR_NOT_ENOUGH_MEMORY.
        fnd::SetLastError(0);
        assert!(XMemAllocDefault(usize::MAX, 0).is_null());
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);

        // Graphics layout rounding overflow (usize::MAX) and largest 64 KiB multiple
        // (which previously overflowed `size + GRAIN - 1` inside Uma::sparse_alloc / alloc_where).
        let gfx_attrs = 1u64 << 29;
        assert!(xmem_graphics_layout(usize::MAX, XAllocAttrs::decode(gfx_attrs)).is_none());
        fnd::SetLastError(0);
        assert!(XMemAllocDefault(usize::MAX, gfx_attrs).is_null());
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);

        let max_aligned = usize::MAX & !(crate::gpu::uma::GRAIN - 1);
        assert!(XMemAllocDefault(max_aligned, gfx_attrs).is_null());

        // Physical page byte-count overflow -> FALSE + ERROR_NOT_ENOUGH_MEMORY.
        let mut huge = usize::MAX;
        let mut page = 0usize;
        fnd::SetLastError(0);
        assert_eq!(AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut huge, &mut page), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);
    }
}

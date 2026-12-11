use super::*;

/// The GDK thunks' device type lookup: RegOpenKeyW(HKLM\…\OEM) + RegQueryValueExW(ConsoleMode).
#[test]
fn console_mode_registry_value() {
    unsafe {
        let hklm = windows_sys::Win32::System::Registry::HKEY_LOCAL_MACHINE as usize;
        let path = crate::util::wide("Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM");
        let mut k = 0usize;
        assert_eq!(RegOpenKeyW(hklm, path.as_ptr(), &mut k), 0);
        let (mut ty, mut v, mut n) = (0u32, 0u32, 4u32);
        let name = crate::util::wide("ConsoleMode");
        assert_eq!(RegQueryValueExW(k, name.as_ptr(), std::ptr::null_mut(), &mut ty, &mut v as *mut u32 as *mut u8, &mut n), 0);
        assert_eq!((ty, n), (4, 4));
        assert_eq!(v, console_mode());
        let other = crate::util::wide("Other");
        assert_eq!(RegQueryValueExW(k, other.as_ptr(), std::ptr::null_mut(), &mut ty, &mut v as *mut u32 as *mut u8, &mut n), 2);
        assert_eq!(RegCloseKey(k), 0);
        // any other key: the real registry
        let real = crate::util::wide("Software\\Microsoft\\Windows NT\\CurrentVersion");
        let mut r = 0usize;
        assert_eq!(RegOpenKeyExW(hklm, real.as_ptr(), 0, 0x20019, &mut r), 0);
        assert_ne!(r, OEM_HANDLE);
        assert_eq!(RegCloseKey(r), 0);
    }
}

#[test]
fn console_alloc_flags_are_stripped() {
    assert_eq!(sanitize_alloc_type(MEM_GRAPHICS | 0x1000 | 0x2000), 0x3000);
    assert_eq!(sanitize_alloc_type(MEM_TITLE), 0x3000);
    assert_eq!(sanitize_protect(0x1000_0004), 0x04);
    assert_eq!(sanitize_protect(0x2000_0000), mem::PAGE_READWRITE);
    // PAGE_NOCACHE (0x200), PAGE_WRITECOMBINE (0x400) and PAGE_GRAPHICS_* bits go; PAGE_GUARD (0x100) stays
    assert_eq!(sanitize_protect(0x2404), mem::PAGE_READWRITE);
    assert_eq!(sanitize_protect(0x1204), mem::PAGE_READWRITE);
    assert_eq!(sanitize_protect(mem::PAGE_READWRITE | mem::PAGE_GUARD), mem::PAGE_READWRITE | mem::PAGE_GUARD);
    // PAGE_GRAPHICS_NOACCESS alone is not GPU-accessible; READONLY / READWRITE / COHERENT are
    let null = std::ptr::null();
    assert!(!gpu_visible_fallback(null, 0x2000, mem::PAGE_READWRITE | 0x800));
    assert!(gpu_visible_fallback(null, 0x2000, mem::PAGE_READWRITE | 0x1000));
    assert!(gpu_visible_fallback(null, 0x2000, mem::PAGE_READWRITE | 0x2000));
    assert!(gpu_visible_fallback(null, 0x2000, mem::PAGE_READWRITE | 0x20000));
    unsafe {
        let p = VirtualAlloc(std::ptr::null(), 0x10000, MEM_GRAPHICS | MEM_TITLE | 0x3000, 0x0400_0004);
        assert!(!p.is_null());
        *(p as *mut u64) = 0xABCD;
        // graphics memory: from the GPU-visible region (when it could be created)
        if let Some(u) = crate::gpu::uma::get() {
            assert!(u.contains(p as usize));
        }
        assert_eq!(VirtualFree(p, 0, mem::MEM_RELEASE), 1);
        let q = VirtualAlloc(std::ptr::null(), 0x10000, 0x3000, 0x04); // ordinary memory: Windows
        assert!(crate::gpu::uma::get().is_none_or(|u| !u.contains(q as usize)));
        assert_eq!(VirtualFree(q, 0, mem::MEM_RELEASE), 1);
    }
}

#[test]
fn xmem_placeholder_split_replace_and_coalesce() {
    unsafe {
        // The title splits a placeholder, replaces each piece with a physical-page
        // reservation, then maps pages at those exact GPU-visible addresses.
        let grain = PHYS_PAGE;
        let base = XMemVirtualAlloc(std::ptr::null(), 3 * grain, 0x42000, 7, mem::PAGE_NOACCESS);
        assert!(!base.is_null());
        let split = VirtualFree(base, grain, 0x8002);
        if split == 0 {
            VirtualFree(base, 0, mem::MEM_RELEASE);
        }
        assert_eq!(split, 1, "split a placeholder without releasing its address space");
        let rest = base.byte_add(grain);
        assert_eq!(VirtualFree(rest, grain, 0x8002), 1);
        assert_eq!(XMemVirtualAlloc(base, grain, 0x20406000, 0x27, 0x1004), base);
        assert!(XMemVirtualAlloc(rest, 2 * grain, 0x20406000, 0x27, 0x1004).is_null(), "replacement must match one placeholder");
        if let Some(u) = crate::gpu::uma::get() {
            assert!(u.is_title_address(base as usize), "replacement stays GPU-visible");
        }
        assert_eq!(VirtualAlloc(base, grain, mem::MEM_COMMIT, mem::PAGE_READWRITE), base);
        *(base as *mut u32) = 0x12345678;
        assert_eq!(VirtualFree(base, grain, 0x8002), 1, "return a replacement to a placeholder");
        assert_eq!(VirtualFree(base, 3 * grain, 0x8001), 1, "coalesce adjacent placeholders");
        assert_eq!(VirtualFree(base, 0, mem::MEM_RELEASE), 1);
    }
}

#[test]
fn xmem_alignment_and_zeroing() {
    let attrs = |align_log2: u64, mtype: u64| (align_log2 << 24) | (mtype << 29);
    assert_eq!(XAllocAttrs::decode(attrs(8, 0)).alignment, 8);
    unsafe {
        let p = XMemAlloc(1000, attrs(8, 0));
        assert!(!p.is_null());
        assert_eq!(p as usize % 256, 0);
        assert!(std::slice::from_raw_parts(p as *const u8, 1000).iter().all(|&b| b == 0));
        XMemFree(p, attrs(8, 0));
        let g = XMemAlloc(0x20000, attrs(0, 1)); // graphics memory → VirtualAlloc
        assert!(!g.is_null());
        assert_eq!(g as usize % 0x10000, 0);
        XMemFree(g, attrs(0, 1));
    }
}

#[test]
fn xmem_virtual_query_marks_cpu_readable_memory() {
    unsafe {
        let mut info = [0u8; 64];
        let x = 5u32;
        let proc_ = thr::GetCurrentProcess();
        assert_eq!(XMemVirtualQuery(proc_, &x as *const u32 as _, info.as_mut_ptr() as _), 1);
        let mbi = &*(info.as_ptr() as *const mem::MEMORY_BASIC_INFORMATION);
        assert_eq!(mbi.State, mem::MEM_COMMIT);
        assert_eq!(u32::from_le_bytes(info[48..52].try_into().unwrap()) & 3, 1);
        // reserved, not committed: not CPU-readable
        let r = mem::VirtualAlloc(std::ptr::null(), 0x10000, mem::MEM_RESERVE, mem::PAGE_NOACCESS);
        let mut info = [0u8; 64];
        assert_eq!(XMemVirtualQuery(proc_, r, info.as_mut_ptr() as _), 1);
        assert_eq!(info[48] & 3, 0);
        mem::VirtualFree(r, 0, mem::MEM_RELEASE);
    }
}

/// The field at +48 is a 16-byte flags field, not just the low u32: callers that inspect
/// GPU visibility or the whole field must not see the buffer's previous contents.
#[test]
fn xmem_virtual_query_writes_the_whole_flag_field_and_gpu_visibility() {
    #[repr(C, align(16))]
    struct Info([u8; 64]);

    unsafe {
        let proc_ = thr::GetCurrentProcess();
        let x = 5u32;
        let mut info = Info([0xCC; 64]);
        assert_eq!(XMemVirtualQuery(proc_, &x as *const u32 as _, info.0.as_mut_ptr() as _), 1);
        let flags0 = u32::from_ne_bytes(info.0[48..52].try_into().unwrap());
        assert_eq!(flags0 & 3, 1, "first flags were {flags0:#x}");
        assert_eq!(flags0 & 2, 0, "plain stack memory is not GPU-visible");
        assert!(info.0[52..64].iter().all(|&b| b == 0), "flag tail was not written: {:?}", &info.0[48..64]);

        // A reserved page has no CPU-readable flag either, but the tail is still written.
        let r = mem::VirtualAlloc(std::ptr::null(), 0x10000, mem::MEM_RESERVE, mem::PAGE_NOACCESS);
        assert!(!r.is_null());
        let mut info = Info([0xCC; 64]);
        assert_eq!(XMemVirtualQuery(proc_, r, info.0.as_mut_ptr() as _), 1);
        assert_eq!(u32::from_ne_bytes(info.0[48..52].try_into().unwrap()) & 3, 0);
        assert!(info.0[52..64].iter().all(|&b| b == 0));
        mem::VirtualFree(r, 0, mem::MEM_RELEASE);

        // Coherent UMA and sparse VRAM are visible to both the CPU and the GPU. Skip only
        // if UMA is unavailable or has no room: that depends on the machine's address space.
        let Some(u) = crate::gpu::uma::get() else { return };
        if let Some(p) = u.alloc(0x1000, 0x1000) {
            let mut info = Info([0xCC; 64]);
            assert_eq!(XMemVirtualQuery(proc_, p as *const c_void, info.0.as_mut_ptr() as _), 1);
            let flags = u32::from_ne_bytes(info.0[48..52].try_into().unwrap());
            assert_eq!(flags & 3, 3, "UMA memory must be CPU- and GPU-visible: {flags:#x}");
            assert!(info.0[52..64].iter().all(|&b| b == 0));
            assert!(u.free(p as usize));
        }
        if let Some((s, len)) = u.sparse_alloc(0x1000, 0x1000) {
            let mut info = Info([0xCC; 64]);
            assert_eq!(XMemVirtualQuery(proc_, s as *const c_void, info.0.as_mut_ptr() as _), 1);
            let flags = u32::from_ne_bytes(info.0[48..52].try_into().unwrap());
            assert_eq!(flags & 2, 2, "sparse VRAM must be reported as GPU-visible: {flags:#x}");
            assert!(info.0[52..64].iter().all(|&b| b == 0));
            assert_eq!(u.sparse_release(s), Some(len));
        }
    }
}

/// GPU-visible title memory that reaches the plain-memory fallback (64 KiB pages, large
/// pages, a graphics protection) is write-watched: a texture placed there sees the CPU's
/// writes. The fallback is called directly: through `VirtualAlloc` these sizes land in a
/// unified-memory window whenever one has room (once any test has made the windows).
#[test]
fn gpu_visible_fallback_memory_is_write_watched() {
    let null = std::ptr::null();
    // (MEM_64K_PAGES | MEM_RESERVE; MEM_LARGE_PAGES | MEM_RESERVE | MEM_COMMIT with a
    // PAGE_GRAPHICS_* protection; MEM_GRAPHICS | MEM_RESERVE | MEM_COMMIT)
    let gpu = [(0x2040_2000u32, mem::PAGE_READWRITE), (0x2000_3000, 0x2404), (MEM_GRAPHICS | 0x3000, mem::PAGE_READWRITE)];
    for &(t, p) in &gpu {
        assert!(gpu_visible_fallback(null, t, p), "flags {t:#x} protect {p:#x}");
    }
    // plain memory stays plain: CPU-only reservations, commits at a fixed address
    assert!(!gpu_visible_fallback(null, 0x3000, mem::PAGE_READWRITE));
    assert!(!gpu_visible_fallback(null, 0x1000, 0x2404), "a commit without a reservation");
    assert!(!gpu_visible_fallback(0x1_0000 as *const c_void, 0x2040_2000, mem::PAGE_READWRITE), "a fixed address");
    unsafe {
        for (t, p) in gpu {
            let size = 0x40_0000;
            let q = reserve_watched(size, t, p);
            assert!(!q.is_null(), "flags {t:#x}");
            let a = q as usize;
            assert!(in_graphics_reservation(a), "flags {t:#x}: a fallback allocation is watched");
            if t & 0x1000 == 0 {
                assert!(!VirtualAlloc((a + 0x2_0000) as *const c_void, 0x1_0000, 0x1000, mem::PAGE_READWRITE).is_null());
            }
            let mut buf = [std::ptr::null_mut::<c_void>(); 16];
            let (mut n, mut gran) = (buf.len(), 0u32);
            assert_eq!(mem::GetWriteWatch(1, q, size, buf.as_mut_ptr(), &mut n, &mut gran), 0);
            ((a + 0x2_1234) as *mut u8).write_volatile(7);
            n = buf.len();
            assert_eq!(mem::GetWriteWatch(1, q, size, buf.as_mut_ptr(), &mut n, &mut gran), 0);
            assert_eq!(&buf[..n], &[(a + 0x2_1000) as *mut c_void], "flags {t:#x}: the written page is reported");
            assert_eq!(VirtualFree(q, 0, mem::MEM_RELEASE), 1);
            assert!(!in_graphics_reservation(a));
        }
    }
}

#[test]
fn virtual_free_ex_and_sparse_validation() {
    const CHILD: &str = "UCL_TEST_VIRTUAL_FREE_EX_SPARSE_CHILD";
    if std::env::var(CHILD).is_err() {
        run_child_test(
            "hle::kernelx::tests::memory_calls::virtual_free_ex_and_sparse_validation",
            CHILD,
            "VirtualFreeEx and sparse reservation release",
        );
        return;
    }
    unsafe {
        let cur = thr::GetCurrentProcess();

        // Failed MEM_RELEASE (non-zero size) must keep a tracked graphics reservation registered,
        // and VirtualFreeEx(GetCurrentProcess(), ...) must release & untrack it.
        let host = mem::VirtualAlloc(std::ptr::null(), 0x10000, mem::MEM_RESERVE, mem::PAGE_NOACCESS);
        assert!(!host.is_null());
        GRAPHICS_RESERVATIONS.lock().unwrap().insert(host as usize, 0x10000);
        assert!(in_graphics_reservation(host as usize));
        assert_eq!(VirtualFree(host, 0x1000, mem::MEM_RELEASE), 0);
        assert!(in_graphics_reservation(host as usize));
        assert_eq!(VirtualFreeEx(cur, host, 0, mem::MEM_RELEASE), 1);
        assert!(!in_graphics_reservation(host as usize));

        // Sparse UMA reservation: invalid flag combos / non-zero MEM_RELEASE fail without freeing;
        // VirtualFreeEx(GetCurrentProcess(), ...) releases cleanly.
        let sp = VirtualAlloc(std::ptr::null(), 0x10000, mem::MEM_RESERVE | MEM_GRAPHICS, mem::PAGE_READWRITE);
        if !sp.is_null() && crate::gpu::uma::get().is_some_and(|u| u.is_sparse(sp as usize)) {
            fnd::SetLastError(0);
            assert_eq!(VirtualFree(sp, 0x1000, mem::MEM_RELEASE), 0);
            assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);

            fnd::SetLastError(0);
            assert_eq!(VirtualFree(sp, 0, mem::MEM_RELEASE | mem::MEM_DECOMMIT), 0);
            assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);

            fnd::SetLastError(0);
            assert_eq!(VirtualFree(sp, 0, 0), 0);
            assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER);

            assert_eq!(VirtualFreeEx(cur, sp, 0, mem::MEM_RELEASE), 1);
            assert!(crate::gpu::uma::get().unwrap().sparse_reservation(sp as usize).is_none());
        } else if !sp.is_null() {
            assert_eq!(VirtualFreeEx(cur, sp, 0, mem::MEM_RELEASE), 1);
        }
    }
}

#[test]
fn get_module_handle_matches_load_library_for_console_aliases_and_stubs() {
    unsafe {
        // Real Windows system DLL keeps its genuine Windows HMODULE.
        let real_k32 = ll::GetModuleHandleW(crate::util::wide("kernel32.dll").as_ptr()) as usize;
        assert_ne!(real_k32, 0);
        assert_eq!(GetModuleHandleW(crate::util::wide("kernel32.dll").as_ptr()), real_k32);
        assert_eq!(GetModuleHandleA(c"kernel32.dll".as_ptr() as *const u8), real_k32);

        // Console-only kernelx aliases return the kernelx HLE pseudo handle (matching LoadLibrary).
        let kx = modules::hle_handle(crate::hle::KERNELX);
        for dll in ["advapi32legacy.dll", "kernel32legacy.dll", "minappmodelx.dll"] {
            let w = crate::util::wide(dll);
            let h_load = LoadLibraryW(w.as_ptr());
            assert_eq!(h_load, kx, "LoadLibraryW({dll})");
            assert_eq!(GetModuleHandleW(w.as_ptr()), kx, "GetModuleHandleW({dll})");

            let c = std::ffi::CString::new(dll).unwrap();
            assert_eq!(GetModuleHandleA(c.as_ptr() as *const u8), kx, "GetModuleHandleA({dll})");

            let mut out = 0usize;
            assert_eq!(GetModuleHandleExW(0, w.as_ptr(), &mut out), 1, "GetModuleHandleExW({dll})");
            assert_eq!(out, kx);
        }

        // Unknown DLL still returns NULL + ERROR_MOD_NOT_FOUND.
        fnd::SetLastError(0);
        assert_eq!(GetModuleHandleW(crate::util::wide("no_such_optional_dll_xyz.dll").as_ptr()), 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_MOD_NOT_FOUND);
    }

    // @stub DLLs: unloaded probe returns 0; once loaded (hle_handle created), returns that handle.
    let mut cfg = crate::config::Config::default();
    cfg.aliases.insert("unit_stub_probe.dll".into(), "@stub".into());
    let reg = crate::hle::build(&cfg);
    assert_eq!(module_handle_in(&reg, "unit_stub_probe.dll"), 0);
    let stub_h = modules::hle_handle("unit_stub_probe.dll");
    assert_ne!(stub_h, 0);
    assert_eq!(module_handle_in(&reg, "unit_stub_probe.dll"), stub_h);
}

#[test]
fn virtual_query_fastpath_covers_committed_coherent_window() {
    let Some(u) = crate::gpu::uma::get() else { return };
    let Some(k) = u.committed_window() else { return };
    let (base, len) = u.window(k);
    assert!(len >= 0x2000);
    let addr = (base + 0x1234) as *const c_void;
    unsafe {
        let mut mbi: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let n = VirtualQuery(addr, &mut mbi, std::mem::size_of_val(&mbi));
        assert_eq!(n, std::mem::size_of::<mem::MEMORY_BASIC_INFORMATION>());
        assert_eq!(mbi.BaseAddress as usize, base + 0x1000);
        assert_eq!(mbi.AllocationBase as usize, base);
        assert_eq!(mbi.RegionSize, len - 0x1000);
        assert_eq!(mbi.State, mem::MEM_COMMIT);
        assert_eq!(mbi.Protect, mem::PAGE_READWRITE);

        let mut mbi2: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let n2 = VirtualQueryEx(thr::GetCurrentProcess(), addr, &mut mbi2, std::mem::size_of_val(&mbi2));
        assert_eq!(n2, n);
        assert_eq!(mbi2.RegionSize, mbi.RegionSize);

        let mut xinfo = [0u8; 64];
        assert_eq!(XMemVirtualQuery(thr::GetCurrentProcess(), addr, xinfo.as_mut_ptr() as *mut c_void), 1);
        // A coherent UMA window is CPU-readable and GPU-accessible.
        assert_eq!(u32::from_ne_bytes(xinfo[48..52].try_into().unwrap()), 3);
        assert!(committed_range(base + 0x1000, 0x1000));
        assert!(committed_page(base + 0x1000));
    }
}

#[test]
fn sparse_64k_reservation_registers_gpu_view_mirror_and_releases_cleanly() {
    unsafe {
        // Reserve a 64 KiB-page CPU view (lands in sparse UMA when space is available) and
        // pair it with a PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS GPU view of the same size.
        let size = 4 << 20;
        let cpu = VirtualAlloc(std::ptr::null(), size, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_READWRITE);
        assert!(!cpu.is_null());
        let gpu = VirtualAlloc(std::ptr::null(), size, mem::MEM_RESERVE | MEM_64K_PAGES, mem::PAGE_NOACCESS | 0x800);
        assert!(!gpu.is_null());
        assert_eq!(
            mirrors::source(gpu as usize + 0x2_0000),
            Some(cpu as usize + 0x2_0000),
            "GPU view must resolve to CPU view even when CPU view lives in sparse UMA"
        );
        // GPU-view alias must not consume sparse UMA VA: it goes to a view window (16 windows)
        // or stays outside unified memory.
        if let Some(u) = crate::gpu::uma::get() {
            assert!(!u.is_sparse(gpu as usize), "CPU-inaccessible GPU view should stay outside sparse UMA");
            let views = (0..u.shader_windows()).any(|k| u.is_view_window(k));
            assert_eq!(u.is_view(gpu as usize), views, "the GPU view is in a view window when there are any");
            assert!(!u.contains(gpu as usize), "the CPU cannot touch a GPU view");
        }
        assert_eq!(VirtualFree(gpu, 0, mem::MEM_RELEASE), 1);
        assert_eq!(mirrors::source(gpu as usize + 0x2_0000), None);
        assert_eq!(VirtualFree(cpu, 0, mem::MEM_RELEASE), 1);
    }
}

#[test]
fn physical_home_overflow_with_sparse_windows_skips_coherent_window() {
    let u = crate::gpu::uma::Uma::for_runtime(16 << 20).unwrap();
    let coherent_before = u.used();
    let mut held = Vec::new();
    for chunk in [4usize << 30, 1usize << 30, 64usize << 20, 1usize << 20, PHYS_PAGE] {
        while let Some(p) = u.sparse_reserve(chunk) {
            held.push(p);
        }
    }
    assert!(u.sparse_alloc(2 * PHYS_PAGE, PHYS_PAGE).is_none());

    unsafe {
        let home = alloc_physical_home(&u, 2 * PHYS_PAGE).unwrap();
        assert!(!u.contains(home), "overflow on sparse UMA must not consume the coherent window");
        assert_eq!(u.used(), coherent_before, "coherent window headroom must stay untouched");
        assert!(!committed_page(home), "plain-memory home must stay reserved until first use");
        assert!(lazy_home(home));
        assert_eq!(mem::VirtualFree(home as *mut c_void, 0, mem::MEM_RELEASE), 1);
    }
    for p in held {
        assert!(u.sparse_release(p).is_some());
    }
}

/// Homes of physical pages leave window 0 – the console's low 4 GiB – to the title: after
/// the Series S run's 2.9 GB of sparse GPU heaps and 664 MB of pages, its 38 MB view heap still
/// fits there (the homes in window 0 left it none, and the heap went to window 1).
#[test]
fn physical_homes_leave_window_0_to_the_title() {
    let u = crate::gpu::uma::Uma::for_runtime(16 << 20).unwrap();
    unsafe {
        let heaps = u.sparse_alloc(2892 << 20, 2 << 20).unwrap().0;
        let home = alloc_physical_home(&u, 664 << 20).unwrap();
        assert_eq!(u.window_of(home), Some(1), "the home keeps out of window 0");
        assert!(lazy_home(home));
        let view_heap = u.sparse_alloc(0x260_0000, crate::gpu::uma::GRAIN).unwrap().0;
        assert_eq!(u.window_of(view_heap), Some(0));
        for p in [view_heap, home, heaps] {
            assert!(u.sparse_release(p).is_some());
        }
    }
}

#[test]
fn physical_home_without_sparse_windows_uses_coherent_window() {
    let u = crate::gpu::uma::Uma::with_windows(1, 16 << 20).unwrap();
    assert!(!u.has_sparse());
    unsafe {
        let home = alloc_physical_home(&u, 2 * PHYS_PAGE).unwrap();
        assert!(u.is_committed(home), "coherent-only UMA should still back physical homes");
        assert!(u.free(home));
    }
}

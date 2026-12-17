use super::*;

#[test]
fn demote_textures_enabled_defaults_on_under_wine_and_honors_env() {
    assert!(demote_textures_enabled_for(None, true));
    assert!(!demote_textures_enabled_for(None, false));
    assert!(!demote_textures_enabled_for(Some("0"), true));
    assert!(!demote_textures_enabled_for(Some(" 0 "), true));
    assert!(demote_textures_enabled_for(Some("1"), false));
    assert!(demote_textures_enabled_for(Some(" 1 "), false));
    assert!(demote_textures_enabled_for(Some(""), true));
    assert!(!demote_textures_enabled_for(Some(""), false));
}

#[test]
fn strict_tile_range_excludes_partial_boundary_tiles_and_overflow() {
    assert_eq!(strict_tile_range(0x10_0000, TILE), Some((0x10_0000, 0x10_0000 + TILE)));
    assert_eq!(strict_tile_range(0x10_0000, 4 * TILE), Some((0x10_0000, 0x10_0000 + 4 * TILE)));
    assert_eq!(strict_tile_range(0x10_0000, TILE - 1), None);
    assert_eq!(strict_tile_range(0x10_0000, 0), None);
    // Leading partial tile excluded; second full tile kept.
    assert_eq!(strict_tile_range(0x10_0100, 2 * TILE - 0x100), Some((0x10_0000 + TILE, 0x10_0000 + 2 * TILE)));
    // Both leading and trailing partial tiles excluded leaving 0 full tiles.
    assert_eq!(strict_tile_range(0x10_0100, 2 * TILE - 0x200), None);
    // Leading partial + 1 full interior + trailing partial -> keeps only the 1 full interior tile.
    assert_eq!(strict_tile_range(0x10_0100, 3 * TILE - 0x200), Some((0x10_0000 + TILE, 0x10_0000 + 2 * TILE)));
    // Overflow safety.
    assert_eq!(strict_tile_range(usize::MAX - 0x100, 0x1000), None);
    assert_eq!(strict_tile_range(usize::MAX - 0x10, 0x10), None);
}

#[test]
fn alias_holder_refcount_tracks_multiple_vas_until_last_release() {
    let mut aliased: FxHashMap<(u32, u32), FxHashSet<usize>> = FxHashMap::default();
    let tile = (3u32, 17u32);
    let (va1, va2, va3) = (0x10_0000usize, 0x20_0000usize, 0x30_0000usize);

    // Unaliased tiles have no other holders and release immediately.
    assert!(!alias_has_other_holder(&aliased, va1, tile));
    assert!(alias_remove_holder(&mut aliased, va1, tile));

    // Alias across three VAs: removing the first two keeps the tile live.
    let set = aliased.entry(tile).or_default();
    set.insert(va1);
    set.insert(va2);
    set.insert(va3);
    assert!(alias_has_other_holder(&aliased, va1, tile));
    assert!(alias_has_other_holder(&aliased, va2, tile));
    assert!(!alias_remove_holder(&mut aliased, va2, tile));
    assert!(alias_has_other_holder(&aliased, va1, tile));
    assert!(!alias_remove_holder(&mut aliased, va3, tile));

    // Only va1 remains: va1 has no other holder, and removing va1 frees the tile entry.
    assert!(!alias_has_other_holder(&aliased, va1, tile));
    assert!(alias_remove_holder(&mut aliased, va1, tile));
    assert!(!aliased.contains_key(&tile));
}

#[test]
fn unsent_breakdown_classifies_untouched_pinned_gpu_written_and_aliased_tiles() {
    let mut mapped: FxHashMap<usize, TileEntry> = FxHashMap::default();
    let mut pinned: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut aliased: FxHashMap<(u32, u32), FxHashSet<usize>> = FxHashMap::default();

    // 0: CPU-written own tile (should count under cpu_written, not unsent)
    let mut e_cpu = TileEntry::with_holes((0, 0), 0);
    e_cpu.sent[0] = Some(Box::new([1u64; CHUNKS]));
    mapped.insert(0x10_0000, e_cpu);

    // 1: Truly untouched own tile
    mapped.insert(0x11_0000, TileEntry::with_holes((0, 1), 0));

    // 2: Pinned unsent own tile
    mapped.insert(0x12_0000, TileEntry::with_holes((0, 2), 0));
    pinned.insert((0, 2), 1);

    // 3: GPU-written unsent own tile (marked via mark_gpu_written_ranges)
    mapped.insert(0x13_0000, TileEntry::with_holes((0, 3), 0));

    // 4: Both pinned and GPU-written unsent own tile
    mapped.insert(0x14_0000, TileEntry::with_holes((0, 4), 0));
    pinned.insert((0, 4), 2);

    // 5: Aliased unsent own tile
    mapped.insert(0x15_0000, TileEntry::with_holes((0, 5), 0));
    aliased.entry((0, 5)).or_default().insert(0x15_0000);

    // 6: LAZY tile (not mapped yet)
    mapped.insert(0x16_0000, TileEntry::with_holes(LAZY, 0));

    // 7: Mirrored GPU-view tile (src != 0, excluded from own)
    let mut e_mir = TileEntry::with_holes((0, 7), 0);
    e_mir.src = 0x50_0000;
    mapped.insert(0x17_0000, e_mir);

    // Mark range spanning tiles 3 and 4 (and mirrored tile 7, which must be ignored)
    mark_gpu_written_ranges(&mut mapped, &[(0x13_0000 + 0x100, TILE + 0x200), (0x17_0000, TILE)]);
    assert!(mapped[&0x13_0000].gpu_written);
    assert!(mapped[&0x14_0000].gpu_written);
    assert!(!mapped[&0x17_0000].gpu_written);

    let b = unsent_breakdown(&mapped, &pinned, &aliased);
    assert_eq!(b.own, 6);
    assert_eq!(b.cpu_written, 1);
    assert_eq!(b.unsent, 5);
    assert_eq!(b.unsent_untouched, 1);
    assert_eq!(b.unsent_pinned, 2);
    assert_eq!(b.unsent_gpu_written, 2);
    assert_eq!(b.unsent_aliased, 1);
    assert_eq!(b.listed_lazy, 1);
    let line = b.format_line(1, 3);
    assert!(line.contains("untouched 1 (0 MB)"), "{line}");
    assert!(line.contains("pinned 2 (0 MB)"), "{line}");
    assert!(line.contains("gpu-written 2 (0 MB)"), "{line}");
    assert!(line.contains("mirrored 1 (0 MB)"), "{line}");
    assert!(line.contains("dropped 3"), "{line}");
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReusedHomeMode {
    AliasPending,
    AliasSubmitted,
    TileRefused,
}

unsafe fn run_reused_pinned_home_scatter(mode: ReusedHomeMode) {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    if super::super::super::backend() != super::super::super::Backend::Real {
        return crate::gpu::recomp::runner::skip_test("non-real backend");
    }
    let _ = super::super::super::real::device_raw();
    let Some(u) = crate::gpu::uma::get() else {
        return crate::gpu::recomp::runner::skip_test("no unified memory");
    };
    if !u.has_sparse() || STATE.lock().unwrap().is_none() {
        return crate::gpu::recomp::runner::skip_test("no sparse state");
    }

    const PAT_P: u32 = 0x1122_3344;
    const PAT_Q: u32 = 0x5566_7788;

    struct Guard {
        pages: [usize; 2],
        h: usize,
        x: usize,
        buf_raw: usize,
        title_q_raw: usize,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            NO_TILES.with(|c| c.set(false));
            if STATE.is_poisoned() {
                return;
            }
            unsafe {
                if self.buf_raw != 0 {
                    forget_buffer(self.buf_raw);
                    drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                }
                let addrs = [self.h as *mut c_void, self.x as *mut c_void];
                let _ = kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), std::ptr::null_mut());
                let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, self.pages.as_mut_ptr());
                if self.x != 0 {
                    let _ = kernelx::VirtualFree(self.x as *mut c_void, 0, MEM_RELEASE);
                }
                if self.title_q_raw != 0 {
                    super::super::super::queue_submit::release(self.title_q_raw, || 0);
                }
            }
        }
    }

    let mut num = 2usize;
    let mut pages = [0usize; 2];
    assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
    let (p, q) = (pages[0], pages[1]);
    let h = kernelx::test_page_home(p).expect("P home");
    let hq = kernelx::test_page_home(q).expect("Q home");
    let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
    assert_ne!(x, 0);
    let mut guard = Guard { pages, h, x, buf_raw: 0, title_q_raw: 0 };
    if !u.is_sparse(h) || !u.is_sparse(x) {
        return crate::gpu::recomp::runner::skip_test("P home or X did not land in sparse window");
    }

    // Map [P, Q] at their sparse homes and write distinct CPU payloads.
    assert_eq!(
        kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, PAGE_READWRITE, pages.as_mut_ptr()) as usize,
        h
    );
    std::ptr::write_volatile(h as *mut u32, PAT_P);
    std::ptr::write_volatile(hq as *mut u32, PAT_Q);

    // Pin H's pool tile with a real placed reserved buffer and upload P's bytes to GPU.
    let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
    let title_q: ID3D12CommandQueue = dev
        .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
        .expect("title queue");
    guard.title_q_raw = title_q.as_raw() as usize;

    let buf_desc = buffer_desc(TILE as u64);
    let mut placed_raw: *mut c_void = std::ptr::null_mut();
    let placed = place_buffer_in(
        &STATE,
        &FORGOTTEN,
        h,
        &buf_desc,
        D3D12_RESOURCE_STATE_COMMON.0 as u32,
        |d| {
            let mut res: Option<ID3D12Resource> = None;
            let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
            let raw = res?.into_raw();
            placed_raw = raw;
            Some((hr, raw))
        },
        |raw| {
            if !raw.is_null() {
                drop(ID3D12Resource::from_raw(raw));
            }
        },
    );
    assert!(placed.is_some() && !placed_raw.is_null(), "failed to pin placed buffer at H");
    guard.buf_raw = placed_raw as usize;
    let placed_buf = ID3D12Resource::from_raw_borrowed(&placed_raw).unwrap().clone();

    let tile_t = {
        let g = STATE.lock().unwrap();
        g.as_ref().and_then(|s| s.mapped.get(&h).map(|e| e.pool))
    }
    .expect("placed buffer must map H");
    assert_ne!(tile_t, LAZY, "placed buffer must materialize and pin H's tile");

    // Upload P's bytes at H into tile T and confirm GPU reads PAT_P through both H and placed_buf.
    let h_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| h + o).collect();
    assert_eq!(before_execute(&title_q, &h_pages, PAGE, None), PreparationOutcome::Ready);
    let (init_h, init_buf) = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.wait_for(s.value);
        let wi = s.window_index(h).unwrap();
        let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
        (read_global_res_u32(s, &wr, (h - wb) as u64), read_global_res_u32(s, &placed_buf, 0))
    };
    assert_eq!(init_h, PAT_P, "initial window H");
    assert_eq!(init_buf, PAT_P, "initial placed buffer");

    // Scatter [(X, P), (H, Q)]: X aliases T, then H is reused for Q in the same call.
    let addrs = [x as *mut c_void, h as *mut c_void];
    let mut scatter_pages = [p as u64, q as u64];
    match mode {
        ReusedHomeMode::AliasPending => {
            assert_eq!(
                kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), scatter_pages.as_mut_ptr()),
                1
            );
        }
        ReusedHomeMode::AliasSubmitted => {
            assert!(kernelx::test_scatter_with_hook(&addrs, &mut scatter_pages, |i| {
                if i == 0 {
                    let mut g = STATE.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    s.flush_pending();
                    s.wait_for(s.value);
                }
            }));
        }
        ReusedHomeMode::TileRefused => {
            assert!(kernelx::test_scatter_with_hook(&addrs, &mut scatter_pages, |i| {
                if i == 0 {
                    NO_TILES.with(|c| c.set(true));
                }
            }));
            NO_TILES.with(|c| c.set(false));
        }
    }

    // Upload Q's CPU bytes at H through a submit (flushes pending + parked first).
    assert_eq!(before_execute(&title_q, &h_pages, PAGE, None), PreparationOutcome::Ready);

    let (tile_x, tile_h, parked_h, kept_h, gpu_x, gpu_buf, gpu_h) = {
        let mut g = STATE.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.flush_pending();
        s.wait_for(s.value);
        let tile_x = s.mapped.get(&x).map(|e| e.pool);
        let tile_h = s.mapped.get(&h).map(|e| e.pool);
        let parked_h = s.parked.get(&h).copied();
        let kept_h = s.kept.get(&h).copied();

        let wi_x = s.window_index(x).unwrap();
        let (xb, xr) = (s.windows[wi_x].0, s.windows[wi_x].1.clone());
        let wi_h = s.window_index(h).unwrap();
        let (hb, hr) = (s.windows[wi_h].0, s.windows[wi_h].1.clone());

        let gpu_x = read_global_res_u32(s, &xr, (x - xb) as u64);
        let gpu_buf = read_global_res_u32(s, &placed_buf, 0);
        let gpu_h = read_global_res_u32(s, &hr, (h - hb) as u64);
        (tile_x, tile_h, parked_h, kept_h, gpu_x, gpu_buf, gpu_h)
    };

    assert_eq!(tile_x, Some(tile_t), "X must keep P's aliased pool tile T");

    match mode {
        ReusedHomeMode::AliasPending | ReusedHomeMode::AliasSubmitted => {
            assert!(
                tile_h.is_some() && tile_h != Some(tile_t),
                "H kept P's pool tile {tile_t:?} (tile_h={tile_h:?}) after reuse for Q"
            );
            assert_eq!(gpu_x, PAT_P, "uploading Q at H clobbered P's GPU bytes at X");
            assert_eq!(gpu_buf, PAT_P, "uploading Q at H clobbered P's GPU bytes in placed buffer");
            assert_eq!(gpu_h, PAT_Q, "window at H did not receive Q's GPU bytes");
        }
        ReusedHomeMode::TileRefused => {
            assert!(
                tile_h.is_none() && parked_h.is_none() && kept_h.is_none(),
                "refused tile at H left stale window mapping (mapped={tile_h:?}, parked={parked_h:?}, kept={kept_h:?})",
            );
            assert_eq!(gpu_h, 0, "refused tile at H still showed P's bytes ({gpu_h:#x}) as Q");
            assert_eq!(gpu_x, PAT_P, "X lost P's GPU bytes on tile refusal");
            assert_eq!(gpu_buf, PAT_P, "placed buffer lost P's GPU bytes on tile refusal");
        }
    }
}

#[test]
fn scatter_reusing_pinned_home_detaches_gpu_tile_when_alias_pending() {
    unsafe { run_reused_pinned_home_scatter(ReusedHomeMode::AliasPending) }
}

#[test]
fn scatter_reusing_pinned_home_detaches_gpu_tile_when_alias_submitted() {
    unsafe { run_reused_pinned_home_scatter(ReusedHomeMode::AliasSubmitted) }
}

#[test]
fn scatter_reusing_pinned_home_detaches_window_when_tile_refused() {
    unsafe { run_reused_pinned_home_scatter(ReusedHomeMode::TileRefused) }
}

/// After a page is mapped at its own sparse home (via mixed map + own-home unmap OR via the
/// consecutive at-home path), returning the same page keeps its GPU tile, whereas mapping a
/// foreign never-used page `q` at that home must detach the old GPU tile so `q` reads zeros
/// on the GPU instead of inheriting the previous owner's GPU bytes.
#[test]
fn foreign_page_at_unmapped_own_home_detaches_stale_gpu_tile() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }

        struct Guard {
            pages: [usize; 4],
            h0: usize,
            title_q_raw: usize,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    let _ = kernelx::MapTitlePhysicalPages(self.h0 as *mut c_void, 2, 0, PAGE_READWRITE, std::ptr::null_mut());
                    let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 4, self.pages.as_mut_ptr());
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }

        let mut num = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
        let (p0, p1, p2, q) = (pages[0], pages[1], pages[2], pages[3]);
        let h0 = kernelx::test_page_home(p0).expect("h0");
        let h1 = kernelx::test_page_home(p1).expect("h1");
        assert_eq!(h1, h0 + TILE);
        let mut guard = Guard { pages, h0, title_q_raw: 0 };
        if !u.is_sparse(h0) || !u.is_sparse(h1) {
            return crate::gpu::recomp::runner::skip_test("homes not in sparse window");
        }

        let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
        let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        guard.title_q_raw = title_q.as_raw() as usize;

        const GPU_PAT_MIXED: u32 = 0xD00D_F00D;
        const GPU_PAT_HOME: u32 = 0xCAFE_5678;

        // Part 1 (mixed path + own-home unmap): map [p2, p1] at H0 so p1 sits at its own home H1.
        let mut mixed = [p2, p1];
        assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, mixed.as_mut_ptr()) as usize, h0);
        let h1_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| h1 + o).collect();
        assert_eq!(before_execute(&title_q, &h1_pages, PAGE, None), PreparationOutcome::Ready);
        let tile_p1 = {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let wi = s.window_index(h1).unwrap();
            let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
            // Write directly to GPU without copy-back (UAV/target style; `sent` stays None).
            write_global_res_u32(s, &wr, (h1 - wb) as u64, GPU_PAT_MIXED);
            let got = read_global_res_u32(s, &wr, (h1 - wb) as u64);
            (s.mapped.get(&h1).map(|e| e.pool), got)
        };
        assert!(tile_p1.0.is_some());
        assert_eq!(tile_p1.1, GPU_PAT_MIXED);

        // Unmap [H0, H1]: own-home unmap leaves p1's GPU tile in `mapped[H1]`.
        assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, h0);

        // Same page p1 returning to H1 must keep its GPU tile and GPU bytes.
        let mut mixed_again = [p2, p1];
        assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, mixed_again.as_mut_ptr()) as usize, h0);
        assert_eq!(before_execute(&title_q, &h1_pages, PAGE, None), PreparationOutcome::Ready);
        let (tile_same, gpu_same) = {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let wi = s.window_index(h1).unwrap();
            let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
            (s.mapped.get(&h1).map(|e| e.pool), read_global_res_u32(s, &wr, (h1 - wb) as u64))
        };
        assert_eq!(tile_same, tile_p1.0, "same page returning to own home H1 should keep its tile");
        assert_eq!(gpu_same, GPU_PAT_MIXED, "same page returning to own home H1 lost its GPU bytes");

        // Unmap again, then map foreign never-used page `q` at H1.
        assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, h0);
        let mut one_q = [q];
        assert_eq!(kernelx::MapTitlePhysicalPages(h1 as *mut c_void, 1, 0, PAGE_READWRITE, one_q.as_mut_ptr()) as usize, h1);
        assert_eq!(before_execute(&title_q, &h1_pages, PAGE, None), PreparationOutcome::Ready);
        let gpu_q_h1 = {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let wi = s.window_index(h1).unwrap();
            let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
            read_global_res_u32(s, &wr, (h1 - wb) as u64)
        };
        assert_eq!(
            gpu_q_h1, 0,
            "foreign never-used page q at unmapped own home H1 inherited p1's stale GPU bytes ({gpu_q_h1:#x})"
        );

        // Part 2 (consecutive at-home path): map p0 at its own home H0, write GPU bytes, then
        // install foreign never-used page q at H0 (after unmapping q from H1).
        assert_eq!(kernelx::MapTitlePhysicalPages(h1 as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, h1);
        let mut one_p0 = [p0];
        assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_p0.as_mut_ptr()) as usize, h0);
        let h0_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| h0 + o).collect();
        assert_eq!(before_execute(&title_q, &h0_pages, PAGE, None), PreparationOutcome::Ready);
        let gpu_p0 = {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let wi = s.window_index(h0).unwrap();
            let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
            write_global_res_u32(s, &wr, (h0 - wb) as u64, GPU_PAT_HOME);
            read_global_res_u32(s, &wr, (h0 - wb) as u64)
        };
        assert_eq!(gpu_p0, GPU_PAT_HOME);

        let mut one_q2 = [q];
        assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 1, 0, PAGE_READWRITE, one_q2.as_mut_ptr()) as usize, h0);
        assert_eq!(before_execute(&title_q, &h0_pages, PAGE, None), PreparationOutcome::Ready);
        let gpu_q_h0 = {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            let wi = s.window_index(h0).unwrap();
            let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
            read_global_res_u32(s, &wr, (h0 - wb) as u64)
        };
        assert_eq!(
            gpu_q_h0, 0,
            "foreign never-used page q at consecutive-mapped home H0 inherited p0's stale GPU bytes ({gpu_q_h0:#x})"
        );
        // Note: because H0 is p0's only CPU storage, installing foreign page `q` directly at
        // H0 overwrote H0's CPU bytes with zeros (known one-storage behavior, Appendix B O4).
        assert_eq!(std::ptr::read_volatile(h0 as *const u32), 0);
    }
}

/// Scatter `[(X, P), (H, Q)]` when Q is ALREADY mapped and written at a sparse address Y
/// (hitting `move_away`'s detach site) and when `UCL_SPARSE_LAZY_CPU=1` is enabled with
/// never-used Q (hitting the lazy `map_pages` detach site): H must detach from P's pinned
/// tile T in both cases so X and the placed buffer keep P's bytes.
#[test]
fn scatter_moving_mapped_or_lazy_page_onto_gone_home_detaches_gpu_tile() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }

        struct Guard {
            pages: [usize; 2],
            h: usize,
            x: usize,
            y: usize,
            buf_raw: usize,
            title_q_raw: usize,
            restore_sparse_cpu: bool,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if self.restore_sparse_cpu {
                    kernelx::lazy::set_sparse_cpu_for_tests(None);
                }
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    if self.buf_raw != 0 {
                        forget_buffer(self.buf_raw);
                        drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                    }
                    let addrs = [self.h as *mut c_void, self.x as *mut c_void, self.y as *mut c_void];
                    let _ = kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), addrs.len(), std::ptr::null_mut());
                    let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, self.pages.as_mut_ptr());
                    if self.x != 0 {
                        let _ = kernelx::VirtualFree(self.x as *mut c_void, 0, MEM_RELEASE);
                    }
                    if self.y != 0 {
                        let _ = kernelx::VirtualFree(self.y as *mut c_void, 0, MEM_RELEASE);
                    }
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }

        for lazy_mode in [false, true] {
            let mut num = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let (p, q) = (pages[0], pages[1]);
            let h = kernelx::test_page_home(p).expect("P home");
            let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let y = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert!(x != 0 && y != 0);
            let mut guard = Guard { pages, h, x, y, buf_raw: 0, title_q_raw: 0, restore_sparse_cpu: false };
            if !u.is_sparse(h) || !u.is_sparse(x) || !u.is_sparse(y) {
                return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
            }

            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;

            // Flush any parked tiles from earlier tests before mapping at `x`/`h` so `alias_physical_tile`
            // does not encounter a stale parked tile at a reused virtual address.
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            if lazy_mode {
                guard.restore_sparse_cpu = true;
                kernelx::lazy::set_sparse_cpu_for_tests(Some(true));
                // Map P at home H lazily so H carries `sparse` mark (enters `gone` on move).
                let mut one_p = [p];
                assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, h);
            } else {
                const PAT_P: u32 = 0x1234_5678;
                const PAT_Q: u32 = 0x9ABC_DEF0;
                let mut one_p = [p];
                assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, h);
                std::ptr::write_volatile(h as *mut u32, PAT_P);
                // Map Q at Y and write PAT_Q so Q is in `away.page` -> hits `move_away`.
                let mut one_q = [q];
                assert_eq!(kernelx::MapTitlePhysicalPages(y as *mut c_void, 1, 0, PAGE_READWRITE, one_q.as_mut_ptr()) as usize, y);
                std::ptr::write_volatile(y as *mut u32, PAT_Q);
            }

            // Pin H's tile T via a placed buffer.
            let buf_desc = buffer_desc(TILE as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                h,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |d| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;

            let tile_t = {
                let g = STATE.lock().unwrap();
                g.as_ref().and_then(|s| s.mapped.get(&h).map(|e| e.pool))
            }
            .expect("pinned tile at H");
            assert_ne!(tile_t, LAZY);

            // Scatter [(X, P), (H, Q)].
            let addrs = [x as *mut c_void, h as *mut c_void];
            let mut sp = [p as u64, q as u64];
            assert_eq!(kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);

            let (tile_x, tile_h) = {
                let g = STATE.lock().unwrap();
                let s = g.as_ref().unwrap();
                (s.mapped.get(&x).map(|e| e.pool), s.mapped.get(&h).map(|e| e.pool))
            };
            assert_eq!(tile_x, Some(tile_t), "lazy={lazy_mode}: X must keep P's pinned tile T");
            assert!(
                tile_h.is_some() && tile_h != Some(tile_t),
                "lazy={lazy_mode}: H kept P's pinned tile {tile_t:?} (tile_h={tile_h:?})"
            );
            drop(guard);
        }
    }
}

/// All five non-at-home paths that can map a physical page at its own sparse home
/// (`move_away` lazy alias, `move_away` eager copy, mixed map lazy, mixed map copied from
/// cold home, mixed map eager fresh) must record the home in `own_home_tiles` so that
/// unmapping it and placing a foreign never-used page there detaches the stale GPU tile.
#[test]
fn own_home_tile_tracking_covers_all_five_mixed_and_move_paths() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    #[derive(Clone, Copy, Debug)]
    enum HomePath {
        MoveLazy,
        MoveEager,
        MixedLazy,
        MixedCopied,
        MixedFresh,
    }

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }

        struct Guard {
            pages: [usize; 4],
            h0: usize,
            x: usize,
            buf_raw: usize,
            title_q_raw: usize,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                kernelx::lazy::set_sparse_cpu_for_tests(None);
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    if self.buf_raw != 0 {
                        forget_buffer(self.buf_raw);
                        drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                    }
                    if self.h0 != 0 {
                        let _ = kernelx::MapTitlePhysicalPages(self.h0 as *mut c_void, 2, 0, PAGE_READWRITE, std::ptr::null_mut());
                    }
                    if self.x != 0 {
                        let _ = kernelx::MapTitlePhysicalPages(self.x as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut());
                    }
                    let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 4, self.pages.as_mut_ptr());
                    if self.x != 0 {
                        let _ = kernelx::VirtualFree(self.x as *mut c_void, 0, MEM_RELEASE);
                    }
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }

        const GPU_PAT: u32 = 0xD00D_F00D;
        for mode in [HomePath::MoveLazy, HomePath::MoveEager, HomePath::MixedLazy, HomePath::MixedCopied, HomePath::MixedFresh] {
            let mut num = 4usize;
            let mut pages = [0usize; 4];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let (p0, p1, p2, q) = (pages[0], pages[1], pages[2], pages[3]);
            let h0 = kernelx::test_page_home(p0).expect("h0");
            let h1 = kernelx::test_page_home(p1).expect("h1");
            assert_eq!(h1, h0 + TILE);
            let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert_ne!(x, 0);
            let mut guard = Guard { pages, h0, x, buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(h0) || !u.is_sparse(h1) || !u.is_sparse(x) {
                return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
            }

            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            match mode {
                HomePath::MoveLazy => {
                    kernelx::lazy::set_sparse_cpu_for_tests(Some(true));
                    let mut one = [p1];
                    assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one.as_mut_ptr()) as usize, x);
                    // Pin `x`'s GPU tile so `move_away`'s lazy alias branch succeeds when moving p1 to H1.
                    let buf_desc = buffer_desc(TILE as u64);
                    let mut placed_raw: *mut c_void = std::ptr::null_mut();
                    let placed = place_buffer_in(
                        &STATE,
                        &FORGOTTEN,
                        x,
                        &buf_desc,
                        D3D12_RESOURCE_STATE_COMMON.0 as u32,
                        |d| {
                            let mut res: Option<ID3D12Resource> = None;
                            let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                            let raw = res?.into_raw();
                            placed_raw = raw;
                            Some((hr, raw))
                        },
                        |raw| {
                            if !raw.is_null() {
                                drop(ID3D12Resource::from_raw(raw));
                            }
                        },
                    );
                    assert!(placed.is_some() && !placed_raw.is_null());
                    guard.buf_raw = placed_raw as usize;
                }
                HomePath::MoveEager => {
                    kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
                    let mut one = [p1];
                    assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one.as_mut_ptr()) as usize, x);
                    // Dirty offset 0x1000 so chunk 0 stays zero (`sent[0] == None`).
                    std::ptr::write_volatile((x + PAGE) as *mut u32, 0x1111_2222);
                }
                HomePath::MixedLazy => {
                    kernelx::lazy::set_sparse_cpu_for_tests(Some(true));
                }
                HomePath::MixedCopied => {
                    kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
                    let mut one = [p1];
                    assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one.as_mut_ptr()) as usize, x);
                    // Write offset 0x1000 and unmap so H1 is cold committed storage with chunk 0 == 0.
                    std::ptr::write_volatile((x + PAGE) as *mut u32, 0x3333_4444);
                    assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, x);
                }
                HomePath::MixedFresh => {
                    kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
                }
            }

            // Map [p2, p1] at H0 so p1 lands at its own sparse home H1 via the tested branch.
            let mut mixed = [p2, p1];
            assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, mixed.as_mut_ptr()) as usize, h0);
            // Release any pinning buffer from MoveLazy so H1's tile can be cleanly unparked/reused after detach.
            if guard.buf_raw != 0 {
                let raw = std::mem::replace(&mut guard.buf_raw, 0);
                forget_buffer(raw);
                drop(ID3D12Resource::from_raw(raw as *mut c_void));
            }

            let h1_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| h1 + o).collect();
            assert_eq!(before_execute(&title_q, &h1_pages, PAGE, None), PreparationOutcome::Ready);
            {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let wi = s.window_index(h1).unwrap();
                let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
                write_global_res_u32(s, &wr, (h1 - wb) as u64, GPU_PAT);
                assert_eq!(read_global_res_u32(s, &wr, (h1 - wb) as u64), GPU_PAT);
            }

            // Unmap [H0, H1], then map foreign never-used page `q` at H1: stale GPU bytes at offset 0 must clear.
            assert_eq!(kernelx::MapTitlePhysicalPages(h0 as *mut c_void, 2, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, h0);
            kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
            let mut one_q = [q];
            assert_eq!(kernelx::MapTitlePhysicalPages(h1 as *mut c_void, 1, 0, PAGE_READWRITE, one_q.as_mut_ptr()) as usize, h1);
            assert_eq!(before_execute(&title_q, &h1_pages, PAGE, None), PreparationOutcome::Ready);
            let gpu_q = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let wi = s.window_index(h1).unwrap();
                let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
                read_global_res_u32(s, &wr, (h1 - wb) as u64)
            };
            assert_eq!(
                gpu_q, 0,
                "mode={mode:?}: foreign never-used page q at unmapped own home H1 inherited stale GPU bytes ({gpu_q:#x})"
            );
            drop(guard);
        }
    }
}

/// Reusing a parked/kept tile in `ensure_mapped` (or `new_mirror`) for a different page must
/// call `forget_tile_phys_home(tile)` so the previous page cannot alias back onto that same
/// pool tile when mapped elsewhere, while the same page returning to an empty `X` still aliases
/// its kept tile.
#[test]
fn reusing_kept_tile_for_another_page_forgets_phys_home_index() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }

        struct Guard {
            pages: Vec<usize>,
            vas: Vec<usize>,
            buf_raw: usize,
            title_q_raw: usize,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    if self.buf_raw != 0 {
                        forget_buffer(self.buf_raw);
                        drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                    }
                    for &va in &self.vas {
                        if va != 0 {
                            let _ = kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut());
                        }
                    }
                    if !self.pages.is_empty() {
                        let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                    }
                    for &va in &self.vas {
                        if va != 0 {
                            let _ = kernelx::VirtualFree(va as *mut c_void, 0, MEM_RELEASE);
                        }
                    }
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }
        struct LazyGuard;
        impl Drop for LazyGuard {
            fn drop(&mut self) {
                kernelx::lazy::set_sparse_cpu_for_tests(None);
            }
        }

        kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
        let _lazy_guard = LazyGuard;
        const PAT_P: u32 = 0x1111_2222;
        const PAT_R: u32 = 0x3333_4444;

        for r_used in [true, false] {
            let mut num = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let (p, r) = (pages[0], pages[1]);
            let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let y = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert!(x != 0 && y != 0);
            let mut guard = Guard { pages: pages.to_vec(), vas: vec![x, y], buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(x) || !u.is_sparse(y) {
                return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
            }

            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            // Map P at X with PAT_P, submit, and place buffer B over X to pin tile T.
            let mut one_p = [p];
            assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, x);
            std::ptr::write_volatile(x as *mut u32, PAT_P);
            let x_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| x + o).collect();
            assert_eq!(before_execute(&title_q, &x_pages, PAGE, None), PreparationOutcome::Ready);

            let buf_desc = buffer_desc(TILE as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                x,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |d| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;
            let tile_t = STATE.lock().unwrap().as_ref().unwrap().mapped[&x].pool;

            if r_used {
                let hr = kernelx::test_page_home(r).expect("R home");
                let mut one_r = [r];
                assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_r.as_mut_ptr()) as usize, hr);
                std::ptr::write_volatile(hr as *mut u32, PAT_R);
            }

            // Scatter `[(X, R), (Y, P)]`: R takes X's kept tile T (clearing it), so P at Y
            // must NOT alias T through `phys_home_tile[HP]`.
            let addrs = [x as *mut c_void, y as *mut c_void];
            let mut sp = [r as u64, p as u64];
            assert_eq!(kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);

            let mut both_pages = x_pages.clone();
            both_pages.extend((0..TILE).step_by(PAGE).map(|o| y + o));
            assert_eq!(before_execute(&title_q, &both_pages, PAGE, None), PreparationOutcome::Ready);

            let (tile_x, tile_y, gpu_x, gpu_y, gpu_buf) = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let wix = s.window_index(x).unwrap();
                let (wbx, wrx) = (s.windows[wix].0, s.windows[wix].1.clone());
                let wiy = s.window_index(y).unwrap();
                let (wby, wry) = (s.windows[wiy].0, s.windows[wiy].1.clone());
                let buf_ref = ID3D12Resource::from_raw_borrowed(&(placed_raw as *mut c_void)).unwrap().clone();
                (
                    s.mapped.get(&x).map(|e| e.pool),
                    s.mapped.get(&y).map(|e| e.pool),
                    read_global_res_u32(s, &wrx, (x - wbx) as u64),
                    read_global_res_u32(s, &wry, (y - wby) as u64),
                    read_global_res_u32(s, &buf_ref, 0),
                )
            };
            assert_eq!(tile_x, Some(tile_t), "r_used={r_used}: X should reuse its pinned kept tile T");
            assert!(
                tile_y.is_some() && tile_y != Some(tile_t),
                "r_used={r_used}: P at Y aliased R's reused tile {tile_t:?} (tile_y={tile_y:?})"
            );
            let expected_r = if r_used { PAT_R } else { 0 };
            assert_eq!(gpu_x, expected_r, "r_used={r_used}: GPU bytes at X corrupted by P");
            assert_eq!(gpu_buf, expected_r, "r_used={r_used}: GPU bytes in buffer over X corrupted by P");
            assert_eq!(gpu_y, PAT_P, "r_used={r_used}: GPU bytes at Y corrupted by R");
            drop(guard);
        }

        // Preservation check: P unmapped from X (X left empty) and mapped back to X still aliases T.
        let mut num = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
        let p = pages[0];
        let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
        assert_ne!(x, 0);
        let mut guard = Guard { pages: pages.to_vec(), vas: vec![x], buf_raw: 0, title_q_raw: 0 };
        if !u.is_sparse(x) {
            return crate::gpu::recomp::runner::skip_test("address not in sparse window");
        }
        let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
        let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        guard.title_q_raw = title_q.as_raw() as usize;
        assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

        let mut one_p = [p];
        assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, x);
        std::ptr::write_volatile(x as *mut u32, PAT_P);
        let x_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| x + o).collect();
        assert_eq!(before_execute(&title_q, &x_pages, PAGE, None), PreparationOutcome::Ready);

        let buf_desc = buffer_desc(TILE as u64);
        let mut placed_raw: *mut c_void = std::ptr::null_mut();
        let placed = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            x,
            &buf_desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |d| {
                let mut res: Option<ID3D12Resource> = None;
                let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                let raw = res?.into_raw();
                placed_raw = raw;
                Some((hr, raw))
            },
            |raw| {
                if !raw.is_null() {
                    drop(ID3D12Resource::from_raw(raw));
                }
            },
        );
        assert!(placed.is_some() && !placed_raw.is_null());
        guard.buf_raw = placed_raw as usize;
        let tile_t = STATE.lock().unwrap().as_ref().unwrap().mapped[&x].pool;

        // Unmap P from X (goes home, X left empty), then map P back to X.
        assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut()) as usize, x);
        assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, x);
        assert_eq!(
            STATE.lock().unwrap().as_ref().unwrap().mapped.get(&x).map(|e| e.pool),
            Some(tile_t),
            "same page P returning to empty X must still alias kept tile T"
        );
        drop(guard);

        // Unit check for `new_mirror`'s `reuse_existing` branch forgetting `phys_home_tile`.
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        v.commit(0, 1);
        let (w, c) = (v.w, v.c);
        v.s.link_mirror(w, c);
        assert!(v.s.new_mirror(w, c, 0, MirrorForce::Asked));
        let m_tile = v.s.mapped[&w].pool;
        *v.s.pinned.entry(m_tile).or_default() += 1;
        v.s.set_tile_phys_home(0xBEEF_0000, m_tile, w);
        v.s.drop_mirror(w);
        assert_eq!(v.s.parked.get(&w), Some(&m_tile));
        v.s.link_mirror(w, c);
        assert!(v.s.new_mirror(w, c, 0, MirrorForce::Asked));
        assert!(
            !v.s.phys_home_tile.contains_key(&0xBEEF_0000),
            "new_mirror reuse_existing did not forget stale phys_home_tile entry"
        );
        v.s.pinned.remove(&m_tile);
    }
}

/// Dropping an unmarked physical page via `VirtualFree(MEM_DECOMMIT)` or `VirtualFree(MEM_RELEASE)`
/// must clear its stale `phys_home_tile` index so a later lazy mapping does not alias the old
/// pinned pool tile with stale GPU bytes, whereas dropping a lazily marked (never CPU-written)
/// mapping preserves the index.
#[test]
fn dropped_unmarked_page_forgets_phys_home_tile_index_on_decommit_and_release() {
    use super::super::super::super::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }
        struct LazyGuard;
        impl Drop for LazyGuard {
            fn drop(&mut self) {
                kernelx::lazy::set_sparse_cpu_for_tests(None);
            }
        }
        struct CaseGuard {
            pages: Vec<usize>,
            vas: Vec<usize>,
            buf_raw: usize,
            title_q_raw: usize,
        }
        impl Drop for CaseGuard {
            fn drop(&mut self) {
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    if self.buf_raw != 0 {
                        forget_buffer(self.buf_raw);
                        drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                    }
                    for &va in &self.vas {
                        if va != 0 {
                            let _ = kernelx::VirtualFree(va as *mut c_void, 0, MEM_RELEASE);
                        }
                    }
                    if !self.pages.is_empty() {
                        let _ = kernelx::FreeTitlePhysicalPages(
                            std::ptr::null_mut(),
                            self.pages.len(),
                            self.pages.as_mut_ptr(),
                        );
                    }
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }

        kernelx::lazy::set_sparse_cpu_for_tests(Some(true));
        let _lazy_guard = LazyGuard;

        for do_release in [false, true] {
            let mut num = 1usize;
            let mut pages = [0usize; 1];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let p = pages[0];
            let home = kernelx::test_page_home(p).expect("page home");
            let a = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let c = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let d = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert!(a != 0 && c != 0 && d != 0);
            let mut guard = CaseGuard { pages: pages.to_vec(), vas: vec![a, c, d], buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(a) || !u.is_sparse(c) || !u.is_sparse(d) {
                return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
            }

            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            // 1) Map P at A, write non-zero pattern across every 4 KiB page, pin tile T with a buffer, submit.
            let mut one_p = [p];
            assert_eq!(kernelx::MapTitlePhysicalPages(a as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, a);
            const OLD_PAT: u32 = 0x55AA_1234;
            for off in (0..TILE).step_by(PAGE) {
                std::ptr::write_volatile((a + off) as *mut u32, OLD_PAT);
            }
            let a_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| a + o).collect();
            assert_eq!(before_execute(&title_q, &a_pages, PAGE, None), PreparationOutcome::Ready);

            let buf_desc = buffer_desc(TILE as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                a,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |desc| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;
            let tile_t = STATE.lock().unwrap().as_ref().unwrap().mapped[&a].pool;

            // 2) Move P to C: aliases tile T and indexes `phys_home_tile[home] = T`.
            assert_eq!(kernelx::MapTitlePhysicalPages(c as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, c);
            {
                let g = STATE.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert_eq!(s.mapped.get(&c).map(|e| e.pool), Some(tile_t));
                assert!(s.phys_home_tile.contains_key(&home));
            }

            // 3) Drop unmarked P at C via whole MEM_DECOMMIT or MEM_RELEASE.
            if do_release {
                assert_eq!(kernelx::VirtualFree(c as *mut c_void, 0, MEM_RELEASE), 1);
                guard.vas[1] = 0;
            } else {
                assert_eq!(kernelx::VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 1);
            }
            assert!(
                !STATE.lock().unwrap().as_ref().unwrap().phys_home_tile.contains_key(&home),
                "do_release={do_release}: stale phys_home_tile entry survived drop of unmarked page"
            );

            // 4) Map P at D lazily, write one word at D+64 (leaving D+0 and D+0x1000 zero), submit.
            assert_eq!(kernelx::MapTitlePhysicalPages(d as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, d);
            std::ptr::write_volatile((d + 64) as *mut u32, 0xCAFE_BABE);
            let d_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| d + o).collect();
            assert_eq!(before_execute(&title_q, &d_pages, PAGE, None), PreparationOutcome::Ready);

            let (tile_d, gpu_d0, gpu_d4k) = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let wi = s.window_index(d).unwrap();
                let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
                (
                    s.mapped.get(&d).map(|e| e.pool),
                    read_global_res_u32(s, &wr, (d - wb) as u64),
                    read_global_res_u32(s, &wr, (d + PAGE - wb) as u64),
                )
            };
            assert_ne!(tile_d, Some(tile_t), "do_release={do_release}: D aliased stale pinned tile T");
            assert_eq!(gpu_d0, 0, "do_release={do_release}: stale GPU bytes leaked into zero chunk at D+0");
            assert_eq!(gpu_d4k, 0, "do_release={do_release}: stale GPU bytes leaked into zero chunk at D+4K");
            drop(guard);
        }

        // Counter-check: dropping a *lazily marked* (never CPU-written) mapping on release must
        // NOT clear `phys_home_tile` so GPU-only data in the aliased tile is preserved.
        let mut num = 1usize;
        let mut pages = [0usize; 1];
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
        let p = pages[0];
        let home = kernelx::test_page_home(p).expect("page home");
        let a = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
        let c = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
        assert!(a != 0 && c != 0);
        let mut guard = CaseGuard { pages: pages.to_vec(), vas: vec![a, c], buf_raw: 0, title_q_raw: 0 };
        if !u.is_sparse(a) || !u.is_sparse(c) {
            return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
        }
        let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
        let mut one_p = [p];
        // Map P at A without CPU write, pin tile T at A, move lazily to C (still marked!).
        assert_eq!(kernelx::MapTitlePhysicalPages(a as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, a);
        let buf_desc = buffer_desc(TILE as u64);
        let mut placed_raw: *mut c_void = std::ptr::null_mut();
        let placed = place_buffer_in(
            &STATE,
            &FORGOTTEN,
            a,
            &buf_desc,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
            |desc| {
                let mut res: Option<ID3D12Resource> = None;
                let hr = dev.CreateReservedResource(desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                let raw = res?.into_raw();
                placed_raw = raw;
                Some((hr, raw))
            },
            |raw| {
                if !raw.is_null() {
                    drop(ID3D12Resource::from_raw(raw));
                }
            },
        );
        assert!(placed.is_some() && !placed_raw.is_null());
        guard.buf_raw = placed_raw as usize;
        assert_eq!(kernelx::MapTitlePhysicalPages(c as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, c);
        assert!(kernelx::lazy::sparse_is_marked(c), "C must remain lazily marked");
        assert!(STATE.lock().unwrap().as_ref().unwrap().phys_home_tile.contains_key(&home));
        assert_eq!(kernelx::VirtualFree(c as *mut c_void, 0, MEM_RELEASE), 1);
        guard.vas[1] = 0;
        assert!(
            STATE.lock().unwrap().as_ref().unwrap().phys_home_tile.contains_key(&home),
            "releasing a lazily marked mapping must preserve phys_home_tile for GPU-only data"
        );
        drop(guard);

        // Multi-page run coalescing with a gap: allocate 4 contiguous pages p0..p3, pin all 4
        // tiles over A, move [p0, p2, p3] to C and [p1] to E, then drop C via MEM_DECOMMIT or
        // MEM_RELEASE. Both runs ([h0] and [h2, h3]) must be cleared from `phys_home_tile`
        // while the untouched neighbor h1 remains indexed.
        for do_release in [false, true] {
            let mut num = 4usize;
            let mut p = [0usize; 4];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, p.as_mut_ptr()), 1);
            let h: [usize; 4] = std::array::from_fn(|i| kernelx::test_page_home(p[i]).expect("page home"));
            for i in 0..4usize {
                assert_eq!(h[i], h[0] + i * TILE, "expected contiguous homes for 4-page allocation");
            }
            let a = kernelx::VirtualAlloc(std::ptr::null(), 4 * TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let c = kernelx::VirtualAlloc(std::ptr::null(), 3 * TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let e = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert!(a != 0 && c != 0 && e != 0);
            let mut guard = CaseGuard { pages: p.to_vec(), vas: vec![a, c, e], buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(a) || !u.is_sparse(c) || !u.is_sparse(e) {
                return crate::gpu::recomp::runner::skip_test("addresses not in sparse window");
            }

            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            assert_eq!(kernelx::MapTitlePhysicalPages(a as *mut c_void, 4, 0, PAGE_READWRITE, p.as_mut_ptr()) as usize, a);
            for i in 0..4usize {
                std::ptr::write_volatile((a + i * TILE) as *mut u32, 0xA400_0000 | i as u32);
            }
            let buf_desc = buffer_desc((4 * TILE) as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                a,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |desc| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;

            let mut drop_pages = [p[0], p[2], p[3]];
            let mut keep_page = [p[1]];
            assert_eq!(kernelx::MapTitlePhysicalPages(c as *mut c_void, 3, 0, PAGE_READWRITE, drop_pages.as_mut_ptr()) as usize, c);
            assert_eq!(kernelx::MapTitlePhysicalPages(e as *mut c_void, 1, 0, PAGE_READWRITE, keep_page.as_mut_ptr()) as usize, e);
            {
                let g = STATE.lock().unwrap();
                let s = g.as_ref().unwrap();
                for i in 0..4usize {
                    assert!(s.phys_home_tile.contains_key(&h[i]), "do_release={do_release}: home {i} missing before drop");
                }
            }
            for i in 0..3usize {
                assert!(!kernelx::lazy::sparse_is_marked(c + i * TILE), "do_release={do_release}: C+{i} should be unmarked");
            }

            if do_release {
                assert_eq!(kernelx::VirtualFree(c as *mut c_void, 0, MEM_RELEASE), 1);
                guard.vas[1] = 0;
            } else {
                assert_eq!(kernelx::VirtualFree(c as *mut c_void, 3 * TILE, MEM_DECOMMIT), 1);
            }
            {
                let g = STATE.lock().unwrap();
                let s = g.as_ref().unwrap();
                assert!(!s.phys_home_tile.contains_key(&h[0]), "do_release={do_release}: first run h[0] survived");
                assert!(s.phys_home_tile.contains_key(&h[1]), "do_release={do_release}: neighbor h[1] was cleared");
                assert!(!s.phys_home_tile.contains_key(&h[2]), "do_release={do_release}: second run h[2] survived");
                assert!(!s.phys_home_tile.contains_key(&h[3]), "do_release={do_release}: coalesced tail h[3] survived");
            }
            drop(guard);
        }
    }
}

/// `copy_and_move_in` keeps `STATE` held continuously across the 64 KiB CPU copy and
/// `State::retarget`, so a concurrent `copy_back` landing thread (raising `waiting`) never
/// slips between the copy and the retarget and its bytes land at `to`; `moved_in` retargets a
/// tile linked over `from` after an earlier `SOURCES` look.
#[test]
fn copy_and_move_in_holds_state_across_copy_and_retarget_so_landing_survives() {
    use std::sync::atomic::AtomicUsize;

    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        v.commit(0, 2);
        v.write(0, 1, 77);
        let (w, c0, c1) = (v.w, v.c, v.c + TILE);
        v.s.asks.push(w);
        v.submit(&[]);
        assert_eq!(v.s.mirror_src.get(&w), Some(&c0));
        assert_eq!(v.s.mapped[&w].src, c0);
        let gen = v.s.mapped[&w].gen;
        let orig_patch = std::slice::from_raw_parts((c0 + 0x200) as *const u8, 64).to_vec();

        let md = std::mem::ManuallyDrop::new(v);
        let (s, dev, buf, title, w_base, c_base) = (
            std::ptr::read(&md.s),
            std::ptr::read(&md.dev),
            std::ptr::read(&md.buf),
            std::ptr::read(&md.title),
            md.w,
            md.c,
        );
        struct Cleanup(ID3D12Device, ID3D12Resource, ID3D12CommandQueue, usize, usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                use windows_sys::Win32::System::Memory::MEM_RELEASE;
                unsafe {
                    let _ = (&self.0, &self.1);
                    super::super::super::queue_submit::release(self.2.as_raw() as usize, || 0);
                    crate::hle::kernelx::mirrors::released(self.4);
                    crate::hle::kernelx::mirrors::released(self.3);
                    VirtualFree(self.4 as *mut c_void, 0, MEM_RELEASE);
                    VirtualFree(self.3 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup(dev, buf, title, w_base, c_base);

        let state_lock = Arc::new(Mutex::new(Some(s)));
        let waiting = Arc::new(AtomicUsize::new(0));
        let lander_handle: std::cell::RefCell<Option<std::thread::JoinHandle<Option<usize>>>> =
            std::cell::RefCell::new(None);
        let patch_bytes = [0x5Eu8; 64];

        copy_and_move_in(&state_lock, &waiting, c1, true, || {
            // `state_lock` must be held by the current thread during the 64 KiB copy.
            assert!(
                state_lock.try_lock().is_err(),
                "state_lock must remain held during copy_nonoverlapping"
            );
            std::ptr::copy_nonoverlapping(c0 as *const u8, c1 as *mut u8, TILE);

            // Spawn a concurrent landing thread that raises `waiting` (so an accidental drop +
            // retake via `lock_in_turn` yields to it), locks `state_lock`, records
            // `mirror_src[w]`, and lands `patch_bytes` via `copy_back`.
            let sl = Arc::clone(&state_lock);
            let wt = Arc::clone(&waiting);
            let h = std::thread::spawn(move || {
                wt.fetch_add(1, Ordering::AcqRel);
                let mut g = sl.lock().unwrap();
                let s = g.as_mut().unwrap();
                let seen_src = s.mirror_src.get(&w).copied();
                let mut buf = patch_bytes;
                s.copy_back(buf.as_mut_ptr(), w + 0x200, 0, buf.len(), gen, true);
                drop(g);
                wt.fetch_sub(1, Ordering::AcqRel);
                seen_src
            });
            let t0 = std::time::Instant::now();
            while waiting.load(Ordering::Acquire) == 0 {
                assert!(t0.elapsed() < std::time::Duration::from_secs(5));
                std::thread::yield_now();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            *lander_handle.borrow_mut() = Some(h);
            (c0, vec![w])
        });

        let seen_src = lander_handle.into_inner().unwrap().join().unwrap();
        assert_eq!(seen_src, Some(c1), "landing thread must not acquire STATE before retarget updates mirror_src");
        assert_eq!(
            std::slice::from_raw_parts((c1 + 0x200) as *const u8, 64),
            &patch_bytes[..],
            "concurrent landing must land at destination c1"
        );
        assert_eq!(
            std::slice::from_raw_parts((c0 + 0x200) as *const u8, 64),
            &orig_patch[..],
            "old source c0 must not receive post-copy landing"
        );
        {
            let mut g = state_lock.lock().unwrap();
            let s = g.as_mut().unwrap();
            assert_eq!(s.mirror_src.get(&w), Some(&c1));
            assert_eq!(s.mapped[&w].src, c1);
            s.wait_for(s.value);
        }
        drop(state_lock.lock().unwrap().take());
    }
}

/// Without page views: a kept GPU-view tile `w1` whose initial window mapping is still in
/// `pending` must NOT lose its pending mapping when `buffer_tiles(w1, 2 * TILE)` reuses `w1`
/// and then allocates a fresh pool heap (flushing `pending`) for `w2`; and a kept tile whose
/// mapping was already sent must NOT be pushed back into `pending`.
#[test]
fn buffer_tiles_preserves_unsent_pending_mapping_when_reused_tile_triggers_new_heap() {
    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        assert!(v.s.page_views.is_none());
        v.commit(0, 2);
        let (w1, c1) = (v.w, v.c);
        std::ptr::write_bytes(c1 as *mut u8, 0x5B, TILE);

        // 1) Allocate fresh pool tile for `w1` (queued in `pending`, not yet flushed), pin it,
        //    decommit `c1` and run `flush_parked` so `w1` sits in `kept` while still in `pending`.
        let first = v.s.buffer_tiles(w1, TILE);
        assert_eq!(first.len(), 1);
        let p1 = first[0].1;
        *v.s.pinned.entry(p1).or_default() += 1;
        assert!(v.s.pending.contains(&w1), "fresh buffer tile mapping must start in pending");

        v.s.source_decommitted_in(c1, TILE);
        assert_eq!(v.s.parked.get(&w1), Some(&p1));
        let _ = v.s.flush_parked();
        assert_eq!(v.s.kept.get(&w1), Some(&p1), "pinned tile must move to kept");
        assert!(v.s.pending.contains(&w1), "unsent mapping must stay pending while kept");

        // 2) Empty free/cooling/retired pools so taking `w2` triggers `flush_pending` + CreateHeap.
        v.s.free.clear();
        v.s.cooling.clear();
        v.s.retired.clear();
        let got = v.s.buffer_tiles(w1, 2 * TILE);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], (w1, p1));
        assert!(v.s.pending.contains(&w1), "reused tile's unsent pending mapping must not be dropped");

        // 3) One submit flushes `pending` and uploads `c1`: GPU reads `0x5B` through window at `w1`.
        v.submit(&[]);
        assert!(v.s.pending.is_empty());
        assert!(
            v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x5B),
            "window at w1 must show c1's bytes after submit"
        );

        // 4) Counter-check: once `w1`'s mapping WAS already sent, reusing `w1` from `kept`
        //    must NOT push a redundant mapping into `pending`.
        v.s.source_decommitted_in(c1, TILE);
        let _ = v.s.flush_parked();
        assert_eq!(v.s.kept.get(&w1), Some(&p1));
        assert!(v.s.pending.is_empty());
        let got2 = v.s.buffer_tiles(w1, TILE);
        assert_eq!(got2, vec![(w1, p1)]);
        assert!(v.s.pending.is_empty(), "already-mapped reused tile must not queue a redundant mapping");

        v.s.pinned.remove(&p1);
    }
}

#[test]
fn demote_textures_policy_engages_under_hard_pressure_and_respects_explicit_disable() {
    const GIB: u64 = 1 << 30;
    assert_eq!(demote_textures_policy_for(Some("0"), false), DemoteTexturesPolicy::Never);
    assert_eq!(demote_textures_policy_for(Some("0"), true), DemoteTexturesPolicy::Never);
    assert_eq!(demote_textures_policy_for(Some("1"), false), DemoteTexturesPolicy::Always);
    assert_eq!(demote_textures_policy_for(None, true), DemoteTexturesPolicy::Always);
    assert_eq!(demote_textures_policy_for(None, false), DemoteTexturesPolicy::UnderHardPressure);

    // Tight local VRAM (< 6.5 GiB) defaults to Always while preserving explicit env overrides.
    assert_eq!(
        demote_textures_policy_for_budget(None, false, Some(5226 << 20)),
        DemoteTexturesPolicy::Always
    );
    assert_eq!(
        demote_textures_policy_for_budget(Some("0"), false, Some(5226 << 20)),
        DemoteTexturesPolicy::Never
    );
    assert_eq!(
        demote_textures_policy_for_budget(None, false, Some(8 * GIB)),
        DemoteTexturesPolicy::UnderHardPressure
    );
    assert_eq!(
        demote_textures_policy_for_budget(Some("1"), false, Some(16 * GIB)),
        DemoteTexturesPolicy::Always
    );

    assert!(!demote_textures_active_for(DemoteTexturesPolicy::Never, true));
    assert!(demote_textures_active_for(DemoteTexturesPolicy::Always, false));
    assert!(!demote_textures_active_for(DemoteTexturesPolicy::UnderHardPressure, false));
    assert!(demote_textures_active_for(DemoteTexturesPolicy::UnderHardPressure, true));
}

#[test]
fn sparse_may_demote_gates_on_over_budget_and_healthy_host_ram() {
    const MIB: u64 = 1 << 20;
    let _lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Pure policy checks: UnderHardPressure needs hard_reclaim or (compact && local_over_budget).
    // Demoting duplicate sparse tiles FREES VRAM & WDDM commit, so host_phys_low never suppresses it.
    assert!(!may_demote_with(TILE - 1, DemoteTexturesPolicy::Always, true, true, true, false));
    assert!(!may_demote_with(TILE, DemoteTexturesPolicy::Never, true, true, true, false));
    assert!(!may_demote_with(TILE, DemoteTexturesPolicy::UnderHardPressure, false, true, false, false));
    assert!(!may_demote_with(TILE, DemoteTexturesPolicy::UnderHardPressure, false, false, true, false));
    assert!(may_demote_with(TILE, DemoteTexturesPolicy::UnderHardPressure, false, true, true, false));
    assert!(may_demote_with(TILE, DemoteTexturesPolicy::UnderHardPressure, true, false, false, false));
    assert!(may_demote_with(TILE, DemoteTexturesPolicy::UnderHardPressure, true, true, true, true));
    assert!(may_demote_with(TILE, DemoteTexturesPolicy::Always, false, false, false, true));

    // Integration with live vram thread-local guards when default UnderHardPressure policy is active.
    if demote_textures_policy() == DemoteTexturesPolicy::UnderHardPressure {
        let _hard_on = super::super::super::vram::set_test_hard_reclaim_enabled(true);
        let _compact_on = super::super::super::vram::set_test_vram_compact_enabled(true);
        let _pressure_on = super::super::super::vram::set_test_local_pressure(true);
        let _over_off = super::super::super::vram::set_test_local_over_budget(false);
        let _hard_none = super::super::super::vram::set_test_hard_pressure_level(
            super::super::super::vram::HardPressureLevel::None,
        );
        let _host_ok = super::super::super::vram::set_test_host_memory_avail(Some(
            super::super::super::vram::HostMemoryAvail { avail_phys: 2048 * MIB, avail_commit: 8192 * MIB },
        ));

        assert!(
            !may_demote(TILE),
            "early local_pressure_active() alone must NOT trigger sparse demotion"
        );

        let _over_on = super::super::super::vram::set_test_local_over_budget(true);
        assert!(
            may_demote(TILE),
            "local_over_budget_active() with compact enabled triggers demotion"
        );

        let _host_low = super::super::super::vram::set_test_host_memory_avail(Some(
            super::super::super::vram::HostMemoryAvail { avail_phys: 256 * MIB, avail_commit: 8192 * MIB },
        ));
        assert!(
            may_demote(TILE),
            "host_phys_low() must NOT suppress sparse demotion because demoting frees VRAM & commit"
        );
    }
}

#[test]
fn sparse_hard_pressure_retire_interval_hold_and_cooling_before_cutoff() {
    let t0 = std::time::Instant::now();
    assert_eq!(sparse_retire_interval(false), COOL);
    assert_eq!(sparse_retire_interval(true), super::super::super::vram::HARD_IDLE);
    assert_eq!(sparse_retired_hold(false), std::time::Duration::from_secs(2));
    assert_eq!(sparse_retired_hold(true), std::time::Duration::ZERO);

    let cooling_empty: VecDeque<((u32, u32), std::time::Instant)> = VecDeque::new();
    let t_hard = t0 + super::super::super::vram::HARD_IDLE;
    assert!(
        !retire_due_with(&cooling_empty, true, t0, t_hard, sparse_retire_interval(false)),
        "normal interval (2 s) must wait beyond 250 ms"
    );
    assert!(
        retire_due_with(&cooling_empty, true, t0, t_hard, sparse_retire_interval(true)),
        "hard interval (250 ms) must allow pool retirement at 250 ms"
    );

    // FreePools::drain_cooling_before drains ONLY tiles stamped <= cutoff and keeps newer ones.
    let mut free = FreePools::new();
    let mut cooling = VecDeque::new();
    let cutoff = t0 + std::time::Duration::from_millis(50);
    cooling.push_back(((0, 1), t0));
    cooling.push_back(((0, 2), cutoff));
    cooling.push_back(((0, 3), cutoff + std::time::Duration::from_millis(1)));

    let drained = free.drain_cooling_before(&mut cooling, cutoff);
    assert_eq!(drained, 2);
    assert!(free.contains(&(0, 1)));
    assert!(free.contains(&(0, 2)));
    assert!(!free.contains(&(0, 3)));
    assert_eq!(cooling.len(), 1);
    assert_eq!(cooling[0].0, (0, 3));
}

#[test]
fn sparse_local_pressure_clamps_parked_max_and_cooling_window() {
    let _lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _pressure_off = super::super::super::vram::set_test_local_pressure(false);
    assert_eq!(effective_parked_max(false), 4096);
    assert_eq!(effective_parked_max(true), 128);
    assert_eq!(effective_cool(false), std::time::Duration::from_secs(2));
    assert_eq!(effective_cool(true), std::time::Duration::from_millis(250));

    let t0 = std::time::Instant::now();
    let ms = |n: u64| t0 + std::time::Duration::from_millis(n);
    let mut free = FreePools::new();
    for t in 0..POOL_TILES - 1 {
        free.push((0, t));
    }
    let mut cooling = VecDeque::from([((0, POOL_TILES - 1), ms(0))]);
    let pressure_cool = effective_cool(true);

    // At 249 ms under local pressure: still cooling (not reused, pool not free yet).
    assert!(!cooled_with(&cooling, ms(249), pressure_cool));
    assert!(free_heaps_with(&free, &cooling, 1, ms(249), pressure_cool).is_empty());
    assert_eq!(reuse_tile_with(&mut free, &mut cooling, ms(249), pressure_cool), Some((0, POOL_TILES - 2)));
    free.push((0, POOL_TILES - 2));

    // At 250 ms under local pressure: cooled and pool heap becomes completely free immediately.
    assert!(cooled_with(&cooling, ms(250), pressure_cool));
    assert_eq!(free_heaps_with(&free, &cooling, 1, ms(250), pressure_cool), vec![0]);
    assert!(retire_due_with_cool(
        &cooling,
        false,
        ms(0),
        ms(250),
        sparse_retire_interval(true),
        pressure_cool,
    ));

    // With normal cooling (2000 ms), the same 250 ms tile stays cooling.
    assert!(!cooled_with(&cooling, ms(250), effective_cool(false)));
    assert!(free_heaps_with(&free, &cooling, 1, ms(250), effective_cool(false)).is_empty());

    // Real decommit_range threshold: stays parked at 512 tiles without pressure, flushes at 512 under pressure.
    unsafe {
        let Some(mut v) = Views::new(520) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        for idx in 0..513usize {
            let (tile, _) = v.s.take_tile().expect("pool tile");
            v.s.mapped.insert(v.w + idx * TILE, TileEntry::with_holes(tile, 0));
        }
        v.s.decommit_range(v.w, 512 * TILE);
        assert_eq!(
            v.s.parked.len(),
            512,
            "without local pressure, 512 decommitted tiles (< 4096) remain parked"
        );

        let _pressure_on = super::super::super::vram::set_test_local_pressure(true);
        v.s.decommit_range(v.w + 512 * TILE, TILE);
        assert!(
            v.s.parked.is_empty(),
            "under local_pressure_active(), reaching PARKED_MAX=512 must flush parked tiles immediately"
        );
    }
}

#[test]
fn batched_decommit_without_early_flush_flushes_at_end_and_keeps_home_aliases() {
    unsafe {
        let Some(mut v) = Views::new(16) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let home = v.w + 8 * TILE;
        let old0 = v.w + 0 * TILE;
        let old1 = v.w + 1 * TILE;

        // Place pinned tiles at old0 and old1, note their physical homes, and decommit both
        // without mid-call flushes (`decommit_range_with_flush(..., false)`).
        let (t0, _) = v.s.take_tile().expect("tile 0");
        let (t1, _) = v.s.take_tile().expect("tile 1");
        v.s.pinned.insert(t0, 1);
        v.s.pinned.insert(t1, 1);
        v.s.mapped.insert(old0, TileEntry::with_holes(t0, 0));
        v.s.mapped.insert(old1, TileEntry::with_holes(t1, 0));
        v.s.set_tile_phys_home(home, t0, old0);
        v.s.set_tile_phys_home(home + TILE, t1, old1);

        v.s.decommit_range_with_flush(old0, TILE, false);
        v.s.decommit_range_with_flush(old1, TILE, false);
        assert_eq!(v.s.parked.len(), 2, "unflushed batch leaves tiles parked until single flush");
        assert!(v.s.alias_physical_tile(Some(old0), home, home), "batched decommit preserves home alias 0");
        assert!(v.s.alias_physical_tile(Some(old1), home + TILE, home + TILE), "batched decommit preserves home alias 1");
        assert_eq!(v.s.mapped[&home].pool, t0);
        assert_eq!(v.s.mapped[&(home + TILE)].pool, t1);
        assert!(v.s.flush_parked());
        assert!(v.s.parked.is_empty());
    }
}

/// Public scatter regression tests (#2621/#2622): `XMemMapPhysicalPagesScatter` with repeated VA
/// `[(X, P), (X, Q)]` and repeated physical page `[(X, P), (Y, P)]` must split batches cleanly
/// (tripping zero `DeferredSparseOps::push_alias` debug assertions) and match sequential
/// `MapTitlePhysicalPages` calls on final CPU/GPU bytes and pinned pool tile identity.
#[test]
fn scatter_repeated_va_and_repeated_page_match_sequential_maps() {
    use crate::hle::kernelx;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;

    unsafe {
        if super::super::super::backend() != super::super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("non-real backend");
        }
        let _ = super::super::super::real::device_raw();
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        if !u.has_sparse() || STATE.lock().unwrap().is_none() {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }
        struct Guard {
            pages: Vec<usize>,
            vas: Vec<usize>,
            buf_raw: usize,
            title_q_raw: usize,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                if STATE.is_poisoned() {
                    return;
                }
                unsafe {
                    if self.buf_raw != 0 {
                        forget_buffer(self.buf_raw);
                        drop(ID3D12Resource::from_raw(self.buf_raw as *mut c_void));
                    }
                    for &va in &self.vas {
                        if va != 0 {
                            let _ = kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, PAGE_READWRITE, std::ptr::null_mut());
                        }
                    }
                    if !self.pages.is_empty() {
                        let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), self.pages.len(), self.pages.as_mut_ptr());
                    }
                    for &va in &self.vas {
                        if va != 0 {
                            let _ = kernelx::VirtualFree(va as *mut c_void, 0, MEM_RELEASE);
                        }
                    }
                    if self.title_q_raw != 0 {
                        super::super::super::queue_submit::release(self.title_q_raw, || 0);
                    }
                }
            }
        }
        struct LazyGuard;
        impl Drop for LazyGuard {
            fn drop(&mut self) {
                kernelx::lazy::set_sparse_cpu_for_tests(None);
            }
        }
        kernelx::lazy::set_sparse_cpu_for_tests(Some(false));
        let _lazy_guard = LazyGuard;

        const PAT_P: u32 = 0xCAFE_1111;
        const PAT_Q: u32 = 0xBEEF_2222;
        const PAT_INIT: u32 = 0xABCD_0000;

        // Helper running case 1: [(X, P), (X, Q)] over a pinned buffer at X (scatter vs sequential).
        let run_repeated_va = |use_scatter: bool| -> Option<(bool, u32, u32, u32)> {
            let mut num = 3usize;
            let mut pages = [0usize; 3];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let (init_p, p, q) = (pages[0], pages[1], pages[2]);
            let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert_ne!(x, 0);
            let mut guard = Guard { pages: pages.to_vec(), vas: vec![x], buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(x) {
                return None;
            }
            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            // Seed P and Q at their physical homes, and pin a tile T at X via placed buffer.
            let hp = kernelx::test_page_home(p).expect("P home");
            let mut one_p = [p];
            assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, hp);
            std::ptr::write_volatile(hp as *mut u32, PAT_P);
            let hq = kernelx::test_page_home(q).expect("Q home");
            let mut one_q = [q];
            assert_eq!(kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, PAGE_READWRITE, one_q.as_mut_ptr()) as usize, hq);
            std::ptr::write_volatile(hq as *mut u32, PAT_Q);

            let mut one_init = [init_p];
            assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_init.as_mut_ptr()) as usize, x);
            std::ptr::write_volatile(x as *mut u32, PAT_INIT);
            let x_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| x + o).collect();
            assert_eq!(before_execute(&title_q, &x_pages, PAGE, None), PreparationOutcome::Ready);

            let buf_desc = buffer_desc(TILE as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                x,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |d| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;
            let tile_t = STATE.lock().unwrap().as_ref().unwrap().mapped[&x].pool;

            if use_scatter {
                let _ = kernelx::test_take_deferred_sparse_flush_stats();
                let addrs = [x as *mut c_void, x as *mut c_void];
                let mut sp = [p as u64, q as u64];
                assert_eq!(kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);
                let (flushes, max_batch) = kernelx::test_take_deferred_sparse_flush_stats();
                assert!(
                    flushes >= 2 && max_batch == 1,
                    "scatter [(X,P),(X,Q)] must split into single-op flushes (flushes={flushes}, max_batch={max_batch})",
                );
            } else {
                let mut one_p = [p];
                assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, x);
                let mut one_q = [q];
                assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_q.as_mut_ptr()) as usize, x);
            }
            assert_eq!(kernelx::test_mapped_va_for_page(q), Some(x), "use_scatter={use_scatter}: final owner of Q must be X");
            assert_ne!(kernelx::test_mapped_va_for_page(p), Some(x), "use_scatter={use_scatter}: P must no longer own X");
            assert_eq!(before_execute(&title_q, &x_pages, PAGE, None), PreparationOutcome::Ready);

            let cpu_x = std::ptr::read_volatile(x as *const u32);
            let (kept_t, gpu_x, gpu_buf) = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                let wi = s.window_index(x).unwrap();
                let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
                let buf_ref = ID3D12Resource::from_raw_borrowed(&(placed_raw as *mut c_void)).unwrap().clone();
                (
                    s.mapped.get(&x).map(|e| e.pool) == Some(tile_t),
                    read_global_res_u32(s, &wr, (x - wb) as u64),
                    read_global_res_u32(s, &buf_ref, 0),
                )
            };
            drop(guard);
            Some((kept_t, cpu_x, gpu_x, gpu_buf))
        };

        // Helper running case 2: [(X, P), (Y, P)] moving physical page P twice (scatter vs sequential).
        let run_repeated_page = |use_scatter: bool| -> Option<(bool, u32, u32)> {
            let mut num = 1usize;
            let mut pages = [0usize; 1];
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut num, pages.as_mut_ptr()), 1);
            let p = pages[0];
            let x = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let y = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            let seed = kernelx::VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
            assert!(x != 0 && y != 0 && seed != 0);
            let mut guard = Guard { pages: pages.to_vec(), vas: vec![x, y, seed], buf_raw: 0, title_q_raw: 0 };
            if !u.is_sparse(x) || !u.is_sparse(y) || !u.is_sparse(seed) {
                return None;
            }
            let dev = STATE.lock().unwrap().as_ref().unwrap().dev.clone();
            let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
            guard.title_q_raw = title_q.as_raw() as usize;
            assert_eq!(before_execute(&title_q, &[], PAGE, None), PreparationOutcome::Ready);

            // Place pinned buffer at `seed` holding P with PAT_P so moving P -> X -> Y aliases tile T.
            let mut one_p = [p];
            assert_eq!(kernelx::MapTitlePhysicalPages(seed as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, seed);
            std::ptr::write_volatile(seed as *mut u32, PAT_P);
            let seed_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| seed + o).collect();
            assert_eq!(before_execute(&title_q, &seed_pages, PAGE, None), PreparationOutcome::Ready);

            let buf_desc = buffer_desc(TILE as u64);
            let mut placed_raw: *mut c_void = std::ptr::null_mut();
            let placed = place_buffer_in(
                &STATE,
                &FORGOTTEN,
                seed,
                &buf_desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                |d| {
                    let mut res: Option<ID3D12Resource> = None;
                    let hr = dev.CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res).map(|_| 0).unwrap_or(-1);
                    let raw = res?.into_raw();
                    placed_raw = raw;
                    Some((hr, raw))
                },
                |raw| {
                    if !raw.is_null() {
                        drop(ID3D12Resource::from_raw(raw));
                    }
                },
            );
            assert!(placed.is_some() && !placed_raw.is_null());
            guard.buf_raw = placed_raw as usize;
            let tile_t = STATE.lock().unwrap().as_ref().unwrap().mapped[&seed].pool;

            if use_scatter {
                let _ = kernelx::test_take_deferred_sparse_flush_stats();
                let addrs = [x as *mut c_void, y as *mut c_void];
                let mut sp = [p as u64, p as u64];
                assert_eq!(kernelx::XMemMapPhysicalPagesScatter(addrs.as_ptr(), 2, sp.as_mut_ptr()), 1);
                let (flushes, max_batch) = kernelx::test_take_deferred_sparse_flush_stats();
                assert!(
                    flushes >= 1 && max_batch == 1,
                    "scatter [(X,P),(Y,P)] must split X's deferred op out before Y runs (flushes={flushes}, max_batch={max_batch})",
                );
            } else {
                let mut one_p = [p];
                assert_eq!(kernelx::MapTitlePhysicalPages(x as *mut c_void, 1, 0, PAGE_READWRITE, one_p.as_mut_ptr()) as usize, x);
                let mut one_p2 = [p];
                assert_eq!(kernelx::MapTitlePhysicalPages(y as *mut c_void, 1, 0, PAGE_READWRITE, one_p2.as_mut_ptr()) as usize, y);
            }
            assert_eq!(kernelx::test_mapped_va_for_page(p), Some(y), "use_scatter={use_scatter}: final owner of P must be Y");
            let y_pages: Vec<usize> = (0..TILE).step_by(PAGE).map(|o| y + o).collect();
            assert_eq!(before_execute(&title_q, &y_pages, PAGE, None), PreparationOutcome::Ready);

            let cpu_y = std::ptr::read_volatile(y as *const u32);
            let (aliased_t, gpu_y) = {
                let mut g = STATE.lock().unwrap();
                let s = g.as_mut().unwrap();
                assert!(!s.mapped.contains_key(&x), "use_scatter={use_scatter}: X should be unmapped after P moved to Y");
                let wi = s.window_index(y).unwrap();
                let (wb, wr) = (s.windows[wi].0, s.windows[wi].1.clone());
                (
                    s.mapped.get(&y).map(|e| e.pool) == Some(tile_t),
                    read_global_res_u32(s, &wr, (y - wb) as u64),
                )
            };
            drop(guard);
            Some((aliased_t, cpu_y, gpu_y))
        };

        let Some(seq_va) = run_repeated_va(false) else {
            return crate::gpu::recomp::runner::skip_test("address not in sparse window");
        };
        let Some(scat_va) = run_repeated_va(true) else {
            return crate::gpu::recomp::runner::skip_test("address not in sparse window");
        };
        assert_eq!(scat_va, (true, PAT_Q, PAT_Q, PAT_Q), "scatter [(X,P),(X,Q)] must keep pinned tile T and show Q");
        assert_eq!(scat_va, seq_va, "scatter [(X,P),(X,Q)] must match sequential maps");

        let Some(seq_pg) = run_repeated_page(false) else {
            return crate::gpu::recomp::runner::skip_test("address not in sparse window");
        };
        let Some(scat_pg) = run_repeated_page(true) else {
            return crate::gpu::recomp::runner::skip_test("address not in sparse window");
        };
        assert_eq!(scat_pg, (true, PAT_P, PAT_P), "scatter [(X,P),(Y,P)] must alias pinned tile T at Y and show P");
        assert_eq!(scat_pg, seq_pg, "scatter [(X,P),(Y,P)] must match sequential maps");
    }
}

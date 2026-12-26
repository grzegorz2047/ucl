use super::*;

/// The scope without the chance of a busy lock: `texture_alias_scope` doesn't wait, and says
/// `MayAliasBuffer` if another test thread holds one of its registries. That answer counts only
/// if it stays.
fn settled_alias_scope(resource: usize) -> TexAliasScope {
    for i in 0..100 {
        let scope = texture_alias_scope(resource);
        if scope != TexAliasScope::MayAliasBuffer { return scope; }
        if i < 16 { std::thread::yield_now(); } else { std::thread::sleep(std::time::Duration::from_millis(1)); }
    }
    TexAliasScope::MayAliasBuffer
}

#[test]
fn parse_alias_invalidate_defaults_on_and_honors_kill_switch() {
    assert!(parse_alias_invalidate(None));
    assert!(parse_alias_invalidate(Some("")));
    assert!(parse_alias_invalidate(Some("1")));
    assert!(parse_alias_invalidate(Some("true")));
    assert!(!parse_alias_invalidate(Some("0")));
    assert!(!parse_alias_invalidate(Some(" 0 ")));
    assert!(!parse_alias_invalidate(Some("false")));
    assert!(!parse_alias_invalidate(Some("OFF")));
}

#[test]
fn remap_log_coalesces_tracks_cursors_and_signals_overflow() {
    let mut log = RemapLog::new(3);
    assert_eq!(log.since(0), RemapDelta::None);

    // Adjacent/unaligned ranges coalesce onto 64 KiB page boundaries.
    let s1 = log.push_ranges(&[(0x10_1000, 0x10_4000), (0x11_0000, 0x12_0000)]).unwrap();
    assert_eq!(s1, 1);
    let d1 = log.since(0);
    assert_eq!(d1, RemapDelta::Ranges(vec![(0x10_0000, 0x12_0000)], 1));
    assert!(d1.overlaps(Some((0x11_0000, 0x13_0000))));
    assert!(!d1.overlaps(Some((0x12_0000, 0x13_0000))));
    assert!(!d1.overlaps(Some((0x0f_0000, 0x10_0000))));
    assert_eq!(log.since(s1), RemapDelta::None);

    // Independent second device cursor at s1 sees only later remaps.
    let s2 = log.push_ranges(&[(0x40_0000, 0x41_0000)]).unwrap();
    let s3 = log.push_ranges(&[(0x50_0000, 0x51_0000)]).unwrap();
    assert_eq!(log.since(s1), RemapDelta::Ranges(vec![(0x40_0000, 0x41_0000), (0x50_0000, 0x51_0000)], s3));
    assert_eq!(log.since(s2), RemapDelta::Ranges(vec![(0x50_0000, 0x51_0000)], s3));

    // Exceeding capacity (3) evicts s1 and forces cursor 0 into lossless Overflow while cursor s1 stays exact.
    let s4 = log.push_ranges(&[(0x60_0000, 0x61_0000)]).unwrap();
    assert_eq!(log.since(0), RemapDelta::Overflow(s4));
    assert!(log.since(0).overlaps(Some((0x99_0000, 0x9a_0000))));
    assert!(!log.since(0).overlaps(None));
    assert_eq!(
        log.since(s1),
        RemapDelta::Ranges(vec![(0x40_0000, 0x41_0000), (0x50_0000, 0x51_0000), (0x60_0000, 0x61_0000)], s4)
    );
}

#[test]
fn coalesce_page_ranges_sorts_dedups_and_merges_adjacent_pages() {
    assert!(coalesce_page_ranges(&[]).is_empty());
    assert_eq!(
        coalesce_page_ranges(&[0x30_0000, 0x10_0000, 0x20_0000, 0x10_0000, 0x11_0000]),
        vec![(0x10_0000, 0x12_0000), (0x20_0000, 0x21_0000), (0x30_0000, 0x31_0000)]
    );
    assert_eq!(
        coalesce_page_ranges(&[0x12_0000, 0x10_0000, 0x11_0000]),
        vec![(0x10_0000, 0x13_0000)]
    );
}

#[test]
fn rebind_owned_keys_rebinds_changed_tiles_shares_existing_and_releases_old() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 8, false);
    let mut pages = HashMap::new();
    // Initial binding: target uses [H1, H2]; another target already holds H3 (tile (0, 2)).
    let initial = pool.take_batch(3, None, false, now, 8, || None).unwrap();
    let (h1, h2, h3, h4) = (0x10_0000usize, 0x11_0000usize, 0x20_0000usize, 0x30_0000usize);
    pages.insert(h1, Page { tile: initial[0], users: 1, idle_since: None });
    pages.insert(h2, Page { tile: initial[1], users: 1, idle_since: None });
    pages.insert(h3, Page { tile: initial[2], users: 1, idle_since: Some(now) });
    let mut used = vec![h1, h2];

    // Identical keys -> Unchanged, zero tiles allocated.
    let free_before = pool.free_total;
    assert_eq!(
        rebind_owned_keys(&mut used, &[h1, h2], &mut pages, &mut pool, 8, false, now, || Err(false)),
        RebindRangeOutcome::Unchanged
    );
    assert_eq!(pool.free_total, free_before);

    // Remap tile 0 -> existing H3 (shared!) and tile 1 -> brand-new H4 (fresh pool tile).
    let out = rebind_owned_keys(&mut used, &[h3, h4], &mut pages, &mut pool, 8, false, now, || Err(false));
    let RebindRangeOutcome::Rebound { tiles, released, changed_tiles } = out else {
        panic!("expected Rebound, got {out:?}");
    };
    assert_eq!(changed_tiles, 2);
    assert_eq!(used, vec![h3, h4]);
    assert_eq!(released, vec![h1, h2]);
    assert_eq!(tiles[0], initial[2], "tile 0 must alias H3's existing VRAM tile");
    assert_ne!(tiles[1], initial[1], "tile 1 must receive a fresh VRAM tile for H4");
    assert_eq!(pages[&h3].users, 2);
    assert_eq!(pages[&h3].idle_since, None, "reused idle page must clear idle_since");
    assert_eq!(pages[&h4].users, 1);
    assert_eq!(pool.free_total, free_before - 1, "only 1 new tile allocated for H4");
}

#[test]
fn rebind_owned_keys_handles_duplicates_swaps_and_budget_rollback() {
    let now = Instant::now();
    let mut pool = TilePool::new();
    pool.add_heap_at(0, 4, false);
    let mut pages = HashMap::new();
    let init = pool.take_batch(2, None, false, now, 4, || None).unwrap();
    let (h1, h2, h3, h4, h5) = (0x10_0000usize, 0x11_0000, 0x12_0000, 0x13_0000, 0x14_0000);
    pages.insert(h1, Page { tile: init[0], users: 1, idle_since: None });
    pages.insert(h2, Page { tile: init[1], users: 1, idle_since: None });
    let mut used = vec![h1, h2];

    // 1. Swap [H1, H2] -> [H2, H1]: needs 0 fresh tiles, increments both before caller releases old.
    let out = rebind_owned_keys(&mut used, &[h2, h1], &mut pages, &mut pool, 4, false, now, || Err(false));
    let RebindRangeOutcome::Rebound { tiles, released, changed_tiles } = out else {
        panic!("expected Rebound, got {out:?}");
    };
    assert_eq!(changed_tiles, 2);
    assert_eq!(used, vec![h2, h1]);
    assert_eq!(tiles, vec![init[1], init[0]]);
    assert_eq!(released, vec![h1, h2]);
    assert_eq!((pages[&h1].users, pages[&h2].users), (2, 2));
    // Simulate caller's release_tiles on released old keys.
    for k in released {
        pages.get_mut(&k).unwrap().users -= 1;
    }
    assert_eq!((pages[&h1].users, pages[&h2].users), (1, 1));

    // 2. Broadcast duplicate [H2, H1] -> [H3, H3]: allocates only ONE fresh tile for H3 with users=2.
    let free_before = pool.free_total;
    let out = rebind_owned_keys(&mut used, &[h3, h3], &mut pages, &mut pool, 4, false, now, || Err(false));
    let RebindRangeOutcome::Rebound { tiles, released, changed_tiles } = out else {
        panic!("expected Rebound, got {out:?}");
    };
    assert_eq!(changed_tiles, 2);
    assert_eq!(tiles[0], tiles[1], "broadcast duplicate keys must map to the same tile");
    assert_eq!(pages[&h3].users, 2);
    assert_eq!(pool.free_total, free_before - 1);
    assert_eq!(released, vec![h2, h1]);

    // 3. Budget refusal when missing keys (2: H4, H5) exceed remaining pool (1) rolls back untouched.
    assert_eq!(pool.free_total, 1);
    let before_used = used.clone();
    let out = rebind_owned_keys(&mut used, &[h4, h5], &mut pages, &mut pool, 4, false, now, || Err(true));
    assert_eq!(out, RebindRangeOutcome::RefusedBudget);
    assert_eq!(used, before_used, "budget refusal must not mutate used keys");
    assert!(!pages.contains_key(&h4) && !pages.contains_key(&h5));
    assert_eq!(pool.free_total, 1, "budget refusal must return taken tiles untouched");
}

#[test]
fn alias_invalidate_kill_switch_suppresses_remap_recording() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let seq0 = current_remap_seq();
    {
        let _off = set_alias_invalidate_for_test(false);
        note_physical_remap_pages(&[0x50_0000, 0x51_0000]);
        note_physical_remap_ranges(&[(0x50_0000, 0x52_0000)]);
        assert_eq!(current_remap_seq(), seq0, "UCL_VRAM_ALIAS_INVALIDATE=0 must suppress remap log");
    }
    {
        let _on = set_alias_invalidate_for_test(true);
        note_physical_remap_pages(&[0x50_0000, 0x51_0000]);
        let delta = physical_remaps_since(seq0);
        assert!(delta.overlaps(Some((0x50_0000, 0x52_0000))));
        assert!(!delta.overlaps(Some((0x52_0000, 0x53_0000))));
    }
}

#[test]
fn copy_page_mappings_and_physical_page_remaps_notify_vram_and_resolve_homes() {
    use crate::hle::kernelx::{self, mirrors};
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = set_alias_invalidate_for_test(true);
    unsafe {
        if crate::gpu::uma::get().is_none() {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        }
        let size = 223 * PAGE;
        let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(cpu != 0 && gpu != 0);
        struct ViewCleanup(usize, usize);
        impl Drop for ViewCleanup {
            fn drop(&mut self) {
                unsafe {
                    mirrors::released(self.0);
                    VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                    VirtualFree(self.1 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
        let _views = ViewCleanup(cpu, gpu);

        let (mut n, mut phys) = (2usize, [0usize; 2]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, phys.as_mut_ptr()), 1);
        struct PhysCleanup([usize; 2]);
        impl Drop for PhysCleanup {
            fn drop(&mut self) {
                unsafe {
                    let _ = kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, self.0.as_mut_ptr());
                }
            }
        }
        let _phys_cleanup = PhysCleanup(phys);

        let seq_before_map = current_remap_seq();
        let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, phys.as_mut_ptr()) as usize;
        assert_ne!(home, 0);
        assert!(
            physical_remaps_since(seq_before_map).overlaps(Some((home, home + 2 * PAGE))),
            "MapTitlePhysicalPages must publish changed VA range to vram remap log"
        );

        // Before CopyPageMappingsBatchX, GPU view resolves to CPU view.
        assert_eq!(
            kernelx::resolve_title_page_homes_for(gpu, cpu, 2),
            vec![cpu, cpu + PAGE]
        );

        // CopyPageMappingsBatchX maps gpu + PAGE to pool page 0 (home).
        let seq_before_batch = current_remap_seq();
        let ranges: [[u32; 3]; 1] = [[0, 0, 1]];
        let batch = [(gpu + PAGE) as u64, 1, ranges.as_ptr() as u64];
        assert!(mirrors::apply_batches(1, batch.as_ptr() as usize, home, 2).is_some());
        assert!(
            physical_remaps_since(seq_before_batch).overlaps(Some((gpu + PAGE, gpu + 2 * PAGE))),
            "CopyPageMappingsBatchX must notify vram remap log"
        );
        assert_eq!(
            kernelx::resolve_title_page_homes_for(gpu, cpu, 2),
            vec![cpu, home],
            "mapped GPU-view page must resolve to its physical page home"
        );

        // Reassign gpu + PAGE to pool page 1 (home + PAGE), then unmap it (kind = 2).
        let seq_before_swap = current_remap_seq();
        let ranges2: [[u32; 3]; 1] = [[0, 1, 1]];
        let batch2 = [(gpu + PAGE) as u64, 1, ranges2.as_ptr() as u64];
        assert!(mirrors::apply_batches(1, batch2.as_ptr() as usize, home, 2).is_some());
        assert!(physical_remaps_since(seq_before_swap).overlaps(Some((gpu + PAGE, gpu + 2 * PAGE))));
        assert_eq!(kernelx::resolve_title_page_homes_for(gpu, cpu, 2), vec![cpu, home + PAGE]);

        let ranges3: [[u32; 3]; 1] = [[2, 0, 1]];
        let batch3 = [(gpu + PAGE) as u64, 1, ranges3.as_ptr() as u64];
        assert!(mirrors::apply_batches(1, batch3.as_ptr() as usize, home, 2).is_some());
        assert_eq!(
            kernelx::resolve_title_page_homes_for(gpu, cpu, 2),
            vec![cpu, gpu + PAGE],
            "unmapped GPU-view page must stay distinct from CPU view"
        );
    }
}

#[test]
fn held_unmap_rebind_and_materialized_ranges_refresh_placements_after_pre_bind_remap() {
    use super::super::super::placements::{self, Backing, Kind};

    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = set_alias_invalidate_for_test(true);

    // 1. Cancelled HeldUnmap triggers rebind when either phys_dirty is set or an undrained remap
    //    advanced current_remap_seq past the device cursor (and never when kill-switched off).
    assert!(should_rebind_cancelled_held_unmap(true, true, 5, 5));
    assert!(should_rebind_cancelled_held_unmap(true, false, 6, 5));
    assert!(!should_rebind_cancelled_held_unmap(true, false, 5, 5));
    assert!(!should_rebind_cancelled_held_unmap(false, true, 6, 5));

    // 2. Newly bound physical keys coalesce into placement-range updates only when enabled & non-empty.
    assert_eq!(
        remapped_ranges_for_keys(true, 0x1234, &[0x20_0000, 0x21_0000, 0x30_0000]),
        Some((0x1234, vec![(0x20_0000, 0x22_0000), (0x30_0000, 0x31_0000)])),
    );
    assert_eq!(remapped_ranges_for_keys(true, 0x1234, &[]), None);
    assert_eq!(remapped_ranges_for_keys(false, 0x1234, &[0x20_0000]), None);

    // 3. Lazy-level physical-range helper resolves owned pages and returns None for zero-page targets.
    assert_eq!(
        resolve_target_physical_ranges(0x40_0000, 0x40_0000, Some(2 * PAGE as u64), 2),
        Some(vec![(0x40_0000, 0x42_0000)]),
    );
    assert_eq!(resolve_target_physical_ranges(0x40_0000, 0x40_0000, Some(0), 0), None);

    // 4. End-to-end: deferred placeholder registered on H1, remapped to H2 before materialization,
    //    then `publish_materialized_physical_ranges` updates `placements::REGISTRY` in place.
    unsafe extern "system" fn add_ref(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn get_device(_: *mut c_void, _: *const windows_sys::core::GUID, out: *mut *mut c_void) -> i32 {
        if !out.is_null() {
            *out = std::ptr::null_mut();
        }
        0x8000_4005u32 as i32
    }
    let mut vt = [0usize; 16];
    vt[1] = add_ref as usize;
    vt[2] = release as usize;
    vt[7] = get_device as usize;
    let fake_placeholder = vt.as_ptr();
    let fake_old_probe = vt.as_ptr();
    let fake_new_probe = vt.as_ptr();
    let placeholder_raw = (&fake_placeholder as *const *const usize) as usize;
    let old_probe_raw = (&fake_old_probe as *const *const usize) as usize;
    let new_probe_raw = (&fake_new_probe as *const *const usize) as usize;

    let dev_tag = 0x7E57_B601usize;
    let va_placeholder = 0x70_0000_0000usize;
    let va_old_probe = 0x70_3000_0000usize;
    let va_new_probe = 0x70_4000_0000usize;
    let h1 = 0x70_1000_0000usize;
    let h2 = 0x70_2000_0000usize;
    let desc = D3D12_RESOURCE_DESC { Width: 256, Height: 256, DepthOrArraySize: 1, MipLevels: 1, ..Default::default() };

    struct PlacementCleanup(Vec<usize>);
    impl Drop for PlacementCleanup {
        fn drop(&mut self) {
            for res in &self.0 {
                placements::gone(*res);
            }
        }
    }
    // Remove placeholder first on unwind so newer probes never trigger map_again on it.
    let _cleanup = PlacementCleanup(vec![placeholder_raw, old_probe_raw, new_probe_raw]);

    let victims0 = placements::placed_with_raw(
        placeholder_raw,
        h1,
        va_placeholder,
        (h1, h1 + 2 * PAGE),
        Backing::Pages(dev_tag),
        Kind::Target,
        &desc,
    );
    assert!(victims0.is_empty());
    assert_eq!(placements::physical_ranges_of_for_test(placeholder_raw), Some(vec![(h1, h1 + 2 * PAGE)]));

    // Non-reserved materialization fallback must not rewrite placement ranges.
    publish_materialized_physical_ranges(false, placeholder_raw, Some(vec![(h2, h2 + 2 * PAGE)]));
    assert_eq!(placements::physical_ranges_of_for_test(placeholder_raw), Some(vec![(h1, h1 + 2 * PAGE)]));

    // Reserved materialization refreshes physical-home ranges to H2 in place.
    publish_materialized_physical_ranges(true, placeholder_raw, Some(vec![(h2, h2 + 2 * PAGE)]));
    assert_eq!(placements::physical_ranges_of_for_test(placeholder_raw), Some(vec![(h2, h2 + 2 * PAGE)]));

    // Probing OLD physical home H1 at a distinct VA must NOT supersede placeholder.
    let victims_old = placements::placed_with_raw(
        old_probe_raw,
        h1,
        va_old_probe,
        (h1, h1 + PAGE),
        Backing::Pages(dev_tag),
        Kind::Sampled,
        &desc,
    );
    assert!(victims_old.is_empty(), "old physical home H1 must not supersede remapped materialized target");
    assert!(!placements::is_superseded(placeholder_raw));

    // Probing NEW physical home H2 at a distinct VA MUST detect overlap (and supersede when retire is active).
    let victims_new = placements::placed_with_raw(
        new_probe_raw,
        h2,
        va_new_probe,
        (h2, h2 + PAGE),
        Backing::Pages(dev_tag),
        Kind::Sampled,
        &desc,
    );
    assert!(
        victims_new.iter().any(|v| v.as_raw() as usize == placeholder_raw),
        "new physical home H2 must return remapped placeholder as superseded victim",
    );
    assert!(placements::is_superseded(placeholder_raw), "new physical home H2 must supersede remapped materialized target");
}

#[test]
fn texture_is_known_unaliased_fails_closed_outside_pages_and_on_sharing_or_overlap() {
    // 1. Null and unknown / title-heap / committed-fallback pointers absent from both PAGES and
    //    PLACED_TEXTURES MUST fail closed (`false`).
    assert!(!texture_is_known_unaliased(0));
    let unknown_title_heap = 0x7E57_A100_0001usize;
    let committed_fallback = 0x7E57_A100_0002usize;
    assert!(
        !texture_is_known_unaliased(unknown_title_heap),
        "title-heap / unknown placement absent from PAGES and PLACED_TEXTURES must fail closed"
    );
    assert!(
        !texture_is_known_unaliased(committed_fallback),
        "committed fallback absent from PAGES and PLACED_TEXTURES must fail closed"
    );

    // 2. Resource in PLACED_TEXTURES only (absent from PAGES) MUST fail closed (`false`).
    let placed_only = 0x7E57_A100_0003usize;
    PLACED_TEXTURES.insert(placed_only, ());
    assert!(
        !texture_is_known_unaliased(placed_only),
        "PLACED_TEXTURES entry absent from PAGES must fail closed"
    );
    PLACED_TEXTURES.remove(placed_only);

    let assert_unaliased = |res: usize, msg: &str| {
        let ok = (0..100).any(|i| {
            if texture_is_known_unaliased(res) {
                true
            } else {
                if i >= 16 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                } else {
                    std::thread::yield_now();
                }
                false
            }
        });
        assert!(ok, "{msg}");
    };

    // 3. Resource positively tracked in PAGES with exclusive `users == 1` page and zero overlapping
    //    console buffers returns `true`.
    let exclusive_res = 0x7E57_A100_0004usize;
    let exclusive_va = 0x7E57_B000_0000usize;
    unsafe {
        let _excl_guard = register_test_page_target_for_unaliased(exclusive_res, exclusive_va, 1);
        assert_unaliased(
            exclusive_res,
            "exclusively owned PAGES target with no overlapping console buffer must return true",
        );

        // 4. Adding an overlapping console buffer at `exclusive_va` MUST flip it back to `false`.
        let fake_buf = 0x7E57_A100_00F0usize;
        crate::hle::d3d12x::real::note_test_late_release_uma_buffer(fake_buf, exclusive_va + 256, 4096);
        assert!(
            !texture_is_known_unaliased(exclusive_res),
            "PAGES target overlapping a console buffer must fail closed"
        );
        crate::hle::d3d12x::real::forget_late_release_uma_buffer(fake_buf);
        assert_unaliased(
            exclusive_res,
            "removing overlapping console buffer must restore unaliased status",
        );
    }
    // Once removed from PAGES (guard dropped), it must fail closed again.
    assert!(!texture_is_known_unaliased(exclusive_res));

    // 5. Resource in PAGES whose page is shared (`users == 2`) MUST fail closed (`false`).
    let shared_res = 0x7E57_A100_0005usize;
    let shared_va = 0x7E57_B100_0000usize;
    unsafe {
        let _shared_guard = register_test_page_target_for_unaliased(shared_res, shared_va, 2);
        assert!(
            !texture_is_known_unaliased(shared_res),
            "PAGES target sharing a page (users > 1) must fail closed"
        );
    }
}

#[test]
fn texture_is_known_unaliased_handles_castable_primary_exclusive_arena_and_materialized_deferred() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use crate::hle::d3d12x::placements::{self, Backing, Kind};

    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for castable/arena/deferred unaliased test");
        return;
    };

    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let make_tex = || -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        unsafe {
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .unwrap();
        }
        r.unwrap()
    };

    let assert_unaliased = |res: usize, msg: &str| {
        // Under parallel `cargo test`, another test thread may transiently hold `PAGES`,
        // `CASTABLE_REG`, `DEFERRED`, `ARENAS`, or `AWAY`, causing `texture_is_known_unaliased`'s
        // non-blocking `try_lock()` to fail closed briefly. Retry briefly on positive assertions.
        let ok = (0..100).any(|i| {
            if texture_is_known_unaliased(res) {
                true
            } else {
                if i >= 16 {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                } else {
                    std::thread::yield_now();
                }
                false
            }
        });
        assert!(ok, "{msg}");
    };

    // 1. Canonical CastablePrimary with `has_alias == true` backed by exclusive PAGES (`users == 1`):
    //    - Primary handle returns `true` (same single PC ID3D12Resource backs its castable aliases).
    //    - Raw un-canonicalized alias handle fails closed (`false`); canonicalizing returns `true`.
    //    - External overlapping placement in `placements::REGISTRY` flips primary back to `false`.
    let primary_tex = make_tex();
    let primary_raw = primary_tex.as_raw() as usize;
    let alias_raw = 0x7E57_CA57_0001usize;
    let primary_va = 0x7E57_C000_0000usize;
    unsafe {
        let _pages_guard = register_test_page_target_for_unaliased(primary_raw, primary_va, 1);
        let _alias_guard = register_test_castable_alias(
            alias_raw,
            primary_raw,
            &tex_desc,
            DXGI_FORMAT(29), // R8G8B8A8_UNORM_SRGB
            primary_va,
        );
        assert!(
            !texture_is_known_unaliased(alias_raw),
            "un-canonicalized castable alias handle must fail closed"
        );
        assert_eq!(castable_primary_raw_or_self(alias_raw), primary_raw);
        assert_unaliased(
            primary_raw,
            "canonical single-PC CastablePrimary with exclusive PAGES must be unaliased",
        );
        drop(_alias_guard);
        assert_unaliased(
            primary_raw,
            "plain exclusive PAGES texture with no aliases must be unaliased",
        );

        // Registering an external placement overlapping `primary_va` MUST fail closed!
        let ext_raw = 0x7E57_CA57_00E0usize;
        let _ = placements::placed_with_raw(
            ext_raw,
            primary_va,
            primary_va,
            (primary_va, primary_va + PAGE),
            Backing::Pages(0x7E57_CA57),
            Kind::Sampled,
            &tex_desc,
        );
        assert!(
            !texture_is_known_unaliased(primary_raw),
            "external overlapping placement must fail closed"
        );
        placements::gone(ext_raw);
        assert_unaliased(
            primary_raw,
            "removing external overlapping placement must restore unaliased status",
        );
    }

    // 2. `ARENA_OF` arenas ALWAYS fail closed (`false`), even with `users == 1` and zero
    //    overlaps (another aliased handle may remain in-flight across `late_release` teardown), and
    //    any overlapping arena in `ARENAS` forces an overlapping `PAGES` target to fail closed too.
    let arena_res = 0x7E57_A2E0_0001usize;
    let arena_va = 0x7E57_D000_0000usize;
    let arena_size = 2 * PAGE;
    let mut dummy_heap: Option<ID3D12Heap> = None;
    unsafe {
        dev.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: PAGE as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_NONE,
            },
            &mut dummy_heap,
        )
        .unwrap();
    }
    let dummy_heap = dummy_heap.unwrap();
    let (id1, id2) = {
        let mut ag = ARENAS.lock().unwrap();
        let id1 = ag.next_id + 1001;
        let id2 = ag.next_id + 1002;
        ag.next_id = id2 + 1;
        ag.list.push(Arena {
            dev: 0x7E57_A2E0,
            base: arena_va,
            size: arena_size,
            align: PAGE,
            heap: dummy_heap.clone(),
            users: 1,
            retiring_users: 0,
            idle_since: None,
            id: id1,
        });
        (id1, id2)
    };
    ARENA_OF
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(arena_res, id1);
    assert_eq!(
        settled_alias_scope(arena_res),
        TexAliasScope::Unaliased,
        "exclusive ARENA_OF arena (users == 1, retiring_users == 0, zero overlap) must be Unaliased"
    );
    assert_unaliased(arena_res, "an Unaliased scope must be known unaliased");
    // A second live arena user (`users == 2`) or a released co-user still awaiting `late_release`
    // (`users == 1, retiring_users == 1`) must narrow to `TextureOnlyAlias` (never `Unaliased`).
    {
        let mut ag = ARENAS.lock().unwrap();
        let a = ag.list.iter_mut().find(|a| a.id == id1).unwrap();
        a.users = 2;
    }
    assert_eq!(settled_alias_scope(arena_res), TexAliasScope::TextureOnlyAlias);
    assert!(!texture_is_known_unaliased(arena_res));
    {
        let mut ag = ARENAS.lock().unwrap();
        let a = ag.list.iter_mut().find(|a| a.id == id1).unwrap();
        a.users = 1;
        a.retiring_users = 1;
    }
    assert_eq!(
        settled_alias_scope(arena_res),
        TexAliasScope::TextureOnlyAlias,
        "arena with co-user still held in late_release must not report Unaliased"
    );
    assert!(!texture_is_known_unaliased(arena_res));
    // Setting users == 0 fails closed to MayAliasBuffer, and an overlapping idle arena keeps
    // overlapping PAGES targets out of Unaliased (TextureOnlyAlias when zero buffer overlap).
    {
        let mut ag = ARENAS.lock().unwrap();
        let a = ag.list.iter_mut().find(|a| a.id == id1).unwrap();
        a.users = 0;
        a.retiring_users = 0;
        ag.list.push(Arena {
            dev: 0x7E57_A2E0,
            base: arena_va + PAGE,
            size: PAGE,
            align: PAGE,
            heap: dummy_heap.clone(),
            users: 0,
            retiring_users: 0,
            idle_since: None,
            id: id2,
        });
    }
    assert_eq!(settled_alias_scope(arena_res), TexAliasScope::MayAliasBuffer);
    assert!(!texture_is_known_unaliased(arena_res));
    unsafe {
        let overlap_pages_res = 0x7E57_A2E0_0099usize;
        let _pages_guard = register_test_page_target_for_unaliased(overlap_pages_res, arena_va, 1);
        assert_eq!(
            settled_alias_scope(overlap_pages_res),
            TexAliasScope::TextureOnlyAlias,
            "PAGES target overlapping an idle ARENAS entry (zero buffer overlap) must be TextureOnlyAlias"
        );
        assert!(
            !texture_is_known_unaliased(overlap_pages_res),
            "PAGES target overlapping an idle ARENAS entry (users == 0) must not be Unaliased"
        );
    }
    if let Some(m) = ARENA_OF.lock().unwrap().as_mut() {
        m.remove(&arena_res);
    }
    ARENAS
        .lock()
        .unwrap()
        .list
        .retain(|a| a.id != id1 && a.id != id2);

    // 3. Deferred entries:
    //    - Unmaterialized placeholder -> `false`
    //    - Materialized non-reserved (committed) -> `false`
    //    - Materialized reserved backed by exclusive PAGES (`users == 1`) -> `true`
    //    - External overlapping deferred entry -> `false`
    let def_placeholder = 0x7E57_DEF0_0001usize;
    let def_ext = 0x7E57_DEF0_0002usize;
    let def_va = 0x7E57_E000_0000usize;
    let real_tex = make_tex();
    let real_raw = real_tex.as_raw() as usize;
    let make_def_entry = |va: usize, mat: Option<ID3D12Resource>, reserved: bool| DeferredEntry {
        dev_key: 0x7E57_DEF0,
        va,
        desc: tex_desc,
        initial_state: 0,
        console_bytes: Some(PAGE as u64),
        placeholder_array: 1,
        prefer_committed: false,
        prefer_small_tex: false,
        is_castable_alias: false,
        ever_materialized: false,
        ended_saved_bytes: 0,
        oom_retry_after: None,
        deferred_bytes: PAGE as u64,
        committed_bytes: 0,
        materialized: mat,
        materialized_reserved: reserved,
        materialized_l0: false,
        texels: None,
        touch_mask: 0,
        min_srv_mip: None,
        whole_upload_due: false,
        fallback_reason: None,
        fallback_uploaded: false,
        fallback_srv_mip_mask: std::sync::atomic::AtomicU32::new(0),
    };
    unsafe {
        let _pages_guard = register_test_page_target_for_unaliased(real_raw, def_va, 1);

        // Unmaterialized deferred entry fails closed.
        {
            let mut g = DEFERRED.lock().unwrap();
            g.get_or_insert_with(HashMap::new)
                .insert(def_placeholder, make_def_entry(def_va, None, false));
            DEFERRED_LIVE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        assert!(!texture_is_known_unaliased(def_placeholder));

        // Materialized committed (non-reserved) fails closed.
        {
            let mut g = DEFERRED.lock().unwrap();
            let e = g.as_mut().unwrap().get_mut(&def_placeholder).unwrap();
            e.materialized = Some(real_tex.clone());
            e.materialized_reserved = false;
        }
        assert!(!texture_is_known_unaliased(def_placeholder));

        // Materialized reserved DEFERRED entry backed by exclusive PAGES returns true.
        {
            let mut g = DEFERRED.lock().unwrap();
            g.as_mut().unwrap().get_mut(&def_placeholder).unwrap().materialized_reserved = true;
        }
        assert_unaliased(
            def_placeholder,
            "materialized reserved DEFERRED entry backed by exclusive PAGES must be unaliased",
        );

        // External overlapping placement flips `def_placeholder` back to fail-closed.
        let _ = placements::placed_with_raw(
            def_ext,
            def_va,
            def_va,
            (def_va, def_va + PAGE),
            Backing::Pages(0x7E57_DEF0),
            Kind::Sampled,
            &tex_desc,
        );
        assert!(
            !texture_is_known_unaliased(def_placeholder),
            "overlapping external deferred placement must fail closed"
        );
        placements::gone(def_ext);
        assert_unaliased(
            def_placeholder,
            "removing overlapping placement restores unaliased status for reserved DEFERRED entry",
        );

        // Clean up DEFERRED entry.
        let removed: Option<DeferredEntry> = {
            let mut g = DEFERRED.lock().unwrap();
            let e = g.as_mut().and_then(|m| m.remove(&def_placeholder));
            if e.is_some() {
                DEFERRED_LIVE_COUNT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            }
            e
        };
        drop(removed);
    }

    // 4. Untracked committed textures (`va == 0`) fail closed (`MayAliasBuffer`), while VA-tracked
    //    committed textures (`va != 0`) classify as `Unaliased` when isolated, `TextureOnlyAlias`
    //    when overlapping another texture, and fail closed (`MayAliasBuffer`) once marked retiring
    //    or overlapping a console buffer.
    let pc_committed = 0x7E57_C0FF_0001usize;
    let va_committed = 0x7E57_C0FF_0002usize;
    let c_va_a = 0x7E57_F800_0000usize;
    let pages_overlap_res = 0x7E57_C0FF_0099usize;
    note_committed_texture(pc_committed, 0, 0);
    assert_eq!(
        settled_alias_scope(pc_committed),
        TexAliasScope::MayAliasBuffer,
        "untracked committed textures (va == 0) must fail closed to MayAliasBuffer"
    );
    assert!(!texture_is_known_unaliased(pc_committed));
    forget_committed_texture(pc_committed);

    note_committed_texture(va_committed, c_va_a, 2 * PAGE);
    assert_eq!(
        settled_alias_scope(va_committed),
        TexAliasScope::Unaliased,
        "isolated VA-backed committed texture with zero overlaps must be Unaliased"
    );
    assert_unaliased(va_committed, "an Unaliased scope must be known unaliased");
    unsafe {
        let _pages_guard = register_test_page_target_for_unaliased(pages_overlap_res, c_va_a, 1);
        assert_eq!(
            settled_alias_scope(va_committed),
            TexAliasScope::TextureOnlyAlias,
            "VA-backed committed texture overlapping a PAGES target must be TextureOnlyAlias"
        );
        assert_eq!(
            settled_alias_scope(pages_overlap_res),
            TexAliasScope::TextureOnlyAlias,
            "PAGES target overlapping a VA-backed committed texture must be TextureOnlyAlias"
        );
        assert!(
            !texture_is_known_unaliased(pages_overlap_res),
            "PAGES target overlapping a VA-backed committed texture must not be Unaliased"
        );
        // Marking committed texture retiring fails closed on the retiring handle while still
        // keeping its VA range guarded against the overlapping PAGES target until final disposal.
        mark_committed_texture_retiring(va_committed);
        assert_eq!(settled_alias_scope(va_committed), TexAliasScope::MayAliasBuffer);
        assert_eq!(settled_alias_scope(pages_overlap_res), TexAliasScope::TextureOnlyAlias);
        forget_committed_texture(va_committed);
        assert_unaliased(
            pages_overlap_res,
            "forgetting overlapping VA-backed committed texture restores unaliased PAGES status",
        );
    }

    // 4b. Multi-user `PAGES` (`users > 1`) with zero buffer overlap -> `TextureOnlyAlias`;
    //     overlapping console buffer -> `MayAliasBuffer` (strict fail-closed).
    unsafe {
        let shared_pages_res = 0x7E57_5A4E_0001usize;
        let shared_va = 0x7E57_FB00_0000usize;
        let _shared_guard = register_test_page_target_for_unaliased(shared_pages_res, shared_va, 2);
        assert_eq!(
            settled_alias_scope(shared_pages_res),
            TexAliasScope::TextureOnlyAlias,
            "multi-user PAGES (users > 1) with zero buffer overlap must be TextureOnlyAlias"
        );
        assert!(!texture_is_known_unaliased(shared_pages_res));

        let fake_buf = 0x7E57_B0FF_0001usize;
        crate::hle::d3d12x::real::note_test_late_release_uma_buffer(fake_buf, shared_va, PAGE);
        assert_eq!(
            settled_alias_scope(shared_pages_res),
            TexAliasScope::MayAliasBuffer,
            "overlapping console buffer must fail closed to MayAliasBuffer"
        );
        crate::hle::d3d12x::real::forget_late_release_uma_buffer(fake_buf);
        assert_eq!(settled_alias_scope(shared_pages_res), TexAliasScope::TextureOnlyAlias);
    }

    // 5. `MapTitlePhysicalPages` / `PhysBlock` remapped or active physical pages fail closed even
    //    when mapped at `V1 == P_home` or away at `V1 != P_home`, and dirty/out-of-span tiles fail closed.
    unsafe {
        let dirty_res = 0x7E57_F1A0_0001usize;
        let dirty_va = 0x7E57_FA00_0000usize;
        let guard_dirty = register_test_page_target_for_unaliased(dirty_res, dirty_va, 1);
        assert_unaliased(dirty_res, "clean PAGES target starts unaliased");
        {
            let mut devs = pages::PAGES.lock().unwrap();
            let p = devs.get_mut(&guard_dirty.dev_key).unwrap().as_mut().unwrap();
            p.mapped_dirty.insert(dirty_res);
        }
        assert!(
            !texture_is_known_unaliased(dirty_res),
            "PAGES target with pending mapped_dirty remap must fail closed"
        );
        {
            let mut devs = pages::PAGES.lock().unwrap();
            let p = devs.get_mut(&guard_dirty.dev_key).unwrap().as_mut().unwrap();
            p.mapped_dirty.remove(&dirty_res);
            p.targets.get_mut(&dirty_res).unwrap().used[0] = dirty_va + 0x10_0000;
            p.pages.insert(dirty_va + 0x10_0000, Page { tile: (0, 0), users: 1, idle_since: None });
        }
        assert!(
            !texture_is_known_unaliased(dirty_res),
            "PAGES target whose tile key moved to a distinct physical home must fail closed"
        );
        drop(guard_dirty);

        if crate::gpu::uma::get().is_some() {
            let (mut n, mut phys) = (1usize, [0usize; 1]);
            if crate::hle::kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, phys.as_mut_ptr()) == 1 {
                let home = crate::hle::kernelx::MapTitlePhysicalPages(
                    std::ptr::null_mut(),
                    1,
                    0,
                    4,
                    phys.as_mut_ptr(),
                ) as usize;
                assert_ne!(home, 0);
                // Even when placed right at `P_home`, active `MapTitlePhysicalPages` / `PhysBlock`
                // must fail closed (`V2` could alias the same physical page!).
                let phys_at_home_res = 0x7E57_F1A0_0002usize;
                let _home_guard = register_test_page_target_for_unaliased(phys_at_home_res, home, 1);
                assert!(
                    !texture_is_known_unaliased(phys_at_home_res),
                    "PAGES target overlapping active MapTitlePhysicalPages/PhysBlock at P_home must fail closed"
                );
                drop(_home_guard);

                let alias_va = crate::hle::kernelx::VirtualAlloc(
                    std::ptr::null(),
                    PAGE,
                    windows_sys::Win32::System::Memory::MEM_RESERVE,
                    windows_sys::Win32::System::Memory::PAGE_READWRITE,
                ) as usize;
                assert_ne!(alias_va, 0);
                assert_eq!(
                    crate::hle::kernelx::MapTitlePhysicalPages(
                        alias_va as *mut c_void,
                        1,
                        0,
                        4,
                        phys.as_mut_ptr(),
                    ) as usize,
                    alias_va
                );
                let phys_away_res = 0x7E57_F1A0_0003usize;
                let _away_guard = register_test_page_target_for_unaliased(phys_away_res, alias_va, 1);
                assert!(
                    !texture_is_known_unaliased(phys_away_res),
                    "PAGES target mapped away from P_home must fail closed"
                );
                drop(_away_guard);
                let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, phys.as_mut_ptr());
                crate::hle::kernelx::VirtualFree(
                    alias_va as *mut c_void,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
        }
    }
}

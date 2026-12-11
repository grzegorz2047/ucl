use super::*;

#[test]
fn reserved_pool_reuses_matching_key_isolates_state_and_evicts_fifo() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let k_common = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
    let k_srv = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
    let mut desc2 = desc;
    desc2.Width = 512;
    let k_512 = ReservedKey::from_desc(&desc2, D3D12_RESOURCE_STATE_COMMON.0 as u32);

    let mut pool = ReservedPool::new(2);
    assert_eq!(pool.push(k_common, 0x1000, 1), None);
    assert_eq!(pool.push(k_srv, 0x2000, 1), None);
    // State mismatch does not cross-hit.
    assert_eq!(pool.take(&k_512), None);
    // Third push evicts oldest (0x1000) FIFO.
    assert_eq!(pool.push(k_512, 0x3000, 4), Some(0x1000));
    assert_eq!(pool.take(&k_common), None);
    assert_eq!(pool.take(&k_srv), Some((0x2000, 1)));
    assert_eq!(pool.take(&k_512), Some((0x3000, 4)));
    assert_eq!(pool.live_gen.len(), 0);
    assert_eq!(pool.order.len(), 0);

    // Zero-cap pool immediately returns pushed objects for release.
    let mut disabled = ReservedPool::new(0);
    assert_eq!(disabled.push(k_common, 0x4000, 1), Some(0x4000));
}

#[test]
fn recycled_texture_stays_owned_until_its_mapping_mark_completes() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let key = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
    let mut pool = ReservedPool::new(1);
    let mut pending = std::collections::VecDeque::from([PendingRecycle { key, raw: 0x1000, total: 1, mark: 2 }]);
    assert!(promote_pending(&mut pool, &mut pending, 1).is_empty());
    assert_eq!(pool.take(&key), None, "the pending resource cannot be reused before its mark");
    assert_eq!(pool.push(key, 0x2000, 1), None);
    assert_eq!(pool.push(key, 0x3000, 1), Some(0x2000));
    assert_eq!(pending.len(), 1, "pool pressure cannot evict the pending resource");
    assert_eq!(promote_pending(&mut pool, &mut pending, 2), vec![0x3000]);
    assert!(pending.is_empty());
    assert_eq!(pool.take(&key), Some((0x1000, 1)));
}

#[test]
fn reserved_pool_repark_tombstones_stale_order_and_preserves_fifo() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: DXGI_FORMAT_BC1_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let k_a = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
    let k_b = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
    let mut desc_c = desc;
    desc_c.Width = 512;
    let k_c = ReservedKey::from_desc(&desc_c, D3D12_RESOURCE_STATE_COMMON.0 as u32);

    // Repeated take -> repark below cap must not accumulate unbounded stale order entries,
    // even when an older entry stays parked at the front of the queue.
    let mut pool = ReservedPool::new(4);
    assert_eq!(pool.push(k_a, 0x1000, 1), None);
    assert_eq!(pool.push(k_b, 0x2000, 1), None);
    for _ in 0..100 {
        assert_eq!(pool.take(&k_b), Some((0x2000, 1)));
        assert_eq!(pool.push(k_b, 0x2000, 1), None);
    }
    assert_eq!(pool.live_gen.len(), 2);
    assert!(pool.order.len() <= 16, "stale order entries accumulated: {}", pool.order.len());

    // At cap, a reparked pointer must be ordered by its current parking time, not its original one.
    let mut cap2 = ReservedPool::new(2);
    assert_eq!(cap2.push(k_a, 0x1000, 1), None); // gen 0
    assert_eq!(cap2.push(k_b, 0x2000, 1), None); // gen 1
    assert_eq!(cap2.take(&k_a), Some((0x1000, 1))); // tombstones gen 0
    assert_eq!(cap2.push(k_a, 0x1000, 1), None); // gen 2 (newer than 0x2000)
    // Third entry at cap=2 must evict 0x2000 (gen 1), NOT reparked 0x1000 (gen 2).
    assert_eq!(cap2.push(k_c, 0x3000, 4), Some(0x2000));
    assert_eq!(cap2.take(&k_b), None);
    assert_eq!(cap2.take(&k_a), Some((0x1000, 1)));
    assert_eq!(cap2.take(&k_c), Some((0x3000, 4)));
    assert_eq!(cap2.live_gen.len(), 0);
    assert_eq!(cap2.order.len(), 0);

    // Non-front stale entry at cap: push A, B, C; take+repark B so stale B(1) remains
    // behind A(0); pushing D evicts A(0), then pushing E must skip stale B(1) and evict C(2).
    let mut cap3 = ReservedPool::new(3);
    assert_eq!(cap3.push(k_a, 0x1000, 1), None);
    assert_eq!(cap3.push(k_b, 0x2000, 1), None);
    assert_eq!(cap3.push(k_c, 0x3000, 4), None);
    assert_eq!(cap3.take(&k_b), Some((0x2000, 1)));
    assert_eq!(cap3.push(k_b, 0x2000, 1), None);
    assert_eq!(cap3.push(k_a, 0x4000, 1), Some(0x1000));
    assert_eq!(cap3.push(k_a, 0x5000, 1), Some(0x3000));
    assert_eq!(cap3.take(&k_b), Some((0x2000, 1)));
}

#[test]
fn reserved_resource_recycle_unmaps_reuses_and_remaps_on_gpu() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let Some(mut pages) = Pages::new(&dev) else {
            return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 9,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut r: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
        let res = r.unwrap();
        let raw = res.into_raw() as usize;
        let raw_ptr = raw as *mut c_void;
        let borrowed = ID3D12Resource::from_raw_borrowed(&raw_ptr).unwrap();
        let mut total = 0u32;
        dev.GetResourceTiling(borrowed, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        assert!(total >= 1);

        let key = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
        let BindOutcome::Bound(used1, extra1) = pages.bind(&dev, borrowed, 0x2000_0000, Some(total as u64 * PAGE as u64), total) else {
            panic!("initial bind");
        };
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        pages.queue.Wait(&gate, 1).unwrap();
        pages.unmap(borrowed, total);
        pages.release_tiles(used1, extra1, std::time::Instant::now(), false);
        let mark = pages.value;
        pages.pending_recycles.push_back(PendingRecycle { key, raw, total, mark });
        let before_completion = pages.fence.GetCompletedValue();
        let early = promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, before_completion);
        let early_hit = pages.reserved_pool.take(&key);
        gate.Signal(1).unwrap();
        let _ = pages.fence.SetEventOnCompletion(mark, windows::Win32::Foundation::HANDLE::default());
        assert!(before_completion < mark, "the mapping queue was held behind the gate");
        assert!(early.is_empty() && early_hit.is_none(), "a pending unmap must not publish the texture");
        assert_eq!(pages.pending_recycles.len(), 1);
        assert!(promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, pages.fence.GetCompletedValue()).is_empty());
        assert!(pages.pending_recycles.is_empty());

        // Mismatched state does not reuse it.
        let wrong_state = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
        assert_eq!(pages.reserved_pool.take(&wrong_state), None);

        // Matching desc + state pops the exact same resource and rebinds cleanly to a new VA.
        let (reused_raw, reused_total) = pages.reserved_pool.take(&key).expect("recycle hit");
        assert_eq!(reused_raw, raw);
        assert_eq!(reused_total, total);
        let reused_ptr = reused_raw as *mut c_void;
        let reused = ID3D12Resource::from_raw_borrowed(&reused_ptr).unwrap();
        let BindOutcome::Bound(used2, extra2) = pages.bind(&dev, reused, 0x2010_0000, Some(total as u64 * PAGE as u64), reused_total) else {
            panic!("rebind after recycle");
        };
        pages.unmap(reused, reused_total);
        pages.release_tiles(used2, extra2, std::time::Instant::now(), false);
        // Wait for unmap on the tile-mapping queue before dropping the resource and heaps.
        let _ = pages.fence.SetEventOnCompletion(pages.value, windows::Win32::Foundation::HANDLE::default());
        drop(ID3D12Resource::from_raw(reused_raw as *mut c_void));
    }
}

#[test]
fn reserved_resource_with_private_data_is_excluded_from_recycle() {
    use crate::hle::d3d12x::{late_release, real, title_textures};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        real::adopt(dev.as_raw(), real::Kind::Device);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 9,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let desc_bytes: [u8; 0x38] = std::mem::transmute(desc);
        let backing = vec![0u8; 256 * 1024];
        let va = ((backing.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

        let place = |slot_va: usize| -> Option<*mut c_void> {
            let mut ppv: *mut c_void = std::ptr::null_mut();
            let hr = place_on_pages(
                &dev,
                dev.as_raw(),
                slot_va,
                &desc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                Some(64 * 1024),
                false,
                false,
                riid,
                &mut ppv,
            )?;
            assert!(hr >= 0 && !ppv.is_null());
            let _ = title_textures::register(dev.as_raw(), ppv, slot_va, &desc_bytes, D3D12_RESOURCE_STATE_COMMON);
            Some(ppv)
        };

        let Some(raw_a) = place(va) else {
            return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
        };
        let custom_guid = windows::core::GUID::from_u128(0x11223344_5566_7788_99aa_bbccddeeff01);
        let iface_guid = windows::core::GUID::from_u128(0x11223344_5566_7788_99aa_bbccddeeff02);
        let payload: u32 = 0xDEAD_BEEF;
        {
            let a = ID3D12Resource::from_raw_borrowed(&raw_a).unwrap();
            a.SetPrivateData(&custom_guid, 4, Some(&payload as *const u32 as *const c_void)).unwrap();
            let mut got = 0u32;
            let mut sz = 4u32;
            a.GetPrivateData(&custom_guid, &mut sz, Some(&mut got as *mut u32 as *mut c_void)).unwrap();
            assert_eq!(got, payload);
        }
        // Release A through its adopted vtable; private data excludes it from the recycle pool.
        drop(ID3D12Resource::from_raw(raw_a));
        late_release::drain_known(true);

        // Matching texture B must behave like a fresh resource (no stale private data).
        let raw_b = place(va).expect("place B");
        {
            let b = ID3D12Resource::from_raw_borrowed(&raw_b).unwrap();
            let mut got = 0u32;
            let mut sz = 4u32;
            assert!(
                b.GetPrivateData(&custom_guid, &mut sz, Some(&mut got as *mut u32 as *mut c_void)).is_err(),
                "private data leaked from released texture A into fresh texture B"
            );
            // Also verify SetPrivateDataInterface excludes B from reuse.
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            b.SetPrivateDataInterface(&iface_guid, &fence).unwrap();
            drop(fence);
        }
        drop(ID3D12Resource::from_raw(raw_b));
        late_release::drain_known(true);

        // Matching texture C must have no leaked interface data; untagged C then recycles into D.
        let raw_c = place(va).expect("place C");
        {
            let c = ID3D12Resource::from_raw_borrowed(&raw_c).unwrap();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let mut sz = std::mem::size_of::<*mut c_void>() as u32;
            assert!(
                c.GetPrivateData(&iface_guid, &mut sz, Some(&mut ptr as *mut *mut c_void as *mut c_void)).is_err(),
                "SetPrivateDataInterface leaked from released texture B into fresh texture C"
            );
        }
        drop(ID3D12Resource::from_raw(raw_c));
        late_release::drain_known(true);

        // C may still be held by the mapping queue after its title-side Release.
        let start = std::time::Instant::now();
        let pending_mark = loop {
            late_release::drain_known(true);
            let g = PAGES.lock().unwrap();
            let pages = g.get(&(dev.as_raw() as usize)).and_then(Option::as_ref).unwrap();
            if pages.reserved_pool.live_gen.contains_key(&(raw_c as usize)) {
                break None;
            }
            if let Some(item) = pages.pending_recycles.iter().find(|p| p.raw == raw_c as usize) {
                break Some((pages.fence.clone(), item.mark));
            }
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "C did not reach the recycle queue");
            drop(g);
            std::thread::yield_now();
        };
        if let Some((fence, mark)) = pending_mark {
            let _ = fence.SetEventOnCompletion(mark, windows::Win32::Foundation::HANDLE::default());
            drain_recycled();
        }

        let raw_d = place(va).expect("place D");
        assert_eq!(raw_d, raw_c, "untagged texture C should still recycle into D");
        drop(ID3D12Resource::from_raw(raw_d));
        late_release::drain_known(true);
        sweep_idle_pages_for_test(dev.as_raw() as usize);
    }
}

#[test]
fn sweep_all_idle_for_reclaims_unexpired_unused_arenas_only_for_target_device() {
    let mut arenas = Arenas::<u32>::new();
    let now = std::time::Instant::now();
    let (Some((_, _, id_idle)), _) = arenas.take_for(1, 0x1000_0000, PAGE, PAGE, now, |_, _| Some(10)) else { panic!() };
    let (Some((_, _, _id_busy)), _) = arenas.take_for(1, 0x2000_0000, PAGE, PAGE, now, |_, _| Some(20)) else { panic!() };
    let (Some((_, _, id_other)), _) = arenas.take_for(2, 0x3000_0000, PAGE, PAGE, now, |_, _| Some(30)) else { panic!() };
    arenas.release(id_idle, now);
    arenas.release(id_other, now);
    // Too young for normal IDLE expiry, so sweep_dropped_for keeps both.
    assert!(arenas.sweep_dropped_for(1, now).is_empty());
    // Force OOM sweep reclaims only device 1's unused arena, keeping busy & device 2's arenas.
    assert_eq!(arenas.sweep_all_idle_for(1), vec![10]);
    assert_eq!(arenas.bytes_for(1), PAGE);
    assert_eq!(arenas.bytes_for(2), PAGE);
}

#[test]
fn reserved_pool_drain_excess_keeps_warmest_entries_and_drain_all_clears_all() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let key = |w: u64| {
        let mut d = desc;
        d.Width = w;
        ReservedKey::from_desc(&d, D3D12_RESOURCE_STATE_COMMON.0 as u32)
    };

    let mut pool = ReservedPool::new(16);
    for i in 1..=8usize {
        assert_eq!(pool.push(key(i as u64 * 64), i * 0x1000, 1), None);
    }
    // Repark entry 2 so it leaves a tombstone near the front and becomes the newest warm entry.
    assert_eq!(pool.take(&key(128)), Some((0x2000, 1)));
    assert_eq!(pool.push(key(128), 0x2000, 1), None);
    assert_eq!(pool.live_gen.len(), 8);

    // Keeping >= live count drains nothing.
    assert!(pool.drain_excess(8).is_empty());
    assert!(pool.drain_excess(64).is_empty());
    assert_eq!(pool.live_gen.len(), 8);

    // Drain down to 3 warmest entries: oldest 5 (0x1000, 0x3000, 0x4000, 0x5000, 0x6000) evict FIFO,
    // leaving newest 3 (0x7000, 0x8000, reparked 0x2000) warm and reusable.
    let evicted = pool.drain_excess(3);
    assert_eq!(evicted, vec![0x1000, 0x3000, 0x4000, 0x5000, 0x6000]);
    assert_eq!(pool.live_gen.len(), 3);
    assert_eq!(pool.take(&key(64)), None);
    assert_eq!(pool.take(&key(128)), Some((0x2000, 1)));
    assert_eq!(pool.live_gen.len(), 2);

    // Repush 0x2000, then verify drain_excess(0) and drain_all() both drain everything cleanly.
    assert_eq!(pool.push(key(128), 0x2000, 1), None);
    let mut rest = pool.drain_excess(0);
    rest.sort_unstable();
    assert_eq!(rest, vec![0x2000, 0x7000, 0x8000]);
    assert!(pool.live_gen.is_empty());
    assert!(pool.order.is_empty());
    assert!(pool.by_key.is_empty());

    assert_eq!(pool.push(key(64), 0x9000, 1), None);
    assert_eq!(pool.push(key(128), 0xA000, 1), None);
    let mut all = pool.drain_all();
    all.sort_unstable();
    assert_eq!(all, vec![0x9000, 0xA000]);
    assert!(pool.live_gen.is_empty());
    assert!(pool.order.is_empty());
    assert!(pool.by_key.is_empty());
}

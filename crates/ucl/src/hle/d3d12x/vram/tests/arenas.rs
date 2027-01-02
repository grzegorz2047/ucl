use super::*;

const MIB: usize = 1 << 20;

#[test]
fn an_arena_is_shared_at_its_addresses_and_otherwise_its_placements_size() {
    let (t, a0) = (Instant::now(), 0x1_0000_0000);
    let mut a = Arenas::new();
    let first = take(&mut a, a0, 70 * MIB, PAGE, t);
    assert_eq!(a.bytes(), 70 * MIB, "the placement's size, not 256 MiB");
    // the same address, and a smaller placement inside: the same memory
    assert_eq!(take(&mut a, a0, 70 * MIB, PAGE, t), first);
    assert_eq!(take(&mut a, a0 + 4 * MIB, 8 * MIB, PAGE, t), first);
    // one straddling its end gets an arena of its own size; so does an MSAA target that needs 4 MiB
    let straddle = take(&mut a, a0 + 64 * MIB, 70 * MIB, PAGE, t);
    let msaa = take(&mut a, a0 + 8 * MIB, 8 * MIB, 4 * MIB, t);
    assert!(straddle != first && msaa != first && msaa != straddle);
    assert_eq!(a.bytes(), (70 + 70 + 8) * MIB);
    // the newest arena holding an address is the one placements there share
    assert_eq!(take(&mut a, a0 + 64 * MIB, 4 * MIB, PAGE, t), straddle);
}

#[test]
fn an_arena_no_resource_uses_goes_after_two_seconds() {
    let (t, a0) = (Instant::now(), 0x1_0000_0000);
    let mut a = Arenas::new();
    let id = take(&mut a, a0, 70 * MIB, PAGE, t);
    a.release(id, t);
    // placed again within 2 s: the same memory (with what it holds)
    assert_eq!(take(&mut a, a0, 70 * MIB, PAGE, t + Duration::from_secs(1)), id);
    a.release(id, t + Duration::from_secs(1));
    take(&mut a, a0 + 512 * MIB, MIB, PAGE, t + Duration::from_secs(3) + Duration::from_millis(1));
    assert_eq!(a.bytes(), MIB, "the idle arena went");
}

/// The retail game's pattern (HANDOFF): targets packed back to back over 3.5 GB of its
/// addresses and placed again and again, each round at the last round's addresses or a third
/// of a target further on, so placements straddle earlier ones. Main's 256 MiB arenas merged
/// straddled arenas into growing unions while the old ones lived on (15 GB in 2 s).
#[test]
fn streamed_targets_stay_bounded() {
    const S: usize = 64 * MIB; // a 3840x2160 D32S8, rounded
    const K: usize = 8; // targets a round
    const SPAN: usize = 3584 * MIB;
    let (t0, a0) = (Instant::now(), 0x1_0000_0000usize);
    let mut a = Arenas::new();
    let mut live: std::collections::VecDeque<Vec<u64>> = std::collections::VecDeque::new();
    let mut bytes = Vec::new();
    for r in 0..400usize {
        let now = t0 + Duration::from_millis(500 * r as u64);
        let start = ((r / 2) * S / 3) % (SPAN - K * S) & !(PAGE - 1);
        live.push_back((0..K).map(|k| take(&mut a, a0 + start + k * S, S, PAGE, now)).collect());
        // a target lives three rounds (1.5 s)
        if live.len() > 3 {
            for id in live.pop_front().unwrap() {
                a.release(id, now);
            }
        }
        bytes.push(a.bytes());
    }
    // live: 3 rounds of targets; idle and kept (< 2 s): 4 more
    let most = *bytes.iter().max().unwrap();
    assert!(most <= 7 * K * S, "{most} bytes of arenas");
    let early = *bytes[20..120].iter().max().unwrap();
    let late = *bytes[300..].iter().max().unwrap();
    assert!(late <= early, "arenas grow over time: {early} then {late} bytes");
}

/// On the GPU: D32S8 targets 256 MiB apart take their own size of video memory, not an arena
/// of 256 MiB each; depth and stencil survive a clear, CopyResource and a read of both planes;
/// arenas no target uses go. Needs a hardware adapter (skips on WARP).
#[test]
fn d32s8_targets_take_their_own_size_of_video_memory() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Some(adapter) = crate::gpu::adapter::for_test(&factory) else { return };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            return;
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev.filter(|d| tier2(d)) else { return };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let memory: IDXGIAdapter3 = adapter.cast().unwrap();
        let local = || {
            let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let _ = memory.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
            i.CurrentUsage
        };
        let sample = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
        let tex = |w: u64, h: u32| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w, Height: h, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32G8X24_TYPELESS, SampleDesc: sample, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default() };
        let ds = D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 };
        let clear = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: ds } };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let place_at = |va: usize, d: &D3D12_RESOURCE_DESC| {
            let mut p = std::ptr::null_mut();
            let hr = place(dev.as_raw(), va, d, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32, &clear as *const _ as *const c_void, None, riid, &mut p);
            assert!(hr.is_some_and(|hr| hr >= 0) && !p.is_null(), "D32S8 target at {va:#x}");
            ID3D12Resource::from_raw(p)
        };

        // 14 4K targets over 3.5 GB of addresses
        let dev_key = dev.as_raw() as usize;
        let dev_arenas = || ARENAS.lock().unwrap().bytes_for(dev_key);
        let big = tex(3840, 2160);
        let size = dev.GetResourceAllocationInfo(0, &[big]).SizeInBytes as usize;
        let (used0, arenas0) = (local(), dev_arenas());
        let targets: Vec<ID3D12Resource> = (0..14).map(|k| place_at(0x40_0000_0000 + k * 256 * MIB, &big)).collect();
        let (used, arenas) = (local().saturating_sub(used0) as usize, dev_arenas() - arenas0);
        println!("14 D32S8 3840x2160 targets ({size} bytes each): {arenas} bytes of arenas, {used} bytes more local video memory");
        assert!(arenas <= 14 * size.next_multiple_of(PAGE), "{arenas} bytes of arenas");
        assert!(used < 14 * 256 * MIB, "{used} bytes of video memory");
        drop(targets);

        // clear one, copy it to another, read both planes back
        let small = tex(64, 64);
        let (a, b) = (place_at(0x48_0000_0000, &small), place_at(0x48_1000_0000, &small));
        let dsv_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
        let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart();
        let view = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
        dev.CreateDepthStencilView(&a, Some(&view), dsv);
        let mut layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut total = 0u64;
        dev.GetCopyableFootprints(&small, 0, 2, 0, Some(layouts.as_mut_ptr()), None, None, Some(&mut total));
        let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: sample, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
        let mut readback: Option<ID3D12Resource> = None;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).unwrap();
        let readback = readback.unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let barrier = |r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| {
            let t = D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: from, StateAfter: to };
            D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(t) }, ..Default::default() }
        };
        list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.25, 0x5A, None);
        list.ResourceBarrier(&[barrier(&a, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE), barrier(&b, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyResource(&b, &a);
        list.ResourceBarrier(&[barrier(&b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        for (plane, layout) in layouts.iter().enumerate() {
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *layout } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&b), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: plane as u32 } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        // no event: returns when the fence has the value
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).unwrap();
        let bytes = std::slice::from_raw_parts(p as *const u8, total as usize);
        let row = |plane: usize, y: usize| layouts[plane].Offset as usize + y * layouts[plane].Footprint.RowPitch as usize;
        for y in [0, 31, 63] {
            let depth = f32::from_le_bytes(bytes[row(0, y)..row(0, y) + 4].try_into().unwrap());
            assert_eq!((depth, bytes[row(1, y)]), (0.25, 0x5A), "row {y}: depth, stencil");
        }
        readback.Unmap(0, None);
        drop((list, alloc, queue, dsv_heap, readback, fence));
        drop((a, b));
        crate::hle::d3d12x::late_release::drain_known(true);

        // 2 s later the arenas no target uses are let go: one new target's is all that is left
        std::thread::sleep(IDLE + Duration::from_millis(100));
        let last = place_at(0x50_0000_0000, &small);
        let small_size = dev.GetResourceAllocationInfo(0, &[small]).SizeInBytes as usize;
        assert_eq!(dev_arenas() - arenas0, small_size.next_multiple_of(PAGE));
        drop(last);
    }
}

/// Reproduces the multi-pool streaming churn pattern on the active D3D12 driver (comparing
/// scattered cross-heap `UpdateTileMappings` against single-heap contiguous
/// `UpdateTileMappings`, both with `FLAG_NONE` and per-texture `Signal`):
/// `cargo test -p ucl --lib -- --ignored --exact hle::d3d12x::vram::tests::arenas::churn_update_tile_mappings_timing --nocapture`
#[test]
#[ignore]
fn churn_update_tile_mappings_timing() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("D3D12 device");
        let dev = dev.unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        const HEAPS: usize = 64;
        const TILES_PER_TEX: usize = 32; // 2 MiB tiled texture
        const TEX_COUNT: usize = 256;
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: 64 * PAGE as u64,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_NONE,
        };
        let mut heaps = Vec::with_capacity(HEAPS);
        for _ in 0..HEAPS {
            let mut h: Option<ID3D12Heap> = None;
            dev.CreateHeap(&heap_desc, &mut h).unwrap();
            heaps.push(h.unwrap());
        }
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let make_textures = || -> Vec<ID3D12Resource> {
            (0..TEX_COUNT)
                .map(|_| {
                    let mut r: Option<ID3D12Resource> = None;
                    dev.CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                    r.unwrap()
                })
                .collect()
        };

        // BEFORE pattern: flat-FIFO cooling scatters each 32-tile texture across 32 heaps,
        // calling UpdateTileMappings(FLAG_NONE) per heap + Signal per texture.
        let old_res = make_textures();
        let mut fval = 0u64;
        let t0 = Instant::now();
        let mut old_calls = 0usize;
        for (k, r) in old_res.iter().enumerate() {
            let tiles: Vec<Tile> = (0..TILES_PER_TEX).map(|i| (((k + i) % HEAPS) as u32, (i % 64) as u32)).collect();
            let mut hs: Vec<u32> = tiles.iter().map(|t| t.0).collect();
            hs.sort_unstable();
            hs.dedup();
            for h in hs {
                let ranges = heap_ranges(h, &tiles);
                let flags: Vec<D3D12_TILE_RANGE_FLAGS> = ranges.iter().map(|x| if x.0 { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP }).collect();
                let offsets: Vec<u32> = ranges.iter().map(|x| x.1).collect();
                let counts: Vec<u32> = ranges.iter().map(|x| x.2).collect();
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles.len() as u32, UseBox: false.into(), ..Default::default() };
                queue.UpdateTileMappings(r, 1, Some(&coord), Some(&region), &heaps[h as usize], ranges.len() as u32, Some(flags.as_ptr()), Some(offsets.as_ptr()), Some(counts.as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
                old_calls += 1;
            }
            fval += 1;
            queue.Signal(&fence, fval).unwrap();
        }
        let old_submit = t0.elapsed();
        fence.SetEventOnCompletion(fval, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let old_total = t0.elapsed();

        // AFTER pattern: per-heap contiguous TilePool -> 1 heap, 1 contiguous range,
        // D3D12_TILE_MAPPING_FLAG_NONE, per-texture Signal.
        let new_res = make_textures();
        let t1 = Instant::now();
        let mut new_calls = 0usize;
        for (k, r) in new_res.iter().enumerate() {
            let h = k % HEAPS;
            let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
            let region = D3D12_TILE_REGION_SIZE { NumTiles: TILES_PER_TEX as u32, UseBox: false.into(), ..Default::default() };
            let flag = D3D12_TILE_RANGE_FLAG_NONE;
            let off = 0u32;
            let cnt = TILES_PER_TEX as u32;
            queue.UpdateTileMappings(r, 1, Some(&coord), Some(&region), &heaps[h], 1, Some(&flag), Some(&off), Some(&cnt), D3D12_TILE_MAPPING_FLAG_NONE);
            new_calls += 1;
            fval += 1;
            queue.Signal(&fence, fval).unwrap();
        }
        let new_submit = t1.elapsed();
        fence.SetEventOnCompletion(fval, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let new_total = t1.elapsed();

        println!(
            "BEFORE ({TEX_COUNT} x 2MiB textures, {old_calls} UpdateTileMappings + {TEX_COUNT} Signals): submit={old_submit:?} gpu_done={old_total:?}"
        );
        println!(
            "AFTER  ({TEX_COUNT} x 2MiB textures, {new_calls} UpdateTileMappings + {TEX_COUNT} Signals): submit={new_submit:?} gpu_done={new_total:?}"
        );
        assert!(new_calls < old_calls);
    }
}

#[test]
fn overlapping_for_reports_misaligned_and_straddling_arenas() {
    let (t, a0) = (Instant::now(), 0x13_5700_7400usize);
    let mut a = Arenas::new();
    let first = take(&mut a, a0, 16 * PAGE, PAGE, t);
    // Misaligned offset inside `first` (0x1000 into a 64 KiB-aligned arena): take_existing fails,
    // overlapping_for flags `first` (helper `take` uses device key `1`).
    assert!(a.take_existing(1, a0 + 0x1000, PAGE, PAGE).is_none());
    let ov = a.overlapping_for(1, a0 + 0x1000, PAGE).expect("expected overlap with first arena");
    assert_eq!(ov, ArenaOverlap { id: first, base: a0, size: 16 * PAGE, align: PAGE });
    // Non-overlapping range past the end reports None.
    assert!(a.overlapping_for(1, a0 + 16 * PAGE, PAGE).is_none());
    // Different device reports None.
    assert!(a.overlapping_for(2, a0 + 0x1000, PAGE).is_none());
}

use super::*;

/// Overlapping textures shadow earlier ones so dead placements never re-upload over shared
/// `vram::Pages` tiles; different-range overlaps request unmapping while exact same-range
/// overlaps stay mapped; releasing a newer placement reactivates uncovered older ones.
#[test]
fn overlapping_placements_retire_superseded_entries() {
    let tex_16k = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let tex_64k = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
    assert_eq!((tex_16k.size(), tex_64k.size()), (0x4000, 0x1_0000));
    let entry = |va: usize, tex: &Arc<xg::Texture>, pending: bool, placed: bool| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex: Arc::clone(tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut tbl = Table::new();
    // Two adjacent placed 16 KiB textures + one placed 64 KiB texture after them.
    assert_eq!(tbl.insert(1, entry(0x10_0000, &tex_16k, true, true)), (1, vec![]));
    assert_eq!(tbl.insert(2, entry(0x10_4000, &tex_16k, true, true)), (1, vec![]));
    assert_eq!(tbl.insert(3, entry(0x11_0000, &tex_64k, false, true)), (0, vec![]));
    assert_eq!(tbl.by_res.len(), 3);
    // Exact same-range sibling over 2 shadows 2 without unmapping (tiles are shared).
    assert_eq!(tbl.insert(20, entry(0x10_4000, &tex_16k, false, true)), (-1, vec![]));
    assert!(!tbl.by_res.contains_key(&2) && tbl.shadowed.contains_key(&2));
    // A 64 KiB placed texture at 0x10_0000 supersedes 1, 20, and shadowed sibling 2 (all different range).
    let (delta, mut unmap) = tbl.insert(4, entry(0x10_0000, &tex_64k, true, true));
    unmap.sort_unstable();
    assert_eq!((delta, unmap), (0, vec![1, 2, 20]));
    assert!(tbl.by_res.contains_key(&3) && tbl.by_res.contains_key(&4));
    // Releasing 4 uncovers newest non-overlapping shadowed entries (1 and 20) and requests remap.
    let (removed, delta, mut remap, _) = tbl.remove(4);
    remap.sort_unstable();
    assert_eq!((removed, delta, remap), (true, 1, vec![1, 20]));
    assert!(tbl.by_res.contains_key(&1) && tbl.by_res.contains_key(&20) && tbl.shadowed.contains_key(&2));
    // Releasing 20 uncovers 2; releasing middle of a 3-chain still uncovers oldest when top goes.
    let (removed, _, remap, _) = tbl.remove(20);
    assert_eq!((removed, remap), (true, vec![2]));
    assert!(tbl.by_res.contains_key(&2));
    assert_eq!(tbl.insert(5, entry(0x10_8000, &tex_64k, true, true)).0, 1);
    assert_eq!(tbl.overlapping(0x10_0000, 0x1_0000), vec![(1, 0x10_0000), (2, 0x10_4000), (5, 0x10_8000)]);
    // Two committed resources with the exact same range coexist; a shifted one shadows them.
    assert_eq!(tbl.insert(10, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
    assert_eq!(tbl.insert(11, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
    assert!(tbl.by_res.contains_key(&10) && tbl.by_res.contains_key(&11));
    assert_eq!(tbl.insert(12, entry(0x20_0000, &tex_64k, true, false)), (-1, vec![]));
    assert!(!tbl.by_res.contains_key(&10) && !tbl.by_res.contains_key(&11) && tbl.by_res.contains_key(&12));
}

/// Real GPU (#248): placed title textures share `vram::Pages` so streaming unreleased
/// overlapping placements stays bounded in video memory, superseded textures never corrupt
/// newer placements on shared tiles, 4 KiB-aligned neighbours never false-alias, and mip
/// chains (including packed mips), cubemap arrays (`extra_pages`) and 3D volumes upload intact.
#[test]
fn placed_title_textures_share_vram_and_preserve_pixels() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no adapter");
            return;
        };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: software adapter");
            return;
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no D3D12 device");
            return;
        };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: tiled tier < 2");
            return;
        }
        // An adapter that reports tier 2 but refuses a reserved cube with packed mips
        // (GitHub's runner) does not run the shared-page path this test is about.
        {
            let mut cube: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(&console_desc(3, 256, 256, 6, 9, 28, 0x105)).as_ptr() as *const _);
            cube.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
            let mut r: Option<ID3D12Resource> = None;
            if dev.CreateReservedResource(&cube, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_err() || r.is_none() {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: this adapter makes no reserved cube with mips");
                return;
            }
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let Some(uma) = crate::gpu::uma::get() else {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no UMA");
            return;
        };
        let pool_size = 16usize << 20;
        let Some(base) = uma.alloc(pool_size, 0x1_0000).map(|p| p as usize) else {
            println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: UMA alloc failed");
            return;
        };
        let memory: IDXGIAdapter3 = adapter.cast().unwrap();
        let local_vram = || {
            let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let _ = memory.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
            i.CurrentUsage
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let place_tex = |va: usize, desc: &[u8; 0x38]| -> ID3D12Resource {
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, desc.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            assert!(super::super::super::vram::is_placed_texture(p as usize), "expected shared vram::Pages texture at {va:#x}");
            ID3D12Resource::from_raw(p)
        };
        let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
            let tex = xg::Texture::new(desc).unwrap();
            let s = tex.texels().unwrap();
            let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
            bytes.fill(0);
            if s.depth > 0 {
                for (m, l) in s.chain.levels.iter().enumerate() {
                    let pat: Vec<u8> = (0..l.width * l.height * l.depth * s.bpe as usize).map(|k| seed.wrapping_add(m as u8).wrapping_add((k * 13) as u8)).collect();
                    s.chain.tile_volume(bytes, m, &pat);
                }
            } else {
                for slice in 0..s.array as usize {
                    let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
                    for (m, l) in s.chain.levels.iter().enumerate() {
                        let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize).map(|k| seed.wrapping_add((slice * 31 + m * 7) as u8).wrapping_add((k * 13) as u8)).collect();
                        s.chain.tile_level(dst, m, slice, &pat);
                    }
                }
            }
        };
        let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                super::super::super::vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let slice_pitch = fp.Footprint.RowPitch as usize * rows as usize;
            let mut out = Vec::with_capacity(fp.Footprint.Depth as usize * rows as usize * row_bytes as usize);
            for z in 0..fp.Footprint.Depth as usize {
                for y in 0..rows as usize {
                    out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(z * slice_pitch + y * fp.Footprint.RowPitch as usize), row_bytes as usize));
                }
            }
            rb.Unmap(0, None);
            out
        };

        // 1. Streaming 512 unreleased 1 MiB textures (512 MiB placed) across 16 MiB stays bounded
        // with zero additional page growth after the 16 MiB working set is covered.
        let dev_key = dev.as_raw() as usize;
        // Sweep any idle pages left by earlier tests so the 2 s idle timeout cannot expire them
        // mid-loop and skew `dev_pages() - pages0` or `pages16`.
        super::super::super::vram::sweep_idle_pages_for_test(dev_key);
        let dev_pages = || super::super::super::vram::page_bytes_for(dev_key).0;
        let stream_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 64KB_S, 1 MiB
        let (pages0, vram0, kept0) = (dev_pages(), local_vram(), counts().0);
        let mut leaked_refs = Vec::with_capacity(512);
        for k in 0..16usize {
            leaked_refs.push(place_tex(base + k * (1 << 20), &stream_desc));
        }
        let (pages16, vram16) = (dev_pages(), local_vram());
        for k in 16..512usize {
            leaked_refs.push(place_tex(base + (k % 16) * (1 << 20), &stream_desc));
        }
        let (pages_delta, vram_delta, vram_after_fill, kept_delta) = (
            dev_pages() - pages0,
            local_vram().saturating_sub(vram0) as usize,
            local_vram().saturating_sub(vram16) as usize,
            counts().0 - kept0,
        );
        println!("512 unreleased 1 MiB textures over 16 MiB: +{pages_delta} B pages (after fill: +{} B), +{vram_delta} B local VRAM (after fill: +{vram_after_fill} B), +{kept_delta} active kept", dev_pages() - pages16);
        assert_eq!(pages_delta, 16 << 20, "pages must equal covered 16 MiB, not 512 MiB");
        assert_eq!(dev_pages(), pages16, "no pages added after working set is covered");
        // (the process's local video memory is not asserted: other GPU tests in the process
        // allocate at the same time - on an RX 9070 it read +672 MB under --test-threads=4 and
        // stayed within the bound alone; the page count above is what this change controls)
        let _ = vram_after_fill;
        assert_eq!(kept_delta, 16, "superseded placements must be retired from active tracking");

        // 2. Overlap integrity (rows 4, 5, 6) + unmap/remap on different-range overlap:
        // (a) Exact same range: old object sees new uploads (row 4); releasing new object
        // reactivates old object for subsequent CPU rewrites (row 6).
        let same_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
        let same_a = place_tex(base + 0x1000, &same_desc); // 4 KiB offset too!
        write_tiled(base + 0x1000, &same_desc, 0x1A);
        refresh(queue.as_raw());
        let same_b = place_tex(base + 0x1000, &same_desc);
        write_tiled(base + 0x1000, &same_desc, 0x2B);
        refresh(queue.as_raw());
        let want_2b = subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap()).swap_remove(0).data;
        assert_eq!(read_sub(&same_b, 0), want_2b, "row 3: new placement readback");
        assert_eq!(read_sub(&same_a, 0), want_2b, "row 4: older exact-range alias shares tiles");
        drop(same_b);
        write_tiled(base + 0x1000, &same_desc, 0x3C);
        refresh(queue.as_raw());
        assert_eq!(read_sub(&same_a, 0), subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap())[0].data, "row 6: releasing newer placement reactivates older one");
        drop(same_a);

        // (b) Partial / different-range overlap (row 5 + unmap dead tail + remap on release):
        let old_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 1 MiB
        let new_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
        drop(leaked_refs);
        let old_res = place_tex(base, &old_desc);
        write_tiled(base, &old_desc, 0xAA);
        refresh(queue.as_raw());
        assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data);
        // Place B at base + 256 KiB (overlaps old_res tail); writing into old_res's first
        // 256 KiB must NOT re-upload old_res over B (row 5).
        let new_res = place_tex(base + 0x4_0000, &new_desc);
        write_tiled(base + 0x4_0000, &new_desc, 0x55);
        refresh(queue.as_raw());
        let want_b = subresources(base + 0x4_0000, &xg::Texture::new(&new_desc).unwrap()).swap_remove(0).data;
        *(base as *mut u8) ^= 0xFF; // dirty page outside B, inside old_res
        refresh(queue.as_raw());
        assert_eq!(read_sub(&new_res, 0), want_b, "row 5: stale shadowed texture corrupted B");
        // Releasing B remaps previously-unmapped old_res cleanly and restores its pixels.
        drop(new_res);
        write_tiled(base, &old_desc, 0xD4);
        refresh(queue.as_raw());
        assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data, "reactivated unmapped texture remapped cleanly");
        drop(old_res);

        // 3. 4 KiB-aligned adjacent textures inside one 64 KiB page + straddling page boundary,
        // plus reclaiming dead extra_pages when overwritten by a larger placement without Release.
        let d16 = console_desc(3, 64, 64, 1, 1, 28, 0x105); // 4KB_S, 16 KiB
        let d64 = console_desc(3, 128, 128, 1, 1, 28, 0x105); // 4KB_S, 64 KiB
        let adj_specs = [(0x0000usize, d16, 0x11u8), (0x4000, d16, 0x22), (0x8000, d16, 0x33), (0xC000, d64, 0x44), (0x1_C000, d16, 0x55)];
        let adj: Vec<_> = adj_specs.iter().map(|&(off, d, _)| place_tex(base + off, &d)).collect();
        for &(off, d, seed) in &adj_specs {
            write_tiled(base + off, &d, seed);
        }
        refresh(queue.as_raw());
        for (r, &(off, d, _)) in adj.iter().zip(&adj_specs) {
            assert_eq!(read_sub(r, 0), subresources(base + off, &xg::Texture::new(&d).unwrap())[0].data, "4 KiB neighbour at +{off:#x} crosstalk");
        }
        let pages_before_reuse = dev_pages();
        // Binding sweeps pages idle for two seconds, so the device-wide count can fall
        // here even when this placement shares the extra tile it already has.
        let first = adj[1].as_raw() as usize;
        let before = super::super::super::vram::mapped_tiles_for(dev_key, first);
        let reused = place_tex(base + 0x4000, &d16);
        if super::super::super::vram::is_placed_texture(first) {
            let before = before.expect("the first unaligned placement is mapped");
            assert!(!before.1.is_empty(), "a 16 KiB texture in a 64 KiB page uses an extra tile");
            assert_eq!(
                super::super::super::vram::mapped_tiles_for(dev_key, first).as_ref(),
                Some(&before),
                "the first placement keeps its tiles when the va is placed again",
            );
            assert_eq!(
                super::super::super::vram::mapped_tiles_for(dev_key, reused.as_raw() as usize).as_ref().map(|t| &t.1),
                Some(&before.1),
                "reusing unaligned va must share extra_pages tile",
            );
        } else {
            assert_eq!(dev_pages(), pages_before_reuse, "reusing unaligned va must share extra_pages tile");
        }
        // Overwrite the first 64 KiB (covering +0x0000, +0x4000 (both adj[1] & reused), +0x8000, +0xC000)
        // WITHOUT releasing adj/reused: dead extra_pages (+0x4000, +0x8000) must drop immediately!
        let cover = place_tex(base, &d64);
        let pages_after_cover = dev_pages();
        assert!(pages_after_cover < pages_before_reuse, "superseded unaligned extra_pages must be reclaimed immediately ({pages_before_reuse} -> {pages_after_cover})");
        drop((cover, reused, adj));

        // 4. Full mip chain (standard + packed mips, RGBA8 & BC7), tiny all-packed mips,
        // 6-slice cubemap (exercises extra_pages reuse), and 3D volume texture (Tier 3).
        let shapes = [
            ("2D 512x512 RGBA8 10 mips", console_desc(3, 512, 512, 1, 10, 28, 0x109)),
            ("2D 1024x1024 BC7 11 mips", console_desc(3, 1024, 1024, 1, 11, 98, 0x109)),
            ("2D 64x64 RGBA8 all-packed 7 mips", console_desc(3, 64, 64, 1, 7, 28, 0x105)),
            ("2D 256x256x6 cubemap 9 mips", console_desc(3, 256, 256, 6, 9, 28, 0x105)),
            ("3D 64x64x64 4 mips", console_desc(4, 64, 64, 64, 4, 28, 0x105)),
        ];
        for (label, d) in shapes {
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(dev.as_raw(), base as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "{label}: hr {hr:#x}");
            let res = ID3D12Resource::from_raw(p);
            let is_3d = u32::from_le_bytes(d[0..4].try_into().unwrap()) == 4;
            let array = u16::from_le_bytes(d[0x1C..0x1E].try_into().unwrap());
            let placed = super::super::super::vram::is_placed_texture(res.as_raw() as usize);
            if array > 1 && !is_3d {
                // arrays and cubes with packed mips: a driver may refuse them reserved (GitHub's
                // runner did with this cube); the texture is then committed – what the pixels
                // below check either way
                if !placed {
                    println!("{label}: not reserved on this adapter (committed instead)");
                }
            } else if (!is_3d || opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0)
                && !(is_3d
                    && xg::Texture::new(&d)
                        .unwrap()
                        .texels()
                        .is_some_and(|s| s.first_tail < s.chain.levels.len()))
            {
                assert!(placed, "{label} should use shared vram::Pages");
            } else if is_3d
                && xg::Texture::new(&d)
                    .unwrap()
                    .texels()
                    .is_some_and(|s| s.first_tail < s.chain.levels.len())
            {
                assert!(
                    !placed,
                    "{label} has an XG packed mip tail; use the committed detile/upload path"
                );
            }
            write_tiled(base, &d, 0x71);
            refresh(queue.as_raw());
            let want = subresources(base, &xg::Texture::new(&d).unwrap());
            for (sub, exp) in want.iter().enumerate() {
                assert_eq!(read_sub(&res, sub as u32), exp.data, "{label}: subresource {sub} mismatch");
            }
            // Placing a second cubemap at the same va must reuse every tile including extra_pages.
            if label.contains("cubemap") {
                // Binding sweeps unrelated targets idle for two seconds, so a device-wide
                // byte count can fall here even when every tile of this cube is shared.
                let mappings = super::super::super::vram::tile_mappings_for(dev.as_raw() as usize, res.as_raw() as usize).expect("cube is mapped");
                assert!(!mappings.0.is_empty() || !mappings.1.is_empty(), "cube must have mapped tiles");
                let res2 = place_tex(base, &d);
                assert_eq!(super::super::super::vram::tile_mappings_for(dev.as_raw() as usize, res2.as_raw() as usize).as_ref(), Some(&mappings),
                    "the second cube must reuse every title-page and extra-page tile");
                assert_eq!(super::super::super::vram::tile_mappings_for(dev.as_raw() as usize, res.as_raw() as usize).as_ref(), Some(&mappings),
                    "the original cube must keep the same tile mappings");
                println!("{label}: reused {} title-page tiles and {} extra-page tiles", mappings.0.len(), mappings.1.len());
                drop(res2);
            }
            drop(res);
        }
        super::super::super::vram::sweep_idle_pages_for_test(dev_key);
        uma.free(base);
    }
}

#[test]
fn range_is_fully_watched_handles_gaps_and_adjacent_spans() {
    let watched = [(0x10_0000usize, 0x1_0000usize), (0x11_0000, 0x2_0000), (0x20_0000, 0x1_0000)];
    assert!(range_is_fully_watched(0x10_0000, 0x8000, &watched));
    // Spanning two adjacent watched ranges is fully watched.
    assert!(range_is_fully_watched(0x10_F000, 0x4000, &watched));
    assert!(range_is_fully_watched(0x10_0000, 0x3_0000, &watched));
    // Crossing an unwatched gap or starting outside watched ranges is not fully watched.
    assert!(!range_is_fully_watched(0x12_F000, 0x2000, &watched));
    assert!(!range_is_fully_watched(0x13_0000, 0x1000, &watched));
    assert!(!range_is_fully_watched(0x0F_F000, 0x2000, &watched));
    assert!(!range_is_fully_watched(0x30_0000, 0x4000, &watched));
    assert!(!range_is_fully_watched(0x10_0000, 0x1000, &[]));
}

#[test]
fn sample_fingerprint_detects_start_mid_and_end_changes_in_large_textures() {
    let mut small = vec![0u8; 32 * 1024];
    let h0 = unsafe { sample_fingerprint(small.as_ptr() as usize, small.len()) };
    small[12345] = 0x5A;
    let h1 = unsafe { sample_fingerprint(small.as_ptr() as usize, small.len()) };
    assert_ne!(h0, h1, "small texture mutation must change fingerprint");

    let mut large = vec![0u8; 256 * 1024];
    let base = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
    // Start 16 KiB slice
    large[1024] = 0x11;
    let hs = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
    assert_ne!(base, hs, "start-slice write must change fingerprint");
    // Middle 16 KiB slice
    large[128 * 1024] = 0x22;
    let hm = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
    assert_ne!(hs, hm, "mid-slice write must change fingerprint");
    // End 16 KiB slice
    let last = large.len() - 1;
    large[last] = 0x33;
    let he = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
    assert_ne!(hm, he, "end-slice write must change fingerprint");
}

#[test]
fn gpu_owned_alias_generations_restore_the_previous_address_owner() {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let entry = |cpu_backed: bool| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va: 0x20_0000,
        src: 0x20_0000,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: !cpu_backed,
        gpu_writers: Vec::new(),
        cpu_backed,
        placed: !cpu_backed,
        unmapped: false,
        generation: 0,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut t = Table::new();
    t.insert(1, entry(true));
    let cpu_generation = t.by_res[&1].generation;
    t.insert(2, entry(false));
    let first_gpu_generation = t.by_res[&2].generation;
    assert!(t.shadowed.contains_key(&1));
    t.insert(3, entry(false));
    assert!(t.shadowed.contains_key(&2));
    assert!(t.by_res[&3].generation > first_gpu_generation && first_gpu_generation > cpu_generation);

    t.remove(3);
    assert!(t.by_res.contains_key(&2), "the previous exact-range GPU alias returns");
    t.remove(2);
    assert!(t.by_res.get(&1).is_some_and(|e| e.cpu_backed && e.generation == cpu_generation));
}

/// The count of the textures the CPU backs stays that of the table through all the ways an
/// entry becomes active or leaves: placed over others, the same object again, uncovered by a
/// release, retired with its range.
#[test]
fn the_count_of_cpu_backed_textures_follows_the_table() {
    let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109);
    let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
    let size = tex.size() as usize;
    let entry = |va: usize, cpu_backed: bool, placed: bool| Entry {
        device: 0,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: cpu_backed,
        gpu_written: !cpu_backed,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed,
        placed,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut t = Table::new();
    let (mut x, mut seen) = (0x2545_F491_4F6C_DD1Du64, [0usize; 4]);
    for step in 0..4000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let (res, va) = (1 + (x >> 8) as usize % 24, 0x10_0000_0000 + ((x >> 20) as usize % 24) * (size / 2));
        let shadowed = t.shadowed.len();
        match (x >> 40) % 8 {
            0..=3 => {
                seen[0] += usize::from(t.by_res.contains_key(&res));
                t.insert(res, entry(va, x >> 50 & 1 != 0, x >> 51 & 1 != 0));
                seen[1] += usize::from(t.shadowed.len() > shadowed);
            }
            4..=6 => {
                t.remove(res);
                seen[2] += usize::from(t.shadowed.len() < shadowed && !t.by_res.contains_key(&res));
            }
            _ => seen[3] += t.retire_range(va, va + size).1,
        }
        assert_eq!(t.cpu_backed, t.by_res.values().filter(|e| e.cpu_backed).count(), "after step {step}");
        assert_eq!(
            t.coarse.values().copied().sum::<u32>() as usize,
            t.by_res
                .values()
                .filter(|e| e.cpu_backed)
                .map(|e| {
                    let s = e.tex.size() as usize;
                    ((e.src + s.max(1) - 1) >> SRC_COARSE_SHIFT) - (e.src >> SRC_COARSE_SHIFT) + 1
                })
                .sum::<usize>(),
            "coarse counts must match only active cpu_backed entries after step {step}"
        );
    }
    assert!(seen.iter().all(|&n| n > 50), "each way was taken: {seen:?}");
}

#[test]
fn gpu_owned_textures_do_not_populate_coarse_watch_or_src_pieces() {
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let mk = |va: usize, cpu_backed: bool| Entry {
        device: 1,
        committed_bytes: 0,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        paged: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: cpu_backed,
        gpu_written: false,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed,
        placed: true,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: !cpu_backed,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut t = Table::new();
    let gpu_va = 0x4000_0000usize;
    let cpu_va = 0x5000_0000usize;
    let _ = t.insert(0x1001, mk(gpu_va, false));
    assert!(t.coarse.is_empty(), "GPU-owned texture must not add coarse watch blocks");
    assert!(t.touched_by(&[gpu_va]).is_empty(), "GPU-owned texture must not enter src_pieces");

    let _ = t.insert(0x1002, mk(cpu_va, true));
    let cpu_block = cpu_va >> SRC_COARSE_SHIFT;
    assert_eq!(t.coarse.get(&cpu_block).copied(), Some(1));
    assert!(t.touched_by(&[cpu_va]).contains(&0x1002));

    let _ = t.remove(0x1001);
    assert_eq!(t.coarse.get(&cpu_block).copied(), Some(1));
    let _ = t.remove(0x1002);
    assert!(t.coarse.is_empty());
    assert!(t.touched_by(&[cpu_va]).is_empty());
}

/// `refresh`, for a test that holds `REFRESH` itself (`hold_refresh_for_test`).
unsafe fn refresh_held(queue: &ID3D12CommandQueue) {
    let _ = own_work(|| refresh_once(queue.as_raw(), true, None, &[], &[]));
}

#[test]
fn superseded_unmapped_target_skips_upload_then_uploads_whole_once_on_remap() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else {
            println!("SKIPPED superseded_unmapped_target: no adapter");
            return;
        };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            println!("SKIPPED superseded_unmapped_target: software adapter");
            return;
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else {
            println!("SKIPPED superseded_unmapped_target: no D3D12 device");
            return;
        };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            println!("SKIPPED superseded_unmapped_target: tiled tier < 2");
            return;
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let Some(uma) = crate::gpu::uma::get() else {
            println!("SKIPPED superseded_unmapped_target: no UMA");
            return;
        };
        let Some(base) = uma.alloc(4usize << 20, 0x1_0000).map(|p| p as usize) else {
            println!("SKIPPED superseded_unmapped_target: UMA alloc failed");
            return;
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let place_tex = |va: usize, desc: &[u8; 0x38]| -> ID3D12Resource {
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::device_x::create_placed_resource_x(
                dev.as_raw(),
                va as u64,
                desc.as_ptr(),
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                riid,
                &mut p,
            );
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            ID3D12Resource::from_raw(p)
        };
        let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
            let tex = xg::Texture::new(desc).unwrap();
            let s = tex.texels().unwrap();
            let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
            bytes.fill(0);
            for slice in 0..s.array as usize {
                let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
                for (m, l) in s.chain.levels.iter().enumerate() {
                    let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize)
                        .map(|k| seed.wrapping_add((k * 13) as u8))
                        .collect();
                    s.chain.tile_level(dst, m, slice, &pat);
                }
            }
        };
        let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                super::super::super::vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts(
                    (p as *const u8).add(y * fp.Footprint.RowPitch as usize),
                    row_bytes as usize,
                ));
            }
            rb.Unmap(0, None);
            out
        };

        // (a submission of another test looks at every texture and would upload these between the steps)
        let _refresh = hold_refresh_for_test();
        let old_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
        let old_res = place_tex(base, &old_desc);
        let old_raw = old_res.as_raw() as usize;
        write_tiled(base, &old_desc, 0x11);
        refresh_held(&queue);
        let want_11 = subresources(base, &xg::Texture::new(&old_desc).unwrap()).swap_remove(0).data;
        assert_eq!(read_sub(&old_res, 0), want_11);

        // Queue new CPU bytes, then unmap `old_res` directly in `vram::Pages` to simulate the
        // completed `HeldUnmap` race while `old_res` stays live in `TEXTURES::by_res`.
        write_tiled(base, &old_desc, 0x5A);
        let want_5a = subresources(base, &xg::Texture::new(&old_desc).unwrap()).swap_remove(0).data;
        let existed = super::super::super::placements::register_for_test(old_raw, base);
        let dev_key = dev.as_raw() as usize;
        super::super::super::vram::force_unmapped_for_test(dev_key, old_raw);

        // Let `refresh` itself hit `upload_rounds` -> `vram::pin_upload_if_mapped(old_raw)`:
        // must skip (0 bytes uploaded, no blind RETRY push) and record `upload_skipped_while_unmapped`.
        let retry_before = retry_len_for_test();
        let bytes_before = uploaded_bytes_for_test();
        refresh_held(&queue);
        assert_eq!(retry_len_for_test(), retry_before, "unmapped skip must not spin in RETRY");
        assert_eq!(uploaded_bytes_for_test(), bytes_before, "unmapped skip must upload 0 bytes");
        assert!(
            super::super::super::vram::upload_skipped_while_unmapped_for_test(dev_key, old_raw),
            "refresh must have hit the unmapped skip path in upload_rounds"
        );

        // Now remap `old_res` — must call `note_vram_tiles_rebound` -> whole re-upload pending.
        let outcome = super::super::super::vram::remap_if_unmapped(&old_res);
        assert_eq!(outcome, super::super::super::vram::RemapOutcome::Mapped);
        assert!(
            !super::super::super::vram::upload_skipped_while_unmapped_for_test(dev_key, old_raw),
            "remap must clear upload_skipped_while_unmapped"
        );
        let pending_after_remap = TEXTURES.lock().unwrap().by_res.get(&old_raw).is_some_and(|e| e.pending);
        assert!(pending_after_remap, "remap after unmapped skip must queue whole re-upload");

        // First refresh uploads ALL 0x5A bytes once.
        refresh_held(&queue);
        let bytes_after_first = uploaded_bytes_for_test();
        assert!(bytes_after_first > bytes_before, "first refresh after remap must upload bytes");
        assert_eq!(read_sub(&old_res, 0), want_5a, "all bytes must upload after remap");
        let pending_after_upload = TEXTURES.lock().unwrap().by_res.get(&old_raw).is_some_and(|e| e.pending);
        assert!(!pending_after_upload, "re-upload must complete in one refresh");

        // Second refresh without CPU writes must NOT re-upload.
        refresh_held(&queue);
        assert_eq!(
            uploaded_bytes_for_test(),
            bytes_after_first,
            "second refresh without CPU writes must upload 0 extra bytes"
        );

        super::super::super::placements::unregister_for_test(old_raw, existed);
        drop(old_res);
    }
}

/// Regression for #4155 (`36780e3`): a CPU-backed UAV target (`e.cpu_backed && e.target &&
/// !e.gpu_written`) whose pixels were written by the GPU (not recorded copies) must survive an
/// unmap + remap cycle when no CPU upload was skipped while unmapped. When a CPU upload *was*
/// skipped while unmapped, remap emits `WholeIncludeTarget` so the new CPU bytes still land.
#[test]
fn superseded_uav_target_preserves_gpu_pattern_on_remap_unless_cpu_upload_skipped() {
    let _vram_guard = super::super::super::vram::VRAM_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let Ok(adapter) = factory.EnumAdapters1(0) else {
            println!("SKIPPED superseded_uav_target: no adapter");
            return;
        };
        if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
            println!("SKIPPED superseded_uav_target: software adapter");
            return;
        }
        let mut dev: Option<ID3D12Device> = None;
        let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
        let Some(dev) = dev else {
            println!("SKIPPED superseded_uav_target: no D3D12 device");
            return;
        };
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        if dev
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut opts as *mut _ as *mut c_void,
                std::mem::size_of_val(&opts) as u32,
            )
            .is_err()
            || opts.ResourceHeapTier.0 < 2
            || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            println!("SKIPPED superseded_uav_target: tiled tier < 2");
            return;
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let Some(uma) = crate::gpu::uma::get() else {
            println!("SKIPPED superseded_uav_target: no UMA");
            return;
        };
        let Some(base) = uma.alloc(4usize << 20, 0x1_0000).map(|p| p as usize) else {
            println!("SKIPPED superseded_uav_target: UMA alloc failed");
            return;
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mk_uav_desc = |w: u64, h: u32| {
            let mut d = console_desc(3, w, h, 1, 1, 28, 0x109);
            d[0x30..0x34].copy_from_slice(&4u32.to_le_bytes()); // ALLOW_UNORDERED_ACCESS
            d
        };
        let place_uav = |va: usize, desc: &[u8; 0x38]| -> ID3D12Resource {
            let pc: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(
                super::super::super::device_x::pc_resource_desc(desc).as_ptr() as *const _,
            );
            let bytes = xg::Texture::new(desc).unwrap().size();
            let mut p = std::ptr::null_mut();
            let hr = super::super::super::vram::place(
                dev.as_raw(),
                va,
                &pc,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
                std::ptr::null(),
                Some(bytes),
                riid,
                &mut p,
            )
            .expect("vram::place must accept UAV 2D texture");
            assert!(hr >= 0 && !p.is_null(), "vram::place failed: {hr:#x}");
            ID3D12Resource::from_raw(p)
        };
        let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
            let tex = xg::Texture::new(desc).unwrap();
            let s = tex.texels().unwrap();
            let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
            bytes.fill(0);
            for slice in 0..s.array as usize {
                let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
                for (m, l) in s.chain.levels.iter().enumerate() {
                    let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize)
                        .map(|k| seed.wrapping_add((k * 13) as u8))
                        .collect();
                    s.chain.tile_level(dst, m, slice, &pat);
                }
            }
        };
        let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
            let rd = r.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
            dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: total,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rb,
            )
            .unwrap();
            let rb = rb.unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&rb),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(r),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.Close().unwrap();
            own_work(|| {
                super::super::super::vram::before_execute(&queue);
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                texture::wait(&dev, &queue).unwrap();
            });
            let mut p = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut p)).unwrap();
            let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
            for y in 0..rows as usize {
                out.extend_from_slice(std::slice::from_raw_parts(
                    (p as *const u8).add(y * fp.Footprint.RowPitch as usize),
                    row_bytes as usize,
                ));
            }
            rb.Unmap(0, None);
            out
        };

        // (a submission of another test looks at every texture and would upload these between the steps)
        let _refresh = hold_refresh_for_test();
        let uav_desc = mk_uav_desc(256, 256); // 256 KiB (4 pages)
        let uav_res = place_uav(base, &uav_desc);
        let uav_raw = uav_res.as_raw() as usize;
        register(dev.as_raw(), uav_res.as_raw(), base, &uav_desc, D3D12_RESOURCE_STATE_COMMON)
            .expect("register small UAV target");
        {
            let t = TEXTURES.lock().unwrap();
            let e = t.by_res.get(&uav_raw).expect("uav registered");
            assert!(e.cpu_backed && e.target && !e.gpu_written && e.placed);
        }

        super::super::super::vram::DIAG_KEYS.lock().unwrap().push(uav_raw);
        let look = |at: &str, want: &[u8], dev_key: usize, holder: usize| {
            let got = read_sub(&uav_res, 0);
            if got == want { return; }
            let zeros = got.iter().filter(|&&b| b == 0).count();
            println!("[diag] MISMATCH {at}: {zeros} of {} zero; tiles {:?} holder {:?}; queue waited {} of {}; memory {:x?}", got.len(),
                super::super::super::vram::mapped_tiles_for(dev_key, uav_raw), super::super::super::vram::mapped_tiles_for(dev_key, holder),
                super::super::super::vram::waited_for_test(dev_key, queue.as_raw() as usize), super::super::super::vram::mapping_value_for_test(dev_key),
                std::slice::from_raw_parts(base as *const u8, 16));
            for n in 1..=10 {
                std::thread::sleep(std::time::Duration::from_millis(50));
                let g = read_sub(&uav_res, 0);
                println!("[diag] again after {} ms: {} holder zeros {}", n * 50, if g == want { "RIGHT" } else { "wrong" }, 0);
            }
        };
        // Initial CPU upload: 0x11.
        write_tiled(base, &uav_desc, 0x11);
        refresh_held(&queue);
        let want_11 = subresources(base, &xg::Texture::new(&uav_desc).unwrap()).swap_remove(0).data;
        assert_eq!(read_sub(&uav_res, 0), want_11);

        // GPU UAV clear (no recorded CopyTextureRegion -> `e.gpu_written` stays false!).
        let cpu_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .unwrap();
        let gpu_heap: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .unwrap();
        let cpu_h = cpu_heap.GetCPUDescriptorHandleForHeapStart();
        let gpu_h = gpu_heap.GetGPUDescriptorHandleForHeapStart();
        dev.CreateUnorderedAccessView(&uav_res, None, None, cpu_h);
        dev.CreateUnorderedAccessView(&uav_res, None, None, gpu_heap.GetCPUDescriptorHandleForHeapStart());
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let barrier = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&uav_res),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetDescriptorHeaps(&[Some(gpu_heap.clone())]);
        list.ClearUnorderedAccessViewFloat(gpu_h, cpu_h, &uav_res, &[1.0, 0.0, 1.0, 1.0], &[]);
        list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
        list.Close().unwrap();
        own_work(|| {
            super::super::super::vram::before_execute(&queue);
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            texture::wait(&dev, &queue).unwrap();
        });
        let want_magenta: Vec<u8> = [0xFFu8, 0x00, 0xFF, 0xFF].repeat(256 * 256);
        assert_eq!(read_sub(&uav_res, 0), want_magenta, "UAV clear must fill target");
        {
            let t = TEXTURES.lock().unwrap();
            let e = t.by_res.get(&uav_raw).unwrap();
            assert!(!e.gpu_written && !e.pending);
        }

        // Overlapping GPU-owned resource keeps the 4 shared physical pages alive across unmap/remap.
        let holder_desc = mk_uav_desc(512, 256); // 512 KiB
        let holder_res = place_uav(base, &holder_desc);
        let existed = super::super::super::placements::register_for_test(uav_raw, base);
        // (it supersedes the target, whose tiles `late_release` takes from another thread at some
        // time after this, unless the title uses it again: it does, and only the steps below unmap)
        if std::env::var_os("UCL_DIAG_OLD").is_none() { assert!(super::super::super::placements::note_use_again(uav_raw), "the holder supersedes the target"); }
        let dev_key = dev.as_raw() as usize;

        // Case 1: unmap + remap with NO skipped CPU upload -> GPU magenta pattern MUST survive.
        super::super::super::vram::force_unmapped_for_test(dev_key, uav_raw);
        assert_eq!(
            super::super::super::vram::remap_if_unmapped(&uav_res),
            super::super::super::vram::RemapOutcome::Mapped
        );
        let pending_after_remap = TEXTURES.lock().unwrap().by_res.get(&uav_raw).is_some_and(|e| e.pending);
        assert!(!pending_after_remap, "remap without skipped CPU upload must not overwrite e.target");
        refresh_held(&queue);
        look("magenta", &want_magenta, dev_key, holder_res.as_raw() as usize);
        assert_eq!(
            read_sub(&uav_res, 0),
            want_magenta,
            "GPU-written UAV target must survive unmap+remap without skipped CPU upload"
        );

        // Case 2: CPU write + unmapped skip + remap -> WholeIncludeTarget uploads 0x5A.
        write_tiled(base, &uav_desc, 0x5A);
        let want_5a = subresources(base, &xg::Texture::new(&uav_desc).unwrap()).swap_remove(0).data;
        super::super::super::vram::force_unmapped_for_test(dev_key, uav_raw);
        refresh_held(&queue);
        assert!(super::super::super::vram::upload_skipped_while_unmapped_for_test(dev_key, uav_raw));
        assert_eq!(
            super::super::super::vram::remap_if_unmapped(&uav_res),
            super::super::super::vram::RemapOutcome::Mapped
        );
        assert!(
            TEXTURES.lock().unwrap().by_res.get(&uav_raw).is_some_and(|e| e.pending),
            "remap after skipped CPU upload must re-upload e.target"
        );
        refresh_held(&queue);
        look("5a", &want_5a, dev_key, holder_res.as_raw() as usize);
        super::super::super::vram::DIAG_KEYS.lock().unwrap().clear();
        assert_eq!(read_sub(&uav_res, 0), want_5a);

        super::super::super::placements::unregister_for_test(uav_raw, existed);
        forget(uav_raw);
        drop(holder_res);
        drop(uav_res);
    }
}

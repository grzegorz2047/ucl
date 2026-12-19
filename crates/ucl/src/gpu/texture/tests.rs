#![cfg(feature = "t-core-host")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[test]
fn submitted_objects_are_retained_when_the_fallback_wait_fails() {
    struct CountDrop<'a>(&'a std::sync::atomic::AtomicUsize);
    impl Drop for CountDrop<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let drops = std::sync::atomic::AtomicUsize::new(0);
    assert!(drop_after_wait(CountDrop(&drops), Ok(())).is_ok());
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 1);
    assert_eq!(drop_after_wait(CountDrop(&drops), Err("wait failed".into())).unwrap_err(), "wait failed");
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn shared_zero_mip_staging_compacts_and_clears_the_full_span() {
    // A 1024² R8 texture with five mips, including the driver's row and placement alignment.
    let layout = || Layout {
        fps: [0, 1_048_576, 1_310_720, 1_376_256, 1_409_024].into_iter()
            .zip([1024, 512, 256, 128, 64])
            .map(|(offset, width)| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R8_UNORM,
                    Width: width,
                    Height: width,
                    Depth: 1,
                    RowPitch: width.max(256),
                },
            }).collect(),
        rows: vec![1024, 512, 256, 128, 64],
        total: 1_425_216,
    };
    let zeros = [true, false, false, false, false];
    let mut original = BatchStaging::default();
    let mut shared = BatchStaging::default();
    let mut items = Vec::new();
    for _ in 0..8 {
        original.add(&mut layout(), &[]).unwrap();
        let mut l = layout();
        let base = shared.add(&mut l, &zeros).unwrap();
        items.push((l, base));
    }
    let old = original.zero_span().unwrap();
    let zero = shared.zero_span().unwrap();
    assert!(old.is_empty());
    assert_eq!(old.end, 11_403_072);
    assert_eq!(zero.end, 4_063_232);
    assert_eq!(staging_capacity(old.end), Some(16 << 20));
    assert_eq!(staging_capacity(zero.end), Some(4 << 20));
    for (l, base) in items {
        let offsets = StagingOffsets { base, zero: zero.start, zero_mips: &zeros };
        assert_eq!(offsets.at(0, l.fps[0].Offset), zero.start);
        for (k, fp) in l.fps.iter().enumerate().skip(1) {
            let at = offsets.at(k, fp.Offset);
            assert_eq!(at % PLACEMENT, 0);
            assert!(at + u64::from(fp.Footprint.RowPitch * l.rows[k]) <= zero.start);
            assert_eq!(fp.Footprint, layout().fps[k].Footprint);
        }
    }

    // A fully zero footprint uses whole pitched rows, including the last row of the
    // last slice, even when GetCopyableFootprints reports a shorter last row.
    let mut volume = Layout {
        fps: vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT_R8_UNORM, Width: 13, Height: 2, Depth: 3, RowPitch: 256,
            },
        }],
        rows: vec![2],
        total: 5 * 256 + 13,
    };
    let mut volume_batch = BatchStaging { data_bytes: 268, zero_bytes: 0 };
    volume_batch.add(&mut volume, &[true]).unwrap();
    let zero = volume_batch.zero_span().unwrap();
    assert_eq!(zero, 512..2048);
    let mut bytes = vec![0x72; 2049];
    unsafe { clear_staging_span(bytes.as_mut_ptr(), &zero); }
    assert!(bytes[..512].iter().all(|&b| b == 0x72));
    assert!(bytes[512..2048].iter().all(|&b| b == 0));
    assert_eq!(bytes[2048], 0x72);
}

fn image(format: u32, ty: ImageType, w: u32, h: u32, slices: u32, mips: u32, mode: u32, address: u64) -> Image {
    Image {
        address,
        format,
        width: w,
        height: h,
        depth: slices,
        ty,
        base_level: 0,
        last_level: mips - 1,
        max_mip: mips - 1,
        base_array: 0,
        dst_sel: [4, 5, 6, 7],
        swizzle_mode: mode,
        min_lod: 0.0,
    }
}

#[test]
fn texture_memory_spans_reject_empty_truncated_and_wrapping_addresses() {
    assert_eq!(checked_span(0x1000, 0x200).unwrap(), (0x1000, 0x1200));
    assert!(checked_span(0x1000, 0).unwrap_err().contains("empty"));
    assert!(checked_span(u64::MAX, 2).unwrap_err().contains("address"));
    assert!(checked_span((usize::MAX - 1) as u64, 2).unwrap_err().contains("overflows"));
    assert_eq!(checked_span((usize::MAX - 1) as u64, 1).unwrap(), (usize::MAX - 1, usize::MAX));
}

#[test]
fn upload_subresources_are_validated_before_unsafe_copying() {
    assert!(validate_subresources(&[]).is_err());
    let zero = Subresource { depth: 1, rows: 0, row_bytes: 4, data: vec![] };
    assert!(validate_subresources(&[zero]).unwrap_err().contains("zero dimension"));
    let short = Subresource { depth: 2, rows: 3, row_bytes: 4, data: vec![0; 23] };
    assert_eq!(validate_subresources(&[short]).unwrap_err(), "texture subresource 0 has 23 B, needs 24 B");
    let overflow = Subresource { depth: usize::MAX, rows: 2, row_bytes: 1, data: vec![] };
    assert!(validate_subresources(&[overflow]).unwrap_err().contains("size overflow"));
    let complete = Subresource { depth: 2, rows: 3, row_bytes: 4, data: vec![0; 25] };
    assert!(validate_subresources(&[complete]).is_ok());
}

#[test]
fn upload_requires_every_resource_subresource_exactly_once() {
    let mut rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        DepthOrArraySize: 3,
        MipLevels: 4,
        ..Default::default()
    };
    assert!(validate_subresource_count(&rd, 12).is_ok());
    assert_eq!(validate_subresource_count(&rd, 11).unwrap_err(), "texture upload has 11 subresources, resource requires 12");
    assert_eq!(validate_subresource_count(&rd, 13).unwrap_err(), "texture upload has 13 subresources, resource requires 12");
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd.DepthOrArraySize = 9;
    assert!(validate_subresource_count(&rd, 4).is_ok());
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    assert!(validate_subresource_count(&rd, 4).unwrap_err().contains("requires a texture"));
}

/// Random linear subresources for `t`, and the console memory they are, tiled.
fn console_texture(t: &Image) -> (Vec<Subresource>, Vec<u8>) {
    let p = placement(t, CONSOLE_PIPES).unwrap();
    let mut mem = vec![0u8; p.bytes];
    let mut subs = Vec::new();
    let mut n = 0x1234_5678u32;
    let mut random = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|_| {
                n ^= n << 13;
                n ^= n >> 17;
                n ^= n << 5;
                n as u8
            })
            .collect()
    };
    let chain = &p.chain;
    let e = 1usize << chain.layout.elem_log2;
    if matches!(t.ty, ImageType::D3) {
        for (i, l) in chain.levels.iter().enumerate() {
            let data = random(l.width * l.height * l.depth * e);
            chain.tile_volume(&mut mem, i, &data);
            subs.push(Subresource { rows: l.height, row_bytes: l.width * e, depth: l.depth, data });
        }
        return (subs, mem);
    }
    for s in 0..p.slices {
        let slice = &mut mem[s * chain.slice_bytes..(s + 1) * chain.slice_bytes];
        for (i, l) in chain.levels.iter().enumerate() {
            let data = random(l.width * l.height * e);
            chain.tile_level(slice, i, s, &data);
            subs.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * e, data });
        }
    }
    (subs, mem)
}

#[test]
fn subresources_of_a_mipped_array_from_console_memory() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let t = image(rgba8, ImageType::D2Array, 96, 40, 3, 6, 5, 0x10_0000 | 0x300);
    let (want, mem) = console_texture(&t);
    let p = placement(&t, CONSOLE_PIPES).unwrap();
    assert_eq!((p.start, p.slices, want.len()), (0x10_0000, 3, 18));
    assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
    assert!(subresources(&t, &mem[..mem.len() - 1], CONSOLE_PIPES).is_err());
}

#[test]
fn one_dimensional_arrays_ignore_tsharp_height_for_linear_and_tiled_layouts() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let gpu = device();
    for mode in [0, 1] {
        let t = image(rgba8, ImageType::D1Array, 33, 37, 2, 3, mode, 0x36_0000);
        let mut normalized = t;
        normalized.height = 1;
        assert_eq!(placement(&t, CONSOLE_PIPES).unwrap().bytes, placement(&normalized, CONSOLE_PIPES).unwrap().bytes);
        let (want, mem) = console_texture(&t);
        assert!(want.iter().all(|s| s.rows == 1));
        assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
        if let Some((dev, queue)) = &gpu {
            unsafe {
                let res = create(dev, queue, &t, &mem, CONSOLE_PIPES).unwrap();
                assert_eq!(read_back(dev, queue, &res, &want), want);
            }
        }
    }
}

#[test]
fn non_array_2d_ignores_tsharp_depth_for_linear_and_tiled_uploads() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let gpu = device();
    for mode in [0, 1] {
        let t = image(rgba8, ImageType::D2, 17, 3, 9, 2, mode, 0x37_0000);
        assert_eq!(desc::image_d3d12(&t).unwrap().0.DepthOrArraySize, 1);
        assert_eq!(placement(&t, CONSOLE_PIPES).unwrap().slices, 1);
        let (want, mem) = console_texture(&t);
        assert_eq!(subresources(&t, &mem, CONSOLE_PIPES).unwrap(), want);
        if let Some((dev, queue)) = &gpu {
            unsafe {
                let res = create(dev, queue, &t, &mem, CONSOLE_PIPES).unwrap();
                assert_eq!(read_back(dev, queue, &res, &want), want);
            }
        }
    }
}

#[test]
fn invalid_cube_face_ranges_are_rejected_before_placement() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let mut t = image(rgba8, ImageType::Cube, 16, 16, 5, 1, 1, 0x37_8000);
    assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("whole number of faces"));
    t.depth = 12;
    t.base_array = 12;
    assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("whole number of faces"));
    t.base_array = 6;
    assert!(placement(&t, CONSOLE_PIPES).is_ok());
}

#[test]
fn invalid_mip_counts_are_rejected_before_layout_shifts() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let mut t = image(rgba8, ImageType::D2, 8, 4, 1, 4, 0, 0x37_c000);
    assert!(placement(&t, CONSOLE_PIPES).is_ok());
    t.max_mip = 32;
    t.last_level = 32;
    assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("invalid"));
    t.max_mip = 4;
    t.last_level = 4;
    assert!(placement(&t, CONSOLE_PIPES).is_err());
    t.max_mip = 3;
    t.last_level = 2;
    t.base_level = 3;
    assert!(placement(&t, CONSOLE_PIPES).is_err());
}

#[test]
fn oversized_array_depth_is_rejected_before_placement_allocation() {
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let t = image(rgba8, ImageType::D2Array, 1, 1, u16::MAX as u32 + 1, 1, 1, 0x37_d000);
    assert!(placement(&t, CONSOLE_PIPES).err().unwrap().contains("invalid"));
    assert!(desc::image_d3d12(&t).is_none());
}

fn device() -> Option<(ID3D12Device, ID3D12CommandQueue)> {
    unsafe {
        let dev = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0).ok()?;
        let queue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
        Some((dev, queue))
    }
}

/// Every subresource of a PC texture, read back (rows of `row_bytes`).
unsafe fn read_back(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, subs: &[Subresource]) -> Vec<Subresource> {
    let rd = res.GetDesc();
    let n = subs.len();
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut nrows = vec![0u32; n];
    let mut total = 0u64;
    dev.GetCopyableFootprints(&rd, 0, n as u32, 0, Some(fps.as_mut_ptr()), Some(nrows.as_mut_ptr()), None, Some(&mut total));
    let mut rb: Option<ID3D12Resource> = None;
    let bd = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
    let rb = rb.unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
    list.ResourceBarrier(&[transition(res, SHADER_READ, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    for (k, fp) in fps.iter().enumerate() {
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(res), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: k as u32 } };
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
    }
    list.ResourceBarrier(&[transition(res, D3D12_RESOURCE_STATE_COPY_SOURCE, SHADER_READ)]);
    list.Close().unwrap();
    queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
    wait(dev, queue).unwrap();
    let mut p = std::ptr::null_mut();
    rb.Map(0, None, Some(&mut p)).unwrap();
    let out = subs
        .iter()
        .zip(fps.iter().zip(&nrows))
        .map(|(s, (fp, &nr))| {
            let pitch = fp.Footprint.RowPitch as usize;
            let mut data = Vec::with_capacity(s.depth * s.rows * s.row_bytes);
            for z in 0..s.depth {
                for y in 0..s.rows {
                    data.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + (z * nr as usize + y) * pitch), s.row_bytes));
                }
            }
            Subresource { rows: s.rows, row_bytes: s.row_bytes, depth: s.depth, data }
        })
        .collect();
    rb.Unmap(0, None);
    out
}

/// Tiled console memory → PC texture → read back = the linear data it was tiled from, for
/// every mip and slice: an RGBA8 array with 4 KB tiles, a BC7 cube with 64 KB tiles, 3D
/// textures (thick 4 KB / 64 KB, BC1 thick, linear) and a linear 2D texture.
#[test]
fn gpu_console_textures_upload_every_mip_and_slice() {
    let Some((dev, queue)) = device() else {
        println!("no D3D12 device – skipping");
        crate::gpu::recomp::runner::skip_test("no GPU");
        return;
    };
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let bc7 = desc::gfx10_format(DXGI_FORMAT_BC7_UNORM).unwrap();
    let bc1 = desc::gfx10_format(DXGI_FORMAT_BC1_UNORM).unwrap();
    let rgba16f = desc::gfx10_format(DXGI_FORMAT_R16G16B16A16_FLOAT).unwrap();
    for t in [
        image(rgba8, ImageType::D2Array, 200, 72, 3, 8, 5, 0x40_0000),
        image(bc7, ImageType::Cube, 256, 256, 6, 9, 10, 0x80_0000),
        image(rgba8, ImageType::D3, 40, 24, 20, 6, 5, 0x100_0000),
        image(rgba16f, ImageType::D3, 64, 64, 64, 7, 9, 0x200_0000),
        image(bc1, ImageType::D3, 64, 32, 8, 4, 5, 0x300_0000),
        image(rgba8, ImageType::D3, 33, 17, 5, 3, 0, 0x400_0000),
        image(rgba8, ImageType::D2, 100, 30, 1, 7, 0, 0x500_0000),
    ] {
        let (want, mem) = console_texture(&t);
        unsafe {
            let res = create(&dev, &queue, &t, &mem, CONSOLE_PIPES).unwrap();
            let got = read_back(&dev, &queue, &res, &want);
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g == w, "format {} {:?} mode {} subresource {k} ({} × {} rows × {} B) differs", t.format, t.ty, t.swizzle_mode, w.depth, w.rows, w.row_bytes);
            }
        }
    }
}

/// Mean |level `k` - level `k - 1` scaled down 2×| per channel (0..255 scale) of a texture
/// with `ch` channels of `cb` bytes (unorm); None when the sizes do not halve.
fn mip_error(big: &Subresource, small: &Subresource, ch: usize, cb: usize) -> Option<f64> {
    let e = ch * cb;
    let (bw, bh, sw, sh) = (big.row_bytes / e, big.rows, small.row_bytes / e, small.rows);
    if sw * 2 != bw || sh * 2 != bh {
        return None;
    }
    let get = |d: &[u8], w: usize, x: usize, y: usize, c: usize| -> u32 {
        let o = (y * w + x) * e + c * cb;
        if cb == 1 {
            d[o] as u32
        } else {
            u16::from_le_bytes([d[o], d[o + 1]]) as u32 >> 8
        }
    };
    let mut sum = 0u64;
    for y in 0..sh {
        for x in 0..sw {
            for c in 0..ch {
                let avg = (get(&big.data, bw, 2 * x, 2 * y, c) + get(&big.data, bw, 2 * x + 1, 2 * y, c) + get(&big.data, bw, 2 * x, 2 * y + 1, c) + get(&big.data, bw, 2 * x + 1, 2 * y + 1, c) + 2) / 4;
                sum += (avg as i32 - get(&small.data, sw, x, y, c) as i32).unsigned_abs() as u64;
            }
        }
    }
    Some(sum as f64 / (sw * sh * ch) as f64)
}

/// Read and detile every entry in the archive. For applicable textures, also check mip
/// continuity, mip tail origins and volume layout against the texture content.
#[test]
fn retail_ttpf_textures_detile_with_their_mip_chains() {
    let Ok(path) = std::env::var("UCL_SAMPLE_TTPF") else {
        println!("UCL_SAMPLE_TTPF not set – skipping");
        return;
    };
    check_ttpf_textures(&Ttpf::open(&path));
}

fn check_ttpf_textures(a: &Ttpf) {
    assert!(!a.textures.is_empty(), "empty TTPF texture table");
    let rgba8 = desc::gfx10_format(DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
    let (mut color_checked, mut color_close) = (0, 0);
    let (mut alpha_checked, mut alpha_close) = (0, 0);
    let mut worst = Vec::new();
    let (mut tail_levels, mut tail_controls, mut tail_err, mut wrong_err) = (0, 0, 0.0f64, 0.0f64);
    let mut volumes = Vec::new();
    let mut detiled = 0;
    let mut subresource_count = 0;
    for t in &a.textures {
        let (e, side, _) = ttpf_element(t.dxgi)
            .unwrap_or_else(|| panic!("TTPF texture {}: unsupported DXGI format {}", t.index, t.dxgi));
        let gfx10 = match (e, side) {
            (0, 1) => 1,
            (1, 1) => 7,
            (2, 1) => rgba8,
            (3, 1) => 62,
            (3, 4) => 169,
            _ => 171,
        };
        let ty = match t.dim {
            3 => ImageType::D3,
            2 => ImageType::Cube,
            _ if t.slices > 1 => ImageType::D2Array,
            _ => ImageType::D2,
        };
        let img = image(gfx10, ty, t.w, t.h, t.slices, t.mips, t.mode, 0);
        let p = placement(&img, CONSOLE_PIPES)
            .unwrap_or_else(|e| panic!("TTPF texture {}: {e}", t.index));
        let start = a.payload_start(t, p.bytes);
        let slot = t.end.checked_sub(start).expect("TTPF entry ends before its payload");
        assert!(
            p.bytes == slot || p.bytes.next_multiple_of(t.payload_alignment()) == slot,
            "TTPF texture {}: layout needs {:#x} bytes, archive slot has {slot:#x}",
            t.index, p.bytes
        );
        let mem = a.read(start, start + p.bytes)
            .unwrap_or_else(|| panic!("TTPF texture {}: unreadable payload at {start:#x}", t.index));
        let subs = subresources(&img, &mem, CONSOLE_PIPES)
            .unwrap_or_else(|e| panic!("TTPF texture {}: {e}", t.index));
        let layers = if t.dim == 3 { 1 } else { t.slices as usize };
        assert_eq!(subs.len(), layers * t.mips as usize, "TTPF texture {}", t.index);
        detiled += 1;
        subresource_count += subs.len();
        if t.has_cube_tiers() {
            let first = a.blocks.binary_search_by_key(&t.start, |b| b.start)
                .expect("TTPF cube must start at a block boundary");
            let full = a.blocks.binary_search_by_key(&start, |b| b.start).unwrap();
            for tier in first..full {
                let shift = full - tier;
                assert!(shift < t.mips as usize, "TTPF cube {}: too many lower-resolution tiers", t.index);
                let lower = image(gfx10, ty, (t.w >> shift).max(1), (t.h >> shift).max(1),
                    t.slices, t.mips - shift as u32, t.mode, 0);
                let prefix = a.read(a.blocks[tier].start, a.blocks[tier + 1].start)
                    .unwrap_or_else(|| panic!("TTPF cube {}: unreadable lower-resolution tier", t.index));
                let lower = subresources(&lower, &prefix, CONSOLE_PIPES).unwrap();
                let full_mips = subs.chunks_exact(t.mips as usize).flat_map(|face| &face[shift..]);
                assert!(full_mips.eq(&lower), "TTPF cube {}: duplicated mips differ at tier {shift}", t.index);
            }
        }
        // volumes of 16-bit float texels (colour-grading LUTs): neighbours along x and z
        // differ little read as thick blocks, a lot read as 2D slices
        if t.dim == 3 && matches!(t.dxgi, 10 | 54) && t.w > 1 && t.slices > 1 {
            let flat = image(gfx10, ImageType::D2Array, t.w, t.h, t.slices, t.mips, t.mode, 0);
            if let Ok(flat_subs) = subresources(&flat, &mem, CONSOLE_PIPES) {
                // A D2 array stores all mips of one slice before the next slice.
                let as_2d: Vec<u8> = flat_subs.chunks_exact(t.mips as usize)
                    .flat_map(|slice| slice[0].data.iter().copied()).collect();
                let thick = &subs[0].data;
                if as_2d.len() == thick.len() {
                    let (w, h, d, e) = (t.w as usize, t.h as usize, t.slices as usize, 1usize << e);
                    // `roughness` reads only the first half-float of each texel.
                    let distinct = as_2d.chunks_exact(e).zip(thick.chunks_exact(e))
                        .any(|(a, b)| a[..2] != b[..2]);
                    volumes.push((t.index, roughness(thick, w, h, d, e), roughness(&as_2d, w, h, d, e), distinct));
                }
            }
        }
        // unorm channels: R8 / A8, RGBA8 / BGRA8, RGBA16
        let (ch, cb) = match t.dxgi {
            61 | 65 => (1, 1),
            27..=29 | 87 | 90 | 91 => (4, 1),
            11 => (4, 2),
            _ => continue,
        };
        if t.mips < 2 || t.slices != 1 {
            continue;
        }
        let mut bad = 0.0f64;
        for k in 1..subs.len() {
            let Some(err) = mip_error(&subs[k - 1], &subs[k], ch, cb) else { continue };
            bad = bad.max(err);
            // control: a tail level read from the tail block's corner
            let chain = &p.chain;
            let l = chain.levels[k];
            if l.origin != (0, 0) && l.width >= 2 && l.height >= 2 {
                let mut wrong = chain.clone();
                wrong.levels[k].origin = (0, 0);
                let ws = Subresource { depth: 1, rows: l.height, row_bytes: subs[k].row_bytes, data: wrong.detile_level(&mem, k, 0) };
                tail_levels += 1;
                // `mip_error` uses only the high byte of each 16-bit channel.
                let distinct = if cb == 1 { ws.data != subs[k].data } else {
                    ws.data.chunks_exact(2).zip(subs[k].data.chunks_exact(2))
                        .any(|(a, b)| a[1] != b[1])
                };
                if distinct {
                    tail_controls += 1;
                    tail_err += err;
                    wrong_err += mip_error(&subs[k - 1], &ws, ch, cb).unwrap();
                }
            }
        }
        // Alpha masks can change coverage between mips. Keep their box-filter error as
        // a diagnostic; they still go through the same layout, decode and tail checks.
        let (checked, close) = if t.dxgi == 65 {
            (&mut alpha_checked, &mut alpha_close)
        } else {
            (&mut color_checked, &mut color_close)
        };
        *checked += 1;
        if bad < 8.0 {
            *close += 1;
        } else if worst.len() < 8 {
            worst.push((t.index, t.w, t.h, t.mips, t.mode, bad));
        }
    }
    let n = tail_controls.max(1) as f64;
    println!("TTPF: read and detiled {detiled} of {} textures ({subresource_count} subresources)", a.textures.len());
    println!("TTPF: mips close to the previous level downscaled (< 8/255): color {color_close}/{color_checked}, alpha {alpha_close}/{alpha_checked}; outliers: {worst:?}");
    println!("TTPF: {tail_levels} levels in the mip tail, {tail_controls} distinguishable controls – error {:.2}/255, at the wrong place in the block {:.2}/255", tail_err / n, wrong_err / n);
    println!("TTPF: volumes (index, neighbour difference as thick blocks, as 2D slices, distinguishable): {volumes:?}");
    assert!(color_close * 100 >= color_checked * 90, "color mips: {color_close} / {color_checked}");
    assert!(tail_controls == 0 || wrong_err > 3.0 * tail_err, "mip tail: {tail_err} vs {wrong_err}");
    assert!(volumes.iter().all(|v| !v.3 || v.2 > 3.0 * v.1), "volumes: {volumes:?}");
}

fn ttpf_with_cleared_smallest_mip(dxgi: u32) -> Ttpf {
    let img = image(1, ImageType::D2, 2, 2, 1, 2, 5, 0);
    let p = placement(&img, CONSOLE_PIPES).unwrap();
    let mut data = vec![0; p.bytes];
    p.chain.tile_level(&mut data, 0, 0, &[64; 4]);
    p.chain.tile_level(&mut data, 1, 0, &[0]);
    let start = 0x800;
    let end = start + data.len();
    Ttpf {
        blocks: vec![
            TtpfBlock { file: 0, start, codec: 0, padding: 0 },
            TtpfBlock { file: data.len(), start: end, codec: 0, padding: 0 },
        ],
        textures: vec![TtpfTexture {
            index: 0, w: 2, h: 2, dxgi, mode: 5, mips: 2, slices: 1, dim: 1,
            tile_mode: 1, start, end,
        }],
        d: data,
        cache: Default::default(),
    }
}

#[test]
fn ttpf_accepts_a_cleared_alpha_mip() {
    check_ttpf_textures(&ttpf_with_cleared_smallest_mip(DXGI_FORMAT_A8_UNORM.0 as u32));
}

#[test]
#[should_panic(expected = "color mips: 0 / 1")]
fn ttpf_still_rejects_an_inconsistent_color_mip() {
    check_ttpf_textures(&ttpf_with_cleared_smallest_mip(DXGI_FORMAT_R8_UNORM.0 as u32));
}

#[test]
fn ttpf_uniform_tail_needs_no_distinguishing_control() {
    let img = image(1, ImageType::D2, 4, 4, 1, 2, 5, 0);
    let p = placement(&img, CONSOLE_PIPES).unwrap();
    assert_ne!(p.chain.levels[1].origin, (0, 0));
    let start = 0x800;
    let end = start + p.bytes;
    let a = Ttpf {
        blocks: vec![TtpfBlock { file: 0, start, codec: 0, padding: 0 }, TtpfBlock { file: p.bytes, start: end, codec: 0, padding: 0 }],
        textures: vec![TtpfTexture { index: 0, w: 4, h: 4, dxgi: 61, mode: 5, mips: 2, slices: 1, dim: 1, tile_mode: 1, start, end }],
        d: vec![0; p.bytes],
        cache: Default::default(),
    };
    check_ttpf_textures(&a);
}

#[test]
fn ttpf_small_mipped_volume_does_not_require_a_flat_array_control() {
    for mips in [1, 2] {
        let img = image(7, ImageType::D3, 2, 2, 2, mips, 5, 0);
        let p = placement(&img, CONSOLE_PIPES).unwrap();
        let start = 0x800;
        let end = start + p.bytes;
        let a = Ttpf {
            blocks: vec![TtpfBlock { file: 0, start, codec: 0, padding: 0 }, TtpfBlock { file: p.bytes, start: end, codec: 0, padding: 0 }],
            textures: vec![TtpfTexture { index: 0, w: 2, h: 2, dxgi: 54, mode: 5, mips, slices: 2, dim: 3, tile_mode: 1, start, end }],
            d: vec![0; p.bytes],
            cache: Default::default(),
        };
        check_ttpf_textures(&a);
    }
}

/// Mean |difference| between x and z neighbours of the first channel (half floats, `e`-byte
/// texels) of a `w` × `h` × `d` volume, relative to the mean |value|.
fn roughness(v: &[u8], w: usize, h: usize, d: usize, e: usize) -> f64 {
    let half = |b: u16| -> f64 {
        let (s, x, m) = ((b >> 15) as i32, ((b >> 10) & 31) as i32, (b & 1023) as f64);
        let v = if x == 0 { m / 1024.0 * 2f64.powi(-14) } else { (1.0 + m / 1024.0) * 2f64.powi(x - 15) };
        if s == 1 { -v } else { v }
    };
    let at = |x: usize, y: usize, z: usize| half(u16::from_le_bytes([v[((z * h + y) * w + x) * e], v[((z * h + y) * w + x) * e + 1]]));
    let (mut diff, mut mag) = (0.0, 0.0);
    for z in 0..d - 1 {
        for y in 0..h {
            for x in 0..w - 1 {
                let c = at(x, y, z);
                diff += (at(x + 1, y, z) - c).abs() + (at(x, y, z + 1) - c).abs();
                mag += c.abs();
            }
        }
    }
    diff / mag.max(1e-9)
}

/// (element log2, pixels per side, uncompressed) of the DXGI formats the archive uses
fn ttpf_element(dxgi: u32) -> Option<(u32, u32, bool)> {
    Some(match dxgi {
        70..=72 | 79..=81 => (3, 4, false),
        73..=78 | 82..=84 | 94..=99 => (4, 4, false),
        10 | 11 => (3, 1, true),
        27..=29 | 87 | 90 | 91 => (2, 1, true),
        54 => (1, 1, true),
        61 | 65 => (0, 1, true),
        _ => return None,
    })
}

#[test]
fn ttpf_reads_tagged_blocks_and_the_last_texture() {
    let mut file = vec![0; 0x1700];
    file[..4].copy_from_slice(b"RDS5");
    file[4..8].copy_from_slice(&4u32.to_le_bytes());
    file[8..12].copy_from_slice(&0x12000u32.to_le_bytes());
    file[16..20].copy_from_slice(&1u32.to_le_bytes());
    file[0x100..0x104].copy_from_slice(b"ETPF");
    file[0x108..0x10c].copy_from_slice(&2u32.to_le_bytes());
    let cube = (2u32 << 24) | (2 << 21) | (5 << 10) | (98 << 3) | 2;
    file[0x114..0x118].copy_from_slice(&cube.to_le_bytes());
    file[0x120..0x124].copy_from_slice(&(2u32 << 28).to_le_bytes());
    file[0x124..0x128].copy_from_slice(&((1u32 << 21) | (71 << 3) | 1).to_le_bytes());
    file[0x128..0x12c].copy_from_slice(&2u32.to_le_bytes());

    let raw = vec![0x78; 0x1000];
    let zlib = miniz_oxide::deflate::compress_to_vec_zlib(&[0x35; 0x1000], 6);
    let bc1 = include_bytes!("../../../../../tests/data/bcpack/bc1-8192-3.bin");
    for (i, (start, next, tagged, payload)) in [
        (0x200, 0x1300, 0x0000, raw.as_slice()),
        (0x1300, 0x1400, 0x1800, zlib.as_slice()),
        (0x1400, 0x1700, 0x2100, bc1.as_slice()),
        (0x1700, 0x1700, 0x12100, &[]),
    ].into_iter().enumerate() {
        let padding = next - start - payload.len();
        let record = (start as u64 >> 8) | ((tagged as u64 >> 6) << 24) | (padding as u64) << 52;
        file[0x18 + 8 * i..0x20 + 8 * i].copy_from_slice(&record.to_le_bytes());
        file[start..start + payload.len()].copy_from_slice(payload);
    }

    let archive = Ttpf::parse(file);
    assert_eq!(archive.payload_start(&archive.textures[0], 0x1000), 0x1800);
    assert_eq!(archive.read(0x17fe, 0x1802).unwrap(), [0x78, 0x78, 0x35, 0x35]);
    let last = &archive.textures[1];
    assert_eq!((last.start, last.end, last.mips), (0x2800, 0x12800, 3));
    assert_eq!(archive.read(last.start, last.end).unwrap(), crate::hle::bcpack::decode(1, bc1, 0x10000).unwrap());
    assert!(archive.read(last.end, last.end + 1).is_none());
    assert!(archive.read(last.end + 1, last.end).is_none(), "reversed range");
}

struct TtpfTexture {
    index: usize,
    w: u32,
    h: u32,
    dxgi: u32,
    mode: u32,
    mips: u32,
    slices: u32,
    /// dword 1 bits 21-23: 1 2D, 2 cube, 3 volume (slices = depth), 5 2D array
    dim: u32,
    tile_mode: u32,
    start: usize,
    end: usize,
}

impl TtpfTexture {
    fn has_cube_tiers(&self) -> bool {
        self.dim == 2 && self.mips > 1 && self.tile_mode != 1
    }

    fn payload_alignment(&self) -> usize {
        if self.has_cube_tiers() && self.tile_mode != 2 { 0x10000 } else { 0x1000 }
    }
}

struct TtpfBlock {
    file: usize,
    start: usize,
    codec: u8,
    padding: usize,
}

/// The archive's texture table and the blocks of its unpacked stream, in stream order.
struct Ttpf {
    d: Vec<u8>,
    blocks: Vec<TtpfBlock>,
    textures: Vec<TtpfTexture>,
    cache: std::cell::RefCell<Option<(usize, Vec<u8>)>>,
}

impl Ttpf {
    fn open(path: &str) -> Ttpf {
        Self::parse(std::fs::read(path).unwrap())
    }

    fn parse(d: Vec<u8>) -> Ttpf {
        let u32_at = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        assert_eq!(&d[..4], b"RDS5");
        // The header excludes the 0x800-byte lead-in used by stream offsets.
        let total = (u32_at(8) as usize | (u32_at(0xc) as usize & 0xff) << 32) + 0x800;
        let at = (u32_at(0x10) as usize) << 8;
        assert_eq!(&d[at..at + 4], b"ETPF");
        let n = (u32_at(4) as usize).min((at - 0x18) / 8);
        let mut blocks: Vec<_> = (0..n)
            .filter_map(|i| {
                let v = u64::from_le_bytes(d[0x18 + 8 * i..0x20 + 8 * i].try_into().unwrap());
                // The low bits of the unpacked position carry the codec. The packed
                // payload stops before the padding recorded in the high bits.
                let tagged = (((v >> 24) & 0xfff_ffff) << 6) as usize;
                (v != 0).then_some(TtpfBlock {
                    file: ((v & 0xff_ffff) << 8) as usize,
                    start: (tagged & !0xfff) + 0x800,
                    codec: ((tagged >> 8) & 0xf) as u8,
                    padding: (v >> 52) as usize,
                })
            })
            .collect();
        blocks.sort_by_key(|b| b.start);
        let sentinel = blocks.last().expect("empty TTPF block table");
        assert_eq!((sentinel.file, sentinel.start), (d.len(), total), "TTPF end of stream");
        assert!(blocks.windows(2).all(|w| w[0].file < w[1].file && w[0].start < w[1].start), "TTPF block order");
        let count = u32_at(at + 8) as usize;
        let mut textures: Vec<TtpfTexture> = (0..count)
            .map(|i| {
                let o = at + 16 + 16 * i;
                let (a, b, c) = (u32_at(o), u32_at(o + 4), u32_at(o + 8));
                let tile_mode = (b >> 24) & 3;
                // dword 0 bits 28-31 plus dword 1 bits 0-2 (#1245).
                let mips = ((a >> 28) + (b & 7)).max(1);
                let dim = (b >> 21) & 7;
                TtpfTexture {
                    index: i,
                    w: (a & 0x3fff) + 1,
                    h: ((a >> 14) & 0x3fff) + 1,
                    dxgi: (b & 0x3ff) >> 3,
                    // Mode 0 uses SW_64KB_D except for cubes with separate mip tiers.
                    mode: if tile_mode == 0 && !(dim == 2 && mips > 1) { 10 } else { 5 },
                    mips,
                    slices: ((b >> 10) & 0x7ff) + 1,
                    dim,
                    tile_mode,
                    start: (c & 0x1f_ffff) as usize * 4096 + 0x800,
                    end: total,
                }
            })
            .collect();
        textures.sort_by_key(|t| t.start);
        for k in 0..count.saturating_sub(1) {
            textures[k].end = textures[k + 1].start;
        }
        Ttpf { d, blocks, textures, cache: Default::default() }
    }

    fn payload_start(&self, texture: &TtpfTexture, bytes: usize) -> usize {
        if !texture.has_cube_tiers() {
            return texture.start;
        }
        // Lower-resolution cubes come first. The full six-face chain starts in its
        // own block and, for modes 0 and 3, is padded out to a 64 KiB multiple.
        let start = texture.end.checked_sub(bytes.next_multiple_of(texture.payload_alignment()))
            .filter(|&start| start > texture.start)
            .unwrap_or_else(|| panic!("TTPF cube {}: no room for its full mip chain", texture.index));
        assert!(self.blocks.binary_search_by_key(&start, |b| b.start).is_ok(),
            "TTPF cube {}: full mip chain must start at a block boundary", texture.index);
        start
    }

    /// Bytes [a, b) of the unpacked stream. The cache retains the last block for the next
    /// texture if they share a block.
    fn read(&self, a: usize, b: usize) -> Option<Vec<u8>> {
        let len = b.checked_sub(a)?;
        if b > self.blocks.last()?.start {
            return None;
        }
        let mut out = Vec::with_capacity(len);
        let mut pos = a;
        while pos < b {
            let i = self.blocks.partition_point(|bl| bl.start <= pos).checked_sub(1)?;
            let mut cache = self.cache.borrow_mut();
            if cache.as_ref().is_none_or(|(index, _)| *index != i) {
                *cache = Some((i, self.block(i)?));
            }
            let data = &cache.as_ref()?.1;
            let from = pos.checked_sub(self.blocks[i].start)?;
            let to = b.checked_sub(self.blocks[i].start)?.min(data.len());
            if to <= from {
                return None;
            }
            out.extend_from_slice(&data[from..to]);
            pos += to - from;
        }
        Some(out)
    }

    fn block(&self, i: usize) -> Option<Vec<u8>> {
        let block = &self.blocks[i];
        let next = self.blocks.get(i + 1)?;
        let len = next.start.checked_sub(block.start)?;
        let src = self.d.get(block.file..next.file.checked_sub(block.padding)?)?;
        let data = match block.codec {
            0 => src.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(src, len).ok()?,
            mode => crate::hle::bcpack::decode(mode, src, len).ok()?,
        };
        (data.len() == len).then_some(data)
    }
}

#[test]
fn uploader_staging_keep_cap_and_trim_trigger_scale_with_host_and_pressure() {
    use crate::hle::d3d12x::governor::Level;

    assert_eq!(uploader_staging_keep_cap_for(false, Some(32 << 30), false, Level::Green), 64 << 20);
    assert_eq!(uploader_staging_keep_cap_for(false, None, false, Level::Green), 64 << 20);
    assert_eq!(uploader_staging_keep_cap_for(false, Some(16 << 30), false, Level::Green), 32 << 20);
    assert_eq!(uploader_staging_keep_cap_for(true, Some(32 << 30), false, Level::Green), 16 << 20);
    assert_eq!(uploader_staging_keep_cap_for(false, Some(32 << 30), true, Level::Green), 4 << 20);
    assert_eq!(uploader_staging_keep_cap_for(false, Some(32 << 30), false, Level::Soft), 4 << 20);
    assert_eq!(uploader_staging_keep_cap_for(false, Some(32 << 30), false, Level::Hard), 4 << 20);
    assert_eq!(uploader_staging_keep_cap_for(true, Some(32 << 30), false, Level::Critical), 4 << 20);

    assert!(!should_trim_uploaders(false, false, false, Level::Green));
    assert!(should_trim_uploaders(true, false, false, Level::Green));
    assert!(should_trim_uploaders(false, true, false, Level::Green));
    assert!(should_trim_uploaders(false, false, true, Level::Green));
    assert!(should_trim_uploaders(false, false, false, Level::Soft));
    assert!(should_trim_uploaders(false, false, false, Level::Hard));
    assert!(should_trim_uploaders(false, false, false, Level::Critical));
}

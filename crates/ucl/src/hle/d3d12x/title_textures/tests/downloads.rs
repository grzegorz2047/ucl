use super::*;

#[test]
fn small_cpu_filled_target_accepts_wide_glyph_atlas_and_rejects_large_or_depth() {
    assert!(is_small_cpu_filled_target(2048, 128, 1, 0x300005), "2048x128 R8 glyph atlas must sync");
    assert!(is_small_cpu_filled_target(1024, 1024, 1, 0x1));
    assert!(is_small_cpu_filled_target(64, 64, 1, 0x5));
    assert!(!is_small_cpu_filled_target(1, 1, 1, 0x1), "1x1 placeholders skipped");
    assert!(!is_small_cpu_filled_target(2560, 1440, 1, 0x1), "full-screen RT skipped");
    assert!(!is_small_cpu_filled_target(2048, 1024, 1, 0x1), ">1M pixel RT skipped");
    assert!(!is_small_cpu_filled_target(256, 256, 1, 0x2), "depth buffers skipped");
    assert!(!is_small_cpu_filled_target(256, 256, 4, 0x1), "MSAA RTs skipped");
}

#[test]
fn committed_sampled_bytes_follow_device_shadowing_and_release() {
    const M: u64 = 1 << 20;
    let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
    let entry = |device, va, committed_bytes, placed| Entry {
        device,
        committed_bytes,
        committed_reason: CommittedReason::None,
        va,
        src: va,
        in_gpu_view: false,
        in_view: false,
        tex: Arc::clone(&tex),
        states: vec![D3D12_RESOURCE_STATE_COMMON],
        pending: false,
        gpu_written: false,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation: 0,
        paged: false,
        written_call: 0,
        known: Default::default(),
        target: false,
        dead_ended: false, revival_gen: 0, revived_while_shadowed: false, ever_written: false, active_order: 0, ever_covered: false, revive_track: None,
    };
    let mut table = Table::new();
    table.insert(1, entry(7, 0x10_0000, 3 * M, false));
    table.insert(2, entry(7, 0x10_2000, 2 * M, false)); // shadows 1, which remains live
    table.insert(3, entry(7, 0x20_0000, 8 * M, true)); // shared pages, not committed
    table.insert(4, entry(8, 0x30_0000, 11 * M, false));
    assert_eq!(table.committed_bytes_for(7), (2, 5 * M));
    assert_eq!(table.committed_bytes_for(8), (1, 11 * M));
    assert!(table.remove(2).0);
    assert_eq!(table.committed_bytes_for(7), (1, 3 * M), "the uncovered sampled texture is counted once");
    assert!(table.remove(1).0);
    assert_eq!(table.committed_bytes_for(7), (0, 0), "logical release removes the partial diagnostic owner");
}

fn readback_for(tex: &xg::Texture, format: u32, subresource: u32) -> (ReadbackFootprint, Vec<u8>, Vec<u8>) {
    let s = tex.texels().unwrap();
    let mips = s.chain.levels.len();
    let mip = subresource as usize % mips;
    let l = &s.chain.levels[mip];
    let (w, h) = ((s.width >> mip).max(1), (s.height >> mip).max(1));
    let depth = if s.depth > 0 { (s.depth >> mip).max(1) } else { 1 };
    let row_bytes = l.width * s.bpe as usize;
    let row_pitch = row_bytes.next_multiple_of(256);
    let slice_pitch = row_pitch * l.height;
    let size = slice_pitch * (l.depth - 1) + row_pitch * (l.height - 1) + row_bytes;
    let mut readback = vec![0xE7; 512 + size + 31];
    let mut linear = vec![0; row_bytes * l.height * l.depth];
    for z in 0..l.depth {
        for y in 0..l.height {
            for x in 0..row_bytes {
                let v = (z * 71 + y * 17 + x * 3 + 5) as u8;
                readback[512 + z * slice_pitch + y * row_pitch + x] = v;
                linear[(z * l.height + y) * row_bytes + x] = v;
            }
        }
    }
    (ReadbackFootprint { offset: 512, size, row_pitch, width: w, height: h, depth, format }, readback, linear)
}

fn driver_download_layout(
    tex: &xg::Texture,
    format: u32,
    selected: &[(u32, D3D12_RESOURCE_STATES)],
) -> Vec<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)> {
    let s = tex.texels().unwrap();
    let mips = s.chain.levels.len();
    let mut end = 0usize;
    selected
        .iter()
        .map(|&(sub, _)| {
            let mip = if s.depth > 0 { sub as usize } else { sub as usize % mips };
            let l = &s.chain.levels[mip];
            let row_bytes = l.width * s.bpe as usize;
            let pitch = row_bytes.next_multiple_of(256);
            let offset = end.next_multiple_of(512);
            end = offset + pitch * l.height * (l.depth - 1) + pitch * (l.height - 1) + row_bytes;
            (
                D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset as u64,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
                        Width: (s.width >> mip).max(1),
                        Height: (s.height >> mip).max(1),
                        Depth: if s.depth > 0 { (s.depth >> mip).max(1) } else { 1 },
                        RowPitch: pitch as u32,
                    },
                },
                l.height as u32,
                row_bytes as u64,
            )
        })
        .collect()
}

#[test]
fn download_plans_use_writer_capable_queue_types() {
    assert!(download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_DIRECT));
    assert!(download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_COMPUTE));
    assert!(!download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_COPY));
}

#[test]
fn download_layout_preserves_explicit_states_and_bounds_array_and_volume_footprints() {
    let array_desc = console_desc(3, 17, 9, 2, 3, 28, 0x105);
    let array = xg::Texture::new(&array_desc).unwrap();
    let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(&array_desc).as_ptr() as *const _) };
    let selected = [(0, D3D12_RESOURCE_STATE_COMMON), (5, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
    let driver = driver_download_layout(&array, 28, &selected);
    let (layout, bytes) = validate_download_layout(&array, &desc, 28, &selected, &driver).unwrap();
    assert_eq!(layout.iter().map(|s| (s.subresource, s.state)).collect::<Vec<_>>(), selected);
    assert_eq!(bytes, layout.last().unwrap().footprint.offset + layout.last().unwrap().footprint.size);

    let volume_desc = console_desc(4, 32, 16, 8, 4, 28, 0x105);
    let volume = xg::Texture::new(&volume_desc).unwrap();
    let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(&volume_desc).as_ptr() as *const _) };
    let selected = [(0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), (2, D3D12_RESOURCE_STATE_COPY_SOURCE)];
    let driver = driver_download_layout(&volume, 28, &selected);
    let (layout, _) = validate_download_layout(&volume, &desc, 28, &selected, &driver).unwrap();
    assert!(layout[1].footprint.offset >= layout[0].footprint.offset + layout[0].footprint.size);
    assert_eq!((layout[1].footprint.width, layout[1].footprint.height, layout[1].footprint.depth), (8, 4, 2));
}

#[test]
fn download_layout_rejects_stale_or_driver_enlarged_selections() {
    let bytes = console_desc(3, 16, 8, 2, 2, 28, 0x105);
    let tex = xg::Texture::new(&bytes).unwrap();
    let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(&bytes).as_ptr() as *const _) };
    let selected = [(0, D3D12_RESOURCE_STATE_COMMON), (3, D3D12_RESOURCE_STATE_RENDER_TARGET)];
    let exact = driver_download_layout(&tex, 28, &selected);
    let mut bad = exact.clone();
    bad[1].0.Footprint.RowPitch += 256;
    assert!(validate_download_layout(&tex, &desc, 28, &selected, &bad).is_err());
    let mut bad = exact.clone();
    bad[0].2 += 4;
    assert!(validate_download_layout(&tex, &desc, 28, &selected, &bad).is_err());
    let duplicate = [(0, D3D12_RESOURCE_STATE_COMMON), (0, D3D12_RESOURCE_STATE_RENDER_TARGET)];
    assert!(validate_download_layout(&tex, &desc, 28, &duplicate, &driver_download_layout(&tex, 28, &duplicate)).is_err());
    let invalid_state = [(0, D3D12_RESOURCE_STATES(-1))];
    assert!(validate_download_layout(&tex, &desc, 28, &invalid_state, &driver_download_layout(&tex, 28, &invalid_state)).is_err());
    assert!(validate_download_layout(&tex, &desc, 28, &selected[..1], &exact).is_err());
    let mut wrong_dimension = desc;
    wrong_dimension.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    assert!(validate_download_layout(&tex, &wrong_dimension, 28, &selected, &exact).is_err());

    let rgba = xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap();
    let bc = console_desc(3, 4, 4, 1, 1, 77, 0x105); // both rows are 16 bytes; block side differs
    let bc_desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::super::device_x::pc_resource_desc(&bc).as_ptr() as *const _) };
    let one = [(0, D3D12_RESOURCE_STATE_RENDER_TARGET)];
    assert!(validate_download_layout(&rgba, &bc_desc, 77, &one, &driver_download_layout(&rgba, 77, &one)).is_err());
    let mut rt = console_desc(3, 16, 8, 1, 1, 28, 0x105);
    rt[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
    let rt = xg::Texture::new(&rt).unwrap();
    assert!(validate_download_layout(&rt, &desc, 28, &one, &driver_download_layout(&rt, 28, &one)).is_err());
}

#[test]
fn reverse_layout_tiles_an_edge_array_mip_without_touching_guards() {
    let tex = xg::Texture::new(&console_desc(3, 17, 9, 2, 3, 28, 0x105)).unwrap();
    let sub = 5; // array slice 1, mip 2
    let (fp, readback, linear) = readback_for(&tex, 28, sub);
    let size = tex.size() as usize;
    let mut console = vec![0xCD; size + 37];
    reverse_layout_subresource(&tex, 28, sub, fp, &readback, &mut console).unwrap();

    let s = tex.texels().unwrap();
    let slice = &console[s.chain.slice_bytes..2 * s.chain.slice_bytes];
    assert_eq!(s.chain.detile_level(slice, 2, 1), linear);
    assert!(console[size..].iter().all(|&b| b == 0xCD), "destination guard changed");
    assert!(readback[..512].iter().all(|&b| b == 0xE7));
    assert!(readback[512 + fp.size..].iter().all(|&b| b == 0xE7));
}

#[test]
fn reverse_layout_handles_volume_depth_and_block_geometry() {
    let volume = xg::Texture::new(&console_desc(4, 32, 16, 8, 4, 28, 0x105)).unwrap();
    let (fp, readback, linear) = readback_for(&volume, 28, 2);
    assert_eq!((fp.width, fp.height, fp.depth), (8, 4, 2));
    let mut console = vec![0u8; volume.size() as usize];
    reverse_layout_subresource(&volume, 28, 2, fp, &readback, &mut console).unwrap();
    assert_eq!(volume.texels().unwrap().chain.detile_volume(&console, 2), linear);

    let blocks = xg::Texture::new(&console_desc(3, 10, 9, 1, 1, 71, 0x105)).unwrap();
    let (fp, readback, linear) = readback_for(&blocks, 71, 0);
    assert_eq!((fp.width, fp.height, fp.depth), (10, 9, 1));
    assert_eq!(blocks.texels().unwrap().chain.levels[0].width, 3);
    let mut console = vec![0u8; blocks.size() as usize];
    reverse_layout_subresource(&blocks, 71, 0, fp, &readback, &mut console).unwrap();
    assert_eq!(blocks.texels().unwrap().chain.detile_level(&console, 0, 0), linear);
}

#[test]
fn reverse_layout_rejects_metadata_malformed_footprints_and_truncation() {
    let tex = xg::Texture::new(&console_desc(3, 16, 8, 1, 1, 28, 0x105)).unwrap();
    let (fp, readback, _) = readback_for(&tex, 28, 0);
    let mut console = vec![0u8; tex.size() as usize];
    let call = |f: ReadbackFootprint, src: &[u8], dst: &mut [u8]| reverse_layout_subresource(&tex, 28, 0, f, src, dst);
    assert_eq!(call(ReadbackFootprint { format: 87, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Format));
    assert_eq!(reverse_layout_subresource(&tex, 28, 1, fp, &readback, &mut console), Err(ReverseLayoutError::Subresource));
    assert_eq!(call(ReadbackFootprint { width: 15, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Dimensions));
    assert_eq!(call(ReadbackFootprint { row_pitch: 255, ..fp }, &readback, &mut console), Err(ReverseLayoutError::RowPitch));
    assert_eq!(call(ReadbackFootprint { offset: 1, ..fp }, &readback, &mut console), Err(ReverseLayoutError::RowPitch));
    assert_eq!(call(ReadbackFootprint { size: fp.size - 1, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Footprint));
    assert_eq!(call(fp, &readback[..512 + fp.size - 1], &mut console), Err(ReverseLayoutError::Footprint));
    assert_eq!(call(fp, &readback, &mut console[..tex.size() as usize - 1]), Err(ReverseLayoutError::Destination));
    let overflow = ReadbackFootprint { offset: usize::MAX & !511, ..fp };
    assert_eq!(call(overflow, &readback, &mut console), Err(ReverseLayoutError::Footprint));

    let mut rt = console_desc(3, 16, 8, 1, 1, 28, 0x105);
    rt[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
    let rt = xg::Texture::new(&rt).unwrap();
    let mut rt_console = vec![0u8; rt.size() as usize];
    assert_eq!(reverse_layout_subresource(&rt, 28, 0, fp, &readback, &mut rt_console), Err(ReverseLayoutError::UnsupportedLayout));
}

#[test]
fn reverse_layout_matches_packed_reference_for_all_mips_and_neighbors() {
    for (dim, w, h, count, mips, format) in [(3, 64, 16, 2, 3, 28), (3, 17, 9, 2, 3, 28), (3, 10, 9, 1, 1, 71), (4, 32, 16, 8, 4, 28)] {
        let tex = xg::Texture::new(&console_desc(dim, w, h, count, mips, format, 0x105)).unwrap();
        let (s, offset) = tex.plane_surface(0).unwrap();
        let base = offset as usize;
        let c = &s.chain;
        for sub in 0..c.levels.len() * if dim == 4 { 1 } else { s.array as usize } {
            let (fp, src, packed) = readback_for(&tex, format, sub as u32);
            let mip = sub % c.levels.len();
            let end = fp.offset + fp.size;
            let mut actual = vec![0xCD; tex.size() as usize + 37];
            let mut expected = actual.clone();
            assert_eq!(
                reverse_layout_subresource(&tex, format, sub as u32, fp, &src[..end - 1], &mut actual),
                Err(ReverseLayoutError::Footprint)
            );
            assert!(actual == expected);
            if dim == 4 {
                c.tile_volume(&mut expected[base..base + s.size() as usize], mip, &packed);
            } else {
                let slice = sub / c.levels.len();
                let start = base + slice * c.slice_bytes;
                c.tile_level(&mut expected[start..start + c.slice_bytes], mip, slice, &packed);
            }
            reverse_layout_subresource(&tex, format, sub as u32, fp, &src[..end], &mut actual).unwrap();
            assert!(actual == expected, "dim {dim} width {w} subresource {sub}");
        }
    }
}

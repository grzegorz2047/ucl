#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn the_switch_takes_a_work_threshold_and_a_frame_count() {
    assert_eq!(parse("200"), Some((200, 1, DUMPED)));
    assert_eq!(parse("200,3"), Some((200, 3, DUMPED)));
    assert_eq!(parse(" 50 , 2 "), Some((50, 2, DUMPED)));
    assert_eq!(parse("0"), None);
    assert_eq!(parse("200,0"), None);
    assert_eq!(parse("x"), None);
    assert_eq!(parse("200,x"), None);
    // a third number: the targets written of a frame, 64 at most
    assert_eq!(parse("200,3,24"), Some((200, 3, 24)));
    assert_eq!(parse("200,3,1000"), Some((200, 3, DUMPED_MOST)));
    assert_eq!(parse("200,3,0"), None);
    assert_eq!(parse("200,3,x"), None);
    assert_eq!(parse("200,3,24,1"), None);
}

#[test]
fn dumps_wait_the_seconds_after_the_first_present() {
    assert_eq!(parse_after(" 30 "), Some(Duration::from_secs(30)));
    assert_eq!(parse_after("2.5"), Some(Duration::from_millis(2500)));
    assert_eq!(parse_after("soon"), None);
    assert_eq!(parse_after("-1"), None);
    assert_eq!(parse_after("inf"), None);
    let c = Config { work: 100, frames: 2, after: Duration::from_secs(30), targets: DUMPED, min_luma: 0 };
    assert!(!due(&c, 500, 0, Duration::from_secs(29)), "too early");
    assert!(due(&c, 500, 0, Duration::from_secs(30)));
    assert!(!due(&c, 99, 0, Duration::from_secs(40)), "too little work");
    assert!(due(&c, 100, 1, Duration::from_secs(40)));
    assert!(!due(&c, 100, 2, Duration::from_secs(40)), "frames all dumped");
}

#[test]
fn a_file_asks_for_one_dump_and_is_looked_for_every_fifteenth_present() {
    let file = std::env::temp_dir().join(format!("ucl-dump-on-{}", std::process::id()));
    let path = file.to_str().unwrap();
    let _ = std::fs::remove_file(&file);
    assert!(!asked(path, 0), "no file");
    std::fs::write(&file, b"").unwrap();
    assert!(!asked(path, 1), "not a present that looks");
    assert!(file.exists(), "a present that does not look leaves the file");
    assert!(asked(path, DUMP_ON_EVERY));
    assert!(!file.exists(), "the file is removed");
    assert!(!asked(path, 2 * DUMP_ON_EVERY), "it asked once");
    // the wait for the file replaces UCL_DUMP_AFTER_S
    let c = Config { work: 100, frames: 2, after: Duration::from_secs(30), targets: DUMPED, min_luma: 0 };
    assert!(due(&c, 100, 0, Duration::MAX));
    assert!(!due(&c, 100, 2, Duration::MAX), "frames all dumped");
}

#[test]
fn draws_count_per_target_by_outcome() {
    let mut f = Frame::default();
    f.draw(&[0x10, 0x20], Some(0x90), RAN);
    f.draw(&[0x10], Some(0x90), STANDIN);
    f.draw(&[0x10], None, PC);
    f.draw(&[0x20], Some(0x80), SKIPPED);
    f.draw(&[], None, RAN);
    assert_eq!(f.work, 5);
    assert_eq!(f.targets[&0x10], [1, 1, 1, 0]);
    assert_eq!(f.targets[&0x20], [1, 0, 0, 1]);
    assert_eq!(f.depth(), Some((0x90, [1, 1, 0, 0])));
    assert_eq!(Frame::default().depth(), None);
}

#[test]
fn targets_rank_by_draws_and_texels_count_by_format() {
    let mut f = Frame::default();
    for (t, n) in [(0x30, 5), (0x10, 9), (0x20, 5)] {
        for _ in 0..n {
            f.draw(&[t], None, if n == 9 { SKIPPED } else { RAN });
        }
    }
    let order: Vec<(usize, u64)> = f.ranked().into_iter().map(|(t, c)| (t, c.iter().sum())).collect();
    assert_eq!(order, vec![(0x10, 9), (0x20, 5), (0x30, 5)]);
    // 8 x 8 texels of 8 bytes (R16G16B16A16_FLOAT), every 4th of every 4th row sampled:
    // (0,0) (4,0) (0,4) (4,4); one of them has a non-zero byte in its last half
    let (w, h, bytes) = (8usize, 8usize, 8usize);
    let pitch = w * bytes;
    let mut data = vec![0u8; pitch * h];
    data[4 * pitch + 4 * bytes + 7] = 1;
    data[pitch + bytes] = 9; // a texel not sampled
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_R16G16B16A16_FLOAT), (1, 1, 4));
    // read as 4-byte texels the same bytes land elsewhere
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM), (0, 0, 4));
    assert_eq!(texel_bytes(DXGI_FORMAT_R11G11B10_FLOAT), 4);
    assert_eq!(texel_bytes(DXGI_FORMAT_R8_UNORM), 1);
    for f in [DXGI_FORMAT_R8G8_TYPELESS, DXGI_FORMAT_B5G6R5_UNORM, DXGI_FORMAT_B5G5R5A1_UNORM, DXGI_FORMAT_B4G4R4A4_UNORM] {
        assert_eq!(texel_bytes(f), 2, "{f:?}");
    }
}

#[test]
fn a_cleared_target_is_not_zero_but_has_no_texel_that_differs() {
    // 8 x 8 of R8G8B8A8 cleared to (0, 0, 0, 1): every texel not zero, none differs
    let (w, h, pitch) = (8usize, 8usize, 32usize);
    let mut data: Vec<u8> = [0, 0, 0, 255].repeat(w * h);
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM), (4, 0, 4));
    // one draw over texel (4, 4)
    data[4 * pitch + 4 * 4] = 200;
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM), (4, 1, 4));
}

#[test]
fn depth_formats_have_their_texel_sizes() {
    for f in [DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_R24G8_TYPELESS] {
        assert_eq!(texel_bytes(f), 4, "{f:?}");
    }
    assert_eq!(texel_bytes(DXGI_FORMAT_D32_FLOAT_S8X24_UINT), 8);
    assert_eq!(texel_bytes(DXGI_FORMAT_R32G8X24_TYPELESS), 8);
    assert_eq!(texel_bytes(DXGI_FORMAT_D16_UNORM), 2);
}

/// One present's target dump reads back 1 GiB at most: the targets past it, in the order
/// dumped, are left out; a first target larger than that still goes.
#[test]
fn a_target_dump_stops_at_a_gib_of_readback() {
    let desc = |w: u64, h: u32, f: DXGI_FORMAT| D3D12_RESOURCE_DESC { Width: w, Height: h, Format: f, ..Default::default() };
    let hdr = readback_bytes(&desc(2560, 1440, DXGI_FORMAT_R32G32B32A32_FLOAT));
    assert_eq!(hdr, 2560 * 1440 * 16);
    // 64 of them: 3.8 GB; 18 fit in 1 GiB
    assert_eq!(dumped_within(&[hdr; 64], DUMP_BYTES_MOST), 18);
    // to_dump asks once per target, with the sizes so far: a target cut stays cut
    for n in 1..=64 {
        assert_eq!(dumped_within(&vec![hdr; n], DUMP_BYTES_MOST), n.min(18), "{n} targets");
    }
    let small = readback_bytes(&desc(1920, 1080, DXGI_FORMAT_R8_UNORM));
    assert_eq!(small, 1920 * 1080);
    assert_eq!(dumped_within(&[small; 64], DUMP_BYTES_MOST), 64, "under the cap: all");
    assert_eq!(dumped_within(&[], DUMP_BYTES_MOST), 0);
    // the order stays: a small target after the one past the cap is left out too
    let half = readback_bytes(&desc(16384, 16384, DXGI_FORMAT_R8G8_UNORM));
    assert_eq!(half, 512 << 20);
    assert_eq!(dumped_within(&[half, half, small], DUMP_BYTES_MOST), 2, "exactly 1 GiB");
    assert_eq!(dumped_within(&[half, half + 1, small], DUMP_BYTES_MOST), 1);
    // a first target larger than the cap goes alone
    let huge = readback_bytes(&desc(16384, 16384, DXGI_FORMAT_R32G32B32A32_FLOAT));
    assert!(huge > DUMP_BYTES_MOST);
    assert_eq!(dumped_within(&[huge], DUMP_BYTES_MOST), 1);
    assert_eq!(dumped_within(&[huge, small], DUMP_BYTES_MOST), 1);
}

/// A written target lists its pipelines by draws (12 at most), each pipeline's inputs noted
/// at its first draw of the frame; the blend line names an inverting logic op.
#[test]
fn a_target_lists_its_pipelines_by_draws() {
    let mut f = Frame::default();
    assert!(f.drew_with(&[0x10], 0xa));
    assert!(!f.drew_with(&[0x10, 0x20], 0xa));
    assert!(f.drew_with(&[0x10], 0xb));
    for p in 0x100..0x110 {
        f.drew_with(&[0x30], p);
    }
    assert_eq!(f.pipelines_of(0x10, 12), (vec![(0xa, 2), (0xb, 1)], 0));
    assert_eq!(f.pipelines_of(0x20, 12), (vec![(0xa, 1)], 0));
    let (v, more) = f.pipelines_of(0x30, 12);
    assert_eq!((v.len(), v[0], more), (12, (0x100, 1), 4));
    let mut b = D3D12_RENDER_TARGET_BLEND_DESC { RenderTargetWriteMask: 0xf, ..Default::default() };
    assert_eq!(blend_text(&b), "blend off, write mask 0xf");
    b.BlendEnable = true.into();
    b.SrcBlend = D3D12_BLEND_SRC_ALPHA;
    b.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    b.BlendOp = D3D12_BLEND_OP_ADD;
    b.SrcBlendAlpha = D3D12_BLEND_ONE;
    b.DestBlendAlpha = D3D12_BLEND_ZERO;
    b.BlendOpAlpha = D3D12_BLEND_OP_REV_SUBTRACT;
    b.LogicOpEnable = true.into();
    b.LogicOp = D3D12_LOGIC_OP_COPY_INVERTED;
    assert_eq!(blend_text(&b), "blend on: colour SRC_ALPHA ADD INV_SRC_ALPHA, alpha ONE REV_SUBTRACT ZERO, logic op COPY_INVERTED, write mask 0xf");
    assert_eq!(shader_stem(17, "ps", 0xab), "target17_ps_00000000000000ab");
}

/// Compute pipelines are listed in order of first use, each with its direct and indirect
/// dispatches, the first direct one's groups, the largest, and the first indirect arguments.
#[test]
fn compute_pipelines_list_in_order_of_first_use() {
    let mut f = Frame::default();
    f.dispatched(0xb, Dispatched::Indirect(None));
    f.dispatched(0xa, Dispatched::Direct([80, 45, 1]));
    f.dispatched(0xb, Dispatched::Indirect(Some("arguments 1x2x3 (max 1)".into())));
    f.dispatched(0xa, Dispatched::Direct([160, 90, 1]));
    f.dispatched(0xa, Dispatched::Direct([1, 1, 1]));
    f.dispatched(0xb, Dispatched::Direct([4, 4, 4]));
    let order: Vec<usize> = f.computes.iter().map(|c| c.pso).collect();
    assert_eq!(order, vec![0xb, 0xa]);
    let b = &f.computes[0];
    assert_eq!((b.direct, b.indirect, b.first, b.largest), (1, 2, Some([4, 4, 4]), Some([4, 4, 4])));
    assert_eq!(b.first_indirect, Some(None), "the first indirect one's arguments were on the GPU");
    let a = &f.computes[1];
    assert_eq!((a.direct, a.indirect, a.first, a.largest, a.first_indirect.clone()), (3, 0, Some([80, 45, 1]), Some([160, 90, 1]), None));
    assert_eq!(f.work, 0, "the work is counted by note_dispatch");
    assert_eq!(groups_text(a.first), "80x45x1");
    assert_eq!(groups_text(None), "none");
    assert_eq!(compute_stem(399, 0xab), "compute399_cs_00000000000000ab");
}

#[test]
fn the_census_stops_at_the_end_of_the_buffer() {
    // 8 x 8 of D32S8X24 (8 bytes), a 256-byte pitch, but the buffer ends in the last row
    // (the footprint's last row is not padded to its pitch): its texels are not read
    let (w, h, pitch) = (8usize, 8usize, 256usize);
    let mut data = vec![1u8; pitch * 4 + 4 * 8 + 4];
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_D32_FLOAT_S8X24_UINT), (3, 0, 3));
    data.extend_from_slice(&[0; 4]);
    assert_eq!(census(&data, w, h, pitch, DXGI_FORMAT_D32_FLOAT_S8X24_UINT), (4, 1, 4));
}

#[test]
fn luma_gate_rejects_black_and_uniform_white_and_accepts_scene() {
    let decode = |_f: DXGI_FORMAT, t: &[u8]| Some([t[0], t[1], t[2]]);
    let (w, h) = (32usize, 32usize);
    let pitch = w * 4;

    // 1. All-black fade -> mean 0, uniform -> rejected for min_luma=30
    let black = vec![0u8; pitch * h];
    let (m_blk, nu_blk) = sample_frame_luma(&black, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM, decode).unwrap();
    assert_eq!(m_blk, 0);
    assert!(!nu_blk);
    assert!(!passes_luma_gate(m_blk, nu_blk, 30));

    // 2. Uniform white flash -> mean 255, uniform -> rejected for min_luma=30
    let white = vec![255u8; pitch * h];
    let (m_wht, nu_wht) = sample_frame_luma(&white, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM, decode).unwrap();
    assert_eq!(m_wht, 255);
    assert!(!nu_wht);
    assert!(!passes_luma_gate(m_wht, nu_wht, 30));

    // 3. Dark dim scene (mean ~10, non-uniform) -> rejected for min_luma=30
    let mut dark = vec![0u8; pitch * h];
    for y in 0..h {
        for x in 0..w {
            let at = y * pitch + x * 4;
            let v = if x < w / 2 { 0 } else { 20 };
            dark[at..at + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let (m_drk, nu_drk) = sample_frame_luma(&dark, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM, decode).unwrap();
    assert!(nu_drk);
    assert!(m_drk < 30);
    assert!(!passes_luma_gate(m_drk, nu_drk, 30));

    // 4. Real scene (sky + sunlit objects, non-uniform, mean >= 30) -> accepted!
    let mut scene = vec![0u8; pitch * h];
    for y in 0..h {
        for x in 0..w {
            let at = y * pitch + x * 4;
            let px = if y < h / 2 { [20, 40, 80, 255] } else { [180, 120, 60, 255] };
            scene[at..at + 4].copy_from_slice(&px);
        }
    }
    let (m_scn, nu_scn) = sample_frame_luma(&scene, w, h, pitch, DXGI_FORMAT_R8G8B8A8_UNORM, decode).unwrap();
    assert!(nu_scn);
    assert!(m_scn >= 30);
    assert!(passes_luma_gate(m_scn, nu_scn, 30));
    // Gate disabled (min_luma = 0) passes everything
    assert!(passes_luma_gate(0, false, 0));
}

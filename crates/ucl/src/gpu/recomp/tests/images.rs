use super::*;

/// A cube T# of two cubes: the face coordinate (face + 8 · cube, as v_cubeid and the console's
/// compiler give it) picks the cube, and image_get_resinfo gives the layers (6 per cube).
#[test]
fn gpu_cube_array_slices() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestSampler, TestTexture, TexDim};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mimg = |name: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(name, "ENC_MIMG", f, None).unwrap() };
    let mut code = Vec::new();
    // v[0:2] = (s, t, face + 8 · cube), T# in s[16:23], S# point in s[24:27]
    code.extend(mimg("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 3)]));
    code.extend(mimg("IMAGE_GET_RESINFO", &[("VDATA", 20), ("VADDR", 3), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 3)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 11));
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (face, cube) = (l % 6, l / 6 % 2);
        r[0] = f(1.5); // the middle of the face
        r[1] = f(1.5);
        r[2] = f((face + 8 * cube) as f32);
        r[3] = 0; // mip
    }
    // 2 x 2 faces, every texel of layer (cube, face) = (face, cube, 6 · cube + face, 1)
    let mut data = Vec::new();
    for cube in 0..2 {
        for face in 0..6 {
            for _ in 0..4 {
                for v in [face as f32, cube as f32, (6 * cube + face) as f32, 1.0] {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    let tex = [TestTexture { dim: TexDim::Cube, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 2, height: 2, depth: 12, texel_bytes: 16, data, uav: false }];
    let samp = [TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_POINT, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &samp).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let (face, cube) = ((l % 6) as f32, (l / 6 % 2) as f32);
        let fl = |i: usize| f32::from_bits(v[i]);
        assert_eq!([fl(10), fl(11), fl(12), fl(13)], [face, cube, 6.0 * cube + face, 1.0], "lane {l}: cube {cube} face {face}");
        assert_eq!(&v[20..24], &[2, 2, 12, 1], "lane {l} resinfo (w, h, layers, mips)");
    }
}

/// image_get_resinfo on a 1D array (DIM 4) gives the layers in y, as RDNA does (GFX9, which
/// binds 1D arrays as 2D arrays, gives them in z and Mesa moves them to y there only).
#[test]
fn image_get_resinfo_1d_array_layers_in_y() {
    let code = prog(&[("IMAGE_GET_RESINFO", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 3), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 4)], None)]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.hlsl.contains("Texture1DArray<float4>"), "{}", t.hlsl);
    let call = t.hlsl.split("_T.GetDimensions(").nth(1).and_then(|s| s.split(')').next()).unwrap_or_else(|| panic!("{}", t.hlsl));
    let args: Vec<&str> = call.split(", ").collect();
    assert!(args.len() == 4 && args[2].ends_with("_h"), "GetDimensions({call}) must write the elements into _h\n{}", t.hlsl);
}

/// A 4-wide 1D array of 3 layers: image_get_resinfo gives (width, layers, _, mips).
#[test]
fn gpu_image_get_resinfo_1d_array() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut code = encode("IMAGE_GET_RESINFO", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 3), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 4)], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 12));
    for r in st.vgpr.iter_mut() {
        r[3] = 0; // mip
    }
    let tex = [TestTexture { dim: TexDim::D1Array, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 1, depth: 3, texel_bytes: 16, data: vec![0; 4 * 3 * 16], uav: false }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        assert_eq!([v[20], v[21], v[23]], [4, 3, 1], "lane {l} resinfo (w, layers, mips)");
    }
}

#[test]
fn gpu_images_sample_load_store_atomic() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestSampler, TestTexture, TexDim};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT};
    let mimg = |name: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(name, "ENC_MIMG", f, None).unwrap() };
    let mut code = Vec::new();
    // T# tex0 in s[16:23] (SRSRC = 4), S# point in s[24:27] (SSAMP = 6), S# linear in s[28:31] (7)
    code.extend(mimg("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)]));
    code.extend(mimg("IMAGE_SAMPLE_L", &[("VDATA", 20), ("VADDR", 30), ("SRSRC", 4), ("SSAMP", 7), ("DMASK", 0xF), ("DIM", 1)]));
    code.extend(mimg("IMAGE_GATHER4_LZ", &[("VDATA", 40), ("VADDR", 33), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)]));
    code.extend(mimg("IMAGE_LOAD", &[("VDATA", 14), ("VADDR", 3), ("SRSRC", 4), ("DMASK", 0x5), ("DIM", 1), ("UNORM", 1)]));
    code.extend(mimg("IMAGE_GET_RESINFO", &[("VDATA", 50), ("VADDR", 5), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1)]));
    // tex1: R32_UINT UAV, T# in s[32:39] (SRSRC = 8); tex2: 1x1 R32_UINT UAV in s[40:47] (10)
    code.extend(mimg("IMAGE_STORE", &[("VDATA", 6), ("VADDR", 37), ("SRSRC", 8), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    code.extend(mimg("IMAGE_ATOMIC_UMAX", &[("VDATA", 7), ("VADDR", 35), ("SRSRC", 10), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    // tex3: 1x1 R32_UINT UAV in s[48:55] (12): image_atomic_inc (no HLSL intrinsic: CAS loop)
    code.extend(mimg("IMAGE_ATOMIC_INC", &[("VDATA", 39), ("VADDR", 35), ("SRSRC", 12), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    st.sgpr[24..28].copy_from_slice(&[0, 0, 0, 0]);
    st.sgpr[28..32].copy_from_slice(&[0, 0, 0, 1]);
    st.sgpr[32..40].copy_from_slice(&tsharp(2, 20, 9));
    st.sgpr[40..48].copy_from_slice(&tsharp(4, 20, 9));
    st.sgpr[48..56].copy_from_slice(&tsharp(6, 20, 9));
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (x, y) = ((l % 4) as u32, (l / 4 % 4) as u32);
        r[0] = f((x as f32 + 0.5) / 4.0);
        r[1] = f((y as f32 + 0.5) / 4.0);
        r[3] = x;
        r[4] = y;
        r[5] = 0;
        r[6] = if l < 16 { 10 * l as u32 } else { 0 };
        r[7] = l as u32;
        r[30] = f(0.5); // between texel columns 1 and 2
        r[31] = f(0.125); // row 0
        r[32] = f(0.0); // lod
        r[33] = f(0.5);
        r[34] = f(0.5);
        r[35] = 0;
        r[36] = 0;
        r[37] = x; // lanes 16.. land outside the 4x4 texture: their stores are dropped
        r[38] = l as u32 / 4;
        r[39] = 100;
    }
    // tex0: 4x4 RGBA32F, texel (x, y) = (x, y, x + 4y, 1)
    let mut t0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, (x + 4 * y) as f32, 1.0] {
                t0.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let tex = vec![
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data: t0, uav: false },
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 4, height: 4, depth: 1, texel_bytes: 4, data: vec![0xEE; 64], uav: true },
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 1, height: 1, depth: 1, texel_bytes: 4, data: vec![0; 4], uav: true },
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 1, height: 1, depth: 1, texel_bytes: 4, data: vec![0; 4], uav: true },
    ];
    let samp = vec![
        TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_POINT, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None },
        TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None },
    ];
    let r = runner::run_code_with(&code, &st, &[], &tex, &samp).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let (x, y) = ((l % 4) as f32, (l / 4 % 4) as f32);
        let fl = |i: usize| f32::from_bits(v[i]);
        assert_eq!([fl(10), fl(11), fl(12), fl(13)], [x, y, x + 4.0 * y, 1.0], "lane {l} sample_lz point");
        assert_eq!([fl(20), fl(21), fl(22), fl(23)], [1.5, 0.0, 1.5, 1.0], "lane {l} sample_l linear");
        assert_eq!([fl(40), fl(41), fl(42), fl(43)], [1.0, 2.0, 2.0, 1.0], "lane {l} gather4 red");
        assert_eq!([fl(14), fl(15)], [x, x + 4.0 * y], "lane {l} image_load dmask x,z");
        assert_eq!(&v[50..54], &[4, 4, 0, 1], "lane {l} get_resinfo (depth 0: a DIM without layers, as RDNA2)");
    }
    let t1: Vec<u32> = r.textures[0].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for i in 0..16 {
        assert_eq!(t1[i], 10 * i as u32, "image_store texel {i}");
    }
    assert_eq!(u32::from_le_bytes(r.textures[1][..4].try_into().unwrap()), 63, "image_atomic_umax");
    assert_eq!(u32::from_le_bytes(r.textures[2][..4].try_into().unwrap()), 64, "image_atomic_inc (64 lanes, limit 100)");
}

/// An image_load of a T# the program also stores through reads through the UAV when the
/// invocation stored through that T# before (`ucl_iw16`); a program without image stores
/// keeps the SRV-only load.
#[test]
fn image_load_of_a_stored_image_reads_through_the_uav() {
    let store = ("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)][..], None);
    let load = ("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)][..], None);
    let t = translate(&prog(&[store, load]), &Options::default()).unwrap();
    assert!(t.hlsl.contains("static uint ucl_iw16 = 0u;") && t.hlsl.contains("ucl_iw16 = s16 + 1u;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("_rw = ucl_iw16 == s16 + 1u;") && t.hlsl.matches("RWTexture2D<uint4>").count() == 2, "{}", t.hlsl);
    let t = translate(&prog(&[load]), &Options::default()).unwrap();
    assert!(!t.hlsl.contains("ucl_iw") && !t.hlsl.contains("RWTexture2D"), "{}", t.hlsl);
}

/// An image the program stores to and then loads in the same dispatch (in-place accumulation,
/// in-place blur, TAA history): RDNA2 reads its own write – the same lane right after the
/// store, a neighbour after the barrier. Each lane stores 1000 + lane to its texel of an 8x8
/// R32_UINT image, loads that texel back, and after `s_barrier` loads the texel of lane ^ 1.
#[test]
fn gpu_image_load_reads_a_store_of_the_same_dispatch() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
    let mimg = |name: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(name, "ENC_MIMG", f, None).unwrap() };
    let mut code = Vec::new();
    // T# in s[16:23] (SRSRC = 4): own texel (v0, v1), neighbour's texel (v3, v4)
    code.extend(mimg("IMAGE_STORE", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    code.extend(mimg("IMAGE_LOAD", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    code.extend(encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
    code.extend(mimg("IMAGE_LOAD", &[("VDATA", 11), ("VADDR", 3), ("SRSRC", 4), ("DMASK", 0x1), ("DIM", 1), ("UNORM", 1)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 20, 9));
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let n = l ^ 1;
        r[0] = (l % 8) as u32;
        r[1] = (l / 8) as u32;
        r[2] = 1000 + l as u32;
        r[3] = (n % 8) as u32;
        r[4] = (n / 8) as u32;
    }
    let tex = [TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 8, height: 8, depth: 1, texel_bytes: 4, data: vec![0xEE; 8 * 8 * 4], uav: true }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    let t: Vec<u32> = r.textures[0].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for l in 0..64 {
        assert_eq!(t[l], 1000 + l as u32, "image_store texel {l}");
    }
    let bad: Vec<String> = (0..64)
        .filter(|&l| r.vgpr[l][10] != 1000 + l as u32 || r.vgpr[l][11] != 1000 + (l ^ 1) as u32)
        .map(|l| format!("lane {l}: own {:#x}, neighbour {:#x}", r.vgpr[l][10], r.vgpr[l][11]))
        .collect();
    assert!(bad.is_empty(), "image_load after image_store of the same dispatch (want 1000 + lane, 1000 + (lane ^ 1)):\n{}", bad.join("\n"));
}

/// Static samplers: the program builds two S# from constants (point / linear, clamp) – as
/// the console compiler places a root signature's static samplers – and samples the same
/// texel boundary with each; they become static samplers of the root signature.
#[test]
fn gpu_static_samplers_from_constants_in_code() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let clamp = 2 | 2 << 3 | 2 << 6;
    let point = [clamp, 0x00FF_F000u32, 0, 0];
    let linear = [clamp, 0x00FF_F000, 1 << 20 | 1 << 22, 0];
    let mov = |r: u64, v: u32| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        if v == 0 {
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", r), ("SSRC0", 128)], None)
        } else {
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", r), ("SSRC0", 255)], Some(v))
        }
    };
    let mut list = Vec::new();
    for k in 0..4 {
        list.push(mov(24 + k as u64, point[k]));
        list.push(mov(28 + k as u64, linear[k]));
    }
    // T# tex0 in s[16:23] (SRSRC = 4); S# point s[24:27] (SSAMP = 6), linear s[28:31] (7)
    list.push(("IMAGE_SAMPLE_LZ", "ENC_MIMG", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None));
    list.push(("IMAGE_SAMPLE_LZ", "ENC_MIMG", vec![("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 7), ("DMASK", 0xF), ("DIM", 1)], None));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);
    let t = translate(&code, &Options::default()).unwrap();
    assert_eq!(t.static_samplers, vec![(point, false), (linear, false)], "two static samplers from the code");
    assert!(!t.hlsl.contains("SamplerDescriptorHeap"), "no sampler heap lookups left");

    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    for r in st.vgpr.iter_mut() {
        r[0] = f(0.5); // the boundary between texel columns 1 and 2
        r[1] = f(0.125); // row 0
    }
    // 4x4 RGBA32F, texel (x, y) = (x, y, x + 4y, 1)
    let mut t0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, (x + 4 * y) as f32, 1.0] {
                t0.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let tex = vec![TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data: t0, uav: false }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let fl = |i: usize| f32::from_bits(v[i]);
        assert_eq!([fl(10), fl(11), fl(12), fl(13)], [2.0, 0.0, 2.0, 1.0], "lane {l}: static point sampler");
        assert_eq!([fl(20), fl(21), fl(22), fl(23)], [1.5, 0.0, 1.5, 1.0], "lane {l}: static linear sampler");
    }
    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32");
    }
    // The compute prologue branches on DispatchX thread limits. Both sampler handles
    // must dominate their uses on either path, including lanes masked off at entry.
    let mut compute = vec![
        ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 8), ("SRC0", 131), ("VSRC1", 0)], None), // lane * 8 bytes
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 9), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 0), ("SRC0", 255)], Some(f(0.5))),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 1), ("SRC0", 255)], Some(f(0.125))),
    ];
    compute.extend(list);
    compute.extend([
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", V + 20)], None),
        ("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", vec![("ADDR", 8), ("DATA", 10), ("SADDR", 0x7D)], None),
    ]);
    let refs: Vec<_> = compute.iter().map(|(n, e, fields, literal)| (*n, *e, fields.as_slice(), *literal)).collect();
    let cs = super::super::CsInterface { threads: [32, 1, 1], user_sgprs: 24, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let options = crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let translated = crate::gpu::dxil::kernel::translate_compute(&prog(&refs), options, &cs).unwrap();
    assert_eq!(translated.static_samplers, [(point, false), (linear, false)]);
    let sentinel = 0xa5a5_5a5a;
    let initial = [sentinel; 64];
    for (limit, active) in [(0, 32), (17, 17)] {
        st.sgpr[super::super::IO_THREAD_LIMIT[0]] = limit;
        let result = runner::run_with_statics(&translated.dxil, &st, &initial, &tex, &[], &translated.static_samplers).unwrap();
        let mut expected = initial;
        for lane in expected[..active * 2].chunks_exact_mut(2) {
            lane.copy_from_slice(&[f(2.0), f(1.5)]);
        }
        assert_eq!(result.mem, expected, "DispatchX thread limit {limit}");
    }
}

/// A VS + PS pipeline whose stages both have a static sampler: each stage's start at register 0
/// (`pso::stage_static_samplers`), so its PS is translated as when linked with any other VS. The
/// VS samples a texel boundary with its point sampler, the PS with its linear one at the same
/// register; each must get its own.
#[test]
fn gpu_vs_and_ps_static_samplers_share_registers() {
    use std::mem::transmute_copy;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    if !gpu_ready() {
        return;
    }
    let clamp = 2 | 2 << 3 | 2 << 6;
    let point = ([clamp, 0x00FF_F000u32, 0, 0], false);
    let linear = ([clamp, 0x00FF_F000, 1 << 20 | 1 << 22, 0], false);
    let sample = "Texture2D<float4> t = ResourceDescriptorHeap[0]; float4 s = t.SampleLevel(ucl_ss0, float2(0.5, 0.125), 0);";
    let vs = super::super::dxc::compile(
        &format!("SamplerState ucl_ss0 : register(s0, space1);\nstruct V {{ float4 pos : SV_Position; float4 v : TEXCOORD0; }};\nV main(float2 p : POSITION) {{ {sample} V o; o.pos = float4(p, 0, 1); o.v = s; return o; }}\n"),
        "main",
        "vs_6_6",
        &[],
    )
    .unwrap();
    let ps = super::super::dxc::compile(
        &format!("SamplerState ucl_ss0 : register(s0, space1);\nfloat4 main(float4 pos : SV_Position, float4 v : TEXCOORD0) : SV_Target {{ {sample} return float4(v.x, s.x, 0, 1); }}\n"),
        "main",
        "ps_6_6",
        &[],
    )
    .unwrap();
    // 4x4 RGBA32F, texel (x, y) = (x, y, x + 4y, 1)
    let mut data = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, (x + 4 * y) as f32, 1.0] {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let tex = runner::ViewTexture {
        res: D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        },
        srv: D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        },
        data,
        row_bytes: 64,
    };
    let dev = runner::device().unwrap();
    let rs = super::super::pso::abi_graphics_root_signature_with(&dev, &[point, linear], 1).expect("root signature with the VS's and the PS's sampler at s0");
    let names = [c"POSITION"];
    let elems = [D3D12_INPUT_ELEMENT_DESC {
        SemanticName: windows::core::PCSTR(names[0].as_ptr() as *const u8),
        SemanticIndex: 0,
        Format: DXGI_FORMAT_R32G32_FLOAT,
        InputSlot: 0,
        AlignedByteOffset: 0,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }];
    let px = unsafe {
        let mut pd = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: transmute_copy(&rs),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr() as _, BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr() as _, BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: 1 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.DepthClipEnable = true.into();
        pd.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let pso: ID3D12PipelineState = dev.CreateGraphicsPipelineState(&pd).expect("graphics PSO");
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let draw = runner::Draw { sgprs: vec![], scissor: [0, 0, 4, 4] };
        runner::draw_on_multi(&dev, &pso, &rs, &verts, 8, &[draw], &[0; 4], &[tex], &[], 4, [0.0; 4]).expect("draw")
    };
    for (i, p) in px.iter().enumerate() {
        assert_eq!(*p, [2.0, 1.5, 0.0, 1.0], "pixel {i}: (VS point sample, PS linear sample)");
    }
}

/// A static sampler's S# word that the compiler writes bit-reversed (`s_brev_b32 s26, 40` is
/// 0x14000000: a constant with only high bits set) is a constant like one from s_mov: the
/// S# is a static sampler, not the sampler-heap entry its word 3 (0 here) would name.
fn brev_sampler_program() -> (Vec<u8>, [u32; 4]) {
    let clamp = 2 | 2 << 3 | 2 << 6;
    let point = [clamp, 0x00FF_F000u32, 40u32.reverse_bits(), 0];
    // T# tex0 in s[16:23] (SRSRC = 4); S# s[24:27] (SSAMP = 6)
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], Some(point[0])),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(point[1])),
        ("S_BREV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 128 + 40)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 128)], None),
        ("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
    ]);
    (code, point)
}

#[test]
fn static_sampler_word_from_s_brev_is_a_constant() {
    let (code, point) = brev_sampler_program();
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert_eq!(t.static_samplers, vec![(point, false)], "the S# with a bit-reversed word is a static sampler");
    assert!(!t.hlsl.contains("SamplerDescriptorHeap"), "no sampler heap lookup left");
}

/// An S# the compiler builds with `s_movk_i32`, `s_bfm_b32 s25, 12, 12` (a run of set bits:
/// 0x00fff000) and a 64-bit move of a 32-bit literal for words 2 and 3 is a static sampler.
/// Before, s_bfm and the literal move were not constants and the taps of a history
/// reprojection sampled through sampler-heap entry 0 (point, wrap, mip 0).
#[test]
fn static_sampler_words_from_s_bfm_and_a_64_bit_literal_move_are_constants() {
    let clamp = 2 | 2 << 3 | 2 << 6;
    let linear = [clamp, 0x00FF_F000u32, 0x1850_0000u32, 0];
    let code = prog(&[
        ("S_MOVK_I32", "ENC_SOPK", &[("SDST", 24), ("SIMM16", clamp as u64)], None),
        ("S_BFM_B32", "ENC_SOP2", &[("SDST", 25), ("SSRC0", 128 + 12), ("SSRC1", 128 + 12)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(linear[2])),
        ("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert_eq!(t.static_samplers, vec![(linear, false)], "the S# built with s_bfm and a 64-bit literal move is a static sampler");
    assert!(!t.hlsl.contains("SamplerDescriptorHeap"), "no sampler heap lookup left");
}

/// An S# set before a branch and sampled after it (the compiler sets the S# of a blur's taps
/// before the loop, of an effect before its `if`) is a static sampler all the same: the
/// constants are followed into the next block. Before, a block's start forgot them and the
/// shader sampled through sampler-heap entry 0 (point, wrap, mip 0).
#[test]
fn static_sampler_set_before_a_branch_is_a_constant_after_it() {
    let clamp = 2 | 2 << 3 | 2 << 6;
    let linear = [clamp, 0x00FF_F000u32, 0x0050_0000u32, 0];
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], Some(linear[0])),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(linear[1])),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(linear[2])),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 128)], None),
        // (both ways go to the next instruction: it starts a block)
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 0)], None),
        ("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
    ]);
    let pixel = Options { mode: Mode::Pixel(crate::gpu::recomp::PsInterface::default()), ..Default::default() };
    let t = translate(&code, &pixel).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert_eq!(t.static_samplers, vec![(linear, false)], "the S# set before the branch is a static sampler");
    assert!(!t.hlsl.contains("SamplerDescriptorHeap"), "no sampler heap lookup left");
    // a program that does not draw is read block by block, as before
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.static_samplers.is_empty(), "{:?}", t.static_samplers);
}

/// Two ways into a block that leave different words in an S# register: not a constant there,
/// the sampler is looked up as before.
#[test]
fn an_s_word_that_differs_by_the_way_in_is_no_constant() {
    let clamp = 2 | 2 << 3 | 2 << 6;
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 255)], Some(clamp)),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 25), ("SSRC0", 255)], Some(0x00FF_F000)),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(0x0050_0000)),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 27), ("SSRC0", 128)], None),
        // over the next move (two dwords): one way keeps the first s26, the other sets another
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 26), ("SSRC0", 255)], Some(0)),
        ("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
    ]);
    let pixel = Options { mode: Mode::Pixel(crate::gpu::recomp::PsInterface::default()), ..Default::default() };
    let t = translate(&code, &pixel).unwrap();
    assert!(t.static_samplers.is_empty(), "{:?}", t.static_samplers);
}

/// The same program on the GPU: the texel a point sampler picks at a texel boundary.
#[test]
fn gpu_static_sampler_word_from_s_brev() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let (code, _) = brev_sampler_program();
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    for r in st.vgpr.iter_mut() {
        r[0] = f(0.5); // the boundary between texel columns 1 and 2
        r[1] = f(0.125); // row 0
    }
    // 4x4 RGBA32F, texel (x, y) = (x, y, x + 4y, 1)
    let mut t0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, (x + 4 * y) as f32, 1.0] {
                t0.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let tex = vec![TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data: t0, uav: false }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let fl = |i: usize| f32::from_bits(v[i]);
        assert_eq!([fl(10), fl(11), fl(12), fl(13)], [2.0, 0.0, 2.0, 1.0], "lane {l}: static point sampler");
    }
}

#[test]
fn gpu_images_a16_d16() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestSampler, TestTexture, TexDim};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mimg = |name: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(name, "ENC_MIMG", f, None).unwrap() };
    let mut code = Vec::new();
    // coordinates (u, v) as f16 in v0; result as 4 halves in v[10:11]
    code.extend(mimg("IMAGE_SAMPLE_LZ", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1), ("A16", 1), ("D16", 1)]));
    // integer coordinates (x, y) as 16-bit in v1; x and z in v[12:13] as 32-bit
    code.extend(mimg("IMAGE_LOAD", &[("VDATA", 12), ("VADDR", 1), ("SRSRC", 4), ("DMASK", 0x5), ("DIM", 1), ("UNORM", 1), ("A16", 1)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    let h = |x: f32| half_bits(x);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (x, y) = ((l % 4) as u32, (l / 4 % 4) as u32);
        r[0] = h((x as f32 + 0.5) / 4.0) | h((y as f32 + 0.5) / 4.0) << 16;
        r[1] = x | y << 16;
    }
    let mut t0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, (x + 4 * y) as f32, 1.0] {
                t0.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let tex = vec![TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data: t0, uav: false }];
    let samp = vec![TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_POINT, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &samp).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let (x, y) = ((l % 4) as f32, (l / 4 % 4) as f32);
        assert_eq!((v[10], v[11]), (h(x) | h(y) << 16, h(x + 4.0 * y) | h(1.0) << 16), "lane {l} a16+d16 sample");
        assert_eq!([f32::from_bits(v[12]), f32::from_bits(v[13])], [x, x + 4.0 * y], "lane {l} a16 load");
    }
}

/// image_get_resinfo with DIM 1D or 2D on a 2D MSAA T# (TYPE 14) or a 2D MSAA-array T# (TYPE 15)
/// gives (width, height, 0, 1) on RDNA2 (AnyPS5#25723, gfx1036). A 4x2 texture of 4 samples, and
/// a 4x2 array of 3 slices of 4 samples. The level count is 1 on every host: queried through a
/// Texture2D handle, the multisampled view reported log2(samples) + 1 = 3 on RADV.
#[test]
fn gpu_image_get_resinfo_dim_2d_of_an_msaa_tsharp() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mimg = |vdata: u64, srsrc: u64, dim: u64| encode("IMAGE_GET_RESINFO", "ENC_MIMG", &[("VDATA", vdata), ("VADDR", 3), ("SRSRC", srsrc), ("DMASK", 0xF), ("DIM", dim)], None).unwrap();
    // T# 14 in s[16:23], T# 15 in s[24:31]; DIM 2D, then DIM 1D, on each
    let mut code = Vec::new();
    code.extend(mimg(20, 4, 1));
    code.extend(mimg(24, 4, 0));
    code.extend(mimg(28, 6, 1));
    code.extend(mimg(32, 6, 0));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 14));
    st.sgpr[24..32].copy_from_slice(&tsharp(2, 77, 15));
    for r in st.vgpr.iter_mut() {
        r[3] = 0;
    }
    let tex = [
        TestTexture { dim: TexDim::D2Ms(4), format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 2, depth: 1, texel_bytes: 16, data: vec![0; 4 * 2 * 4 * 16], uav: false },
        TestTexture { dim: TexDim::D2MsArray(4), format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 2, depth: 3, texel_bytes: 16, data: vec![0; 3 * 4 * 2 * 4 * 16], uav: false },
    ];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    assert_eq!(&r.vgpr[0][20..24], &[4, 2, 0, 1], "resinfo (w, h, d, mips) of DIM 2D on a 4-sample T#");
    assert_eq!(&r.vgpr[0][24..28], &[4, 2, 0, 1], "resinfo (w, h, d, mips) of DIM 1D on a 4-sample T#");
    assert_eq!(&r.vgpr[0][28..32], &[4, 2, 0, 1], "resinfo (w, h, d, mips) of DIM 2D on a 4-sample array T#");
    assert_eq!(&r.vgpr[0][32..36], &[4, 2, 0, 1], "resinfo (w, h, d, mips) of DIM 1D on a 4-sample array T#");
}

/// image_get_resinfo at a mip past the T#'s last level: RDNA2 gives 0 for width, height and
/// depth or layers and the level count as usual (AnyPS5#22724, gfx1036; D3D12 GetDimensions
/// zeroes them past the view's levels, so only channels the translators fill in can differ).
/// Single-level 2D, 2D array, 3D and cube T#s queried at mips 0, 1, 2, 15 and 0xffffffff.
#[test]
fn gpu_image_get_resinfo_past_last_level() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mimg = |vdata: u64, srsrc: u64, dim: u64| encode("IMAGE_GET_RESINFO", "ENC_MIMG", &[("VDATA", vdata), ("VADDR", 3), ("SRSRC", srsrc), ("DMASK", 0xF), ("DIM", dim)], None).unwrap();
    // (name, VDATA, SRSRC, DIM, T# TYPE)
    let cases: [(&str, u64, u64, u64, u32); 4] = [("2D", 20, 4, 1, 9), ("2D array", 24, 6, 5, 13), ("3D", 28, 8, 2, 10), ("cube", 32, 10, 3, 11)];
    let mut code = Vec::new();
    for &(_, vdata, srsrc, dim, _) in &cases {
        code.extend(mimg(vdata, srsrc, dim));
    }
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    for (i, &(_, _, srsrc, _, ty)) in cases.iter().enumerate() {
        let s = 4 * srsrc as usize;
        st.sgpr[s..s + 8].copy_from_slice(&tsharp(2 * i as u32, 77, ty));
    }
    let mips = [0u32, 1, 2, 15, 0xFFFF_FFFF];
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[3] = mips[l % mips.len()];
    }
    let t = |dim: TexDim, width: u32, height: u32, depth: u32| TestTexture { dim, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width, height, depth, texel_bytes: 16, data: vec![0; (width * height * depth * 16) as usize], uav: false };
    let tex = [t(TexDim::D2, 8, 4, 1), t(TexDim::D2Array, 8, 4, 3), t(TexDim::D3, 8, 4, 2), t(TexDim::Cube, 4, 4, 12)];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    let mut bad = Vec::new();
    for (l, &mip) in mips.iter().enumerate() {
        for &(name, vdata, ..) in &cases {
            let v = &r.vgpr[l][vdata as usize..vdata as usize + 4];
            eprintln!("resinfo {name:9} mip {mip:#010x}: {v:?}");
            if mip >= 1 && v != [0, 0, 0, 1] {
                bad.push(format!("{name} mip {mip:#x}: {v:?}, RDNA2 gives [0, 0, 0, 1]"));
            }
        }
    }
    assert!(bad.is_empty(), "resinfo past the last level:\n{}", bad.join("\n"));
}

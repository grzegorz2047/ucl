#![cfg(feature = "t-d3d12x-real")]
use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;

#[test]
fn integer_rtv_blend_sanitization_clears_uint_sint_and_preserves_float() {
    assert!(is_integer_dxgi_format(DXGI_FORMAT_R8_UINT));
    assert!(is_integer_dxgi_format(DXGI_FORMAT_R16G16_SINT));
    assert!(is_integer_dxgi_format(DXGI_FORMAT_R10G10B10A2_UINT));
    assert!(is_integer_dxgi_format(DXGI_FORMAT_R32G32B32A32_SINT));
    assert!(!is_integer_dxgi_format(DXGI_FORMAT_R8G8B8A8_UNORM));
    assert!(!is_integer_dxgi_format(DXGI_FORMAT_R16G16B16A16_FLOAT));
    assert!(!is_integer_dxgi_format(DXGI_FORMAT_UNKNOWN));

    // Case 1: IndependentBlendEnable=TRUE -> clears only integer RT slots, preserves float slots.
    let mut g: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    g.NumRenderTargets = 3;
    g.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    g.RTVFormats[1] = DXGI_FORMAT_R8_UINT;
    g.RTVFormats[2] = DXGI_FORMAT_R16G16_SINT;
    g.BlendState.IndependentBlendEnable = true.into();
    for i in 0..3 {
        g.BlendState.RenderTarget[i].BlendEnable = true.into();
        g.BlendState.RenderTarget[i].LogicOpEnable = true.into();
        g.BlendState.RenderTarget[i].RenderTargetWriteMask = 0xF;
    }
    pc_topology_type(&mut g);
    assert!(g.BlendState.IndependentBlendEnable.as_bool());
    assert!(g.BlendState.RenderTarget[0].BlendEnable.as_bool());
    assert!(!g.BlendState.RenderTarget[1].BlendEnable.as_bool());
    assert!(!g.BlendState.RenderTarget[1].LogicOpEnable.as_bool());
    assert!(!g.BlendState.RenderTarget[2].BlendEnable.as_bool());
    assert!(!g.BlendState.RenderTarget[2].LogicOpEnable.as_bool());
    assert_eq!(g.BlendState.RenderTarget[1].RenderTargetWriteMask, 0xF);

    // Case 2: IndependentBlendEnable=FALSE with mixed float + integer RTs -> promotes to independent blend.
    let mut m: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    m.NumRenderTargets = 2;
    m.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    m.RTVFormats[1] = DXGI_FORMAT_R32_UINT;
    m.BlendState.IndependentBlendEnable = false.into();
    m.BlendState.RenderTarget[0].BlendEnable = true.into();
    m.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
    m.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    m.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
    pc_topology_type(&mut m);
    assert!(m.BlendState.IndependentBlendEnable.as_bool());
    assert!(m.BlendState.RenderTarget[0].BlendEnable.as_bool());
    assert!(!m.BlendState.RenderTarget[1].BlendEnable.as_bool());
    assert!(!m.BlendState.RenderTarget[1].LogicOpEnable.as_bool());
    assert_eq!(m.BlendState.RenderTarget[1].SrcBlend, D3D12_BLEND_SRC_ALPHA);

    // Case 3: IndependentBlendEnable=FALSE with all-integer RTs -> clears blend on slot 0 without
    // enabling independent blend; a logic op stays only when every target is UINT.
    let mut a: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    a.NumRenderTargets = 1;
    a.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_SINT;
    a.BlendState.IndependentBlendEnable = false.into();
    a.BlendState.RenderTarget[0].BlendEnable = true.into();
    a.BlendState.RenderTarget[0].LogicOpEnable = true.into();
    pc_topology_type(&mut a);
    assert!(!a.BlendState.IndependentBlendEnable.as_bool());
    assert!(!a.BlendState.RenderTarget[0].BlendEnable.as_bool());
    assert!(!a.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
}

fn logic_op_pso(formats: &[DXGI_FORMAT], blend: bool) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
    let mut g: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    g.NumRenderTargets = formats.len() as u32;
    g.RTVFormats[..formats.len()].copy_from_slice(formats);
    g.BlendState.IndependentBlendEnable = false.into();
    g.BlendState.RenderTarget[0].BlendEnable = blend.into();
    g.BlendState.RenderTarget[0].LogicOpEnable = true.into();
    g.BlendState.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_OR;
    g.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xF;
    g
}

fn sanitize(g: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, logic_op_supported: bool) {
    sanitize_integer_rt_blend(&mut g.BlendState, g.NumRenderTargets, &g.RTVFormats, logic_op_supported);
}

#[test]
fn logic_op_dropped_without_output_merger_logic_op() {
    let mut g = logic_op_pso(&[DXGI_FORMAT_R32_UINT], false);
    sanitize(&mut g, false);
    assert!(!g.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
    assert!(!g.BlendState.RenderTarget[0].BlendEnable.as_bool());
    let mut k = logic_op_pso(&[DXGI_FORMAT_R32_UINT], false);
    sanitize(&mut k, true);
    assert!(k.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
}

#[test]
fn logic_op_stays_on_uint_render_targets() {
    for blend in [false, true] {
        let mut g = logic_op_pso(&[DXGI_FORMAT_R32_UINT], blend);
        sanitize(&mut g, true);
        let rt = g.BlendState.RenderTarget[0];
        assert!(rt.LogicOpEnable.as_bool(), "blend={blend}");
        assert_eq!(rt.LogicOp, D3D12_LOGIC_OP_OR);
        assert!(!rt.BlendEnable.as_bool());
        assert!(!g.BlendState.IndependentBlendEnable.as_bool());
    }
    // Several UINT targets share slot 0's logic op.
    let mut m = logic_op_pso(&[DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R16G16_UINT], false);
    sanitize(&mut m, true);
    assert!(m.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
    assert!(!m.BlendState.IndependentBlendEnable.as_bool());
}

#[test]
fn logic_op_dropped_unless_every_target_is_uint() {
    // SINT alone, or UINT next to SINT: logic op is invalid on PC, drop it.
    for formats in [&[DXGI_FORMAT_R32_SINT][..], &[DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8_SINT][..]] {
        let mut g = logic_op_pso(formats, false);
        sanitize(&mut g, true);
        assert!(!g.BlendState.RenderTarget[0].LogicOpEnable.as_bool(), "{formats:?}");
        assert!(!g.BlendState.RenderTarget[0].BlendEnable.as_bool());
    }
    // UINT next to a float target with blending: promoted to independent blend, no logic op.
    let mut f = logic_op_pso(&[DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R32_UINT], true);
    sanitize(&mut f, true);
    assert!(f.BlendState.IndependentBlendEnable.as_bool());
    assert!(f.BlendState.RenderTarget[0].BlendEnable.as_bool());
    for i in 0..2 {
        assert!(!f.BlendState.RenderTarget[i].LogicOpEnable.as_bool());
    }
    // IndependentBlendEnable=TRUE: integer slots lose blend and logic op, as before.
    let mut ind = logic_op_pso(&[DXGI_FORMAT_R32_UINT], true);
    ind.BlendState.IndependentBlendEnable = true.into();
    sanitize(&mut ind, true);
    assert!(!ind.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
    assert!(!ind.BlendState.RenderTarget[0].BlendEnable.as_bool());
    // Float-only target set: logic ops need UINT targets, so it is dropped; blending stays.
    let mut fl = logic_op_pso(&[DXGI_FORMAT_R8G8B8A8_UNORM], false);
    sanitize(&mut fl, true);
    assert!(!fl.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
    let mut fb = logic_op_pso(&[DXGI_FORMAT_R8G8B8A8_UNORM], true);
    sanitize(&mut fb, true);
    assert!(!fb.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
    assert!(fb.BlendState.RenderTarget[0].BlendEnable.as_bool());
    // An UNKNOWN slot inside NumRenderTargets is not UINT.
    let mut u = logic_op_pso(&[DXGI_FORMAT_R32_UINT, DXGI_FORMAT_UNKNOWN], false);
    sanitize(&mut u, true);
    assert!(!u.BlendState.RenderTarget[0].LogicOpEnable.as_bool());
}

#[test]
fn rt_format_array_layout_matches_stream_parsing() {
    assert_eq!(std::mem::offset_of!(D3D12_RT_FORMAT_ARRAY, RTFormats), 0);
    assert_eq!(std::mem::offset_of!(D3D12_RT_FORMAT_ARRAY, NumRenderTargets), 32);
    assert_eq!(std::mem::size_of::<D3D12_RT_FORMAT_ARRAY>(), 36);
}

#[test]
fn srv_tsharp_populates_base_level_and_msaa_last_level() {
    // Non-MSAA 2D texture with MostDetailedMip > 0 (CS_MinTimestepReduce extracts BASE_LEVEL = (t[3] >> 12) & 0xF).
    let tex2d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 9,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 3, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
    };
    let t = srv_tsharp_from_desc(42, &tex2d, Some(&srv)).unwrap();
    let img = crate::gpu::desc::image(&t).unwrap();
    assert_eq!(t[0], 42);
    assert_eq!((t[3] >> 12) & 0xF, 3, "BASE_LEVEL must encode MostDetailedMip");
    assert_eq!((t[3] >> 16) & 0xF, 6, "LAST_LEVEL = base + mips - 1");
    assert_eq!((t[5] >> 4) & 0xF, 8, "MAX_MIP = res.MipLevels - 1");
    assert_eq!((img.width, img.height, img.base_level, img.last_level, img.max_mip), (512, 256, 3, 6, 8));
    assert_eq!((img.width >> img.base_level, img.height >> img.base_level), (64, 32));
    let (re_res, re_srv) = crate::gpu::desc::image_d3d12(&img).unwrap();
    assert_eq!(re_res.MipLevels, 9);
    assert_eq!(unsafe { (re_srv.Anonymous.Texture2D.MostDetailedMip, re_srv.Anonymous.Texture2D.MipLevels) }, (3, 4));

    // MipLevels == u32::MAX (all remaining mips from MostDetailedMip through res.MipLevels - 1),
    // and non-zero ResourceMinLODClamp encodes GFX10 T# MIN_LOD (u4.8 in t[1][19:8]).
    let srv_all = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 2, MipLevels: u32::MAX, PlaneSlice: 0, ResourceMinLODClamp: 2.5 },
        },
        ..srv
    };
    let t_all = srv_tsharp_from_desc(7, &tex2d, Some(&srv_all)).unwrap();
    assert_eq!((t_all[1] >> 8) & 0xFFF, 0x280, "MIN_LOD u4.8 must encode ResourceMinLODClamp=2.5");
    let img_all = crate::gpu::desc::image(&t_all).unwrap();
    assert_eq!((img_all.base_level, img_all.last_level, img_all.max_mip), (2, 8, 8));
    assert!((img_all.min_lod - 2.5).abs() < 1e-6, "parsed min_lod must round-trip: {}", img_all.min_lod);
    let (_, re_srv_all) = crate::gpu::desc::image_d3d12(&img_all).unwrap();
    assert!((unsafe { re_srv_all.Anonymous.Texture2D.ResourceMinLODClamp } - 2.5).abs() < 1e-6);
    // Negative / NaN clamps encode 0; > 15.996 saturates to 0xFFF without touching adjacent bits.
    let srv_hi = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 9, PlaneSlice: 0, ResourceMinLODClamp: 99.0 },
        },
        ..srv
    };
    let t_hi = srv_tsharp_from_desc(7, &tex2d, Some(&srv_hi)).unwrap();
    assert_eq!((t_hi[1] >> 8) & 0xFFF, 0xFFF);
    assert_eq!(t_hi[1] & !0x000F_FF00, t_all[1] & !0x000F_FF00, "MIN_LOD must not clobber adjacent t[1] bits");
    let srv_neg = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 9, PlaneSlice: 0, ResourceMinLODClamp: -1.0 },
        },
        ..srv
    };
    assert_eq!((srv_tsharp_from_desc(7, &tex2d, Some(&srv_neg)).unwrap()[1] >> 8) & 0xFFF, 0);

    // MSAA 2D & 2DArray SRVs: LAST_LEVEL = log2(SampleDesc.Count) (PS_PuddleDetect / MSAA resinfo).
    for (samples, want_last) in [(2u32, 1u32), (4, 2), (8, 3)] {
        let msaa = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        };
        let msaa_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMS,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        let t_ms = srv_tsharp_from_desc(99, &msaa, Some(&msaa_srv)).unwrap();
        let img_ms = crate::gpu::desc::image(&t_ms).unwrap();
        assert_eq!(img_ms.ty, crate::gpu::desc::ImageType::D2Msaa);
        assert_eq!((img_ms.base_level, img_ms.last_level), (0, want_last), "{samples}x MSAA");
        let (re_ms, _) = crate::gpu::desc::image_d3d12(&img_ms).unwrap();
        assert_eq!(re_ms.SampleDesc.Count, samples);

        // Default NULL SRV desc on an MSAA resource must also populate LAST_LEVEL = log2(samples).
        let img_null = crate::gpu::desc::image(&srv_tsharp_from_desc(99, &msaa, None).unwrap()).unwrap();
        assert_eq!((img_null.ty, img_null.base_level, img_null.last_level), (crate::gpu::desc::ImageType::D2Msaa, 0, want_last));
    }

    let msaa_arr = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1280,
        Height: 720,
        DepthOrArraySize: 4,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
        ..Default::default()
    };
    let msaa_arr_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R16G16_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: 4 },
        },
    };
    let img_arr = crate::gpu::desc::image(&srv_tsharp_from_desc(11, &msaa_arr, Some(&msaa_arr_srv)).unwrap()).unwrap();
    assert_eq!((img_arr.ty, img_arr.depth, img_arr.base_level, img_arr.last_level), (crate::gpu::desc::ImageType::D2MsaaArray, 4, 0, 2));
}

/// A stencil view is a UINT view: its T# has a uint format, so translated shaders load it as
/// integers (`img_cls`: the buffer-format table's numeric type 4); the depth view stays float.
#[test]
fn srv_tsharp_of_a_stencil_view_has_a_uint_format() {
    let class = |fmt: u32| (crate::gpu::recomp::emit::buf_format_info(fmt as usize) >> 3) & 7;
    for (resource, stencil, depth) in [
        (DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_X24_TYPELESS_G8_UINT, DXGI_FORMAT_R24_UNORM_X8_TYPELESS),
        (DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS),
    ] {
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2560,
            Height: 1440,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: resource,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let view = |format, plane| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: plane, ResourceMinLODClamp: 0.0 },
            },
        };
        let s = crate::gpu::desc::image(&srv_tsharp_from_desc(5, &rd, Some(&view(stencil, 1))).unwrap()).unwrap();
        assert_eq!((s.format, class(s.format)), (5, 4), "stencil view {stencil:?}: T# format 8_UINT, uint class");
        assert_eq!((s.width, s.height), (2560, 1440));
        let d = crate::gpu::desc::image(&srv_tsharp_from_desc(6, &rd, Some(&view(depth, 0))).unwrap()).unwrap();
        assert_ne!(class(d.format), 4, "depth view {depth:?} stays a float image");
    }
}

/// A translated `image_load` of a stencil view (the T# `srv_tsharp_from_desc` writes for it)
/// gives the stencil values: in the second component, as the PC view has them.
#[test]
fn gpu_image_load_of_a_stencil_view_gives_the_stencil() {
    use crate::gpu::recomp::runner::{self, KernelState, TestTexture, TexDim};
    use crate::gpu::rdna2::encode;
    match (runner::adapter(), runner::wave64_programs_supported(), crate::gpu::recomp::dxc::location()) {
        (Ok(_), Ok(true), Ok(_)) => {}
        (a, _, d) => return runner::skip_test(if a.is_err() { "no GPU" } else if d.is_err() { "no DXC" } else { "no wave64" }),
    }
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 8,
        Height: 8,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R24G8_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    };
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 1, ResourceMinLODClamp: 0.0 } },
    };
    // the runner's SRV of texture 0 is at heap index 0
    let t = srv_tsharp_from_desc(0, &rd, Some(&view)).unwrap();
    let mut code = encode("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("DMASK", 0x2), ("DIM", 1), ("UNORM", 1)], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&t);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = (l % 8) as u32;
        r[1] = (l / 8) as u32;
    }
    let stencil: Vec<u8> = (0..64).map(|k| 0x40 + k as u8).collect();
    let tex = [TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_X24_TYPELESS_G8_UINT, width: 8, height: 8, depth: 1, texel_bytes: 1, data: stencil, uav: false }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    let bad: Vec<String> = (0..64).filter(|&l| r.vgpr[l][10] != 0x40 + l as u32).map(|l| format!("lane {l}: {:#x}", r.vgpr[l][10])).collect();
    assert!(bad.is_empty(), "image_load of a stencil view (want 0x40 + lane):\n{}", bad.join("\n"));
}

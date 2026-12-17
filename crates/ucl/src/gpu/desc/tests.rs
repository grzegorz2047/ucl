#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn cbv_is_float4_rows() {
    let v = buffer(&cbv_words(0x4_4E10_DC00, 0x600));
    assert_eq!((v.address, v.stride, v.num_records, v.format), (0x4_4E10_DC00, 16, 0x60, 77));
    // an idxen load of row n reads base + 16 n; the scalar-load limit stays the view's size
    assert_eq!(v.num_records * v.stride, 0x600);
    // a size that is not a whole number of rows still covers its last bytes
    assert_eq!(buffer(&cbv_words(0x1000, 0x608)).num_records, 0x61);
}

/// T# of a 2D BGRA-swizzled RGBA8 texture, 256×128, 8 mips, view of mips 1..3.
fn tsharp() -> [u32; 8] {
    let (w, h) = (256u32 - 1, 128u32 - 1);
    [
        0x1234_5600 >> 8,
        0x12 | (3 << 8) | (56 << 20) | (w & 3) << 30,
        (w >> 2) | h << 14,
        6 | 5 << 3 | 4 << 6 | 7 << 9 | 1 << 12 | 3 << 16 | 9 << 28, // z y x w, levels 1..3, 2D
        0,
        7 << 4,
        0,
        0,
    ]
}

#[test]
fn decodes_tsharp() {
    let t = image(&tsharp()).unwrap();
    assert_eq!(t.address, 0x1200_1234_5600); // BASE_ADDRESS (incl. hi byte) counts 256-byte units
    assert_eq!((t.format, t.width, t.height, t.ty), (56, 256, 128, ImageType::D2));
    assert_eq!((t.base_level, t.last_level, t.max_mip, t.dst_sel), (1, 3, 7, [6, 5, 4, 7]));
    assert!((t.min_lod - 3.0 / 256.0).abs() < 1e-6);
    let (res, srv) = image_d3d12(&t).unwrap();
    assert_eq!((res.Width, res.Height, res.MipLevels, res.Format), (256, 128, 8, DXGI_FORMAT_R8G8B8A8_UNORM));
    assert_eq!(srv.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2D);
    assert_eq!(unsafe { (srv.Anonymous.Texture2D.MostDetailedMip, srv.Anonymous.Texture2D.MipLevels) }, (1, 3));
    // r ← z (channel 2), g ← y, b ← x, a ← w
    assert_eq!(srv.Shader4ComponentMapping, 2 | 1 << 3 | 0 << 6 | 3 << 9 | 1 << 12);
    assert!(image(&[0; 8]).is_none());
}

#[test]
fn packed_formats_reorder_channels() {
    // 5_6_5: x lives in the blue bits of DXGI B5G6R5; identity DST_SEL → r ← B channel
    assert_eq!(dxgi_format(133), Some((DXGI_FORMAT_B5G6R5_UNORM, [2, 1, 0, 3])));
    assert_eq!(component_mapping([4, 5, 6, 1], [2, 1, 0, 3]), 2 | 1 << 3 | 0 << 6 | 5 << 9 | 1 << 12);
    assert_eq!(dxgi_format(181).map(|x| x.0), Some(DXGI_FORMAT_BC7_UNORM));
    assert!(dxgi_format(44).is_none()); // 2_10_10_10: no DXGI equivalent
    // 1_5_5_5 is B5G5R5A1 (and the format UCL writes into its views' T#s); 5_5_5_1 has none
    assert_eq!(dxgi_format(134), Some((DXGI_FORMAT_B5G5R5A1_UNORM, [2, 1, 0, 3])));
    assert!(dxgi_format(135).is_none());
    assert_eq!(gfx10_format(DXGI_FORMAT_B5G5R5A1_UNORM), Some(134));
}

#[test]
fn non_array_resources_ignore_tsharp_depth() {
    let mut t = image(&tsharp()).unwrap();
    t.depth = 19;
    for (ty, depth, want) in [
        (ImageType::D1, 19, 1),
        (ImageType::D2, 19, 1),
        (ImageType::D2Msaa, 19, 1),
        (ImageType::D1Array, 19, 19),
        (ImageType::D2Array, 19, 19),
        (ImageType::D2MsaaArray, 19, 19),
        (ImageType::Cube, 18, 18),
        (ImageType::D3, 19, 19),
    ] {
        t.ty = ty;
        t.depth = depth;
        assert_eq!(image_d3d12(&t).unwrap().0.DepthOrArraySize, want, "{ty:?}");
    }
}

#[test]
fn cube_views_require_a_nonempty_whole_number_of_faces() {
    let mut t = image(&tsharp()).unwrap();
    t.ty = ImageType::Cube;
    t.depth = 12;
    for (base, valid, cubes) in [(0, true, 2), (6, true, 1), (12, false, 0), (13, false, 0), (1, false, 0)] {
        t.base_array = base;
        assert_eq!(valid_cube_view(&t), valid, "base {base}");
        let d = image_d3d12(&t);
        assert_eq!(d.is_some(), valid, "base {base}");
        if let Some((_, srv)) = d {
            assert_eq!(unsafe { srv.Anonymous.TextureCubeArray.NumCubes }, cubes);
        }
    }
    t.depth = 5;
    t.base_array = 0;
    assert!(!valid_cube_view(&t));
    assert!(image_d3d12(&t).is_none());
}

#[test]
fn image_mips_and_array_views_stay_within_resource_dimensions() {
    let mut t = image(&tsharp()).unwrap();
    t.width = 8;
    t.height = 4;
    t.base_level = 0;
    t.last_level = 3;
    t.max_mip = 3;
    assert!(valid_image_shape(&t));
    assert_eq!(image_d3d12(&t).unwrap().0.MipLevels, 4);
    let changes: [fn(&mut Image); 6] = [
        |x: &mut Image| x.width = 0,
        |x: &mut Image| x.height = 0,
        |x: &mut Image| x.max_mip = 32,
        |x: &mut Image| x.max_mip = 4,
        |x: &mut Image| x.last_level = 4,
        |x: &mut Image| x.base_level = 4,
    ];
    for change in changes {
        let mut bad = t;
        change(&mut bad);
        assert!(!valid_image_shape(&bad));
        assert!(image_d3d12(&bad).is_none());
    }
    t.ty = ImageType::D2Array;
    t.depth = 3;
    t.base_array = 2;
    assert!(valid_image_shape(&t));
    t.base_array = 3;
    assert!(!valid_image_shape(&t));
    t.base_array = 0;
    t.depth = 0;
    assert!(!valid_image_shape(&t));
}

#[test]
fn resource_depth_is_rejected_instead_of_silently_clamped() {
    let mut t = image(&tsharp()).unwrap();
    t.depth = u16::MAX as u32 + 1;
    for ty in [ImageType::D1Array, ImageType::D2Array, ImageType::D2MsaaArray, ImageType::Cube, ImageType::D3] {
        t.ty = ty;
        assert!(!valid_image_shape(&t), "{ty:?}");
        assert!(image_d3d12(&t).is_none(), "{ty:?}");
    }
    for ty in [ImageType::D1, ImageType::D2, ImageType::D2Msaa] {
        t.ty = ty;
        assert!(valid_image_shape(&t), "{ty:?}");
        assert_eq!(image_d3d12(&t).unwrap().0.DepthOrArraySize, 1, "{ty:?}");
    }
}

#[test]
fn resource_dimensions_respect_d3d12_texture_limits() {
    let mut t = image(&tsharp()).unwrap();
    t.base_level = 0;
    t.last_level = 0;
    t.max_mip = 0;

    t.ty = ImageType::D1;
    t.width = D3D12_REQ_TEXTURE1D_U_DIMENSION;
    assert!(image_d3d12(&t).is_some());
    t.width += 1;
    assert!(image_d3d12(&t).is_none());

    t.ty = ImageType::D2;
    for axis in 0..2 {
        t.width = 1;
        t.height = 1;
        if axis == 0 {
            t.width = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        } else {
            t.height = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        }
        assert!(image_d3d12(&t).is_some(), "2D axis {axis} at the limit");
        if axis == 0 {
            t.width += 1;
        } else {
            t.height += 1;
        }
        assert!(image_d3d12(&t).is_none(), "2D axis {axis} over the limit");
    }

    for ty in [ImageType::D1Array, ImageType::D2Array, ImageType::D2MsaaArray] {
        t.width = 1;
        t.height = 1;
        t.ty = ty;
        t.depth = D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION;
        assert!(image_d3d12(&t).is_some(), "{ty:?} at the array limit");
        t.depth += 1;
        assert!(image_d3d12(&t).is_none(), "{ty:?} over the array limit");
    }

    t.ty = ImageType::Cube;
    t.base_array = 0;
    t.depth = 2046; // largest whole number of faces within the 2048-slice limit
    assert!(image_d3d12(&t).is_some());
    t.depth = 2052;
    assert!(image_d3d12(&t).is_none());

    t.ty = ImageType::D3;
    t.depth = 1;
    for axis in 0..3 {
        t.width = 1;
        t.height = 1;
        t.depth = 1;
        match axis {
            0 => t.width = D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION,
            1 => t.height = D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION,
            _ => t.depth = D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION,
        }
        assert!(image_d3d12(&t).is_some(), "3D axis {axis} at the limit");
        match axis {
            0 => t.width += 1,
            1 => t.height += 1,
            _ => t.depth += 1,
        }
        assert!(image_d3d12(&t).is_none(), "3D axis {axis} over the limit");
    }
}

#[test]
fn decodes_ssharp() {
    // clamp/wrap/border, aniso 8, compare LESS, bias -1.5, mag/min linear, mip linear, lod 0..13
    let w = [2 | 0 << 3 | 6 << 6 | 3 << 9 | 1 << 12, 0 | (13 * 256) << 12, (((-384i32) as u32) & 0x3FFF) | 1 << 20 | 1 << 22 | 2 << 26, 2 << 30];
    let s = sampler_d3d12(&w, false);
    assert_eq!((s.AddressU, s.AddressV, s.AddressW), (D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_TEXTURE_ADDRESS_MODE_BORDER));
    assert_eq!(s.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
    assert_eq!((s.MipLODBias, s.MinLOD, s.MaxLOD, s.BorderColor), (-1.5, 0.0, 13.0, [1.0; 4]));
    assert_eq!(s.ComparisonFunc, D3D12_COMPARISON_FUNC_LESS);
    assert_eq!(sampler_d3d12(&w, true).Filter, D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR);
    // aniso bilinear (3) min / mag with a ratio above 1: anisotropic
    let mut a = w;
    a[2] = 3 << 20 | 3 << 22 | 2 << 26;
    assert_eq!(sampler_d3d12(&a, false).Filter, D3D12_FILTER_ANISOTROPIC);
    // aniso point (2) min / mag is a nearest filter with anisotropy on: point, not
    // anisotropic (linear) – with the ratio set or not, and with a linear mip filter
    let mut p = a;
    p[2] = 2 << 20 | 2 << 22;
    assert_eq!(sampler_d3d12(&p, false).Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
    p[0] &= !(7 << 9);
    assert_eq!(sampler_d3d12(&p, false).Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
    p[2] |= 2 << 26;
    assert_eq!(sampler_d3d12(&p, false).Filter, D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR);
}

#[test]
fn rdna2_sampler_words_round_trips_through_sampler_d3d12() {
    let cases = [
        (
            "linear clamp/wrap/border with bias and comparison",
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                MipLODBias: -1.5,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                BorderColor: [1.0, 1.0, 1.0, 1.0],
                MinLOD: 0.25,
                MaxLOD: 13.5,
            },
            false,
            77u32,
        ),
        (
            "anisotropic mirror/mirror_once opaque black border",
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_ANISOTROPIC,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MipLODBias: 2.25,
                MaxAnisotropy: 8,
                ComparisonFunc: D3D12_COMPARISON_FUNC_GREATER,
                BorderColor: [0.0, 0.0, 0.0, 1.0],
                MinLOD: 0.0,
                MaxLOD: 15.0,
            },
            false,
            513u32,
        ),
        (
            "comparison point/linear min-mag with point mip",
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_BORDER,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D12_COMPARISON_FUNC_GREATER_EQUAL,
                BorderColor: [0.0, 0.0, 0.0, 0.0],
                MinLOD: 1.0,
                MaxLOD: 6.0,
            },
            true,
            1023u32,
        ),
        (
            "minimum reduction linear filter",
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MipLODBias: -0.5,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                BorderColor: [0.0; 4],
                MinLOD: 0.0,
                MaxLOD: 10.0,
            },
            false,
            12u32,
        ),
        (
            "maximum reduction anisotropic filter",
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MAXIMUM_ANISOTROPIC,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 16,
                ComparisonFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                BorderColor: [1.0; 4],
                MinLOD: 0.0,
                MaxLOD: 12.0,
            },
            false,
            0x405u32, // must mask to 0x3FF -> 5
        ),
    ];
    for (label, d, comparison, idx) in cases {
        let w = rdna2_sampler_words(&d, idx);
        assert_eq!(w[3] & 0xFFF, idx & 0x3FF, "{label}: heap index masked to 10 bits");
        let rt = sampler_d3d12(&w, comparison);
        assert_eq!(rt.Filter, d.Filter, "{label}: Filter");
        assert_eq!((rt.AddressU, rt.AddressV, rt.AddressW), (d.AddressU, d.AddressV, d.AddressW), "{label}: Address");
        assert_eq!(rt.MaxAnisotropy, d.MaxAnisotropy, "{label}: MaxAnisotropy");
        assert_eq!(rt.ComparisonFunc, d.ComparisonFunc, "{label}: ComparisonFunc");
        assert_eq!(rt.BorderColor, d.BorderColor, "{label}: BorderColor");
        assert!((rt.MipLODBias - d.MipLODBias).abs() < 1e-4, "{label}: MipLODBias {} vs {}", rt.MipLODBias, d.MipLODBias);
        assert!((rt.MinLOD - d.MinLOD).abs() < 1e-4, "{label}: MinLOD {} vs {}", rt.MinLOD, d.MinLOD);
        assert!((rt.MaxLOD - d.MaxLOD).abs() < 1e-4, "{label}: MaxLOD {} vs {}", rt.MaxLOD, d.MaxLOD);
    }
    // f32::MAX MaxLOD must clamp cleanly to u4.8 max (0xFFF) without overflowing to 0.
    let huge = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC(0), // invalid -> NEVER (1)
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    let w = rdna2_sampler_words(&huge, 9);
    assert_eq!((w[1] >> 12) & 0xFFF, 0xFFF);
    let rt = sampler_d3d12(&w, false);
    assert_eq!(rt.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
    assert!((rt.MaxLOD - (4095.0 / 256.0)).abs() < 1e-4);
}

#[test]
fn decodes_vsharp() {
    let b = buffer(&[0x1000, 0x12 | 16 << 16, 64, 4 | 5 << 3 | 6 << 6 | 7 << 9 | 77 << 12]);
    assert_eq!((b.address, b.stride, b.num_records, b.format, b.dst_sel), (0x12_0000_1000, 16, 64, 77, [4, 5, 6, 7]));
}

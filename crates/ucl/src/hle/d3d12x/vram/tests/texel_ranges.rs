use super::*;

#[test]
fn mip_texels_and_range_for_2d_array_3d_and_1d() {
    assert_eq!(mip_texels(64, 32, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 0), 64 * 32);
    assert_eq!(mip_texels(64, 32, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 1), 32 * 16);
    assert_eq!(mip_texels(64, 32, 6, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 2), 16 * 8 * 6);
    assert_eq!(mip_texels(64, 32, 8, D3D12_RESOURCE_DIMENSION_TEXTURE3D.0, 2), 16 * 8 * 2);
    assert_eq!(mip_texels(64, 1, 4, D3D12_RESOURCE_DIMENSION_TEXTURE1D.0, 3), 8 * 4);
    assert_eq!(range_texels(4, 4, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 0..3), 16 + 4 + 1);
}

#[test]
fn srv_mip_range_respects_most_detailed_mip_levels_and_min_lod_clamp() {
    assert_eq!(srv_mip_range(5, None), 0..5);
    let srv_2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 1,
                MipLevels: 3,
                PlaneSlice: 0,
                ResourceMinLODClamp: 2.75,
            },
        },
        ..Default::default()
    };
    assert_eq!(srv_mip_range(6, Some(&srv_2d)), 2..4);

    let srv_all = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 2,
                MipLevels: u32::MAX,
                FirstArraySlice: 0,
                ArraySize: 2,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
        ..Default::default()
    };
    assert_eq!(srv_mip_range(5, Some(&srv_all)), 2..5);
}

#[test]
fn texel_meta_unions_overlapping_srv_ranges_without_double_counting() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 8,
        Height: 8,
        DepthOrArraySize: 1,
        MipLevels: 4,
        ..Default::default()
    };
    let mut tm = TexelMeta::from_desc(&desc, false);
    assert_eq!(tm.total_texels, 64 + 16 + 4 + 1);
    assert_eq!(tm.resident_texels, 0);

    let srv_low = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 2, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
        ..Default::default()
    };
    assert_eq!(tm.record_srv(Some(&srv_low)), (true, 16 + 4));

    let srv_all = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
        },
        ..Default::default()
    };
    assert_eq!(tm.record_srv(Some(&srv_all)), (false, 64 + 1));
    assert_eq!(tm.record_srv(Some(&srv_all)), (false, 0));
    assert_eq!(tm.srv_sampled_texels, tm.total_texels);
}

#[test]
fn texel_meta_unions_array_slices_without_counting_the_whole_mip() {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 64,
        Height: 64,
        DepthOrArraySize: 6,
        MipLevels: 1,
        ..Default::default()
    };
    let mut tm = TexelMeta::from_desc(&desc, false);
    let view = |first| D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                FirstArraySlice: first,
                ArraySize: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
        ..Default::default()
    };
    assert_eq!(tm.record_srv(Some(&view(0))), (true, 4096));
    assert_eq!(tm.record_srv(Some(&view(0))), (false, 0));
    assert_eq!(tm.record_srv(Some(&view(1))), (false, 4096));
    assert_eq!(tm.srv_sampled_texels, 8192);
    assert_eq!(tm.total_texels, 6 * 4096);

    let ms = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 4, ArraySize: 1 },
        },
        ..Default::default()
    };
    assert_eq!(tm.record_srv(Some(&ms)), (false, 4096));
    assert_eq!(tm.srv_sampled_texels, 3 * 4096);
}

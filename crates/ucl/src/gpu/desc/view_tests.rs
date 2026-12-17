#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn view_descriptors_decode_back() {
    assert_eq!(gfx10_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(71));
    assert_eq!(gfx10_format(DXGI_FORMAT_R32_FLOAT), Some(22));
    assert_eq!(gfx10_format(DXGI_FORMAT_R16G16_TYPELESS), None);
    let t = ucl_image_for_view(14, 71, ImageType::D2, 1920, 1080, 1, 3);
    let i = image(&t).unwrap();
    assert_eq!((i.format, i.width, i.height, i.depth, i.ty, i.last_level, i.max_mip), (71, 1920, 1080, 1, ImageType::D2, 2, 2));
    assert_eq!(i.dst_sel, [4, 5, 6, 7]);
    assert_eq!(t[0], 14);
    let v = buffer(&buffer_words(0x5_1234_5670, 16, 100, 77));
    assert_eq!((v.address, v.stride, v.num_records, v.format, v.dst_sel), (0x5_1234_5670, 16, 100, 77, [4, 5, 6, 7]));
    assert_eq!((format_bytes(22), format_bytes(29), format_bytes(71), format_bytes(77)), (4, 4, 8, 16));
    let b = bvh_words(0x12_3456_789A_00, true);
    assert_eq!(b, [0x3456_789A, 0x8000_0012 | (BVH_BOX_GROW_VALUE << 23), u32::MAX, 1 << 24]);
    assert_eq!((b[1] >> 23) & 0xFF, BVH_BOX_GROW_VALUE);
    assert!(b[3] >> 28 < 8, "BVH descriptor must not look like a T# image to CopyDescriptors");
    assert_eq!(bvh_words(0x12_3456_789A_00, false)[1], 0x12 | (BVH_BOX_GROW_VALUE << 23));
}

#[test]
fn uav_view_flag_preserves_all_decoded_tsharp_fields() {
    let srv = ucl_image_for_view(14, 71, ImageType::D2, 1920, 1080, 1, 3);
    let uav = ucl_image_for_uav_view(14, 71, ImageType::D2, 1920, 1080, 1, 3);
    assert_eq!(srv[1] & TSHARP_HAS_UAV_BIT, 0, "SRV-only T# must leave TSHARP_HAS_UAV_BIT clear");
    assert_eq!(uav[1] & TSHARP_HAS_UAV_BIT, TSHARP_HAS_UAV_BIT, "UAV T# must set TSHARP_HAS_UAV_BIT");
    assert_eq!(uav[1] & !TSHARP_HAS_UAV_BIT, srv[1]);
    assert_eq!(image(&uav), image(&srv), "TSHARP_HAS_UAV_BIT must not collide with any decoded T# field");
}

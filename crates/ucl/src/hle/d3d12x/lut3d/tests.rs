#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// Texels of the formats a lookup table has, as the floats a shader would read.
#[test]
fn lut_texels_decode_to_floats() {
    assert_eq!(texel_floats(DXGI_FORMAT_R8G8B8A8_UNORM, &[0, 255, 51, 255]), Some([0.0, 1.0, 0.2, 1.0]));
    assert_eq!(texel_floats(DXGI_FORMAT_B8G8R8A8_UNORM, &[0, 255, 51, 255]), Some([0.2, 1.0, 0.0, 1.0]));
    // R10G10B10A2: r 1023 in the low bits, g 0, b 0, a 3
    assert_eq!(texel_floats(DXGI_FORMAT_R10G10B10A2_UNORM, &(0x3FFu32 | 3 << 30).to_le_bytes()), Some([1.0, 0.0, 0.0, 1.0]));
    // R11G11B10: 1.0 = exponent 15, no mantissa, in each of r (bits 0-10) and b (22-31)
    let one11 = 15u32 << 6;
    let one10 = 15u32 << 5;
    assert_eq!(texel_floats(DXGI_FORMAT_R11G11B10_FLOAT, &(one11 | one10 << 22).to_le_bytes()), Some([1.0, 0.0, 1.0, 1.0]));
    // half floats 1.0, 0.5, 0, -2
    let hs: Vec<u8> = [0x3C00u16, 0x3800, 0, 0xC000].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(texel_floats(DXGI_FORMAT_R16G16B16A16_FLOAT, &hs), Some([1.0, 0.5, 0.0, -2.0]));
    let fs: Vec<u8> = [0.25f32, 1.0, 0.0, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(texel_floats(DXGI_FORMAT_R32G32B32A32_FLOAT, &fs), Some([0.25, 1.0, 0.0, 1.0]));
    // R9G9B9E5: mantissa 256 with exponent 16: 256 * 2^(16 - 24) = 1.0 for r
    assert_eq!(texel_floats(DXGI_FORMAT_R9G9B9E5_SHAREDEXP, &(256u32 | 16 << 27).to_le_bytes()), Some([1.0, 0.0, 0.0, 1.0]));
    assert_eq!(texel_floats(DXGI_FORMAT_BC1_UNORM, &[0; 16]), None);
    assert_eq!(texel_floats(DXGI_FORMAT_R16G16B16A16_FLOAT, &[0; 4]), None, "too few bytes");
}

/// The corners and centre of a volume, where a texel lies in a footprint, and the channels'
/// ranges; which states a copy needs a transition from.
#[test]
fn lut_probes_and_ranges() {
    let p = probe_points(32, 16, 8);
    assert_eq!(p[0], (0, 0, 0));
    assert_eq!(p[7], (31, 15, 7));
    assert_eq!(p[6], (0, 15, 7));
    assert_eq!(p[8], (16, 8, 4));
    assert_eq!(probe_points(1, 1, 1), [(0, 0, 0); 9]);
    // 32 wide RGBA16F: 256-byte rows, 16 rows a slice
    assert_eq!(texel_offset(3, 2, 1, 16, 256, 8), (16 + 2) * 256 + 24);
    let (lo, hi) = channel_range([[0.0, 1.0, 1.0, 1.0], [0.5, 0.25, 1.0, 1.0]].into_iter());
    assert_eq!((lo, hi), ([0.0, 0.25, 1.0, 1.0], [0.5, 1.0, 1.0, 1.0]));
    assert!(!needs_transition(D3D12_RESOURCE_STATE_COMMON));
    assert!(!needs_transition(D3D12_RESOURCE_STATE_GENERIC_READ));
    assert!(needs_transition(D3D12_RESOURCE_STATES(0xC0)));
    assert!(needs_transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    // a 2 x 1 picture: a row padded to 8 bytes, bottom row first
    let b = bmp(2, 1, &[[1, 2, 3], [4, 5, 6]]);
    assert_eq!(b.len(), 54 + 8);
    assert_eq!(&b[54..], &[3, 2, 1, 6, 5, 4, 0, 0]);
}

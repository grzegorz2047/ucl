#![cfg(feature = "t-core-host")]
use super::*;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[test]
fn lut_helpers_match_scalar_reference_exhaustively() {
    let spread4 = |v: u8| (0..4).fold(0u8, |acc, k| acc | ((v >> k) & 1) << (2 * k));
    let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | ((v >> (2 * k)) & 1) << k);
    let z4 = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    for a in 0..=255u8 {
        let (even, odd) = (z4(half(a)), z4(half(a >> 1)));
        assert_eq!(nibbles(a, false), [even, odd]);
        assert_eq!(nibbles(a, true), [odd, even]);
        for b in 0..=255u8 {
            assert_eq!(interleave(a, b), spread4(a) | (spread4(b) << 1));
            let wide_ref = (0..8).fold(0u16, |acc, k| {
                acc | (u16::from((a >> k) & 1) << (2 * k)) | (u16::from((b >> k) & 1) << (2 * k + 1))
            });
            assert_eq!(wide_interleave(a, b), wide_ref);
        }
    }

    // Precomputed Widths masks and active lengths for BC1/BC3/BC4/BC5.
    for (w, ep_bits, ix3, ix2) in [
        (&BC1, [5u8, 6, 5, 5, 6, 5, 0, 0], 0usize, 16usize),
        (&BC3, [5, 6, 5, 5, 6, 5, 8, 8], 16, 16),
        (&BC4, [8, 8, 0, 0, 0, 0, 0, 0], 16, 0),
        (&BC5, [8, 8, 8, 8, 0, 0, 0, 0], 32, 0),
    ] {
        let want_ep_len = ep_bits.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        assert_eq!(w.ep_len, want_ep_len);
        assert_eq!(w.ix_len, ix3 + ix2);
        for (k, &bits) in ep_bits.iter().enumerate() {
            assert_eq!(w.ep_mask[k], ((1u16 << bits) - 1) as u8);
        }
        for (k, &mask) in w.ix_mask.iter().enumerate() {
            let bits = if k < ix3 { 3 } else if k < ix3 + ix2 { 2 } else { 0 };
            assert_eq!(mask, (1u8 << bits) - 1);
        }
    }

    // BC7 and BC6H u16 anchor bitmasks match slice/branch anchor predicates.
    for part in 0..64usize {
        for subsets in [1usize, 2, 3] {
            let anchors: &[u8] = match subsets {
                2 => &[0, ANCHOR2[part]],
                3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
                _ => &[0],
            };
            let mask: u16 = match subsets {
                2 => 1 | (1 << ANCHOR2[part]),
                3 => 1 | (1 << ANCHOR3A[part]) | (1 << ANCHOR3B[part]),
                _ => 1,
            };
            for p in 0..16usize {
                assert_eq!(((mask >> p) & 1) != 0, anchors.contains(&(p as u8)));
            }
        }
        if part < 32 {
            for two in [false, true] {
                let anchor = if two { ANCHOR2[part] } else { 0 };
                let mask: u16 = if two { 1 | (1 << ANCHOR2[part]) } else { 1 };
                for p in 0..16usize {
                    assert_eq!(((mask >> p) & 1) != 0, p == 0 || p == usize::from(anchor));
                }
            }
        }
    }

    // Bits::put matches u128 reference across n = 0, small widths, 64, and overflow past 128.
    let mut got = Bits::default();
    let mut ref_v = 0u128;
    let mut ref_at = 0u32;
    for (val, n) in [(0xFFFFu64, 0u32), (0x55, 5), (0xDEAD_BEEF_CAFE_BABE, 64), (0x3FF, 10), (0xFFFF, 60)] {
        got.put(val, n);
        if n > 0 && ref_at < 128 {
            ref_v |= (u128::from(val) & ((1u128 << n) - 1)) << ref_at;
        }
        ref_at += n;
        assert_eq!((got.v, got.at), (ref_v, ref_at));
    }
}

#[test]
fn all_bc_fixtures_and_packers_match_baseline() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/bcpack");
    let tables = Tables::builtin();
    let cases: [(&str, u8, usize, u64); 12] = [
        ("bc1-2-0", 1, 2 * 8, 0x00241ed045f935b7),
        ("bc1-16-1", 1, 16 * 8, 0xaa27d5c23c617a11),
        ("bc1-16-9", 1, 16 * 8, 0x5af81e16cde0f88b),
        ("bc1-700-2", 1, 700 * 8, 0x6c1294776a5e0f7f),
        ("bc1-8192-3", 1, 8192 * 8, 0xa0d8a27ea25cb660),
        ("bc3-16-1", 3, 16 * 8, 0xc9b128a6e1beda7b),
        ("bc4-16-1", 4, 16 * 8, 0x80173d43d3e12784),
        ("bc5-16-1", 5, 16 * 8, 0x4338d58b289e83fc),
        ("bc6-16-1", 6, 16 * 8, 0x4312c31241f68f5f),
        ("bc7-2-0", 7, 2 * 8, 0xb3e3f4cd147b0999),
        ("bc7-16-1", 7, 16 * 8, 0x013a7ec1ceec8b71),
        ("bc7-8192-3", 7, 8192 * 8, 0x0b54870998ec2325),
    ];
    let mut scratch = Vec::new();
    for (stem, mode, out_len, want_hash) in cases {
        let src = std::fs::read(dir.join(format!("{stem}.bin"))).unwrap();
        let mut dst = vec![0u8; out_len];
        decode_with_scratch(mode, &src, &mut dst, tables, &mut scratch).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(fnv1a(&dst), want_hash, "{stem} output diverged from baseline");
    }
    let bad_src = std::fs::read(dir.join("bc7-700-2.bin")).unwrap();
    let mut bad_dst = vec![0u8; 700 * 8];
    assert_eq!(decode_with_scratch(7, &bad_src, &mut bad_dst, tables, &mut scratch), Err(Error("unused BC7 control code")));

    // Verify fixed-size bc1_color/bc4_alpha and every BC6H mode 1..=14 / BC7 mode 0..=7.
    let ep6 = [19u8, 45, 7, 29, 12, 31];
    let ix16: [u8; 16] = std::array::from_fn(|p| ((p * 5 + 3) & 7) as u8);
    let (mut got1, mut got4) = ([0u8; 8], [0u8; 8]);
    bc1_color(&ep6, &ix16, &mut got1);
    let c0 = u16::from(ep6[0]) << 11 | u16::from(ep6[1]) << 5 | u16::from(ep6[2]);
    let c1 = u16::from(ep6[3]) << 11 | u16::from(ep6[4]) << 5 | u16::from(ep6[5]);
    let ref_bits1 = (0..16).fold(0u32, |acc, p| acc | (BC1_CODE[usize::from(ix16[p] & 3)] << (2 * p)));
    assert_eq!(&got1[..2], &c0.to_le_bytes());
    assert_eq!(&got1[2..4], &c1.to_le_bytes());
    assert_eq!(&got1[4..8], &ref_bits1.to_le_bytes());
    bc4_alpha(0x2A, 0xD5, &ix16, &mut got4);
    let ref_v4 = u64::from(0x2Au8 ^ 0x80)
        | (u64::from(0xD5u8 ^ 0x80) << 8)
        | (0..16).fold(0u64, |acc, p| acc | (BC4_CODE[usize::from(ix16[p] & 7)] << (16 + 3 * p)));
    assert_eq!(got4, ref_v4.to_le_bytes());

    // Exercise all 14 BC6H modes (1..=14) and all 8 BC7 modes (0..=7) end-to-end.
    let bc6_recs: Vec<[u8; 32]> = (1u8..=14)
        .map(|m| {
            let mut r = [0u8; 32];
            for (k, slot) in r.iter_mut().enumerate().take(30) {
                *slot = (m.wrapping_mul(17).wrapping_add((k as u8).wrapping_mul(11))) & 0x7F;
            }
            r[30] = m - 1;
            r[31] = (m * 3) & 31;
            r
        })
        .collect();
    let mut bc6_out = [[0u8; 16]; 14];
    bc6(bc6_recs.iter().map(|r| &r[..]), bc6_out.iter_mut().map(|b| &mut b[..]), tables.bc6).unwrap();
    assert!(bc6_out.iter().all(|b| b.iter().any(|&x| x != 0)));

    let mut bc7_recs = Vec::new();
    for mode in 0u16..8 {
        let idx = tables.ctrl7.iter().position(|&c| c != 0 && (c & 7) == mode).unwrap();
        let mut r = [0u8; 32];
        for (k, slot) in r.iter_mut().enumerate().take(30) {
            *slot = ((mode as u8 + 1).wrapping_mul(13).wrapping_add((k as u8).wrapping_mul(7))) & 0x3F;
        }
        r[30] = (idx & 31) as u8;
        r[31] = ((idx >> 5) & 15) as u8;
        bc7_recs.push(r);
    }
    let mut bc7_out = [[0u8; 16]; 8];
    bc7(bc7_recs.iter().map(|r| &r[..]), bc7_out.iter_mut().map(|b| &mut b[..]), tables).unwrap();
    for (mode, block) in bc7_out.iter().enumerate() {
        assert_eq!(block[0].trailing_zeros() as usize, mode, "BC7 mode {mode} header bit");
    }
}

#[test]
fn streaming_decode_caps_scratch_at_8kib_and_matches_full_records_bit_for_bit() {
    let tables = Tables::builtin();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/bcpack");
    let max_scratch = STREAM_BLOCKS * 32;
    assert_eq!(max_scratch, 8192);

    let mut scratch = Vec::new();
    // 1) BC1: 8192 blocks = 32 streaming chunks (exercises HISTORY=256 wrap-around).
    let bc1_src = std::fs::read(dir.join("bc1-8192-3.bin")).unwrap();
    let mut bc1_stream = vec![0u8; 8192 * 8];
    decode_with_scratch(1, &bc1_src, &mut bc1_stream, tables, &mut scratch).unwrap();
    assert!(scratch.capacity() > 0 && scratch.capacity() <= max_scratch);
    let (bc1_recs, bc1_lanes, bc1_per) = records(1, &bc1_src, 8192).unwrap();
    let mut bc1_ref = vec![0u8; 8192 * 8];
    plain(
        bc1_recs.chunks_exact(bc1_lanes * bc1_per),
        bc1_ref.chunks_exact_mut(8),
        tables.bc1,
        &BC1,
        |s| bc1_residual(tables, s),
        bc1_pack,
    )
    .unwrap();
    assert_eq!(bc1_stream, bc1_ref);

    // 2) BC7: 4096 blocks = 16 streaming chunks (32-byte records = exact 8 KiB scratch cap).
    let bc7_src = std::fs::read(dir.join("bc7-8192-3.bin")).unwrap();
    let mut bc7_stream = vec![0u8; 8192 * 8];
    decode_with_scratch(7, &bc7_src, &mut bc7_stream, tables, &mut scratch).unwrap();
    assert!(scratch.capacity() > 0 && scratch.capacity() <= max_scratch);
    let cap_ptr = scratch.as_ptr();
    let cap_len = scratch.capacity();

    let (bc7_recs, bc7_lanes, bc7_per) = records(7, &bc7_src, 4096).unwrap();
    let mut bc7_ref = vec![0u8; 8192 * 8];
    bc7(bc7_recs.chunks_exact(bc7_lanes * bc7_per), bc7_ref.chunks_exact_mut(16), tables).unwrap();
    assert_eq!(bc7_stream, bc7_ref);

    // Re-decoding reuses the exact 8 KiB allocation with zero reallocation.
    bc7_stream.fill(0);
    decode_with_scratch(7, &bc7_src, &mut bc7_stream, tables, &mut scratch).unwrap();
    assert_eq!(bc7_stream, bc7_ref);
    assert_eq!(scratch.as_ptr(), cap_ptr);
    assert_eq!(scratch.capacity(), cap_len);
}

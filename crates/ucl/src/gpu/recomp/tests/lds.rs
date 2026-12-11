use super::*;

/// A DS read whose destination overlaps its address register reads the address first
/// (retail GS code: `ds_read2_b32 v[0:1], v0 offset1:1`).
#[test]
fn gpu_ds_read_destination_overlaps_address() {
    if !gpu_ready() {
        return;
    }
    let mut code = Vec::new();
    code.extend(encode("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 2), ("DATA1", 3), ("OFFSET0", 0), ("OFFSET1", 1)], None).unwrap());
    code.extend(encode("DS_READ2_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 1), ("OFFSET0", 0), ("OFFSET1", 1)], None).unwrap());
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = 8 * l as u32; // address
        r[2] = 1000 + l as u32;
        r[3] = 2000 + l as u32;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        assert_eq!((r.vgpr[l][1], r.vgpr[l][2]), (1000 + l as u32, 2000 + l as u32), "lane {l}");
    }
}

/// `DS_WRITE_ADDTID_B32` / `DS_READ_ADDTID_B32` compute `M0[15:0] + offset16 + 4 * lane_id`
/// without touching unused `ADDR`/`DATA1` VGPR fields, and reject `GDS=1`.
#[test]
fn ds_addtid_translates_with_m0_offset_and_lane_id() {
    let mut code = Vec::new();
    code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(0xDEAD_0100)).unwrap());
    // Populate unused ADDR/DATA1 (and DATA0 on read) with nonzero indices to verify they are ignored.
    code.extend(encode("DS_WRITE_ADDTID_B32", "ENC_DS", &[("ADDR", 9), ("DATA0", 2), ("DATA1", 11), ("OFFSET0", 0x40), ("OFFSET1", 0x01)], None).unwrap());
    code.extend(encode("DS_READ_ADDTID_B32", "ENC_DS", &[("ADDR", 10), ("DATA0", 12), ("DATA1", 13), ("VDST", 3), ("OFFSET0", 0x40), ("OFFSET1", 0x01)], None).unwrap());
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.unsupported.is_empty(), "{:?}\n{}", t.unsupported, t.hlsl);
    assert!(t.hlsl.contains("groupshared uint ucl_lds"), "{}", t.hlsl);
    assert!(t.hlsl.contains("((m0 & 0xFFFFu) + 320u + 4u * lane_id)"), "{}", t.hlsl);
    for unused in ["uint v9 =", "uint v10 =", "uint v11 =", "uint v12 =", "uint v13 ="] {
        assert!(!t.hlsl.contains(unused), "unexpected {unused} in:\n{}", t.hlsl);
    }

    // GDS=1 must be reported as unsupported and not allocate LDS.
    let mut gds_code = Vec::new();
    gds_code.extend(encode("DS_READ_ADDTID_B32", "ENC_DS", &[("VDST", 3), ("GDS", 1)], None).unwrap());
    gds_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let tg = translate(&gds_code, &Options::default()).unwrap();
    assert_eq!(tg.unsupported.get("ds_read_addtid_b32"), Some(&1), "{:?}", tg.unsupported);
    assert!(tg.hlsl.contains("GDS"), "{}", tg.hlsl);
    assert!(!tg.hlsl.contains("groupshared uint ucl_lds"), "{}", tg.hlsl);
}

/// `GDS=1` on any LDS-memory DS instruction (not only the ADDTID forms) addresses the global
/// data share, not the group's LDS: it is reported as unsupported and allocates no LDS.
#[test]
fn ds_gds_plain_forms_are_unsupported() {
    for (op, fields) in [
        ("DS_ADD_U32", &[("ADDR", 1), ("DATA0", 2), ("GDS", 1)][..]),
        ("DS_WRITE_B32", &[("ADDR", 1), ("DATA0", 2), ("GDS", 1)][..]),
        ("DS_READ_B32", &[("ADDR", 1), ("VDST", 3), ("GDS", 1)][..]),
    ] {
        let mut code = Vec::new();
        code.extend(encode(op, "ENC_DS", fields, None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let t = translate(&code, &Options::default()).unwrap();
        assert_eq!(t.unsupported.get(op.to_lowercase().as_str()), Some(&1), "{op}: {:?}\n{}", t.unsupported, t.hlsl);
        assert!(t.hlsl.contains("GDS"), "{op}: {}", t.hlsl);
        assert!(!t.hlsl.contains("groupshared uint ucl_lds"), "{op}: {}", t.hlsl);
    }
}

/// GPU verification for `DS_WRITE_ADDTID_B32` / `DS_READ_ADDTID_B32`: verifies exact LDS byte
/// address (`M0[15:0] + ((OFFSET1 << 8) | OFFSET0) + 4 * lane_id`, ignoring `M0[31:16]`) in both
/// directions against explicit `DS_READ_B32` / `DS_WRITE_B32`, plus EXEC masking on writes & reads.
#[test]
fn gpu_ds_addtid_roundtrip_and_exec_masking() {
    if !gpu_ready() {
        return;
    }
    let mut code = Vec::new();
    // m0 = 0xDEAD_0100 -> M0[15:0] = 256, offset = 0x4040 = 16448 -> base byte offset = 16704 + 4 * lane
    code.extend(encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(0xDEAD_0100)).unwrap());
    // Direction 1: seed LDS via explicit DS_WRITE_B32 at v1 (= 16704 + 4 * lane) and read via DS_READ_ADDTID_B32 -> v7
    code.extend(encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 8)], None).unwrap());
    code.extend(encode("DS_READ_ADDTID_B32", "ENC_DS", &[("VDST", 7), ("OFFSET0", 0x40), ("OFFSET1", 0x40)], None).unwrap());
    // Direction 2: all lanes write v2 via DS_WRITE_ADDTID_B32 and verify via explicit DS_READ_B32 -> v4
    code.extend(encode("DS_WRITE_ADDTID_B32", "ENC_DS", &[("DATA0", 2), ("OFFSET0", 0x40), ("OFFSET1", 0x40)], None).unwrap());
    code.extend(encode("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 1)], None).unwrap());
    // Mask EXEC to even lanes (s[0:1] = 0x5555_5555_5555_5555): overwrite LDS with v6 and read into v3
    code.extend(encode("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 0)], None).unwrap());
    code.extend(encode("DS_WRITE_ADDTID_B32", "ENC_DS", &[("DATA0", 6), ("OFFSET0", 0x40), ("OFFSET1", 0x40)], None).unwrap());
    code.extend(encode("DS_READ_ADDTID_B32", "ENC_DS", &[("VDST", 3), ("OFFSET0", 0x40), ("OFFSET1", 0x40)], None).unwrap());
    // Restore all 64 lanes (EXEC = -1) and read final LDS contents into v5
    code.extend(encode("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None).unwrap());
    code.extend(encode("DS_READ_ADDTID_B32", "ENC_DS", &[("VDST", 5), ("OFFSET0", 0x40), ("OFFSET1", 0x40)], None).unwrap());
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[0] = 0x5555_5555;
    st.sgpr[1] = 0x5555_5555;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l = l as u32;
        r[1] = 16704 + 4 * l; // explicit byte address (256 + 0x4040 + 4 * lane)
        r[2] = 0x1000 + l;    // ADDTID write value
        r[3] = 0xCAFE_0000 + l; // sentinel preserved on inactive (odd) lanes
        r[6] = 0x2000 + l;    // masked overwrite value (even lanes only)
        r[8] = 0xBEEF_0000 + l; // seeded via DS_WRITE_B32 for ADDTID read check
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        let lu = l as u32;
        assert_eq!(r.vgpr[l][7], 0xBEEF_0000 + lu, "lane {l} DS_WRITE_B32 -> DS_READ_ADDTID_B32");
        assert_eq!(r.vgpr[l][4], 0x1000 + lu, "lane {l} DS_WRITE_ADDTID_B32 -> DS_READ_B32");
        if l % 2 == 0 {
            assert_eq!(r.vgpr[l][3], 0x2000 + lu, "even lane {l} masked DS_READ_ADDTID_B32");
            assert_eq!(r.vgpr[l][5], 0x2000 + lu, "even lane {l} final DS_READ_ADDTID_B32");
        } else {
            assert_eq!(r.vgpr[l][3], 0xCAFE_0000 + lu, "odd lane {l} sentinel must be preserved");
            assert_eq!(r.vgpr[l][5], 0x1000 + lu, "odd lane {l} LDS slot must be untouched");
        }
    }
}

/// `ds_swizzle_b32`'s four modes against the RDNA ISA (its FFT examples, rotate, quad
/// permute, and the bit mode with xor ≥ 16, which retail compute shaders use to swap the
/// 16-lane halves: 0x401F).
#[test]
fn ds_swizzle_modes_follow_the_isa() {
    use super::super::emit::swizzle_lane;
    let lanes = |off: u64| (0..32).map(|i| swizzle_lane(off, i)).collect::<Vec<u32>>();
    // ISA examples (inputs 1..0x20, so each value − 1 is the source lane)
    let fft0 = [0x01, 0x11, 0x09, 0x19, 0x05, 0x15, 0x0d, 0x1d, 0x03, 0x13, 0x0b, 0x1b, 0x07, 0x17, 0x0f, 0x1f, 0x02, 0x12, 0x0a, 0x1a, 0x06, 0x16, 0x0e, 0x1e, 0x04, 0x14, 0x0c, 0x1c, 0x08, 0x18, 0x10, 0x20];
    let fft10 = [0x01, 0x09, 0x05, 0x0d, 0x03, 0x0b, 0x07, 0x0f, 0x02, 0x0a, 0x06, 0x0e, 0x04, 0x0c, 0x08, 0x10, 0x11, 0x19, 0x15, 0x1d, 0x13, 0x1b, 0x17, 0x1f, 0x12, 0x1a, 0x16, 0x1e, 0x14, 0x1c, 0x18, 0x20];
    assert_eq!(lanes(0xE000), fft0.iter().map(|v| v - 1).collect::<Vec<u32>>());
    assert_eq!(lanes(0xE010), fft10.iter().map(|v| v - 1).collect::<Vec<u32>>());
    assert_eq!(lanes(0xE01F), (0..32).collect::<Vec<u32>>(), "FFT mask 0x1F: no swizzle");
    // rotate left by 3 / right by 5 (offset[10]), whole 32 lanes
    assert_eq!(lanes(0xC000 | 3 << 5), (0..32).map(|i| (i + 3) % 32).collect::<Vec<u32>>());
    assert_eq!(lanes(0xC400 | 5 << 5), (0..32).map(|i| (i + 27) % 32).collect::<Vec<u32>>());
    // quad permute [3, 2, 1, 0]
    assert_eq!(lanes(0x8000 | 0x1B), (0..32).map(|i| (i & !3) | (3 - (i & 3))).collect::<Vec<u32>>());
    // bit mode: and 0x1F, xor 16 (swap halves) / xor 18
    assert_eq!(lanes(0x401F), (0..32).map(|i| i ^ 16).collect::<Vec<u32>>());
    assert_eq!(lanes(0x481F), (0..32).map(|i| i ^ 18).collect::<Vec<u32>>());
    assert_eq!(lanes(0x041F), (0..32).map(|i| i ^ 1).collect::<Vec<u32>>());
}

#[test]
fn gpu_ds_swizzle_modes() {
    if !gpu_ready() {
        return;
    }
    let offsets = [0x401Fu64, 0x481F, 0xE000, 0xE010, 0xC000 | 3 << 5, 0xC400 | 5 << 5 | 0x3, 0x8000 | 0x1B];
    let list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = offsets
        .iter()
        .enumerate()
        .map(|(k, &o)| ("DS_SWIZZLE_B32", "ENC_DS", vec![("VDST", 16 + k as u64), ("ADDR", 0), ("OFFSET0", o & 0xFF), ("OFFSET1", o >> 8)], None))
        .collect();
    let list: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(n, e, f, l)| (*n, *e, f.as_slice(), *l)).collect();
    let code = prog(&list);
    let t = super::super::translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 100 + l as u32;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64u32 {
        for (k, &o) in offsets.iter().enumerate() {
            let want = 100 + ((l & 0x20) | super::super::emit::swizzle_lane(o, l));
            assert_eq!(r.vgpr[l as usize][16 + k], want, "lane {l} offset {o:#06x}");
        }
    }
}

#[test]
fn gpu_ds_swizzle_and_bpermute_zero_inactive_lanes() {
    let run_case = |wave64: bool, split_wave64: bool| {
        let mut insns: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = vec![
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 255)], Some(0x5555_5555)),
        ];
        if wave64 {
            insns.push(("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 255)], Some(0x5555_5555)));
        }
        insns.extend_from_slice(&[
            // swizzle XOR 1: even lanes read inactive odd neighbor -> must be 0
            ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 10), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 1 << 2)], None),
            // bpermute targeting odd neighbor -> must be 0
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 11), ("ADDR", 1), ("DATA0", 0)], None),
            // bpermute targeting cross-half odd lane (lane ^ 33) -> must be 0
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 12), ("ADDR", 2), ("DATA0", 0)], None),
            // swizzle XOR 2: even lanes read active even lane -> must return its value
            ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 13), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 2 << 2)], None),
        ]);
        let code = prog(&insns);
        let t = translate(&code, &Options { wave64, split_wave64, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
        let dxil = direct_or(&code, &Options { wave64, split_wave64, ..Default::default() }, super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl)));
        let mut st = KernelState::default();
        let lanes = if wave64 { 64 } else { 32 };
        for (l, r) in st.vgpr.iter_mut().take(lanes).enumerate() {
            r[0] = if l & 1 == 1 { 0xDEAD } else { 0x1000 + l as u32 };
            r[1] = 4 * (l ^ 1) as u32;
            r[2] = 4 * ((l ^ 33) & (lanes - 1)) as u32;
            for dst in 10..=13 {
                r[dst] = 0xCAFE_BABE;
            }
        }
        let r = runner::run(&dxil, &st, &[]).unwrap();
        for l in 0..lanes {
            let v = &r.vgpr[l];
            if l & 1 == 0 {
                assert_eq!(v[10], 0, "wave{lanes} split={split_wave64} lane {l}: ds_swizzle inactive src");
                assert_eq!(v[11], 0, "wave{lanes} split={split_wave64} lane {l}: ds_bpermute inactive src");
                assert_eq!(v[12], 0, "wave{lanes} split={split_wave64} lane {l}: ds_bpermute cross-half inactive src");
                assert_eq!(v[13], 0x1000 + (l ^ 2) as u32, "wave{lanes} split={split_wave64} lane {l}: ds_swizzle active src");
            } else {
                for dst in 10..=13 {
                    assert_eq!(v[dst], 0xCAFE_BABE, "wave{lanes} split={split_wave64} lane {l}: inactive dst v{dst}");
                }
            }
        }
    };
    for wave64 in gpu_waves() {
        run_case(wave64, false);
    }
    if gpu_ready() {
        run_case(true, true);
    }
}

/// `ds_permute_b32` as RDNA2 hardware runs it (measured in native wave64 and wave32 on an RDNA2
/// gfx1036, and in #925): each active lane sends DATA0 to lane `((ADDR + offset) >> 2) & 31` of
/// its own 32-lane half; of several senders the highest lane wins, an active lane no one sends
/// to gets 0, inactive lanes neither send nor receive.
fn ds_permute_reference(lanes: usize, exec: u64, addr: &[u32], offset: u32, data: &[u32], old: u32) -> Vec<u32> {
    let mut tmp = vec![0u32; lanes];
    for i in 0..lanes {
        if exec >> i & 1 == 1 {
            tmp[(i & 32) | (addr[i].wrapping_add(offset) >> 2) as usize & 31] = data[i];
        }
    }
    (0..lanes).map(|i| if exec >> i & 1 == 1 { tmp[i] } else { old }).collect()
}

/// The reference model itself, on values read from RDNA2 hardware (gfx1036, native wave64):
/// a reversal and a cross-half address stay in each 32-lane half, and `ADDR = 4 * lane + 2`
/// with offset 2 moves each lane on by one (an address and offset shifted apart would give
/// the identity).
#[test]
fn ds_permute_reference_matches_rdna2_values() {
    let data: Vec<u32> = (0..64).map(|l| 0x1000 + l).collect();
    let rev: Vec<u32> = (0..64).map(|l| 4 * (63 - l)).collect();
    let r = ds_permute_reference(64, u64::MAX, &rev, 0, &data, 0);
    assert_eq!((r[0], r[31], r[32], r[63]), (0x101F, 0x1000, 0x103F, 0x1020));
    let cross: Vec<u32> = (0..64).map(|l| 4 * ((l + 32) % 64)).collect();
    assert_eq!(ds_permute_reference(64, u64::MAX, &cross, 0, &data, 0), data);
    let a: Vec<u32> = (0..64).map(|l| 4 * l + 2).collect();
    let r = ds_permute_reference(64, u64::MAX, &a, 2, &data, 0);
    assert_eq!((r[0], r[31], r[32], r[63]), (0x101F, 0x101E, 0x103F, 0x103E));
}

#[test]
fn gpu_ds_permute_b32() {
    let run_case = |wave64: bool, split_wave64: bool| {
        let lanes = if wave64 { 64 } else { 32 };
        let exec: u64 = if wave64 { 0xF0F0_FF0F_7777_FFFE } else { 0x7777_FFFE };
        let mut insns: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = vec![("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 255)], Some(exec as u32))];
        if wave64 {
            insns.push(("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 255)], Some((exec >> 32) as u32)));
        }
        insns.extend_from_slice(&[
            // reversal: within each 32-lane half in wave64, not across them
            ("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 10), ("ADDR", 1), ("DATA0", 0)], None),
            // two senders per lane (the higher wins), the upper lanes get nothing; high address bits ignored
            ("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 11), ("ADDR", 2), ("DATA0", 0)], None),
            // the offset field moves every lane on by two, wrapping in its half
            ("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 12), ("ADDR", 3), ("DATA0", 0), ("OFFSET0", 8)], None),
            // offset 128 = 32 lanes: the identity, it does not move a lane to the other half
            ("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 13), ("ADDR", 3), ("DATA0", 0), ("OFFSET0", 128)], None),
            // address and offset are added before the shift: 4 * lane + 2 with offset 2 moves on by one
            ("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 14), ("ADDR", 4), ("DATA0", 0), ("OFFSET0", 2)], None),
        ]);
        let code = prog(&insns);
        let t = translate(&code, &Options { wave64, split_wave64, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
        let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        let mut st = KernelState::default();
        let (mut data, mut a1, mut a2, mut a3, mut a4) = (vec![], vec![], vec![], vec![], vec![]);
        for l in 0..lanes {
            data.push(0x1000 + l as u32);
            a1.push(4 * (lanes - 1 - l) as u32);
            a2.push(4 * (l / 2) as u32 + 0x0001_0000);
            a3.push(4 * l as u32);
            a4.push(4 * l as u32 + 2);
        }
        for (l, r) in st.vgpr.iter_mut().take(lanes).enumerate() {
            (r[0], r[1], r[2], r[3], r[4]) = (data[l], a1[l], a2[l], a3[l], a4[l]);
            for dst in 10..=14 {
                r[dst] = 0xCAFE_BABE;
            }
        }
        let r = runner::run(&dxil, &st, &[]).unwrap();
        let want = [
            ds_permute_reference(lanes, exec, &a1, 0, &data, 0xCAFE_BABE),
            ds_permute_reference(lanes, exec, &a2, 0, &data, 0xCAFE_BABE),
            ds_permute_reference(lanes, exec, &a3, 8, &data, 0xCAFE_BABE),
            ds_permute_reference(lanes, exec, &a3, 128, &data, 0xCAFE_BABE),
            ds_permute_reference(lanes, exec, &a4, 2, &data, 0xCAFE_BABE),
        ];
        for l in 0..lanes {
            for (k, w) in want.iter().enumerate() {
                assert_eq!(r.vgpr[l][10 + k], w[l], "wave{lanes} split={split_wave64} lane {l}: v{}", 10 + k);
            }
        }
    };
    for wave64 in gpu_waves() {
        run_case(wave64, false);
    }
    if gpu_ready() {
        run_case(true, true);
    }
}

/// `ds_permute_b32` is refused in a wave64 VS / PS that may run in 32-lane waves (lanes 32..63
/// of the console wave do not exist there), and translated in compute.
#[test]
fn ds_permute_b32_refused_where_upper_lanes_do_not_exist() {
    let code = prog(&[("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 10), ("ADDR", 1), ("DATA0", 0)], None)]);
    let ps = Mode::Pixel(super::super::PsInterface { inputs: vec![], outputs: vec![], input_ena: 0x7F, attrs: None });
    let t = translate(&code, &Options { mode: ps.clone(), wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    assert_eq!(t.unsupported.get("ds_permute_b32"), Some(&1), "{:?}", t.unsupported);
    let t = translate(&code, &Options { mode: ps, wave64: true, split_wave64: false, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let t = translate(&code, &Options { wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
}

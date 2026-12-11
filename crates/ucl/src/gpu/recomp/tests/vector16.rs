use super::*;

/// v_ldexp_f16 at the edges: ±0 and ±inf keep their value for any exponent (no 0·inf NaN from a
/// 2^n that overflows f32), NaN stays NaN, underflow lands on 0 and exact scalings stay exact
/// (#658). Overflow of a finite value is left out: it depends on the f16 rounding mode (#111).
#[test]
fn gpu_ldexp_f16_zero_inf_and_large_exponents() {
    for wave64 in gpu_waves() {
        let p = prog(&[("V_LDEXP_F16", "ENC_VOP2", &[("VDST", 10), ("SRC0", V), ("VSRC1", 1)], None)]);
        let (dxil, mem) = kernel_wave(&p, wave64);
        // (x, n, want)
        let cases: [(u16, i16, u16); 11] = [
            (0x0000, 200, 0x0000), (0x8000, 300, 0x8000), (0x0000, 32767, 0x0000), (0x8000, -32768, 0x8000),
            (0x7C00, -200, 0x7C00), (0xFC00, -300, 0xFC00), (0x7C00, -32768, 0x7C00), (0x7E00, 5, 0x7E00),
            (0x3C00, -30, 0x0000), (0x0001, 10, 0x0400), (0x3C00, 3, 0x4800),
        ];
        let mut st = KernelState::default();
        for (l, r) in st.vgpr.iter_mut().enumerate() {
            let (x, n, _) = cases[l % cases.len()];
            (r[0], r[1], r[10]) = (x as u32, n as u16 as u32, 0);
        }
        let r = runner::run(&dxil, &st, &mem).unwrap();
        let mut bad = Vec::new();
        for (l, (x, n, want)) in cases.iter().enumerate() {
            let got = (r.vgpr[l][10] & 0xFFFF) as u16;
            // any NaN encoding counts as NaN
            let ok = got == *want || (*want & 0x7C00 == 0x7C00 && *want & 0x3FF != 0 && got & 0x7C00 == 0x7C00 && got & 0x3FF != 0);
            if !ok {
                bad.push(format!("ldexp_f16({x:#06x}, {n}) = {got:#06x}, want {want:#06x}"));
            }
        }
        assert!(bad.is_empty(), "wave{}: {} of {} wrong\n{}", if wave64 { 64 } else { 32 }, bad.len(), cases.len(), bad.join("\n"));
    }
}

#[test]
fn gpu_format_stores_atomics_global_lds() {
    if !gpu_ready() {
        return;
    }
    let mubuf = |n: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(n, "ENC_MUBUF", f, None).unwrap() };
    let mut code = Vec::new();
    // V# A (s[12:15]): 8_8_8_8_UNORM at 0x100, stride 4 (idxen with v0 = lane)
    code.extend(mubuf("BUFFER_STORE_FORMAT_XYZW", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)]));
    // V# B (s[16:19]): 16_FLOAT at 0x300, stride 2 → neighbouring lanes share dwords
    code.extend(mubuf("BUFFER_STORE_FORMAT_X", &[("VDATA", 14), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)]));
    // V# C (s[20:23]): raw at 0x400: every lane adds 1, umax returns the old value
    code.extend(mubuf("BUFFER_ATOMIC_ADD", &[("VDATA", 15), ("VADDR", 0), ("SRSRC", 5), ("SOFFSET", 128)]));
    code.extend(mubuf("BUFFER_ATOMIC_UMAX", &[("VDATA", 16), ("VADDR", 0), ("SRSRC", 5), ("SOFFSET", 128), ("OFFSET", 4), ("GLC", 1)]));
    // global: store lane*3 to s[2:3] + v1 (lane*4), load it back through the 64-bit form
    code.extend(encode("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 17), ("SADDR", 2), ("OFFSET", 0)], None).unwrap());
    code.extend(encode("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 18), ("ADDR", 20), ("SADDR", 0x7D), ("OFFSET", 0xFFC)], None).unwrap()); // offset -4
    // LDS: write lane at lane*4, barrier, read reversed, read2 of two neighbours, counter, bpermute
    code.extend(encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None).unwrap());
    code.extend(encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
    code.extend(encode("DS_READ_B32", "ENC_DS", &[("VDST", 22), ("ADDR", 23)], None).unwrap());
    code.extend(encode("DS_READ2_B32", "ENC_DS", &[("VDST", 24), ("ADDR", 1), ("OFFSET0", 0), ("OFFSET1", 1)], None).unwrap());
    code.extend(encode("DS_ADD_RTN_U32", "ENC_DS", &[("VDST", 26), ("ADDR", 27), ("DATA0", 28), ("OFFSET0", 0), ("OFFSET1", 2)], None).unwrap()); // at 512
    code.extend(encode("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 29), ("ADDR", 23), ("DATA0", 0)], None).unwrap());
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[2] = 0x500; // global base
    st.sgpr[12..16].copy_from_slice(&[0x100, 4 << 16, 64, (4 | 5 << 3 | 6 << 6 | 7 << 9) | 56 << 12]);
    st.sgpr[16..20].copy_from_slice(&[0x300, 2 << 16, 64, (4 | 5 << 3 | 6 << 6 | 7 << 9) | 13 << 12]);
    st.sgpr[20..24].copy_from_slice(&[0x400, 0, 16, 0]);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l32 = l as u32;
        r[0] = l32;
        r[1] = 4 * l32;
        r[10] = f(1.0);
        r[11] = f(0.0);
        r[12] = f(l as f32 / 63.0);
        r[13] = f(0.5);
        r[14] = f(l as f32);
        r[15] = 1;
        r[16] = 100 + l32;
        r[17] = 3 * l32;
        r[20] = 0x500 + 4 * l32 + 4; // 64-bit address (hi in v21 = 0), offset -4
        r[23] = 4 * (63 - l32);
        r[27] = 0;
        r[28] = 1;
    }
    let r = runner::run_code(&code, &st, &vec![0u32; 1024]).unwrap();
    let byte = |a: usize| (r.mem[a / 4] >> (8 * (a % 4))) & 0xFF;
    for l in 0..64usize {
        let px = [byte(0x100 + 4 * l), byte(0x100 + 4 * l + 1), byte(0x100 + 4 * l + 2), byte(0x100 + 4 * l + 3)];
        assert_eq!(px, [255, 0, ((l as f32 / 63.0) * 255.0).round() as u32, 128], "lane {l} store 8_8_8_8_UNORM");
        let h = (r.mem[(0x300 + 2 * l) / 4] >> (16 * (l % 2))) & 0xFFFF;
        assert_eq!(h, half_bits(l as f32), "lane {l} store 16_FLOAT (shared dwords)");
        let v = &r.vgpr[l];
        assert_eq!(r.mem[0x500 / 4 + l], 3 * l as u32, "lane {l} global_store saddr");
        assert_eq!(v[18], 3 * l as u32, "lane {l} global_load 64-bit address, offset -4");
        assert_eq!(v[22], 63 - l as u32, "lane {l} LDS reversed");
        assert_eq!(v[24], l as u32, "lane {l} ds_read2 (first)");
        if l < 63 {
            assert_eq!(v[25], l as u32 + 1, "lane {l} ds_read2 (second; LDS is not zeroed past the written area)");
        }
        assert_eq!(v[29], 63 - l as u32, "lane {l} ds_bpermute");
        assert!(v[16] < 164, "lane {l} umax old value");
    }
    assert_eq!(r.mem[0x400 / 4], 64, "buffer_atomic_add");
    assert_eq!(r.mem[0x404 / 4], 163, "buffer_atomic_umax");
    let olds: Vec<u32> = r.vgpr.iter().map(|v| v[26]).collect();
    // LDS is not zeroed between dispatches (nor on the console): consecutive values from any
    // start, which may wrap (0xFFFFFFFF, 0, 1, …)
    let base = *olds.iter().find(|&&v| !olds.contains(&v.wrapping_sub(1))).unwrap_or(&olds[0]);
    let mut got: Vec<u32> = olds.iter().map(|v| v.wrapping_sub(base)).collect();
    got.sort();
    assert_eq!(got, (0..64).collect::<Vec<u32>>(), "ds_add_rtn_u32 returns every old value once (from {base:#x}): {olds:?}");
}

/// global_*_dword_addtid (ENC_FLAT_GLBL): the spec gives them no ADDR operand – the
/// address is the scalar SADDR pair ("off"/null encodes a zero base) plus 4 times the
/// lane index plus the signed 12-bit OFFSET. Emitted HLSL is deterministic.
#[test]
fn global_dword_addtid_address_is_saddr_plus_4_per_lane() {
    let glbl = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_FLAT_GLBL", f, None).unwrap();
    let mut code = Vec::new();
    code.extend(glbl("GLOBAL_STORE_DWORD_ADDTID", &[("DATA", 5), ("SADDR", 2), ("OFFSET", 8)]));
    code.extend(glbl("GLOBAL_LOAD_DWORD_ADDTID", &[("VDST", 7), ("SADDR", 0x7D), ("OFFSET", 0xFFC)])); // null base, offset -4
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    // s[2:3] base, signed +8 offset; the ADDR field bits are never read as a VGPR
    assert!(t.hlsl.contains("uint t1_a = s2 + 4u * lane_id + 0x00000008u;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("mem.Store((t1_a + 0u) & ~3u, v5);"), "{}", t.hlsl);
    // "off"/null SADDR → base 0; the 12-bit offset sign-extends (0xFFC → -4)
    assert!(t.hlsl.contains("uint t2_a = 4u * lane_id + 0xFFFFFFFCu;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("v7 = mem.Load((t2_a + 0u) & ~3u);"), "{}", t.hlsl);
    // exactly the two address expressions above – no ADDR VGPR read anywhere
    assert_eq!(t.hlsl.matches("_a = ").count(), 2, "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

/// On hardware: every lane touches its own dword (EA = SADDR + 4·lane + OFFSET), the
/// "off" SADDR sentinel gives a zero base and the signed offset can point below the base.
#[test]
fn gpu_dword_addtid_per_lane_addresses() {
    if !gpu_ready() {
        return;
    }
    let glbl = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_FLAT_GLBL", f, None).unwrap();
    let mut code = Vec::new();
    // each lane writes its signature at s[2:3] + 4·lane + 8, then reads it back (+8) and
    // the previous lane's dword (+4)
    code.extend(glbl("GLOBAL_STORE_DWORD_ADDTID", &[("DATA", 5), ("SADDR", 2), ("OFFSET", 8)]));
    code.extend(encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
    code.extend(glbl("GLOBAL_LOAD_DWORD_ADDTID", &[("VDST", 7), ("SADDR", 2), ("OFFSET", 8)]));
    code.extend(glbl("GLOBAL_LOAD_DWORD_ADDTID", &[("VDST", 8), ("SADDR", 2), ("OFFSET", 4)]));
    // s[4:5] + 4·lane − 4 → preset values just below 0x200; offset −4
    code.extend(glbl("GLOBAL_LOAD_DWORD_ADDTID", &[("VDST", 10), ("SADDR", 4), ("OFFSET", 0xFFC)]));
    // null ("off") SADDR: base 0 → per-lane dwords at 0x40 + 4·lane
    code.extend(glbl("GLOBAL_STORE_DWORD_ADDTID", &[("DATA", 9), ("SADDR", 0x7D), ("OFFSET", 0x40)]));
    code.extend(glbl("GLOBAL_LOAD_DWORD_ADDTID", &[("VDST", 11), ("SADDR", 0x7D), ("OFFSET", 0x40)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[2] = 0x600;
    st.sgpr[4] = 0x200;
    let sig = |l: usize| 0xA500 + l as u32;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[5] = sig(l);
        r[9] = 0xBEEF + l as u32;
    }
    let mut mem = vec![0u32; 512];
    mem[0x604 / 4] = 0xDEAD_CAFE; // in the gap below the stores: lane 0's +4 load lands here
    for l in 0..64usize {
        mem[0x1FC / 4 + l] = 0xF00 + l as u32; // under s[4:5] for the offset −4 loads
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    for l in 0..64usize {
        assert_eq!(r.mem[0x608 / 4 + l], sig(l), "lane {l}: store at saddr + 4·lane + 8");
        assert_eq!(r.vgpr[l][7], sig(l), "lane {l}: load its own dword");
        let prev = if l == 0 { 0xDEAD_CAFE } else { sig(l - 1) };
        assert_eq!(r.vgpr[l][8], prev, "lane {l}: offset +4 reads the previous lane's dword");
        assert_eq!(r.vgpr[l][10], 0xF00 + l as u32, "lane {l}: signed offset −4 below the base");
        assert_eq!(r.mem[0x40 / 4 + l], 0xBEEF + l as u32, "lane {l}: store with a null SADDR base");
        assert_eq!(r.vgpr[l][11], 0xBEEF + l as u32, "lane {l}: load with a null SADDR base");
    }
}

#[test]
fn gpu_valu_16_and_64_bit() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_ADD_F16", "ENC_VOP2", &[("VDST", 2), ("SRC0", V), ("VSRC1", 1)], None), // low halves, high kept
        ("V_MUL_F16", "ENC_VOP3", &[("VDST", 3), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL", 0b1001)], None), // src0.hi * src1.lo → dst.hi
        ("V_LSHRREV_B16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 132), ("SRC1", V + 5)], None),
        ("V_CMP_LT_F16", "ENC_VOPC", &[("SRC0", V + 6), ("VSRC1", 7)], None),
        ("V_LSHLREV_B64", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 10), ("SRC1", V + 12)], None),
        ("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 8), ("SRC1", V + 14)], None),
        ("V_MAD_U64_U32", "VOP3_SDST_ENC", &[("VDST", 16), ("SDST", 22), ("SRC0", V + 18), ("SRC1", V + 19), ("SRC2", V + 24)], None),
        ("V_ADD_F64", "ENC_VOP3", &[("VDST", 26), ("SRC0", V + 26), ("SRC1", 242)], None), // + 1.0 (double inline constant)
        ("V_CVT_F32_F64", "ENC_VOP3", &[("VDST", 28), ("SRC0", V + 26)], None),
        ("V_CEIL_F64", "ENC_VOP1", &[("VDST", 30), ("SRC0", V + 40)], None),
        ("V_FRACT_F64", "ENC_VOP1", &[("VDST", 32), ("SRC0", V + 40)], None),
        ("V_SQRT_F64", "ENC_VOP1", &[("VDST", 34), ("SRC0", V + 40)], None),
        ("V_RSQ_F64", "ENC_VOP1", &[("VDST", 36), ("SRC0", V + 40)], None),
    ]);
    let h = half_bits;
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l32 = l as u32;
        r[0] = h(1.5) | h(-2.0) << 16;
        r[1] = h(2.25) | h(0.5) << 16;
        r[2] = 0xBEEF_1234;
        r[3] = 0x0000_1111;
        r[4] = 0xCAFE_0000;
        r[5] = 0xFFFF_8421;
        r[6] = h(l as f32);
        r[7] = h(31.5);
        r[10] = l32;
        r[12] = 1;
        let e = if l % 2 == 0 { 1u64 << l } else { 0 };
        r[14] = e as u32;
        r[15] = (e >> 32) as u32;
        r[18] = 0xFFFF_FFFF;
        r[19] = l32 + 1;
        let c = if l % 2 == 1 { u64::MAX } else { l as u64 };
        r[24] = c as u32;
        r[25] = (c >> 32) as u32;
        let dv = (l as f64 + 0.25).to_bits();
        r[26] = dv as u32;
        r[27] = (dv >> 32) as u32;
        let x = (l as f64 + 1.25).powi(2).to_bits();
        r[40] = x as u32;
        r[41] = (x >> 32) as u32;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        assert_eq!(v[2], 0xBEEF_0000 | h(3.75), "lane {l} v_add_f16 keeps the high half");
        assert_eq!(v[3], 0x1111 | h(-4.5) << 16, "lane {l} v_mul_f16 op_sel");
        assert_eq!(v[4], 0xCAFE_0842, "lane {l} v_lshrrev_b16");
        assert_eq!(v[8] as u64 | (v[9] as u64) << 32, 1u64 << l, "lane {l} v_lshlrev_b64");
        let c = if l % 2 == 1 { u64::MAX } else { l as u64 };
        let (w, carry) = (0xFFFF_FFFFu64 * (l as u64 + 1)).overflowing_add(c);
        assert_eq!(v[16] as u64 | (v[17] as u64) << 32, w, "lane {l} v_mad_u64_u32");
        let _ = carry;
        assert_eq!(f64::from_bits(v[26] as u64 | (v[27] as u64) << 32), l as f64 + 1.25, "lane {l} v_add_f64");
        assert_eq!(f32::from_bits(v[28]), l as f32 + 1.25, "lane {l} v_cvt_f32_f64");
        let d = |n: usize| f64::from_bits(v[n] as u64 | (v[n + 1] as u64) << 32);
        let root = l as f64 + 1.25;
        let input = root * root;
        assert_eq!((d(30), d(32), d(34)), (input.ceil(), input.fract(), root), "lane {l} unary f64");
        assert!((d(36) - root.recip()).abs() < 1e-15, "lane {l} v_rsq_f64");
    }
    assert_eq!((r.sgpr[106], r.sgpr[107]), (0xFFFF_FFFF, 0), "v_cmp_lt_f16 → vcc");
    assert_eq!((r.sgpr[20], r.sgpr[21]), (0x5555_5555, 0x5555_5555), "v_cmp_eq_u64 → sdst");
    let carries: u64 = (0..64).filter(|&l| (0xFFFF_FFFFu64 * (l as u64 + 1)).overflowing_add(if l % 2 == 1 { u64::MAX } else { l as u64 }).1).map(|l| 1u64 << l).sum();
    assert_eq!(r.sgpr[22] as u64 | (r.sgpr[23] as u64) << 32, carries, "v_mad_u64_u32 carry mask");
}

/// NEG_HI[2] of v_dot2_f32_f16 is the ABS of its f32 accumulator (SRC2), applied before NEG[2]
/// (LLVM `SIDefines.h` `NEG_HI = ABS`; `llvm.amdgcn.fdot2.ll` `v_fdot2_abs_c`: `neg_hi:[0,0,1]`).
#[test]
fn dot2_f32_f16_neg_hi_on_src2_is_abs() {
    let hlsl = |neg: u64, neg_hi: u64| {
        let code = prog(&[(
            "V_DOT2_F32_F16",
            "ENC_VOP3P",
            &[("VDST", 4), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("NEG", neg), ("NEG_HI", neg_hi)],
            None,
        )]);
        let t = translate(&code, &Options::default()).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        t.hlsl
    };
    let plain = hlsl(0, 0);
    assert!(plain.contains("asfloat(v3)") && !plain.contains("abs(asfloat(v3))"), "{plain}");
    let abs = hlsl(0, 0b100);
    assert!(abs.contains("abs(asfloat(v3))") && !abs.contains("(-abs(asfloat(v3)))"), "{abs}");
    let neg_abs = hlsl(0b100, 0b100);
    assert!(neg_abs.contains("(-abs(asfloat(v3)))"), "{neg_abs}");
}

/// v_dot2_f32_f16 with ABS (NEG_HI[2]) and NEG (NEG[2]) on the f32 accumulator: 1·1 + 1·1 + c.
#[test]
fn gpu_dot2_f32_f16_abs_neg_on_src2() {
    for wave64 in gpu_waves() {
        let p = prog(&[
            // neg_hi:[0,0,1]: 2 + |c|
            ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 4), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("NEG_HI", 0b100)], None),
            // neg_lo:[0,0,1] neg_hi:[0,0,1]: 2 - |c|
            ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 5), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("NEG", 0b100), ("NEG_HI", 0b100)], None),
            // neg_lo:[0,0,1]: 2 - c
            ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 6), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("NEG", 0b100)], None),
        ]);
        let mut st = KernelState::default();
        for r in st.vgpr.iter_mut() {
            r[1] = 0x3C00_3C00; // 1.0h, 1.0h
            r[2] = 0x3C00_3C00;
            r[3] = f(-5.0);
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            assert_eq!(v[4], f(7.0), "wave{lanes} lane {l} v_dot2_f32_f16 neg_hi:[0,0,1]");
            assert_eq!(v[5], f(-3.0), "wave{lanes} lane {l} v_dot2_f32_f16 neg_lo:[0,0,1] neg_hi:[0,0,1]");
            assert_eq!(v[6], f(7.0), "wave{lanes} lane {l} v_dot2_f32_f16 neg_lo:[0,0,1]");
        }
    }
}

#[test]
fn gpu_f16_multiply_preserves_zero_sign() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_MUL_F16", "ENC_VOP2", &[("VDST", 2), ("SRC0", V), ("VSRC1", 1)], None),
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 3), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 4), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("NEG", 1), ("NEG_HI", 2)], None),
        ("V_MUL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", V), ("SRC1", V + 1), ("NEG", 1)], None),
    ]);
    let cases: [(u32, u32, u32); 4] = [
        (0x8000_0001, 0x3C00_8000, 0x8000_8000), // +subnormal * -0; -0 * +1
        (0x0000_8000, 0x8000_8000, 0x8000_0000), // -0 * -0; +0 * -0
        (0xBC00_3C00, 0x4000_4000, 0xC000_4000), // ordinary nonzero controls
        (0x0001_8001, 0x8000_0000, 0x8000_8000), // -subnormal * +0; +subnormal * -0
    ];
    let mut st = KernelState::default();
    for (lane, regs) in st.vgpr.iter_mut().enumerate() {
        let (a, b, _) = cases[lane % cases.len()];
        regs[0] = a;
        regs[1] = b;
        regs[2] = 0xBEEF_0000;
        regs[5] = 0xCAFE_0000;
    }
    let result = runner::run_program(&p, &st, &[]).unwrap().0;
    for (lane, regs) in result.vgpr.iter().enumerate() {
        let (_, _, packed) = cases[lane % cases.len()];
        assert_eq!(regs[2], 0xBEEF_0000 | (packed & 0xFFFF), "lane {lane}: scalar mul");
        assert_eq!(regs[3], packed, "lane {lane}: packed mul");
        assert_eq!(regs[4], packed ^ 0x8000_8000, "lane {lane}: packed mul with negated sources");
        assert_eq!(regs[5], 0xCAFE_0000 | ((packed ^ 0x8000) & 0xFFFF), "lane {lane}: scalar mul with negated source");
    }
}

#[test]
fn gpu_packed_math_dots_movrel() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_PK_ADD_F16", "ENC_VOP3P", &[("VDST", 2), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        // lo = src0.hi * src1.lo, hi = -(src0.lo * src1.hi)
        ("V_PK_MUL_F16", "ENC_VOP3P", &[("VDST", 3), ("SRC0", V), ("SRC1", V + 1), ("OP_SEL", 1), ("OP_SEL_HI", 2), ("NEG_HI", 1)], None),
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 4), ("SRC0", V), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        ("V_DOT4_U32_U8", "ENC_VOP3P", &[("VDST", 6), ("SRC0", V + 7), ("SRC1", V + 8), ("SRC2", V + 9), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        ("V_DOT4_I32_I8", "ENC_VOP3P", &[("VDST", 11), ("SRC0", V + 7), ("SRC1", V + 12), ("SRC2", V + 9), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        ("V_PK_FMAC_F16", "ENC_VOP2", &[("VDST", 13), ("SRC0", V), ("VSRC1", 1)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 131)], None), // m0 = 3
        ("V_MOVRELS_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 20)], None), // v10 = v23
        ("V_MOVRELD_B32", "ENC_VOP1", &[("VDST", 30), ("SRC0", V + 9)], None), // v33 = v9
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 40), ("SRC0", V + 33)], None),
    ]);
    let h = half_bits;
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = h(1.5) | h(-2.0) << 16;
        r[1] = h(2.25) | h(0.5) << 16;
        r[5] = f(10.0);
        r[7] = 0x0102_0304;
        r[8] = 0x0506_0708;
        r[9] = l as u32;
        r[12] = 0xFF06_0708; // -1, 6, 7, 8
        r[13] = h(1.0) | h(2.0) << 16;
        for k in 0..8 {
            r[20 + k] = 100 + k as u32;
        }
        r[33] = 0xDEAD;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        assert_eq!(v[2], h(3.75) | h(-1.5) << 16, "lane {l} v_pk_add_f16");
        assert_eq!(v[3], h(-4.5) | h(-0.75) << 16, "lane {l} v_pk_mul_f16 op_sel / neg_hi");
        assert_eq!(f32::from_bits(v[4]), 12.375, "lane {l} v_dot2_f32_f16");
        assert_eq!(v[6], 70 + l as u32, "lane {l} v_dot4_u32_u8");
        assert_eq!(v[11] as i32, 4 * 8 + 3 * 7 + 2 * 6 - 1 + l as i32, "lane {l} v_dot4_i32_i8 (bytes from the low end)");
        assert_eq!(v[13], h(1.0 + 1.5 * 2.25) | h(2.0 - 2.0 * 0.5) << 16, "lane {l} v_pk_fmac_f16");
        assert_eq!(v[10], 103, "lane {l} v_movrels_b32");
        assert_eq!(v[40], l as u32, "lane {l} v_movreld_b32");
    }
}

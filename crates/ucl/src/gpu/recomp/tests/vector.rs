use super::*;

#[test]
fn gpu_valu_float_and_int() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V + 1), ("VSRC1", 2)], None),
        ("V_MUL_LEGACY_F32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 128), ("VSRC1", 3)], None), // 0 * inf = 0
        ("V_FMA_F32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 1), ("SRC1", 244), ("SRC2", 243)], None), // v1*2-1
        ("V_MAC_F32", "ENC_VOP2", &[("VDST", 13), ("SRC0", V + 1), ("VSRC1", 2)], None), // v13 += v1*v2
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 14), ("SRC0", V + 4), ("VSRC1", 5)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 132), ("VSRC1", 4)], None), // v4 << 4
        ("V_BFE_U32", "ENC_VOP3", &[("VDST", 16), ("SRC0", V + 6), ("SRC1", 136), ("SRC2", 132)], None), // bits 8..11
        ("V_CVT_F32_UBYTE1", "ENC_VOP1", &[("VDST", 17), ("SRC0", V + 6)], None),
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 18), ("SRC0", 193), ("SRC1", 128)], None), // lane index (low half)
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 18), ("SRC0", 193), ("SRC1", V + 18)], None), // + high half
        ("V_MED3_F32", "ENC_VOP3", &[("VDST", 19), ("SRC0", V + 1), ("SRC1", 128), ("SRC2", 242)], None), // clamp to [0,1]
        ("V_ADD_F32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 1), ("SRC1", V + 2), ("NEG", 1), ("OMOD", 1)], None), // (-v1 + v2) * 2
    ]);
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = f(l as f32 * 0.25);
        r[2] = f(1.5);
        r[3] = f(f32::INFINITY);
        r[4] = l as u32;
        r[5] = 1000;
        r[6] = 0x0000_AB00 | l as u32;
        r[13] = f(10.0);
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        let v = &r.vgpr[l];
        let x = l as f32 * 0.25;
        let fl = |i: usize| f32::from_bits(v[i]);
        assert_eq!(fl(10), x + 1.5, "lane {l} v_add_f32");
        assert_eq!(v[11], 0, "lane {l} v_mul_legacy_f32 0*inf");
        assert_eq!(fl(12), x * 2.0 - 1.0, "lane {l} v_fma_f32");
        assert_eq!(fl(13), 10.0 + x * 1.5, "lane {l} v_mac_f32");
        assert_eq!(v[14], l as u32 + 1000, "lane {l} v_add_nc_u32");
        assert_eq!(v[15], (l as u32) << 4, "lane {l} v_lshlrev_b32");
        assert_eq!(v[16], 0xB, "lane {l} v_bfe_u32");
        assert_eq!(fl(17), 0xAB as f32, "lane {l} v_cvt_f32_ubyte1");
        assert_eq!(v[18], l as u32, "lane {l} v_mbcnt");
        assert_eq!(fl(19), x.clamp(0.0, 1.0), "lane {l} v_med3_f32");
        assert_eq!(fl(20), (1.5 - x) * 2.0, "lane {l} VOP3 neg+omod");
    }
}

/// `v_mullit_f32` and `v_cvt_off_f32_i4` against values read from RDNA2 hardware (gfx1036,
/// native wave64): (S0, S1, S2, result) and (S0, result). Rows with a NaN S0 (its payload bits differ
/// between hosts) or a denormal operand or result (flushed in the kernel's float mode) are left out.
const MULLIT_RDNA2: [[u32; 4]; 41] = [
    [0x40200000, 0x00000000, 0x3f800000, 0x00000000],
    [0x40200000, 0x0da24260, 0x3f800000, 0x0e4ad2f8],
    [0x40200000, 0x3f800000, 0x3f800000, 0x40200000],
    [0x40200000, 0x40200000, 0x3f800000, 0x40c80000],
    [0x40200000, 0x40400000, 0x3f800000, 0x40f00000],
    [0x40200000, 0x7149f2ca, 0x3f800000, 0x71fc6f7c],
    [0x40200000, 0x7f7fffff, 0x3f800000, 0x7f800000],
    [0x40200000, 0x7f800000, 0x3f800000, 0x7f800000],
    [0x40200000, 0x7fa00000, 0x3f800000, 0xff7fffff],
    [0x40200000, 0x7fc00000, 0x3f800000, 0xff7fffff],
    [0x40200000, 0x80000000, 0x3f800000, 0x00000000],
    [0x40200000, 0xbf000000, 0x3f800000, 0xbfa00000],
    [0x40200000, 0xbf800000, 0x3f800000, 0xc0200000],
    [0x40200000, 0xc0400000, 0x3f800000, 0xc0f00000],
    [0x40200000, 0xff7fffff, 0x3f800000, 0xff7fffff],
    [0x40200000, 0xff800000, 0x3f800000, 0xff7fffff],
    [0x40200000, 0x40400000, 0x00000000, 0xff7fffff],
    [0x40200000, 0x40400000, 0x0da24260, 0x40f00000],
    [0x40200000, 0x40400000, 0x7f800000, 0x40f00000],
    [0x40200000, 0x40400000, 0x7fc00000, 0xff7fffff],
    [0x40200000, 0x40400000, 0x80000000, 0xff7fffff],
    [0x40200000, 0x40400000, 0xbf800000, 0xff7fffff],
    [0x40200000, 0x40400000, 0xff800000, 0xff7fffff],
    [0x00000000, 0x40400000, 0x3f800000, 0x00000000],
    [0x0da24260, 0x40400000, 0x3f800000, 0x0e736390],
    [0x3f800000, 0x40400000, 0x3f800000, 0x40400000],
    [0x40400000, 0x40400000, 0x3f800000, 0x41100000],
    [0x7149f2ca, 0x40400000, 0x3f800000, 0x72177618],
    [0x7f7fffff, 0x40400000, 0x3f800000, 0x7f800000],
    [0x7f800000, 0x40400000, 0x3f800000, 0x7f800000],
    [0x80000000, 0x40400000, 0x3f800000, 0x00000000],
    [0xbf000000, 0x40400000, 0x3f800000, 0xbfc00000],
    [0xbf800000, 0x40400000, 0x3f800000, 0xc0400000],
    [0xc0400000, 0x40400000, 0x3f800000, 0xc1100000],
    [0xff7fffff, 0x40400000, 0x3f800000, 0xff800000],
    [0xff800000, 0x40400000, 0x3f800000, 0xff800000],
    [0x00000000, 0x7f800000, 0x3f800000, 0x00000000],
    [0x00000000, 0xbf800000, 0x3f800000, 0x00000000],
    [0x00000000, 0x80000000, 0x3f800000, 0x00000000],
    [0x00000000, 0xff800000, 0x3f800000, 0xff7fffff],
    [0x7f800000, 0xbf800000, 0x3f800000, 0xff800000],
];
const CVT_OFF_RDNA2: [[u32; 2]; 64] = [
    [0x00000000, 0x00000000],
    [0x00000001, 0x3d800000],
    [0x00000002, 0x3e000000],
    [0x00000003, 0x3e400000],
    [0x00000004, 0x3e800000],
    [0x00000005, 0x3ea00000],
    [0x00000006, 0x3ec00000],
    [0x00000007, 0x3ee00000],
    [0x00000008, 0xbf000000],
    [0x00000009, 0xbee00000],
    [0x0000000a, 0xbec00000],
    [0x0000000b, 0xbea00000],
    [0x0000000c, 0xbe800000],
    [0x0000000d, 0xbe400000],
    [0x0000000e, 0xbe000000],
    [0x0000000f, 0xbd800000],
    [0x00000010, 0x00000000],
    [0x00000011, 0x3d800000],
    [0x00000012, 0x3e000000],
    [0x00000013, 0x3e400000],
    [0x00000014, 0x3e800000],
    [0x00000015, 0x3ea00000],
    [0x00000016, 0x3ec00000],
    [0x00000017, 0x3ee00000],
    [0x00000018, 0xbf000000],
    [0x00000019, 0xbee00000],
    [0x0000001a, 0xbec00000],
    [0x0000001b, 0xbea00000],
    [0x0000001c, 0xbe800000],
    [0x0000001d, 0xbe400000],
    [0x0000001e, 0xbe000000],
    [0x0000001f, 0xbd800000],
    [0x0abcd020, 0x00000000],
    [0x0abcd021, 0x3d800000],
    [0x0abcd022, 0x3e000000],
    [0x0abcd023, 0x3e400000],
    [0x0abcd024, 0x3e800000],
    [0x0abcd025, 0x3ea00000],
    [0x0abcd026, 0x3ec00000],
    [0x0abcd027, 0x3ee00000],
    [0x0abcd028, 0xbf000000],
    [0x0abcd029, 0xbee00000],
    [0x0abcd02a, 0xbec00000],
    [0x0abcd02b, 0xbea00000],
    [0x0abcd02c, 0xbe800000],
    [0x0abcd02d, 0xbe400000],
    [0x0abcd02e, 0xbe000000],
    [0x0abcd02f, 0xbd800000],
    [0x0abcd030, 0x00000000],
    [0x0abcd031, 0x3d800000],
    [0x0abcd032, 0x3e000000],
    [0x0abcd033, 0x3e400000],
    [0x0abcd034, 0x3e800000],
    [0x0abcd035, 0x3ea00000],
    [0x0abcd036, 0x3ec00000],
    [0x0abcd037, 0x3ee00000],
    [0x0abcd038, 0xbf000000],
    [0x0abcd039, 0xbee00000],
    [0x0abcd03a, 0xbec00000],
    [0x0abcd03b, 0xbea00000],
    [0x0abcd03c, 0xbe800000],
    [0x0abcd03d, 0xbe400000],
    [0x0abcd03e, 0xbe000000],
    [0x0abcd03f, 0xbd800000],
];

#[test]
fn gpu_mullit_and_cvt_off_match_rdna2() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_MULLIT_F32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3)], None),
        ("V_CVT_OFF_F32_I4", "ENC_VOP1", &[("VDST", 11), ("SRC0", V + 4)], None),
    ]);
    let wave64 = true;
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().take(64).enumerate() {
        let m = MULLIT_RDNA2[l % MULLIT_RDNA2.len()];
        (r[1], r[2], r[3]) = (m[0], m[1], m[2]);
        r[4] = CVT_OFF_RDNA2[l][0];
    }
    for direct in [false, true] {
        let dxil = if direct {
            let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: !gpu_waves().contains(&true), mem_windows: 1, sampler_base: 0 };
            crate::gpu::dxil::kernel::translate(&code, o).unwrap_or_else(|e| panic!("direct DXIL: {e}"))
        } else {
            let t = translate(&code, &Options { wave64, split_wave64: !gpu_waves().contains(&true), ..Default::default() }).unwrap();
            assert!(t.complete(), "{:?}
{}", t.unsupported_why, t.hlsl);
            super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}
{}", t.hlsl))
        };
        let r = runner::run(&dxil, &st, &[]).unwrap();
        for l in 0..64 {
            let m = MULLIT_RDNA2[l % MULLIT_RDNA2.len()];
            assert_eq!(r.vgpr[l][10], m[3], "direct={direct} lane {l}: v_mullit_f32({:#010x}, {:#010x}, {:#010x})", m[0], m[1], m[2]);
            assert_eq!(r.vgpr[l][11], CVT_OFF_RDNA2[l][1], "direct={direct} lane {l}: v_cvt_off_f32_i4({:#010x})", CVT_OFF_RDNA2[l][0]);
        }
    }
}

/// Output modifiers each instruction kind applies: omod on f64 (clamp stays in double
/// precision) and on the f64 → f32 / f32 → f16 conversions, and the integer clamp (saturation) of the
/// unsigned adds, the packed 16-bit adds and the integer dot products.
#[test]
fn gpu_clamp_and_omod_per_instruction() {
    if !gpu_ready() {
        return;
    }
    let p = |name: &'static str, f: &'static [(&'static str, u64)]| (name, "ENC_VOP3P", f, None);
    let v = |name: &'static str, f: &'static [(&'static str, u64)]| (name, "ENC_VOP3", f, None);
    let code = prog(&[
        // f64: v[1:2] = 0.1, v[3:4] = 0.2, v[5:6] = 1.25
        v("V_ADD_F64", &[("VDST", 10), ("SRC0", V + 1), ("SRC1", V + 3), ("CLAMP", 1)]),
        v("V_ADD_F64", &[("VDST", 12), ("SRC0", V + 1), ("SRC1", V + 3), ("OMOD", 1)]),
        v("V_ADD_F64", &[("VDST", 14), ("SRC0", V + 5), ("SRC1", V + 1), ("CLAMP", 1)]),
        v("V_CVT_F32_F64", &[("VDST", 16), ("SRC0", V + 5), ("CLAMP", 1)]),
        v("V_CVT_F32_F64", &[("VDST", 17), ("SRC0", V + 5), ("OMOD", 3)]),
        // f32 → f16: v7 = 3.0
        v("V_CVT_F16_F32", &[("VDST", 18), ("SRC0", V + 7), ("CLAMP", 1)]),
        v("V_CVT_F16_F32", &[("VDST", 19), ("SRC0", V + 7), ("OMOD", 1)]),
        // unsigned: v8 = 0xFFFFFFF0, v9 = 0x20, v20 = 0x10
        v("V_ADD_NC_U32", &[("VDST", 21), ("SRC0", V + 8), ("SRC1", V + 9), ("CLAMP", 1)]),
        v("V_SUB_NC_U32", &[("VDST", 22), ("SRC0", V + 20), ("SRC1", V + 9), ("CLAMP", 1)]),
        v("V_SUBREV_NC_U32", &[("VDST", 23), ("SRC0", V + 9), ("SRC1", V + 20), ("CLAMP", 1)]),
        v("V_ADD3_U32", &[("VDST", 24), ("SRC0", V + 8), ("SRC1", V + 9), ("SRC2", V + 9), ("CLAMP", 1)]),
        v("V_ADD_NC_U32", &[("VDST", 25), ("SRC0", V + 8), ("SRC1", V + 9)]), // no clamp: wraps
        // packed 16-bit: v26 = (0xFFF0, 0x0005), v27 = (0x0020, 0x0002), v28 = (0x7FF0, 0x8010), v29 = (0x0020, 0xFFE0)
        p("V_PK_ADD_U16", &[("VDST", 30), ("SRC0", V + 26), ("SRC1", V + 27), ("OP_SEL_HI", 3), ("CLAMP", 1)]),
        p("V_PK_SUB_U16", &[("VDST", 31), ("SRC0", V + 27), ("SRC1", V + 26), ("OP_SEL_HI", 3), ("CLAMP", 1)]),
        p("V_PK_ADD_I16", &[("VDST", 32), ("SRC0", V + 28), ("SRC1", V + 29), ("OP_SEL_HI", 3), ("CLAMP", 1)]),
        // halves of src1 swapped: (0x7FF0 − (−32), −32752 − 32)
        p("V_PK_SUB_I16", &[("VDST", 33), ("SRC0", V + 28), ("SRC1", V + 29), ("OP_SEL", 2), ("OP_SEL_HI", 1), ("CLAMP", 1)]),
        p("V_PK_MAD_U16", &[("VDST", 34), ("SRC0", V + 26), ("SRC1", V + 27), ("SRC2", V + 27), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("CLAMP", 1)]),
        p("V_PK_MAD_I16", &[("VDST", 35), ("SRC0", V + 28), ("SRC1", V + 27), ("SRC2", V + 29), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1), ("CLAMP", 1)]),
        p("V_PK_ADD_U16", &[("VDST", 36), ("SRC0", V + 26), ("SRC1", V + 27), ("OP_SEL_HI", 3)]), // no clamp: wraps
        // dot products: v37 = 0x7F7F7F7F, v38 = 0xFFFFFFFF, v39 = 0x7FFFFFF0, v40 = 0x80000010
        p("V_DOT4_I32_I8", &[("VDST", 41), ("SRC0", V + 37), ("SRC1", V + 37), ("SRC2", V + 39), ("CLAMP", 1)]),
        p("V_DOT4_I32_I8", &[("VDST", 42), ("SRC0", V + 37), ("SRC1", V + 38), ("SRC2", V + 40), ("CLAMP", 1)]),
        p("V_DOT4_U32_U8", &[("VDST", 43), ("SRC0", V + 38), ("SRC1", V + 38), ("SRC2", V + 8), ("CLAMP", 1)]),
        p("V_DOT8_I32_I4", &[("VDST", 44), ("SRC0", V + 37), ("SRC1", V + 37), ("SRC2", V + 39), ("CLAMP", 1)]),
        p("V_DOT8_U32_U4", &[("VDST", 45), ("SRC0", V + 38), ("SRC1", V + 38), ("SRC2", V + 8), ("CLAMP", 1)]),
        p("V_DOT2_I32_I16", &[("VDST", 46), ("SRC0", V + 28), ("SRC1", V + 28), ("SRC2", V + 39), ("OP_SEL_HI", 3), ("CLAMP", 1)]),
        p("V_DOT2_U32_U16", &[("VDST", 47), ("SRC0", V + 26), ("SRC1", V + 26), ("SRC2", V + 8), ("OP_SEL_HI", 3), ("CLAMP", 1)]),
        p("V_DOT4_I32_I8", &[("VDST", 48), ("SRC0", V + 37), ("SRC1", V + 37), ("SRC2", V + 39), ("OP_SEL_HI", 3)]), // no clamp: wraps
    ]);
    let d = |x: f64, r: &mut [u32], i: usize| {
        r[i] = x.to_bits() as u32;
        r[i + 1] = (x.to_bits() >> 32) as u32;
    };
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        d(0.1, r, 1);
        d(0.2, r, 3);
        d(1.25, r, 5);
        r[7] = f(3.0);
        r[8] = 0xFFFF_FFF0;
        r[9] = 0x20;
        r[20] = 0x10;
        r[26] = 0x0005_FFF0;
        r[27] = 0x0002_0020;
        r[28] = 0x8010_7FF0;
        r[29] = 0xFFE0_0020;
        r[37] = 0x7F7F_7F7F;
        r[38] = 0xFFFF_FFFF;
        r[39] = 0x7FFF_FFF0;
        r[40] = 0x8000_0010;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    let d64 = |v: &[u32], i: usize| f64::from_bits(v[i] as u64 | (v[i + 1] as u64) << 32);
    for l in 0..64 {
        let v = &r.vgpr[l];
        assert_eq!(d64(v, 10), 0.1 + 0.2, "lane {l} v_add_f64 clamp keeps double precision");
        assert_eq!(d64(v, 12), (0.1 + 0.2) * 2.0, "lane {l} v_add_f64 omod *2");
        assert_eq!(d64(v, 14), 1.0, "lane {l} v_add_f64 clamp");
        assert_eq!(f32::from_bits(v[16]), 1.0, "lane {l} v_cvt_f32_f64 clamp");
        assert_eq!(f32::from_bits(v[17]), 0.625, "lane {l} v_cvt_f32_f64 omod /2");
        assert_eq!(v[18] & 0xFFFF, 0x3C00, "lane {l} v_cvt_f16_f32 clamp");
        assert_eq!(v[19] & 0xFFFF, 0x4600, "lane {l} v_cvt_f16_f32 omod *2");
        assert_eq!(v[21..26], [0xFFFF_FFFF, 0, 0, 0xFFFF_FFFF, 0x10], "lane {l} add / sub / subrev / add3 u32 clamp, add without");
        assert_eq!(v[30], 0x0007_FFFF, "lane {l} v_pk_add_u16 clamp");
        assert_eq!(v[31], 0x0000_0000, "lane {l} v_pk_sub_u16 clamp");
        assert_eq!(v[32], 0x8000_7FFF, "lane {l} v_pk_add_i16 clamp");
        assert_eq!(v[33], 0x8000_7FFF, "lane {l} v_pk_sub_i16 clamp");
        assert_eq!(v[34], 0x000C_FFFF, "lane {l} v_pk_mad_u16 clamp");
        assert_eq!(v[35], 0x8000_7FFF, "lane {l} v_pk_mad_i16 clamp");
        assert_eq!(v[36], 0x0007_0010, "lane {l} v_pk_add_u16 without clamp");
        assert_eq!(v[41], 0x7FFF_FFFF, "lane {l} v_dot4_i32_i8 clamp high");
        assert_eq!(v[42], 0x8000_0000, "lane {l} v_dot4_i32_i8 clamp low");
        assert_eq!(v[43], 0xFFFF_FFFF, "lane {l} v_dot4_u32_u8 clamp");
        assert_eq!(v[44], 0x7FFF_FFFF, "lane {l} v_dot8_i32_i4 clamp");
        assert_eq!(v[45], 0xFFFF_FFFF, "lane {l} v_dot8_u32_u4 clamp");
        assert_eq!(v[46], 0x7FFF_FFFF, "lane {l} v_dot2_i32_i16 clamp");
        assert_eq!(v[47], 0xFFFF_FFFF, "lane {l} v_dot2_u32_u16 clamp");
        assert_eq!(v[48], 0x7FFF_FFF0u32.wrapping_add(4 * 127 * 127), "lane {l} v_dot4_i32_i8 without clamp");
    }
}

#[test]
fn gpu_bench_really_runs() {
    if !gpu_ready() {
        return;
    }
    println!("GPU: {} / DXC: {}", runner::adapter().unwrap(), super::super::dxc::location().unwrap().display());
    // v1 = lane * 3 must differ per lane – proves the kernel ran on the GPU, per lane
    let code = prog(&[("V_MUL_U32_U24", "ENC_VOP2", &[("VDST", 1), ("SRC0", 131), ("VSRC1", 0)], None)]);
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = l as u32;
        r[1] = 0xDEAD;
    }
    // EXEC = only even lanes
    st.sgpr[126] = 0x5555_5555;
    st.sgpr[127] = 0x5555_5555;
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        let want = if l % 2 == 0 { 3 * l as u32 } else { 0xDEAD };
        assert_eq!(r.vgpr[l][1], want, "lane {l}");
    }
    assert_eq!((r.sgpr[126], r.sgpr[127]), (0x5555_5555, 0x5555_5555));
}

#[test]
fn gpu_scalar_loop_and_scc() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None),             // 0: s0 = 0
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 138)], None),             // 4: s1 = 10
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 1)], None),  // 8: loop: s0 += s1
        ("S_SUB_U32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 129)], None), // 12: s1 -= 1
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 1), ("SSRC1", 128)], None),         // 16
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFC)], None),                 // 20: → 8
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 0)], None),                // v1 = s0
        // SCC rules
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 255), ("SSRC1", 130)], Some(0xFFFF_FFFF)), // carry
        ("S_ADDC_U32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 128), ("SSRC1", 128)], None),             // 0+0+carry
        ("S_ADD_I32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 255), ("SSRC1", 129)], Some(0x7FFF_FFFF)), // overflow
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 5), ("SSRC0", 135), ("SSRC1", 136)], None),           // scc ? 7 : 8
        ("S_BFE_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 255), ("SSRC1", 20)], Some(0x00AB_CD00)), // s20 = (8 << 16) | 8
        ("S_FF1_I32_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 255)], Some(0x0000_0100)),
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 126)], None), // popcount(exec)
        ("S_LSHL_B64", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 255), ("SSRC1", 160)], Some(0x0000_0003)), // 3 << 32
        ("S_MUL_I32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 193), ("SSRC1", 255)], Some(1234)),  // -1 * 1234
        ("S_BFE_U64", "ENC_SOP2", &[("SDST", 14), ("SSRC0", 24), ("SSRC1", 22)], None),
        ("S_BFE_I64", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 24), ("SSRC1", 23)], None),
        ("S_BITCMP1_B64", "ENC_SOPC", &[("SSRC0", 24), ("SSRC1", 26)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 27), ("SSRC0", 135), ("SSRC1", 136)], None),
        ("S_BITCMP0_B64", "ENC_SOPC", &[("SSRC0", 24), ("SSRC1", 28)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 29), ("SSRC0", 135), ("SSRC1", 136)], None),
        ("S_BCNT0_I32_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 24)], None),
        ("S_FF0_I32_B64", "ENC_SOP1", &[("SDST", 35), ("SSRC0", 24)], None),
        ("S_FLBIT_I32_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 24)], None),
        ("S_BITSET1_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 32)], None),
        ("S_BITSET0_B64", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 33)], None),
        ("S_FLBIT_I32", "ENC_SOP1", &[("SDST", 37), ("SSRC0", 24)], None),
        ("S_FLBIT_I32_I64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 24)], None),
        ("S_FLBIT_I32", "ENC_SOP1", &[("SDST", 39), ("SSRC0", 128)], None),       // 0: nothing differs from the sign
        ("S_FLBIT_I32", "ENC_SOP1", &[("SDST", 40), ("SSRC0", 193)], None),       // -1: all bits are the sign
        ("S_FLBIT_I32_I64", "ENC_SOP1", &[("SDST", 41), ("SSRC0", 44)], None),    // high half 0 → scan the low half
        ("S_FLBIT_I32_I64", "ENC_SOP1", &[("SDST", 42), ("SSRC0", 46)], None),    // negative, ~high = 0 → scan the low half
        ("S_FLBIT_I32_I64", "ENC_SOP1", &[("SDST", 43), ("SSRC0", 128)], None),   // 0 → all bits equal the sign
    ]);
    let mut st = KernelState::default();
    st.sgpr[20] = (8 << 16) | 8;
    st.sgpr[22] = (20 << 16) | 12;
    st.sgpr[23] = (4 << 16) | 60;
    st.sgpr[24] = 0x7654_3210;
    st.sgpr[25] = 0xFEDC_BA98;
    st.sgpr[26] = 63;
    st.sgpr[28] = 0;
    st.sgpr[30] = 1 << 4;
    st.sgpr[31] = 0;
    st.sgpr[32] = 36;
    st.sgpr[33] = 4;
    st.sgpr[44] = 0x8000;                                                        // s[44:45] = 0x0000_0000_0000_8000
    st.sgpr[45] = 0;
    st.sgpr[46] = 0x8000_0000;                                                   // s[46:47] = 0xFFFF_FFFF_8000_0000
    st.sgpr[47] = 0xFFFF_FFFF;
    let r = runner::run_code(&code, &st, &[]).unwrap();
    assert_eq!(r.sgpr[0], 55, "loop");
    assert!(r.vgpr.iter().all(|v| v[1] == 55));
    assert_eq!(r.sgpr[2], 1, "s_add_u32 wraps");
    assert_eq!(r.sgpr[3], 1, "s_addc_u32 uses the carry");
    assert_eq!(r.sgpr[4], 0x8000_0000, "s_add_i32");
    assert_eq!(r.sgpr[5], 7, "s_cselect after signed overflow → scc=1");
    assert_eq!(r.sgpr[6], 0xCD, "s_bfe_u32");
    assert_eq!(r.sgpr[7], 8, "s_ff1");
    assert_eq!(r.sgpr[8], 64, "s_bcnt1 exec");
    assert_eq!((r.sgpr[10], r.sgpr[11]), (0, 3), "s_lshl_b64");
    assert_eq!(r.sgpr[12] as i32, -1234, "s_mul_i32");
    assert_eq!((r.sgpr[14], r.sgpr[15]), (0x0007_6543, 0), "s_bfe_u64");
    assert_eq!((r.sgpr[16], r.sgpr[17]), (u32::MAX, u32::MAX), "s_bfe_i64 sign extension");
    assert_eq!((r.sgpr[27], r.sgpr[29]), (7, 7), "s_bitcmp1/0_b64");
    assert_eq!((r.sgpr[34], r.sgpr[35], r.sgpr[36]), (32, 0, 0), "s_bcnt0/ff0/flbit 64");
    assert_eq!((r.sgpr[30], r.sgpr[31]), (0, 1 << 4), "s_bitset1/0_b64");
    assert_eq!((r.sgpr[37], r.sgpr[38]), (1, 7), "signed scalar leading-bit scans");
    assert_eq!((r.sgpr[39], r.sgpr[40]), (u32::MAX, u32::MAX), "flbit: nothing differs from the sign");
    assert_eq!((r.sgpr[41], r.sgpr[42], r.sgpr[43]), (48, 33, u32::MAX), "flbit_i64 high-then-low scan");
}

#[test]
fn gpu_divergence_through_exec() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 160), ("VSRC1", 0)], None), // vcc = 32 > lane
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 106)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 129)], None), // lanes 0..31: 1
        ("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 2)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 130)], None), // lanes 32..63: 2
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 2)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 128), ("VSRC1", 3)], None), // vcc ? v3 : 0
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 3)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V), ("SRC1", 255)], Some(45)),
        // nobody matches: exec = 0 → the block is skipped
        ("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 0)], Some(1000)), // 36: (literal: 8 bytes)
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),                    // 44 → 56
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 192)], None), // 48 (skipped)
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 129)], None),             // 52 (skipped)
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None),           // 56: exec = -1
        ("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 8), ("SDST", 20), ("SRC0", V + 9), ("SRC1", 255)], Some(0x8000_0000)),
    ]);
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = l as u32;
        r[3] = 7 + l as u32;
        r[6] = 0x66;
        r[9] = if l % 4 == 0 { 0x8000_0000 } else { 1 };
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        assert_eq!(r.vgpr[l][1], if l < 32 { 1 } else { 2 }, "lane {l} masked writes");
        assert_eq!(r.vgpr[l][2], if l < 32 { 7 + l as u32 } else { 0 }, "lane {l} cndmask");
        assert_eq!(r.vgpr[l][6], 0x66, "lane {l}: skipped block must not run");
    }
    assert_eq!((r.sgpr[2], r.sgpr[3]), (u32::MAX, u32::MAX), "saved exec");
    assert_eq!((r.sgpr[106], r.sgpr[107]), (u32::MAX, 0), "vcc from v_cmp");
    assert_eq!(r.sgpr[4], 7, "readfirstlane");
    assert_eq!(r.sgpr[5], 45, "readlane 45");
    assert_eq!(r.sgpr[7], 0, "scalar code in the skipped block");
    assert_eq!((r.sgpr[126], r.sgpr[127]), (u32::MAX, u32::MAX));
    assert_eq!((r.sgpr[20], r.sgpr[21]), (0x1111_1111, 0x1111_1111), "carry mask of v_add_co_u32");
}

#[test]
fn gpu_memory_and_exports() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("S_LOAD_DWORDX2", "ENC_SMEM", &[("SDATA", 8), ("SBASE", 0), ("OFFSET", 0x10), ("SOFFSET", 125)], None),
        ("S_BUFFER_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 10), ("SBASE", 6), ("OFFSET", 4), ("SOFFSET", 125)], None),
        ("S_BUFFER_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 11), ("SBASE", 6), ("OFFSET", 0x400), ("SOFFSET", 125)], None), // out of range
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 3), ("VADDR", 0), ("SRSRC", 3), ("SOFFSET", 128), ("OFFSET", 8), ("OFFEN", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 8)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 3), ("VSRC1", 4), ("VSRC2", 0), ("VSRC3", 0), ("DONE", 1)], None),
        ("V_CVT_PKRTZ_F16_F32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 242), ("VSRC1", 6)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0x3), ("VSRC0", 5), ("VSRC1", 5), ("COMPR", 1), ("DONE", 1), ("VM", 1)], None),
    ]);
    let mut mem = vec![0u32; 256];
    for (i, m) in mem.iter_mut().enumerate() {
        *m = 0x1000 + i as u32;
    }
    let mut st = KernelState::default();
    st.sgpr[0] = 0; // flat pointer
    st.sgpr[12] = 0x40; // V#: base 0x40, stride 0, 0x100 bytes
    st.sgpr[13] = 0;
    st.sgpr[14] = 0x100;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 4 * l as u32;
        r[6] = f(0.5);
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    assert_eq!((r.sgpr[8], r.sgpr[9]), (0x1004, 0x1005), "s_load_dwordx2");
    assert_eq!(r.sgpr[10], 0x1000 + 0x44 / 4, "s_buffer_load_dword");
    assert_eq!(r.sgpr[11], 0, "s_buffer_load out of range → 0");
    for l in 0..64 {
        let want = if 8 + 4 * l < 0x100 { 0x1000 + (0x40 + 8 + 4 * l as u32) / 4 } else { 0 };
        assert_eq!(r.vgpr[l][3], want, "lane {l} buffer_load_dword offen");
        assert_eq!(r.export(12, l, 0), want, "lane {l} pos0.x");
        assert_eq!(r.export(12, l, 1), 0x1004, "lane {l} pos0.y");
        assert_eq!(r.export(12, l, 2), 4 * l as u32, "lane {l} pos0.z");
        assert_eq!((r.export(0, l, 0), r.export(0, l, 1)), (0x3C00, 0x3800), "lane {l} mrt0 compr (1.0, 0.5)");
    }
}

#[test]
fn gpu_ldexp_f32() {
    for wave64 in gpu_waves() {
        let p = prog(&[("V_LDEXP_F32", "ENC_VOP3", &[("VDST", 4), ("SRC0", V), ("SRC1", V + 1)], None)]);
        const CASES: [(u32, i32, u32); 15] = [
            (1e30f32.to_bits(), -150, 1e30f32.to_bits() - (150 << 23)),
            (0.5f32.to_bits(), 128, 0x7F00_0000),            // 2^127
            (2.0f32.to_bits(), -127, 0x0080_0000),           // 2^-126 (min normal)
            (0.0f32.to_bits(), 200, 0x0000_0000),            // +0 stays +0
            (0x8000_0000, 200, 0x8000_0000),                 // -0 stays -0
            (f32::INFINITY.to_bits(), -200, 0x7F80_0000),    // +inf stays +inf
            (f32::NEG_INFINITY.to_bits(), -200, 0xFF80_0000),// -inf stays -inf
            (0x7FC0_1234, 10, 0x7FC0_1234),                  // NaN stays NaN
            (1.0f32.to_bits(), -149, 0x0000_0001),           // min subnormal
            (1.0f32.to_bits(), -150, 0x0000_0000),           // tie to even -> 0
            (1.5f32.to_bits(), -149, 0x0000_0002),           // tie to even -> 2
            (0x0000_0001, 149, 1.0f32.to_bits()),            // subnormal input -> 1.0
            (0x0000_0001, 276, 0x7F00_0000),                 // subnormal input -> 2^127
            (1.0f32.to_bits(), i32::MAX, 0x7F80_0000),       // overflow to +inf
            ((-1.0f32).to_bits(), i32::MIN, 0x8000_0000),    // underflow to -0
        ];
        let mut st = KernelState::default();
        for (l, r) in st.vgpr.iter_mut().enumerate() {
            let (x, n, _) = CASES[l % CASES.len()];
            (r[0], r[1]) = (x, n as u32);
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            let (x, n, want) = CASES[l % CASES.len()];
            let got = v[4];
            let both_nan = f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan();
            assert!(
                got == want || both_nan,
                "wave{lanes} lane {l} v_ldexp_f32({x:#010x}, {n}) = {got:#010x}, want {want:#010x}"
            );
        }
    }
}

#[test]
fn gpu_f64_literal_high_word() {
    for wave64 in gpu_waves() {
        let p = prog(&[
            // 1.0 + literal(1.5 = 0x3FF8_0000_0000_0000) == 2.5
            ("V_ADD_F64", "ENC_VOP3", &[("VDST", 4), ("SRC0", V), ("SRC1", 255)], Some(0x3FF8_0000)),
            // compare result against literal(2.5 = 0x4004_0000_0000_0000)
            ("V_CMP_EQ_F64", "ENC_VOP3", &[("VDST", 0), ("SRC0", V + 4), ("SRC1", 255)], Some(0x4004_0000)),
            // verify integer 64-bit literal still goes in low 32 bits
            ("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 6), ("SRC1", 255)], Some(0x1234_5678)),
        ]);
        let mut st = KernelState::default();
        let one = 1.0f64.to_bits();
        for r in st.vgpr.iter_mut() {
            (r[0], r[1]) = (one as u32, (one >> 32) as u32);
            (r[6], r[7]) = (0x1234_5678, 0);
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            assert_eq!(pair(v, 4), 2.5f64, "wave{lanes} lane {l} v_add_f64 literal");
        }
        let expected_hi = if wave64 { u32::MAX } else { 0 };
        assert_eq!((r.sgpr[0], r.sgpr[1]), (u32::MAX, expected_hi), "wave{lanes} v_cmp_eq_f64 literal");
        assert_eq!((r.sgpr[2], r.sgpr[3]), (u32::MAX, expected_hi), "wave{lanes} v_cmp_eq_u64 literal");
    }
}

#[test]
fn gpu_signed_bfe_arithmetic_shift() {
    for wave64 in gpu_waves() {
        let p = prog(&[
            // s_bfe_i64(-1, offset=8, width=64) -> -1
            ("S_BFE_I64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 4), ("SSRC1", 6)], None),
            // s_bfe_i64(0x8000_0000_0000_0000, offset=32, width=40) -> 0xFFFF_FFFF_8000_0000
            ("S_BFE_I64", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 8), ("SSRC1", 10)], None),
            // s_bfe_i32(0x8000_0000, offset=16, width=20) -> 0xFFFF_8000
            ("S_BFE_I32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 11), ("SSRC1", 13)], None),
            // v_bfe_i32(0x8000_0000, offset=16, width=20) -> 0xFFFF_8000
            ("V_BFE_I32", "ENC_VOP3", &[("VDST", 4), ("SRC0", V + 0), ("SRC1", 144), ("SRC2", 148)], None),
            // v_bfe_i32(0x0000_8000, offset=0, width=16) -> 0xFFFF_8000 (o + w < 32)
            ("V_BFE_I32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 1), ("SRC1", 128), ("SRC2", 144)], None),
            // v_bfe_i32(0xFFFF_FFFF, offset=4, width=0) -> 0
            ("V_BFE_I32", "ENC_VOP3", &[("VDST", 6), ("SRC0", V + 2), ("SRC1", 132), ("SRC2", 128)], None),
        ]);
        let mut st = KernelState::default();
        (st.sgpr[4], st.sgpr[5]) = (u32::MAX, u32::MAX);
        st.sgpr[6] = (64 << 16) | 8;
        (st.sgpr[8], st.sgpr[9]) = (0, 0x8000_0000);
        st.sgpr[10] = (40 << 16) | 32;
        st.sgpr[11] = 0x8000_0000;
        st.sgpr[13] = (20 << 16) | 16;
        for r in st.vgpr.iter_mut() {
            r[0] = 0x8000_0000;
            r[1] = 0x0000_8000;
            r[2] = u32::MAX;
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        assert_eq!((r.sgpr[0], r.sgpr[1]), (u32::MAX, u32::MAX), "wave{lanes} s_bfe_i64(-1, 8, 64)");
        assert_eq!((r.sgpr[2], r.sgpr[3]), (0x8000_0000, u32::MAX), "wave{lanes} s_bfe_i64(i64::MIN, 32, 40)");
        assert_eq!(r.sgpr[12], 0xFFFF_8000, "wave{lanes} s_bfe_i32(i32::MIN, 16, 20)");
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            assert_eq!(v[4], 0xFFFF_8000, "wave{lanes} lane {l} v_bfe_i32(i32::MIN, 16, 20)");
            assert_eq!(v[5], 0xFFFF_8000, "wave{lanes} lane {l} v_bfe_i32(0x8000, 0, 16)");
            assert_eq!(v[6], 0, "wave{lanes} lane {l} v_bfe_i32(width=0)");
        }
    }
}

/// VOP3 abs / neg on v_lshl_add_u32 and v_add_lshl_u32 act on the source's sign bit, as on a
/// float (AnyPS5#25964: 196/196 words on gfx1036 and gfx1201). neg on src2 of a lshl_add, abs on
/// src0 of an add_lshl with a zero shift.
#[test]
fn gpu_shift_add_abs_neg_act_on_the_sign_bit() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V), ("SRC1", 130), ("SRC2", V + 1), ("NEG", 4)], None),
        ("V_ADD_LSHL_U32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 2), ("SRC1", V + 1), ("SRC2", 128), ("ABS", 1)], None),
    ]);
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        r[0] = 5;
        r[1] = 1;
        r[2] = 0x8000_0003;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    assert_eq!(r.vgpr[0][10], 0x8000_0015, "v_lshl_add_u32 5, 2, neg(1): (5 << 2) + (1 ^ 0x80000000)");
    assert_eq!(r.vgpr[0][11], 4, "v_add_lshl_u32 abs(0x80000003), 1, 0: (0x3 + 1) << 0");
}

/// VOP3 abs / neg on src1 of v_alignbit_b32 and v_alignbyte_b32 act on its bit 31, which a shift
/// brings into the result (AnyPS5#25799, gfx1036). neg on src1 = 1, shifted by 31 (bits) and by 3
/// (bytes) out of {0, src1}.
#[test]
fn gpu_align_abs_neg_act_on_the_sign_bit() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_ALIGNBIT_B32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 128), ("SRC1", V + 1), ("SRC2", 159), ("NEG", 2)], None),
        ("V_ALIGNBYTE_B32", "ENC_VOP3", &[("VDST", 11), ("SRC0", 128), ("SRC1", V + 2), ("SRC2", 131), ("NEG", 2)], None),
        ("V_ALIGNBIT_B32", "ENC_VOP3", &[("VDST", 12), ("SRC0", 128), ("SRC1", V + 3), ("SRC2", 159), ("ABS", 2)], None),
    ]);
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        r[1] = 1;
        r[2] = 0x00FF_FFFF;
        r[3] = 0x8000_0000;
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    assert_eq!(r.vgpr[0][10], 1, "v_alignbit_b32 0, neg(1), 31: bit 31 of 0x80000001");
    assert_eq!(r.vgpr[0][11], 0x80, "v_alignbyte_b32 0, neg(0x00ffffff), 3: the top byte of 0x80ffffff");
    assert_eq!(r.vgpr[0][12], 0, "v_alignbit_b32 0, abs(0x80000000), 31: bit 31 cleared");
}

#[test]
fn gpu_cmp_class_f16_preserves_snan() {
    for wave64 in gpu_waves() {
        let p = prog(&[
            // 0x7C01 (sNaN) tested against mask 1 << 0 (sNaN) -> true
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 0), ("SRC0", V + 0), ("SRC1", 129)], None),
            // 0x7C01 (sNaN) tested against mask 1 << 1 (qNaN) -> false
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 0), ("SRC1", 130)], None),
            // 0x7E01 (qNaN) tested against mask 1 << 0 (sNaN) -> false
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", V + 1), ("SRC1", 129)], None),
            // 0x7E01 (qNaN) tested against mask 1 << 1 (qNaN) -> true
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 6), ("SRC0", V + 1), ("SRC1", 130)], None),
            // 0xBC00 (-1.0) with ABS tested against mask 1 << 8 (+normal) -> true
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", 255), ("ABS", 1)], Some(1 << 8)),
            // 0xBC00 (-1.0) with NEG tested against mask 1 << 8 (+normal) -> true
            ("V_CMP_CLASS_F16", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 2), ("SRC1", 255), ("NEG", 1)], Some(1 << 8)),
        ]);
        let mut st = KernelState::default();
        for r in st.vgpr.iter_mut() {
            r[0] = 0x7C01; // f16 sNaN
            r[1] = 0x7E01; // f16 qNaN
            r[2] = 0xBC00; // f16 -1.0
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        let all = (u32::MAX, if wave64 { u32::MAX } else { 0 });
        assert_eq!((r.sgpr[0], r.sgpr[1]), all, "wave{lanes} f16 sNaN matches sNaN bit");
        assert_eq!((r.sgpr[2], r.sgpr[3]), (0, 0), "wave{lanes} f16 sNaN does not match qNaN bit");
        assert_eq!((r.sgpr[4], r.sgpr[5]), (0, 0), "wave{lanes} f16 qNaN does not match sNaN bit");
        assert_eq!((r.sgpr[6], r.sgpr[7]), all, "wave{lanes} f16 qNaN matches qNaN bit");
        assert_eq!((r.sgpr[8], r.sgpr[9]), all, "wave{lanes} f16 abs(-1.0) matches +normal");
        assert_eq!((r.sgpr[10], r.sgpr[11]), all, "wave{lanes} f16 neg(-1.0) matches +normal");
    }
}

#[test]
fn wave32_src_vccz_execz_and_saveexec_b32_hlsl() {
    let w32_code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 251)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 251)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 252)], None),
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 124)], None),
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 3), ("SSRC0", 251)], None),
    ]);
    let t32 = translate(&w32_code, &Options { wave64: false, ..Default::default() }).unwrap();
    assert!(t32.complete(), "{:?}", t32.unsupported_why);
    assert!(t32.hlsl.contains("(uint)(vcc_lo == 0u)"), "{}", t32.hlsl);
    assert!(t32.hlsl.contains("(uint)(exec_lo == 0u)"), "{}", t32.hlsl);
    assert!(!t32.hlsl.contains("vcc_lo | vcc_hi"), "{}", t32.hlsl);
    assert!(!t32.hlsl.contains("exec_lo | exec_hi"), "{}", t32.hlsl);
    assert!(!t32.hlsl.contains("& exec_hi"), "{}", t32.hlsl);

    let w64_code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 251)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 252)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 251)], None),
    ]);
    let t64 = translate(&w64_code, &Options { wave64: true, ..Default::default() }).unwrap();
    assert!(t64.complete(), "{:?}", t64.unsupported_why);
    assert!(t64.hlsl.contains("(uint)((vcc_lo | vcc_hi) == 0u)"), "{}", t64.hlsl);
    assert!(t64.hlsl.contains("(uint)((exec_lo | exec_hi) == 0u)"), "{}", t64.hlsl);
}

#[test]
fn sdwa_f16_inline_constants_hlsl() {
    let code = prog(&[
        ("V_ADD_F16", "VOP2_VOP_SDWA", &[("VDST", 10), ("SRC0", 0xF9), ("VSRC0", 242), ("S0", 1), ("VSRC1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 5), ("DST_SEL", 6)], None),
        ("V_MUL_F16", "VOP2_VOP_SDWA", &[("VDST", 11), ("SRC0", 0xF9), ("VSRC0", 1), ("VSRC1", 244), ("S1", 1), ("SRC0_SEL", 5), ("SRC1_SEL", 6), ("DST_SEL", 6)], None),
        ("V_CVT_F32_F16", "VOP1_VOP_SDWA", &[("VDST", 12), ("SRC0", 0xF9), ("VSRC0", 243), ("S0", 1), ("SRC0_SEL", 6), ("DST_SEL", 6)], None),
        ("V_CMP_LT_F16", "VOPC_VOP_SDWA_SDST_ENC", &[("SRC0", 0xF9), ("VSRC0", 242), ("S0", 1), ("VSRC1", 2), ("SRC0_SEL", 6), ("SRC1_SEL", 5), ("SD", 1), ("SDST", 20)], None),
    ]);
    let t = translate(&code, &Options { wave64: false, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(t.hlsl.contains("sdwa_sel(0x00003C00u"), "{}", t.hlsl);
    assert!(t.hlsl.contains("sdwa_sel(0x00004000u"), "{}", t.hlsl);
    assert!(t.hlsl.contains("sdwa_sel(0x0000BC00u"), "{}", t.hlsl);
    assert!(!t.hlsl.contains("sdwa_sel(0x3F800000u"), "{}", t.hlsl);
    assert!(!t.hlsl.contains("sdwa_sel(0x40000000u"), "{}", t.hlsl);
    assert!(!t.hlsl.contains("sdwa_sel(0xBF800000u"), "{}", t.hlsl);
    assert!(!t.hlsl.contains("uint v244"), "{}", t.hlsl);

    let int_src = prog(&[("V_CVT_F16_U16", "ENC_VOP1", &[("VDST", 13), ("SRC0", 242)], None)]);
    let t_int = translate(&int_src, &Options { wave64: false, ..Default::default() }).unwrap();
    assert!(t_int.complete(), "{:?}", t_int.unsupported_why);
    assert!(t_int.hlsl.contains("((0x3F800000u) & 0xFFFFu)"), "{}", t_int.hlsl);
    assert!(!t_int.hlsl.contains("0x00003C00u"), "{}", t_int.hlsl);
}

#[test]
fn gpu_wave32_and_wave64_src_vccz_execz() {
    if !gpu_ready() {
        return;
    }
    let code32 = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 251)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 251)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 251)], None),
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 3), ("SSRC0", 252)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 2)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 252)], None),
        ("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 124)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 126)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 5)], None),
    ]);
    let mut st32 = KernelState::default();
    st32.sgpr[106] = 0;
    st32.sgpr[107] = 0x1234_5678;
    st32.sgpr[127] = 1;
    st32.sgpr[124] = 0x0000_000F;
    let (r32, lanes32) = run_wave(&code32, &st32, false);
    assert_eq!(lanes32, 32);
    assert_eq!(r32.sgpr[0], 1, "wave32 src_vccz ignores vcc_hi");
    assert_eq!(r32.sgpr[1], 0, "wave32 src_vccz clears once vcc_lo != 0");
    assert_eq!(r32.sgpr[3], 1, "wave32 src_execz ignores exec_hi");
    assert_eq!(r32.sgpr[4], 0, "wave32 src_execz clears once exec_lo != 0");
    assert_eq!(r32.sgpr[6], 0xF, "wave32 s_and_saveexec_b32 with m0");
    for (l, v) in r32.vgpr.iter().take(32).enumerate() {
        assert_eq!(v[0], 1, "wave32 lane {l} v_mov_b32 src_vccz");
    }

    let code64 = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 251)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 107), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 251)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 251)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 2)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 252)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 7), ("SSRC0", 252)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 4)], None),
    ]);
    let mut st64 = KernelState::default();
    st64.sgpr[106] = 0;
    st64.sgpr[107] = 1;
    st64.sgpr[2] = 0;
    st64.sgpr[3] = 1;
    let r64 = runner::run_code(&code64, &st64, &[]).unwrap();
    assert_eq!(r64.sgpr[0], 0, "wave64 src_vccz checks vcc_hi");
    assert_eq!(r64.sgpr[1], 1, "wave64 src_vccz once vcc_hi == 0");
    assert_eq!((r64.sgpr[8], r64.sgpr[9]), (1, 0), "wave64 s_mov_b64 src_vccz");
    assert_eq!(r64.sgpr[6], 0, "wave64 src_execz checks exec_hi");
    assert_eq!(r64.sgpr[7], 1, "wave64 src_execz once exec_hi == 0");
}

#[test]
fn gpu_sdwa_f16_inline_constants() {
    let code = prog(&[
        ("V_ADD_F16", "VOP2_VOP_SDWA", &[("VDST", 10), ("SRC0", 0xF9), ("VSRC0", 242), ("S0", 1), ("VSRC1", 1), ("SRC0_SEL", 6), ("SRC1_SEL", 5), ("DST_SEL", 6)], None),
        ("V_MUL_F16", "VOP2_VOP_SDWA", &[("VDST", 11), ("SRC0", 0xF9), ("VSRC0", 1), ("VSRC1", 244), ("S1", 1), ("SRC0_SEL", 5), ("SRC1_SEL", 6), ("DST_SEL", 6)], None),
        ("V_CVT_F32_F16", "VOP1_VOP_SDWA", &[("VDST", 12), ("SRC0", 0xF9), ("VSRC0", 243), ("S0", 1), ("SRC0_SEL", 6), ("DST_SEL", 6)], None),
        ("V_CMP_LT_F16", "VOPC_VOP_SDWA_SDST_ENC", &[("SRC0", 0xF9), ("VSRC0", 242), ("S0", 1), ("VSRC1", 2), ("SRC0_SEL", 6), ("SRC1_SEL", 5), ("SD", 1), ("SDST", 20)], None),
        ("V_CMP_LT_F16", "VOPC_VOP_SDWA_SDST_ENC", &[("SRC0", 0xF9), ("VSRC0", 2), ("VSRC1", 242), ("S1", 1), ("SRC0_SEL", 5), ("SRC1_SEL", 6), ("SD", 1), ("SDST", 22)], None),
    ]);
    let mut st = KernelState::default();
    for r in st.vgpr.iter_mut() {
        r[1] = 0x4000_3800; // WORD_1 = 2.0h, WORD_0 = 0.5h
        r[2] = 0x3800_0000; // WORD_1 = 0.5h
    }
    for wave64 in gpu_waves() {
        let (r, lanes) = run_wave(&code, &st, wave64);
        let all = (u32::MAX, if wave64 { u32::MAX } else { 0 });
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            assert_eq!(v[10], 0x4200, "wave{lanes} lane {l} v_add_f16_sdwa 1.0 + 2.0");
            assert_eq!(v[11], 0x4400, "wave{lanes} lane {l} v_mul_f16_sdwa 2.0 * 2.0");
            assert_eq!(v[12], (-1.0f32).to_bits(), "wave{lanes} lane {l} v_cvt_f32_f16_sdwa -1.0");
        }
        assert_eq!((r.sgpr[20], r.sgpr[21]), (0, 0), "wave{lanes} v_cmp_lt_f16_sdwa 1.0 < 0.5");
        assert_eq!((r.sgpr[22], r.sgpr[23]), all, "wave{lanes} v_cmp_lt_f16_sdwa 0.5 < 1.0");
    }
}

#[test]
fn gpu_image_store_d16_sign_extends_sint() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_SINT, DXGI_FORMAT_R16G16B16A16_UINT};
    let mimg = |name: &'static str, f: &[(&str, u64)]| -> Vec<u8> { encode(name, "ENC_MIMG", f, None).unwrap() };
    let mut code = Vec::new();
    // tex0: 1x1 R16G16B16A16_SINT UAV in s[16:23] (SRSRC=4, format 70)
    // tex1: 1x1 R16G16B16A16_UINT UAV in s[24:31] (SRSRC=6, format 69)
    code.extend(mimg("IMAGE_STORE", &[("VDATA", 0), ("VADDR", 4), ("SRSRC", 4), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("D16", 1)]));
    code.extend(mimg("IMAGE_STORE", &[("VDATA", 0), ("VADDR", 4), ("SRSRC", 6), ("DMASK", 0xF), ("DIM", 1), ("UNORM", 1), ("D16", 1)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 70, 9));
    st.sgpr[24..32].copy_from_slice(&tsharp(2, 69, 9));
    let (h0, h1, h2, h3) = ((-1i16) as u16, (-1234i16) as u16, 42u16, i16::MIN as u16);
    for r in st.vgpr.iter_mut() {
        r[0] = (h0 as u32) | ((h1 as u32) << 16);
        r[1] = (h2 as u32) | ((h3 as u32) << 16);
        r[4] = 0;
        r[5] = 0;
    }
    let tex = vec![
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R16G16B16A16_SINT, width: 1, height: 1, depth: 1, texel_bytes: 8, data: vec![0; 8], uav: true },
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R16G16B16A16_UINT, width: 1, height: 1, depth: 1, texel_bytes: 8, data: vec![0; 8], uav: true },
    ];
    let r = runner::run_code_with(&code, &st, &[], &tex, &[]).unwrap();
    let sint: Vec<i16> = r.textures[0].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    let uint: Vec<u16> = r.textures[1].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    assert_eq!(sint, vec![-1, -1234, 42, i16::MIN], "D16 IMAGE_STORE to R16G16B16A16_SINT must sign-extend");
    assert_eq!(uint, vec![h0, h1, h2, h3], "D16 IMAGE_STORE to R16G16B16A16_UINT control");
}

#[test]
fn qsad_and_mqsad_operand_forms_and_validation() {
    let vop3 = |name: &str, f: &[(&str, u64)]| encode(name, "ENC_VOP3", f, None).unwrap();
    let end = || encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap();
    // Valid LLVM GFX10 operand combinations: VGPR pairs/quads (up to v255), SGPR pairs, VCC, EXEC, 0, -1, CLAMP.
    let mut valid = Vec::new();
    for name in ["V_QSAD_PK_U16_U8", "V_MQSAD_PK_U16_U8"] {
        valid.extend(vop3(name, &[("VDST", 254), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", V + 3)]));
        valid.extend(vop3(name, &[("VDST", 4), ("SRC0", 2), ("SRC1", 103), ("SRC2", 126), ("CLAMP", 1)]));
        valid.extend(vop3(name, &[("VDST", 6), ("SRC0", 193), ("SRC1", 128), ("SRC2", 106)]));
        valid.extend(vop3(name, &[("VDST", 8), ("SRC0", 128), ("SRC1", 193), ("SRC2", 193)]));
    }
    valid.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 252), ("SRC0", 193), ("SRC1", V + 2), ("SRC2", V + 3)]));
    valid.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 12), ("SRC0", 126), ("SRC1", 106), ("SRC2", V + 20), ("CLAMP", 1)]));
    valid.extend(end());
    let t = translate(&valid, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
    }

    // Invalid VGPR bounds / non-VGPR SRC2 on v_mqsad_u32_u8 must be rejected cleanly.
    for bad in [
        &[("VDST", 255), ("SRC0", V), ("SRC1", V + 2), ("SRC2", V + 3)][..],
        &[("VDST", 4), ("SRC0", V + 255), ("SRC1", V + 2), ("SRC2", V + 3)],
        &[("VDST", 4), ("SRC0", V), ("SRC1", V + 2), ("SRC2", V + 255)],
    ] {
        let mut p = vop3("V_QSAD_PK_U16_U8", bad);
        p.extend(end());
        assert!(!translate(&p, &Options::default()).unwrap().complete(), "{bad:?}");
    }
    for bad in [
        &[("VDST", 253), ("SRC0", V), ("SRC1", V + 2), ("SRC2", V + 3)][..],
        &[("VDST", 4), ("SRC0", V), ("SRC1", V + 2), ("SRC2", 0)],
        &[("VDST", 4), ("SRC0", V), ("SRC1", V + 2), ("SRC2", 128)],
        &[("VDST", 4), ("SRC0", V), ("SRC1", V + 2), ("SRC2", V + 253)],
    ] {
        let mut p = vop3("V_MQSAD_U32_U8", bad);
        p.extend(end());
        assert!(!translate(&p, &Options::default()).unwrap().complete(), "{bad:?}");
    }
}

/// GPU verification of `v_qsad_pk_u16_u8`, `v_mqsad_pk_u16_u8`, and `v_mqsad_u32_u8`: sliding
/// windows across `S0[63:0]`, zero-byte masking on `S1`, wrapping vs `CLAMP` saturation,
/// SGPR/inline sources, overlapping `VDST`/`SRC` ranges, and `EXEC` masking.
#[test]
fn gpu_qsad_and_mqsad() {
    if !gpu_ready() {
        return;
    }
    let vop3 = |name: &str, f: &[(&str, u64)]| encode(name, "ENC_VOP3", f, None).unwrap();
    // both backends: HLSL + DXC, and direct DXIL
    let run_on = |code: &[u8], st: &KernelState, wave64: bool, direct: bool| {
        let dxil = if direct {
            let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && !gpu_waves().contains(&true), mem_windows: 1, sampler_base: 0 };
            crate::gpu::dxil::kernel::translate(code, o).unwrap_or_else(|e| panic!("direct DXIL: {e}"))
        } else {
            let t = translate(code, &on_gpu(Options { wave64, ..Default::default() })).unwrap();
            assert!(t.complete(), "wave64={wave64}: {:?}", t.unsupported_why);
            super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}
{}", t.hlsl))
        };
        runner::run(&dxil, st, &[]).unwrap()
    };
    let mut code = Vec::new();
    // Unmasked vs masked sliding windows (v4 = 0x4000_2015 has zero byte 2; v3 top byte 0xFF unused)
    code.extend(vop3("V_QSAD_PK_U16_U8", &[("VDST", 8), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 6)]));
    code.extend(vop3("V_QSAD_PK_U16_U8", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 10)]));
    code.extend(vop3("V_QSAD_PK_U16_U8", &[("VDST", 14), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 10), ("CLAMP", 1)]));
    code.extend(vop3("V_MQSAD_PK_U16_U8", &[("VDST", 16), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 6)]));
    code.extend(vop3("V_MQSAD_PK_U16_U8", &[("VDST", 18), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 10), ("CLAMP", 1)]));
    // Inline -1 SRC0, SGPR SRC1 (s2) and SGPR pair SRC2 (s[4:5])
    code.extend(vop3("V_MQSAD_PK_U16_U8", &[("VDST", 20), ("SRC0", 193), ("SRC1", 2), ("SRC2", 4)]));
    // 128-bit accumulator wrap vs CLAMP saturation
    code.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 26), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 22)]));
    code.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 30), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 22), ("CLAMP", 1)]));
    // Overlapping VDST/SRC0/SRC2 (in-place pk and staggered v[36:39] <- v[37:40])
    code.extend(vop3("V_MQSAD_PK_U16_U8", &[("VDST", 34), ("SRC0", V + 34), ("SRC1", V + 4), ("SRC2", V + 34)]));
    code.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 36), ("SRC0", V + 2), ("SRC1", V + 4), ("SRC2", V + 37)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

    let mut st = KernelState::default();
    st.sgpr[2] = 0x00FF_0001;
    st.sgpr[4] = 0x0002_0001;
    st.sgpr[5] = 0x0004_0003;
    for r in &mut st.vgpr {
        r[2] = 0x4030_2010;
        r[3] = 0xFF60_5000;
        r[4] = 0x4000_2015;
        r[6] = 0x0002_0001;
        r[7] = 0x0004_0003;
        r[10] = 0x0001_FFFE;
        r[11] = 0x0100_FFE0;
        r[22] = 0xFFFF_FFFC;
        r[23] = 0xFFFF_FFA0;
        r[24] = 0xFFFF_FFFF;
        r[25] = 5;
        r[34] = 0x4030_2010;
        r[35] = 0xFF60_5000;
        r[37] = 10;
        r[38] = 20;
        r[39] = 30;
        r[40] = 40;
    }

    for (wave64, lanes, direct) in [(false, 32usize, false), (true, 64usize, false), (false, 32, true), (true, 64, true)] {
        let r = run_on(&code, &st, wave64, direct);
        for (l, v) in r.vgpr.iter().enumerate().take(lanes) {
            assert_eq!((v[8], v[9]), (54 | (157 << 16), 78 | (191 << 16)), "direct={direct} wave64={wave64} lane {l}: v_qsad_pk_u16_u8");
            assert_eq!((v[12], v[13]), (51 | (156 << 16), 43 | (443 << 16)), "direct={direct} wave64={wave64} lane {l}: v_qsad_pk_u16_u8 wrap");
            assert_eq!((v[14], v[15]), (0xFFFF | (156 << 16), 0xFFFF | (443 << 16)), "direct={direct} wave64={wave64} lane {l}: v_qsad_pk_u16_u8 clamp");
            assert_eq!((v[16], v[17]), (6 | (93 << 16), 78 | (111 << 16)), "direct={direct} wave64={wave64} lane {l}: v_mqsad_pk_u16_u8");
            assert_eq!((v[18], v[19]), (0xFFFF | (92 << 16), 0xFFFF | (363 << 16)), "direct={direct} wave64={wave64} lane {l}: v_mqsad_pk_u16_u8 clamp");
            assert_eq!((v[20], v[21]), (255 | (256 << 16), 257 | (258 << 16)), "direct={direct} wave64={wave64} lane {l}: v_mqsad_pk_u16_u8 -1/SGPR");
            assert_eq!((v[26], v[27], v[28], v[29]), (1, 0xFFFF_FFFB, 74, 112), "direct={direct} wave64={wave64} lane {l}: v_mqsad_u32_u8 wrap");
            assert_eq!((v[30], v[31], v[32], v[33]), (u32::MAX, 0xFFFF_FFFB, u32::MAX, 112), "direct={direct} wave64={wave64} lane {l}: v_mqsad_u32_u8 clamp");
            assert_eq!((v[34], v[35]), (0x408B_2015, 0xFFCB_504B), "direct={direct} wave64={wave64} lane {l}: overlapping pk");
            assert_eq!((v[36], v[37], v[38], v[39], v[40]), (15, 111, 105, 147, 40), "direct={direct} wave64={wave64} lane {l}: staggered u32");
        }
    }

    // EXEC masking (32-lane and split/native 64-lane) + VCC pair as SRC2: inactive lanes keep old VDST.
    let mut masked = Vec::new();
    masked.extend(vop3("V_MQSAD_PK_U16_U8", &[("VDST", 0), ("SRC0", 193), ("SRC1", 129), ("SRC2", 128)]));
    masked.extend(vop3("V_MQSAD_U32_U8", &[("VDST", 2), ("SRC0", 193), ("SRC1", 129), ("SRC2", V + 2)]));
    masked.extend(vop3("V_QSAD_PK_U16_U8", &[("VDST", 6), ("SRC0", 193), ("SRC1", 129), ("SRC2", 106)]));
    masked.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut ms = KernelState::default();
    ms.sgpr[106] = 0x0002_0001;
    ms.sgpr[107] = 0x0004_0003;
    ms.sgpr[126] = 0x00FF_00FF;
    ms.sgpr[127] = 0x0F0F_0F0F;
    for r in &mut ms.vgpr {
        r[0] = 0xAAAA_AAAA;
        r[1] = 0xBBBB_BBBB;
        r[2] = 11;
        r[3] = 22;
        r[4] = 33;
        r[5] = 44;
        r[6] = 0xCCCC_CCCC;
        r[7] = 0xDDDD_DDDD;
    }
    for (wave64, lanes, direct) in [(false, 32usize, false), (true, 64usize, false), (false, 32, true), (true, 64, true)] {
        let r = run_on(&masked, &ms, wave64, direct);
        for (l, v) in r.vgpr.iter().enumerate().take(lanes) {
            let active = ((if l < 32 { ms.sgpr[126] } else { ms.sgpr[127] }) >> (l & 31)) & 1 != 0;
            if active {
                assert_eq!((v[0], v[1]), (0x00FE_00FE, 0x00FE_00FE), "direct={direct} wave64={wave64} active lane {l} pk");
                assert_eq!((v[2], v[3], v[4], v[5]), (265, 276, 287, 298), "direct={direct} wave64={wave64} active lane {l} u32");
                assert_eq!((v[6], v[7]), (1020 | (1021 << 16), 1022 | (1023 << 16)), "direct={direct} wave64={wave64} active lane {l} vcc");
            } else {
                assert_eq!((v[0], v[1]), (0xAAAA_AAAA, 0xBBBB_BBBB), "direct={direct} wave64={wave64} inactive lane {l} pk");
                assert_eq!((v[2], v[3], v[4], v[5]), (11, 22, 33, 44), "direct={direct} wave64={wave64} inactive lane {l} u32");
                assert_eq!((v[6], v[7]), (0xCCCC_CCCC, 0xDDDD_DDDD), "direct={direct} wave64={wave64} inactive lane {l} vcc");
            }
        }
    }
}

#[test]
fn gpu_permlane16_wqm_and_lds_stride64() {
    if !gpu_ready() {
        return;
    }
    // Check S_WQM_B32 / S_WQM_B64 (including SCC = 0 on empty input), V_PERMLANE16_B32 /
    // V_PERMLANEX16_B32 across FI / BOUND_CTRL with masked EXEC, and DS_*2ST64_B32 / _B64 in LDS.
    let code = prog(&[
        // Scalar WQM: non-zero and zero cases (s6..s9 read back before returning)
        ("S_WQM_B32", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 0)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 7), ("SSRC0", 129), ("SSRC1", 128)], None),
        ("S_WQM_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 129), ("SSRC1", 128)], None),
        ("S_WQM_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 2)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 129), ("SSRC1", 128)], None),
        // LDS stride-64 dual writes and reads (base offset v3 = lane * 4 for b32, + 4096 for b64)
        ("DS_WRITE2ST64_B32", "ENC_DS", &[("ADDR", 3), ("DATA0", 1), ("DATA1", 2), ("OFFSET0", 0), ("OFFSET1", 1)], None),
        ("DS_WRITE2ST64_B64", "ENC_DS", &[("ADDR", 4), ("DATA0", 6), ("DATA1", 8), ("OFFSET0", 0), ("OFFSET1", 1)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ2ST64_B32", "ENC_DS", &[("VDST", 10), ("ADDR", 3), ("OFFSET0", 0), ("OFFSET1", 1)], None),
        ("DS_READ2ST64_B64", "ENC_DS", &[("VDST", 12), ("ADDR", 4), ("OFFSET0", 0), ("OFFSET1", 1)], None),
        // Drop odd lanes from EXEC before permlane16/permlanex16 so inactive-source modes are exercised
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 126)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 20)], None),
        // FI=0, BOUND_CTRL=0: reading an odd (inactive) source keeps old v20
        ("V_PERMLANE16_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V), ("SRC1", 255), ("SRC2", 255), ("OP_SEL", 0)], Some(0x1111_1111)),
        // FI=0, BOUND_CTRL=1: reading an odd (inactive) source returns 0
        ("V_PERMLANE16_B32", "ENC_VOP3", &[("VDST", 21), ("SRC0", V), ("SRC1", 255), ("SRC2", 255), ("OP_SEL", 2)], Some(0x1111_1111)),
        // FI=1, BOUND_CTRL=0: fetch-inactive reads v0 even from inactive odd lane 1
        ("V_PERMLANE16_B32", "ENC_VOP3", &[("VDST", 22), ("SRC0", V), ("SRC1", 255), ("SRC2", 255), ("OP_SEL", 1)], Some(0x1111_1111)),
        // Cross-row (other 16-lane row of each 32-lane half) reading even (active) lane 2
        ("V_PERMLANEX16_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", V), ("SRC1", 255), ("SRC2", 255), ("OP_SEL", 0)], Some(0x2222_2222)),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 14)], None),
    ]);

    let mut st = KernelState::default();
    st.sgpr[0] = 0x0002_0011; // quads 0, 1, 4 set -> 0x000F_00FF
    st.sgpr[2] = 0x0000_0001; // quad 0 in lo
    st.sgpr[3] = 0x8000_0000; // quad 7 in hi
    st.sgpr[20] = 0x5555_5555; // even lanes active
    st.sgpr[21] = 0x5555_5555;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 1000 + l as u32;
        r[1] = 200 + l as u32;
        r[2] = 500 + l as u32;
        r[3] = (l as u32) * 4;
        r[4] = 4096 + (l as u32) * 8;
        r[6] = 0x1000 + l as u32;
        r[7] = 0x2000 + l as u32;
        r[8] = 0x3000 + l as u32;
        r[9] = 0x4000 + l as u32;
        r[20] = 0xDEAD_0000 | l as u32;
        r[21] = 0xBEEF_0000 | l as u32;
        r[22] = 0xCAFE_0000 | l as u32;
        r[23] = 0xFEED_0000 | l as u32;
    }

    let r = runner::run_program(&code, &st, &[]).unwrap().0;
    assert_eq!((r.sgpr[6], r.sgpr[7]), (0x000F_00FF, 1), "s_wqm_b32 nonzero");
    assert_eq!((r.sgpr[8], r.sgpr[9]), (0, 0), "s_wqm_b32 zero");
    assert_eq!((r.sgpr[10], r.sgpr[11], r.sgpr[12]), (0x0000_000F, 0xF000_0000, 1), "s_wqm_b64");

    for l in 0..64usize {
        let v = &r.vgpr[l];
        assert_eq!(v[10], st.vgpr[l][1], "lane {l} ds_read2st64_b32 off0");
        assert_eq!(v[11], st.vgpr[l][2], "lane {l} ds_read2st64_b32 off1");
        assert_eq!(v[12], st.vgpr[l][6], "lane {l} ds_read2st64_b64 off0 lo");
        assert_eq!(v[13], st.vgpr[l][7], "lane {l} ds_read2st64_b64 off0 hi");
        assert_eq!(v[14], st.vgpr[l][8], "lane {l} ds_read2st64_b64 off1 lo");
        assert_eq!(v[15], st.vgpr[l][9], "lane {l} ds_read2st64_b64 off1 hi");

        let half_base = l & !31;
        let row_base = l & 16;
        let other_row = row_base ^ 16;
        if l % 2 == 0 {
            // Even lanes were active; lane 1 in row is inactive, lane 2 in other row is active.
            assert_eq!(v[20], st.vgpr[l][20], "lane {l} permlane16 bound=0 keeps vdst");
            assert_eq!(v[21], 0, "lane {l} permlane16 bound=1 zeroes");
            assert_eq!(v[22], st.vgpr[half_base | row_base | 1][0], "lane {l} permlane16 fi=1 fetches inactive");
            assert_eq!(v[23], st.vgpr[half_base | other_row | 2][0], "lane {l} permlanex16 reads other row");
        } else {
            // Odd lanes were inactive under EXEC mask and retain original values.
            assert_eq!(v[20], st.vgpr[l][20], "inactive lane {l} permlane16");
            assert_eq!(v[21], st.vgpr[l][21], "inactive lane {l} permlane16 bound=1");
            assert_eq!(v[22], st.vgpr[l][22], "inactive lane {l} permlane16 fi=1");
            assert_eq!(v[23], st.vgpr[l][23], "inactive lane {l} permlanex16");
        }
    }
}

#[test]
fn gpu_scalar_sext_mulhi_and_vector_i24_sub_co_ci_u64_shifts() {
    if !gpu_ready() {
        return;
    }
    let v = |name: &'static str, f: &'static [(&'static str, u64)]| (name, "ENC_VOP3", f, None);
    let code = prog(&[
        // Scalar sign extension, abs (with SCC), and 32x32->hi32 multiplies
        ("S_SEXT_I32_I8", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 0)], None),
        ("S_SEXT_I32_I16", "ENC_SOP1", &[("SDST", 11), ("SSRC0", 0)], None),
        ("S_ABS_I32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 1)], None),
        ("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 13), ("SSRC0", 129), ("SSRC1", 128)], None),
        ("S_MUL_HI_U32", "ENC_SOP2", &[("SDST", 14), ("SSRC0", 2), ("SSRC1", 3)], None),
        ("S_MUL_HI_I32", "ENC_SOP2", &[("SDST", 15), ("SSRC0", 2), ("SSRC1", 3)], None),
        // Vector 32x32->hi32 and signed 24-bit multiply/mad
        v("V_MUL_HI_U32", &[("VDST", 10), ("SRC0", V), ("SRC1", V + 1)]),
        v("V_MUL_HI_I32", &[("VDST", 11), ("SRC0", V), ("SRC1", V + 1)]),
        v("V_MUL_I32_I24", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", V + 3)]),
        v("V_MUL_HI_I32_I24", &[("VDST", 13), ("SRC0", V + 2), ("SRC1", V + 3)]),
        v("V_MAD_I32_I24", &[("VDST", 14), ("SRC0", V + 2), ("SRC1", V + 3), ("SRC2", V + 4)]),
        // 64-bit vector logical and arithmetic right shifts (including >= 32 shift amounts)
        v("V_LSHRREV_B64", &[("VDST", 16), ("SRC0", V + 5), ("SRC1", V + 6)]),
        v("V_ASHRREV_I64", &[("VDST", 18), ("SRC0", V + 5), ("SRC1", V + 6)]),
        // Chained 64-bit subtraction with borrow across VOP3B (V_SUB_CO_CI_U32) and VOP2 (V_SUBREV_CO_CI_U32)
        ("V_SUB_CO_CI_U32", "VOP3_SDST_ENC", &[("VDST", 20), ("SDST", 20), ("SRC0", V + 6), ("SRC1", V + 8), ("SRC2", 22)], None),
        ("V_SUB_CO_CI_U32", "VOP3_SDST_ENC", &[("VDST", 21), ("SDST", 24), ("SRC0", V + 7), ("SRC1", V + 9), ("SRC2", 20)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 22), ("SRC0", V + 6)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 22)], None), // vcc = borrow-in
        ("V_SUBREV_CO_CI_U32", "ENC_VOP2", &[("VDST", 22), ("SRC0", V + 8), ("VSRC1", 22)], None),
    ]);

    let mut st = KernelState::default();
    st.sgpr[0] = 0x0000_80FE; // low byte -2, low 16 bits -32514
    st.sgpr[1] = -42i32 as u32;
    st.sgpr[2] = 0xFFFF_FFFE; // u32::MAX - 1, or -2i32
    st.sgpr[3] = 0x8000_0003;
    st.sgpr[22] = 0x5555_5555; // borrow-in = 1 on even lanes, 0 on odd lanes
    st.sgpr[23] = 0x5555_5555;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 0x8000_0000u32.wrapping_add(l as u32 * 0x0101_0001);
        r[1] = 0xFFFF_FFFEu32.wrapping_sub(l as u32);
        // i24 inputs with garbage upper 8 bits that must be ignored
        r[2] = (0xAAu32 << 24) | if l % 2 == 0 { 0x00FF_FFF5 } else { 0x0000_0025 }; // -11 or +37
        r[3] = (0x55u32 << 24) | if l % 3 == 0 { 0x0080_0000 } else { 0x0001_0003 }; // -8388608 or +65539
        r[4] = 1000u32.wrapping_sub(l as u32 * 37);
        r[5] = (l as u32) % 68; // tests shifts <32, ==32, >32 and modulo 64 masking
        r[6] = 0x8765_4321u32.wrapping_sub(l as u32);
        r[7] = if l % 2 == 0 { 0xF123_4567 } else { 0x7123_4567 };
        r[8] = 0x8765_4321; // matches r[6] at lane 0 to force borrow propagation on borrow-in = 1
        r[9] = 0x1000_0000;
    }

    let r = runner::run_program(&code, &st, &[]).unwrap().0;
    assert_eq!(r.sgpr[10], -2i32 as u32, "s_sext_i32_i8");
    assert_eq!(r.sgpr[11], -32514i32 as u32, "s_sext_i32_i16");
    assert_eq!((r.sgpr[12], r.sgpr[13]), (42, 1), "s_abs_i32");
    assert_eq!(
        r.sgpr[14],
        (((st.sgpr[2] as u64) * (st.sgpr[3] as u64)) >> 32) as u32,
        "s_mul_hi_u32"
    );
    assert_eq!(
        r.sgpr[15],
        ((((st.sgpr[2] as i32) as i64) * ((st.sgpr[3] as i32) as i64)) >> 32) as u32,
        "s_mul_hi_i32"
    );

    let sext24 = |x: u32| -> i64 { (((x << 8) as i32) >> 8) as i64 };
    for l in 0..64usize {
        let inp = &st.vgpr[l];
        let v = &r.vgpr[l];
        assert_eq!(v[10], (((inp[0] as u64) * (inp[1] as u64)) >> 32) as u32, "lane {l} v_mul_hi_u32");
        assert_eq!(
            v[11],
            ((((inp[0] as i32) as i64) * ((inp[1] as i32) as i64)) >> 32) as u32,
            "lane {l} v_mul_hi_i32"
        );
        let prod24 = sext24(inp[2]) * sext24(inp[3]);
        assert_eq!(v[12], prod24 as u32, "lane {l} v_mul_i32_i24");
        assert_eq!(v[13], (prod24 >> 32) as u32, "lane {l} v_mul_hi_i32_i24");
        assert_eq!(v[14], (prod24 as i32).wrapping_add(inp[4] as i32) as u32, "lane {l} v_mad_i32_i24");

        let val64 = ((inp[7] as u64) << 32) | (inp[6] as u64);
        let sh = inp[5] & 63;
        let lshr = val64 >> sh;
        let ashr = ((val64 as i64) >> sh) as u64;
        assert_eq!((v[16], v[17]), (lshr as u32, (lshr >> 32) as u32), "lane {l} v_lshrrev_b64");
        assert_eq!((v[18], v[19]), (ashr as u32, (ashr >> 32) as u32), "lane {l} v_ashrrev_i64");

        let borrow_in = if l % 2 == 0 { 1u128 } else { 0u128 };
        let a64 = val64 as u128;
        let b64 = (((inp[9] as u64) << 32) | (inp[8] as u64)) as u128;
        let diff64 = a64.wrapping_sub(b64).wrapping_sub(borrow_in) as u64;
        assert_eq!((v[20], v[21]), (diff64 as u32, (diff64 >> 32) as u32), "lane {l} v_sub_co_ci_u32");
        let subrev = (inp[6] as u64).wrapping_sub(inp[8] as u64).wrapping_sub(borrow_in as u64) as u32;
        assert_eq!(v[22], subrev, "lane {l} v_subrev_co_ci_u32");
    }
}

#[test]
fn gpu_v_dot8_u32_u4_edge_cases() {
    const CASES: [(u32, u32, u32); 16] = [
        (0, 0, 0),
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0),
        (0x0F0F_0F0F, 0x0F0F_0F0F, 123),
        (0xF0F0_F0F0, 0xF0F0_F0F0, 456),
        (0x0F0F_0F0F, 0xF0F0_F0F0, 0x1234_5678),
        (0x0123_4567, 0x89AB_CDEF, 0x1111_2222),
        (0xFEDC_BA98, 0x7654_3210, 0),
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_F8F7), // exact u32::MAX with sum 8*15*15 = 1800 (0x708): 0xFFFF_F8F7 + 0x708 = 0xFFFF_FFFF
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_F8F8), // wraps to 0 unclamped, saturates to u32::MAX clamped
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFF0),
        (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF),
        (0x8888_8888, 0x9999_9999, 0xFFFF_FE00),
        (0x1010_1010, 0x0204_0608, 0),
        (0x0102_0304, 0x0506_0708, 0x8000_0000),
        (0xA5A5_5A5A, 0x5A5A_A5A5, 0x7FFF_FFFF),
        (0x0000_000F, 0x0000_000F, 0xFFFF_FF1F),
    ];
    let p = prog(&[
        ("V_DOT8_U32_U4", "ENC_VOP3P", &[("VDST", 3), ("SRC0", V), ("SRC1", V + 1), ("SRC2", V + 2)], None),
        ("V_DOT8_U32_U4", "ENC_VOP3P", &[("VDST", 4), ("SRC0", V), ("SRC1", V + 1), ("SRC2", V + 2), ("CLAMP", 1)], None),
    ]);
    let dot_u4 = |a: u32, b: u32, c: u32, clamp: bool| -> u32 {
        let mut sum = c as u64;
        for i in 0..8 {
            sum += (((a >> (4 * i)) & 0xF) * ((b >> (4 * i)) & 0xF)) as u64;
        }
        if clamp { sum.min(u32::MAX as u64) as u32 } else { sum as u32 }
    };
    for wave64 in gpu_waves() {
        let mut st = KernelState::default();
        for (l, r) in st.vgpr.iter_mut().enumerate() {
            let (a, b, c) = CASES[l % CASES.len()];
            (r[0], r[1], r[2]) = (a, b, c);
        }
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
            let (a, b, c) = CASES[l % CASES.len()];
            assert_eq!(v[3], dot_u4(a, b, c, false), "wave{lanes} lane {l} unclamped v_dot8_u32_u4({a:#x}, {b:#x}, {c:#x})");
            assert_eq!(v[4], dot_u4(a, b, c, true), "wave{lanes} lane {l} clamped v_dot8_u32_u4({a:#x}, {b:#x}, {c:#x})");
        }
    }
}

use super::*;

#[test]
fn unary_f64_math_vop1_and_vop3() {
    let code = prog(&[
        ("V_CEIL_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 10)], None),
        ("V_FRACT_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 10)], None),
        ("V_SQRT_F64", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 10)], None),
        ("V_RSQ_F64", "ENC_VOP1", &[("VDST", 8), ("SRC0", V + 10)], None),
        ("V_CEIL_F64", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 10), ("NEG", 1)], None),
        ("V_FRACT_F64", "ENC_VOP3", &[("VDST", 14), ("SRC0", V + 10), ("ABS", 1)], None),
        ("V_SQRT_F64", "ENC_VOP3", &[("VDST", 16), ("SRC0", V + 10)], None),
        ("V_RSQ_F64", "ENC_VOP3", &[("VDST", 18), ("SRC0", V + 10)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert_eq!(t.hlsl.matches("ceil_d(").count(), 3, "{}", t.hlsl); // helper plus two calls
    assert_eq!(t.hlsl.matches("fract_d(").count(), 3, "{}", t.hlsl); // helper plus two calls
    // f64 roots through sqrt_d (HLSL's sqrt is f32): V_SQRT / V_RSQ, twice each
    assert_eq!(t.hlsl.matches("sqrt_d(").count(), 1 + 4, "{}", t.hlsl); // helper plus four calls
    assert_eq!(t.hlsl.matches("rcp_d(sqrt_d(").count(), 2, "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn f64_class_compare_vopc_and_vop3() {
    let code = prog(&[
        ("V_CMP_CLASS_F64", "ENC_VOPC", &[("SRC0", V + 10), ("VSRC1", 12)], None),
        ("V_CMP_CLASS_F64", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 10), ("SRC1", V + 12), ("ABS", 1)], None),
        ("V_CMPX_CLASS_F64", "ENC_VOPC", &[("SRC0", V + 10), ("VSRC1", 13)], None),
        ("V_CMPX_CLASS_F64", "ENC_VOP3", &[("VDST", 126), ("SRC0", V + 10), ("SRC1", V + 13), ("NEG", 1)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert_eq!(t.hlsl.matches("fclass64(").count(), 5, "{}", t.hlsl); // helper plus four calls
    // SRC0 is the 64-bit f64 operand (VGPR/SGPR pair), SRC1 stays a plain 32-bit mask;
    // abs/neg act on the double operand only
    assert!(t.hlsl.contains("(v12) >> fclass64(asdouble(v10, v11))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("(v12) >> fclass64(asdouble(v10, (v11 & 0x7FFFFFFFu)))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("(v13) >> fclass64(asdouble(v10, (v11 ^ 0x80000000u)))"), "{}", t.hlsl);
    // mask destinations go through the shared compare/write-mask path: vcc, an SGPR pair, exec
    assert!(t.hlsl.contains("vcc_lo = t") && t.hlsl.contains("vcc_hi = t"), "{}", t.hlsl);
    assert!(t.hlsl.contains("s20 = t") && t.hlsl.contains("s21 = t"), "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("exec_lo = t").count(), 2, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("exec_hi = t").count(), 2, "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
    }
}

#[test]
fn gpu_f64_class_compare() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_CMP_CLASS_F64", "ENC_VOPC", &[("SRC0", V + 50), ("VSRC1", 52)], None),                        // vcc
        ("V_CMP_CLASS_F64", "ENC_VOP3", &[("VDST", 20), ("SRC0", V + 50), ("SRC1", V + 52)], None),      // s[20:21]
        ("V_CMP_CLASS_F64", "ENC_VOP3", &[("VDST", 22), ("SRC0", V + 50), ("SRC1", 8), ("ABS", 1)], None), // |x|, mask in s8
        ("V_CMPX_CLASS_F64", "ENC_VOPC", &[("SRC0", V + 50), ("VSRC1", 53)], None),                       // exec
    ]);
    let classes = [
        0x7FF0_0000_0000_0001u64,
        0x7FF8_0000_0000_0000,
        f64::NEG_INFINITY.to_bits(),
        (-1.0f64).to_bits(),
        0x8000_0000_0000_0001,
        (-0.0f64).to_bits(),
        0.0f64.to_bits(),
        1,
        1.0f64.to_bits(),
        f64::INFINITY.to_bits(),
    ];
    let mut st = KernelState::default();
    st.sgpr[8] = 1 << 6 | 1 << 7 | 1 << 8 | 1 << 9; // positive non-NaN classes
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let class = l % classes.len();
        let bits = classes[class];
        (r[50], r[51]) = (bits as u32, (bits >> 32) as u32);
        r[52] = 1 << class;
        r[53] = 1 << 6;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    assert_eq!((r.sgpr[106], r.sgpr[107]), (u32::MAX, u32::MAX), "each lane matches its f64 class (vcc)");
    assert_eq!((r.sgpr[20], r.sgpr[21]), (u32::MAX, u32::MAX), "each lane matches its f64 class (sdst)");
    // |x| ∈ {+0, +denormal, +normal, +inf} exactly when x is not a NaN: negative lanes fold
    let pos: u64 = (0..64).filter(|l| l % 10 >= 2).map(|l| 1u64 << l).sum();
    assert_eq!(r.sgpr[22] as u64 | (r.sgpr[23] as u64) << 32, pos, "abs: every non-NaN becomes positive");
    let zero: u64 = (0..64).filter(|l| l % 10 == 6).map(|l| 1u64 << l).sum();
    assert_eq!(r.sgpr[126] as u64 | (r.sgpr[127] as u64) << 32, zero, "cmpx keeps positive-zero lanes");
}

/// Normalized f16 conversions – v_cvt_norm_u16_f16 / _i16_f16 (VOP1 single half-word
/// result, VOP3 with op_sel picking source/destination halves) and v_cvt_pknorm_u16_f16 /
/// _i16_f16 (VOP3, two f16 halves → a packed dword). Emitted text is deterministic.
#[test]
fn cvt_norm_f16_instructions() {
    let code = prog(&[
        ("V_CVT_NORM_U16_F16", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 9)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP3", &[("VDST", 2), ("SRC0", V + 9), ("SRC1", V + 10), ("SRC2", V + 11), ("OP_SEL", 0b1001)], None),
        ("V_CVT_PKNORM_U16_F16", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 9), ("SRC1", V + 10)], None),
        ("V_CVT_PKNORM_I16_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", V + 9), ("SRC1", V + 10), ("OP_SEL", 0b0011)], None),
        ("V_CVT_PKNORM_U16_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", 242), ("SRC1", 243)], None), // f16 +1.0, −1.0
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    // single f16 source (low half) → unsigned / signed normalized short, 16-bit result
    assert!(t.hlsl.contains("cvt_norm_u16_f16(((v9) & 0xFFFFu))"), "{}", t.hlsl);
    // op_sel[0] reads the source's high half, op_sel[3] writes the destination's high
    // half preserving the low one; abs/neg apply directly on the binary16 sign bit
    assert!(t.hlsl.contains("cvt_norm_i16_f16(((v9) >> 16))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("(v2 & 0xFFFFu) | (t") && t.hlsl.contains("<< 16), v2)"), "{}", t.hlsl);
    // packed: two whole dwords written; each source half picked by op_sel
    assert!(t.hlsl.contains("(cvt_norm_u16_f16((v9 & 0xFFFFu)) | (cvt_norm_u16_f16((v10 & 0xFFFFu)) << 16))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("(cvt_norm_i16_f16((v9 >> 16)) | (cvt_norm_i16_f16((v10 >> 16)) << 16))"), "{}", t.hlsl);
    // inline float constants decode as f16 bit patterns (1.0 = 0x3C00, −1.0 = 0xBC00)
    assert!(t.hlsl.contains("cvt_norm_u16_f16((0x00003C00u & 0xFFFFu))") && t.hlsl.contains("cvt_norm_u16_f16((0x0000BC00u & 0xFFFFu))"), "{}", t.hlsl);
}

/// `v_div_fixup_f16` (VOP3, three f16 sources: quotient, denominator, numerator) is translated
/// like `v_div_fixup_f32`, on half-precision operands, instead of being left as unsupported.
#[test]
fn div_fixup_f16_instruction() {
    let code = prog(&[("V_DIV_FIXUP_F16", "ENC_VOP3", &[("VDST", 1), ("SRC0", V + 9), ("SRC1", V + 10), ("SRC2", V + 11)], None)]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    assert!(t.hlsl.contains("div_fixup(f16tof32(((v9) & 0xFFFFu)), f16tof32(((v10) & 0xFFFFu)), f16tof32(((v11) & 0xFFFFu)))"), "{}", t.hlsl);
}

/// GPU verification of exact RNE rounding and edge cases for `V_CVT_NORM_*_F16` and
/// `V_CVT_PKNORM_*_F16`: catches binary32 double-rounding (`0x3801`/`0xB801`), DXIL
/// `clamp(NaN, -1, 1)` returning ±32767 instead of 0, ±Inf, ±0, subnormals, and VOP3 abs/neg.
#[test]
fn gpu_cvt_norm_f16_exact_rounding_and_edge_cases() {
    if !gpu_ready() {
        return;
    }
    // 16 test vectors (packed into lane % 16): (f16_bits, expected_unorm16, expected_snorm16)
    const CASES: &[(u16, u16, u16)] = &[
        (0x3801, 32799, 16399),         // 1025/2048: fp32 double-rounds to 32800 / 16400
        (0xB801, 0, (-16399i16) as u16), // -1025/2048: fp32 double-rounds to -16400
        (0x3800, 32768, 16384),         // +0.5: exact half tie-to-even
        (0xB800, 0, (-16384i16) as u16), // -0.5: exact half tie-to-even
        (0x7E00, 0, 0),                 // +qNaN -> 0 (not ±32767)
        (0xFC01, 0, 0),                 // -sNaN -> 0
        (0x7C00, 65535, 32767),         // +Inf
        (0xFC00, 0, (-32767i16) as u16), // -Inf
        (0x0000, 0, 0),                 // +0.0
        (0x8000, 0, 0),                 // -0.0
        (0x0080, 0, 0),                 // subnormal 128 * 2^-24: *65535 = 0.499992 -> 0
        (0x0081, 1, 0),                 // subnormal 129 * 2^-24: *65535 = 0.503899 -> 1
        (0x0101, 1, 1),                 // subnormal 257 * 2^-24: *32767 = 0.501938 -> 1
        (0x3BFF, 65503, 32751),         // max f16 < 1.0 (2047/2048)
        (0x3C00, 65535, 32767),         // +1.0
        (0xBC00, 0, (-32767i16) as u16), // -1.0
    ];
    let code = prog(&[
        // v1 = V_CVT_NORM_U16_F16(v0.lo), v2 = V_CVT_NORM_I16_F16(v0.lo)
        ("V_CVT_NORM_U16_F16", "ENC_VOP1", &[("VDST", 1), ("SRC0", V)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)], None),
        // Packed: v3 = pknorm_u16(v0.lo, v0.hi), v4 = pknorm_i16(v0.lo, v0.hi)
        ("V_CVT_PKNORM_U16_F16", "ENC_VOP3", &[("VDST", 3), ("SRC0", V), ("SRC1", V), ("OP_SEL", 0b0010)], None),
        ("V_CVT_PKNORM_I16_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", V), ("SRC1", V), ("OP_SEL", 0b0010)], None),
        // VOP3 modifiers:
        // - abs(-1025/2048) -> +1025/2048 -> u16 32799 / i16 16399
        // - neg(+1025/2048) -> -1025/2048 -> i16 -16399 (0xBFF1)
        // - neg(abs(-1025/2048)) -> -1025/2048 -> i16 -16399 (verifies abs before neg)
        // - neg(qNaN) -> 0
        ("V_CVT_NORM_U16_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", V + 5), ("ABS", 1)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 5), ("ABS", 1)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP3", &[("VDST", 9), ("SRC0", V + 6), ("NEG", 1)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 12), ("NEG", 1)], None),
        ("V_CVT_NORM_I16_F16", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 5), ("ABS", 1), ("NEG", 1)], None),
    ]);
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let lo = CASES[l % CASES.len()].0 as u32;
        let hi = CASES[(l + 1) % CASES.len()].0 as u32;
        r[0] = lo | (hi << 16);
        r[5] = 0xB801;  // -1025/2048
        r[6] = 0x7E00;  // +qNaN
        r[12] = 0x3801; // +1025/2048
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64 {
        let (h_lo, exp_u_lo, exp_i_lo) = CASES[l % CASES.len()];
        let (h_hi, exp_u_hi, exp_i_hi) = CASES[(l + 1) % CASES.len()];
        assert_eq!(r.vgpr[l][1] & 0xFFFF, exp_u_lo as u32, "lane {l} u16(0x{h_lo:04X})");
        assert_eq!(r.vgpr[l][2] & 0xFFFF, exp_i_lo as u32, "lane {l} i16(0x{h_lo:04X})");
        assert_eq!(
            r.vgpr[l][3],
            (exp_u_lo as u32) | ((exp_u_hi as u32) << 16),
            "lane {l} pknorm_u16(0x{h_lo:04X}, 0x{h_hi:04X})"
        );
        assert_eq!(
            r.vgpr[l][4],
            (exp_i_lo as u32) | ((exp_i_hi as u32) << 16),
            "lane {l} pknorm_i16(0x{h_lo:04X}, 0x{h_hi:04X})"
        );
        assert_eq!(r.vgpr[l][7] & 0xFFFF, 32799, "lane {l} abs(0xB801) u16");
        assert_eq!(r.vgpr[l][8] & 0xFFFF, 16399, "lane {l} abs(0xB801) i16");
        assert_eq!(r.vgpr[l][9] & 0xFFFF, 0, "lane {l} neg(qNaN) i16");
        assert_eq!(r.vgpr[l][10] & 0xFFFF, (-16399i16) as u16 as u32, "lane {l} neg(0x3801) i16");
        assert_eq!(r.vgpr[l][11] & 0xFFFF, (-16399i16) as u16 as u32, "lane {l} -abs(0xB801) i16");
    }
}

/// The f64 frexp pair: v_frexp_mant_f64 (m in [0.5,1) keeping the sign, input back for
/// 0/inf/NaN) → an f64 pair, v_frexp_exp_i32_f64 (input = m·2^exp, 0 for 0/inf/NaN) → one
/// dword. VOP1 and VOP3 (source abs/neg come from the f64 modifiers). Emitted text is
/// deterministic; helpers normalise denormals bit-exactly.
#[test]
fn frexp_f64_instructions() {
    let code = prog(&[
        ("V_FREXP_MANT_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 10)], None),
        ("V_FREXP_EXP_I32_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 10)], None),
        ("V_FREXP_MANT_F64", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 10), ("NEG", 1)], None),
        ("V_FREXP_EXP_I32_F64", "ENC_VOP3", &[("VDST", 6), ("SRC0", V + 10), ("ABS", 1)], None),
        ("V_FREXP_MANT_F64", "ENC_VOP3", &[("VDST", 8), ("SRC0", 243)], None), // inline constant −1.0
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    // the source pair becomes a double; the mantissa stays f64, the exponent is one dword
    assert!(t.hlsl.contains("frexp_mant_d(asdouble(v10, v11))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("(uint)frexp_exp_d(asdouble(v10, v11))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("frexp_mant_d(asdouble(v10, (v11 ^ 0x80000000u)))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("frexp_exp_d(asdouble(v10, (v11 & 0x7FFFFFFFu)))"), "{}", t.hlsl);
    // the f64 pair of inline −1.0 = 0xBFF0000000000000
    assert!(t.hlsl.contains("frexp_mant_d(asdouble(0x00000000u, 0xBFF00000u))"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn rndne_f64_instructions() {
    let code = prog(&[
        ("V_RNDNE_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 10)], None),
        ("V_RNDNE_F64", "ENC_VOP3", &[("VDST", 4), ("SRC0", V + 10), ("NEG", 1)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("round_ne_d(asdouble(v10, v11))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("round_ne_d(asdouble(v10, (v11 ^ 0x80000000u)))"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn gpu_rndne_f64() {
    if !gpu_ready() { return; }
    let p = prog(&[("V_RNDNE_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)], None)]);
    const INPUTS: [u64; 16] = [
        0.0f64.to_bits(), (-0.0f64).to_bits(), 0.5f64.to_bits(), (-0.5f64).to_bits(),
        1.5f64.to_bits(), 2.5f64.to_bits(), (-1.5f64).to_bits(), (-2.5f64).to_bits(),
        0.49999999999999994f64.to_bits(), 0.5000000000000001f64.to_bits(),
        4503599627370495.5f64.to_bits(), 4503599627370496.0f64.to_bits(),
        f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits(), 0x7FF8_0000_0000_1234, 1,
    ];
    let mut st = KernelState::default();
    for (lane, regs) in st.vgpr.iter_mut().enumerate() {
        let x = INPUTS[lane % INPUTS.len()];
        (regs[0], regs[1]) = (x as u32, (x >> 32) as u32);
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for (lane, regs) in r.vgpr.iter().enumerate() {
        let x = f64::from_bits(INPUTS[lane % INPUTS.len()]);
        let got = regs[2] as u64 | ((regs[3] as u64) << 32);
        let want = if x.is_nan() { x.to_bits() } else { x.round_ties_even().to_bits() };
        assert_eq!(got, want, "lane {lane}: {x:?}");
    }
}

#[test]
fn gpu_frexp_exp_f32_denorm_modes() {
    const CASES: [(u32, i32, i32); 13] = [
        (0x0000_0001, -148, 0), (0x0000_0003, -147, 0), (0x007F_FFFF, -126, 0),
        (0x0080_0000, -125, -125), (0x8000_0001, -148, 0), (0x0000_0000, 0, 0),
        (0x8000_0000, 0, 0), (0x4060_0000, 2, 2), (0xC060_0000, 2, 2),
        (0x7F7F_FFFF, 128, 128), (0x7F80_0000, 0, 0), (0xFF80_0000, 0, 0),
        (0x7FC0_0000, 0, 0),
    ];
    let p = prog(&[
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 12)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 13)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V)], None),
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 14)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V)], None),
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 15)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 7), ("SRC0", V)], None),
    ]);
    let mut st = KernelState::default();
    for (lane, v) in st.vgpr.iter_mut().enumerate() {
        v[0] = CASES[lane % CASES.len()].0;
        v[4..8].fill(u32::MAX);
    }
    for wave64 in gpu_waves() {
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (lane, v) in r.vgpr.iter().take(lanes).enumerate() {
            let (bits, preserve, flush) = CASES[lane % CASES.len()];
            let got = [v[4] as i32, v[5] as i32, v[6] as i32, v[7] as i32];
            assert_eq!(got, [flush, preserve, flush, preserve], "wave{lanes} lane {lane}: {bits:#010x}");
        }
    }
}

#[test]
fn gpu_frexp_exp_f32_denorm_setreg() {
    let p = prog(&[
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 12)], None),
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 2, 3))], Some(4)),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
        ("S_SETREG_IMM32_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 5, 1))], Some(0)),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V)], None),
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 4, 2)), ("SDST", 0)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V)], None),
        ("S_SETREG_B32", "ENC_SOPK", &[("SIMM16", hwreg_imm(1, 4, 2)), ("SDST", 1)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 7), ("SRC0", V)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[0] = 2;
    st.sgpr[1] = 1;
    for v in &mut st.vgpr {
        v[0] = 1;
        v[4..8].fill(u32::MAX);
    }
    for wave64 in gpu_waves() {
        let (r, lanes) = run_wave(&p, &st, wave64);
        for (lane, v) in r.vgpr.iter().take(lanes).enumerate() {
            let got = [v[4] as i32, v[5] as i32, v[6] as i32, v[7] as i32];
            assert_eq!(got, [-148, -148, 0, -148], "wave{lanes} lane {lane}");
        }
    }
}

#[test]
fn gpu_frexp_exp_f32_denorm_control_flow() {
    let p = prog(&[
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 13)], None),
        ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 12)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr {
        v[0] = 1;
        v[4] = u32::MAX;
    }
    for wave64 in gpu_waves() {
        for (s0, expected) in [(1, 0), (0, -148)] {
            st.sgpr[0] = s0;
            let (r, lanes) = run_wave(&p, &st, wave64);
            for (lane, v) in r.vgpr.iter().take(lanes).enumerate() {
                assert_eq!(v[4] as i32, expected, "wave{lanes} lane {lane}: s0={s0}");
            }
        }
    }
}

#[test]
fn gpu_frexp_exp_f32_denorm_initial_mode() {
    let legacy = prog(&[("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None)]);
    let conditional = prog(&[
        ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 13)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
    ]);
    let mut st = KernelState::default();
    let inputs = [0x0000_0001, 0x8000_0003, 0x007F_FFFF, 0x0080_0000, 0x8000_0000, 0x7FC0_0000];
    for (lane, v) in st.vgpr.iter_mut().enumerate() {
        v[0] = inputs[lane % inputs.len()];
        v[4] = u32::MAX;
    }
    for wave64 in gpu_waves() {
        let (expected, lanes) = run_wave(&legacy, &st, wave64);
        let (actual, _) = run_wave(&conditional, &st, wave64);
        for lane in 0..lanes {
            assert_ne!(expected.vgpr[lane][4], u32::MAX, "wave{lanes} lane {lane}: unwritten reference");
            assert_eq!(actual.vgpr[lane][4], expected.vgpr[lane][4], "wave{lanes} lane {lane}: initial MODE");
        }
    }
}

#[test]
fn gpu_frexp_f64_exp_and_mant() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_FREXP_MANT_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 0)], None),
        ("V_FREXP_EXP_I32_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 0)], None),
        ("V_FREXP_MANT_F64", "ENC_VOP3", &[("VDST", 6), ("SRC0", V + 0), ("NEG", 1)], None),
        ("V_FREXP_EXP_I32_F64", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 0), ("ABS", 1)], None),
    ]);
    const INPUTS: [u64; 16] = [
        12.5f64.to_bits(),            // 0.78125 · 2^4
        (-4.0f64).to_bits(),          // −0.5 · 2^3
        0.5f64.to_bits(),             // 0.5 · 2^0
        1.0f64.to_bits(),             // 0.5 · 2^1
        0.0f64.to_bits(),             // special → 0/0
        (-0.0f64).to_bits(),          // special → input/0
        f64::INFINITY.to_bits(),      // special → input/0
        f64::NEG_INFINITY.to_bits(),  // special → input/0
        0x7FF8_0000_0000_0001,        // NaN → input payload, 0
        0x0000_0000_0000_0001,        // smallest denormal → 0.5 · 2^−1073
        0x0000_0000_000C_0000,        // denormal 3·2^−1056 → 0.75 · 2^−1054
        0x000F_FFFF_FFFF_FFFF,        // largest denormal → (1−2^−52) · 2^−1022
        0x0010_0000_0000_0000,        // smallest normal → 0.5 · 2^−1021
        0x7FEF_FFFF_FFFF_FFFF,        // max normal → (1−2^−53) · 2^1024
        0x4059_0000_0000_0000,        // 100.0 → 0.78125 · 2^7
        0x800F_FFFF_FFFF_FFFF,        // negative denormal → −(1−2^−52) · 2^−1022
    ];
    // CPU mirror of the ISA semantics: e = topmost set bit of the 52-bit fraction − 1073
    // for denormals, biased exponent − 1022 for normals; mant = normalised [0.5,1) value.
    fn frexp_ref(bits: u64) -> (u64, i32) {
        let (h, l) = ((bits >> 32) as u32, bits as u32);
        let (e, m, s) = ((h >> 20) & 0x7FF, h & 0xF_FFFF, h & 0x8000_0000);
        if e == 0x7FF || (e == 0 && (m | l) == 0) {
            return (bits, 0);
        }
        if e != 0 {
            return ((((s | m | 0x3FE0_0000) as u64) << 32) | l as u64, e as i32 - 1022);
        }
        let top = if m != 0 { 63 - m.leading_zeros() } else { 31 - l.leading_zeros() };
        let f = ((m as u64) << 32) | l as u64;
        let ff = (f << (52 - top)) & 0x000F_FFFF_FFFF_FFFF;
        ((((s | 0x3FE0_0000 | (ff >> 32) as u32) as u64) << 32) | (ff & 0xFFFF_FFFF), top as i32 - 1073)
    }
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let x = INPUTS[l % INPUTS.len()];
        r[0] = x as u32;
        r[1] = (x >> 32) as u32;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let (mant, exp) = frexp_ref(INPUTS[l % INPUTS.len()]);
        assert_eq!(v[2] as u64 | (v[3] as u64) << 32, mant, "lane {l} v_frexp_mant_f64");
        assert_eq!(v[4] as i32, exp, "lane {l} v_frexp_exp_i32_f64");
        // negated source: mantissa flips its sign, exponent is unchanged
        assert_eq!(v[6] as u64 | (v[7] as u64) << 32, mant ^ 0x8000_0000_0000_0000, "lane {l} v_frexp_mant_f64 neg");
        assert_eq!(v[8] as i32, exp, "lane {l} v_frexp_exp_i32_f64 abs");
    }
}

/// v_frexp_mant_f32 / _f16 keep the input's sign, as the f64 one does (#580): HLSL frexp()
/// returns an unsigned mantissa, so −10.125 came out as +0.6328125 and −0 as +0.
#[test]
fn gpu_frexp_mant_f32_f16_keep_the_sign() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("V_FREXP_MANT_F32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 0)], None),
        ("V_FREXP_MANT_F32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + 0), ("NEG", 1)], None),
        ("V_FREXP_EXP_I32_F32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 0)], None),
        ("V_FREXP_MANT_F16", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 1)], None),
    ]);
    // (input, mantissa, exponent): mant · 2^exp = input with |mant| in [0.5, 1); 0 / inf / NaN pass through
    const F32: [(u32, u32, i32); 8] = [
        (0xC122_0000, 0xBF22_0000, 4),  // −10.125 → −0.6328125 · 2^4
        (0x4122_0000, 0x3F22_0000, 4),  // 10.125 → 0.6328125 · 2^4
        (0xBF80_0000, 0xBF00_0000, 1),  // −1 → −0.5 · 2^1
        (0xBE80_0000, 0xBF00_0000, -1), // −0.25 → −0.5 · 2^−1
        (0x8000_0000, 0x8000_0000, 0),  // −0 → −0
        (0x0000_0000, 0x0000_0000, 0),  // +0 → +0
        (0xFF80_0000, 0xFF80_0000, 0),  // −inf → −inf
        (0xC2C8_0000, 0xBF48_0000, 7),  // −100 → −0.78125 · 2^7
    ];
    // f16: −10.125 → −0.6328125, −1 → −0.5, −0 → −0, 3 → 0.75
    const F16: [(u32, u32); 4] = [(0xC910, 0xB910), (0xBC00, 0xB800), (0x8000, 0x8000), (0x4200, 0x3A00)];
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = F32[l % F32.len()].0;
        r[1] = F16[l % F16.len()].0;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let (x, mant, exp) = F32[l % F32.len()];
        assert_eq!(v[2], mant, "lane {l} v_frexp_mant_f32 {:#x}", x);
        assert_eq!(v[3], mant ^ 0x8000_0000, "lane {l} v_frexp_mant_f32 neg {:#x}", x);
        assert_eq!(v[4] as i32, exp, "lane {l} v_frexp_exp_i32_f32 {:#x}", x);
        let (h, hmant) = F16[l % F16.len()];
        assert_eq!(v[5] & 0xFFFF, hmant, "lane {l} v_frexp_mant_f16 {:#x}", h);
    }
}

/// Edge inputs of the f64 operations: |x| ≥ 2^63, values outside the f32 range, denormals,
/// signed zeros, ±inf and NaN.
const F64_EDGES: [u64; 22] = [
    0x0000_0000_0000_0000,       // +0
    0x8000_0000_0000_0000,       // −0
    0.5f64.to_bits(),
    (-0.5f64).to_bits(),
    (-1.5f64).to_bits(),
    2.5f64.to_bits(),
    4.0f64.to_bits(),
    123456789.75f64.to_bits(),
    (-4503599627370495.5f64).to_bits(),
    9223372036854775808.0f64.to_bits(),     // 2^63
    (-18446744073709551616.0f64).to_bits(), // −2^64
    1e300f64.to_bits(),
    (-1e300f64).to_bits(),
    1e-300f64.to_bits(),
    (-1e-300f64).to_bits(),
    0x0000_0000_0000_0001,                  // smallest denormal
    0x000F_FFFF_FFFF_FFFF,                  // largest denormal
    f64::MAX.to_bits(),
    f64::INFINITY.to_bits(),
    f64::NEG_INFINITY.to_bits(),
    0x7FF8_0000_0000_1234,                  // NaN
    4294967295.0f64.to_bits(),
];

fn f64_lanes(st: &mut KernelState, inputs: &[u64]) {
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let x = inputs[l % inputs.len()];
        (r[0], r[1]) = (x as u32, (x >> 32) as u32);
    }
}

/// v_floor, v_ceil, v_trunc and v_fract_f64 and the f64 to i32 and u32 conversions against
/// the CPU's IEEE results, bit for bit, including the sign of zero, |x| ≥ 2^63, ±inf and NaN.
#[test]
fn gpu_f64_rounding_and_conversions() {
    for wave64 in gpu_waves() {
        f64_rounding_and_conversions(wave64);
    }
}

fn f64_rounding_and_conversions(wave64: bool) {
    let p = prog(&[
        ("V_FLOOR_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)], None),
        ("V_CEIL_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
        ("V_TRUNC_F64", "ENC_VOP1", &[("VDST", 6), ("SRC0", V)], None),
        ("V_FRACT_F64", "ENC_VOP1", &[("VDST", 8), ("SRC0", V)], None),
        ("V_CVT_I32_F64", "ENC_VOP1", &[("VDST", 10), ("SRC0", V)], None),
        ("V_CVT_U32_F64", "ENC_VOP1", &[("VDST", 11), ("SRC0", V)], None),
        // the inline constant 0 compiles as a constant, where 0.0 − floor(0.0) gave −0
        ("V_FRACT_F64", "ENC_VOP1", &[("VDST", 12), ("SRC0", 128)], None),
    ]);
    let mut st = KernelState::default();
    f64_lanes(&mut st, &F64_EDGES);
    let (r, lanes) = run_wave(&p, &st, wave64);
    let same = |got: f64, want: f64| got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
    let mut bad = Vec::new();
    for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
        let x = f64::from_bits(F64_EDGES[l % F64_EDGES.len()]);
        // V_FRACT_F64 is x − floor(x) kept below 1.0, +0 for ±0, and NaN for ±inf and NaN
        let fract = if x.is_finite() { (x - x.floor()).min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF)) } else { f64::NAN };
        for (name, got, want) in [
            ("floor", pair(v, 2), x.floor()),
            ("ceil", pair(v, 4), x.ceil()),
            ("trunc", pair(v, 6), x.trunc()),
            ("fract", pair(v, 8), fract),
        ] {
            if !same(got, want) {
                bad.push(format!("v_{name}_f64({x:e}) = {got:e}, want {want:e}"));
            }
        }
        if pair(v, 12).to_bits() != 0 {
            bad.push(format!("v_fract_f64(inline 0) = {:e}, want +0", pair(v, 12)));
        }
        // saturating, and NaN gives 0, which is what Rust's `as` does
        if v[10] as i32 != x as i32 {
            bad.push(format!("v_cvt_i32_f64({x:e}) = {}, want {}", v[10] as i32, x as i32));
        }
        if v[11] != x as u32 {
            bad.push(format!("v_cvt_u32_f64({x:e}) = {}, want {}", v[11], x as u32));
        }
    }
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "wave{lanes}:\n{}", bad.join("\n"));
}

/// v_sqrt_f64 and v_rsq_f64 over the whole f64 range. Denormals and values outside the f32
/// range get real roots within an ulp of the CPU's, a negative x gives NaN and −0 gives −0.
#[test]
fn gpu_f64_roots() {
    for wave64 in gpu_waves() {
        f64_roots(wave64);
    }
}

fn f64_roots(wave64: bool) {
    let p = prog(&[
        ("V_SQRT_F64", "ENC_VOP1", &[("VDST", 2), ("SRC0", V)], None),
        ("V_RSQ_F64", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)], None),
        ("V_RCP_F64", "ENC_VOP1", &[("VDST", 6), ("SRC0", V)], None),
    ]);
    let mut st = KernelState::default();
    f64_lanes(&mut st, &F64_EDGES);
    let (r, lanes) = run_wave(&p, &st, wave64);
    let ulps =|got: f64, want: f64| -> u64 {
        if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
            0
        } else if got.is_nan() || want.is_nan() || got.is_sign_negative() != want.is_sign_negative() {
            u64::MAX
        } else {
            got.to_bits().abs_diff(want.to_bits())
        }
    };
    let mut bad = Vec::new();
    for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
        let x = f64::from_bits(F64_EDGES[l % F64_EDGES.len()]);
        let checks = [("sqrt", pair(v, 2), x.sqrt(), 1), ("rsq", pair(v, 4), 1.0 / x.sqrt(), 2), ("rcp", pair(v, 6), 1.0 / x, 1)];
        for (name, got, want, tol) in checks {
            if ulps(got, want) > tol {
                bad.push(format!("v_{name}_f64({x:e}) = {got:e}, want {want:e}"));
            }
        }
    }
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "wave{lanes}:\n{}", bad.join("\n"));
}

/// v_ldexp_f64 = x · 2^n, rounded once, for every i32 n: results that over- or underflow,
/// denormal results, exponents beyond the f32 range of 2^n.
#[test]
fn gpu_ldexp_f64() {
    for wave64 in gpu_waves() {
        ldexp_f64(wave64);
    }
}

fn ldexp_f64(wave64: bool) {
    let p = prog(&[("V_LDEXP_F64", "ENC_VOP3", &[("VDST", 4), ("SRC0", V), ("SRC1", V + 2)], None)]);
    // 2^e as f64 bits for a normal e
    const fn p2(e: i32) -> u64 {
        ((e + 1023) as u64) << 52
    }
    const ONE: u64 = p2(0);
    const CASES: [(u64, i32, u64); 21] = [
        (ONE, 0, ONE),
        (ONE, 1023, p2(1023)),
        (ONE, 1024, 0x7FF0_0000_0000_0000),                 // overflows to inf
        (ONE, -1022, p2(-1022)),                            // smallest normal
        (ONE, -1074, 1),                                    // smallest denormal
        (ONE, -1075, 0),                                    // half of it, a tie that rounds to even 0
        (1.5f64.to_bits(), -1074, 2),                       // 1.5 · 2^−1074, a tie that rounds to even 2
        (1.5f64.to_bits(), -1075, 1),                       // 0.75 · 2^−1074 rounds to 1
        (1, 2000, p2(926)),                                 // 2^−1074 · 2^2000
        (1, 1074, ONE),                                     // back to 1.0
        (p2(1023), -2046, 1 << 51),                         // 2^−1023, a denormal
        (1e300f64.to_bits(), -2000, 0x0137_E43C_8800_759C),  // only the exponent field moves
        (1e300f64.to_bits(), -3000, 0),                     // underflows to 0
        ((-2.0f64).to_bits(), 200, p2(201) | 1 << 63),      // −2^201
        (2.0f64.to_bits(), -200, p2(-199)),
        (ONE, i32::MAX, 0x7FF0_0000_0000_0000),             // inf
        ((-1.0f64).to_bits(), i32::MIN, 1 << 63),           // −0
        (1 << 63, 5, 1 << 63),                              // −0 stays −0
        (0x7FF0_0000_0000_0000, -5000, 0x7FF0_0000_0000_0000), // inf stays inf
        (0x7FF8_0000_0000_1234, 7, 0x7FF8_0000_0000_1234),  // NaN stays NaN
        (0, 3000, 0),                                       // 0 stays 0
    ];
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (x, n, _) = CASES[l % CASES.len()];
        (r[0], r[1], r[2]) = (x as u32, (x >> 32) as u32, n as u32);
    }
    let (r, lanes) = run_wave(&p, &st, wave64);
    let mut bad = Vec::new();
    for (l, v) in r.vgpr.iter().take(lanes).enumerate() {
        let (x, n, want) = CASES[l % CASES.len()];
        let (got, want, x) = (pair(v, 4), f64::from_bits(want), f64::from_bits(x));
        if !(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())) {
            bad.push(format!("v_ldexp_f64({x:e}, {n}) = {got:e} ({:#018x}), want {want:e}", got.to_bits()));
        }
    }
    bad.sort();
    bad.dedup();
    assert!(bad.is_empty(), "wave{lanes}:\n{}", bad.join("\n"));
}

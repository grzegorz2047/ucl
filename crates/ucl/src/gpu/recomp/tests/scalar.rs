use super::*;

#[test]
fn geometry_wave32_rejects_cross_half_operations() {
    let one = |name: &str, enc: &str, fields: &[(&str, u64)]| encode(name, enc, fields, None).unwrap();

    let lane = one("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V)]);
    assert!(super::super::geometry_wave32_hazards(&lane).contains("cross-half lane exchange"));

    let branch = one("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 0)]);
    assert!(super::super::geometry_wave32_hazards(&branch).contains("branch on a whole-wave mask"));

    let reduce = one("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 126)]);
    assert!(super::super::geometry_wave32_hazards(&reduce).contains("whole-wave mask reduction"));

    let compare = one("S_CMP_EQ_U64", "ENC_SOPC", &[("SSRC0", 126), ("SSRC1", 106)]);
    assert!(super::super::geometry_wave32_hazards(&compare).contains("scalar condition from a whole-wave mask"));

    let mut scalar = one("S_AND_B64", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 126), ("SSRC1", 106)]);
    scalar.extend(one("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
    assert!(super::super::geometry_wave32_hazards(&scalar).contains("branch on a half-local scalar condition"));

    // a prefix count over EXEC, VCC or a v_cmp result in an SGPR pair; the lane index is fine
    for mask in [126, 107, 10] {
        let count = one("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", mask), ("SRC1", 128)]);
        assert!(super::super::geometry_wave32_hazards(&count).contains("prefix count over a whole-wave mask"), "SRC0 {mask}");
    }
    let mut lane = one("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 193), ("SRC1", 128)]);
    lane.extend(one("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 193), ("SRC1", V + 1)]));
    assert!(super::super::geometry_wave32_hazards(&lane).is_empty());

    // a v_cmp into s[0:1]: a mask, its 32-bit words too
    let cmp = one("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 168), ("SRC1", V)]);
    let mut reduce = cmp.clone();
    reduce.extend(one("S_BCNT1_I32_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 0)]));
    assert!(super::super::geometry_wave32_hazards(&reduce).contains("whole-wave mask reduction"));
    let mut reduce = one("S_FF1_I32_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 106)]);
    reduce.extend(one("S_FLBIT_I32_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 127)]));
    assert!(super::super::geometry_wave32_hazards(&reduce).contains("whole-wave mask reduction"));
    let mut branch = cmp.clone();
    branch.extend(one("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)]));
    branch.extend(one("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
    assert!(super::super::geometry_wave32_hazards(&branch).contains("branch on a half-local scalar condition"));
    // the same scalar work on a non-mask SGPR stays accepted
    let mut plain = one("S_BCNT1_I32_B32", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 4)]);
    plain.extend(one("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)]));
    plain.extend(one("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0)]));
    plain.extend(one("S_ENDPGM", "ENC_SOPP", &[]));
    assert!(super::super::geometry_wave32_hazards(&plain).is_empty());
}

#[test]
fn geometry_wave_path_selection_preserves_native_wave64() {
    assert!(super::super::pso::wave32_only(32, 32));
    assert!(!super::super::pso::wave32_only(32, 64));
    assert!(!super::super::pso::wave32_only(64, 64));
    // a VS / PS: the driver picks, so any range with 32 lanes gets the 32-lane form (#42)
    assert!(super::super::pso::graphics_wave32(32, 32));
    assert!(super::super::pso::graphics_wave32(32, 64));
    assert!(!super::super::pso::graphics_wave32(64, 64));
}

#[test]
fn hlsl_is_generated_for_straight_line_and_branches() {
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 133)], None),
        ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 133)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    assert_eq!(t.blocks, 3, "{}", t.hlsl);
    // forward branches only: a plain `if`, no loop and no block dispatch on pc
    assert!(t.hlsl.contains("if (!(") && !t.hlsl.contains("pc ==") && !t.hlsl.contains("for (;;)") && t.hlsl.contains("[WaveSize(64)]"), "{}", t.hlsl);
    // the guarded block chain (fallback form) for the same program
    // (an option, not the environment variable: other tests translate at the same time)
    let g = translate(&code, &Options { structured: false, ..Options::default() }).unwrap();
    assert!(g.hlsl.contains("if (pc == 0u)") && !g.hlsl.contains("while"), "{}", g.hlsl);
    // a backward branch: only its range becomes a loop
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 133)], None),
        ("S_SUB_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None), // back to s_sub
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    // only the range of the backward branch loops; its condition is the loop's exit test
    assert!(t.hlsl.contains("[loop] for (;;)") && t.hlsl.contains("break;") && !t.hlsl.contains("pc =="), "{}", t.hlsl);
    let t = translate(&prog(&[("V_ADD_F32", "ENC_VOP2", &[("VDST", 1), ("SRC0", V + 2), ("VSRC1", 3)], None)]), &Options::default()).unwrap();
    assert!(!t.hlsl.contains("pc =="), "{}", t.hlsl);
    // unknown to the recompiler: reported, HLSL still produced
    let t = translate(&prog(&[("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 0), ("VSRC", 0), ("ATTR", 0)], None)]), &Options::default()).unwrap();
    assert_eq!(t.unsupported.get("v_interp_p1_f32"), Some(&1));
    let _ = Mode::Kernel;
}

#[test]
fn scalar_bfe_64_handles_unsigned_signed_and_zero_width() {
    let code = prog(&[
        ("S_BFE_U64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 4), ("SSRC1", 8)], None),
        ("S_BFE_I64", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 4), ("SSRC1", 9)], None),
        ("S_BFE_U64", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 4), ("SSRC1", 10)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("& (0xFFFFFFFFFFFFFFFFull >> (64u -") && t.hlsl.contains("(int64_t)(t") && t.hlsl.contains("== 0u) ? 0ull"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn scalar_bitcmp_64_selects_the_indexed_half() {
    let code = prog(&[
        ("S_BITCMP1_B64", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 8)], None),
        ("S_BITCMP0_B64", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 9)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("select((s8 & 32u) == 0u, s4, s5)") && t.hlsl.contains("select((s9 & 32u) == 0u, s4, s5)"), "{}", t.hlsl);
    assert!(t.hlsl.contains("scc = (uint)(") && t.hlsl.contains("== 0u);"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn scalar_64_bit_count_scan_and_set_cluster() {
    let code = prog(&[
        ("S_BCNT0_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 4)], None),
        ("S_FF0_I32_B64", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 4)], None),
        ("S_FLBIT_I32_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 4)], None),
        ("S_BITSET1_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 10)], None),
        ("S_BITSET0_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 11)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("64u - countbits(s4) - countbits(s5)") && t.hlsl.contains("firstbitlow(~s4)"), "{}", t.hlsl);
    assert!(t.hlsl.contains("31u - firstbithigh(s5)") && t.hlsl.contains("s7 | select((s10 & 32u) != 0u") && t.hlsl.contains("s6 & ~select((s11 & 32u) == 0u"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn scalar_signed_leading_bit_scans() {
    let code = prog(&[
        ("S_FLBIT_I32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 4)], None),
        ("S_FLBIT_I32_I64", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 6)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("ffbh_i(s4)"), "{}", t.hlsl);
    // i64: normalize on the 64-bit sign, then scan the high half first and the low half second
    assert!(t.hlsl.contains("select((int)s7 < 0, ~s6, s6)") && t.hlsl.contains("select((int)s7 < 0, ~s7, s7)"), "{}", t.hlsl);
    assert!(t.hlsl.contains("31u - firstbithigh(") && t.hlsl.contains("63u - firstbithigh(") && t.hlsl.contains("0xFFFFFFFFu"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn scalar_relative_move_cluster() {
    let code = prog(&[
        ("S_MOVRELS_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 10)], None),
        ("S_MOVRELS_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 10)], None),
        ("S_MOVRELD_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 10)], None),
        ("S_MOVRELD_B64", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 10)], None),
        ("S_MOVRELSD_2_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 10)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("switch (m0)") && t.hlsl.contains("switch ((m0 & 0x3FFu))") && t.hlsl.contains("switch (((m0 >> 16) & 0x3FFu))"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn gpu_scalar_relative_moves() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 130)], None),
        ("S_MOVRELS_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 10)], None),
        ("S_MOVRELS_B64", "ENC_SOP1", &[("SDST", 2), ("SSRC0", 10)], None),
        ("S_MOVRELD_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 10)], None),
        ("S_MOVRELD_B64", "ENC_SOP1", &[("SDST", 24), ("SSRC0", 10)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(0x0003_0001)),
        ("S_MOVRELSD_2_B32", "ENC_SOP1", &[("SDST", 30), ("SSRC0", 10)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[10..14].copy_from_slice(&[100, 101, 102, 103]);
    let r = runner::run_code(&code, &st, &[]).unwrap();
    assert_eq!((r.sgpr[0], r.sgpr[2], r.sgpr[3]), (102, 102, 103), "relative scalar reads");
    assert_eq!((r.sgpr[22], r.sgpr[26], r.sgpr[27]), (100, 100, 101), "relative scalar writes");
    assert_eq!(r.sgpr[33], 101, "split source/destination offsets");
}

/// v_swaprel_b32: both sides are read-write (fixed VDST + the VGPR at SRC0 + M0); emitted
/// as the same bounded switch over M0 as v_movrel, both old values captured before writes.
#[test]
fn v_swaprel_b32_uses_the_m0_relative_switch() {
    let code = prog(&[("V_SWAPREL_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 10)], None)]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    // old VDST captured; the M0-relative register read into another temporary
    assert!(t.hlsl.contains("uint t1 = v5;"), "{}", t.hlsl);
    assert!(t.hlsl.contains("uint t2 = 0u; switch (m0) { case 0u: t2 = v10; break; default: break; }"), "{}", t.hlsl);
    // EXEC-gated exchange of the two captured values
    assert!(t.hlsl.contains("if (lanebit(exec_lo, exec_hi)) { v5 = t2; switch (m0) { case 0u: v10 = t1; break; default: break; } }"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn gpu_v_swaprel_b32() {
    if !gpu_ready() {
        return;
    }
    let p = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 131)], None), // m0 = 3
        ("V_SWAPREL_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 10)], None), // v5 <-> v13
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)], None), // exec = s[30:31]: even lanes
        ("V_SWAPREL_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 11)], None), // v6 <-> v14 (active only)
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)], None), // exec = s[32:33]: all lanes
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 129)], None), // m0 = 1
        ("V_SWAPREL_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", V + 6)], None), // v7 <-> v7: no-op
        // relative targets lie within the program's VGPRs (as in gpu_v_movrel): v15 used directly
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", V + 15)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[30] = 0x5555_5555;
    st.sgpr[31] = 0x5555_5555;
    st.sgpr[32] = 0xFFFF_FFFF;
    st.sgpr[33] = 0xFFFF_FFFF;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[5] = 1000 + l as u32;
        r[13] = 2000 + l as u32;
        r[6] = 3000 + l as u32;
        r[14] = 4000 + l as u32;
        r[7] = 700 + l as u32;
    }
    let r = runner::run_program(&p, &st, &[]).unwrap().0;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        assert_eq!((v[5], v[13]), (2000 + l as u32, 1000 + l as u32), "lane {l} ordinary swap");
        let expected = if l % 2 == 0 { (4000 + l as u32, 3000 + l as u32) } else { (3000 + l as u32, 4000 + l as u32) };
        assert_eq!((v[6], v[14]), expected, "lane {l} EXEC-gated swap");
        assert_eq!(v[7], 700 + l as u32, "lane {l} overlapping swap is a no-op");
    }
    assert_eq!((r.sgpr[126], r.sgpr[127]), (0xFFFF_FFFF, 0xFFFF_FFFF), "exec restored");
}

#[test]
fn atomic_inc_dec_x2_encoding_families() {
    let code = prog(&[
        ("BUFFER_ATOMIC_INC_X2", "ENC_MUBUF", &[("VDATA", 4), ("VADDR", 8), ("SRSRC", 0), ("SOFFSET", 128)], None),
        ("BUFFER_ATOMIC_DEC_X2", "ENC_MUBUF", &[("VDATA", 6), ("VADDR", 8), ("SRSRC", 0), ("SOFFSET", 128)], None),
        ("FLAT_ATOMIC_INC_X2", "ENC_FLAT", &[("VDST", 10), ("ADDR", 12), ("DATA", 14)], None),
        ("FLAT_ATOMIC_DEC_X2", "ENC_FLAT", &[("VDST", 16), ("ADDR", 12), ("DATA", 18)], None),
        ("GLOBAL_ATOMIC_INC_X2", "ENC_FLAT_GLBL", &[("VDST", 20), ("ADDR", 22), ("DATA", 24), ("SADDR", 2)], None),
        ("GLOBAL_ATOMIC_DEC_X2", "ENC_FLAT_GLBL", &[("VDST", 26), ("ADDR", 22), ("DATA", 28), ("SADDR", 2)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert_eq!(t.hlsl.matches("InterlockedCompareExchange64").count(), 6, "{}", t.hlsl);
    assert!(t.hlsl.contains(") ? (uint64_t)0 :") && t.hlsl.contains("== (uint64_t)0 ||"), "{}", t.hlsl);
    // memory above 4 GiB: every access of the CAS loop (its first read too) goes through the
    // window accessors
    let w = translate(&code, &Options { mem_windows: 2, ..Default::default() }).unwrap();
    assert!(!w.hlsl.contains("mem.Load<") && w.hlsl.matches("= ucl_mLoad2(").count() >= 6, "{}", w.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&w.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}
{}", w.hlsl));
    }
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
    }
}

/// *_atomic_fcmpswap_x2 (buffer / flat / global): 64-bit IEEE-754 float compare-swap in a
/// bounded u64 CAS loop (`-0.0 == +0.0`, `NaN != NaN`, no `DoubleExtensions` required).
/// Deterministic emitted text on all three encoding families, plus multi-window & direct DXIL.
#[test]
fn atomic_fcmpswap_x2_uses_ieee_64_bit_cas() {
    let code = prog(&[
        ("BUFFER_ATOMIC_FCMPSWAP_X2", "ENC_MUBUF", &[("VDATA", 4), ("VADDR", 8), ("SRSRC", 2), ("SOFFSET", 128), ("OFFEN", 1), ("GLC", 1)], None),
        ("FLAT_ATOMIC_FCMPSWAP_X2", "ENC_FLAT", &[("VDST", 12), ("ADDR", 14), ("DATA", 16), ("GLC", 1)], None),
        ("GLOBAL_ATOMIC_FCMPSWAP_X2", "ENC_FLAT_GLBL", &[("VDST", 20), ("ADDR", 22), ("DATA", 24), ("SADDR", 2), ("GLC", 1)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    // bounded IEEE-754 float CAS loop using atomic Or-0 initial load, pure u64 bitwise checks,
    // and InterlockedCompareExchange64 (no tearing 64-bit Load2 on mismatch early-exit)
    assert!(!t.hlsl.contains("mem.Load2("), "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("mem.InterlockedOr64(").count(), 3, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("mem.InterlockedCompareExchange64(").count(), 3, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("0x7FF0000000000000ull").count(), 3, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("0x7FFFFFFFFFFFFFFFull").count(), 6, "{}", t.hlsl);
    // [DATA:DATA+1] is the swap value, [DATA+2:DATA+3] the compare value (128-bit operand)
    assert!(t.hlsl.contains("_v = (uint64_t)v4 | ((uint64_t)v5 << 32); uint64_t") && t.hlsl.contains("_cmp = (uint64_t)v6 | ((uint64_t)v7 << 32);"), "{}", t.hlsl);
    assert!(t.hlsl.contains("_cmp = (uint64_t)v18 | ((uint64_t)v19 << 32);"), "{}", t.hlsl);
    assert!(t.hlsl.contains("_cmp = (uint64_t)v26 | ((uint64_t)v27 << 32);"), "{}", t.hlsl);
    // 8-byte alignment of all three cells; the buffer form's bounds check reads records in dwords
    assert_eq!(t.hlsl.matches("& ~7u;").count(), 3, "{}", t.hlsl);
    assert!(t.hlsl.contains("_off + 8u <= s10"), "{}", t.hlsl);
    // GLC returns the old u64 as a low / high dword pair – in place in VDATA for the buffer
    // form, into VDST for flat / global
    assert_eq!(t.hlsl.matches("_old >> 32").count(), 3, "{}", t.hlsl);
    assert!(t.hlsl.contains("v4 = (uint)t") && t.hlsl.contains("v5 = (uint)(t"), "{}", t.hlsl);
    assert!(t.hlsl.contains("v12 = (uint)t") && t.hlsl.contains("v13 = (uint)(t"), "{}", t.hlsl);
    assert!(t.hlsl.contains("v20 = (uint)t") && t.hlsl.contains("v21 = (uint)(t"), "{}", t.hlsl);
    let w = translate(&code, &Options { mem_windows: 2, ..Default::default() }).unwrap();
    assert!(!w.hlsl.contains("ucl_mLoad2(t"), "{}", w.hlsl);
    assert_eq!(w.hlsl.matches("ucl_mInterlockedOr64(t").count(), 3, "{}", w.hlsl);
    assert_eq!(w.hlsl.matches("ucl_mInterlockedCompareExchange64(t").count(), 3, "{}", w.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        super::super::dxc::compile(&w.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", w.hlsl));
        for mem_windows in [1, 2, 2 | super::super::HEAP_WINDOWS] {
            let o = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split: true, mem_windows, sampler_base: 0 };
            crate::gpu::dxil::kernel::translate_full(&code, o).unwrap_or_else(|e| panic!("dxil windows={mem_windows:#x}: {e}"));
        }
    }
}

/// *_atomic_fmin_x2 / fmax_x2 (buffer / flat / global): f64 min / max as one native 64-bit
/// integer atomic picked by the operand's sign, like the f32 forms – no CAS loop.
#[test]
fn atomic_fmin_fmax_x2_are_native_64_bit_atomics() {
    let code = prog(&[
        ("BUFFER_ATOMIC_FMIN_X2", "ENC_MUBUF", &[("VDATA", 4), ("VADDR", 8), ("SRSRC", 2), ("SOFFSET", 128), ("OFFEN", 1), ("GLC", 1)], None),
        ("BUFFER_ATOMIC_FMAX_X2", "ENC_MUBUF", &[("VDATA", 6), ("VADDR", 8), ("SRSRC", 2), ("SOFFSET", 128), ("OFFEN", 1)], None),
        ("FLAT_ATOMIC_FMIN_X2", "ENC_FLAT", &[("VDST", 10), ("ADDR", 12), ("DATA", 14), ("GLC", 1)], None),
        ("FLAT_ATOMIC_FMAX_X2", "ENC_FLAT", &[("VDST", 16), ("ADDR", 12), ("DATA", 18)], None),
        ("GLOBAL_ATOMIC_FMIN_X2", "ENC_FLAT_GLBL", &[("VDST", 20), ("ADDR", 22), ("DATA", 24), ("SADDR", 2), ("GLC", 1)], None),
        ("GLOBAL_ATOMIC_FMAX_X2", "ENC_FLAT_GLBL", &[("VDST", 26), ("ADDR", 22), ("DATA", 28), ("SADDR", 2)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(!t.hlsl.contains("InterlockedCompareExchange64"), "{}", t.hlsl);
    // one signed and one unsigned branch per instruction, chosen at +inf's bits
    assert_eq!(t.hlsl.matches("<= 0x7FF0000000000000ull)").count(), 6, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("mem.InterlockedMin64(").count(), 6, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("mem.InterlockedMax64(").count(), 6, "{}", t.hlsl);
    assert_eq!(t.hlsl.matches("& ~7u;").count(), 6, "{}", t.hlsl);
    // memory above 4 GiB: the program's atomics go through the window accessors (whose own
    // bodies call mem / mem1)
    let w = translate(&code, &Options { mem_windows: 2, ..Default::default() }).unwrap();
    assert_eq!(w.hlsl.matches("ucl_mInterlockedMin64(t").count(), 6, "{}", w.hlsl);
    assert_eq!(w.hlsl.matches("ucl_mInterlockedMax64(t").count(), 6, "{}", w.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        super::super::dxc::compile(&w.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", w.hlsl));
        direct_check(&code, &Options { mem_windows: 2, ..Default::default() });
        direct_check(&code, &Options { mem_windows: 2, heap_windows: true, ..Default::default() });
    }
}

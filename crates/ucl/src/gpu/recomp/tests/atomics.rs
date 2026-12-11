use super::*;

/// Instructions first met in XboxBvhBuilder.dll's shaders: global atomics (float min / max by
/// a CAS loop), 8 / 16-bit buffer loads / stores and 8 / 16-bit LDS accesses – neighbouring
/// lanes share dwords, so a non-atomic read-modify-write would lose writes.
#[test]
fn gpu_global_atomics_and_sub_dword_access() {
    if !gpu_ready() {
        return;
    }
    let glbl = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_FLAT_GLBL", f, None).unwrap();
    let mubuf = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_MUBUF", f, None).unwrap();
    let ds = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_DS", f, None).unwrap();
    let mut code = Vec::new();
    // global atomics on s[2:3] + v30 (= 0 for every lane) + offset
    code.extend(glbl("GLOBAL_ATOMIC_ADD", &[("VDST", 40), ("ADDR", 30), ("DATA", 31), ("SADDR", 2), ("OFFSET", 0), ("GLC", 1)]));
    code.extend(glbl("GLOBAL_ATOMIC_SUB", &[("VDST", 41), ("ADDR", 30), ("DATA", 35), ("SADDR", 2), ("OFFSET", 4)]));
    code.extend(glbl("GLOBAL_ATOMIC_FMAX", &[("VDST", 42), ("ADDR", 30), ("DATA", 32), ("SADDR", 2), ("OFFSET", 8)]));
    code.extend(glbl("GLOBAL_ATOMIC_FMIN", &[("VDST", 43), ("ADDR", 30), ("DATA", 32), ("SADDR", 2), ("OFFSET", 12)]));
    code.extend(glbl("GLOBAL_ATOMIC_SMAX", &[("VDST", 44), ("ADDR", 30), ("DATA", 33), ("SADDR", 2), ("OFFSET", 16)]));
    // V# s[24:27]: raw at 0x700; short at lane*2, byte at 0x80 + lane (offen)
    code.extend(mubuf("BUFFER_STORE_SHORT", &[("VDATA", 34), ("VADDR", 2), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    code.extend(mubuf("BUFFER_STORE_BYTE", &[("VDATA", 36), ("VADDR", 3), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    code.extend(mubuf("BUFFER_LOAD_USHORT", &[("VDATA", 45), ("VADDR", 2), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    code.extend(mubuf("BUFFER_LOAD_SSHORT", &[("VDATA", 46), ("VADDR", 2), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    code.extend(mubuf("BUFFER_LOAD_UBYTE", &[("VDATA", 47), ("VADDR", 3), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    code.extend(mubuf("BUFFER_LOAD_SBYTE", &[("VDATA", 48), ("VADDR", 3), ("SRSRC", 6), ("SOFFSET", 128), ("OFFEN", 1)]));
    // LDS: 16-bit at lane*2, 8-bit at 256 + lane; after the barrier read the neighbour's (lane ^ 1)
    code.extend(ds("DS_WRITE_B16", &[("ADDR", 2), ("DATA0", 34)]));
    code.extend(ds("DS_WRITE_B8", &[("ADDR", 4), ("DATA0", 36)]));
    code.extend(encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
    code.extend(ds("DS_READ_U16", &[("VDST", 49), ("ADDR", 5)]));
    code.extend(ds("DS_READ_I16", &[("VDST", 50), ("ADDR", 5)]));
    code.extend(ds("DS_READ_U8", &[("VDST", 51), ("ADDR", 6)]));
    code.extend(ds("DS_READ_I8", &[("VDST", 52), ("ADDR", 6)]));
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[2] = 0x600;
    st.sgpr[24..28].copy_from_slice(&[0x700, 0, 0x200, 0]);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l32 = l as u32;
        r[2] = 2 * l32;
        r[3] = 0x80 + l32;
        r[4] = 256 + l32;
        r[5] = 2 * (l32 ^ 1);
        r[6] = 256 + (l32 ^ 1);
        r[30] = 0;
        r[31] = l32 + 1;
        r[32] = f(l as f32 - 20.5);
        r[33] = (l as i32 - 30) as u32;
        r[34] = 0xAB00 + l32;
        r[35] = 1;
        r[36] = 0x90 + l32;
    }
    let mut mem = vec![0u32; 1024];
    mem[0x604 / 4] = 1000;
    mem[0x608 / 4] = f32::NEG_INFINITY.to_bits();
    mem[0x60C / 4] = f32::INFINITY.to_bits();
    mem[0x610 / 4] = (-100i32) as u32;
    let r = runner::run_code(&code, &st, &mem).unwrap();
    assert_eq!(r.mem[0x600 / 4], 64 * 65 / 2, "global_atomic_add");
    let mut olds: Vec<u32> = r.vgpr.iter().map(|v| v[40]).collect();
    olds.sort_unstable();
    olds.dedup();
    assert_eq!(olds.len(), 64, "global_atomic_add with GLC returns 64 distinct old values");
    assert_eq!(r.mem[0x604 / 4], 1000 - 64, "global_atomic_sub");
    assert_eq!(f32::from_bits(r.mem[0x608 / 4]), 42.5, "global_atomic_fmax");
    assert_eq!(f32::from_bits(r.mem[0x60C / 4]), -20.5, "global_atomic_fmin");
    assert_eq!(r.mem[0x610 / 4] as i32, 33, "global_atomic_smax");
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let (s, b) = (0xAB00 + l as u32, 0x90 + l as u32);
        let n = l ^ 1;
        assert_eq!((r.mem[(0x700 + 2 * l) / 4] >> (16 * (l % 2))) & 0xFFFF, s, "lane {l}: buffer_store_short");
        assert_eq!((r.mem[(0x780 + l) / 4] >> (8 * (l % 4))) & 0xFF, b, "lane {l}: buffer_store_byte");
        assert_eq!((v[45], v[46]), (s, s | 0xFFFF_0000), "lane {l}: buffer_load_ushort / sshort");
        assert_eq!((v[47], v[48]), (b, b | 0xFFFF_FF00), "lane {l}: buffer_load_ubyte / sbyte");
        let (sn, bn) = (0xAB00 + n as u32, 0x90 + n as u32);
        assert_eq!((v[49], v[50]), (sn, sn | 0xFFFF_0000), "lane {l}: ds_read_u16 / i16 of the neighbour");
        assert_eq!((v[51], v[52]), (bn, bn | 0xFFFF_FF00), "lane {l}: ds_read_u8 / i8 of the neighbour");
    }
}

/// LDS subtracts of a register: one slot per lane without and with the old value returned, and
/// one slot all lanes subtract from. NVIDIA's Blackwell drivers refuse a pipeline (E_OUTOFMEMORY)
/// with a group-shared subtract or an add of a negated value.
#[test]
fn gpu_ds_sub_u32_of_a_register() {
    if !gpu_ready() {
        return;
    }
    let ds = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_DS", f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let barrier = encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap();
    let mut code = Vec::new();
    for (a, d) in [(1, 2), (3, 4), (5, 6)] {
        code.extend(ds("DS_WRITE_B32", &[("ADDR", a), ("DATA0", d)]));
    }
    code.extend(&barrier);
    code.extend(ds("DS_SUB_U32", &[("ADDR", 1), ("DATA0", 7)]));
    code.extend(ds("DS_SUB_RTN_U32", &[("VDST", 10), ("ADDR", 3), ("DATA0", 7)]));
    code.extend(ds("DS_SUB_U32", &[("ADDR", 5), ("DATA0", 7)]));
    code.extend(&barrier);
    for (d, a) in [(11, 1), (12, 3), (13, 5)] {
        code.extend(ds("DS_READ_B32", &[("VDST", d), ("ADDR", a)]));
    }
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l = l as u32;
        r[1] = 4 * l;
        r[2] = 10 * l; // below the subtrahend of some lanes: wraps
        r[3] = 512 + 4 * l;
        r[4] = 5000 + l;
        r[5] = 1024;
        r[6] = 1_000_000;
        r[7] = 3 * l + 100;
    }
    let total: u32 = (0..64).map(|l| 3 * l + 100).sum();
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for (l, v) in r.vgpr.iter().enumerate() {
        let l = l as u32;
        let x = 3 * l + 100;
        assert_eq!(v[11], (10 * l).wrapping_sub(x), "lane {l}: ds_sub_u32");
        assert_eq!((v[10], v[12]), (5000 + l, 5000 + l - x), "lane {l}: ds_sub_rtn_u32 (old, new)");
        assert_eq!(v[13], 1_000_000 - total, "lane {l}: the shared slot");
    }
}

/// The instructions added for code outside the retail pack: global inc / dec / csub /
/// 64-bit add, LDS signed min / max, cmpst, mskor, float add (CAS loops), global sub-dword
/// and d16 accesses, scratch, SAD / lerp, the division helpers, saturating adds, packs, swap.
#[test]
fn gpu_more_atomics_sub_dword_scratch_valu() {
    if !gpu_ready() {
        return;
    }
    let enc = |n: &'static str, e: &'static str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let glbl = |n: &'static str, f: &[(&str, u64)]| enc(n, "ENC_FLAT_GLBL", f);
    let ds = |n: &'static str, f: &[(&str, u64)]| enc(n, "ENC_DS", f);
    let vop3 = |n: &'static str, f: &[(&str, u64)]| enc(n, "ENC_VOP3", f);
    let mut code = Vec::new();
    // global atomics at 0x600 + offset (s[2:3] + v30 = 0)
    code.extend(glbl("GLOBAL_ATOMIC_INC", &[("ADDR", 30), ("DATA", 21), ("SADDR", 2), ("OFFSET", 0)]));
    code.extend(glbl("GLOBAL_ATOMIC_DEC", &[("ADDR", 30), ("DATA", 21), ("SADDR", 2), ("OFFSET", 4)]));
    code.extend(glbl("GLOBAL_ATOMIC_CSUB", &[("ADDR", 30), ("DATA", 35), ("SADDR", 2), ("OFFSET", 8)]));
    code.extend(glbl("GLOBAL_ATOMIC_ADD_X2", &[("ADDR", 30), ("DATA", 38), ("SADDR", 2), ("OFFSET", 16)]));
    code.extend(glbl("GLOBAL_ATOMIC_INC_X2", &[("ADDR", 30), ("DATA", 90), ("SADDR", 2), ("OFFSET", 24)]));
    code.extend(glbl("GLOBAL_ATOMIC_DEC_X2", &[("ADDR", 30), ("DATA", 90), ("SADDR", 2), ("OFFSET", 32)]));
    // LDS: initial values, then the atomics, then read back
    for (a, v) in [(7, 8), (17, 9), (18, 10), (19, 12), (20, 15)] {
        code.extend(ds("DS_WRITE_B32", &[("ADDR", a), ("DATA0", v)]));
    }
    code.extend(enc("S_BARRIER", "ENC_SOPP", &[]));
    code.extend(ds("DS_MAX_I32", &[("ADDR", 7), ("DATA0", 33)]));
    code.extend(ds("DS_MIN_I32", &[("ADDR", 17), ("DATA0", 33)]));
    code.extend(ds("DS_CMPST_RTN_B32", &[("VDST", 53), ("ADDR", 18), ("DATA0", 10), ("DATA1", 11)]));
    code.extend(ds("DS_MSKOR_B32", &[("ADDR", 19), ("DATA0", 13), ("DATA1", 14)]));
    code.extend(ds("DS_ADD_F32", &[("ADDR", 20), ("DATA0", 16)]));
    code.extend(enc("S_BARRIER", "ENC_SOPP", &[]));
    for (k, a) in [7u64, 17, 18, 19, 20].iter().enumerate() {
        code.extend(ds("DS_READ_B32", &[("VDST", 54 + k as u64), ("ADDR", *a)]));
    }
    // global bytes at 0x780 + lane, shorts at 0x700 + 2 · lane (s[2:3] + v + 0x100 / 0x180)
    code.extend(glbl("GLOBAL_STORE_BYTE", &[("ADDR", 3), ("DATA", 36), ("SADDR", 2), ("OFFSET", 0x100)]));
    code.extend(glbl("GLOBAL_LOAD_UBYTE", &[("VDST", 59), ("ADDR", 3), ("SADDR", 2), ("OFFSET", 0x100)]));
    code.extend(glbl("GLOBAL_LOAD_SBYTE", &[("VDST", 60), ("ADDR", 3), ("SADDR", 2), ("OFFSET", 0x100)]));
    code.extend(glbl("GLOBAL_LOAD_UBYTE_D16_HI", &[("VDST", 61), ("ADDR", 3), ("SADDR", 2), ("OFFSET", 0x100)]));
    code.extend(glbl("GLOBAL_STORE_SHORT_D16_HI", &[("ADDR", 2), ("DATA", 62), ("SADDR", 2), ("OFFSET", 0x100)]));
    code.extend(glbl("GLOBAL_LOAD_USHORT", &[("VDST", 63), ("ADDR", 2), ("SADDR", 2), ("OFFSET", 0x100)]));
    // scratch (per lane): a dword at 2 · lane + 16, a byte at 2 · lane + 40
    code.extend(enc("SCRATCH_STORE_DWORD", "ENC_FLAT_SCRATCH", &[("ADDR", 2), ("DATA", 11), ("SADDR", 0x7F), ("OFFSET", 16)]));
    code.extend(enc("SCRATCH_STORE_BYTE", "ENC_FLAT_SCRATCH", &[("ADDR", 2), ("DATA", 36), ("SADDR", 0x7F), ("OFFSET", 40)]));
    code.extend(enc("SCRATCH_LOAD_DWORD", "ENC_FLAT_SCRATCH", &[("VDST", 64), ("ADDR", 2), ("SADDR", 0x7F), ("OFFSET", 16)]));
    code.extend(enc("SCRATCH_LOAD_UBYTE", "ENC_FLAT_SCRATCH", &[("VDST", 65), ("ADDR", 2), ("SADDR", 0x7F), ("OFFSET", 40)]));
    // VALU
    let vv = |n: u64| V + n;
    code.extend(vop3("V_SAD_U8", &[("VDST", 66), ("SRC0", vv(22)), ("SRC1", vv(23)), ("SRC2", vv(24))]));
    code.extend(vop3("V_MSAD_U8", &[("VDST", 67), ("SRC0", vv(22)), ("SRC1", vv(25)), ("SRC2", vv(24))]));
    code.extend(vop3("V_LERP_U8", &[("VDST", 68), ("SRC0", vv(22)), ("SRC1", vv(23)), ("SRC2", vv(26))]));
    code.extend(vop3("V_DIV_FIXUP_F32", &[("VDST", 69), ("SRC0", vv(37)), ("SRC1", vv(28)), ("SRC2", vv(27))]));
    code.extend(vop3("V_DIV_FIXUP_F32", &[("VDST", 70), ("SRC0", vv(37)), ("SRC1", 128), ("SRC2", vv(27))]));
    code.extend(vop3("V_DIV_FMAS_F32", &[("VDST", 71), ("SRC0", vv(28)), ("SRC1", vv(27)), ("SRC2", vv(28))]));
    code.extend(enc("V_DIV_SCALE_F32", "VOP3_SDST_ENC", &[("VDST", 72), ("SDST", 106), ("SRC0", vv(27)), ("SRC1", vv(28)), ("SRC2", vv(27))]));
    code.extend(vop3("V_ADD_NC_I32", &[("VDST", 73), ("SRC0", vv(29)), ("SRC1", vv(35)), ("CLAMP", 1)]));
    code.extend(vop3("V_CVT_PK_U16_U32", &[("VDST", 74), ("SRC0", vv(76)), ("SRC1", vv(24))]));
    code.extend(vop3("V_MAD_U32_U16", &[("VDST", 75), ("SRC0", vv(77)), ("SRC1", vv(78)), ("SRC2", vv(35))]));
    code.extend(vop3("V_CVT_PKNORM_U16_F32", &[("VDST", 79), ("SRC0", 242), ("SRC1", 240)]));
    // normalized f16 conversions: v82 = halves (0.5, +1.0), v83 = (−1.0, −0.5)
    code.extend(vop3("V_CVT_PKNORM_U16_F16", &[("VDST", 84), ("SRC0", vv(82)), ("SRC1", vv(83))]));
    code.extend(vop3("V_CVT_PKNORM_I16_F16", &[("VDST", 85), ("SRC0", vv(82)), ("SRC1", vv(83)), ("OP_SEL", 3)]));
    code.extend(vop3("V_CVT_NORM_U16_F16", &[("VDST", 86), ("SRC0", vv(82))]));
    code.extend(vop3("V_CVT_NORM_I16_F16", &[("VDST", 86), ("SRC0", vv(83)), ("OP_SEL", 9)]));
    code.extend(enc("V_CVT_NORM_U16_F16", "ENC_VOP1", &[("VDST", 87), ("SRC0", 242)]));
    code.extend(enc("V_SWAP_B32", "ENC_VOP1", &[("VDST", 80), ("SRC0", vv(81))]));
    code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
    let mut st = KernelState::default();
    st.sgpr[2] = 0x600;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l32 = l as u32;
        r[2] = 2 * l32;
        r[3] = 0x80 + l32;
        for (k, a) in [(7, 512u32), (17, 516), (18, 520), (19, 524), (20, 528)] {
            r[k] = a;
        }
        r[8] = (-100i32) as u32;
        r[9] = 100;
        r[10] = 7;
        r[11] = l32 + 1;
        r[12] = 0xFF00;
        r[13] = 0xF0F0;
        r[14] = 0x0101;
        r[15] = 0;
        r[16] = f(0.5);
        r[21] = 10;
        r[22] = 0x1020_3040;
        r[23] = 0x4030_2010;
        r[24] = 5;
        r[25] = 0x0030_2010;
        r[26] = 0x0101_0101;
        r[27] = f(7.0);
        r[28] = f(2.0);
        r[29] = 0x7FFF_FFFF;
        r[30] = 0;
        r[33] = (l as i32 - 30) as u32;
        r[35] = 1;
        r[36] = 0x90 + l32;
        r[37] = f(3.5);
        r[38] = 1;
        r[39] = 0;
        r[61] = 0x1234;
        r[62] = 0xBEEF_1111;
        r[76] = 70000;
        r[77] = 0x1_0003;
        r[78] = 0x2_0004;
        r[80] = 1;
        r[81] = 2;
        r[82] = 0x3C00_3800; // f16 halves: lo +0.5, hi +1.0
        r[83] = 0xB800_BC00; // lo −1.0, hi −0.5
        r[90] = 10;
        r[91] = 0;
    }
    let mut mem = vec![0u32; 1024];
    mem[0x604 / 4] = 5;
    mem[0x608 / 4] = 50;
    mem[0x610 / 4] = 0xFFFF_FFF0;
    mem[0x620 / 4] = 5;
    let r = runner::run_code(&code, &st, &mem).unwrap();
    assert_eq!(r.mem[0x600 / 4], 64 % 11, "global_atomic_inc wraps at 10");
    assert_eq!(r.mem[0x604 / 4], 7, "global_atomic_dec wraps to 10 below 0");
    assert_eq!(r.mem[0x608 / 4], 0, "global_atomic_csub clamps at 0");
    assert_eq!((r.mem[0x610 / 4], r.mem[0x614 / 4]), (0x30, 1), "global_atomic_add_x2 carries into the high dword");
    assert_eq!((r.mem[0x618 / 4], r.mem[0x61C / 4]), (64 % 11, 0), "global_atomic_inc_x2 wraps at 10");
    assert_eq!((r.mem[0x620 / 4], r.mem[0x624 / 4]), (7, 0), "global_atomic_dec_x2 wraps to 10 below 0");
    assert_eq!(r.vgpr.iter().filter(|v| v[53] == 7).count(), 1, "ds_cmpst: one lane finds the compare value");
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let b = 0x90 + l as u32;
        assert_eq!((v[54] as i32, v[55] as i32), (33, -30), "lane {l}: ds_max_i32 / ds_min_i32");
        assert!((1..=64).contains(&v[56]), "lane {l}: ds_cmpst stored a lane's value");
        assert_eq!((v[57], f32::from_bits(v[58])), (0x0F01, 32.0), "lane {l}: ds_mskor_b32 / ds_add_f32");
        assert_eq!((v[59], v[60], v[61]), (b, b | 0xFFFF_FF00, 0x1234 | b << 16), "lane {l}: global ubyte / sbyte / ubyte_d16_hi");
        assert_eq!(v[63], 0xBEEF, "lane {l}: global_store_short_d16_hi + load_ushort");
        assert_eq!((v[64], v[65]), (l as u32 + 1, b), "lane {l}: scratch dword / byte");
        assert_eq!((v[66], v[67], v[68]), (133, 85, 0x2828_2828), "lane {l}: v_sad_u8 / v_msad_u8 / v_lerp_u8");
        assert_eq!((f32::from_bits(v[69]), f32::from_bits(v[70]), f32::from_bits(v[71])), (3.5, f32::INFINITY, 16.0), "lane {l}: div_fixup / fixup(x/0) / div_fmas");
        assert_eq!((f32::from_bits(v[72]), v[73]), (7.0, 0x7FFF_FFFF), "lane {l}: v_div_scale_f32 / v_add_nc_i32 clamp");
        assert_eq!((v[74], v[75], v[79]), (0x0005_FFFF, 13, 0x8000_FFFF), "lane {l}: cvt_pk_u16_u32 / mad_u32_u16 / cvt_pknorm_u16_f32");
        assert_eq!((v[84], v[85], v[86], v[87]), (0x0000_8000, 0xC000_7FFF, 0xC000_8000, 0xFFFF), "lane {l}: cvt norm f16 (unorm/snorm, packed, hi halves)");
        assert_eq!((v[80], v[81]), (2, 1), "lane {l}: v_swap_b32");
    }
    assert_eq!(r.sgpr[106] | r.sgpr[107], 0, "v_div_scale_f32: VCC 0 (no post-scale)");
}

/// *_atomic_fcmpswap_x2 on hardware: IEEE-754 64-bit float compare-swap (UCL-BT-042).
/// `-0.0 == +0.0` swaps (returning the pre-swap zero's sign bits), `NaN == NaN` keeps, and GLC
/// returns the old qword. Per-lane cells are deterministic; the three shared cells end in the
/// unique winner's value.
#[test]
fn gpu_atomic_fcmpswap_x2() {
    if !gpu_ready() {
        return;
    }
    let enc = |n: &'static str, e: &'static str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let glbl = |n: &'static str, f: &[(&str, u64)]| enc(n, "ENC_FLAT_GLBL", f);
    let mut code = Vec::new();
    // buffer: V# s[8:11] = raw base 0x600; per-lane cell at base + voff (OFFEN), voff = 8·lane
    code.extend(enc("BUFFER_ATOMIC_FCMPSWAP_X2", "ENC_MUBUF", &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 2), ("SOFFSET", 128), ("OFFEN", 1), ("GLC", 1)]));
    // flat: cell at v14 (0x800 + 8·lane)
    code.extend(enc("FLAT_ATOMIC_FCMPSWAP_X2", "ENC_FLAT", &[("VDST", 12), ("ADDR", 14), ("DATA", 16), ("GLC", 1)]));
    // global: cell at s2 + v22 (0xA00 + 8·lane)
    code.extend(glbl("GLOBAL_ATOMIC_FCMPSWAP_X2", &[("VDST", 20), ("ADDR", 22), ("DATA", 24), ("SADDR", 2), ("GLC", 1)]));
    // one cell shared by all 64 lanes per family: buffer 0xC00 (V# s[12:15]), flat 0xE00,
    // global s3 + v9 (0x1200)
    code.extend(enc("BUFFER_ATOMIC_FCMPSWAP_X2", "ENC_MUBUF", &[("VDATA", 30), ("VADDR", 8), ("SRSRC", 3), ("SOFFSET", 128), ("GLC", 1)]));
    code.extend(enc("FLAT_ATOMIC_FCMPSWAP_X2", "ENC_FLAT", &[("VDST", 40), ("ADDR", 10), ("DATA", 34), ("GLC", 1)]));
    code.extend(glbl("GLOBAL_ATOMIC_FCMPSWAP_X2", &[("VDST", 44), ("ADDR", 9), ("DATA", 46), ("SADDR", 3), ("GLC", 1)]));
    code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
    let mut st = KernelState::default();
    st.sgpr[2] = 0xA00;
    st.sgpr[3] = 0x1200;
    st.sgpr[8..12].copy_from_slice(&[0x600, 0, 0x200, 0]); // V#: base, stride/flags, records, –
    st.sgpr[12..16].copy_from_slice(&[0xC00, 0, 0x200, 0]);
    const INIT: u64 = 0x3FF8_0000_0000_0000; // f64 bits of 1.5
    const NEG_ZERO: u64 = 0x8000_0000_0000_0000; // -0.0
    const QNAN: u64 = 0x7FF8_0000_0000_0000; // qNaN
    // (initial cell, cmp, swaps)
    let lane_case = |l: usize| match l % 4 {
        0 => (INIT, INIT, true),
        1 => (0u64, NEG_ZERO, true),
        2 => (NEG_ZERO, 0u64, true),
        _ => (QNAN, QNAN, false),
    };
    let newv = |tag: u64, l: u64| tag << 48 | l;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let l64 = l as u64;
        r[2] = 8 * l as u32; // buffer offset -> cell 0x600 + 8·lane
        r[14] = 0x800 + 8 * l as u32;
        r[22] = 8 * l as u32; // + s2 -> 0xA00 + 8·lane
        r[10] = 0xE00; // flat shared cell (all lanes)
        let (_, cmp, _) = lane_case(l);
        let put = |r: &mut Vec<u32>, at: usize, v: u64| {
            r[at] = v as u32;
            r[at + 1] = (v >> 32) as u32;
        };
        put(r, 4, newv(0xB000, l64)); // buffer: new at [4:5], cmp at [6:7]
        put(r, 6, cmp);
        put(r, 16, newv(0xF000, l64));
        put(r, 18, cmp);
        put(r, 24, newv(0xA000, l64));
        put(r, 26, cmp);
        put(r, 30, newv(0x5B00, l64)); // shared cells: every lane compares against INIT
        put(r, 32, INIT);
        put(r, 34, newv(0x5F00, l64));
        put(r, 36, INIT);
        put(r, 46, newv(0x5A00, l64));
        put(r, 48, INIT);
    }
    let mut mem = vec![0u32; 0x1400 / 4];
    for l in 0..64usize {
        let (b, _, _) = lane_case(l);
        for a in [0x600 + 8 * l, 0x800 + 8 * l, 0xA00 + 8 * l] {
            mem[a / 4] = b as u32;
            mem[a / 4 + 1] = (b >> 32) as u32;
        }
    }
    for a in [0xC00, 0xE00, 0x1200] {
        mem[a / 4] = INIT as u32;
        mem[a / 4 + 1] = (INIT >> 32) as u32;
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let old = |v: &[u32], at: usize| v[at] as u64 | (v[at + 1] as u64) << 32;
    let cell = |a: usize| r.mem[a / 4] as u64 | (r.mem[a / 4 + 1] as u64) << 32;
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let l64 = l as u64;
        let (init_cell, cmp, swaps) = lane_case(l);
        let (bs, fs, gs) = if swaps { (newv(0xB000, l64), newv(0xF000, l64), newv(0xA000, l64)) } else { (init_cell, init_cell, init_cell) };
        assert_eq!(cell(0x600 + 8 * l), bs, "lane {l}: buffer cell");
        assert_eq!(cell(0x800 + 8 * l), fs, "lane {l}: flat cell");
        assert_eq!(cell(0xA00 + 8 * l), gs, "lane {l}: global cell");
        // GLC old value: VDATA in place for buffer, VDST for flat / global
        assert_eq!(old(v, 4), init_cell, "lane {l}: buffer GLC old");
        assert_eq!(old(v, 12), init_cell, "lane {l}: flat GLC old");
        assert_eq!(old(v, 20), init_cell, "lane {l}: global GLC old");
        // the compare register half is untouched
        assert_eq!(old(v, 6), cmp, "lane {l}: buffer cmp regs");
    }
    // shared cells: exactly one lane sees INIT (the winner); the cell holds its value
    for (i, (dst, a, tag)) in [(30, 0xC00usize, 0x5B00u64), (40, 0xE00, 0x5F00), (44, 0x1200, 0x5A00)].iter().enumerate() {
        let winners: Vec<usize> = r.vgpr.iter().enumerate().filter(|(_, v)| old(v, *dst) == INIT).map(|(l, _)| l).collect();
        assert_eq!(winners.len(), 1, "shared cell {i}: exactly one lane wins the swap");
        assert_eq!(cell(*a), newv(*tag, winners[0] as u64), "shared cell {i}: the winner's value landed");
    }
}

/// Float compare-and-swap atomics across LDS (`ds_cmpst_rtn_f32`), buffer/global/flat 32-bit and
/// 64-bit (`*_atomic_fcmpswap`, `*_atomic_fcmpswap_x2`), and image UAV (`image_atomic_fcmpswap`)
/// use IEEE-754 float equality (`-0.0 == +0.0` swaps, `qNaN == qNaN` and `sNaN == sNaN` keep,
/// denormal != `+0.0`), while integer `cmpswap` / `ds_cmpst_rtn_b32` controls remain bitwise.
/// Verified on the GPU through both HLSL and Direct DXIL (`UCL-BT-042`).
#[test]
fn gpu_float_cas_uses_ieee_equality() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestTexture, TexDim};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT;
    let enc = |n: &'static str, e: &'static str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let mut code = Vec::new();
    // Initialize LDS float and int-control cells with init32 (v10)
    code.extend(enc("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 10)]));
    code.extend(enc("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 10)]));
    // 1) LDS: DS_CMPST_RTN_F32 (DATA0=cmp v11, DATA1=new v12) + bitwise DS_CMPST_RTN_B32 control
    code.extend(enc("DS_CMPST_RTN_F32", "ENC_DS", &[("VDST", 22), ("ADDR", 0), ("DATA0", 11), ("DATA1", 12)]));
    code.extend(enc("DS_READ_B32", "ENC_DS", &[("VDST", 23), ("ADDR", 0)]));
    code.extend(enc("DS_CMPST_RTN_B32", "ENC_DS", &[("VDST", 24), ("ADDR", 1), ("DATA0", 11), ("DATA1", 12)]));
    code.extend(enc("DS_READ_B32", "ENC_DS", &[("VDST", 25), ("ADDR", 1)]));
    // 2) 32-bit buffer / global / flat float CAS + global bitwise control
    code.extend(enc("BUFFER_ATOMIC_FCMPSWAP", "ENC_MUBUF", &[("VDATA", 14), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("OFFEN", 1), ("GLC", 1)]));
    code.extend(enc("GLOBAL_ATOMIC_FCMPSWAP", "ENC_FLAT_GLBL", &[("VDST", 26), ("ADDR", 0), ("DATA", 16), ("SADDR", 4), ("GLC", 1)]));
    code.extend(enc("FLAT_ATOMIC_FCMPSWAP", "ENC_FLAT", &[("VDST", 27), ("ADDR", 2), ("DATA", 16), ("GLC", 1)]));
    code.extend(enc("GLOBAL_ATOMIC_CMPSWAP", "ENC_FLAT_GLBL", &[("VDST", 28), ("ADDR", 0), ("DATA", 16), ("SADDR", 6), ("GLC", 1)]));
    // 3) 32-bit image UAV float CAS + bitwise control (64x1 R32_UINT UAVs)
    code.extend(enc("IMAGE_ATOMIC_FCMPSWAP", "ENC_MIMG", &[("VDATA", 18), ("VADDR", 8), ("SRSRC", 6), ("DMASK", 0x3), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
    code.extend(enc("IMAGE_ATOMIC_CMPSWAP", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 8), ("DMASK", 0x3), ("DIM", 1), ("UNORM", 1), ("GLC", 1)]));
    // 4) 64-bit buffer / global / flat float CAS + global bitwise control
    code.extend(enc("BUFFER_ATOMIC_FCMPSWAP_X2", "ENC_MUBUF", &[("VDATA", 30), ("VADDR", 4), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1), ("GLC", 1)]));
    code.extend(enc("GLOBAL_ATOMIC_FCMPSWAP_X2", "ENC_FLAT_GLBL", &[("VDST", 40), ("ADDR", 4), ("DATA", 34), ("SADDR", 16), ("GLC", 1)]));
    code.extend(enc("FLAT_ATOMIC_FCMPSWAP_X2", "ENC_FLAT", &[("VDST", 42), ("ADDR", 6), ("DATA", 34), ("GLC", 1)]));
    code.extend(enc("GLOBAL_ATOMIC_CMPSWAP_X2", "ENC_FLAT_GLBL", &[("VDST", 44), ("ADDR", 4), ("DATA", 34), ("SADDR", 18), ("GLC", 1)]));
    code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

    // 8 IEEE-754 edge cases: (init32, cmp32, init64, cmp64, float_swaps, int_swaps)
    const CASES: [(u32, u32, u64, u64, bool, bool); 8] = [
        (0x8000_0000, 0x0000_0000, 0x8000_0000_0000_0000, 0x0000_0000_0000_0000, true, false),  // -0.0 vs +0.0
        (0x0000_0000, 0x8000_0000, 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, true, false),  // +0.0 vs -0.0
        (0x7FC0_0000, 0x7FC0_0000, 0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000, false, true),  // qNaN vs qNaN
        (0x7F80_0001, 0x7F80_0001, 0x7FF0_0000_0000_0001, 0x7FF0_0000_0000_0001, false, true),  // sNaN vs sNaN
        (0x0000_0001, 0x0000_0000, 0x0000_0000_0000_0001, 0x0000_0000_0000_0000, false, false), // denorm vs +0.0
        (0x3FC0_0000, 0x3FC0_0000, 0x3FF8_0000_0000_0000, 0x3FF8_0000_0000_0000, true, true),   // 1.5 vs 1.5
        (0x3FC0_0000, 0x4020_0000, 0x3FF8_0000_0000_0000, 0x4004_0000_0000_0000, false, false), // 1.5 vs 2.5
        (0xFF80_0000, 0xFF80_0000, 0xFFF0_0000_0000_0000, 0xFFF0_0000_0000_0000, true, true),   // -inf vs -inf
    ];
    const NEW32: u32 = 0x3F80_0000; // 1.0f
    const NEW64: u64 = 0x3FF0_0000_0000_0000; // 1.0

    let mut st = KernelState::default();
    st.sgpr[4] = 0x0400;
    st.sgpr[6] = 0x0600;
    st.sgpr[8..12].copy_from_slice(&[0x0200, 0, 0x100, 0]);
    st.sgpr[12..16].copy_from_slice(&[0x0A00, 0, 0x200, 0]);
    st.sgpr[16] = 0x0C00;
    st.sgpr[18] = 0x1000;
    st.sgpr[24..32].copy_from_slice(&tsharp(0, 20, 9));
    st.sgpr[32..40].copy_from_slice(&tsharp(2, 20, 9));

    let mut mem = vec![0u32; 0x1400 / 4];
    let mut tex_init = Vec::with_capacity(64 * 4);
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (init32, cmp32, init64, cmp64, _, _) = CASES[l % CASES.len()];
        let off32 = 4 * l as u32;
        let off64 = 8 * l as u32;
        r[0] = off32;
        r[1] = 0x100 + off32;
        r[2] = 0x0500 + off32;
        r[4] = off64;
        r[6] = 0x0E00 + off64;
        r[8] = l as u32;
        r[9] = 0;
        r[10] = init32;
        r[11] = cmp32;
        r[12] = NEW32;
        for base_v in [14, 16, 18, 20] {
            r[base_v] = NEW32;
            r[base_v + 1] = cmp32;
        }
        for base_v in [30, 34] {
            r[base_v] = NEW64 as u32;
            r[base_v + 1] = (NEW64 >> 32) as u32;
            r[base_v + 2] = cmp64 as u32;
            r[base_v + 3] = (cmp64 >> 32) as u32;
        }
        for a in [0x0200 + 4 * l, 0x0400 + 4 * l, 0x0500 + 4 * l, 0x0600 + 4 * l] {
            mem[a / 4] = init32;
        }
        for a in [0x0A00 + 8 * l, 0x0C00 + 8 * l, 0x0E00 + 8 * l, 0x1000 + 8 * l] {
            mem[a / 4] = init64 as u32;
            mem[a / 4 + 1] = (init64 >> 32) as u32;
        }
        tex_init.extend_from_slice(&init32.to_le_bytes());
    }
    let tex = vec![
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 64, height: 1, depth: 1, texel_bytes: 4, data: tex_init.clone(), uav: true },
        TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32_UINT, width: 64, height: 1, depth: 1, texel_bytes: 4, data: tex_init, uav: true },
    ];

    let t = translate(&code, &runner::options(Mode::Kernel)).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    let hlsl_dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|x| format!("{x}\n--- HLSL ---\n{}", t.hlsl)).unwrap();
    // (None: a form the runtime leaves to the HLSL path, `routed_to_hlsl`)
    let direct_dxil = match runner::direct_kernel_full(&code, true) {
        Ok(k) => Some(k.dxil),
        Err(e) if routed_to_hlsl(&e) => None,
        Err(e) => panic!("direct DXIL: {e}"),
    };

    for (backend, dxil) in [("hlsl", Some(hlsl_dxil)), ("direct_dxil", direct_dxil)] {
        let Some(dxil) = dxil else { continue };
        let r = runner::run_with_statics(&dxil, &st, &mem, &tex, &[], &[]).unwrap_or_else(|e| panic!("{backend}: {e}"));
        let old64 = |v: &[u32], at: usize| v[at] as u64 | (v[at + 1] as u64) << 32;
        let cell64 = |a: usize| r.mem[a / 4] as u64 | (r.mem[a / 4 + 1] as u64) << 32;
        let tex32 = |ti: usize, l: usize| u32::from_le_bytes(r.textures[ti][4 * l..4 * l + 4].try_into().unwrap());
        for l in 0..64usize {
            let (init32, _, init64, _, fswap, iswap) = CASES[l % CASES.len()];
            let want_f32 = if fswap { NEW32 } else { init32 };
            let want_i32 = if iswap { NEW32 } else { init32 };
            let want_f64 = if fswap { NEW64 } else { init64 };
            let want_i64 = if iswap { NEW64 } else { init64 };
            let v = &r.vgpr[l];
            // 1) LDS
            assert_eq!((v[22], v[23]), (init32, want_f32), "{backend} lane {l} case {}: ds_cmpst_rtn_f32 (old, cell)", l % 8);
            assert_eq!((v[24], v[25]), (init32, want_i32), "{backend} lane {l} case {}: ds_cmpst_rtn_b32 control (old, cell)", l % 8);
            // 2) 32-bit buffer / global / flat + int control
            assert_eq!((v[14], r.mem[(0x0200 + 4 * l) / 4]), (init32, want_f32), "{backend} lane {l} case {}: buffer_atomic_fcmpswap", l % 8);
            assert_eq!((v[26], r.mem[(0x0400 + 4 * l) / 4]), (init32, want_f32), "{backend} lane {l} case {}: global_atomic_fcmpswap", l % 8);
            assert_eq!((v[27], r.mem[(0x0500 + 4 * l) / 4]), (init32, want_f32), "{backend} lane {l} case {}: flat_atomic_fcmpswap", l % 8);
            assert_eq!((v[28], r.mem[(0x0600 + 4 * l) / 4]), (init32, want_i32), "{backend} lane {l} case {}: global_atomic_cmpswap control", l % 8);
            // 3) 32-bit image UAV + int control
            assert_eq!((v[18], tex32(0, l)), (init32, want_f32), "{backend} lane {l} case {}: image_atomic_fcmpswap", l % 8);
            assert_eq!((v[20], tex32(1, l)), (init32, want_i32), "{backend} lane {l} case {}: image_atomic_cmpswap control", l % 8);
            // 4) 64-bit buffer / global / flat + int control
            assert_eq!((old64(v, 30), cell64(0x0A00 + 8 * l)), (init64, want_f64), "{backend} lane {l} case {}: buffer_atomic_fcmpswap_x2", l % 8);
            assert_eq!((old64(v, 40), cell64(0x0C00 + 8 * l)), (init64, want_f64), "{backend} lane {l} case {}: global_atomic_fcmpswap_x2", l % 8);
            assert_eq!((old64(v, 42), cell64(0x0E00 + 8 * l)), (init64, want_f64), "{backend} lane {l} case {}: flat_atomic_fcmpswap_x2", l % 8);
            assert_eq!((old64(v, 44), cell64(0x1000 + 8 * l)), (init64, want_i64), "{backend} lane {l} case {}: global_atomic_cmpswap_x2 control", l % 8);
        }
    }
}

/// 32-bit float atomic min / max in memory with a -0.0 operand. The translation turns them
/// into integer atomics chosen by the operand's sign; -0.0 has its sign bit set, so it has to
/// take the negative path: fmin(-5, -0) = -5, fmax(-5, -0) = -0, fmin(3, -0) = -0,
/// fmax(3, -0) = 3. Both code paths: global (flat / global) and buffer.
#[test]
fn gpu_atomic_fmin_fmax_negative_zero() {
    if !gpu_ready() {
        return;
    }
    let glbl = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_FLAT_GLBL", f, None).unwrap();
    let mubuf = |n: &'static str, f: &[(&str, u64)]| encode(n, "ENC_MUBUF", f, None).unwrap();
    let mut code = Vec::new();
    // global: s2 + v30 (= 0) + offset; buffer: V# s[8:11], raw base 0x700, + offset
    for (op, off) in [("FMIN", 0u64), ("FMAX", 4), ("FMIN", 8), ("FMAX", 12)] {
        let (g, b) = match op {
            "FMIN" => ("GLOBAL_ATOMIC_FMIN", "BUFFER_ATOMIC_FMIN"),
            _ => ("GLOBAL_ATOMIC_FMAX", "BUFFER_ATOMIC_FMAX"),
        };
        code.extend(glbl(g, &[("ADDR", 30), ("DATA", 32), ("SADDR", 2), ("OFFSET", off)]));
        code.extend(mubuf(b, &[("VDATA", 32), ("VADDR", 30), ("SRSRC", 2), ("SOFFSET", 128), ("OFFSET", off)]));
    }
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[2] = 0x600;
    st.sgpr[8..12].copy_from_slice(&[0x700, 0, 0x200, 0]);
    for r in st.vgpr.iter_mut() {
        r[30] = 0;
        r[32] = (-0.0f32).to_bits();
    }
    let mut mem = vec![0u32; 0x800 / 4];
    for base in [0x600usize, 0x700] {
        mem[base / 4] = (-5.0f32).to_bits();
        mem[base / 4 + 1] = (-5.0f32).to_bits();
        mem[base / 4 + 2] = 3.0f32.to_bits();
        mem[base / 4 + 3] = 3.0f32.to_bits();
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    for (family, base) in [("global", 0x600usize), ("buffer", 0x700)] {
        let cell = |k: usize| r.mem[base / 4 + k];
        assert_eq!(cell(0), (-5.0f32).to_bits(), "{family}: fmin(-5, -0) = -5");
        assert_eq!(cell(1), (-0.0f32).to_bits(), "{family}: fmax(-5, -0) = -0");
        assert_eq!(cell(2), (-0.0f32).to_bits(), "{family}: fmin(3, -0) = -0");
        assert_eq!(cell(3), 3.0f32.to_bits(), "{family}: fmax(3, -0) = 3");
    }
}

/// *_atomic_fmin_x2 / fmax_x2 on hardware, all three families. Six cells each: 64 lanes
/// race on a max (from -inf) and a min (from +inf) of lane - 20.5, then the -0.0 cases of
/// the f32 test. A seventh, per-lane cell checks the GLC return (global).
#[test]
fn gpu_atomic_fmin_fmax_x2() {
    if !gpu_ready() {
        return;
    }
    let enc = |n: &'static str, e: &'static str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap_or_else(|x| panic!("{n}: {x}"));
    let mut code = Vec::new();
    // (op, data VGPR, cell offset): the lane values at v[32:33], -0.0 at v[34:35]
    let ops = [("FMAX", 32u64, 0u64), ("FMIN", 32, 8), ("FMIN", 34, 16), ("FMAX", 34, 24), ("FMIN", 34, 32), ("FMAX", 34, 40)];
    for (op, data, off) in ops {
        let x2 = |family: &str| -> &'static str {
            match (family, op) {
                ("BUFFER", "FMIN") => "BUFFER_ATOMIC_FMIN_X2",
                ("BUFFER", _) => "BUFFER_ATOMIC_FMAX_X2",
                ("FLAT", "FMIN") => "FLAT_ATOMIC_FMIN_X2",
                ("FLAT", _) => "FLAT_ATOMIC_FMAX_X2",
                (_, "FMIN") => "GLOBAL_ATOMIC_FMIN_X2",
                _ => "GLOBAL_ATOMIC_FMAX_X2",
            }
        };
        // buffer: V# s[8:11], raw base 0x800; flat: address v[36:37] = 0x900; global: s2 = 0xA00
        code.extend(enc(x2("BUFFER"), "ENC_MUBUF", &[("VDATA", data), ("VADDR", 30), ("SRSRC", 2), ("SOFFSET", 128), ("OFFSET", off)]));
        code.extend(enc(x2("FLAT"), "ENC_FLAT", &[("ADDR", 36), ("DATA", data), ("OFFSET", off)]));
        code.extend(enc(x2("GLOBAL"), "ENC_FLAT_GLBL", &[("ADDR", 30), ("DATA", data), ("SADDR", 2), ("OFFSET", off)]));
    }
    // per-lane cell at s3 + v38 (0xB00 + 8·lane): max(1.0, 2.0), the old 1.0 back in v[40:41]
    code.extend(enc("GLOBAL_ATOMIC_FMAX_X2", "ENC_FLAT_GLBL", &[("VDST", 40), ("ADDR", 38), ("DATA", 42), ("SADDR", 3), ("GLC", 1)]));
    code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
    let mut st = KernelState::default();
    st.sgpr[2] = 0xA00;
    st.sgpr[3] = 0xB00;
    st.sgpr[8..12].copy_from_slice(&[0x800, 0, 0x100, 0]);
    let put = |r: &mut Vec<u32>, at: usize, v: u64| {
        r[at] = v as u32;
        r[at + 1] = (v >> 32) as u32;
    };
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[30] = 0;
        put(r, 32, (l as f64 - 20.5).to_bits());
        put(r, 34, (-0.0f64).to_bits());
        put(r, 36, 0x900);
        r[38] = 8 * l as u32;
        put(r, 42, 2.0f64.to_bits());
    }
    let init = [f64::NEG_INFINITY, f64::INFINITY, -5.0, -5.0, 3.0, 3.0];
    let mut mem = vec![0u32; 0xE00 / 4];
    let set = |mem: &mut Vec<u32>, a: usize, v: f64| {
        mem[a / 4] = v.to_bits() as u32;
        mem[a / 4 + 1] = (v.to_bits() >> 32) as u32;
    };
    for base in [0x800usize, 0x900, 0xA00] {
        for (k, v) in init.iter().enumerate() {
            set(&mut mem, base + 8 * k, *v);
        }
    }
    for l in 0..64usize {
        set(&mut mem, 0xB00 + 8 * l, 1.0);
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let cell = |a: usize| r.mem[a / 4] as u64 | (r.mem[a / 4 + 1] as u64) << 32;
    let want = [42.5f64.to_bits(), (-20.5f64).to_bits(), (-5.0f64).to_bits(), (-0.0f64).to_bits(), (-0.0f64).to_bits(), 3.0f64.to_bits()];
    let what = ["max of the lanes", "min of the lanes", "fmin(-5, -0) = -5", "fmax(-5, -0) = -0", "fmin(3, -0) = -0", "fmax(3, -0) = 3"];
    for (family, base) in [("buffer", 0x800usize), ("flat", 0x900), ("global", 0xA00)] {
        for k in 0..6 {
            assert_eq!(f64::from_bits(cell(base + 8 * k)), f64::from_bits(want[k]), "{family}: {}", what[k]);
            assert_eq!(cell(base + 8 * k), want[k], "{family}: {} (bits)", what[k]);
        }
    }
    for (l, v) in r.vgpr.iter().enumerate() {
        assert_eq!(cell(0xB00 + 8 * l), 2.0f64.to_bits(), "lane {l}: per-lane fmax_x2");
        let old = v[40] as u64 | (v[41] as u64) << 32;
        assert_eq!(old, 1.0f64.to_bits(), "lane {l}: GLC returns the old f64");
    }
}

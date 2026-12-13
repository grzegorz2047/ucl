use super::*;

// Use the direct translator explicitly. A backend fallback would make these
// checks inconclusive. The reference values below are independent of HLSL.
fn direct(code: &[u8], state: &KernelState, memory: &[u32]) -> runner::KernelResult {
    let dxil = runner::direct_kernel(code, false).unwrap();
    crate::gpu::dxil::validate::validate(&dxil).unwrap();
    let result = runner::run(&dxil, state, memory).unwrap();
    eprintln!("ISA probe: {} / wave32 / first four lanes {:?}", runner::adapter().unwrap(),
        result.vgpr[..4].iter().map(|r| format!("{:08x} {:08x} {:08x}", r[10], r[11], r[12])).collect::<Vec<_>>());
    result
}

#[test]
fn scratch_selects_scalar_or_vector_address() {
    if !gpu_ready() {
        return;
    }
    // RDNA 2 ISA 9.3 and 9.5. Store via the scalar form (ADDR=0, v0
    // deliberately nonzero), then read via the vector form and vice versa.
    let code = prog(&[
        ("SCRATCH_STORE_DWORD", "ENC_FLAT_SCRATCH", &[("SADDR", 8), ("ADDR", 0), ("DATA", 3), ("OFFSET", 4)], None),
        ("SCRATCH_STORE_DWORD", "ENC_FLAT_SCRATCH", &[("SADDR", 0x7d), ("ADDR", 2), ("DATA", 4), ("OFFSET", 4)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
        ("SCRATCH_LOAD_DWORD", "ENC_FLAT_SCRATCH", &[("SADDR", 0x7d), ("ADDR", 1), ("VDST", 10), ("OFFSET", 4)], None),
        ("SCRATCH_LOAD_DWORD", "ENC_FLAT_SCRATCH", &[("SADDR", 9), ("ADDR", 0), ("VDST", 11), ("OFFSET", 4)], None),
        ("SCRATCH_LOAD_DWORD", "ENC_FLAT_SCRATCH", &[("SADDR", 0x7f), ("ADDR", 2), ("VDST", 12), ("OFFSET", 4)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[8..10].copy_from_slice(&[16, 32]);
    for (i, v) in st.vgpr.iter_mut().enumerate() {
        v[..5].copy_from_slice(&[16, 16, 32, 0x11110000 + i as u32, 0x22220000 + i as u32]);
    }
    let got = direct(&code, &st, &[0; 128]);
    for (i, r) in got.vgpr[..32].iter().enumerate() {
        assert_eq!(&r[10..13], &[st.vgpr[i][3], st.vgpr[i][4], st.vgpr[i][4]], "lane {i}");
    }
}

#[test]
fn dot2_f32_inline_accumulator_matches_register() {
    if !gpu_ready() {
        return;
    }
    // Two pairs of ones and a single-precision 1.0 accumulator.
    let code = prog(&[
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 10), ("SRC0", V+1), ("SRC1", V+2), ("SRC2", 242), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 11), ("SRC0", V+1), ("SRC1", V+2), ("SRC2", V+3), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr { v[1..4].copy_from_slice(&[0x3c003c00, 0x3c003c00, f(1.0)]); }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[11]), 3.0, "register control");
        assert_eq!(f32::from_bits(r[10]), 3.0, "inline f32 accumulator");
    }
}

#[test]
fn mix_half_inline_matches_register_low() {
    if !gpu_ready() {
        return;
    }
    // Low half source 1.0 times single-precision 2.0 plus 0.5.
    let code = prog(&[
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 10), ("SRC0", 242), ("SRC1", V+2), ("SRC2", V+3), ("OP_SEL", 0), ("OP_SEL_HI", 1), ("OP_SEL_HI_2", 0)], None),
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 11), ("SRC0", V+1), ("SRC1", V+2), ("SRC2", V+3), ("OP_SEL", 0), ("OP_SEL_HI", 1), ("OP_SEL_HI_2", 0)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr { v[1..4].copy_from_slice(&[0x3c00, f(2.0), f(0.5)]); }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[11]), 2.5, "register control");
        assert_eq!(f32::from_bits(r[10]), 2.5, "inline low half");
    }
}

#[test]
fn cvt_half_applies_vop3_abs_neg() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CVT_F32_F16", "ENC_VOP3", &[("VDST", 10), ("SRC0", V+1), ("ABS", 1)], None),
        ("V_CVT_F32_F16", "ENC_VOP3", &[("VDST", 11), ("SRC0", V+2), ("NEG", 1)], None),
        ("V_CVT_F32_F16", "ENC_VOP3", &[("VDST", 12), ("SRC0", V+1)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr { v[1..3].copy_from_slice(&[0xbc00, 0x4000]); }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[12]), -1.0, "plain conversion");
        assert_eq!([f32::from_bits(r[10]), f32::from_bits(r[11])], [1.0, -2.0], "ABS and NEG");
    }
}

#[test]
fn buffer_add_tid_with_idxen() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("SRSRC", 3), ("SOFFSET", 128), ("VADDR", 1), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 11), ("SRSRC", 3), ("SOFFSET", 128)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 12), ("SRSRC", 4), ("SOFFSET", 128), ("VADDR", 1), ("IDXEN", 1)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
    ]);
    let mut st = KernelState::default();
    let format = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 20 << 12;
    st.sgpr[12..16].copy_from_slice(&[0x100, 4 << 16, 64, format | 1 << 23]);
    st.sgpr[16..20].copy_from_slice(&[0x100, 4 << 16, 64, format]);
    for v in &mut st.vgpr { v[1] = 3; }
    let mut mem = vec![0; 256];
    for i in 0..64 { mem[64+i] = 0xa000 + i as u32; }
    let got = direct(&code, &st, &mem);
    for (i, r) in got.vgpr[..32].iter().enumerate() {
        assert_eq!(r[11], 0xa000 + i as u32, "IDXEN=0 with ADD_TID_ENABLE uses lane {i}");
        assert_eq!(r[12], 0xa003, "IDXEN=1 without ADD_TID_ENABLE uses vindex");
        assert_eq!(r[10], 0xa003, "IDXEN=1 uses vindex (matching HLSL backend) lane {i}");
    }
}

#[test]
fn mix_half_inline_all_variants_and_constants() {
    if !gpu_ready() {
        return;
    }
    // V_FMA_MIX_F32 / V_FMA_MIXLO_F16 / V_FMA_MIXHI_F16 with OP_SEL_HI selecting f16
    // on inline constants 240 (0.5), 242 (1.0), 243 (-1.0), 244 (2.0).
    let code = prog(&[
        // (-1.0_h) * (2.0_h) + (0.5_h) = -1.5_f32
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 10), ("SRC0", 243), ("SRC1", 244), ("SRC2", 240), ("OP_SEL", 0), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        // low half of v11 = 1.0_h * 0.5_h + 2.0_h = 2.5_h (0x4100), high half preserved (0xBEEF)
        ("V_FMA_MIXLO_F16", "ENC_VOP3P", &[("VDST", 11), ("SRC0", 242), ("SRC1", 240), ("SRC2", 244), ("OP_SEL", 0), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        // high half of v12 = 2.0_h * (-1.0_h) + 0.5_h = -1.5_h (0xBE00), low half preserved (0xCAFE)
        ("V_FMA_MIXHI_F16", "ENC_VOP3P", &[("VDST", 12), ("SRC0", 244), ("SRC1", 243), ("SRC2", 240), ("OP_SEL", 0), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr {
        v[11] = 0xBEEF_0000;
        v[12] = 0x0000_CAFE;
    }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[10]), -1.5, "v_fma_mix_f32 f16 inline constants");
        assert_eq!(r[11], 0xBEEF_4100, "v_fma_mixlo_f16 f16 inline constants");
        assert_eq!(r[12], 0xBE00_CAFE, "v_fma_mixhi_f16 f16 inline constants");
    }
}

#[test]
fn dot2_f32_inline_accumulators_neg_and_half() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        // (1*1 + 1*1) + (-1.0_f32) = 1.0
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 10), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", 243), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
        // (1*1 + 1*1) + (0.5_f32) = 2.5
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 11), ("SRC0", V + 1), ("SRC1", V + 2), ("SRC2", 240), ("OP_SEL_HI", 3), ("OP_SEL_HI_2", 1)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr {
        v[1] = 0x3c00_3c00;
        v[2] = 0x3c00_3c00;
    }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[10]), 1.0, "inline -1.0 accumulator");
        assert_eq!(f32::from_bits(r[11]), 2.5, "inline 0.5 accumulator");
    }
}

#[test]
fn mix_and_dot2_inline_f16_opsel_edge_cases() {
    if !gpu_ready() {
        return;
    }
    // Verify RDNA2 inline f16 constant bit layout ([15:0] = f16, [31:16] = 0):
    // 1. V_FMA_MIX_F32 with OP_SEL_HI[0]=1, OP_SEL[0]=1 on VGPR v1 (hi=2.0_h, lo=0.5_h): 2.0 * 1.0 + 0.5 = 2.5.
    // 2. V_FMA_MIX_F32 with OP_SEL_HI[0]=1, OP_SEL[0]=1 on inline f16 242 (0x0000_3c00 -> hi=0.0): 0.0 * 2.0 + 0.5 = 0.5.
    // 3. V_DOT2_F32_F16 with inline f16 SRC0=242 (1.0_h):
    //    - OP_SEL=0, OP_SEL_HI=0b10 (SRC0 broadcasts [15:0]=1.0_h to both lanes; SRC1 reads lo/hi from v2=(2.0_h, 4.0_h)):
    //      1.0*2.0 + 1.0*4.0 + 0.5 = 6.5.
    //    - OP_SEL=0, OP_SEL_HI=0b11 (SRC0 reads [31:16]=0.0_h for hi lane):
    //      1.0*2.0 + 0.0*4.0 + 0.5 = 2.5.
    let code = prog(&[
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 10), ("SRC0", V + 1), ("SRC1", 242), ("SRC2", 240), ("OP_SEL", 0b001), ("OP_SEL_HI", 0b11), ("OP_SEL_HI_2", 0)], None),
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 11), ("SRC0", 242), ("SRC1", 244), ("SRC2", 240), ("OP_SEL", 0b001), ("OP_SEL_HI", 0b11), ("OP_SEL_HI_2", 0)], None),
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 12), ("SRC0", 242), ("SRC1", V + 2), ("SRC2", 240), ("OP_SEL", 0), ("OP_SEL_HI", 0b10), ("OP_SEL_HI_2", 0)], None),
        ("V_DOT2_F32_F16", "ENC_VOP3P", &[("VDST", 13), ("SRC0", 242), ("SRC1", V + 2), ("SRC2", 240), ("OP_SEL", 0), ("OP_SEL_HI", 0b11), ("OP_SEL_HI_2", 0)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr {
        v[1] = 0x4000_3800; // hi = 2.0_h, lo = 0.5_h
        v[2] = 0x4400_4000; // hi = 4.0_h, lo = 2.0_h
    }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[10]), 2.5, "v_fma_mix VGPR hi-half");
        assert_eq!(f32::from_bits(r[11]), 0.5, "v_fma_mix inline f16 hi-half is 0");
        assert_eq!(f32::from_bits(r[12]), 6.5, "v_dot2 inline f16 broadcast via OP_SEL_HI=0");
        assert_eq!(f32::from_bits(r[13]), 2.5, "v_dot2 inline f16 hi-half via OP_SEL_HI=1 is 0");
    }
}

#[test]
fn cvt_half_abs_and_neg_combined() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("V_CVT_F32_F16", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 1), ("ABS", 1), ("NEG", 1)], None),
        ("V_CVT_F32_F16", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 2), ("ABS", 1), ("NEG", 1)], None),
    ]);
    let mut st = KernelState::default();
    for v in &mut st.vgpr {
        v[1] = 0xbc00; // -1.0_h -> -|-1.0| = -1.0
        v[2] = 0x4000; // +2.0_h -> -|+2.0| = -2.0
    }
    let got = direct(&code, &st, &[0; 128]);
    for r in &got.vgpr[..32] {
        assert_eq!(f32::from_bits(r[10]), -1.0, "ABS+NEG on -1.0");
        assert_eq!(f32::from_bits(r[11]), -2.0, "ABS+NEG on +2.0");
    }
}

#[test]
fn buffer_atomic_add_tid_with_idxen() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        // IDXEN=0 with ADD_TID_ENABLE=1 uses lane as index (matching HLSL backend).
        ("BUFFER_ATOMIC_ADD", "ENC_MUBUF", &[("VDATA", 10), ("SRSRC", 3), ("SOFFSET", 128)], None),
        // IDXEN=1 with ADD_TID_ENABLE=1 uses vindex directly (matching HLSL backend).
        ("BUFFER_ATOMIC_ADD", "ENC_MUBUF", &[("VDATA", 11), ("SRSRC", 3), ("SOFFSET", 128), ("VADDR", 1), ("IDXEN", 1)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
    ]);
    let mut st = KernelState::default();
    let format = 4 | 5 << 3 | 6 << 6 | 7 << 9 | 20 << 12;
    st.sgpr[12..16].copy_from_slice(&[0x100, 4 << 16, 64, format | 1 << 23]);
    for (i, v) in st.vgpr.iter_mut().enumerate() {
        v[1] = 32 + i as u32;
        v[10] = 0x100 + i as u32;
        v[11] = 0x200 + i as u32;
    }
    let mut mem = vec![0u32; 256];
    for i in 0..64 {
        mem[64 + i] = 0x2000 + i as u32;
    }
    let got = direct(&code, &st, &mem);
    for i in 0..32 {
        assert_eq!(
            got.mem[64 + i],
            (0x2000 + i as u32) + (0x100 + i as u32),
            "IDXEN=0 with ADD_TID_ENABLE uses lane {i}"
        );
        assert_eq!(
            got.mem[64 + 32 + i],
            (0x2000 + 32 + i as u32) + (0x200 + i as u32),
            "IDXEN=1 uses vindex (matching HLSL backend) lane {i}"
        );
    }
    assert_eq!(got.mem[64 + 64], 0, "slot past num_records untouched");
}

#[test]
fn mimg_d_g16_reads_coords_after_packed_f16_grads() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestSampler, TestTexture, TexDim};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    // 2D IMAGE_SAMPLE_D_G16 address layout:
    // v[0] = (dx.x_f16 | dx.y_f16<<16), v[1] = (dy.x_f16 | dy.y_f16<<16), v[2] = u, v[3] = v.
    // v[4], v[5] hold sentinel coordinates (0.125, 0.125) that would be mis-read if grads took 4 dwords.
    let code = prog(&[
        ("IMAGE_SAMPLE_D_G16", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
    ]);
    let dxil = runner::direct_kernel(&code, false).unwrap();
    crate::gpu::dxil::validate::validate(&dxil).unwrap();
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    for v in &mut st.vgpr {
        v[0] = 0x0000_3400; // dx = (0.25_h, 0.0_h)
        v[1] = 0x3400_0000; // dy = (0.0_h, 0.25_h)
        v[2] = f(0.875); // texel x = 3
        v[3] = f(0.625); // texel y = 2
        v[4] = f(0.125); // sentinel (would hit texel (0, 0) if G16 were ignored)
        v[5] = f(0.125);
    }
    let mut data = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for c in [x as f32 + 10.0, y as f32 + 20.0, 3.0, 1.0] {
                data.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    let tex = [TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data, uav: false }];
    let samp = [TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_POINT, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None }];
    let got = runner::run_with(&dxil, &st, &[], &tex, &samp).unwrap();
    for r in &got.vgpr[..32] {
        assert_eq!([f32::from_bits(r[10]), f32::from_bits(r[11])], [13.0, 22.0], "G16 must read coords at v[2..3]");
    }
}

// Optional read-only check. A static instruction in a submitted shader
// does not prove that the branch containing it executed.
#[test]
#[ignore = "requires UCL_ISA_LOG and UCL_ISA_INPUTS (shader pack or file with DXBC containers)"]
fn isa_scan_logged_programs() {
    use crate::gpu::{pack, rdna2, shader, xbox};
    use std::collections::{BTreeMap, BTreeSet};
    let bytes = std::fs::read(std::env::var_os("UCL_ISA_LOG").unwrap()).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let mut keys = BTreeMap::new();
    let mut measured = BTreeSet::new();
    for line in text.lines() {
        if let Some((stage, rest)) = line.split_once("[SHADER] ").and_then(|(_, s)| s.split_once(' ')) {
            if let Some((hex, _)) = rest.split_once(": ") {
                if hex.len() == 16 && matches!(stage, "cs" | "ms" | "ps" | "vs" | "gs") {
                    if let Ok(hash) = u64::from_str_radix(hex, 16) { keys.insert(hash, stage); }
                }
            }
        }
        if line.contains("GPU times:") && line.contains("ms/frame") {
            for part in line.split("dump hash ").skip(1) {
                if let Some(hash) = part.get(..16).and_then(|s| u64::from_str_radix(s,16).ok()) { measured.insert(hash); }
            }
        }
    }
    let mut found = BTreeSet::new();
    let mut counts = BTreeMap::<(&str, &str), usize>::new();
    let mut cases = BTreeMap::<&str, BTreeSet<u64>>::new();
    let mut incomplete = 0;
    let mut visit = |blob: &[u8]| {
        let hash = shader::fnv64(blob);
        let Some(&stage) = keys.get(&hash) else { return };
        if found.contains(&hash) { return; }
        let Some(sh) = xbox::parse(blob) else { return };
        let mut flags = BTreeSet::new();
        let mut decoded = false;
        for f in &sh.fssm {
            for p in &f.programs {
                let Some(code) = f.data.get(p.offset..p.offset.saturating_add(p.len)) else { incomplete += 1; continue; };
                let mut pc = 0;
                while pc+4 <= code.len() {
                    let Ok(d) = rdna2::decode(&code[pc..], pc as u64) else { incomplete += 1; break; };
                    pc += d.len;
                    decoded = true;
                    let field = |key| rdna2::field_value(d.enc, &d.words, key).unwrap_or(0);
                    let inline = |key| (240..=248).contains(&field(key));
                    let name = d.inst.name;
                    if name.starts_with("V_FMA_MIX") {
                        let half = field("OP_SEL_HI") | (field("OP_SEL_HI_2") << 2);
                        for (i,key) in ["SRC0","SRC1","SRC2"].into_iter().enumerate() {
                            if half & (1 << i) != 0 && inline(key) {
                                flags.insert(if field("OP_SEL") & (1 << i) != 0 {"mix_hi"} else {"mix_lo"});
                            }
                        }
                    }
                    if name == "V_DOT2_F32_F16" && inline("SRC2") { flags.insert("dot2"); }
                    if name == "V_CVT_F32_F16" && d.enc.name == "ENC_VOP3" && (field("ABS") | field("NEG")) & 1 != 0 { flags.insert("cvt_vop3"); }
                    if name.starts_with("BUFFER_") && field("IDXEN") != 0 { flags.insert("idxen_only_no_descriptor_info"); }
                }
            }
        }
        if !decoded { return; }
        found.insert(hash);
        *counts.entry((stage, "total")).or_default() += 1;
        for flag in &flags {
            *counts.entry((stage, flag)).or_default() += 1;
            cases.entry(flag).or_default().insert(hash);
        }
        if measured.contains(&hash) {
            eprintln!("timed {stage} {hash:016x} {flags:?}");
        }
    };
    for file in std::env::split_paths(&std::env::var_os("UCL_ISA_INPUTS").unwrap()) {
        let bytes = std::fs::read(file).unwrap();
        if bytes.starts_with(pack::RPF9_MAGIC) {
            for r in pack::scan(&bytes, 0x40) {
                if let Some(blob) = pack::inflate(&bytes, &r) { visit(&blob); }
            }
        } else {
            for (i, _) in bytes.windows(4).enumerate().filter(|(_, s)| *s == b"DXBC") {
                let tail = &bytes[i..];
                let Some(len) = tail.get(24..28) else { continue };
                let n = u32::from_le_bytes(len.try_into().unwrap()) as usize;
                if (32..=64<<20).contains(&n) {
                    if let Some(blob) = tail.get(..n) { visit(blob); }
                }
            }
        }
    }
    eprintln!("coverage found={}/{} timed={}/{} incomplete_programs={incomplete}", found.len(), keys.len(), measured.intersection(&found).count(), measured.len());
    for ((stage, flag), n) in counts { eprintln!("coverage {stage} {flag} {n}"); }
    for (flag, hashes) in cases { eprintln!("coverage all {flag} {} timed={}", hashes.len(), measured.intersection(&hashes).count()); }
    assert!(!found.is_empty());
}

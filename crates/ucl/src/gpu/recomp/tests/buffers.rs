use super::*;

/// RDNA2 ISA 7.2.1 discards each S_LOAD address component's low two bits
/// before addition. Adding first can turn those discarded bits into a dword carry.
#[test]
fn gpu_smem_aligns_each_address_component() {
    if !gpu_ready() {
        return;
    }
    let arena = crate::gpu::uma::Uma::with_windows(2, 1 << 20).unwrap();
    let (w0, w1) = (arena.window(0).0 as u64, arena.window(1).0 as u64);
    for w in [w0, w1] {
        for i in 0..64u64 {
            unsafe { *((w + 0x100 + 4 * i) as *mut u32) = 0xCAFE_0000 + i as u32; }
        }
    }
    for (windows, base) in [(1, 0x100u64), (2, w1 + 0x100)] {
        for (name, count) in [("S_LOAD_DWORD", 1), ("S_LOAD_DWORDX2", 2),
            ("S_LOAD_DWORDX4", 4), ("S_LOAD_DWORDX8", 8), ("S_LOAD_DWORDX16", 16)] {
            let code = prog(&[
                (name, "ENC_SMEM", &[("SDATA", 16), ("SBASE", 0), ("OFFSET", 3), ("SOFFSET", 8)], None),
                (name, "ENC_SMEM", &[("SDATA", 32), ("SBASE", 0), ("OFFSET", 6), ("SOFFSET", 9)], None),
                (name, "ENC_SMEM", &[("SDATA", 48), ("SBASE", 0), ("OFFSET", 0x1FFFFF), ("SOFFSET", 10)], None), // -1 rounds down to -4
                (name, "ENC_SMEM", &[("SDATA", 64), ("SBASE", 0), ("OFFSET", 0x1FFFFC), ("SOFFSET", 11)], None), // aligned negative offset
                (name, "ENC_SMEM", &[("SDATA", 80), ("SBASE", 0), ("OFFSET", 4), ("SOFFSET", 125)], None), // null offset control
            ]);
            let t = translate(&code, &on_gpu(Options { mem_windows: windows, ..Default::default() })).unwrap();
            assert!(t.complete(), "{:?}", t.unsupported_why);
            let dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap();
            for low in 0..4u64 {
                let mut st = KernelState::default();
                st.sgpr[0..2].copy_from_slice(&[(base + low) as u32, ((base + low) >> 32) as u32]);
                st.sgpr[8..12].copy_from_slice(&[3, 2, 11, 8]);

                let r = runner::run_in_arena(&dxil, &st, &arena).unwrap();
                for (dst, first) in [(16, 0), (32, 1), (48, 1), (64, 1), (80, 1)] {
                    for i in 0..count {
                        assert_eq!(r.sgpr[dst + i], 0xCAFE_0000 + first + i as u32,
                            "{name}, windows {windows}, base low bits {low}, s{}", dst + i);
                    }
                }
            }
        }
    }
}

/// Multi-dword loads as the emitter groups them (four dwords per memory access, bounds checks
/// without branches): an unaligned `s_load`, `s_buffer_load`s that straddle num_records, and
/// vector buffer loads with lanes past the end and inactive lanes (which keep their registers).
#[test]
fn gpu_grouped_loads_bounds_and_inactive_lanes() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        ("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 0), ("OFFSET", 0x22), ("SOFFSET", 125)], None), // low bits ignored
        ("S_BUFFER_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 24), ("SBASE", 2), ("OFFSET", 0), ("SOFFSET", 125)], None), // 5 of 8 in range
        ("S_BUFFER_LOAD_DWORDX16", "ENC_SMEM", &[("SDATA", 32), ("SBASE", 4), ("OFFSET", 0), ("SOFFSET", 125)], None),
        ("S_BUFFER_LOAD_DWORDX2", "ENC_SMEM", &[("SDATA", 48), ("SBASE", 2), ("OFFSET", 16), ("SOFFSET", 125)], None), // 1 of 2
        ("V_CMPX_GT_U32", "ENC_VOPC", &[("SRC0", 128 + 48), ("VSRC1", 1)], None), // lanes 0..47
        ("BUFFER_LOAD_DWORDX3", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 1), ("SRSRC", 3), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORDX2", "ENC_MUBUF", &[("VDATA", 13), ("VADDR", 2), ("SRSRC", 13), ("SOFFSET", 128), ("OFFEN", 1)], None),
    ]);
    let mut mem = vec![0u32; 1024];
    for (i, m) in mem.iter_mut().enumerate() {
        *m = 0x1000 + i as u32;
    }
    let mut st = KernelState::default();
    st.sgpr[0] = 0; // flat pointer 0
    st.sgpr[4..8].copy_from_slice(&[0x80, 0, 20, 0]); // V#: base 0x80, 20 bytes
    st.sgpr[8..12].copy_from_slice(&[0x100, 0, 0x100, 0]); // V#: base 0x100, 0x100 bytes
    st.sgpr[12..16].copy_from_slice(&[0x100, 12 << 16, 40, 0]); // V#: base 0x100, stride 12, 40 records
    st.sgpr[52..56].copy_from_slice(&[0x400, 0, 0x104, 0]); // V#: base 0x400, 0x104 bytes
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = l as u32;
        r[2] = 8 * l as u32;
        for k in 10..15 {
            r[k] = 0xDEAD;
        }
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    for i in 0..8 {
        assert_eq!(r.sgpr[16 + i], 0x1008 + i as u32, "s_load_dwordx8 dword {i}");
        assert_eq!(r.sgpr[24 + i], if i < 5 { 0x1020 + i as u32 } else { 0 }, "s_buffer_load_dwordx8 dword {i}");
    }
    for i in 0..16 {
        assert_eq!(r.sgpr[32 + i], 0x1040 + i as u32, "s_buffer_load_dwordx16 dword {i}");
    }
    assert_eq!((r.sgpr[48], r.sgpr[49]), (0x1024, 0), "s_buffer_load_dwordx2 across num_records");
    for l in 0..64usize {
        for k in 0..3usize {
            let want = if l >= 48 { 0xDEAD } else if l < 40 { 0x1040 + 3 * l as u32 + k as u32 } else { 0 };
            assert_eq!(r.vgpr[l][10 + k], want, "lane {l} buffer_load_dwordx3 (idxen) dword {k}");
        }
        for k in 0..2usize {
            let off = 8 * l + 4 * k;
            let want = if l >= 48 { 0xDEAD } else if off + 4 <= 0x104 { 0x1100 + (off / 4) as u32 } else { 0 };
            assert_eq!(r.vgpr[l][13 + k], want, "lane {l} buffer_load_dwordx2 (offen) dword {k}");
        }
    }
}

/// A real console vertex shader from the retail pack, run on the PC GPU
/// (needs UCL_SAMPLE_RPF=…\shaders.rpf).
#[test]
fn gpu_retail_vs_blit_gen_amb_cube() {
    let Ok(path) = std::env::var("UCL_SAMPLE_RPF") else {
        println!("UCL_SAMPLE_RPF not set – skipping");
        return;
    };
    if !gpu_ready() {
        return;
    }
    let data = std::fs::read(&path).unwrap();
    let rec = crate::gpu::pack::scan(&data, 0x40).into_iter().find(|r| r.name == "VS_BlitGenAmbCube_0cfdb358_Wrapped").expect("record");
    let blob = crate::gpu::pack::inflate(&data, &rec).unwrap();
    let sh = crate::gpu::xbox::parse(&blob).unwrap();
    let fs = &sh.fssm[0];
    let p = fs.programs[0];
    let code = &fs.data[p.offset..p.offset + p.len];
    let t = translate(code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported, t.hlsl);
    println!("{}", t.hlsl);
    // the fetch shader would load POSITION into v4..; give every lane its own vertex
    let mut st = KernelState::default();
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[4] = f((l % 8) as f32 / 7.0);
        r[5] = f((l / 8) as f32 / 7.0);
    }
    let (r, _) = runner::run_program(code, &st, &[]).unwrap();
    for l in 0..64 {
        let x = (l % 8) as f32 / 7.0;
        let y = (l / 8) as f32 / 7.0;
        let pos: Vec<f32> = (0..4).map(|c| f32::from_bits(r.export(12, l, c))).collect();
        assert_eq!(pos, vec![x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0], "lane {l}: SV_Position");
        let p0: Vec<f32> = (0..4).map(|c| f32::from_bits(r.export(32, l, c))).collect();
        assert_eq!(p0, vec![0.0, 0.0, 0.0, 1.0], "lane {l}: param0");
    }
}

#[test]
fn gpu_sdwa_dpp_and_cross_lane() {
    if !gpu_ready() {
        return;
    }
    let code = prog(&[
        // v10 = (float)(v1 byte 2)      SRC0=0xF9 (SDWA), VSRC0=1, SRC0_SEL=BYTE_2, DST_SEL=DWORD
        ("V_CVT_F32_U32", "VOP1_VOP_SDWA", &[("VDST", 10), ("SRC0", 0xF9), ("VSRC0", 1), ("SRC0_SEL", 2), ("DST_SEL", 6)], None),
        // v11 = sext(v1 word1) + v2 written into word 0 of v11, upper word preserved
        ("V_ADD_NC_U32", "VOP2_VOP_SDWA", &[("VDST", 11), ("SRC0", 0xF9), ("VSRC0", 1), ("VSRC1", 2), ("SRC0_SEL", 5), ("SRC0_SEXT", 1), ("SRC1_SEL", 6), ("DST_SEL", 4), ("DST_UNUSED", 2)], None),
        // v12 = v0 of lane (lane ^ 1 within quad): quad_perm [1,0,3,2] = 0b10_11_00_01 = 0xB1
        ("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 12), ("SRC0", 0xFA), ("VSRC0", 0), ("DPP_CTRL", 0xB1), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None),
        // v13 = v0 of lane-1 within row; lane 0 of each row has no source → 0 (bound_ctrl)
        ("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 13), ("SRC0", 0xFA), ("VSRC0", 0), ("DPP_CTRL", 0x111), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF), ("BOUND_CTRL", 1)], None),
        // v14 = row_mirror, rows 1 and 3 only (row_mask 0b1010)
        ("V_MOV_B32", "VOP1_VOP_DPP16", &[("VDST", 14), ("SRC0", 0xFA), ("VSRC0", 0), ("DPP_CTRL", 0x140), ("ROW_MASK", 0xA), ("BANK_MASK", 0xF)], None),
        // v15 = v0 of lane 7 - (lane & 7) in each group of 8 (DPP8)
        ("V_MOV_B32", "VOP1_VOP_DPP8", &[("VDST", 15), ("SRC0", 0xE9), ("VSRC0", 0), ("LANE_SEL_0", 7), ("LANE_SEL_1", 6), ("LANE_SEL_2", 5), ("LANE_SEL_3", 4), ("LANE_SEL_4", 3), ("LANE_SEL_5", 2), ("LANE_SEL_6", 1), ("LANE_SEL_7", 0)], None),
        // v16 = swizzle: lane ^ 4 (BitMode: and 0x1F, or 0, xor 4)
        ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 16), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 4 << 2)], None),
        // v17 = permlanex16 with identity selects → lane ^ 16
        ("V_PERMLANEX16_B32", "ENC_VOP3", &[("VDST", 17), ("SRC0", V), ("SRC1", 255), ("SRC2", 3)], Some(0x7654_3210)),
        // v18 = fma_mix(f16 lo of v3, f16 hi of v3, f32 v4) = 1.5 * 2.0 + 0.25
        ("V_FMA_MIX_F32", "ENC_VOP3P", &[("VDST", 18), ("SRC0", V + 3), ("SRC1", V + 3), ("SRC2", V + 4), ("OP_SEL", 0b010), ("OP_SEL_HI", 0b11), ("OP_SEL_HI_2", 0)], None),
        // v19 = cube face of (v5, v6, v7)
        ("V_CUBEID_F32", "ENC_VOP3", &[("VDST", 19), ("SRC0", V + 5), ("SRC1", V + 6), ("SRC2", V + 7)], None),
    ]);
    let mut st = KernelState::default();
    st.sgpr[3] = 0xFEDC_BA98; // permlanex16 selects for lanes 8..15 of a row
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 100 + l as u32;
        r[1] = 0x8001_0000 | ((l as u32) << 16 & 0x00F0_0000) ;
        r[2] = 10;
        r[11] = 0xAAAA_5555;
        r[14] = 0xDEAD;
        r[3] = 0x4000_3E00; // hi = 2.0h, lo = 1.5h
        r[4] = f(0.25);
        let axis = l % 3;
        r[5] = f(if axis == 0 { -3.0 } else { 0.5 });
        r[6] = f(if axis == 1 { 3.0 } else { 0.5 });
        r[7] = f(if axis == 2 { -3.0 } else { 0.5 });
    }
    let r = runner::run_code(&code, &st, &[]).unwrap();
    for l in 0..64usize {
        let v = &r.vgpr[l];
        let v1 = 0x8001_0000u32 | ((l as u32) << 16 & 0x00F0_0000);
        assert_eq!(f32::from_bits(v[10]), ((v1 >> 16) & 0xFF) as f32, "lane {l} sdwa byte2");
        let w1 = ((v1 >> 16) as u16 as i16 as i32) as u32;
        assert_eq!(v[11], 0xAAAA_0000 | (w1.wrapping_add(10) & 0xFFFF), "lane {l} sdwa word1 sext + preserve");
        assert_eq!(v[12], 100 + (l ^ 1) as u32, "lane {l} quad_perm");
        assert_eq!(v[13], if l % 16 == 0 { 0 } else { 100 + l as u32 - 1 }, "lane {l} row_shr:1 bound_ctrl");
        let row = l / 16;
        assert_eq!(v[14], if row % 2 == 1 { 100 + (row * 16 + 15 - l % 16) as u32 } else { 0xDEAD }, "lane {l} row_mirror row_mask");
        assert_eq!(v[15], 100 + ((l & !7) | (7 - (l & 7))) as u32, "lane {l} dpp8");
        assert_eq!(v[16], 100 + (l ^ 4) as u32, "lane {l} ds_swizzle");
        let n = if l % 16 < 8 { (0x7654_3210u32 >> (4 * (l % 8))) & 15 } else { (0xFEDC_BA98u32 >> (4 * (l % 8))) & 15 };
        assert_eq!(v[17], 100 + ((l & !31) | ((l & 16) ^ 16) | n as usize) as u32, "lane {l} permlanex16");
        assert_eq!(f32::from_bits(v[18]), 1.5 * 2.0 + 0.25, "lane {l} fma_mix");
        let face = match l % 3 {
            0 => 1.0,
            1 => 2.0,
            _ => 5.0,
        };
        assert_eq!(f32::from_bits(v[19]), face, "lane {l} cubeid");
    }
}

#[test]
fn buffer_format_table_matches_llvm() {
    // every BUF_FMT_* in LLVM's gfx10 MTBUF tests must decode to the same name
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/llvm-amdgpu");
    let mut checked = 0;
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        for line in std::fs::read_to_string(e.path()).unwrap_or_default().lines() {
            let Some(i) = line.find("format:[BUF_FMT_") else { continue };
            if !line.starts_with("# GFX10") {
                continue;
            }
            let name = &line[i + 16..line[i..].find(']').unwrap() + i];
            let Some(enc) = line.split("encoding: [").nth(1) else { continue };
            let b: Vec<u8> = enc.trim_end_matches(']').split(',').filter_map(|x| u8::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect();
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            assert_eq!(super::super::emit::BUF_FORMATS[((w >> 19) & 0x7F) as usize], name, "{line}");
            checked += 1;
        }
    }
    assert!(checked >= 10, "{checked}");
}

/// A V# with ADD_TID_ENABLE (word 3 bit 23) and no IDXEN takes the lane as the index: lane l
/// reads base + l * stride (AnyPS5#21970 / #24781, gfx1036). Stride 4, no offsets.
#[test]
fn gpu_buffer_add_tid_indexes_by_lane() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let code = prog(&[("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 10), ("SRSRC", 3), ("SOFFSET", 128)], None)]);
    let mut mem = vec![0u32; 512];
    for l in 0..64 {
        mem[0x100 / 4 + l] = 0xA000 + l as u32;
    }
    let mut st = KernelState::default();
    // stride 4 in word 1 [29:16], num_records 64, ADD_TID_ENABLE in word 3 bit 23
    st.sgpr[12..16].copy_from_slice(&[0x100, 4 << 16, 64, ident | 20 << 12 | 1 << 23]);
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let got: Vec<u32> = (0..64).map(|l| r.vgpr[l][10]).collect();
    let want: Vec<u32> = (0..64).map(|l| 0xA000 + l as u32).collect();
    assert_eq!(got, want, "lane l reads element l");
}

#[test]
fn buffer_format_d16_packs_and_unpacks_halves() {
    let code = prog(&[
        ("BUFFER_LOAD_FORMAT_D16_XYZW", "ENC_MUBUF", &[("VDATA", 10), ("SRSRC", 3), ("SOFFSET", 128)], None),
        ("BUFFER_LOAD_FORMAT_D16_HI_X", "ENC_MUBUF", &[("VDATA", 12), ("SRSRC", 3), ("SOFFSET", 128)], None),
        ("TBUFFER_STORE_FORMAT_D16_XYZ", "ENC_MTBUF", &[("VDATA", 14), ("SRSRC", 4), ("SOFFSET", 128), ("FORMAT", 71)], None),
        ("BUFFER_STORE_FORMAT_D16_HI_X", "ENC_MUBUF", &[("VDATA", 16), ("SRSRC", 3), ("SOFFSET", 128)], None),
    ]);
    let t = translate(&code, &Options::default()).unwrap();
    assert!(t.complete(), "{:?}\n{}", t.unsupported_why, t.hlsl);
    assert!(t.hlsl.contains("v10 = t1_ok ? (select(t1_int") && t.hlsl.contains("v11 = t1_ok ? (select(t1_int"), "{}", t.hlsl);
    assert!(t.hlsl.contains("v12 = (v12 & 0xFFFFu) | (t2_ok ? (select(t2_int") && t.hlsl.contains("<< 16) : 0u)"), "{}", t.hlsl);
    assert!(t.hlsl.contains("uint t3_ty = (t3_info >> 3) & 7u") && t.hlsl.contains("f16tof32(((v14) & 0xFFFFu))"), "{}", t.hlsl);
    assert!(t.hlsl.contains("f16tof32(((v16 >> 16) & 0xFFFFu))"), "{}", t.hlsl);
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl));
        direct_check(&code, &Options::default());
    }
}

#[test]
fn gpu_typed_buffer_loads_and_stores() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let bgra = 6 | 5 << 3 | 4 << 6 | 7 << 9;
    let vs = |base: u32, fmt: u32, sel: u32| [base, 0, 0x100, sel | fmt << 12];
    let code = prog(&[
        ("BUFFER_LOAD_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 10), ("SRSRC", 3), ("SOFFSET", 128)], None),             // A
        ("BUFFER_LOAD_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 14), ("SRSRC", 4), ("SOFFSET", 128)], None),             // B
        ("BUFFER_LOAD_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 18), ("SRSRC", 5), ("SOFFSET", 128)], None),             // C
        ("BUFFER_LOAD_FORMAT_X", "ENC_MUBUF", &[("VDATA", 22), ("SRSRC", 6), ("SOFFSET", 128), ("OFFSET", 2)], None), // D (unaligned)
        ("BUFFER_LOAD_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 23), ("SRSRC", 7), ("SOFFSET", 128)], None),              // E
        ("TBUFFER_LOAD_FORMAT_XY", "ENC_MTBUF", &[("VDATA", 26), ("SRSRC", 8), ("SOFFSET", 128), ("FORMAT", 64)], None), // F
        ("BUFFER_LOAD_FORMAT_X", "ENC_MUBUF", &[("VDATA", 28), ("SRSRC", 6), ("SOFFSET", 128), ("OFFSET", 0x200)], None), // out of range
        ("BUFFER_LOAD_FORMAT_D16_XY", "ENC_MUBUF", &[("VDATA", 31), ("SRSRC", 4), ("SOFFSET", 128)], None),
        ("BUFFER_LOAD_FORMAT_D16_X", "ENC_MUBUF", &[("VDATA", 32), ("SRSRC", 6), ("SOFFSET", 128), ("OFFSET", 2)], None),
        ("TBUFFER_LOAD_FORMAT_D16_XY", "ENC_MTBUF", &[("VDATA", 33), ("SRSRC", 8), ("SOFFSET", 128), ("FORMAT", 64)], None),
        ("BUFFER_STORE_FORMAT_D16_XY", "ENC_MUBUF", &[("VDATA", 34), ("SRSRC", 10), ("SOFFSET", 128)], None),
        ("BUFFER_LOAD_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 35), ("SRSRC", 11), ("SOFFSET", 128)], None),
        ("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 35), ("SRSRC", 13), ("SOFFSET", 128)], None),
        ("V_CVT_PK_U8_F32", "ENC_VOP3", &[("VDST", 29), ("SRC0", V + 30), ("SRC1", 130), ("SRC2", 255)], Some(0x1122_3344)),
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 0), ("VADDR", 1), ("SRSRC", 9), ("SOFFSET", 128), ("OFFEN", 1)], None),
        ("S_BITSET1_B32", "ENC_SOP1", &[("SDST", 50), ("SSRC0", 133)], None),
    ]);
    let mut mem = vec![0u32; 512];
    mem[0x100 / 4] = u32::from_le_bytes([0x00, 0x80, 0xFF, 0x40]); // A: 8_8_8_8_UNORM
    mem[0x110 / 4] = 0x3C00 | 0xC000 << 16; // B: 16_16_FLOAT (1.0, -2.0)
    mem[0x114 / 4] = 1023 | 512 << 20 | 3 << 30; // C: 2_10_10_10_UNORM
    mem[0x118 / 4] = 0x8001 << 16; // D: 16_SNORM at byte 0x11A
    mem[0x11C / 4] = 0x3C0 | 0x400 << 11 | 0x1C0 << 22; // E: 10_11_11_FLOAT (1.0, 2.0, 0.5)
    mem[0x120 / 4] = f(1.5);
    mem[0x124 / 4] = f(-3.25); // F: 32_32_FLOAT
    mem[0x140 / 4..0x150 / 4].copy_from_slice(&[f(1.25), f(-2.5), f(3.75), f(-4.5)]);
    let mut st = KernelState::default();
    for (i, v) in [
        vs(0x100, 56, bgra),
        vs(0x110, 29, ident),
        vs(0x114, 50, ident),
        vs(0x118, 8, ident),
        vs(0x11C, 36, ident),
        vs(0x120, 0, ident),
        [0x400, 0, 0x100, 0],
    ]
    .iter()
    .enumerate()
    {
        st.sgpr[12 + 4 * i..16 + 4 * i].copy_from_slice(v);
    }
    st.sgpr[40..44].copy_from_slice(&vs(0x130, 29, ident));
    st.sgpr[44..48].copy_from_slice(&vs(0x140, 77, 0 | 1 << 3 | 4 << 6 | 7 << 9));
    st.sgpr[52..56].copy_from_slice(&vs(0x150, 77, ident));
    st.sgpr[50] = 1;
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[0] = 0xC0DE_0000 | l as u32;
        r[1] = 4 * l as u32;
        r[30] = f(200.6);
        r[34] = 0xB800_4000; // packed f16: +2.0, -0.5
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let fl = |x: u32| f32::from_bits(x);
    // normalised mid values: within 2 ULP (DXC divides approximately); endpoints exact
    let near = |got: u32, want: f32| (got as i64 - want.to_bits() as i64).abs() <= 2;
    for l in 0..64 {
        let v = &r.vgpr[l];
        assert!(
            v[10] == f(1.0) && near(v[11], 128.0 / 255.0) && v[12] == 0 && near(v[13], 64.0 / 255.0),
            "lane {l} A unorm8 bgra {:?}",
            [fl(v[10]), fl(v[11]), fl(v[12]), fl(v[13])]
        );
        assert_eq!([fl(v[14]), fl(v[15]), fl(v[16]), fl(v[17])], [1.0, -2.0, 0.0, 1.0], "lane {l} B 16_16_float");
        assert!(
            v[18] == f(1.0) && v[19] == 0 && near(v[20], 512.0 / 1023.0) && v[21] == f(1.0),
            "lane {l} C 2_10_10_10 {:?}",
            [fl(v[18]), fl(v[19]), fl(v[20]), fl(v[21])]
        );
        assert_eq!(fl(v[22]), -1.0, "lane {l} D 16_snorm unaligned");
        assert_eq!([fl(v[23]), fl(v[24]), fl(v[25])], [1.0, 2.0, 0.5], "lane {l} E 10_11_11_float");
        assert_eq!([fl(v[26]), fl(v[27])], [1.5, -3.25], "lane {l} F tbuffer 32_32_float");
        assert_eq!(v[28], 0, "lane {l} out of range");
        assert_eq!(v[31], 0xC000_3C00, "lane {l} d16 16_16_float");
        assert_eq!(v[32], 0x0000_BC00, "lane {l} d16 16_snorm");
        assert_eq!(v[33], 0xC280_3E00, "lane {l} d16 tbuffer 32_32_float");
        assert_eq!([fl(v[35]), fl(v[36]), fl(v[37]), fl(v[38])], [0.0, 1.0, 1.25, -4.5], "lane {l} 32_32_32_32 selectors");
        assert_eq!(v[29], 0x11C9_3344, "lane {l} v_cvt_pk_u8_f32 into byte 2");
        assert_eq!(r.mem[0x400 / 4 + l], 0xC0DE_0000 | l as u32, "lane {l} buffer_store_dword");
    }
    assert_eq!(r.mem[0x130 / 4], 0xB800_4000, "d16 store 16_16_float");
    assert_eq!(&r.mem[0x150 / 4..0x160 / 4], &[f(0.0), f(1.0), f(1.25), f(-4.5)], "32_32_32_32 store");
    assert_eq!(r.sgpr[50], 1 | 1 << 5, "s_bitset1");
}

#[test]
fn gpu_buffer_d16_loads_of_32_bit_floats_truncate() {
    // RDNA2 packs a D16 load of a 32-bit float toward zero (boykopovar/AnyPS5#22750). The host's
    // legacyF32ToF16 truncates on some drivers and rounds to nearest on others (vkd3d-proton), so
    // these values tell the two apart: 1 + 1.5 / 1.75 ulp, overflow, a denormal half-way.
    if !gpu_ready() {
        return;
    }
    const IN: [u32; 8] = [0x3F80_3000, 0x3F80_3800, 0x4788_B800, 0xC788_B800, 0x477F_FF00, 0x33C0_0000, 0xBFC0_0000, 0x7F80_0000];
    const WANT: [u16; 8] = [0x3C01, 0x3C01, 0x7BFF, 0xFBFF, 0x7BFF, 0x0001, 0xBE00, 0x7C00];
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let code = prog(&[("BUFFER_LOAD_FORMAT_D16_X", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 1), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)], None)]);
    let mut mem = vec![0u32; 512];
    mem[0x40..0x48].copy_from_slice(&IN);
    let mut st = KernelState::default();
    st.sgpr[12..16].copy_from_slice(&[0x100, 0, 0x100, ident | 22 << 12]); // 32_FLOAT
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = 4 * (l % 8) as u32;
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let mut bad = Vec::new();
    for l in 0..64 {
        let got = (r.vgpr[l][10] & 0xFFFF) as u16;
        if got != WANT[l % 8] {
            bad.push(format!("lane {l}: {:#010x} -> {got:#06x}, want {:#06x}", IN[l % 8], WANT[l % 8]));
        }
    }
    assert!(bad.is_empty(), "{} of 64 differ:
{}", bad.len(), bad.join("
"));
}

/// D16 format loads of 16_UNORM / 16_SNORM: RDNA2 rounds the normalised value to f16 once, to
/// nearest even (UCL-BT-020, gfx1031; AnyPS5#22750 over 256 16-bit codes, gfx1036). 64 lanes each
/// load their own code; the expected halves are the exact value rounded once.
#[test]
fn gpu_buffer_d16_loads_of_16_bit_norms_round_once() {
    if !gpu_ready() {
        return;
    }
    const UNORM: [u16; 64] = [0x0000, 0xFFFF, 0xFFAF, 0xFFEF, 0x0801, 0x0803, 0x0805, 0x0807, 0x8000, 0x7FFF, 0x1234, 0x4321, 0xEBBE, 0x78FA, 0xE20F, 0xF2BF, 0x4275, 0x8398, 0xBD51, 0x1BC1, 0xB57A, 0x7378, 0x64F0, 0x9631, 0xA93D, 0x1078, 0xE750, 0x620A, 0x03BF, 0x5971, 0x9EFA, 0xA070, 0xC8CB, 0x2DF2, 0xF2DD, 0xEEA9, 0x028F, 0xD55A, 0x6C19, 0x23A3, 0xE272, 0x61DF, 0x186A, 0xB09A, 0x0F62, 0xAD5F, 0x89C7, 0xDB80, 0x92C3, 0x507A, 0x6FF9, 0x5CFD, 0xF790, 0xCFC4, 0xB827, 0xE334, 0x70BB, 0xF609, 0x5ADA, 0x4EDA, 0xDEC6, 0xCA73, 0xAAE7, 0x0E6C];
    const UNORM_F16: [u16; 64] = [0x0000, 0x3C00, 0x3BFD, 0x3BFF, 0x2801, 0x2802, 0x2803, 0x2804, 0x3800, 0x3800, 0x2C8D, 0x3432, 0x3B5E, 0x3790, 0x3B10, 0x3B96, 0x3427, 0x381D, 0x39EB, 0x2EF0, 0x39AC, 0x3738, 0x364F, 0x38B2, 0x394A, 0x2C1E, 0x3B3B, 0x3621, 0x237E, 0x3597, 0x38F8, 0x3904, 0x3A46, 0x31BE, 0x3B97, 0x3B75, 0x211E, 0x3AAB, 0x36C2, 0x3074, 0x3B14, 0x361E, 0x2E1B, 0x3985, 0x2BB1, 0x396B, 0x384E, 0x3ADC, 0x3896, 0x3508, 0x3700, 0x35D0, 0x3BBD, 0x3A7E, 0x39C1, 0x3B1A, 0x370C, 0x3BB0, 0x35AE, 0x34EE, 0x3AF6, 0x3A54, 0x3957, 0x2B36];
    const SNORM: [u16; 64] = [0x0000, 0x7FFF, 0x8000, 0x8001, 0x7FF7, 0x8009, 0x0401, 0x0403, 0xFBFF, 0xC000, 0x4000, 0x0001, 0x0669, 0x5B5B, 0x93FA, 0x9DB5, 0xAA7E, 0x4B72, 0x6920, 0xC24D, 0x6F99, 0x4FDA, 0x507E, 0xE531, 0x1C88, 0x0D1A, 0x3151, 0xDB97, 0xDA66, 0xADB0, 0xF832, 0xE808, 0xFE62, 0xD349, 0xEFCC, 0xFC89, 0xFF9D, 0xAEB5, 0x3CAB, 0xA475, 0x1B07, 0xFCAC, 0x2B11, 0x067A, 0xA023, 0x872F, 0xAC57, 0x775A, 0x3629, 0x315A, 0xA1B8, 0x6C88, 0xA7C3, 0xD5E3, 0xECDC, 0x4E5C, 0x6CEB, 0xFB6D, 0x0ED9, 0x00B7, 0x0A51, 0x205A, 0x490A, 0x246B];
    const SNORM_F16: [u16; 64] = [0x0000, 0x3C00, 0xBC00, 0xBC00, 0x3BFF, 0xBBFF, 0x2801, 0x2803, 0xA801, 0xB800, 0x3800, 0x0200, 0x2A69, 0x39B6, 0xBAC0, 0xBA25, 0xB958, 0x38B7, 0x3A92, 0xB7B6, 0x3AFA, 0x38FE, 0x3908, 0xB2B4, 0x3322, 0x2E8D, 0x362A, 0xB48D, 0xB4B3, 0xB925, 0xABCE, 0xB1FE, 0xA278, 0xB597, 0xB00D, 0xA6EE, 0x9A30, 0xB915, 0x3795, 0xB9B9, 0x32C2, 0xA6A8, 0x3562, 0x2A7A, 0xB9FE, 0xBB8D, 0xB93B, 0x3B76, 0x36C5, 0x362B, 0xB9E5, 0x3AC9, 0xB984, 0xB544, 0xB0C9, 0x38E6, 0x3ACF, 0xA893, 0x2F6D, 0x1DB8, 0x2D29, 0x340B, 0x3891, 0x348D];
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let vs = |base: u32, fmt: u32| [base, 0, 0x100, ident | fmt << 12];
    let code = prog(&[
        ("BUFFER_LOAD_FORMAT_D16_X", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 1), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)], None),
        ("BUFFER_LOAD_FORMAT_D16_X", "ENC_MUBUF", &[("VDATA", 11), ("VADDR", 1), ("SRSRC", 4), ("SOFFSET", 128), ("OFFEN", 1)], None),
    ]);
    let mut mem = vec![0u32; 512];
    for l in 0..64 {
        let put = |mem: &mut Vec<u32>, base: usize, v: u16| {
            let (w, sh) = ((base + 2 * l) / 4, 16 * (l % 2));
            mem[w] |= (v as u32) << sh;
        };
        put(&mut mem, 0x100, UNORM[l]);
        put(&mut mem, 0x200, SNORM[l]);
    }
    let mut st = KernelState::default();
    st.sgpr[12..16].copy_from_slice(&vs(0x100, 7)); // 16_UNORM
    st.sgpr[16..20].copy_from_slice(&vs(0x200, 8)); // 16_SNORM
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = 2 * l as u32;
    }
    let r = runner::run_code(&code, &st, &mem).unwrap();
    let mut bad = Vec::new();
    for l in 0..64 {
        let (u, s) = ((r.vgpr[l][10] & 0xFFFF) as u16, (r.vgpr[l][11] & 0xFFFF) as u16);
        if u != UNORM_F16[l] {
            bad.push(format!("16_UNORM {:#06x}: {u:#06x}, want {:#06x}", UNORM[l], UNORM_F16[l]));
        }
        if s != SNORM_F16[l] {
            bad.push(format!("16_SNORM {:#06x}: {s:#06x}, want {:#06x}", SNORM[l], SNORM_F16[l]));
        }
    }
    assert!(bad.is_empty(), "{} of 128 differ:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn gpu_pknorm_i16_f32_nan_and_fmt_encode_snorm_ufloat() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let vs = |base: u32, fmt: u32| [base, 0, 0x100, ident | fmt << 12];
    // Formats: 43 = 11_11_10_FLOAT (X:10b, Y:11b, Z:11b), 36 = 10_11_11_FLOAT (X:11b, Y:11b, Z:10b), 24 = 16_16_SNORM
    let p = prog(&[
        ("V_CVT_PKNORM_I16_F32", "ENC_VOP3", &[("VDST", 10), ("SRC0", V + 0), ("SRC1", V + 0)], None), // (NaN, NaN)
        ("V_CVT_PKNORM_I16_F32", "ENC_VOP3", &[("VDST", 11), ("SRC0", V + 0), ("SRC1", V + 1)], None), // (NaN, 1.0)
        ("V_CVT_PKNORM_I16_F32", "ENC_VOP3", &[("VDST", 12), ("SRC0", V + 2), ("SRC1", V + 0)], None), // (-1.0, NaN)
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 20), ("SRSRC", 4), ("SOFFSET", 128)], None), // 11_11_10_FLOAT (-1, -inf, 1)
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 24), ("SRSRC", 5), ("SOFFSET", 128)], None), // 11_11_10_FLOAT (NaN, +inf, -0.5)
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 20), ("SRSRC", 6), ("SOFFSET", 128)], None), // 10_11_11_FLOAT (-1, -inf, 1)
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 28), ("SRSRC", 7), ("SOFFSET", 128)], None),  // 16_16_SNORM (NaN, -1.0)
    ]);
    let mut st = KernelState::default();
    st.sgpr[16..20].copy_from_slice(&vs(0x200, 43));
    st.sgpr[20..24].copy_from_slice(&vs(0x204, 43));
    st.sgpr[24..28].copy_from_slice(&vs(0x208, 36));
    st.sgpr[28..32].copy_from_slice(&vs(0x20C, 24));
    for r in st.vgpr.iter_mut() {
        r[0] = f32::NAN.to_bits();
        r[1] = 1.0f32.to_bits();
        r[2] = (-1.0f32).to_bits();
        // (-1.0, -Inf, 1.0)
        r[20] = (-1.0f32).to_bits();
        r[21] = f32::NEG_INFINITY.to_bits();
        r[22] = 1.0f32.to_bits();
        // (NaN, +Inf, -0.5)
        r[24] = f32::NAN.to_bits();
        r[25] = f32::INFINITY.to_bits();
        r[26] = (-0.5f32).to_bits();
        // (NaN, -1.0)
        r[28] = f32::NAN.to_bits();
        r[29] = (-1.0f32).to_bits();
    }
    let mem = vec![0u32; 0x100];
    let r = runner::run_code(&p, &st, &mem).unwrap();
    assert_eq!(r.vgpr[0][10], 0x0000_0000, "v_cvt_pknorm_i16_f32(NaN, NaN)");
    assert_eq!(r.vgpr[0][11], 0x7FFF_0000, "v_cvt_pknorm_i16_f32(NaN, 1.0)");
    assert_eq!(r.vgpr[0][12], 0x0000_8001, "v_cvt_pknorm_i16_f32(-1.0, NaN)");
    // 11_11_10_FLOAT (-1, -inf, 1): X(10b)=0, Y(11b)=0, Z(11b)=0x3C0 -> 0x3C0 << 21 = 0x7800_0000
    assert_eq!(r.mem[0x200 / 4], 0x3C0 << 21, "11_11_10_FLOAT (-1, -inf, 1)");
    // 11_11_10_FLOAT (NaN, +inf, -0.5): X(10b)=0x3F0 (NaN), Y(11b)=0x7C0 (+inf), Z(11b)=0
    assert_eq!(r.mem[0x204 / 4], 0x3F0 | (0x7C0 << 10), "11_11_10_FLOAT (NaN, +inf, -0.5)");
    // 10_11_11_FLOAT (-1, -inf, 1): X(11b)=0, Y(11b)=0, Z(10b)=0x1E0 -> 0x1E0 << 22 = 0x7800_0000
    assert_eq!(r.mem[0x208 / 4], 0x1E0 << 22, "10_11_11_FLOAT (-1, -inf, 1)");
    // 16_16_SNORM (NaN, -1.0): lo=0, hi=-32767 (0x8001)
    assert_eq!(r.mem[0x20C / 4], 0x8001_0000, "16_16_SNORM (NaN, -1.0)");
}

#[test]
fn gpu_fmt_encode_int_sat_and_f16_rtz() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let vs = |base: u32, fmt: u32| [base, 0, 0x100, ident | fmt << 12];
    let p = prog(&[
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 0), ("SRSRC", 4), ("SOFFSET", 128)], None),  // 16_16_UINT
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 2), ("SRSRC", 5), ("SOFFSET", 128)], None),  // 16_16_SINT
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 4), ("SRSRC", 6), ("SOFFSET", 128)], None),  // 16_16_FLOAT
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 6), ("SRSRC", 7), ("SOFFSET", 128)], None), // 11_11_10_FLOAT
    ]);
    let mut st = KernelState::default();
    st.sgpr[16..20].copy_from_slice(&vs(0x200, 27));
    st.sgpr[20..24].copy_from_slice(&vs(0x204, 28));
    st.sgpr[24..28].copy_from_slice(&vs(0x208, 29));
    st.sgpr[28..32].copy_from_slice(&vs(0x20C, 43));
    for r in st.vgpr.iter_mut() {
        r[0] = 70_000u32;
        r[1] = 65_535u32;
        r[2] = 40_000i32 as u32;
        r[3] = (-40_000i32) as u32;
        r[4] = 65520.0f32.to_bits();
        r[5] = (-65520.0f32).to_bits();
        r[6] = 65520.0f32.to_bits();
        r[7] = f32::INFINITY.to_bits();
        r[8] = 65520.0f32.to_bits();
    }
    let mem = vec![0u32; 0x100];
    let r = runner::run_code(&p, &st, &mem).unwrap();
    assert_eq!(r.mem[0x200 / 4], 0xFFFF_FFFF, "16_16_UINT saturates 70000 -> 65535");
    assert_eq!(r.mem[0x204 / 4], 0x8000_7FFF, "16_16_SINT saturates (40000, -40000)");
    assert_eq!(r.mem[0x208 / 4], 0xFBFF_7BFF, "16_16_FLOAT saturates finite overflow to max finite");
    assert_eq!(r.mem[0x20C / 4], 0x3DF | (0x7C0 << 10) | (0x7BF << 21), "11_11_10_FLOAT saturates finite overflow and keeps +inf");
}

/// Direct DXIL and HLSL parity for `fmt_encode`: UINT/SINT saturation (`w < 32`), `w == 32`
/// passthrough, and RTZ binary16 / 11_11_10_FLOAT rounding (`UCL-BT-026`, #1488, #1269).
#[test]
fn gpu_fmt_encode_direct_dxil_int_sat_and_f16_rtz() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let vs = |base: u32, fmt: u32| [base, 0, 0x100, ident | fmt << 12];
    let p = prog(&[
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 0), ("SRSRC", 4), ("SOFFSET", 128)], None),    // 16_16_UINT
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 2), ("SRSRC", 5), ("SOFFSET", 128)], None),    // 16_16_SINT
        ("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 4), ("SRSRC", 6), ("SOFFSET", 128)], None),  // 8_8_8_8_UINT
        ("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 8), ("SRSRC", 7), ("SOFFSET", 128)], None),  // 8_8_8_8_SINT
        ("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 12), ("SRSRC", 8), ("SOFFSET", 128)], None), // 2_10_10_10_SINT
        ("BUFFER_STORE_FORMAT_X", "ENC_MUBUF", &[("VDATA", 16), ("SRSRC", 9), ("SOFFSET", 128)], None),    // 32_UINT
        ("BUFFER_STORE_FORMAT_X", "ENC_MUBUF", &[("VDATA", 17), ("SRSRC", 10), ("SOFFSET", 128)], None),   // 32_SINT
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 18), ("SRSRC", 11), ("SOFFSET", 128)], None),  // 16_16_FLOAT overflow
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 20), ("SRSRC", 12), ("SOFFSET", 128)], None),  // 16_16_FLOAT normal RTZ
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 22), ("SRSRC", 13), ("SOFFSET", 128)], None),  // 16_16_FLOAT ±inf
        ("BUFFER_STORE_FORMAT_XY", "ENC_MUBUF", &[("VDATA", 24), ("SRSRC", 14), ("SOFFSET", 128)], None),  // 16_16_FLOAT subnormal RTZ / -0
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 26), ("SRSRC", 15), ("SOFFSET", 128)], None), // 11_11_10_FLOAT overflow + inf
        ("BUFFER_STORE_FORMAT_XYZ", "ENC_MUBUF", &[("VDATA", 29), ("SRSRC", 16), ("SOFFSET", 128)], None), // 11_11_10_FLOAT NaN / neg / RTZ
    ]);
    let mut st = KernelState::default();
    let fmts = [
        (4, 0x200, 27), (5, 0x204, 28), (6, 0x208, 60), (7, 0x20C, 61), (8, 0x210, 55),
        (9, 0x214, 20), (10, 0x218, 21), (11, 0x21C, 29), (12, 0x220, 29), (13, 0x224, 29),
        (14, 0x228, 29), (15, 0x22C, 43), (16, 0x230, 43),
    ];
    for (sr, base, fmt) in fmts {
        st.sgpr[sr * 4..sr * 4 + 4].copy_from_slice(&vs(base, fmt));
    }
    for r in st.vgpr.iter_mut() {
        r[0] = 70_000u32;
        r[1] = u32::MAX;
        r[2] = 40_000i32 as u32;
        r[3] = (-40_000i32) as u32;
        r[4] = 300u32;
        r[5] = 255u32;
        r[6] = 0u32;
        r[7] = u32::MAX;
        r[8] = 200i32 as u32;
        r[9] = (-200i32) as u32;
        r[10] = 127i32 as u32;
        r[11] = (-128i32) as u32;
        r[12] = 600i32 as u32;
        r[13] = (-600i32) as u32;
        r[14] = 0u32;
        r[15] = (-3i32) as u32;
        r[16] = 0xDEAD_BEEFu32;
        r[17] = i32::MIN as u32;
        r[18] = 65520.0f32.to_bits();
        r[19] = (-65520.0f32).to_bits();
        r[20] = 0x3F80_1800; // 1.0 + 0.75 * 2^-10: RNE -> 0x3C01, RTZ -> 0x3C00
        r[21] = 0xBF80_1800; // -(1.0 + 0.75 * 2^-10): RNE -> 0xBC01, RTZ -> 0xBC00
        r[22] = f32::INFINITY.to_bits();
        r[23] = f32::NEG_INFINITY.to_bits();
        r[24] = 0x3340_0000; // 0.75 * 2^-24: RNE -> 0x0001, RTZ -> 0x0000
        r[25] = (-0.0f32).to_bits();
        r[26] = 65520.0f32.to_bits();
        r[27] = f32::INFINITY.to_bits();
        r[28] = 65520.0f32.to_bits();
        r[29] = f32::NAN.to_bits();
        r[30] = (-1.0f32).to_bits();
        r[31] = 0x3F81_F800; // 1.0 + 15.75 * 2^-10: RNE -> 0x3C10 (>>4 = 0x3C1), RTZ -> 0x3C0F (>>4 = 0x3C0)
    }
    let mem = vec![0u32; 0x100];
    let t = translate(&p, &runner::options(Mode::Kernel)).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported);
    let hlsl_dxil = super::super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).map_err(|e| format!("{e}\n{}", t.hlsl)).unwrap();
    let direct_dxil = runner::direct_kernel_full(&p, true).unwrap().dxil;
    for (backend, dxil) in [("hlsl", hlsl_dxil), ("direct_dxil", direct_dxil)] {
        let r = runner::run_with_statics(&dxil, &st, &mem, &[], &[], &[]).unwrap_or_else(|e| panic!("{backend}: {e}"));
        assert_eq!(r.mem[0x200 / 4], 0xFFFF_FFFF, "{backend}: 16_16_UINT");
        assert_eq!(r.mem[0x204 / 4], 0x8000_7FFF, "{backend}: 16_16_SINT");
        assert_eq!(r.mem[0x208 / 4], 0xFF00_FFFF, "{backend}: 8_8_8_8_UINT");
        assert_eq!(r.mem[0x20C / 4], 0x807F_807F, "{backend}: 8_8_8_8_SINT");
        assert_eq!(r.mem[0x210 / 4], 0x1FF | (0x200 << 10) | (2 << 30), "{backend}: 2_10_10_10_SINT");
        assert_eq!(r.mem[0x214 / 4], 0xDEAD_BEEF, "{backend}: 32_UINT passthrough");
        assert_eq!(r.mem[0x218 / 4], i32::MIN as u32, "{backend}: 32_SINT passthrough");
        assert_eq!(r.mem[0x21C / 4], 0xFBFF_7BFF, "{backend}: 16_16_FLOAT finite overflow RTZ");
        assert_eq!(r.mem[0x220 / 4], 0xBC00_3C00, "{backend}: 16_16_FLOAT normal RTZ");
        assert_eq!(r.mem[0x224 / 4], 0xFC00_7C00, "{backend}: 16_16_FLOAT ±inf");
        assert_eq!(r.mem[0x228 / 4], 0x8000_0000, "{backend}: 16_16_FLOAT subnormal RTZ / -0.0");
        assert_eq!(r.mem[0x22C / 4], 0x3DF | (0x7C0 << 10) | (0x7BF << 21), "{backend}: 11_11_10_FLOAT overflow + inf");
        assert_eq!(r.mem[0x230 / 4], 0x3F0 | (0x3C0 << 21), "{backend}: 11_11_10_FLOAT NaN / neg / RTZ");
    }
}

/// The 2-bit component of a 2_10_10_10_SNORM format store is ±1 from a magnitude of 0.5 up and 0
/// below; RDNA2 does not round it to nearest even (AnyPS5#25877, a store sweep of 75 formats on
/// gfx1036: only this component differs). 12 lanes store x = 0.5, y = 0.25, z = -0.75 and their own w;
/// the f32 neighbours just below ±0.5 (0x3effffff, 0xbeffffff) store 0, which `floor(|x| + 0.5)`
/// misses: 0.49999997 + 0.5 rounds to 1.0 in f32.
#[test]
fn gpu_buffer_store_two_bit_snorm_rounds_half_away() {
    if !gpu_ready() {
        return;
    }
    let ident = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    let code = prog(&[
        ("BUFFER_STORE_FORMAT_XYZW", "ENC_MUBUF", &[("VDATA", 4), ("VADDR", 1), ("SRSRC", 3), ("SOFFSET", 128), ("OFFEN", 1)], None),
    ]);
    // (w, packed word): x, y, z are 10-bit at 0 / 10 / 20, w 2-bit at 30
    let cases: [(f32, u32); 12] = [
        (0.5, 0x6812_0100),
        (-0.5, 0xE812_0100),
        (0.49, 0x2812_0100),
        (-0.75, 0xE812_0100),
        (1.0, 0x6812_0100),
        (-1.0, 0xE812_0100),
        (0.499_999_9, 0x2812_0100),
        (0.500_000_1, 0x6812_0100),
        (f32::from_bits(0x3EFF_FFFF), 0x2812_0100),
        (f32::from_bits(0xBEFF_FFFF), 0x2812_0100),
        (f32::from_bits(0x3F00_0000), 0x6812_0100),
        (f32::from_bits(0xBF00_0000), 0xE812_0100),
    ];
    let mut st = KernelState::default();
    st.sgpr[12..16].copy_from_slice(&[0x100, 0, 0x100, ident | 51 << 12]); // 2_10_10_10_SNORM
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        r[1] = 4 * (l % cases.len()) as u32;
        r[4] = f(0.5);
        r[5] = f(0.25);
        r[6] = f(-0.75);
        r[7] = f(cases[l % cases.len()].0);
    }
    let mem = vec![0u32; 512];
    let r = runner::run_code(&code, &st, &mem).unwrap();
    for (k, &(w, want)) in cases.iter().enumerate() {
        assert_eq!(r.mem[0x100 / 4 + k], want, "w = {w}: {:#010x}, want {want:#010x}", r.mem[0x100 / 4 + k]);
    }
}

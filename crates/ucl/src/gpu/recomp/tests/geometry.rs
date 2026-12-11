use super::*;

/// Geometry mode end to end: an ES program (vertex → LDS, s_setpc to the GS) and a GS
/// program (triangle from LDS through the v0/v1 offsets, a 4-vertex strip = 2 triangles,
/// emit / cut) run as one compute shader; 25 triangles = 2 groups (21 + 4); records checked
/// vertex by vertex (strip winding included), then drawn by the mesh pass-through.
#[test]
fn gpu_geometry_mode_es_gs_strip() {
    geometry_es_gs_strip(false);
}

/// The same program with branches in the ES (forward) and in the GS (EXEC-zero skip and a
/// scalar loop): the guarded block chain must keep the phases apart in the split form – the
/// ES stops at its s_setpc, the GS phase enters at `gs_start` (a structured stretch across the
/// s_setpc ran the GS in the ES phase and left the GS phase without an entry: empty records).
#[test]
fn gpu_geometry_mode_es_gs_strip_with_branches() {
    geometry_es_gs_strip(true);
}

/// The geometry program of `gpu_geometry_mode_es_gs_strip`, optionally with branches.
fn geometry_es_gs_program(branches: bool) -> (Vec<u8>, super::super::GsInterface) {
    use super::super::GsInterface;
    let e = |n: &str, enc: &str, f: &[(&str, u64)], lit: Option<u32>| encode(n, enc, f, lit).unwrap();
    // ES: vertex (v9..v12) → LDS at lane·32, then into the GS
    let mut es = Vec::new();
    if branches {
        // if (s3 == 0) skip a s_mov (always taken or not: no effect on the result)
        es.extend(e("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 128)], None));
        es.extend(e("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None));
        es.extend(e("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)], None));
    }
    es.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", 128)], None));
    es.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", V + 20)], None));
    es.extend(e("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 21), ("SRC0", 133), ("VSRC1", 20)], None));
    es.extend(e("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 21), ("DATA0", 9), ("DATA1", 10), ("OFFSET0", 0), ("OFFSET1", 1)], None));
    es.extend(e("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 21), ("DATA0", 11), ("DATA1", 12), ("OFFSET0", 2), ("OFFSET1", 3)], None));
    es.extend(e("S_BARRIER", "ENC_SOPP", &[], None));
    es.extend(e("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)], None));
    // GS: EXEC = primitives of this wave (s3[15:8]), vertices from LDS, parallelogram strip
    let mut gs = Vec::new();
    gs.extend(e("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x80008)));
    gs.extend(e("S_BFM_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 0), ("SSRC1", 128)], None));
    let mut skip_at = None;
    if branches {
        // no primitives: straight to GS done (patched below)
        skip_at = Some(gs.len());
        gs.extend(e("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 0)], None));
        // s8 = 2; do { s8 -= 1 } while (s8 != 0)
        gs.extend(e("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 130)], None));
        gs.extend(e("S_SUB_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None));
        gs.extend(e("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 128)], None));
        gs.extend(e("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)], None));
    }
    gs.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", 128)], None));
    gs.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", V + 20)], None));
    gs.extend(e("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 30), ("SRC0", 130), ("VSRC1", 0)], None));
    gs.extend(e("V_AND_B32", "ENC_VOP2", &[("VDST", 30), ("SRC0", 255), ("VSRC1", 30)], Some(0x3FFFC)));
    gs.extend(e("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 31), ("SRC0", 144), ("VSRC1", 0)], None));
    gs.extend(e("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 31), ("SRC0", 130), ("VSRC1", 31)], None));
    gs.extend(e("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 32), ("SRC0", 130), ("VSRC1", 1)], None));
    gs.extend(e("DS_READ2_B32", "ENC_DS", &[("VDST", 40), ("ADDR", 30), ("OFFSET0", 0), ("OFFSET1", 1)], None));
    gs.extend(e("DS_READ2_B32", "ENC_DS", &[("VDST", 42), ("ADDR", 31), ("OFFSET0", 0), ("OFFSET1", 1)], None));
    gs.extend(e("DS_READ2_B32", "ENC_DS", &[("VDST", 44), ("ADDR", 32), ("OFFSET0", 0), ("OFFSET1", 1)], None));
    for (d, a, b) in [(46u64, 42u64, 44u64), (47, 43, 45)] {
        gs.extend(e("V_ADD_F32", "ENC_VOP2", &[("VDST", d), ("SRC0", V + a), ("VSRC1", b)], None));
        gs.extend(e("V_SUB_F32", "ENC_VOP2", &[("VDST", d), ("SRC0", V + d), ("VSRC1", d - 6)], None)); // − x0 / − y0
    }
    // output base: s2 + lane · (4 vertices · 32 bytes)
    gs.extend(e("V_MAD_U32_U24", "ENC_VOP3", &[("VDST", 50), ("SRC0", V + 20), ("SRC1", 255), ("SRC2", 2)], Some(128)));
    gs.extend(e("V_MOV_B32", "ENC_VOP1", &[("VDST", 51), ("SRC0", 240)], None)); // 0.5
    gs.extend(e("V_MOV_B32", "ENC_VOP1", &[("VDST", 52), ("SRC0", 242)], None)); // 1.0
    for (k, (x, y)) in [(40u64, 41u64), (42, 43), (44, 45), (46, 47)].into_iter().enumerate() {
        let o = 8 * k as u64;
        gs.extend(e("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 50), ("DATA0", x), ("DATA1", y), ("OFFSET0", o), ("OFFSET1", o + 1)], None));
        gs.extend(e("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 50), ("DATA0", 51), ("DATA1", 52), ("OFFSET0", o + 2), ("OFFSET1", o + 3)], None));
        gs.extend(e("V_MOV_B32", "ENC_VOP1", &[("VDST", 53), ("SRC0", 128 + k as u64)], None));
        gs.extend(e("DS_WRITE2_B32", "ENC_DS", &[("ADDR", 50), ("DATA0", 2), ("DATA1", 53), ("OFFSET0", o + 4), ("OFFSET1", o + 5)], None));
        gs.extend(e("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 0x22)], None)); // emit
    }
    gs.extend(e("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 0x12)], None)); // cut
    if let Some(at) = skip_at {
        let off = ((gs.len() - at - 4) / 4) as u64;
        gs[at..at + 4].copy_from_slice(&e("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", off)], None));
    }
    gs.extend(e("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 0x3)], None)); // GS done
    gs.extend(e("S_ENDPGM", "ENC_SOPP", &[], None));

    let sig = |name: &str, sv: u32, reg: u32, ty: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index: 0,
        system_value: sv,
        component_type: ty,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let g = GsInterface {
        es_inputs: vec![sig("POSITION", 0, 0, 3)],
        // two ES output registers: 32-byte ESGS items (the ES above writes at lane · 32)
        es_outputs: vec![sig("SV_Position", 1, 0, 3), sig("TEXCOORD", 0, 1, 3)],
        outputs: vec![sig("SV_Position", 1, 0, 3), sig("TEXCOORD", 0, 1, 1)],
        max_vertex_count: 4,
        gs_start: Some(es.len() as u64),
    };
    let mut code = es;
    code.extend_from_slice(&gs);
    (code, g)
}

/// Split form with branches: the ES phase ends at the s_setpc and the GS phase has its entry
/// (`if (pc == gs_start)`), also where no GPU runs the program.
#[test]
fn geometry_split_phases_with_branches_have_entry_and_exit() {
    let (code, g) = geometry_es_gs_program(true);
    let s = g.gs_start.unwrap();
    let t = translate(&code, &Options { mode: Mode::Geometry(g.clone()), wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    assert!(t.hlsl.contains(&format!("if (pc == {s}u)")), "{}", t.hlsl);
    assert!(t.hlsl.contains(&format!("pc = select(ucl_es_phase, 0xFFFFFFFFu, {s}u);")), "{}", t.hlsl);
    let n = translate(&code, &Options { mode: Mode::Geometry(g), wave64: true, split_wave64: false, ..Default::default() }).unwrap();
    assert!(n.complete() && !n.hlsl.contains("ucl_es_phase"), "{}", n.hlsl);
}

fn geometry_es_gs_strip(branches: bool) {
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    use super::super::{dxc, mesh_passthrough, IO_GS_PRIMS, IO_GS_VERTICES, MESH_HEADER};
    let (code, g) = geometry_es_gs_program(branches);
    let native = translate(&code, &Options { mode: Mode::Geometry(g.clone()), wave64: true, split_wave64: false, ..Default::default() }).unwrap();
    assert!(native.hlsl.contains("[WaveSize(64)]"));
    assert!(!native.hlsl.contains("ucl_es_phase") && !native.hlsl.contains("GroupMemoryBarrierWithGroupSync();\n    if (gi < 32u)"));
    let t = translate(&code, &Options { mode: Mode::Geometry(g.clone()), wave64: true, split_wave64: true, ..Default::default() }).unwrap();
    assert!(t.hlsl.contains("[WaveSize(32)]"));
    assert!(t.hlsl.contains("ucl_es_phase") && t.hlsl.contains("GroupMemoryBarrierWithGroupSync();\n    if (gi < 32u)"));
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let cs = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
    let rec = g.record();
    let msb = dxc::compile(&mesh_passthrough(&rec), "main", "ms_6_6", &[]).unwrap();
    let ps_src = "struct V { float4 pos : SV_Position; nointerpolation uint4 p0 : TEXCOORD0; };\nfloat4 main(V v) : SV_Target0 { return float4(1.0, (float)v.p0.y, 0.0, 1.0); }\n";
    let ps = dxc::compile(ps_src, "main", "ps_6_6", &[]).unwrap();

    // 25 triangles, vertex attributes pre-fetched at 0x1000 (one float4 per vertex)
    let total = 25usize;
    let vtx = |p: usize, i: usize| [p as f32 * 0.03 - 0.6 + i as f32 * 0.2, p as f32 * 0.02 - 0.5 + (i == 2) as u32 as f32 * 0.25, 0.5, 1.0];
    let mut mem = vec![0u32; 0x1000 / 4 + total * 3 * 4];
    for p in 0..total {
        for i in 0..3 {
            let at = 0x1000 / 4 + (p * 3 + i) * 4;
            mem[at..at + 4].copy_from_slice(&vtx(p, i).map(f32::to_bits));
        }
    }
    let mut io = vec![0u32; 128];
    io[IO_GS_PRIMS] = total as u32;
    io[IO_GS_VERTICES] = 0x1000;
    let (px, recs) = runner::mesh_draw(&cs, &msb, &ps, 2, rec.record_dwords(), &io, &mem, 32, [0.0; 4]).unwrap();
    let (rd, vd) = (rec.record_dwords(), rec.vert_dwords());
    for grp in 0..2usize {
        let r = &recs[grp * rd..(grp + 1) * rd];
        let np = if grp == 0 { 21 } else { 4 };
        assert_eq!((r[0], r[1]), (4 * np as u32, 2 * np as u32), "group {grp}: vertices / triangles");
        for lane in 0..np {
            let p = grp * 21 + lane;
            let (a, b, c) = (vtx(p, 0), vtx(p, 1), vtx(p, 2));
            let xy = [[a[0], a[1]], [b[0], b[1]], [c[0], c[1]], [b[0] + c[0] - a[0], b[1] + c[1] - a[1]]];
            for (k, want) in xy.iter().enumerate() {
                let v = MESH_HEADER + (4 * lane + k) * vd;
                let pos = [f32::from_bits(r[v]), f32::from_bits(r[v + 1]), f32::from_bits(r[v + 2]), f32::from_bits(r[v + 3])];
                assert_eq!(pos, [want[0], want[1], 0.5, 1.0], "group {grp} lane {lane} vertex {k}");
                assert_eq!((r[v + 4], r[v + 5]), (p as u32, k as u32), "group {grp} lane {lane} vertex {k}: TEXCOORD0");
            }
            let pk = |i: usize, j: usize, l: usize| (i | j << 10 | l << 20) as u32;
            let tris = MESH_HEADER + rec.max_vertices as usize * vd;
            let b0 = 4 * lane;
            assert_eq!(r[tris + 2 * lane], pk(b0, b0 + 1, b0 + 2), "group {grp} lane {lane}: strip triangle 0");
            assert_eq!(r[tris + 2 * lane + 1], pk(b0 + 2, b0 + 1, b0 + 3), "group {grp} lane {lane}: strip triangle 1 (odd: swapped)");
        }
    }
    let covered = px.iter().filter(|p| p[0] == 1.0).count();
    assert!(covered > 20, "pass-through drew the GS output: {covered} pixels");
}

/// v_mbcnt over a v_cmp mask in a geometry program (the compaction index of an ES / GS):
/// lanes 32..63 count the active lanes of 0..31 too. The split form (two wave32 halves) must
/// give the logical wave64 counts – it exchanges the halves' mask words – and so must the
/// native form where the GPU has 64-lane waves (the compute pass alone: no mesh shaders needed).
#[test]
fn gpu_geometry_wave32_prefix_count_over_a_mask() {
    if !gpu_ready() {
        return;
    }
    use super::super::{dxc, translate_geometry, GsInterface, IO_GS_PRIMS};
    let e = |n: &str, enc: &str, f: &[(&str, u64)], lit: Option<u32>| encode(n, enc, f, lit).unwrap();
    let mut es = Vec::new();
    es.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", 128)], None));
    es.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", 193), ("SRC1", V + 20)], None)); // lane
    es.extend(e("V_AND_B32", "ENC_VOP2", &[("VDST", 21), ("SRC0", 131), ("VSRC1", 20)], None));
    es.extend(e("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 21)], None)); // vcc = lane & 3 != 0
    es.extend(e("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 168), ("SRC1", V + 20)], None)); // s[10:11] = lane < 40
    // v22: below this lane in VCC, v23: in s[10:11], v24: in EXEC (= VCC; the others keep 0xFFFF)
    es.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 22), ("SRC0", 106), ("SRC1", 128)], None));
    es.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 22), ("SRC0", 107), ("SRC1", V + 22)], None));
    es.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", 10), ("SRC1", 128)], None));
    es.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 23), ("SRC0", 11), ("SRC1", V + 23)], None));
    es.extend(e("V_MOV_B32", "ENC_VOP1", &[("VDST", 24), ("SRC0", 255)], Some(0xFFFF)));
    es.extend(e("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 106)], None));
    es.extend(e("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 24), ("SRC0", 126), ("SRC1", 128)], None));
    es.extend(e("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 24), ("SRC0", 127), ("SRC1", V + 24)], None));
    es.extend(e("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 12)], None));
    // s[8:9] + lane · 4: v22 at +0, v23 at +256, v24 at +512
    es.extend(e("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 25), ("SRC0", 130), ("VSRC1", 20)], None));
    for (k, d) in [22u64, 23, 24].into_iter().enumerate() {
        es.extend(e("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 25), ("DATA", d), ("SADDR", 8), ("OFFSET", 256 * k as u64)], None));
    }
    es.extend(e("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)], None));
    let mut gs = Vec::new();
    gs.extend(e("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 0x3)], None)); // GS done, nothing emitted
    gs.extend(e("S_ENDPGM", "ENC_SOPP", &[], None));
    let sig = |name: &str, sv: u32, reg: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index: 0,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let g = GsInterface {
        es_inputs: vec![],
        es_outputs: vec![sig("SV_Position", 1, 0)],
        outputs: vec![sig("SV_Position", 1, 0)],
        max_vertex_count: 3,
        gs_start: Some(es.len() as u64),
    };
    let mut code = es;
    code.extend_from_slice(&gs);

    // what one wave64 computes
    let below = |m: u64, l: usize| (m & ((1u64 << l) - 1)).count_ones();
    let (vcc, s10) = ((0..64).filter(|l| l & 3 != 0).fold(0u64, |m, l| m | 1 << l), (1u64 << 40) - 1);
    let want: Vec<[u32; 3]> = (0..64).map(|l| [below(vcc, l), below(s10, l), if vcc >> l & 1 == 1 { below(vcc, l) } else { 0xFFFF }]).collect();
    let mut io = vec![0u32; 128];
    io[8] = 0x400;
    io[IO_GS_PRIMS] = 21;
    let run = |t: &super::super::Translation| {
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let cs = dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
        let mem = runner::dispatch(&cs, [1, 1, 1], &io, &vec![0u32; 0x400 / 4 + 3 * 64]).unwrap();
        let got: Vec<[u32; 3]> = (0..64).map(|l| [0, 1, 2].map(|k| mem[0x100 + 64 * k + l])).collect();
        let wrong: Vec<_> = (0..64).filter(|&l| got[l] != want[l]).map(|l| (l, got[l], want[l])).collect();
        assert!(wrong.is_empty(), "lanes (got [vcc, s[10:11], exec], want): {wrong:?}");
    };
    run(&translate_geometry(&code, g.clone(), true, 1).unwrap());
    // with a title's four memory windows (`pso::console_geometry`): all of them declared and
    // the program still compiles
    let windowed = translate_geometry(&code, g.clone(), true, 4).unwrap();
    assert!(windowed.hlsl.contains("RWByteAddressBuffer mem3 : register(u5)"));
    super::super::dxc::compile(&windowed.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"));
    // the native wave64 form keeps the program, and computes the reference where it can run
    let native = translate_geometry(&code, g.clone(), false, 1).unwrap();
    if runner::wave64_supported() == Ok(true) {
        run(&native);
    } else {
        runner::skip_test("no wave64");
    }
    // the direct DXIL translator's compute pass computes the same, split and native (the split
    // form with an ES phase is left to the HLSL path while the safe barrier is wanted, as
    // `pso::console_geometry` falls back)
    let direct = |split: bool| {
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
        let cs = match crate::gpu::dxil::kernel::translate_geometry(&code, o, &g) {
            Ok(k) => k.dxil,
            Err(e) if e.contains("split wave64 geometry: the ES phase exchanges at group barriers") => {
                let t = translate_geometry(&code, g.clone(), split, 1).unwrap();
                assert!(t.complete(), "{:?}", t.unsupported_why);
                dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("{e}"))
            }
            Err(e) => panic!("{}", &e[..e.len().min(2000)]),
        };
        let mem = runner::dispatch(&cs, [1, 1, 1], &io, &vec![0u32; 0x400 / 4 + 3 * 64]).unwrap();
        let got: Vec<[u32; 3]> = (0..64).map(|l| [0, 1, 2].map(|k| mem[0x100 + 64 * k + l])).collect();
        let wrong: Vec<_> = (0..64).filter(|&l| got[l] != want[l]).map(|l| (l, got[l], want[l])).collect();
        assert!(wrong.is_empty(), "direct split {split} (got [vcc, s[10:11], exec], want): {wrong:?}");
    };
    direct(true);
    if runner::wave64_supported() == Ok(true) {
        direct(false);
    }
}

/// `geometry_es_gs_program(branches)` with its ES's tail (from the final s_setpc_b64 on)
/// replaced by `tail`: (code, interface with `gs_start` after the new ES)
fn geometry_with_es_tail(branches: bool, tail: &[u8]) -> (Vec<u8>, super::super::GsInterface) {
    let (code, mut g) = geometry_es_gs_program(branches);
    let s = g.gs_start.unwrap() as usize;
    let mut es = code[..s - 4].to_vec();
    es.extend_from_slice(tail);
    g.gs_start = Some(es.len() as u64);
    es.extend_from_slice(&code[s..]);
    (es, g)
}

/// An ES with an early s_setpc_b64 on one branch: that branch goes to the GS, it does not fall
/// through into the other branch's code, in the native wave64 form too.
#[test]
fn geometry_early_setpc_ends_the_es_in_every_wave_form() {
    let e = |n: &str, enc: &str, f: &[(&str, u64)]| encode(n, enc, f, None).unwrap();
    let mut tail = Vec::new();
    // if (s3 != 0) { s8 = 1; s_setpc } s8 = 2; s_setpc
    tail.extend(e("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 128)]));
    tail.extend(e("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)]));
    tail.extend(e("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)]));
    tail.extend(e("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)]));
    tail.extend(e("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 130)]));
    tail.extend(e("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)]));
    let (code, g) = geometry_with_es_tail(false, &tail);
    let s = g.gs_start.unwrap();
    for split in [false, true] {
        let t = translate(&code, &Options { mode: Mode::Geometry(g.clone()), wave64: true, split_wave64: split, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        // each s_setpc_b64 jumps to the GS on its own, no fall-through into the second branch
        // (the split form emits the code once per phase)
        let jump = if split { format!("pc = select(ucl_es_phase, 0xFFFFFFFFu, {s}u);") } else { format!("pc = {s}u;") };
        assert_eq!(t.hlsl.matches(&jump).count(), if split { 4 } else { 2 }, "split {split}: {}", t.hlsl);
    }
}

/// Padding between the ES's s_setpc_b64 and the GS: no structured stretch starting in it runs
/// across `gs_start`, whose `if (pc == gs_start)` entry stays.
#[test]
fn geometry_padding_before_gs_start_keeps_its_entry() {
    let e = |n: &str, enc: &str, f: &[(&str, u64)]| encode(n, enc, f, None).unwrap();
    let mut tail = Vec::new();
    tail.extend(e("S_SETPC_B64", "ENC_SOP1", &[("SSRC0", 6)]));
    tail.extend(e("S_NOP", "ENC_SOPP", &[("SIMM16", 0)]));
    let (code, g) = geometry_with_es_tail(true, &tail);
    let s = g.gs_start.unwrap();
    for split in [false, true] {
        let t = translate(&code, &Options { mode: Mode::Geometry(g.clone()), wave64: true, split_wave64: split, ..Default::default() }).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        assert!(t.hlsl.contains(&format!("if (pc == {s}u)")), "split {split}: {}", t.hlsl);
    }
}

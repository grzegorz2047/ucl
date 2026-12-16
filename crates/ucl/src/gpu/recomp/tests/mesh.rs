use super::*;

#[test]
fn dxc_mesh_shader_probe() {
    use super::super::dxc;
    if dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    let src = r#"
struct V { float4 pos : SV_Position; float4 p0 : TEXCOORD0; };
struct P { bool cull : SV_CullPrimitive; };
groupshared uint ucl_nv;
[WaveSize(64)]
[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void main(uint gi : SV_GroupIndex, out vertices V verts[128], out indices uint3 tris[128], out primitives P prims[128]) {
    if (gi == 0) ucl_nv = 3;
    GroupMemoryBarrierWithGroupSync();
    uint n = ucl_nv;
    SetMeshOutputCounts(n, 1);
    if (gi < n) { verts[gi].pos = float4(gi, 0, 0, 1); verts[gi].p0 = 0; }
    if (gi < 1) { tris[gi] = uint3(0, 1, 2); prims[gi].cull = false; }
}
"#;
    for prof in ["ms_6_6", "ms_6_8"] {
        let r = dxc::compile(src, "main", prof, &[]);
        println!("{prof}: {:?}", r.as_ref().map(|b| b.len()).map_err(|e| e.lines().take(3).collect::<Vec<_>>().join(" | ")));
    }
}

/// Mesh mode end to end: an NGG program in the console's style (wave index from s3, group
/// from v5 >> 7, GS_ALLOC_REQ, exp pos0/param0/prim, two waves per group) runs as a compute
/// shader, the pass-through mesh shader rasterises its records.
#[test]
fn gpu_mesh_mode_two_passes() {
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    use super::super::{dxc, mesh_passthrough, MsInterface, MESH_HEADER};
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
    let ms = MsInterface { outputs: vec![sig("SV_Position", 1, 0), sig("TEXCOORD", 0, 1)], threads: 128, max_vertices: 128, max_primitives: 128, params: None };
    let exp = |tgt: u64, en: u64, v: [u64; 4], done: u64| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        ("EXP", "ENC_EXP", vec![("TGT", tgt), ("EN", en), ("VSRC0", v[0]), ("VSRC1", v[1]), ("VSRC2", v[2]), ("VSRC3", v[3]), ("DONE", done)], None)
    };
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        ("S_BFE_U32", "ENC_SOP2", vec![("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)), // wave index
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
        ("V_LSHL_ADD_U32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None), // thread in group
        ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 1), ("SRC0", V + 5)], None),
        ("S_LSHR_B32", "ENC_SOP2", vec![("SDST", 1), ("SSRC0", 1), ("SSRC1", 135)], None), // group = v5 >> 7
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some(1 << 12 | 3)), // 1 primitive, 3 vertices
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("S_BARRIER", "ENC_SOPP", vec![], None),
        ("V_CMPX_GT_U32", "ENC_VOPC", vec![("SRC0", 131), ("VSRC1", 0)], None), // threads 0..2
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 20), ("SRC0", 1)], None),
        ("V_ADD_F32", "ENC_VOP2", vec![("VDST", 10), ("SRC0", V + 20), ("VSRC1", 10)], None), // x += group
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", V + 20)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 15), ("SRC0", V)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 16), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 17), ("SRC0", 242)], None),
    ];
    list.push(exp(12, 0xF, [10, 11, 12, 13], 1));
    list.push(exp(32, 0xF, [14, 15, 16, 17], 0));
    list.push(("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 193)], None));
    list.push(("V_CMPX_EQ_U32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 0)], None)); // thread 0
    list.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 21), ("SRC0", 255)], Some(1 << 10 | 2 << 20)));
    list.push(exp(20, 1, [21, 0, 0, 0], 1));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);
    let opt = on_gpu(Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() });
    let t = translate(&code, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let cs = direct_or(&code, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
    let pass = mesh_passthrough(&ms);
    let msb = dxc::compile(&pass, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass}"));
    let ps_src = "struct V { float4 pos : SV_Position; float4 p0 : TEXCOORD0; };\nfloat4 main(V v) : SV_Target0 { return v.p0; }\n";
    let ps = dxc::compile(ps_src, "main", "ps_6_6", &[]).unwrap();
    // vertex table at byte 0x100, V# in s[16:19] (stride 16, 3 records)
    let mut mem = vec![0u32; 256];
    for (i, (x, y)) in [(-1.0f32, -1.0f32), (-1.0, 1.0), (0.0, -1.0)].iter().enumerate() {
        mem[0x40 + 4 * i..0x40 + 4 * i + 4].copy_from_slice(&[f(*x), f(*y), f(0.0), f(1.0)]);
    }
    let mut sg = vec![0u32; 128];
    sg[16..20].copy_from_slice(&[0x100, 16 << 16, 3, 0]);
    let (px, rec) = runner::mesh_draw(&cs, &msb, &ps, 2, ms.record_dwords(), &sg, &mem, 32, [-1.0; 4]).unwrap();
    let (rd, vd) = (ms.record_dwords(), ms.vert_dwords());
    for g in 0..2usize {
        let r = &rec[g * rd..(g + 1) * rd];
        assert_eq!((r[0], r[1]), (3, 1), "group {g}: GS_ALLOC_REQ counts");
        for v in 0..3usize {
            let b = MESH_HEADER + v * vd;
            let x = [-1.0f32, -1.0, 0.0][v] + g as f32;
            assert_eq!(f32::from_bits(r[b]), x, "group {g} vertex {v} pos.x");
            assert_eq!([f32::from_bits(r[b + 4]), f32::from_bits(r[b + 5]), f32::from_bits(r[b + 7])], [g as f32, v as f32, 1.0], "group {g} vertex {v} param0");
        }
        assert_eq!(r[MESH_HEADER + 128 * vd], 1 << 10 | 2 << 20, "group {g} primitive");
    }
    // A slice starting at group 1 must produce that group's geometry in record 0.
    let mut sliced_sg = sg.clone();
    sliced_sg[super::super::IO_MESH_GROUP_BASE] = 1;
    let ref_group = &rec[rd..2 * rd];
    let check_slice = |shader: &[u8]| {
        let (_, record) = runner::mesh_draw(shader, &msb, &ps, 1, rd, &sliced_sg, &mem, 32, [-1.0; 4]).unwrap();
        assert_eq!(&record[..2], &ref_group[..2]);
        let vertices = MESH_HEADER..MESH_HEADER + 3 * vd;
        assert_eq!(&record[vertices.clone()], &ref_group[vertices]);
        assert_eq!(record[MESH_HEADER + 128 * vd], ref_group[MESH_HEADER + 128 * vd]);
    };
    check_slice(&cs);
    // The direct backend rejects barriers across hardware waves. This fixture has no
    // cross-wave dependency in its record writes, so it can use the same shader without it.
    let direct_ops: Vec<_> = refs.iter().copied().filter(|(op, ..)| *op != "S_BARRIER").collect();
    let direct = crate::gpu::dxil::kernel::translate_mesh(
        &prog(&direct_ops),
        crate::gpu::dxil::kernel::KernelOptions {
            wave64: opt.wave64, split: opt.split_wave64 || runner::split_wave64(),
            mem_windows: opt.mem_windows, sampler_base: opt.static_sampler_base,
        },
        &ms,
    ).unwrap();
    check_slice(&direct.dxil);
    let at = |x: usize, y: usize| px[y * 32 + x];
    assert_eq!((at(3, 29)[0], at(3, 29)[3]), (0.0, 1.0), "group 0 triangle (left)");
    assert_eq!((at(19, 29)[0], at(19, 29)[3]), (1.0, 1.0), "group 1 triangle (right)");
    assert_eq!(at(29, 3), [-1.0; 4], "outside both triangles");

    // the same records through a pass-through for a pixel shader with 16 inputs: over the
    // mesh output limit (17 · 16 B · 128 vertices), so 4 mesh groups per record, each a run
    // of triangles with their own vertex copies; inputs the program does not write read 0
    let ins: Vec<crate::gpu::dxbc::SigElement> = (0..16).map(|k| crate::gpu::dxbc::SigElement { index: k, register: k + 1, ..sig("TEXCOORD", 0, 0) }).collect();
    let split = super::super::emit::passthrough_split(&ms, super::super::emit::passthrough_elements(&ms, Some(&ins)));
    assert_eq!(split, 4);
    let pass16 = super::super::emit::mesh_passthrough_for(&ms, Some(&ins));
    let msb16 = dxc::compile(&pass16, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass16}"));
    let fields: String = (0..16).map(|k| format!(" float4 t{k} : TEXCOORD{k};")).collect();
    let ps16 = dxc::compile(&format!("struct V {{ float4 pos : SV_Position;{fields} }};\nfloat4 main(V v) : SV_Target0 {{ return v.t0 + v.t15; }}\n"), "main", "ps_6_6", &[]).unwrap();
    let (px16, _) = runner::mesh_draw_split(&cs, &msb16, &ps16, 2, split, ms.record_dwords(), &sg, &mem, 32, [-1.0; 4]).unwrap();
    assert!(px16 == px, "split pass-through draws the same pixels");

    // and the records drawn by a vertex shader instead of a mesh shader
    for (ins, ps) in [(None, &ps), (Some(&ins[..]), &ps16)] {
        let h = super::super::emit::vertex_passthrough_for(&ms, ins);
        let vs = dxc::compile(&h, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{h}"));
        let pass = runner::RecordsPass::Vertices { vertices: super::super::emit::passthrough_draw_vertices(&ms) };
        let none = windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;
        let (px_vs, _) = runner::records_draw(&cs, &vs, ps, pass, none, 2, ms.record_dwords(), &sg, &mem, 32, [-1.0; 4]).unwrap();
        assert!(px_vs == px, "the vertex shader draws the same pixels");
    }
}

/// `UCL_TWO_PASS_DRAW=vertices`: the vertex shader of the second pass compiles for every kind of
/// element the mesh form has – without a PS, with 16 inputs, integer inputs, clip and cull
/// distances – and the position diagnostic still finds its line.
#[test]
fn vertex_passthrough_compiles() {
    use super::super::emit::{vertex_passthrough_for, with_positions};
    use super::super::MsInterface;
    if super::super::dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    let el = pass_element;
    let outputs = vec![
        el("SV_Position", 0, 1, 3, 0, 15),
        el("TEXCOORD", 0, 0, 3, 1, 15),
        el("ID", 0, 0, 1, 2, 1),
        el("SG", 3, 0, 2, 3, 3),
        el("SV_ClipDistance", 0, 2, 3, 4, 3),
        el("SV_CullDistance", 0, 3, 3, 5, 1),
    ];
    let many: Vec<_> = (0..16).map(|k| el("TEXCOORD", k, 0, 3, k + 1, 15)).collect();
    let ms = MsInterface { outputs: outputs.clone(), threads: 128, max_vertices: 128, max_primitives: 256, params: None };
    for ins in [None, Some(&[][..]), Some(&outputs[1..4]), Some(&many[..])] {
        let h = vertex_passthrough_for(&ms, ins);
        super::super::dxc::compile(&h, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{h}"));
        for mode in [1, 2] {
            let moved = with_positions(&h, mode);
            assert_ne!(moved, h, "mode {mode} found no position");
            super::super::dxc::compile(&moved, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{moved}"));
        }
        let empty = super::super::emit::without_mesh_output(&h);
        assert_ne!(empty, h, "UCL_TWO_PASS_EMPTY_MESH found no triangle test");
        super::super::dxc::compile(&empty, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{empty}"));
    }
    assert_eq!(super::super::emit::passthrough_draw_vertices(&ms), 768);
}

fn pass_element(name: &str, index: u32, system_value: u32, component_type: u32, register: u32, mask: u8) -> crate::gpu::dxbc::SigElement {
    crate::gpu::dxbc::SigElement { name: name.into(), index, system_value, component_type, register, mask, rw_mask: mask, stream: 0 }
}

/// Records of a two-pass draw written by hand, a grid of `PassScene::CELL` pixel cells to draw
/// triangles in.
struct PassScene {
    ms: super::super::MsInterface,
    dwords: Vec<u32>,
}

impl PassScene {
    const SIZE: u32 = 64;
    const CELL: u32 = 8;

    /// Outputs: TEXCOORD0 (colour), ID0 (uint), SV_ClipDistance0, SV_CullDistance0 and, for a
    /// record over the mesh output limit, `extra` more that nothing writes.
    fn new(records: u32, max_vertices: u32, max_primitives: u32, extra: u32) -> PassScene {
        let el = pass_element;
        let mut outputs = vec![el("SV_Position", 0, 1, 3, 0, 15), el("TEXCOORD", 0, 0, 3, 1, 15), el("ID", 0, 0, 1, 2, 15)];
        outputs.extend((0..extra).map(|k| el("EXTRA", k, 0, 3, 3 + k, 15)));
        outputs.push(el("SV_ClipDistance", 0, 2, 3, 3 + extra, 1));
        outputs.push(el("SV_CullDistance", 0, 3, 3, 4 + extra, 1));
        let ms = super::super::MsInterface { outputs, threads: 128, max_vertices, max_primitives, params: None };
        // (what a pass that wrote nothing would leave: a triangle of vertex 0, 1, 2 that is not null)
        PassScene { dwords: vec![0; ms.record_dwords() * records as usize], ms }
    }

    fn inputs(&self) -> Vec<crate::gpu::dxbc::SigElement> {
        self.ms.outputs.iter().filter(|e| e.system_value == 0).cloned().collect()
    }

    fn counts(&mut self, record: usize, vertices: u32, triangles: u32) {
        let at = record * self.ms.record_dwords();
        self.dwords[at..at + 2].copy_from_slice(&[vertices, triangles]);
    }

    fn primitive(&mut self, record: usize, k: usize, word: u32) {
        let at = record * self.ms.record_dwords() + super::super::MESH_HEADER + self.ms.max_vertices as usize * self.ms.vert_dwords() + k;
        self.dwords[at] = word;
    }

    /// Vertices `first`.. of `record`: a triangle over the top left half of `cell` (x, y),
    /// clockwise on the screen (a front face) or not; corner `c` has the ID `id + c`.
    fn triangle(&mut self, record: usize, first: usize, cell: (u32, u32), clockwise: bool, colour: f32, id: u32, clip: [f32; 3], cull: f32) {
        let (rd, vd) = (self.ms.record_dwords(), self.ms.vert_dwords());
        let n = (Self::SIZE / Self::CELL) as f32;
        let corners = if clockwise { [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)] } else { [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0)] };
        for (c, (x, y)) in corners.into_iter().enumerate() {
            let at = record * rd + super::super::MESH_HEADER + (first + c) * vd;
            let v = &mut self.dwords[at..at + vd];
            let pos = [(cell.0 as f32 + x) / n * 2.0 - 1.0, 1.0 - (cell.1 as f32 + y) / n * 2.0, 0.5, 1.0];
            for (k, p) in pos.into_iter().enumerate() {
                v[k] = f(p);
            }
            v[4] = f(colour);
            v[8] = id + c as u32;
            v[vd - 8] = f(clip[c]);
            v[vd - 4] = f(cull);
        }
    }

    /// Pixel (`dx`, `dy`) of a cell: [colour, ID].
    fn at(px: &[[f32; 4]], cell: (u32, u32), dx: u32, dy: u32) -> [f32; 2] {
        let p = px[((cell.1 * Self::CELL + dy) * Self::SIZE + cell.0 * Self::CELL + dx) as usize];
        [p[0], p[1]]
    }

    /// The scene drawn through the vertex shader, and through the mesh shader where the GPU has
    /// them (the same pixels, or this fails).
    fn draw(&self, cull: windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE, split: u32) -> Vec<[f32; 4]> {
        use super::super::{dxc, emit};
        let ins = self.inputs();
        let rd = self.ms.record_dwords();
        let records = (self.dwords.len() / rd) as u32;
        let build = |h: &str, profile: &str| dxc::compile(h, "main", profile, &[]).unwrap_or_else(|e| panic!("{e}\n{h}"));
        let cs = build(
            &format!(
                "RWByteAddressBuffer res : register(u1);\nRWByteAddressBuffer mem : register(u2);\n[numthreads(64, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)\n{{\n    for (uint i = gi; i < {rd}u; i += 64u)\n        res.Store((gid.x * {rd}u + i) * 4u, mem.Load((gid.x * {rd}u + i) * 4u));\n}}\n"
            ),
            "cs_6_6",
        );
        let extra: String = ins.iter().filter(|e| e.name == "EXTRA").map(|e| format!(" float4 e{0} : EXTRA{0};", e.index)).collect();
        let ps = build(
            &format!("struct V {{ float4 pos : SV_Position; float4 c : TEXCOORD0; nointerpolation uint4 id : ID0;{extra} }};\nfloat4 main(V v) : SV_Target0 {{ return float4(v.c.x, v.id.x, 0.0f, 1.0f); }}\n"),
            "ps_6_6",
        );
        let run = |front: &[u8], pass| runner::records_draw(&cs, front, &ps, pass, cull, records, rd, &[], &self.dwords, Self::SIZE, [-1.0; 4]).unwrap();
        let vs = build(&emit::vertex_passthrough_for(&self.ms, Some(&ins)), "vs_6_6");
        let (px, got) = run(&vs, runner::RecordsPass::Vertices { vertices: emit::passthrough_draw_vertices(&self.ms) });
        assert!(got == self.dwords, "the copy pass wrote the records");
        assert_eq!(emit::passthrough_split(&self.ms, emit::passthrough_elements(&self.ms, Some(&ins))), split);
        if runner::mesh_shaders_supported() == Ok(true) {
            let msb = build(&emit::mesh_passthrough_for(&self.ms, Some(&ins)), "ms_6_6");
            let (mesh, _) = run(&msb, runner::RecordsPass::Mesh { split });
            assert!(px == mesh, "the mesh shader draws the same pixels ({cull:?}, split {split})");
        }
        px
    }
}

#[test]
#[ignore = "requires UCL_TWO_PASS_FINITE_POS=drop and D3D12"]
fn gpu_drop_invalid_corners_keeps_the_neighbouring_primitive() {
    use windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;
    use super::super::{emit, MESH_HEADER};
    assert_eq!(emit::position_mode_from(std::env::var("UCL_TWO_PASS_FINITE_POS").ok().as_deref()), 3);
    eprintln!("clip guard: {} mesh={:?}", runner::adapter().unwrap(), runner::mesh_shaders_supported());
    for (mv, mp, extra, split) in [(64, 12, 0, 1), (128, 64, 15, 2)] {
        let mut scene = PassScene::new(1, mv, mp, extra);
        let ins = scene.inputs();
        for src in [emit::mesh_passthrough_for(&scene.ms, Some(&ins)), emit::vertex_passthrough_for(&scene.ms, Some(&ins))] {
            assert!(src.contains("uint4 rawPos = res.Load4"));
        }
        scene.counts(0, 12, 4);
        for i in 0..4u32 {
            let v = 3 * i;
            scene.triangle(0, v as usize, (i, 0), true, 1.0, 10, [1.0; 3], 1.0);
            scene.primitive(0, i as usize, v | (v + 1) << 10 | (v + 2) << 20);
        }
        let vd = scene.ms.vert_dwords();
        scene.dwords[MESH_HEADER + 3 * vd] = f(f32::NAN);
        scene.dwords[MESH_HEADER + 7 * vd + 1] = f(f32::INFINITY);
        scene.dwords[MESH_HEADER + 11 * vd..MESH_HEADER + 11 * vd + 4].fill(f(-0.0));
        let pixels = scene.draw(D3D12_CULL_MODE_NONE, split);
        assert_eq!(PassScene::at(&pixels, (0, 0), 1, 1), [1.0, 10.0]);
        for i in 1..4 {
            assert_eq!(PassScene::at(&pixels, (i, 0), 1, 1), [-1.0; 2]);
        }
    }
}

/// The vertex form of the second pass draws what the records say and nothing else: triangles in
/// record and primitive order, their winding, corner 0's integers, clip and cull distances; and
/// no null, out-of-range or left-over triangle. All of those have vertices that would show.
#[test]
fn gpu_vertex_pass_draws_hand_written_records() {
    use windows::Win32::Graphics::Direct3D12::{D3D12_CULL_MODE_BACK, D3D12_CULL_MODE_FRONT, D3D12_CULL_MODE_NONE};
    if let Err(reason) = runner::adapter() {
        println!("no GPU – skipping ({reason})");
        runner::skip_test("no GPU");
        return;
    }
    if super::super::dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    const CLEAR: [f32; 2] = [-1.0, -1.0];
    const IN: [f32; 3] = [1.0; 3];
    // (the second: 19 elements of 128 vertices are over the mesh output limit)
    for (max_vertices, max_primitives, extra, split) in [(64, 12, 0, 1), (128, 64, 15, 2)] {
        let mut s = PassScene::new(4, max_vertices, max_primitives, extra);
        let word = |v: u32| v | (v + 1) << 10 | (v + 2) << 20;
        // record 0: ten triangles; the last one's vertices are past the record's count
        s.counts(0, 27, 10);
        s.triangle(0, 0, (0, 0), true, 1.0, 10, IN, 1.0);
        s.triangle(0, 3, (1, 0), false, 2.0, 20, IN, 1.0);
        s.triangle(0, 6, (2, 0), true, 3.0, 30, IN, 1.0);
        s.triangle(0, 9, (3, 0), true, 4.0, 40, IN, 1.0);
        s.triangle(0, 12, (3, 0), true, 5.0, 50, IN, 1.0);
        s.triangle(0, 15, (4, 0), true, 6.0, 60, [-1.0, 1.0, -1.0], 1.0);
        s.triangle(0, 18, (5, 0), true, 7.0, 70, IN, -1.0);
        s.triangle(0, 21, (6, 0), true, 8.0, 80, IN, 1.0);
        s.triangle(0, 24, (7, 0), true, 9.0, 90, IN, 1.0);
        s.triangle(0, 27, (0, 1), true, 10.0, 100, IN, 1.0);
        for k in 0..10 {
            s.primitive(0, k, word(3 * k as u32));
        }
        s.primitive(0, 2, word(6) | 1 << 31); // null
        s.primitive(0, 7, word(21) | 1 << 9 | 1 << 19 | 1 << 29); // edge flags: not a part of the indices
        s.primitive(0, 8, 25 | 26 << 10 | 24 << 20); // rotated: corner 0 is vertex 25
        // record 1: no vertices, with the triangle count of something older
        s.counts(1, 0, 1);
        s.triangle(1, 0, (1, 1), true, 11.0, 110, IN, 1.0);
        s.primitive(1, 0, word(0));
        // record 2: more triangles than a record has room for; its last one is drawn, and
        // record 3's header after it is no triangle of it
        s.counts(2, 3, max_primitives + 5);
        s.triangle(2, 0, (2, 1), true, 12.0, 120, IN, 1.0);
        for k in 0..max_primitives as usize {
            s.primitive(2, k, 1 << 31);
        }
        s.primitive(2, max_primitives as usize - 1, word(0));
        // record 3: over record 0's cell (3, 0), and a triangle past its count
        s.counts(3, 6, 1);
        s.triangle(3, 0, (3, 0), true, 13.0, 130, IN, 1.0);
        s.triangle(3, 3, (3, 1), true, 14.0, 140, IN, 1.0);
        s.primitive(3, 0, word(0));
        s.primitive(3, 1, word(3));

        let px = s.draw(D3D12_CULL_MODE_NONE, split);
        let at = |cell| PassScene::at(&px, cell, 1, 1);
        assert_eq!(at((0, 0)), [1.0, 10.0], "clockwise, corner 0's ID");
        assert_eq!(at((1, 0)), [2.0, 20.0], "counter-clockwise");
        assert_eq!(at((2, 0)), CLEAR, "null triangle");
        assert_eq!(at((3, 0)), [13.0, 130.0], "the last record is on top");
        assert_eq!((at((4, 0)), PassScene::at(&px, (4, 0), 6, 0)), (CLEAR, [6.0, 60.0]), "clip distance cuts the left half");
        assert_eq!(at((5, 0)), CLEAR, "cull distance");
        assert_eq!(at((6, 0)), [8.0, 80.0], "edge flags");
        assert_eq!(at((7, 0)), [9.0, 91.0], "corner 0 of a rotated triangle");
        assert_eq!(at((0, 1)), CLEAR, "vertex past the record's count");
        assert_eq!(at((1, 1)), CLEAR, "a record without vertices");
        assert_eq!(at((2, 1)), [12.0, 120.0], "the last triangle a record has room for");
        assert_eq!(at((3, 1)), CLEAR, "triangle past the record's count");
        let drawn_in = [(0, 0), (1, 0), (3, 0), (4, 0), (6, 0), (7, 0), (2, 1)];
        for (k, p) in px.iter().enumerate() {
            let cell = (k as u32 % PassScene::SIZE / PassScene::CELL, k as u32 / PassScene::SIZE / PassScene::CELL);
            assert!(p[3] != 1.0 || drawn_in.contains(&cell), "pixel {k} of cell {cell:?}: {p:?}");
        }

        // the last record no longer over it: the later triangle of record 0 is on top
        s.counts(3, 0, 0);
        let px = s.draw(D3D12_CULL_MODE_NONE, split);
        assert_eq!(PassScene::at(&px, (3, 0), 1, 1), [5.0, 50.0], "the last triangle of a record is on top");
        for (cull, front, back) in [(D3D12_CULL_MODE_BACK, [1.0, 10.0], CLEAR), (D3D12_CULL_MODE_FRONT, CLEAR, [2.0, 20.0])] {
            let px = s.draw(cull, split);
            assert_eq!((PassScene::at(&px, (0, 0), 1, 1), PassScene::at(&px, (1, 0), 1, 1)), (front, back), "{cull:?}");
        }
    }
}

/// As many records as the largest two-pass draws have, with the most triangles a group can
/// have: each record draws in its own place, from its last vertices and its last triangle.
#[test]
fn gpu_vertex_pass_draws_every_record() {
    use windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_BACK;
    if runner::adapter().is_err() || super::super::dxc::location().is_err() {
        runner::skip_test(if runner::adapter().is_err() { "no GPU" } else { "no DXC" });
        return;
    }
    let records = 130usize;
    let mut s = PassScene::new(records as u32, 256, 256, 0);
    for r in 0..records {
        s.counts(r, 256, 256);
        for k in 0..255 {
            s.primitive(r, k, 1 << 31);
        }
        // (64 cells: the last of the records that share one is on top)
        s.triangle(r, 253, (r as u32 % 8, r as u32 / 8 % 8), true, r as f32, 1000 + r as u32, [1.0; 3], 1.0);
        s.primitive(r, 255, 253 | 254 << 10 | 255 << 20);
    }
    let px = s.draw(D3D12_CULL_MODE_BACK, 1);
    for cell in 0..64usize {
        let last = (cell..records).step_by(64).last().unwrap();
        assert_eq!(PassScene::at(&px, (cell as u32 % 8, cell as u32 / 8), 1, 1), [last as f32, 1000.0 + last as f32], "cell {cell}");
    }
}

/// A mesh program's thread past its record's vertices or primitives exports nothing. A record
/// has `max_vertices` vertex slots and `max_primitives` primitive slots, a group can have more
/// threads, and the console's hardware drops what goes past the room the program asked for.
/// In compute a store past the record lands in the next record, and past the last record of
/// the buffer it is a store to an unmapped address (the record buffer is a root UAV: nothing
/// bounds it). Here every one of 128 threads exports a position and a primitive with room for
/// 64 and 32: the record's own slots are written and nothing lands behind it (the buffer has
/// room for a second record, so the test faults no device without the bound either).
#[test]
fn gpu_mesh_mode_exports_stay_inside_the_record() {
    use super::super::{dxc, mesh_passthrough, MsInterface, MESH_HEADER};
    const MARK: u32 = 1 << 10 | 2 << 20;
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
    let ms = MsInterface { outputs: vec![sig("SV_Position", 1, 0)], threads: 128, max_vertices: 64, max_primitives: 32, params: None };
    let exp = |tgt: u64, en: u64, v: [u64; 4], done: u64| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        ("EXP", "ENC_EXP", vec![("TGT", tgt), ("EN", en), ("VSRC0", v[0]), ("VSRC1", v[1]), ("VSRC2", v[2]), ("VSRC3", v[3]), ("DONE", done)], None)
    };
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some(1 << 12 | 3)), // 1 primitive, 3 vertices
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("S_BARRIER", "ENC_SOPP", vec![], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 10), ("SRC0", 242)], None), // 1.0
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 21), ("SRC0", 255)], Some(MARK)),
    ];
    // (every thread of both waves exports: nothing masks EXEC)
    list.push(exp(12, 0xF, [10, 10, 10, 10], 1));
    list.push(exp(20, 1, [21, 0, 0, 0], 1));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);
    // the HLSL form says it in text (no GPU needed)
    let hlsl = translate(&code, &Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() }).unwrap();
    assert!(hlsl.complete(), "{:?}", hlsl.unsupported_why);
    assert!(hlsl.hlsl.contains("bool ucl_vok = ucl_slot < 64u;") && hlsl.hlsl.contains("bool ucl_pok = ucl_slot < 32u;"), "{}", hlsl.hlsl);
    // (every store into a vertex or primitive slot has its bound; the header's has none to need)
    let count = |what: &str| hlsl.hlsl.matches(what).count();
    assert_eq!((count("res.Store((ucl_vtx"), count("res.Store(ucl_prm")), (4, 1), "{}", hlsl.hlsl);
    assert_eq!((count("if (ucl_vok) res.Store((ucl_vtx"), count("if (ucl_pok) res.Store(ucl_prm")), (4, 1), "an export without its bound:\n{}", hlsl.hlsl);
    // a title's layout on a 32-lane GPU: split wave64, 16 memory windows from the descriptor
    // heap (the direct translator leaves this s_barrier of two console waves to the HLSL path)
    let split = translate(&code, &Options { mode: Mode::Mesh(ms.clone()), wave64: true, split_wave64: true, mem_windows: super::super::HEAP_WINDOWS | 16, ..Default::default() }).unwrap();
    assert!(split.complete(), "split, 16 heap windows: {:?}", split.unsupported_why);
    if std::env::var("UCL_SAFE_BARRIER").map_or(true, |v| v.trim() != "0") {
        assert!(split.hlsl.contains("ucl_s_barrier();"), "split, 16 heap windows: expected ucl_s_barrier()");
    }
    if dxc::location().is_ok() {
        dxc::compile(&split.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("split, 16 heap windows: {e}\n{}", split.hlsl));
    } else {
        runner::skip_test("no DXC");
    }
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    let opt = on_gpu(Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() });
    let t = translate(&code, &opt).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let cs = direct_or(&code, &opt, dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap());
    let pass = mesh_passthrough(&ms);
    let msb = dxc::compile(&pass, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass}"));
    let ps = dxc::compile("struct V { float4 pos : SV_Position; };\nfloat4 main(V v) : SV_Target0 { return 1; }\n", "main", "ps_6_6", &[]).unwrap();
    let (rd, vd) = (ms.record_dwords(), ms.vert_dwords());
    // one group, and a buffer of two records: what a thread past the record's slots wrote
    // would be in the second
    let (_, rec) = runner::mesh_draw(&cs, &msb, &ps, 1, 2 * rd, &vec![0u32; 128], &vec![0u32; 256], 32, [-1.0; 4]).unwrap();
    assert_eq!(rec.len(), 2 * rd);
    assert_eq!((rec[0], rec[1]), (3, 1), "GS_ALLOC_REQ counts");
    for v in [0usize, 31, 63] {
        assert_eq!(f32::from_bits(rec[MESH_HEADER + v * vd]), 1.0, "vertex {v} of the record");
    }
    for p in [0usize, 31] {
        assert_eq!(rec[MESH_HEADER + 64 * vd + p], MARK, "primitive {p} of the record");
    }
    assert_eq!(rec[rd..].iter().position(|&w| w != 0), None, "a thread past the record's slots wrote behind it");
}

#[test]
fn mesh_passthrough_strips_rdna2_edge_flag_bits() {
    use super::super::{mesh_passthrough, MsInterface};
    let sig = |name: &str, sv: u32, reg: u32, idx: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index: idx,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let ms = MsInterface {
        outputs: vec![sig("SV_Position", 1, 0, 0), sig("TEXCOORD", 0, 1, 0)],
        threads: 128,
        max_vertices: 128,
        max_primitives: 128,
        params: None,
    };
    let unsplit = mesh_passthrough(&ms);
    assert!(unsplit.contains("uint3(p & 0x1FFu, (p >> 10) & 0x1FFu, (p >> 20) & 0x1FFu)"), "{unsplit}");
    assert!(!unsplit.contains("0x3FFu"), "{unsplit}");

    let ins: Vec<_> = (0..16).map(|k| sig("TEXCOORD", 0, k + 1, k)).collect();
    assert!(super::super::emit::passthrough_split(&ms, super::super::emit::passthrough_elements(&ms, Some(&ins))) > 1);
    let split = super::super::emit::mesh_passthrough_for(&ms, Some(&ins));
    assert!(split.contains("uint3(p & 0x1FFu, (p >> 10) & 0x1FFu, (p >> 20) & 0x1FFu)"), "{split}");
    assert!(!split.contains("0x3FFu"), "{split}");
}

/// The mesh output budget with wide vertices: DXC accounts whole chunks of 32 vertices even
/// when fewer are declared, so 78 vertices with 22 float4 rows are accounted as 96 (33792 B >
/// 32768) and the record must go out in split groups. A retail title's NGG transform programs
/// have this shape (128 vertices / 128 primitives, 21 params + SV_ClipDistance0); the previous
/// budget (32768 / stride) emitted verts[78] and DXC refused every one of them.
#[test]
fn mesh_split_accounts_vertex_chunks() {
    use super::super::emit::{mesh_passthrough, passthrough_elements, passthrough_split};
    use super::super::MsInterface;
    if super::super::dxc::location().is_err() {
        println!("no DXC – skipping");
        runner::skip_test("no DXC");
        return;
    }
    let sig = |name: &str, sv: u32, reg: u32, index: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let mut outputs = vec![sig("SV_Position", 1, 0, 0)];
    for k in 0..20u32 {
        outputs.push(sig("TEXCOORD", 0, k + 1, k));
    }
    outputs.push(sig("SV_ClipDistance", 2, 21, 0));
    let ms = MsInterface { outputs, threads: 128, max_vertices: 128, max_primitives: 128, params: None };
    let elems = passthrough_elements(&ms, None);
    assert_eq!(elems, 21);
    // 22 rows * 16 B = 352 B/vertex: 64 accounted vertices fit (96 would be 33792 B), so at
    // most 21 triangles' worth of copies per group, ceil(128/21) = 7 groups of 19
    let split = passthrough_split(&ms, elems);
    assert_eq!(split, 7, "chunks of 32: 78 verts are accounted as 96 and refused");
    let pass = mesh_passthrough(&ms);
    assert!(pass.contains("verts[57]"), "19 triangles per group:\n{pass}");
    super::super::dxc::compile(&pass, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass}"));
    // 20 rows * 16 B = 320 B/vertex: 96 accounted vertices fit (30720 B), but a whole record
    // is 128 vertices (40960 B) – 4 groups of 32 triangles, 96 vertices each
    let mut ms20 = ms.clone();
    ms20.outputs.pop();
    assert_eq!(passthrough_split(&ms20, passthrough_elements(&ms20, None)), 4);
    let pass20 = mesh_passthrough(&ms20);
    assert!(pass20.contains("verts[96]"), "96 vertices per group:\n{pass20}");
    super::super::dxc::compile(&pass20, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass20}"));
    // 8 rows * 16 B = 128 B/vertex: 128 vertices are 16384 B – the record stays whole
    let mut ms8 = ms.clone();
    ms8.outputs.truncate(8);
    assert_eq!(passthrough_split(&ms8, passthrough_elements(&ms8, None)), 1);
    let pass8 = mesh_passthrough(&ms8);
    assert!(pass8.contains("verts[128]"), "whole record:\n{pass8}");
    super::super::dxc::compile(&pass8, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass8}"));
}

/// The layout and the dispatch count are chosen separately: a record of 80 vertices with 22
/// float4 rows does not fit the mesh output budget as a whole (DXC accounts 96 vertices:
/// 33792 B > 32768 B), but its single triangle's copies fit one compact group. The pass-
/// through must then declare the compact layout while `passthrough_split` returns 1, and DXC
/// accepts it (the whole-record declaration is refused).
#[test]
fn mesh_layout_independent_of_group_count() {
    use super::super::emit::{mesh_passthrough, passthrough_elements, passthrough_split};
    use super::super::MsInterface;
    if super::super::dxc::location().is_err() {
        println!("no DXC – skipping");
        runner::skip_test("no DXC");
        return;
    }
    let sig = |name: &str, sv: u32, reg: u32, index: u32| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let mut outputs = vec![sig("SV_Position", 1, 0, 0)];
    for k in 0..20u32 {
        outputs.push(sig("TEXCOORD", 0, k + 1, k));
    }
    outputs.push(sig("SV_ClipDistance", 2, 21, 0));
    // 22 rows * 16 B = 352 B/vertex: 64 accounted vertices fit; 80 declared do not
    let ms = MsInterface { outputs, threads: 128, max_vertices: 80, max_primitives: 1, params: None };
    let elems = passthrough_elements(&ms, None);
    assert_eq!(elems, 21);
    // one triangle: its 3 copies fit one compact group, so the dispatch count is 1
    assert_eq!(passthrough_split(&ms, elems), 1, "one triangle fits one compact group");
    let pass = mesh_passthrough(&ms);
    assert!(pass.contains("verts[3]"), "the compact layout is chosen, not verts[80]:\n{pass}");
    super::super::dxc::compile(&pass, "main", "ms_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{pass}"));
    // the whole-record form is what DXC refuses at this width: the same record declared whole
    // (verts[80], accounted as 96: 33792 B) does not validate
    let whole = pass.replace("verts[3]", "verts[80]");
    assert!(whole.contains("verts[80]"), "the whole-record declaration for the refusal check:\n{whole}");
    assert!(super::super::dxc::compile(&whole, "main", "ms_6_6", &[]).is_err(), "DXC refuses 96 accounted vertices of 352 B");
}

/// DXC optimisation levels on a saved HLSL file (`UCL_TIME_HLSL=path`, profile in `UCL_TIME_PROFILE`).
#[test]
#[ignore]
fn dxc_time_levels() {
    use super::super::dxc;
    let Ok(path) = std::env::var("UCL_TIME_HLSL") else { return };
    let src = std::fs::read_to_string(path).unwrap();
    let prof = std::env::var("UCL_TIME_PROFILE").unwrap_or("cs_6_6".into());
    for args in [vec!["-O0"], vec!["-O1"], vec!["-O2"], vec!["-O3"]] {
        let t0 = std::time::Instant::now();
        let r = dxc::compile(&src, "main", &prof, &args);
        println!("{args:?}: {:.1} s, {:?}", t0.elapsed().as_secs_f64(), r.map(|b| b.len()).map_err(|e| e.chars().take(200).collect::<String>()));
    }
}

/// Minimal RGB8 PNG writer (zlib via miniz_oxide).
fn write_png(path: &std::path::Path, w: u32, h: u32, rgb: &[u8]) {
    fn crc(data: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    let chunk = |out: &mut Vec<u8>, ty: &[u8], d: &[u8]| {
        out.extend_from_slice(&(d.len() as u32).to_be_bytes());
        let mut td = ty.to_vec();
        td.extend_from_slice(d);
        out.extend_from_slice(&td);
        out.extend_from_slice(&crc(&td).to_be_bytes());
    };
    let mut raw = Vec::with_capacity((w * 3 + 1) as usize * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * w as usize * 3..(y + 1) * w as usize * 3]);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6));
    chunk(&mut out, b"IEND", &[]);
    std::fs::write(path, out).unwrap();
}

/// Retail pixel shaders (no textures) translated and drawn full screen on the GPU:
/// attributes = screen uv, constants from a pattern. `UCL_SAMPLE_RPF`, `UCL_GALLERY_DIR`.
#[test]
#[ignore]
fn retail_ps_gallery() {
    use super::super::{dxc, ranked};
    let (Ok(path), Ok(dir)) = (std::env::var("UCL_SAMPLE_RPF"), std::env::var("UCL_GALLERY_DIR")) else { return };
    if !gpu_ready() {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let data = std::fs::read(&path).unwrap();
    // descriptor table at 0x100: every V# points at the constants at 0x4000
    let mut mem = vec![0u32; 0x3000];
    for i in 0..256 {
        mem[0x40 + 4 * i..0x40 + 4 * i + 4].copy_from_slice(&[0x4000, 0, 0x8000, 0x27FAC]);
    }
    for i in 0..0x2000 {
        mem[0x1000 + i] = f(0.5 + 0.45 * ((i as f32) * 0.37).sin());
    }
    let mut io = vec![0u32; 128];
    for k in (0..106).step_by(2) {
        io[k] = 0x100;
    }
    let size = 160u32;
    let t0 = std::time::Instant::now();
    let (mut tried, mut kept) = (0, Vec::new());
    for rec in crate::gpu::pack::scan(&data, 0x40) {
        if kept.len() >= 24 || t0.elapsed().as_secs() > 150 {
            break;
        }
        if !rec.name.starts_with("PS_") {
            continue;
        }
        let Some(blob) = crate::gpu::pack::inflate(&data, &rec) else { continue };
        let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
        let Some(fs) = sh.fssm.first() else { continue };
        let Some(p) = fs.programs.first() else { continue };
        let Some(mode) = super::super::interface(&blob, &sh, fs) else { continue };
        let Mode::Pixel(ps) = mode.clone() else { continue };
        if !ps.outputs.iter().any(|e| e.system_value == 64 && e.index == 0) {
            continue;
        }
        let code = &fs.data[p.offset..p.offset + p.len];
        let Ok(t) = translate(code, &Options { mode, wave64: super::super::detect_wave64(code), ..Default::default() }) else { continue };
        if !t.complete() || t.hlsl.contains("ResourceDescriptorHeap") || t.hlsl.len() > 150_000 {
            continue;
        }
        tried += 1;
        let mut vs = String::from("struct O {\n    float4 pos : SV_Position;\n");
        let ins = ranked(&ps.inputs, false);
        for (k, e) in ins.iter().enumerate() {
            let ty = match e.component_type {
                1 => "uint",
                2 => "int",
                _ => "float",
            };
            vs.push_str(&format!("    {ty}4 a{k} : {};\n", e.semantic()));
        }
        vs.push_str("};\nO main(uint id : SV_VertexID) {\n    O o;\n    float2 uv = float2((id << 1) & 2, id & 2);\n");
        vs.push_str("    o.pos = float4(uv * float2(2, -2) + float2(-1, 1), 0.5, 1);\n");
        for (k, e) in ins.iter().enumerate() {
            let v = match e.component_type {
                1 => "uint4(uv * 255.0, 0, 1)",
                2 => "int4(uv * 255.0, 0, 1)",
                _ => "float4(uv, 1.0 - uv.x, 1.0)",
            };
            vs.push_str(&format!("    o.a{k} = {v};\n"));
        }
        vs.push_str("    return o;\n}\n");
        let (Ok(vsb), Ok(psb)) = (dxc::compile(&vs, "main", "vs_6_6", &[]), dxc::compile(&t.hlsl, "main", "ps_6_6", &[])) else { continue };
        let px = match runner::draw(&vsb, &psb, &[], &[0.0f32; 3], 4, &io, &mem, size, [0.0, 0.0, 0.0, 1.0]) {
            Ok(px) => px,
            Err(e) => {
                println!("{}: {e}", rec.name);
                break; // device trouble: stop
            }
        };
        let rgb: Vec<f32> = px.iter().flat_map(|c| [c[0], c[1], c[2]]).map(|x| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 }).collect();
        let mean = rgb.iter().sum::<f32>() / rgb.len() as f32;
        let var = rgb.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / rgb.len() as f32;
        if var < 0.002 {
            continue; // flat colour: not worth a picture
        }
        let bytes: Vec<u8> = rgb.iter().map(|x| (x.powf(1.0 / 2.2) * 255.0).round() as u8).collect();
        let file = format!("{:02}_{}.png", kept.len(), rec.name.split('_').take(4).collect::<Vec<_>>().join("_"));
        write_png(&dir.join(&file), size, size, &bytes);
        println!("{file}: {} instructions, variance {var:.3}", t.instructions);
        kept.push(format!("{file}\t{}\t{}", rec.name, t.instructions));
    }
    std::fs::write(dir.join("index.txt"), kept.join("\n")).unwrap();
    println!("tried {tried}, saved {} in {:.0} s", kept.len(), t0.elapsed().as_secs_f64());
}

#[test]
fn gpu_image_sample_offset() {
    if !gpu_ready() {
        return;
    }
    use runner::{TestSampler, TestTexture, TexDim};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let mut code = encode("IMAGE_SAMPLE_LZ_O", "ENC_MIMG", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x3), ("DIM", 1)], None).unwrap();
    code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    let mut st = KernelState::default();
    st.sgpr[16..24].copy_from_slice(&tsharp(0, 77, 9));
    for (l, r) in st.vgpr.iter_mut().enumerate() {
        let (x, y) = ((l % 4) as f32, (l / 4 % 4) as f32);
        r[0] = 1 | 0x3F << 8; // offset (+1, -1)
        r[1] = f((x + 0.5) / 4.0);
        r[2] = f((y + 0.5) / 4.0);
    }
    let mut t0 = Vec::new();
    for y in 0..4 {
        for x in 0..4 {
            for v in [x as f32, y as f32, 0.0, 1.0] {
                t0.extend_from_slice(&f32::to_le_bytes(v));
            }
        }
    }
    let tex = vec![TestTexture { dim: TexDim::D2, format: DXGI_FORMAT_R32G32B32A32_FLOAT, width: 4, height: 4, depth: 1, texel_bytes: 16, data: t0, uav: false }];
    let samp = vec![TestSampler { filter: D3D12_FILTER_MIN_MAG_MIP_POINT, address: D3D12_TEXTURE_ADDRESS_MODE_CLAMP, comparison: None }];
    let r = runner::run_code_with(&code, &st, &[], &tex, &samp).unwrap();
    for l in 0..64 {
        let (x, y) = ((l % 4) as f32, (l / 4 % 4) as f32);
        let got = [f32::from_bits(r.vgpr[l][10]), f32::from_bits(r.vgpr[l][11])];
        assert_eq!(got, [(x + 1.0).min(3.0), (y - 1.0).max(0.0)], "lane {l} sample_lz_o");
    }
}

/// Multi-wave `Mode::Mesh` `GS_ALLOC_REQ` (`s_sendmsg 9`) must write `(nv, np)` once per
/// threadgroup from thread `slot == 0` rather than once per wave from `lane_id == 0`.
/// With `threads = 128` (4 Wave32 waves or 2 Wave64 waves), wave 0 computes `M0 = (1 << 12) | 3`
/// while waves `1..` compute `M0 = 0` and execute a runtime-controlled scalar delay loop before
/// `s_sendmsg 9`; both HLSL and Direct-DXIL must preserve `(rec[0], rec[1]) == (3, 1)` across
/// every group.
#[test]
fn gpu_mesh_gs_alloc_req_multi_wave_only_writes_from_slot_zero() {
    use super::super::{dxc, emit, MsInterface};
    use crate::gpu::dxil::kernel::{translate_mesh, KernelOptions};
    use windows::Win32::Graphics::Direct3D12::D3D12_CULL_MODE_NONE;

    let ms = MsInterface {
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)],
        threads: 128,
        max_vertices: 128,
        max_primitives: 128,
        params: None,
    };

    let mut head = Vec::new();
    // s0 = wave index = (s3 >> 24) & 0xF (0 in wave 0, 1..3 in waves 1..3 for 128-thread Wave32)
    head.extend(ins("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)));
    // s1 = (1 << 12) | 3 (nv = 3, np = 1)
    head.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 255)], Some((1 << 12) | 3)));
    // s9 = 0 (delay accumulator; stays 0 on wave 0)
    head.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 128)], None));
    // scc = (s0 == 0); s2 = scc ? s1 : 0 (S_CSELECT_B32 preserves scc)
    head.extend(ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None));
    head.extend(ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 1), ("SSRC1", 128)], None));

    // Runtime-controlled delay loop for waves 1.. using s10 (= 64) and s11 (= 0) from `io` so
    // neither DXC nor Direct-DXIL can eliminate the delay loop.
    let mut delay = Vec::new();
    delay.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 10)], None));
    let loop_start = delay.len();
    delay.extend(ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 8)], None));
    delay.extend(ins("S_SUB_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None));
    delay.extend(ins("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 128)], None));
    let back_dwords = -(((delay.len() - loop_start + 4) / 4) as i64);
    delay.extend(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_dwords as u16 as u64)], None));
    delay.extend(ins("S_AND_B32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 11)], None));

    let mut code = head;
    let skip_dwords = (delay.len() / 4) as u64;
    code.extend(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", skip_dwords)], None));
    code.extend(&delay);
    code.extend(ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 2), ("SSRC1", 9)], None));
    code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 2)], None));
    // Mask lane 0 out of EXEC before scalar `s_sendmsg`: on RDNA2, scalar `GS_ALLOC_REQ` still
    // executes even when wave 0's lane 0 is inactive in EXEC, so the header write must stay
    // outside EXEC predication and still write (3, 1).
    code.extend(ins("S_AND_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 12), ("SSRC0", 255)], Some(0xFFFF_FFFE)));
    code.extend(ins("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None));
    code.extend(ins("S_ENDPGM", "ENC_SOPP", &[], None));

    // Verify HLSL text unconditionally (no GPU required) for both Wave32 and Wave64.
    for wave64 in [false, true] {
        let tr = translate(&code, &Options { mode: Mode::Mesh(ms.clone()), wave64, ..Default::default() }).unwrap();
        assert!(tr.complete(), "wave64={wave64}: {:?}", tr.unsupported_why);
        assert!(
            tr.hlsl.contains("if (ucl_slot == 0u) { res.Store2(ucl_rec * 4u, uint2("),
            "wave64={wave64}: expected slot-0 Store2 GS_ALLOC_REQ:\n{}",
            tr.hlsl
        );
        assert!(
            !tr.hlsl.contains("if (lane_id == 0u)"),
            "wave64={wave64}: GS_ALLOC_REQ must not guard on per-wave lane_id == 0u:\n{}",
            tr.hlsl
        );
    }

    if !gpu_ready() {
        return;
    }

    let vs_hlsl = emit::vertex_passthrough_for(&ms, None);
    let vs = dxc::compile(&vs_hlsl, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{vs_hlsl}"));
    let ps = dxc::compile(
        "struct V { float4 pos : SV_Position; };\nfloat4 main(V v) : SV_Target0 { return 1; }\n",
        "main",
        "ps_6_6",
        &[],
    )
    .unwrap();
    let pass = runner::RecordsPass::Vertices { vertices: emit::passthrough_draw_vertices(&ms) };
    let rd = ms.record_dwords();
    let groups = 16u32;
    let mut sg = vec![0u32; 128];
    sg[10] = 64;
    sg[11] = 0;
    let mem = vec![0u32; 64];

    let check_backend = |label: &str, cs: &[u8]| {
        let (_, rec) = runner::records_draw(cs, &vs, &ps, pass, D3D12_CULL_MODE_NONE, groups, rd, &sg, &mem, 32, [-1.0; 4])
            .unwrap_or_else(|e| panic!("{label}: records_draw failed: {e}"));
        for g in 0..groups as usize {
            let r = &rec[g * rd..(g + 1) * rd];
            assert_eq!((r[0], r[1]), (3, 1), "{label} group {g}: GS_ALLOC_REQ counts clobbered");
        }
    };

    if runner::wave32_supported() == Ok(true) {
        let opt32 = Options { mode: Mode::Mesh(ms.clone()), wave64: false, ..Default::default() };
        let tr32 = translate(&code, &opt32).unwrap();
        let hlsl32 = dxc::compile(&tr32.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("wave32 HLSL: {e}\n{}", tr32.hlsl));
        check_backend("HLSL wave32", &hlsl32);

        let direct32 = translate_mesh(
            &code,
            KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
            &ms,
        )
        .unwrap();
        check_backend("Direct-DXIL wave32", &direct32.dxil);
    }

    let opt64 = on_gpu(Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() });
    let tr64 = translate(&code, &opt64).unwrap();
    let hlsl64 = dxc::compile(&tr64.hlsl, "main", "cs_6_6", &[]).unwrap_or_else(|e| panic!("wave64 HLSL: {e}\n{}", tr64.hlsl));
    check_backend("HLSL wave64", &hlsl64);

    let direct64 = translate_mesh(
        &code,
        KernelOptions {
            wave64: true,
            split: opt64.split_wave64 || runner::split_wave64(),
            mem_windows: 1,
            sampler_base: 0,
        },
        &ms,
    )
    .unwrap();
    check_backend("Direct-DXIL wave64", &direct64.dxil);
}

#[test]
fn console_direct_mesh_compiles_caches_and_fails_closed() {
    use super::super::pso::{console_direct_mesh, DirectMeshOutcome};
    use crate::gpu::dxil::{coverage::DirectMeshRejectReason, lower_direct_mesh::DirectMeshCaps, validate};
    use crate::gpu::xbox::tests::{container, dxil_part, fssm};

    const V: u64 = 256;
    let base_ops: &[(&str, &str, &[(&str, u64)], Option<u32>)] = &[
        ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
        ("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 0), ("SRC1", 133), ("SRC2", V + 5)], None), // v0 = (s0<<5) | v5
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 255), ("VSRC1", 5)], Some(0x7F)), // tid = v5 & 127
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
        ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 255), ("VSRC1", 0)], Some(f32::to_bits(0.5))),
        ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 16)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 14), ("VSRC2", 14), ("VSRC3", 14)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 255)], Some((1 << 10) | (2 << 20))),
        ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 15), ("DONE", 1)], None),
    ];
    let build_ms_container = |ops: &[(&str, &str, &[(&str, u64)], Option<u32>)], wave32: bool| {
        let mut code = Vec::new();
        for &(n, e, flds, lit) in ops {
            code.extend(encode(n, e, flds, lit).unwrap());
        }
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let mut fssm_bytes = fssm(&code, &[(7, 13)]);
        if wave32 {
            // Set FSSM wave32 flag bit (`0x0040_0000` at +0xD4).
            let mut flags = u32::from_le_bytes(fssm_bytes[0xD4..0xD8].try_into().unwrap());
            flags |= 0x0040_0000;
            fssm_bytes[0xD4..0xD8].copy_from_slice(&flags.to_le_bytes());
        }
        // OSG1 with SV_Position (reg 0) + TEXCOORD0 (reg 1)
        let mut names = b"SV_Position\0TEXCOORD\0".to_vec();
        let sv_off = 2usize * 32 + 8;
        let tex_off = sv_off + b"SV_Position\0".len();
        while (sv_off + names.len()) % 4 != 0 {
            names.push(0);
        }
        let mut osg1 = Vec::new();
        osg1.extend_from_slice(&2u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        for (name_off, sv, reg) in [(sv_off, 1u32, 0u32), (tex_off, 0u32, 1u32)] {
            osg1.extend_from_slice(&0u32.to_le_bytes()); // stream
            osg1.extend_from_slice(&(name_off as u32).to_le_bytes());
            osg1.extend_from_slice(&0u32.to_le_bytes()); // index
            osg1.extend_from_slice(&sv.to_le_bytes());
            osg1.extend_from_slice(&3u32.to_le_bytes()); // f32
            osg1.extend_from_slice(&reg.to_le_bytes());
            osg1.extend_from_slice(&[0x0Fu8, 0x0F, 0, 0]);
            osg1.extend_from_slice(&0u32.to_le_bytes()); // min precision
        }
        osg1.extend_from_slice(&names);
        // PSV0 header for ms_6_6 (numthreads = [64, 1, 1], max_vertices = 64, max_primitives = 64)
        let mut r = vec![0u8; 48];
        r[12..14].copy_from_slice(&64u16.to_le_bytes());
        r[14..16].copy_from_slice(&64u16.to_le_bytes());
        r[24] = 13; // Mesh
        r[27] = 2; // Triangle topology
        r[36..40].copy_from_slice(&64u32.to_le_bytes());
        r[40..44].copy_from_slice(&1u32.to_le_bytes());
        r[44..48].copy_from_slice(&1u32.to_le_bytes());
        let mut psv0 = 48u32.to_le_bytes().to_vec();
        psv0.extend_from_slice(&r);
        psv0.extend_from_slice(&0u32.to_le_bytes());
        container(&[
            (b"SFI0", &[0; 8]),
            (b"OSG1", &osg1),
            (b"PSV0", &psv0),
            (b"DXIL", &dxil_part(13, &[fssm_bytes])),
        ])
    };

    let caps = DirectMeshCaps { wave32_only: true, graphics_wave32: true };
    let blob_ok = build_ms_container(base_ops, true);
    let compiled = match console_direct_mesh(&blob_ok, None, caps, 1) {
        DirectMeshOutcome::Compiled(c) => c,
        DirectMeshOutcome::Ineligible(r) => panic!("unexpected ineligible: {r:?}"),
        DirectMeshOutcome::Failed(e) => panic!("unexpected failure: {e}"),
    };
    validate::validate(&compiled.dxil).expect("console_direct_mesh DXIL must validate");
    match console_direct_mesh(&blob_ok, None, caps, 1) {
        DirectMeshOutcome::Compiled(c2) => assert_eq!(c2.dxil, compiled.dxil),
        _ => panic!("cached console_direct_mesh hit must return compiled DXIL"),
    }

    let rdna_mixed = DirectMeshCaps { wave32_only: false, graphics_wave32: true };
    let mut split_ops = base_ops.to_vec();
    split_ops.push(("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 193), ("SRC1", 256)], None));
    let blob_w64_split = build_ms_container(&split_ops, false);
    match console_direct_mesh(&blob_w64_split, None, caps, 1) {
        DirectMeshOutcome::Compiled(c_split) => {
            validate::validate(&c_split.dxil).expect("wave64-split console_direct_mesh DXIL must validate");
            assert_ne!(c_split.dxil, compiled.dxil, "split wave64 DXIL must differ from wave32 DXIL");
        }
        DirectMeshOutcome::Ineligible(r) => panic!("wave64-split must qualify on wave32_only, got {r:?}"),
        DirectMeshOutcome::Failed(e) => panic!("wave64-split failed: {e}"),
    }
    assert!(matches!(
        console_direct_mesh(&blob_w64_split, None, rdna_mixed, 1),
        DirectMeshOutcome::Ineligible(DirectMeshRejectReason::WaveSizeAmbiguous)
    ));

    let mut lds_ops = base_ops.to_vec();
    lds_ops.push(("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)], None));
    let blob_lds = build_ms_container(&lds_ops, true);
    assert!(matches!(
        console_direct_mesh(&blob_lds, None, caps, 1),
        DirectMeshOutcome::Ineligible(DirectMeshRejectReason::LdsStage)
    ));

    // Cache key salting: Phase 2 DirectMesh keys must be disjoint from raw two-pass keys,
    // salt `exec_wave64`/`split_wave64`/PS inputs/caps/split flags, and leave `console_mesh`
    // (`UCL_DIRECT_MESH=0` off-path) byte-identical.
    let ps_sig = vec![crate::gpu::dxbc::SigElement {
        name: "TEXCOORD".into(),
        index: 0,
        system_value: 0,
        component_type: 3,
        register: 1,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    }];
    let k_base = super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, false, false);
    let k_split = super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, true);
    let k_w64 = super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, false);
    let k_ps = super::super::pso::direct_mesh_key_blob(&blob_w64_split, Some(&ps_sig), caps, true, true);
    let k_caps = super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, rdna_mixed, true, true);
    assert!(k_base.starts_with(b"UCLDM3\0\0"));
    assert_ne!(k_base, blob_w64_split);
    assert_ne!(k_base, k_split);
    assert_ne!(k_w64, k_split);
    assert_ne!(k_split, k_ps);
    assert_ne!(k_split, k_caps);
    let k_gw_off = {
        let _g = super::super::emit::set_x64_global_waitcnt_order_for_test(false);
        super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, true)
    };
    let k_gw_on = {
        let _g = super::super::emit::set_x64_global_waitcnt_order_for_test(true);
        super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, true)
    };
    assert_ne!(k_gw_off, k_gw_on, "UCL_X64_GLOBAL_WAITCNT_ORDER must salt DirectMesh cache key");
    let k_ld_off = {
        let _g = super::super::emit::set_x64_lds_mask_demand_for_test(false);
        super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, true)
    };
    let k_ld_on = {
        let _g = super::super::emit::set_x64_lds_mask_demand_for_test(true);
        super::super::pso::direct_mesh_key_blob(&blob_w64_split, None, caps, true, true)
    };
    assert_ne!(k_ld_off, k_ld_on, "UCL_X64_LDS_MASK_DEMAND must salt DirectMesh cache key");

    // Two-pass off-path (`console_mesh_cs_in`) remains completely unaffected and byte-identical.
    let tp_before = super::super::pso::console_mesh_cs_in(&blob_w64_split, true, 1).expect("two-pass cs before");
    let _dm = console_direct_mesh(&blob_w64_split, None, caps, 1);
    let tp_after = super::super::pso::console_mesh_cs_in(&blob_w64_split, true, 1).expect("two-pass cs after");
    assert_eq!(tp_before.dxil, tp_after.dxil, "DirectMesh cache must never collide with two-pass mesh CS");
}

/// Live GPU equivalence between 2-pass mesh execution (`mesh_draw`) and Direct 1-Pass `ms_6_6`
/// (`direct_mesh_draw_split_sgprs`) for both hazard-free Wave64->Wave32 and Wave32-native NGG
/// mesh shaders, also proving PS (`io[0..34]`) and MS (`io[40..74]`) user data never collide.
#[test]
fn gpu_direct_mesh_matches_two_pass_pixels_and_isolates_ms_ps_io() {
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    use super::super::{dxc, mesh_passthrough, MsInterface, PsInterface};
    use crate::gpu::dxil::kernel::{translate_direct_mesh_rodata, translate_entry_rodata, Entry, KernelOptions};
    const V: u64 = 256;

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
    let ms = MsInterface {
        outputs: vec![sig("SV_Position", 1, 0), sig("TEXCOORD", 0, 1)],
        threads: 64,
        max_vertices: 64,
        max_primitives: 64,
        params: None,
    };
    let exp = |tgt: u64, en: u64, v: [u64; 4], done: u64| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        ("EXP", "ENC_EXP", vec![("TGT", tgt), ("EN", en), ("VSRC0", v[0]), ("VSRC1", v[1]), ("VSRC2", v[2]), ("VSRC3", v[3]), ("DONE", done)], None)
    };
    // Hazard-free multi-group NGG shader (two triangles: group 0 on left, group 1 on right).
    // Reads vertex positions via V# in MS user SGPR `s[16..19]` and exports `param0 = (group, vtx, 0, 1)`.
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        ("V_AND_B32", "ENC_VOP2", vec![("VDST", 0), ("SRC0", 255), ("VSRC1", 5)], Some(0x3F)), // tid
        ("V_LSHRREV_B32", "ENC_VOP2", vec![("VDST", 1), ("SRC0", 134), ("VSRC1", 5)], None), // group = v5 >> 6
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)), // 1 prim, 3 verts
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("V_CMPX_GT_U32", "ENC_VOPC", vec![("SRC0", 131), ("VSRC1", 0)], None), // tids 0..2
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 20), ("SRC0", V + 1)], None),
        ("V_ADD_F32", "ENC_VOP2", vec![("VDST", 10), ("SRC0", V + 20), ("VSRC1", 10)], None), // pos.x += group
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", V + 20)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 15), ("SRC0", V)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 16), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 17), ("SRC0", 242)], None),
    ];
    list.push(exp(12, 0xF, [10, 11, 12, 13], 1));
    list.push(exp(32, 0xF, [14, 15, 16, 17], 0));
    list.push(("V_CMP_EQ_U32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 0)], None));
    list.push(("S_MOV_B32", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 106)], None));
    list.push(("S_MOV_B32", "ENC_SOP1", vec![("SDST", 127), ("SSRC0", 128)], None));
    list.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 21), ("SRC0", 255)], Some((1 << 10) | (2 << 20))));
    list.push(exp(20, 1, [21, 0, 0, 0], 1));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> =
        list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);

    let ps_src = "struct V { float4 pos : SV_Position; float4 p0 : TEXCOORD0; };\nfloat4 main(V v) : SV_Target0 { return v.p0; }\n";
    let ps_hlsl = dxc::compile(ps_src, "main", "ps_6_6", &[]).unwrap();

    // Also compile a console-style PS reading user SGPRs `s4..s5` (io[4..6]) to test MS/PS dual `io` banks!
    let ps_iface = PsInterface {
        inputs: vec![sig("SV_Position", 1, 0), sig("TEXCOORD", 0, 1)],
        outputs: vec![sig("SV_Target", 64, 0)],
        input_ena: 0x2,
        attrs: None,
    };
    let ps_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 4)], None), // color.r = PS user s4
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 5)], None), // color.g = PS user s5
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None),
    ]);
    let direct_ps = translate_entry_rodata(
        &ps_code,
        KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
        Entry::Pixel(ps_iface),
        &[],
    )
    .unwrap();

    let mut mem = vec![0u32; 256];
    for (i, (x, y)) in [(-1.0f32, -1.0f32), (-1.0, 1.0), (0.0, -1.0)].iter().enumerate() {
        mem[0x40 + 4 * i..0x40 + 4 * i + 4].copy_from_slice(&[f(*x), f(*y), f(0.0), f(1.0)]);
    }
    let mut ms_sg = vec![0u32; 34];
    ms_sg[16..20].copy_from_slice(&[0x100, 16 << 16, 3, 0]);
    // Conflicting garbage in MS `s4..s5` so PS MUST read from `io[4..6]` rather than `io[44..46]`.
    ms_sg[4] = f(0.125);
    ms_sg[5] = f(0.125);
    let mut ps_sg = vec![0u32; 34];
    // Conflicting garbage in PS `s16..s19` so MS MUST read V# from `io[40+16..40+20]`.
    ps_sg[16..20].copy_from_slice(&[0xDEAD_BEEF; 4]);
    ps_sg[4] = f(0.25);
    ps_sg[5] = f(0.75);

    // 2-pass reference using `ms_sg`.
    let opt2 = on_gpu(Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() });
    let t2 = translate(&code, &opt2).unwrap();
    let cs2 = dxc::compile(&t2.hlsl, "main", "cs_6_6", &[]).unwrap();
    let ms_pass = dxc::compile(&mesh_passthrough(&ms), "main", "ms_6_6", &[]).unwrap();
    let (px_two_pass, _) = runner::mesh_draw(&cs2, &ms_pass, &ps_hlsl, 2, ms.record_dwords(), &ms_sg, &mem, 32, [-1.0; 4]).unwrap();

    let exec_w64 = runner::wave64_supported() == Ok(true) && runner::wave32_supported() != Ok(true);
    for guest_wave64 in [false, true] {
        let dm = translate_direct_mesh_rodata(
            &code,
            KernelOptions { wave64: exec_w64, split: false, mem_windows: 1, sampler_base: 0 },
            &ms,
            None,
            guest_wave64,
            &[],
        )
        .unwrap();
        let px_direct = runner::direct_mesh_draw_split_sgprs(&dm.dxil, &ps_hlsl, 2, &ms_sg, &ps_sg, &mem, 32, [-1.0; 4]).unwrap();
        assert_eq!(px_direct, px_two_pass, "direct mesh (guest_w64={guest_wave64}) must match two-pass pixels");

        for grid in [[1, 2, 1], [1, 1, 2]] {
            let px_3d = runner::direct_mesh_draw_grid(&dm.dxil, &ps_hlsl, grid, true, &ms_sg, &ps_sg, &mem, 32, [-1.0; 4]).unwrap();
            assert_eq!(px_3d, px_two_pass, "direct mesh 3D grid {grid:?} (guest_w64={guest_wave64}) must not alias v5 across Y/Z");
        }

        let px_dual_io = runner::direct_mesh_draw_split_sgprs(&dm.dxil, &direct_ps.dxil, 2, &ms_sg, &ps_sg, &mem, 32, [-1.0; 4]).unwrap();
        assert_eq!(px_dual_io[29 * 32 + 3], [0.25, 0.75, 0.0, 1.0], "left triangle must receive PS s4..s5");
        assert_eq!(px_dual_io[29 * 32 + 19], [0.25, 0.75, 0.0, 1.0], "right triangle must receive MS V# and PS s4..s5");
        assert_eq!(px_dual_io[3 * 32 + 29], [-1.0; 4], "background outside triangles");
    }
}

/// Live GPU bit-exact equivalence between 2-pass mesh execution and Direct 1-Pass `ms_6_6`
/// Phase 2 (`wave64-split` with `Partner::Spin` + `safe_bar` + `DmPlanSpec` packing):
/// - 128 threads (`2 × wave64 = 4 × wave32`) with `S_BFE_U32` wave ID, `V_MBCNT_LO/HI`,
///   `V_READFIRSTLANE_B32`, cross-half `V_READLANE_B32` (lane 37 & lane 5), `S_AND_SAVEEXEC_B64`,
///   `S_WQM_B64`, `S_BCNT1_I32_B64`, `DS_SWIZZLE_B32`, cross-half `DS_BPERMUTE_B32`, `S_BARRIER`,
///   divergent EXEC around `M0`/`S_SENDMSG(9)`/`EXP`, shared-register + partial-mask + `PackedF16`
///   `DmPlanSpec` attributes, null/OOB prim culling, 3D dispatch grids, and `HEAP_WINDOWS`.
#[test]
fn gpu_direct_mesh_wave64_split_128t_matches_two_pass_across_cross_lane_ops_and_3d_grids() {
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    if runner::wave32_supported() != Ok(true) {
        runner::skip_test("no wave32");
        return;
    }
    use super::super::{dxc, emit, MsInterface, OutputParam};
    use crate::gpu::dxil::kernel::{translate_direct_mesh_rodata, KernelOptions};
    const V: u64 = 256;

    let sig = |name: &str, index: u32, sv: u32, reg: u32, mask: u8| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask,
        rw_mask: mask,
        stream: 0,
    };
    // Shared register 1 (TEXCOORD0 .xy + TEXCOORD1 .zw), partial register 2 (NORMAL0 .xyz),
    // and unconsumed register 3 (COLOR0 .xyzw) to verify DmPlanSpec per-component packing.
    let ms = MsInterface {
        outputs: vec![
            sig("SV_Position", 0, 1, 0, 0xF),
            sig("TEXCOORD", 0, 0, 1, 0x3),
            sig("TEXCOORD", 1, 0, 1, 0xC),
            sig("NORMAL", 0, 0, 2, 0x7),
            sig("COLOR", 0, 0, 3, 0xF),
        ],
        threads: 128,
        max_vertices: 128,
        max_primitives: 128,
        params: Some(vec![
            OutputParam::raw32(1),
            OutputParam::raw32(2),
            OutputParam::raw32(3),
        ]),
    };
    let ps_inputs = vec![
        sig("SV_Position", 0, 1, 0, 0xF),
        sig("TEXCOORD", 0, 0, 1, 0x3),
        sig("TEXCOORD", 1, 0, 1, 0xC),
        sig("NORMAL", 0, 0, 2, 0x7),
    ];
    let exp = |tgt: u64, en: u64, v: [u64; 4], done: u64| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        ("EXP", "ENC_EXP", vec![("TGT", tgt), ("EN", en), ("VSRC0", v[0]), ("VSRC1", v[1]), ("VSRC2", v[2]), ("VSRC3", v[3]), ("DONE", done)], None)
    };
    // 128-thread NGG shader (2 guest wave64s = 4 hardware wave32s):
    // - Wave 0 lower half (slot 0..2): triangle 0 at bottom-left, prim 0
    // - Wave 0 upper half (slot 32..34): triangle 1 at top-left, prim 32
    // - Wave 1 lower half (slot 64..66): triangle 2 at bottom-right, prim 64
    // - Wave 0 slot 1 exports explicit null prim (bit 31); slot 2 exports OOB index (70..72) -> both culled.
    // - Each triangle's color encodes cross-half V_READLANE(lane 37 & lane 5), DS_BPERMUTE(lane^32),
    //   DS_SWIZZLE(xor 1), S_BCNT1_I32_B64, S_WQM_B64, and V_READFIRSTLANE(v5 >> 7 = gid).
    let mut list: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
        // s0 = wave index (0 or 1), v0 = tid (0..127) via 64-bit V_MBCNT_LO/HI
        ("S_BFE_U32", "ENC_SOP2", vec![("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
        ("V_LSHL_ADD_U32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None),
        // s1 = group_id = v_readfirstlane(v5) >> 7
        ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 1), ("SRC0", V + 5)], None),
        ("S_LSHR_B32", "ENC_SOP2", vec![("SDST", 1), ("SSRC0", 1), ("SSRC1", 135)], None),
        // Cross-half V_READLANE_B32: s20 = v0[lane 37] (37 in wave0, 101 in wave1), s21 = v0[lane 5] (5 or 69)
        ("V_READLANE_B32", "ENC_VOP3", vec![("VDST", 20), ("SRC0", V), ("SRC1", 165)], None),
        ("V_READLANE_B32", "ENC_VOP3", vec![("VDST", 21), ("SRC0", V), ("SRC1", 133)], None),
        // Intra-half DS_SWIZZLE_B32 (xor 1): v2 = tid ^ 1
        ("DS_SWIZZLE_B32", "ENC_DS", vec![("VDST", 2), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 0x04)], None),
        // Cross-half DS_BPERMUTE_B32: v3 = v0[lane ^ 32] (lane 0 gets 32/96, lane 32 gets 0/64)
        ("V_XOR_B32", "ENC_VOP2", vec![("VDST", 3), ("SRC0", 160), ("VSRC1", 0)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", vec![("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),
        ("DS_BPERMUTE_B32", "ENC_DS", vec![("VDST", 3), ("ADDR", 3), ("DATA0", 0)], None),
        // 64-bit mask ops + divergent EXEC around M0 / S_SENDMSG(9):
        // mask EXEC to lanes >= 32 (so slot 0 has EXEC=0 while S_SENDMSG(9) still runs on slot 0!),
        // test S_WQM_B64 + S_BCNT1_I32_B64 (= 32 active lanes in upper half), then restore EXEC.
        ("V_AND_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 255), ("VSRC1", 0)], Some(63)), // lane in wave64
        ("V_CMP_GE_U32", "ENC_VOPC", vec![("SRC0", 160), ("VSRC1", 4)], None), // 32 >= lane -> false for 33..63
        ("V_CMP_LE_U32", "ENC_VOPC", vec![("SRC0", 160), ("VSRC1", 4)], None), // 32 <= lane -> upper half (lanes 32..63)
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", vec![("SDST", 22), ("SSRC0", 106)], None),
        ("S_WQM_B64", "ENC_SOP1", vec![("SDST", 24), ("SSRC0", 126)], None),
        ("S_BCNT1_I32_B64", "ENC_SOP1", vec![("SDST", 26), ("SSRC0", 24)], None), // = 32
        // M0 = (65 prims << 12) | 67 verts executed while slot 0's EXEC bit is 0!
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some((65 << 12) | 67)),
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 22)], None), // restore full EXEC
        ("S_BARRIER", "ENC_SOPP", vec![], None),
        // Load vertex positions from V# in s[16..19] indexed by v0 (slots 0..66)
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        // Shift x by +0.5 * group_id so multiple groups draw distinct non-overlapping triangles
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", 1)], None),
        ("V_MUL_F32", "ENC_VOP2", vec![("VDST", 15), ("SRC0", 255), ("VSRC1", 14)], Some(f32::to_bits(0.5))),
        ("V_ADD_F32", "ENC_VOP2", vec![("VDST", 10), ("SRC0", V + 15), ("VSRC1", 10)], None),
        // param0 (reg 1, shared TEXCOORD0 .xy + TEXCOORD1 .zw):
        //   .x = float(s20) [readlane 37], .y = float(s21) [readlane 5],
        //   .z = float(v3) [bpermute lane^32], .w = float(s26) [bcnt1_b64 = 32]
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 20), ("SRC0", 20)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 21), ("SRC0", 21)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 22), ("SRC0", V + 3)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 23), ("SRC0", 26)], None),
        // param1 (reg 2, NORMAL0 .xyz): .x = float(v2) [swizzle], .y = float(s1) [gid], .z = float(s0) [wave]
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 24), ("SRC0", V + 2)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 25), ("SRC0", 1)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 26), ("SRC0", 0)], None),
        // Export vertices under masked EXEC (only v0 < 67)
        ("V_CMP_GT_U32", "ENC_VOPC", vec![("SRC0", 255), ("VSRC1", 0)], Some(67)),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", vec![("SDST", 28), ("SSRC0", 106)], None),
    ];
    list.push(exp(12, 0xF, [10, 11, 12, 13], 1));
    list.push(exp(32, 0xF, [20, 21, 22, 23], 0));
    list.push(exp(33, 0x7, [24, 25, 26, 26], 0));
    list.push(exp(34, 0xF, [20, 21, 22, 23], 0)); // unconsumed COLOR0
    list.push(("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 28)], None));
    // Export primitives from slot 0 (tri 0..2 with edge flags), slot 1 (null prim), slot 2 (OOB prim),
    // slot 32 (tri 32..34 in upper half of wave 0), slot 64 (tri 64..66 in lower half of wave 1).
    // Read prim word from mem[0x200 + slot] via V# in s[20..23]? Use s[8..11] (stride 4, 128 records)!
    list.push(("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None));
    list.push(("V_CMP_NE_U32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 30)], None));
    list.push(("S_AND_SAVEEXEC_B64", "ENC_SOP1", vec![("SDST", 28), ("SSRC0", 106)], None));
    list.push(exp(20, 1, [30, 0, 0, 0], 1));
    let refs: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> =
        list.iter().map(|(a, b, c, d)| (*a, *b, c.as_slice(), *d)).collect();
    let code = prog(&refs);

    let ps_src = r#"
struct V {
    float4 pos : SV_Position;
    float4 t0 : TEXCOORD0;
    float4 t1 : TEXCOORD1;
    float4 n0 : NORMAL0;
};
float4 main(V v) : SV_Target0 {
    return float4(v.t0.x + v.t0.y * 0.01, v.t1.z + v.t1.w * 0.01, v.n0.x + v.n0.y * 100.0, v.n0.z + 1.0);
}
"#;
    let ps_dxil = dxc::compile(ps_src, "main", "ps_6_6", &[]).unwrap();

    // Flat memory:
    // - 0x100..: 128 vertex positions (16 B each = 2048 B = 512 dwords at dword 0x40..0x240)
    // - 0xA00..: 128 primitive words (4 B each = 512 B = 128 dwords at dword 0x280..0x300)
    let mut mem = vec![0u32; 0x340];
    let put_tri = |mem: &mut [u32], vbase: usize, pts: [(f32, f32); 3]| {
        for (i, (x, y)) in pts.into_iter().enumerate() {
            let at = 0x40 + 4 * (vbase + i);
            mem[at..at + 4].copy_from_slice(&[f(x), f(y), f(0.5), f(1.0)]);
        }
    };
    // Tri 0 (wave 0 lower, verts 0..2): bottom-left cell
    put_tri(&mut mem, 0, [(-0.95, -0.95), (-0.55, -0.95), (-0.95, -0.55)]);
    // Tri 1 (wave 0 upper, verts 32..34): top-left cell
    put_tri(&mut mem, 32, [(-0.95, 0.55), (-0.55, 0.55), (-0.95, 0.95)]);
    // Tri 2 (wave 1 lower, verts 64..66): mid-left cell
    put_tri(&mut mem, 64, [(-0.95, -0.15), (-0.55, -0.15), (-0.95, 0.25)]);
    // Primitives at byte 0xA00 (dword 0x280):
    mem[0x280 + 0] = 0 | (1 << 10) | (2 << 20) | (1 << 9) | (1 << 19) | (1 << 29); // valid + edge flags
    mem[0x280 + 1] = 0x8000_0000 | (1 << 10) | (2 << 20); // null prim -> must cull
    mem[0x280 + 2] = 70 | (71 << 10) | (72 << 20); // OOB vertex >= nv(67) -> must cull
    mem[0x280 + 32] = 32 | (33 << 10) | (34 << 20); // valid wave 0 upper half
    mem[0x280 + 64] = 64 | (65 << 10) | (66 << 20); // valid wave 1 lower half

    let mut ms_sg = vec![0u32; 34];
    ms_sg[8..12].copy_from_slice(&[0xA00, 4 << 16, 128, 0]);
    ms_sg[16..20].copy_from_slice(&[0x100, 16 << 16, 128, 0]);
    let ps_sg = vec![0xDEAD_BEEFu32; 34];

    // 2-pass reference (2 groups)
    let opt2 = on_gpu(Options { mode: Mode::Mesh(ms.clone()), wave64: true, ..Default::default() });
    let t2 = translate(&code, &opt2).unwrap();
    assert!(t2.complete(), "{:?}", t2.unsupported_why);
    let cs2 = dxc::compile(&t2.hlsl, "main", "cs_6_6", &[]).unwrap();
    let ms_pass = dxc::compile(&emit::mesh_passthrough_for(&ms, Some(&ps_inputs)), "main", "ms_6_6", &[]).unwrap();
    let (px_two_pass, _) = runner::mesh_draw(&cs2, &ms_pass, &ps_dxil, 2, ms.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4]).unwrap();
    // Sanity: verify all 3 triangles (wave0-lo, wave0-hi, wave1-lo) actually drew non-background pixels!
    assert!(px_two_pass.iter().any(|&p| p != [-1.0; 4]), "reference draw must render triangles");

    // Direct 1-pass ms_6_6 with wave64-split (both root UAV windows and HEAP_WINDOWS!)
    for (mem_windows, heap_windows) in [(1u32, false), (4 | super::super::HEAP_WINDOWS, true)] {
        let dm = translate_direct_mesh_rodata(
            &code,
            KernelOptions { wave64: true, split: true, mem_windows, sampler_base: 0 },
            &ms,
            Some(&ps_inputs),
            true,
            &[],
        )
        .unwrap_or_else(|e| panic!("translate wave64-split DirectMesh (heap={heap_windows}): {e}"));
        crate::gpu::dxil::validate::validate(&dm.dxil).expect("validate wave64-split DirectMesh");
        for (grid, write_dims) in [([2, 1, 1], false), ([1, 2, 1], true), ([1, 1, 2], true)] {
            let px_dm = runner::direct_mesh_draw_grid_opts(
                &dm.dxil,
                &ps_dxil,
                grid,
                write_dims,
                heap_windows,
                &ms_sg,
                &ps_sg,
                &mem,
                64,
                [-1.0; 4],
            )
            .unwrap_or_else(|e| panic!("GPU run grid={grid:?} heap={heap_windows}: {e}"));
            assert_eq!(
                px_dm, px_two_pass,
                "DirectMesh wave64-split 128t (grid={grid:?}, heap={heap_windows}) must match 2-pass bit-for-bit"
            );
        }
    }
}

/// Live RTX 3060 bit-exact GPU equivalence covering the remaining Phase 2 execution surfaces:
/// - (A) Condensation-DAG lockstep linearization (`dm_linear.is_some()`): divergent wave-ID branch
///   around `V_READFIRSTLANE`/`V_READLANE`/`BUFFER_LOAD`, sync-free natural loop (`DagItem::Loop`)
///   with wave-dependent trip count (5 vs 2), asymmetric Wave-0 null-export `S_BARRIER` (store-free
///   elided), divergent `S_CBRANCH_EXECZ` around `V_CMP`/`S_AND_SAVEEXEC`/`EXP prim`, and an empty
///   culled meshlet (`nv=0, np=0`) alongside a live meshlet under both root UAV and `HEAP_WINDOWS`.
/// - (B) Partial-wave `Partner::Present` (`threads = 64` = 2×wave32, `threads = 96` = 3×wave32
///   where wave 1's unpaired lower half must read `0` safely without OOB TGSM access).
/// - (C) `DmPlanSpec` `ParamPacking::PackedF16` + `UnpackedF16` + `SV_ClipDistance` conversion/culling.
#[test]
fn gpu_direct_mesh_wave64_split_linearized_loops_partial_waves_and_f16_packing_match_two_pass() {
    if !gpu_ready() || !mesh_ready() {
        return;
    }
    if runner::wave32_supported() != Ok(true) {
        runner::skip_test("no wave32");
        return;
    }
    use super::super::{dxc, emit, MsInterface, OutputParam};
    use crate::gpu::dxil::kernel::{translate_direct_mesh_rodata, KernelOptions};
    use crate::gpu::dxil::lower_direct_mesh::{assess_direct_mesh_eligibility, DirectMeshCaps};
    const V: u64 = 256;

    let sig = |name: &str, index: u32, sv: u32, reg: u32, mask: u8| crate::gpu::dxbc::SigElement {
        name: name.into(),
        index,
        system_value: sv,
        component_type: 3,
        register: reg,
        mask,
        rw_mask: mask,
        stream: 0,
    };
    let enc = |ops: &[(&str, &str, Vec<(&str, u64)>, Option<u32>)]| -> Vec<u8> {
        let mut v = Vec::new();
        for (n, e, f, l) in ops {
            v.extend(crate::gpu::rdna2::encode(n, e, f, *l).unwrap_or_else(|err| panic!("{n}: {err}")));
        }
        v
    };
    let exp = |tgt: u64, en: u64, v: [u64; 4], done: u64| -> (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>) {
        ("EXP", "ENC_EXP", vec![("TGT", tgt), ("EN", en), ("VSRC0", v[0]), ("VSRC1", v[1]), ("VSRC2", v[2]), ("VSRC3", v[3]), ("DONE", done)], None)
    };
    let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };

    // ------------------------------------------------------------------ Case A: Linearized 128t
    // Two groups: group 0 draws 3 triangles (wave0-lo, wave0-hi, wave1-lo), group 1 takes the
    // asymmetric null-export S_BARRIER arm (nv=0, np=0) while still exercising divergent branches!
    let ms_a = MsInterface {
        outputs: vec![sig("SV_Position", 0, 1, 0, 0xF), sig("TEXCOORD", 0, 0, 1, 0xF)],
        threads: 128,
        max_vertices: 128,
        max_primitives: 128,
        params: None,
    };
    let ps_a_src = "struct V { float4 pos : SV_Position; float4 t0 : TEXCOORD0; };\nfloat4 main(V v) : SV_Target0 { return v.t0; }\n";
    let ps_a = dxc::compile(ps_a_src, "main", "ps_6_6", &[]).unwrap();

    // Divergent arm B2 (only Wave 1 takes B2): runs V_READFIRSTLANE + V_READLANE(lane 37) + BUFFER_LOAD
    let arm_w1 = enc(&[
        ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 20), ("SRC0", V)], None), // 64
        ("V_READLANE_B32", "ENC_VOP3", vec![("VDST", 21), ("SRC0", V), ("SRC1", 165)], None), // 101
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 22), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
    ]);
    // Sync-free natural loop (Wave 0 runs 5 iters -> s24=5; Wave 1 runs 2 iters -> s24=2)
    let loop_body = enc(&[
        ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 24), ("SSRC0", 24), ("SSRC1", 129)], None),
        ("S_SUB_U32", "ENC_SOP2", vec![("SDST", 25), ("SSRC0", 25), ("SSRC1", 129)], None),
        ("S_CMP_GT_U32", "ENC_SOPC", vec![("SSRC0", 25), ("SSRC1", 128)], None),
    ]);
    let loop_back = (-((loop_body.len() as i64 + 4) / 4)) as u16 as u64;
    // Asymmetric Wave-0 null-export arm B11 (only taken on group 1 where nv=0, np=0)
    let null_arm = enc(&[
        ("S_BARRIER", "ENC_SOPP", vec![], None),
        exp(12, 0xF, [10, 11, 12, 13], 1),
        exp(20, 1, [30, 0, 0, 0], 1),
    ]);
    // Wave-0-only sendmsg arm B10
    let mut w0_sendmsg = enc(&[
        ("S_CMP_EQ_U32", "ENC_SOPC", vec![("SSRC0", 1), ("SSRC1", 128)], None), // gid == 0
        ("S_CSELECT_B32", "ENC_SOP2", vec![("SDST", 124), ("SSRC0", 255), ("SSRC1", 128)], Some((65 << 12) | 67)),
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", vec![("SIMM16", (null_arm.len() / 4) as u64)], None),
    ]);
    w0_sendmsg.extend_from_slice(&null_arm);
    // Divergent S_CBRANCH_EXECZ prim export arm (only active lanes export prim, with V_CMP inside!)
    let prim_arm = enc(&[
        ("V_CMP_NE_U32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 30)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", vec![("SDST", 28), ("SSRC0", 106)], None),
        exp(20, 1, [30, 0, 0, 0], 1),
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 28)], None),
    ]);

    let mut code_a = enc(&[
        ("S_BFE_U32", "ENC_SOP2", vec![("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)), // wave_id
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
        ("V_LSHL_ADD_U32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None), // v0 = tid
        ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 1), ("SRC0", V + 5)], None),
        ("S_LSHR_B32", "ENC_SOP2", vec![("SDST", 1), ("SSRC0", 1), ("SSRC1", 135)], None), // s1 = gid
        // Defaults for Wave 0 (which skips arm_w1!)
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 20), ("SSRC0", 135)], None), // 7
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 21), ("SSRC0", 139)], None), // 11
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 22), ("SRC0", 128)], None),
        // Divergent branch: Wave 0 skips arm_w1; Wave 1 enters arm_w1 (triggers linearization!)
        ("S_CMP_EQ_U32", "ENC_SOPC", vec![("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", vec![("SIMM16", (arm_w1.len() / 4) as u64)], None),
    ]);
    code_a.extend_from_slice(&arm_w1);
    // Sync-free scalar loop: Wave 0 loops 5 times, Wave 1 loops 2 times
    code_a.extend(enc(&[
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 24), ("SSRC0", 128)], None),
        ("S_CMP_EQ_U32", "ENC_SOPC", vec![("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CSELECT_B32", "ENC_SOP2", vec![("SDST", 25), ("SSRC0", 133), ("SSRC1", 130)], None), // 5 vs 2
    ]));
    code_a.extend_from_slice(&loop_body);
    code_a.extend(crate::gpu::rdna2::encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", loop_back)], None).unwrap());
    // Wave-0-only sendmsg + asymmetric S_BARRIER + uniform S_BARRIER
    code_a.extend(enc(&[
        ("S_CMP_EQ_U32", "ENC_SOPC", vec![("SSRC0", 0), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC0", "ENC_SOPP", vec![("SIMM16", (w0_sendmsg.len() / 4) as u64)], None),
    ]));
    code_a.extend_from_slice(&w0_sendmsg);
    code_a.extend(enc(&[
        ("S_BARRIER", "ENC_SOPP", vec![], None),
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        // texcoord0 = (float(s20), float(s21), float(s24), float(s0) + 1.0)
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", 20)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 15), ("SRC0", 21)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 16), ("SRC0", 24)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 17), ("SRC0", 0)], None),
        ("V_ADD_F32", "ENC_VOP2", vec![("VDST", 17), ("SRC0", 242), ("VSRC1", 17)], None),
        exp(12, 0xF, [10, 11, 12, 13], 1),
        exp(32, 0xF, [14, 15, 16, 17], 0),
        // Divergent S_CBRANCH_EXECZ around prim export (on group 0, all lanes active; group 1 has EXEC=0)
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 2), ("SRC0", 1)], None), // v2 = s1 (gid)
        ("V_CMP_EQ_U32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 2)], None), // 0 == gid -> true on group 0, false on group 1
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", vec![("SDST", 26), ("SSRC0", 106)], None),
        ("S_CBRANCH_EXECZ", "ENC_SOPP", vec![("SIMM16", (prim_arm.len() / 4) as u64)], None),
    ]));
    code_a.extend_from_slice(&prim_arm);
    code_a.extend(enc(&[
        ("S_MOV_B64", "ENC_SOP1", vec![("SDST", 126), ("SSRC0", 26)], None),
        ("S_ENDPGM", "ENC_SOPP", vec![], None),
    ]));

    let mut mem = vec![0u32; 0x340];
    let put_tri = |mem: &mut [u32], vbase: usize, pts: [(f32, f32); 3]| {
        for (i, (x, y)) in pts.into_iter().enumerate() {
            let at = 0x40 + 4 * (vbase + i);
            mem[at..at + 4].copy_from_slice(&[f(x), f(y), f(0.5), f(1.0)]);
        }
    };
    put_tri(&mut mem, 0, [(-0.95, -0.95), (-0.45, -0.95), (-0.95, -0.45)]);
    put_tri(&mut mem, 32, [(-0.95, 0.45), (-0.45, 0.45), (-0.95, 0.95)]);
    put_tri(&mut mem, 64, [(0.45, -0.95), (0.95, -0.95), (0.45, -0.45)]);
    mem[0x280 + 0] = 0 | (1 << 10) | (2 << 20);
    mem[0x280 + 32] = 32 | (33 << 10) | (34 << 20);
    mem[0x280 + 64] = 64 | (65 << 10) | (66 << 20);

    let mut ms_sg = vec![0u32; 34];
    ms_sg[8..12].copy_from_slice(&[0xA00, 4 << 16, 128, 0]);
    ms_sg[16..20].copy_from_slice(&[0x100, 16 << 16, 128, 0]);
    let ps_sg = vec![0u32; 34];

    let elig_a = assess_direct_mesh_eligibility(&code_a, &ms_a, None, true, rtx3060)
        .expect("Case A linearized 128t must qualify");
    assert!(elig_a.exec_wave64 && elig_a.split_wave64);
    let t2_a = translate(&code_a, &on_gpu(Options { mode: Mode::Mesh(ms_a.clone()), wave64: true, ..Default::default() })).unwrap();
    let cs2_a = dxc::compile(&t2_a.hlsl, "main", "cs_6_6", &[]).unwrap();
    let ms_pass_a = dxc::compile(&emit::mesh_passthrough_for(&ms_a, None), "main", "ms_6_6", &[]).unwrap();
    let (px_ref_a, _) = runner::mesh_draw(&cs2_a, &ms_pass_a, &ps_a, 2, ms_a.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4]).unwrap();
    // Verify BOTH Wave 0 ([7, 11, 5, 1]) AND Wave 1 ([64, 101, 2, 2]) rendered distinct triangles!
    assert!(px_ref_a.iter().any(|&p| p == [7.0, 11.0, 5.0, 1.0]), "Wave 0 triangle must render");
    assert!(px_ref_a.iter().any(|&p| p == [64.0, 101.0, 2.0, 2.0]), "Wave 1 triangle must render");

    for (mem_windows, heap_windows) in [(1u32, false), (4 | super::super::HEAP_WINDOWS, true)] {
        let dm_a = translate_direct_mesh_rodata(
            &code_a,
            KernelOptions { wave64: true, split: true, mem_windows, sampler_base: 0 },
            &ms_a,
            None,
            true,
            &[],
        )
        .unwrap();
        crate::gpu::dxil::validate::validate(&dm_a.dxil).expect("validate Case A");
        let px_dm_a = runner::direct_mesh_draw_grid_opts(
            &dm_a.dxil, &ps_a, [2, 1, 1], false, heap_windows, &ms_sg, &ps_sg, &mem, 64, [-1.0; 4],
        )
        .unwrap();
        assert_eq!(px_dm_a, px_ref_a, "Case A linearized 128t (heap={heap_windows}) must match 2-pass bit-for-bit");
    }

    // ------------------------------------------------------------------ Case B: Partial-wave 64t & 96t
    for threads in [64u32, 96] {
        let ms_b = MsInterface { threads, ..ms_a.clone() };
        let code_b = prog(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
            ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
            ("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None),
            // Cross-half V_READLANE(lane 37): returns 37 in wave 0 (both 64t and 96t), and 0 in
            // wave 1 of 96t (unpaired upper half -> has_partner == false -> 0)!
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 20), ("SRC0", V), ("SRC1", 165)], None),
            ("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 160), ("VSRC1", 0)], None),
            ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 3), ("ADDR", 3), ("DATA0", 0)], None),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((65 << 12) | 67)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 20)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 15), ("SRC0", V + 3)], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 16), ("SRC0", 0)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 17), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 15), ("VSRC2", 16), ("VSRC3", 17)], None),
            ("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 30)], None),
            ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 30), ("DONE", 1)], None),
            ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)], None),
        ]);
        let t2_b = translate(&code_b, &on_gpu(Options { mode: Mode::Mesh(ms_b.clone()), wave64: true, ..Default::default() })).unwrap();
        let cs2_b = dxc::compile(&t2_b.hlsl, "main", "cs_6_6", &[]).unwrap();
        let ms_pass_b = dxc::compile(&emit::mesh_passthrough_for(&ms_b, None), "main", "ms_6_6", &[]).unwrap();
        let (px_ref_b, _) = runner::mesh_draw(&cs2_b, &ms_pass_b, &ps_a, 1, ms_b.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4]).unwrap();
        let dm_b = translate_direct_mesh_rodata(
            &code_b,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms_b,
            None,
            true,
            &[],
        )
        .unwrap();
        crate::gpu::dxil::validate::validate(&dm_b.dxil).expect("validate Case B");
        let px_dm_b = runner::direct_mesh_draw_grid_opts(
            &dm_b.dxil, &ps_a, [1, 1, 1], false, false, &ms_sg, &ps_sg, &mem, 64, [-1.0; 4],
        )
        .unwrap();
        assert_eq!(px_dm_b, px_ref_b, "Case B partial-wave threads={threads} must match 2-pass bit-for-bit");
    }

    // ------------------------------------------------------------------ Case C: PackedF16 + UnpackedF16 + SV_ClipDistance
    let ms_c = MsInterface {
        outputs: vec![
            sig("SV_Position", 0, 1, 0, 0xF),
            sig("TEXCOORD", 0, 0, 1, 0xF),
            sig("TEXCOORD", 1, 0, 2, 0xF),
            sig("SV_ClipDistance", 0, 2, 3, 0x1),
        ],
        threads: 64,
        max_vertices: 64,
        max_primitives: 64,
        params: Some(vec![
            OutputParam { register: 1, packing: super::super::ParamPacking::PackedF16, hi_register: None },
            OutputParam { register: 2, packing: super::super::ParamPacking::UnpackedF16, hi_register: None },
        ]),
    };
    let ps_c_src = r#"
struct V { float4 pos : SV_Position; float4 t0 : TEXCOORD0; float4 t1 : TEXCOORD1; float clip : SV_ClipDistance0; };
float4 main(V v) : SV_Target0 { return float4(v.t0.x + v.t0.y, v.t0.z + v.t0.w, v.t1.x + v.t1.y, 1.0); }
"#;
    let ps_c = dxc::compile(ps_c_src, "main", "ps_6_6", &[]).unwrap();
    // f16 bits: 1.5 = 0x3E00, 2.0 = 0x4000, 0.5 = 0x3800, 4.0 = 0x4400
    let pk_xy = 0x3E00u32 | (0x4000u32 << 16);
    let pk_zw = 0x3800u32 | (0x4400u32 << 16);
    let code_c = prog(&[
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((33 << 12) | 35)),
        ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 255)], Some(pk_xy)),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 255)], Some(pk_zw)),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 22), ("SRC0", 255)], Some(0x3E00)), // 1.5
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 23), ("SRC0", 255)], Some(0x3800)), // 0.5
        // Clip distance: +1.0 for tri 0 (32 > v0), -1.0 for tri 1 (v0 >= 32, must be clipped!)
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 160), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 25), ("SRC0", 242)], None), // +1.0
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 26), ("SRC0", 243)], None), // -1.0
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 24), ("SRC0", V + 26), ("VSRC1", 25)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x1), ("VSRC0", 24), ("VSRC1", 24), ("VSRC2", 24), ("VSRC3", 24)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0x3), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 0), ("VSRC3", 0)], None),
        ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0x3), ("VSRC0", 22), ("VSRC1", 23), ("VSRC2", 0), ("VSRC3", 0)], None),
        ("V_CMP_NE_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 30)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)], None),
        ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 30), ("DONE", 1)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)], None),
    ]);
    let t2_c = translate(&code_c, &on_gpu(Options { mode: Mode::Mesh(ms_c.clone()), wave64: true, ..Default::default() })).unwrap();
    let cs2_c = dxc::compile(&t2_c.hlsl, "main", "cs_6_6", &[]).unwrap();
    let ms_pass_c = dxc::compile(&emit::mesh_passthrough_for(&ms_c, None), "main", "ms_6_6", &[]).unwrap();
    let (px_ref_c, _) = runner::mesh_draw(&cs2_c, &ms_pass_c, &ps_c, 1, ms_c.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4]).unwrap();
    assert!(px_ref_c.iter().any(|&p| p == [3.5, 4.5, 2.0, 1.0]), "Case C packed/unpacked F16 must render [3.5, 4.5, 2.0, 1.0]");
    let dm_c = translate_direct_mesh_rodata(
        &code_c,
        KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
        &ms_c,
        None,
        true,
        &[],
    )
    .unwrap();
    crate::gpu::dxil::validate::validate(&dm_c.dxil).expect("validate Case C");
    let px_dm_c = runner::direct_mesh_draw_grid_opts(
        &dm_c.dxil, &ps_c, [1, 1, 1], false, false, &ms_sg, &ps_sg, &mem, 64, [-1.0; 4],
    )
    .unwrap();
    assert_eq!(px_dm_c, px_ref_c, "Case C PackedF16 + UnpackedF16 + SV_ClipDistance must match 2-pass bit-for-bit");

    // ------------------------------------------------------------------ Case D: 128t exec_wave64=false
    // Store-present uniform S_BARRIER cross-wave UAV visibility (BUFFER_STORE -> S_WAITCNT -> S_BARRIER
    // -> BUFFER_LOAD from another hardware wave) for both guest32 and guest64 on wave32_only adapter.
    let mut mem_d = mem.clone();
    mem_d.resize(0x440, 0);
    let mut ms_sg_d = ms_sg.clone();
    // SRSRC=5 (s[20..24]): scratch UAV buffer at byte offset 0xD00, stride 4, 128 elements.
    ms_sg_d[20..24].copy_from_slice(&[0xD00, 4 << 16, 128, 0]);
    let code_d = prog(&[
        // v5 carries `(group << 7) | tid` in 128t NGG/MS mode; extract flat thread id `v0` (0..127)
        // with NO wave64 cross-half ops so `exec_wave64=false, split_wave64=false`.
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 255), ("VSRC1", 5)], Some(0x7F)),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 145), ("VSRC1", 0)], None), // v1 = 17 + tid
        ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 5), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        // Cross-wave read: tid 0..31 (wave 0) reads slot tid^96 (written by wave 3, tid 96..127).
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 0)], Some(96)),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 3), ("VADDR", 2), ("SRSRC", 5), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
        // Allocate 1 prim, 3 verts (from wave 0) and export vertex 0..2 pos + cross-wave loaded color.
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
        ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 14), ("SRC0", V + 3)], None), // loaded cross-wave val (113..115 for v0=0..2)
        ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 15), ("SRC0", V + 2)], None), // peer tid (96..98)
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 16), ("SRC0", 242)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 17), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 15), ("VSRC2", 16), ("VSRC3", 17)], None),
        ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 30), ("DONE", 1)], None),
    ]);
    for guest_w64 in [false, true] {
        let elig_d = assess_direct_mesh_eligibility(&code_d, &ms_a, None, guest_w64, rtx3060)
            .expect("Case D 128t wave32 store+barrier DirectMesh must qualify");
        assert!(!elig_d.exec_wave64 && !elig_d.split_wave64, "Case D guest_w64={guest_w64} must execute wave32 unsplit");
        let t2_d = translate(&code_d, &on_gpu(Options { mode: Mode::Mesh(ms_a.clone()), wave64: guest_w64, ..Default::default() })).unwrap();
        let cs2_d = dxc::compile(&t2_d.hlsl, "main", "cs_6_6", &[]).unwrap();
        let ms_pass_d = dxc::compile(&emit::mesh_passthrough_for(&ms_a, None), "main", "ms_6_6", &[]).unwrap();
        let (px_ref_d, _) = runner::mesh_draw(&cs2_d, &ms_pass_d, &ps_a, 1, ms_a.record_dwords(), &ms_sg_d, &mem_d, 64, [-1.0; 4]).unwrap();
        assert!(
            px_ref_d.iter().any(|&p| p[0] >= 113.0 && p[0] <= 115.0 && p[1] >= 96.0 && p[1] <= 98.0),
            "Case D reference must observe Wave 3 cross-wave UAV stores (113..115)"
        );
        for (mem_windows, heap_windows) in [(1u32, false), (4 | super::super::HEAP_WINDOWS, true)] {
            let dm_d = translate_direct_mesh_rodata(
                &code_d,
                KernelOptions { wave64: elig_d.exec_wave64, split: elig_d.split_wave64, mem_windows, sampler_base: 0 },
                &ms_a,
                None,
                guest_w64,
                &[],
            )
            .unwrap();
            crate::gpu::dxil::validate::validate(&dm_d.dxil).expect("validate Case D");
            let ir_d = crate::gpu::dxil::validate::disassemble(&dm_d.dxil).expect("disasm Case D");
            assert!(
                ir_d.contains("dx.op.barrier(i32 80, i32 13)"),
                "Case D guest_w64={guest_w64} heap={heap_windows} must emit interior barrier mode 13:\n{ir_d}"
            );
            let px_dm_d = runner::direct_mesh_draw_grid_opts(
                &dm_d.dxil, &ps_a, [1, 1, 1], false, heap_windows, &ms_sg_d, &ps_sg, &mem_d, 64, [-1.0; 4],
            )
            .unwrap();
            assert_eq!(
                px_dm_d, px_ref_d,
                "Case D guest_w64={guest_w64} heap={heap_windows} cross-wave UAV barrier parity must match 2-pass bit-for-bit"
            );
        }
    }

    // ------------------------------------------------------------------ Case E (P1 + P5 Step 2):
    // 1. P1: Two-pass `Entry::Mesh` CS (`translate_mesh`) on Case A (linearized 128t split-wave64)
    //    uses `Partner::Present` (0 `ucl_xc` / 0 `ucl_bar`) and matches HLSL 2-pass bit-for-bit!
    // 2. P5 Step 2: 128t DirectMesh shader with a wave-divergent sync-bearing natural loop
    //    (Wave 0 iterates 1 time, Wave 1 iterates 3 times; each iteration executes a cross-half
    //    `V_READLANE_B32` accumulating into `s10`) runs lockstep via `ucl_dm_loop_any[2]` and
    //    matches 2-pass HLSL bit-for-bit on the live GPU (both root and HEAP_WINDOWS)!
    {
        let k_mesh_p1 = crate::gpu::dxil::kernel::translate_mesh(
            &code_a,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms_a,
        )
        .expect("P1 two-pass Entry::Mesh linearized Partner::Present translate");
        crate::gpu::dxil::validate::validate(&k_mesh_p1.dxil).expect("validate P1 Entry::Mesh");
        let dis_p1 = crate::gpu::dxil::validate::disassemble(&k_mesh_p1.dxil).expect("disasm P1");
        assert!(
            !dis_p1.contains("@ucl_xc") && !dis_p1.contains("@ucl_bar"),
            "P1 two-pass Entry::Mesh must use Partner::Present (0 spin counters):\n{dis_p1}"
        );
        let (px_p1, _) = runner::mesh_draw(
            &k_mesh_p1.dxil, &ms_pass_a, &ps_a, 2, ms_a.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4],
        )
        .unwrap();
        assert_eq!(px_p1, px_ref_a, "P1 two-pass Entry::Mesh Partner::Present must match HLSL bit-for-bit");
    }

    let loop_body_e = enc(&[
        // Cross-half `V_READLANE_B32(v0, 37)`: returns 37 in Wave 0, 101 in Wave 1!
        ("V_READLANE_B32", "ENC_VOP3", vec![("VDST", 11), ("SRC0", V), ("SRC1", 165)], None),
        ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 10), ("SSRC0", 10), ("SSRC1", 11)], None),
        ("S_SUB_U32", "ENC_SOP2", vec![("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)], None),
        ("S_CMP_GT_U32", "ENC_SOPC", vec![("SSRC0", 12), ("SSRC1", 128)], None),
    ]);
    let back_e = (-((loop_body_e.len() as i64 + 4) / 4)) as u16 as u64;
    let mut code_e = enc(&[
        ("S_BFE_U32", "ENC_SOP2", vec![("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
        ("V_MBCNT_LO_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
        ("V_MBCNT_HI_U32_B32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
        ("V_LSHL_ADD_U32", "ENC_VOP3", vec![("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None),
        // Wave 0 -> s12 = 1 iteration (s10 = 37); Wave 1 -> s12 = 3 iterations (s10 = 303).
        ("S_LSHL_B32", "ENC_SOP2", vec![("SDST", 12), ("SSRC0", 0), ("SSRC1", 129)], None),
        ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 12), ("SSRC0", 12), ("SSRC1", 129)], None),
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 10), ("SSRC0", 128)], None),
    ]);
    code_e.extend_from_slice(&loop_body_e);
    code_e.extend(crate::gpu::rdna2::encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_e)], None).unwrap());
    code_e.extend_from_slice(&enc(&[
        ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 255)], Some((65 << 12) | 67)),
        ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
        ("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", vec![("VDATA", 10), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("BUFFER_LOAD_DWORD", "ENC_MUBUF", vec![("VDATA", 30), ("VADDR", 0), ("SRSRC", 2), ("SOFFSET", 128), ("IDXEN", 1)], None),
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 14), ("SRC0", 10)], None), // 37.0 (Wave 0) or 303.0 (Wave 1)
        ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 15), ("SRC0", 0)], None),  // 0.0 (Wave 0) or 1.0 (Wave 1)
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 16), ("SRC0", 242)], None),
        ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 17), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", vec![("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", vec![("TGT", 32), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 15), ("VSRC2", 16), ("VSRC3", 17)], None),
        ("EXP", "ENC_EXP", vec![("TGT", 20), ("EN", 1), ("VSRC0", 30), ("DONE", 1)], None),
        ("S_ENDPGM", "ENC_SOPP", vec![], None),
    ]));
    let elig_e = assess_direct_mesh_eligibility(&code_e, &ms_a, None, true, rtx3060)
        .expect("Case E divergent sync-bearing loop DirectMesh must qualify");
    assert!(elig_e.exec_wave64 && elig_e.split_wave64);
    let t2_e = translate(&code_e, &on_gpu(Options { mode: Mode::Mesh(ms_a.clone()), wave64: true, ..Default::default() })).unwrap();
    let cs2_e = dxc::compile(&t2_e.hlsl, "main", "cs_6_6", &[]).unwrap();
    let (px_ref_e, _) = runner::mesh_draw(&cs2_e, &ms_pass_a, &ps_a, 1, ms_a.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4]).unwrap();
    assert!(px_ref_e.iter().any(|&p| p == [37.0, 0.0, 1.0, 1.0]), "Case E Wave 0 (1 iter -> 37) must render");
    assert!(px_ref_e.iter().any(|&p| p == [303.0, 1.0, 1.0, 1.0]), "Case E Wave 1 (3 iters -> 303) must render");
    for (mem_windows, heap_windows) in [(1u32, false), (4 | super::super::HEAP_WINDOWS, true)] {
        let dm_e = translate_direct_mesh_rodata(
            &code_e,
            KernelOptions { wave64: true, split: true, mem_windows, sampler_base: 0 },
            &ms_a,
            None,
            true,
            &[],
        )
        .unwrap();
        crate::gpu::dxil::validate::validate(&dm_e.dxil).expect("validate Case E");
        let dis_e = crate::gpu::dxil::validate::disassemble(&dm_e.dxil).expect("disasm Case E");
        assert!(dis_e.contains("@ucl_dm_loop_any"), "Case E must emit ucl_dm_loop_any:\n{dis_e}");
        let px_dm_e = runner::direct_mesh_draw_grid_opts(
            &dm_e.dxil, &ps_a, [1, 1, 1], false, heap_windows, &ms_sg, &ps_sg, &mem, 64, [-1.0; 4],
        )
        .unwrap();
        assert_eq!(px_dm_e, px_ref_e, "Case E divergent sync loop (heap={heap_windows}) must match 2-pass bit-for-bit");
    }
    // Also verify P1 two-pass Entry::Mesh runs Case E with Partner::Present + ucl_dm_loop_any cleanly!
    let k_mesh_e = crate::gpu::dxil::kernel::translate_mesh(
        &code_e,
        KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
        &ms_a,
    )
    .expect("P1 Entry::Mesh Case E divergent sync loop translate");
    crate::gpu::dxil::validate::validate(&k_mesh_e.dxil).expect("validate P1 Entry::Mesh Case E");
    let (px_mesh_e, _) = runner::mesh_draw(
        &k_mesh_e.dxil, &ms_pass_a, &ps_a, 1, ms_a.record_dwords(), &ms_sg, &mem, 64, [-1.0; 4],
    )
    .unwrap();
    assert_eq!(px_mesh_e, px_ref_e, "P1 Entry::Mesh Case E divergent sync loop must match HLSL bit-for-bit");
}

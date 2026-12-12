use super::*;

#[test]
fn gpu_wave32_pixel_carry_preserves_adjacent_mask_at_triangle_edges() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    // GFX1030 wave32. Expected green counts the odd lanes of WQM EXEC. Red
    // counts the same lanes through s21, after writing the neighboring s20.
    let words: &[u32] = &[
        0xbefe097e,                         // s_wqm_b32 exec_lo, exec_lo
        0x8706ff7e, 0xaaaaaaaa,             // s_and_b32 s6, exec_lo, 0xaaaaaaaa
        0xbe870f06,                         // s_bcnt1_i32_b32 s7, s6
        0xd7650002, 0x020100c1,             // v_mbcnt_lo_u32_b32 v2, -1, 0
        0x36040481,                         // v_and_b32 v2, 1, v2
        0xd70f1503, 0x020204c1,             // v_add_co_u32 v3, s21, -1, v2
        0xd70f1403, 0x02020480,             // v_add_co_u32 v3, s20, 0, v2
        0xd7640004, 0x02010015,             // v_bcnt_u32_b32 v4, s21, 0
        0x7e080d04, 0x7e0a0c07, 0x7e0c02f2, // convert v4 and s7 to float, set v6 to 1.0
        0xf800180f, 0x06060504, 0xbf810000, // exp mrt0 v4, v5, v6, v6 done vm; end
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ps = super::super::PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 15)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 15)], input_ena: 0x300, attrs: None };
    let t = translate(&code, &Options { wave64: false, mode: Mode::Pixel(ps), ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let ps = super::super::dxc::compile(&t.hlsl, "main", "ps_6_6", &[]).unwrap();
    let vs = super::super::dxc::compile("float4 main(float2 p:POSITION):SV_Position { return float4(p,0.5,1); }",
        "main", "vs_6_6", &[]).unwrap();
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    let triangles = [-1.,-1., 1.,-1., -1.,1., 1.,-1., 1.,1., -1.,1.];
    let pixels = runner::draw(&vs, &ps, &layout, &triangles, 8, &[], &[], 32, [-99.; 4]).unwrap();
    assert_eq!(pixels.len(), 1024);
    for (i, c) in pixels.iter().enumerate() {
        assert_eq!((c[2], c[3]), (1., 1.), "raster coverage at {i}");
        assert!((1.0..=16.0).contains(&c[1]), "odd active lanes at {i}: {c:?}");
        assert_eq!(c[0], c[1], "mask popcount at {i}");
    }
}

/// VS + PS pair recompiled to graphics stages and drawn on the GPU: VS inputs from the
/// fetch-shader VGPRs, exp pos0/param0, PS interpolation through v_interp, discard via v_cmpx.
#[test]
fn gpu_graphics_vs_ps_draw() {
    if !gpu_ready() {
        return;
    }
    use super::super::{PsInterface, VsInterface};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT};
    let vs_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
    ]);
    let vsi = VsInterface {
        inputs: vec![el("POSITION", 0, 0, 3, 0, 3), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        attr_base: 4,
        params: None,
    };
    let ps_code = prog(&[
        ("V_CMPX_LT_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 2)], Some(8.0f32.to_bits())), // keep pos.x > 8
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 2)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 242)], None),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 240), ("VSRC1", 4)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let psi = PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let (vo, po) = (Options { mode: Mode::Vertex(vsi), wave64: true, ..Default::default() }, Options { mode: Mode::Pixel(psi), wave64: true, ..Default::default() });
    let vt = translate(&vs_code, &vo).unwrap();
    let pt = translate(&ps_code, &po).unwrap();
    assert!(vt.complete() && pt.complete(), "{:?} {:?}", vt.unsupported, pt.unsupported);
    let vs = direct_or(&vs_code, &vo, super::super::dxc::compile(&vt.hlsl, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", vt.hlsl)));
    let ps = direct_or(&ps_code, &po, super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl)));
    let c = [0.8f32, 0.6, 0.4, 1.0];
    let verts: Vec<f32> = [[-1.0f32, -1.0], [-1.0, 3.0], [3.0, -1.0]].iter().flat_map(|p| [p[0], p[1], c[0], c[1], c[2], c[3]]).collect();
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
    ];
    let clear = [0.0, 0.0, 1.0, 1.0];
    let px = runner::draw(&vs, &ps, &layout, &verts, 24, &[], &[], 16, clear).unwrap();
    for y in 0..16 {
        for x in 0..16 {
            let want = if x >= 8 { [0.4, 0.6, 0.4, 1.0] } else { clear };
            let got = px[y * 16 + x];
            assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "pixel ({x},{y}) = {got:?}, expected {want:?}");
        }
    }
}

/// Build the four pixel-shader `EXP` `VM` test cases for UCL-BT-012 (#1488):
/// (name, code, uses_vm_semantics). Each shades `x >= 8` as `(0.4, 0.6, 0.4, 1.0)` and
/// discards `x < 8`.
fn ps_exp_vm_cases() -> [(&'static str, Vec<u8>, bool); 4] {
    let setup = [
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 126)][..], None), // save entry EXEC
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 255)], Some(0.4f32.to_bits())),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 255)], Some(0.6f32.to_bits())),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 255)], Some(0.4f32.to_bits())),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 242)], None),
    ];
    let narrow = ("V_CMPX_LT_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 2)][..], Some(8.0f32.to_bits()));
    let restore = ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 0)][..], None);
    let build = |tail: &[(&str, &str, &[(&str, u64)], Option<u32>)]| {
        let mut all = setup.to_vec();
        all.extend_from_slice(tail);
        prog(&all)
    };
    [
        // A: VM=1 DONE=0 under narrowed EXEC, then restored EXEC + VM=0 DONE=1 must not revive x < 8.
        ("vm1_done0_then_vm0_done1", build(&[
            narrow,
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("VM", 1)], None),
            restore,
            ("EXP", "ENC_EXP", &[("TGT", 9), ("EN", 0), ("DONE", 1)], None),
        ]), true),
        // B: Two VM=1 exports, second narrower — must overwrite (not OR) the earlier VM=1 mask.
        ("two_vm1_second_narrower_overwrites", build(&[
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("VM", 1)], None),
            narrow,
            ("EXP", "ENC_EXP", &[("TGT", 9), ("EN", 0), ("VM", 1)], None),
            restore,
            ("EXP", "ENC_EXP", &[("TGT", 9), ("EN", 0), ("DONE", 1)], None),
        ]), true),
        // C: Undeclared MRT1 export with VM=1 DONE=0 followed by restored EXEC + MRT0 VM=0 DONE=1.
        ("undeclared_mrt_vm1_done0_then_mrt0_vm0_done1", build(&[
            narrow,
            ("EXP", "ENC_EXP", &[("TGT", 1), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("VM", 1)], None),
            restore,
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1)], None),
        ]), true),
        // D: Legacy synthetic shader with zero VM=1 exports falls back to DONE=1.
        ("no_vm_falls_back_to_done1", build(&[
            narrow,
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1)], None),
        ]), false),
    ]
}

/// CPU check for UCL-BT-012 (#1488): pixel-shader `EXP` `VM` codegen in HLSL (`emit.rs`)
/// and container validation in Direct DXIL (`dxil/lower_gfx.rs`).
#[test]
fn ps_exp_vm_hlsl_and_direct_dxil_codegen() {
    use super::super::PsInterface;
    use crate::gpu::dxil::kernel::{translate_pixel, KernelOptions};
    let psi = PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let po = Options { mode: Mode::Pixel(psi.clone()), wave64: true, ..Default::default() };
    for (name, ps_code, has_vm) in ps_exp_vm_cases() {
        let pt = translate(&ps_code, &po).unwrap();
        assert!(pt.complete(), "{name}: {:?}", pt.unsupported);
        assert!(pt.hlsl.contains("if (!ucl_live) discard;"), "{name}: missing discard:\n{}", pt.hlsl);
        if has_vm {
            assert!(pt.hlsl.contains("ucl_live = ("), "{name}: VM=1 must overwrite ucl_live:\n{}", pt.hlsl);
            assert!(!pt.hlsl.contains("ucl_live = true;"), "{name}: VM=0 DONE=1 must not OR-set ucl_live:\n{}", pt.hlsl);
        } else {
            assert!(pt.hlsl.contains("ucl_live = true;"), "{name}: no-VM fallback must keep DONE=1:\n{}", pt.hlsl);
        }
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{name} DXC: {e}\n{}", pt.hlsl));
            let ko = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let dxil = translate_pixel(&ps_code, ko, &psi).unwrap_or_else(|e| panic!("{name} direct DXIL: {e}")).dxil;
            crate::gpu::dxil::validate::validate(&dxil).unwrap_or_else(|e| panic!("{name} DXIL validate: {e}"));
        }
    }
}

/// GPU draw regression for UCL-BT-012 (#1488): verifies all four `EXP` `VM` pixel-survival
/// cases on the GPU through both the HLSL and Direct DXIL pixel-shader backends.
#[test]
fn gpu_ps_exp_vm_controls_pixel_survival() {
    if !gpu_ready() {
        return;
    }
    use super::super::{PsInterface, VsInterface};
    use crate::gpu::dxil::kernel::{translate_pixel, translate_vertex, KernelOptions};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    let vs_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
    ]);
    let vsi = VsInterface {
        inputs: vec![el("POSITION", 0, 0, 3, 0, 3)],
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)],
        attr_base: 4,
        params: None,
    };
    let psi = PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let vo = Options { mode: Mode::Vertex(vsi.clone()), wave64: true, ..Default::default() };
    let po = Options { mode: Mode::Pixel(psi.clone()), wave64: true, ..Default::default() };
    let ko = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let vs_hlsl = super::super::dxc::compile(&translate(&vs_code, &vo).unwrap().hlsl, "main", "vs_6_6", &[]).unwrap();
    let vs_dxil = translate_vertex(&vs_code, ko, &vsi).unwrap().dxil;
    let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    let clear = [0.0, 0.0, 1.0, 1.0];
    let shaded = [0.4, 0.6, 0.4, 1.0];

    for (name, ps_code, _) in ps_exp_vm_cases() {
        let ps_hlsl = super::super::dxc::compile(&translate(&ps_code, &po).unwrap().hlsl, "main", "ps_6_6", &[]).unwrap();
        let ps_dxil = translate_pixel(&ps_code, ko, &psi).unwrap().dxil;
        for (backend, vs, ps) in [("hlsl", &vs_hlsl, &ps_hlsl), ("direct_dxil", &vs_dxil, &ps_dxil)] {
            let px = runner::draw(vs, ps, &layout, &verts, 8, &[], &[], 16, clear).unwrap();
            for y in 0..16 {
                for x in 0..16 {
                    let want = if x >= 8 { shaded } else { clear };
                    let got = px[y * 16 + x];
                    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{name} ({backend}) pixel ({x},{y}) = {got:?}, expected {want:?}");
                }
            }
        }
    }
}

/// `emit::rect_list_gs` declares the VS's output struct; the fourth vertex is v[0] with its
/// float outputs continued from the other three, its integer (flat) ones left as v[0]'s.
#[test]
fn rect_list_gs_outputs() {
    let outputs = [el("SV_Position", 0, 1, 3, 0, 0xF), el("TEXCOORD", 0, 0, 3, 1, 0xF), el("TEXCOORD", 1, 0, 1, 2, 0xF), el("SV_ClipDistance", 0, 2, 3, 3, 1)];
    let h = super::super::emit::rect_list_gs_with_general(&outputs, true);
    assert!(h.contains("triangle UclOut v[3]") && h.contains("UclOut d = v[0];"), "{h}");
    assert!(h.contains("d.p0 = a.p0 + b.p0 - k.p0;") && h.contains("d.p2 = a.p2 + b.p2 - k.p2;") && !h.contains("d.p1 ="), "{h}");
    assert!(h.contains("best_cos"), "general path must be emitted when enabled:\n{h}");
    let fast_only = super::super::emit::rect_list_gs_with_general(&outputs, false);
    assert!(!fast_only.contains("best_cos"), "general path must be omitted when UCL_RECT_LIST_GENERAL=0:\n{fast_only}");
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&h, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{h}"));
        super::super::dxc::compile(&fast_only, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{fast_only}"));
    }
}

/// `emit::rect_list_gs` on the full-screen pass a downstream build (theaustinayers/ucl, build 5,
/// via #189) reports from a retail title: positions (−1,1) (−1,−1) (1,−1), texture coordinates
/// (0,0) (0,1) (1,1), the shared corner v1 and the implied one (1,1) with (1,0). Plain HLSL
/// VS/PS around the GS. Every pixel must be drawn with its texture coordinate, for w 1 and 2;
/// without the GS about half are. The other half of that rect as a triangle (v0, v2 and the
/// implied corner – what a draw expanded to two triangles a rect on the CPU sends next) is three
/// corners of the same rect, so the GS completes it to the whole rect as well: such a draw must
/// not also get this GS, or each rect is drawn twice.
#[test]
fn gpu_rect_list_fullscreen_order() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let outputs = [el("SV_Position", 0, 1, 3, 0, 0xF), el("TEXCOORD", 0, 0, 3, 1, 0xF)];
    let vs_hlsl = "struct V { float4 pos : SV_Position; float4 uv : TEXCOORD0; };\nV main(float4 pos : POSITION, float4 uv : TEXCOORD0) { V o; o.pos = pos; o.uv = uv; return o; }\n";
    let ps_hlsl = "float4 main(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target { return uv; }\n";
    let vs = super::super::dxc::compile(vs_hlsl, "main", "vs_6_6", &[]).unwrap();
    let ps = super::super::dxc::compile(ps_hlsl, "main", "ps_6_6", &[]).unwrap();
    let gs_hlsl = super::super::emit::rect_list_gs(&outputs);
    let gs = super::super::dxc::compile(&gs_hlsl, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{gs_hlsl}"));
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "TEXCOORD", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 16 },
    ];
    let (n, clear) = (16usize, [0.0f32, 0.0, 1.0, 0.5]);
    let first = [([-1.0f32, 1.0], [0.0f32, 0.0]), ([-1.0, -1.0], [0.0, 1.0]), ([1.0, -1.0], [1.0, 1.0])];
    let second = [([-1.0f32, 1.0], [0.0f32, 0.0]), ([1.0, -1.0], [1.0, 1.0]), ([1.0, 1.0], [1.0, 0.0])];
    for (name, corners, w) in [("v0 v1 v2", first, 1.0f32), ("v0 v1 v2", first, 2.0), ("v0 v2 v3", second, 1.0)] {
        let v: Vec<f32> = corners.iter().flat_map(|&([x, y], [s, t])| [x * w, y * w, 0.0, w, s, t, 0.0, 1.0]).collect();
        let run = |with_gs: bool| runner::draw_gs(&vs, with_gs.then_some(gs.as_slice()), &ps, &layout, &v, 32, &[], &[], n as u32, clear).unwrap();
        let px = run(true);
        for y in 0..n {
            for x in 0..n {
                let want = [(x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32, 0.0, 1.0];
                let got = px[y * n + x];
                assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{name}, w {w}: pixel ({x},{y}) = {got:?}, expected {want:?}");
            }
        }
        // the negative control: the three vertices alone draw half the rect
        let drawn = run(false).iter().filter(|p| **p != clear).count();
        assert!(drawn > n * n / 3 && drawn < n * n * 2 / 3, "{name}, w {w}: without the GS {drawn} of {} pixels drawn", n * n);
    }
}

/// A console rect list with flat outputs – an integer one, and a float one the PS reads
/// `nointerpolation` (what `v_interp_mov_f32` is translated to) – drawn indexed through
/// `emit::rect_list_gs`, the corner at v0, v1 or v2: the whole rect is drawn, the smooth output
/// continues into the implied corner's half, and both flat ones are the rect's first vertex's
/// in both halves. On the console that is the provoking vertex under D3D's setting
/// (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST = 0, see `emit::rect_list_gs`). Synthetic: not a
/// measurement of the hardware. Without the GS part of every rect stays clear.
#[test]
fn gpu_rect_list_flat_outputs() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32_UINT};
    let outputs = [el("SV_Position", 0, 1, 3, 0, 0xF), el("TEXCOORD", 0, 0, 3, 1, 0xF), el("TEXCOORD", 1, 0, 1, 2, 0xF), el("TEXCOORD", 2, 0, 3, 3, 0xF)];
    let vs_hlsl = "struct V { float4 pos : SV_Position; float4 uv : TEXCOORD0; uint4 id : TEXCOORD1; float4 tint : TEXCOORD2; };\nV main(float4 pos : POSITION, uint id : ID) { V o; o.pos = pos; o.uv = float4(pos.xy, 0.0, 1.0); o.id = uint4(id, 0u, 0u, 0u); o.tint = float4(id * 0.125, 0.0, 0.0, 0.0); return o; }\n";
    let ps_hlsl = "float4 main(float4 pos : SV_Position, float4 uv : TEXCOORD0, nointerpolation uint4 id : TEXCOORD1, nointerpolation float4 tint : TEXCOORD2) : SV_Target { return float4(uv.xy, id.x, tint.x); }\n";
    let vs = super::super::dxc::compile(vs_hlsl, "main", "vs_6_6", &[]).unwrap();
    let ps = super::super::dxc::compile(ps_hlsl, "main", "ps_6_6", &[]).unwrap();
    let gs_hlsl = super::super::emit::rect_list_gs(&outputs);
    let gs = super::super::dxc::compile(&gs_hlsl, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{gs_hlsl}"));
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "ID", index: 0, format: DXGI_FORMAT_R32_UINT, offset: 16 },
    ];
    // a 3 × 2 grid: columns x = -0.75, 0, 0.75, rows y = -0.5, 0.5; vertex 2·column + row has id = its number + 1
    let grid: Vec<f32> = (0..6u32).flat_map(|v| [[-0.75f32, 0.0, 0.75][v as usize / 2], [-0.5f32, 0.5][v as usize % 2], 0.0, 1.0, f32::from_bits(v + 1)]).collect();
    let (left, right) = ([-0.75f32, 0.0, -0.5, 0.5], [0.0f32, 0.75, -0.5, 0.5]);
    let (n, clear) = (16usize, [0.0f32, 0.0, 1.0, 0.5]);
    // (indices, the rects (x1, x2, y1, y2) and their first vertex's id)
    for (name, indices, rects) in [
        ("corner v0", vec![0u32, 1, 2], vec![(left, 1.0f32)]),
        ("corner v1", vec![0, 1, 3], vec![(left, 1.0)]),
        ("corner v1, the other way round", vec![1, 0, 2], vec![(left, 2.0)]),
        ("corner v2", vec![1, 2, 0], vec![(left, 2.0)]),
        ("two rects sharing vertices", vec![0, 1, 2, 5, 3, 2], vec![(left, 1.0), (right, 6.0)]),
    ] {
        let run = |with_gs: bool| runner::draw_gs_indexed(&vs, with_gs.then_some(gs.as_slice()), &ps, &layout, &grid, 20, &indices, n as u32, clear).unwrap();
        let wrong = |px: &[[f32; 4]], report: bool| {
            let mut wrong = 0;
            for y in 0..n {
                for x in 0..n {
                    let (fx, fy) = ((x as f32 + 0.5) / 8.0 - 1.0, 1.0 - (y as f32 + 0.5) / 8.0);
                    let rect = rects.iter().find(|&&([x1, x2, y1, y2], _)| fx > x1 && fx < x2 && fy > y1 && fy < y2);
                    let want = rect.map_or(clear, |&(_, id)| [fx, fy, id, id * 0.125]);
                    let got = px[y * n + x];
                    if !got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5) {
                        assert!(!report, "{name}: pixel ({x},{y}) = {got:?}, expected {want:?}");
                        wrong += 1;
                    }
                }
            }
            wrong
        };
        wrong(&run(true), true);
        // the negative control: as a triangle list part of every rect is not drawn
        let missing = wrong(&run(false), false);
        assert!(missing >= 12 * rects.len(), "{name}: without the GS {missing} pixels differ");
    }
}

/// Console rect lists (DI_PT_RECTLIST) drawn through `emit::rect_list_gs`: three corners of a
/// screen-aligned rectangle, the corner between the other two at v0 (Mesa radeonsi's blits),
/// v1 (xf86-video-ati's r600 EXA) or v2. Each covers the whole rectangle and its attribute – the
/// vertex's own position – is the pixel's position everywhere, the implied corner's quarter
/// included (both drivers' texture coordinates depend on it). Without the GS (as before) part
/// of the rectangle stays clear; three vertices that are not such corners, or differ in w, draw
/// the same with and without it. Synthetic: the expected images are the rectangle and the
/// triangle, not a measurement of the hardware.
#[test]
fn gpu_rect_list_corners() {
    if !gpu_ready() {
        return;
    }
    use super::super::{PsInterface, VsInterface};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let vs_code = prog(&[
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
    ]);
    let vsi = VsInterface {
        inputs: vec![el("POSITION", 0, 0, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        attr_base: 4,
        params: None,
    };
    let mut ps_ops: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = Vec::new();
    for c in 0..2u64 {
        ps_ops.push(("V_INTERP_P1_F32", "ENC_VINTRP", vec![("VDST", 4 + c), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", c)], None));
        ps_ops.push(("V_INTERP_P2_F32", "ENC_VINTRP", vec![("VDST", 4 + c), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", c)], None));
    }
    ps_ops.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 6), ("SRC0", 128)], None));
    ps_ops.push(("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", 242)], None));
    ps_ops.push(("EXP", "ENC_EXP", vec![("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None));
    let ps_list: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = ps_ops.iter().map(|(n, e, f, l)| (*n, *e, f.as_slice(), *l)).collect();
    let ps_code = prog(&ps_list);
    let psi = PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let outputs = vsi.outputs.clone();
    let vt = translate(&vs_code, &Options { mode: Mode::Vertex(vsi), wave64: true, ..Default::default() }).unwrap();
    let pt = translate(&ps_code, &Options { mode: Mode::Pixel(psi), wave64: true, ..Default::default() }).unwrap();
    assert!(vt.complete() && pt.complete(), "{:?} {:?}", vt.unsupported, pt.unsupported);
    let vs = super::super::dxc::compile(&vt.hlsl, "main", "vs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", vt.hlsl));
    let ps = super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl));
    let gs_hlsl = super::super::emit::rect_list_gs(&outputs);
    let gs = super::super::dxc::compile(&gs_hlsl, "main", "gs_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{gs_hlsl}"));
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 16 },
    ];
    // a vertex at NDC (x, y) with clip w: position (x·w, y·w, 0, w), COLOR (x, y, 0, 1)
    let verts = |ps: &[[f32; 3]]| -> Vec<f32> { ps.iter().flat_map(|&[x, y, w]| [x * w, y * w, 0.0, w, x, y, 0.0, 1.0]).collect() };
    let (n, clear) = (16usize, [0.0f32, 0.0, 1.0, 0.5]);
    let ndc = |x: usize, y: usize| ((x as f32 + 0.5) / 8.0 - 1.0, 1.0 - (y as f32 + 0.5) / 8.0);
    let run = |v: &[f32], with_gs: bool| runner::draw_gs(&vs, with_gs.then_some(gs.as_slice()), &ps, &layout, v, 32, &[], &[], n as u32, clear).unwrap();
    let (x1, x2, y1, y2) = (-0.5f32, 0.5, -0.5, 0.5);
    for (name, corners) in [
        ("corner v0 (radeonsi)", [[x1, y1], [x1, y2], [x2, y1]]),
        ("corner v1 (r600 EXA)", [[x1, y1], [x1, y2], [x2, y2]]),
        ("corner v2", [[x1, y2], [x2, y1], [x1, y1]]),
    ] {
        let v = verts(&corners.map(|[x, y]| [x, y, 1.0]));
        let px = run(&v, true);
        for y in 0..n {
            for x in 0..n {
                let (fx, fy) = ndc(x, y);
                let want = if fx > x1 && fx < x2 && fy > y1 && fy < y2 { [fx, fy, 0.0, 1.0] } else { clear };
                let got = px[y * n + x];
                assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{name}: pixel ({x},{y}) = {got:?}, expected {want:?}");
            }
        }
        // the negative control: as a triangle list only part of the rectangle is drawn
        let tri = run(&v, false);
        let missing = (0..n * n).filter(|&i| px[i] != clear && tri[i] == clear).count();
        assert!(missing >= 16, "{name}: without the GS {missing} of the rectangle's pixels stay clear");
    }
    // Rotated 2D rectangles and perspective-projected 3D quads (unequal w) must also complete to
    // two triangles via homogeneous 4D clip-space `a.pos + b.pos - k.pos`, covering significantly
    // more pixels than the single input triangle alone.
    for (name, v) in [
        ("rotated square", verts(&[[0.0, -0.5, 1.0], [-0.5, 0.0, 1.0], [0.5, 0.0, 1.0]])),
        ("perspective quad (unequal w)", verts(&[[x1, y1, 1.0], [x1, y2, 2.0], [x2, y1, 1.0]])),
    ] {
        let (with, without) = (run(&v, true), run(&v, false));
        let drawn_with = with.iter().filter(|p| **p != clear).count();
        let drawn_without = without.iter().filter(|p| **p != clear).count();
        assert!(drawn_without > 0, "{name}: the base triangle draws");
        assert!(drawn_with >= drawn_without + 8, "{name}: GS must complete the 4th corner (with={drawn_with}, without={drawn_without})");
    }
    // Degenerate triangles stay unchanged (zero area -> no 4th corner synthesized).
    let degen = verts(&[[0.0, 0.0, 1.0], [0.5, 0.5, 1.0], [0.5, 0.5, 1.0]]);
    assert_eq!(run(&degen, true), run(&degen, false));
}

#[test]
fn gpu_ps_p0_reads_flat_integer_selectors() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32B32A32_SINT, DXGI_FORMAT_R32G32B32A32_UINT, DXGI_FORMAT_R32G32_FLOAT,
    };

    let vs_code = draw_passthrough_vs();
    // Match the parameter word against 1, 2, and all ones, one output channel per match.
    let ps_code = prog(&[
        ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 242)], None), // alpha and matching channel: 1.0
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 129), ("VSRC1", 4)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 128), ("VSRC1", 8)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 130), ("VSRC1", 4)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 128), ("VSRC1", 8)], None),
        ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 193), ("VSRC1", 4)], None),
        ("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", 128), ("VSRC1", 8)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 6), ("VSRC2", 7), ("VSRC3", 8), ("DONE", 1), ("VM", 1)], None),
    ]);
    let compile = |code: &[u8], mode: Mode, profile: &str| {
        let t = translate(code, &runner::options(mode)).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        super::super::dxc::compile(&t.hlsl, "main", profile, &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl))
    };
    let cases = [
        (0, [0.0, 0.0, 0.0, 1.0]),
        (1, [1.0, 0.0, 0.0, 1.0]),
        (2, [0.0, 1.0, 0.0, 1.0]),
        (u32::MAX, [0.0, 0.0, 1.0, 1.0]),
    ];
    for (component_type, format) in [(1, DXGI_FORMAT_R32G32B32A32_UINT), (2, DXGI_FORMAT_R32G32B32A32_SINT)] {
        let mut vsi = draw_vsi();
        vsi.inputs[1].component_type = component_type;
        vsi.outputs[1].component_type = component_type;
        let mut psi = draw_psi();
        psi.inputs[1].component_type = component_type;
        let vs = compile(&vs_code, Mode::Vertex(vsi), "vs_6_6");
        let ps = compile(&ps_code, Mode::Pixel(psi), "ps_6_6");
        let layout = [
            runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
            runner::VertexElement { semantic: "COLOR", index: 0, format, offset: 8 },
        ];
        for (selector, expected) in cases {
            // The runner uploads these vertex bytes directly. The input format reads the word as an integer.
            let vertices: Vec<f32> = [[-1.0, -1.0], [-1.0, 3.0], [3.0, -1.0]]
                .into_iter()
                .flat_map(|[x, y]| [x, y, f32::from_bits(selector), 0.0, 0.0, 0.0])
                .collect();
            let pixels = runner::draw(&vs, &ps, &layout, &vertices, 24, &[], &[], 16, [-1.0; 4]).unwrap();
            for (i, pixel) in pixels.iter().enumerate() {
                assert_eq!(*pixel, expected, "{format:?} selector {selector:#010x}, pixel {i}");
            }
        }
    }
}

/// LOD 0 plus one and LOD 1 minus one must select opposite mips. Bias zero is the control.
#[test]
fn gpu_ps_compare_mip_bias() {
    compare_mip_bias(false);
}

#[test]
fn gpu_ps_compare_mip_bias_direct_dxil() {
    compare_mip_bias(true);
}

/// Direct DXIL `IMAGE_SAMPLE_C_L`, `IMAGE_SAMPLE_C_D`, and `IMAGE_SAMPLE_C_D_G16` must honor
/// explicit LOD / gradients (including packed f16 gradients) and keep `dx.op.sampleCmp`
/// convergent outside divergent `guarded(run)` blocks across both full and partial quads.
#[test]
fn gpu_ps_compare_explicit_lod_and_grad_direct_dxil() {
    if !gpu_ready() {
        return;
    }
    let scale = 0.125f32;
    let mut failures = Vec::new();
    // 1. IMAGE_SAMPLE_C_L: v8=cmp(0.5), v9=u, v10=v, v11=lod (0.0 -> mip 0, 1.0 -> mip 1)
    for (lod, mip) in [(0.0f32, 0u32), (1.0f32, 1u32)] {
        let ps = prog(&[
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 240)], None),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(lod.to_bits())),
            ("IMAGE_SAMPLE_C_L", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        if lod == 1.0 {
            let ko = crate::gpu::dxil::kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let dx = crate::gpu::dxil::kernel::translate_pixel(&ps, ko, &draw_psi()).expect("translate IMAGE_SAMPLE_C_L");
            let dis = crate::gpu::dxil::validate::disassemble(&dx.dxil).expect("disasm IMAGE_SAMPLE_C_L");
            assert!(dis.contains("@dx.op.quadReadLaneAt"), "IMAGE_SAMPLE_C_L must use convergent sample_cmp_grad:\n{dis}");
            assert!(dis.contains("@dx.op.quadOp."), "IMAGE_SAMPLE_C_L must use quad-uniform guard:\n{dis}");
            assert_eq!(
                dis.matches("call %dx.types.ResRet.f32 @dx.op.sampleCmp.").count(),
                4,
                "IMAGE_SAMPLE_C_L must emit 4 quad-lane sampleCmp calls:\n{dis}"
            );
        }
        if let Err(error) = check_ps_depth_mip(&ps, scale, |_| mip, true) {
            failures.push(format!("IMAGE_SAMPLE_C_L lod={lod}: {error}"));
        }
    }
    // 2. IMAGE_SAMPLE_C_D: v8=cmp(0.5), v9=dx.x, v10=dx.y(0), v11=dy.x(0), v12=dy.y, v13=u, v14=v
    for (grad, mip) in [(0.125f32, 0u32), (0.25f32, 1u32)] {
        let ps = prog(&[
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 240)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(grad.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(grad.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 13), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
            ("IMAGE_SAMPLE_C_D", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        if let Err(error) = check_ps_depth_mip(&ps, scale, |_| mip, true) {
            failures.push(format!("IMAGE_SAMPLE_C_D grad={grad}: {error}"));
        }
    }
    // 3. IMAGE_SAMPLE_C_D_G16: v8=cmp(0.5), v9=pack_f16(grad,0), v10=pack_f16(0,grad), v11=u, v12=v
    for (grad_h, mip) in [(0x3000u32, 0u32), (0x3400u32, 1u32)] {
        let ps = prog(&[
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 240)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(grad_h)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(grad_h << 16)),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 12), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
            ("IMAGE_SAMPLE_C_D_G16", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        if let Err(error) = check_ps_depth_mip(&ps, scale, |_| mip, true) {
            failures.push(format!("IMAGE_SAMPLE_C_D_G16 grad_h={grad_h:#x}: {error}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Non-WQM divergent PS branch activating only 1 lane per 2x2 quad while leaving the 3 inactive
/// sibling lanes with NaN coordinates/gradients/LOD: direct DXIL `IMAGE_SAMPLE_C_L` and
/// `IMAGE_SAMPLE_C_D` must keep `sampleCmp` quad-convergent and unaffected by inactive lanes.
#[test]
fn gpu_ps_compare_non_wqm_divergent_branch_direct_dxil() {
    if !gpu_ready() {
        return;
    }
    use crate::gpu::dxil::kernel::{translate_pixel, KernelOptions};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC,
    };

    let scale = 0.125f32;
    let mut data = Vec::new();
    for level in 0..2 {
        let size = 8 >> level;
        for y in 0..size {
            for x in 0..size {
                let depth = if (x + y + level) % 2 == 0 { 0.25f32 } else { 0.75f32 };
                data.extend_from_slice(&depth.to_le_bytes());
            }
        }
    }
    let res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 8, Height: 8, DepthOrArraySize: 1, MipLevels: 2,
        Format: DXGI_FORMAT_R32_TYPELESS, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    };
    let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
    };
    srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 2, ..Default::default() };
    let tex = runner::ViewTexture { res, srv, data, row_bytes: 8 * 4 };
    let sampler = [2 | 2 << 3 | 2 << 6 | 3 << 12, 0xFFF << 12, 1 << 26, 0];
    let mut sgprs = [0; 32];
    sgprs[16..24].copy_from_slice(&tsharp(0, 77, 9));
    sgprs[24..28].copy_from_slice(&sampler);
    let samplers = [crate::gpu::desc::sampler_d3d12(&sampler, true)];
    let t = translate(&draw_passthrough_vs(), &runner::options(Mode::Vertex(draw_vsi()))).unwrap();
    let vs = super::super::dxc::compile(&t.hlsl, "main", "vs_6_6", &[]).unwrap();
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
    ];
    let tri = [[0.0f32, 0.0], [0.0, 32.0], [32.0, 0.0]];
    let verts: Vec<f32> = tri.iter().flat_map(|p| [p[0] / 8.0 - 1.0, 1.0 - p[1] / 8.0, 0.0, 0.0, 0.0, 0.0]).collect();
    let nan_bits = f32::NAN.to_bits();

    for (label, is_grad, param, mip) in [
        ("C_L mip 0", false, 0.0f32, 0u32),
        ("C_L mip 1", false, 1.0f32, 1u32),
        ("C_D mip 0", true, 0.125f32, 0u32),
        ("C_D mip 1", true, 0.25f32, 1u32),
    ] {
        // Pre-fill v8..v14 with NaN on all lanes and v20 = 0.5 sentinel; mask EXEC to only
        // (even_x && even_y) without S_WQM so 3 of every 4 quad lanes stay inactive with NaN inputs.
        let mut insts: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = vec![
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 240)], None), // 0.5 sentinel for inactive lanes
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 255)], Some(nan_bits)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some(nan_bits)),
            ("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 16), ("SRC0", V + 2)], None),
            ("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 17), ("SRC0", V + 3)], None),
            ("V_OR_B32", "ENC_VOP2", &[("VDST", 18), ("SRC0", V + 16), ("VSRC1", 17)], None),
            ("V_AND_B32", "ENC_VOP2", &[("VDST", 18), ("SRC0", 129), ("VSRC1", 18)], None),
            ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 18)], None),
            ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 28), ("SSRC0", 106)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 240)], None),
        ];
        if is_grad {
            insts.extend([
                ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)][..], Some(param.to_bits())),
                ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 128)], None),
                ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
                ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(param.to_bits())),
                ("V_MUL_F32", "ENC_VOP2", &[("VDST", 13), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
                ("V_MUL_F32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
                ("IMAGE_SAMPLE_C_D", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ]);
        } else {
            insts.extend([
                ("V_MUL_F32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 255), ("VSRC1", 2)][..], Some(scale.to_bits())),
                ("V_MUL_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
                ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(param.to_bits())),
                ("IMAGE_SAMPLE_C_L", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ]);
        }
        insts.extend([
            ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 28)][..], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        let ps = prog(&insts);
        let opts = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let dx = translate_pixel(&ps, opts, &draw_psi()).expect(label);
        crate::gpu::dxil::validate::validate(&dx.dxil).expect(label);
        let pixels = runner::draw_views(&vs, &dx.dxil, &layout, &verts, 24, &sgprs, &[], std::slice::from_ref(&tex), &samplers, 16, [-1.0; 4]).unwrap();
        let size = 8u32 >> mip;
        let texel = |p: usize| (((p as f32 + 0.5) * scale * size as f32) as u32).min(size - 1);
        for (i, pixel) in pixels.iter().enumerate() {
            let (x, y) = (i % 16, i / 16);
            let want = if x % 2 == 0 && y % 2 == 0 {
                ((texel(x) + texel(y) + mip) % 2) as f32
            } else {
                0.5
            };
            assert_eq!(pixel[0], want, "{label} pixel ({x},{y}): got {} want {want}", pixel[0]);
        }
    }
}

/// CubeArray comparison sampling (`IMAGE_SAMPLE_C_L`, `IMAGE_SAMPLE_C_B`, `IMAGE_SAMPLE_C_B_CL`)
/// near a cube face edge (`u = 0.98`, bordering `+X`) and at coarse mip (`lod = 2.0`):
/// sibling quad offsets must step inward on the same cube face without crossing onto `+X`
/// and must honor `cl` min-LOD clamping.
#[test]
fn gpu_ps_compare_cube_edge_and_coarse_mip_direct_dxil() {
    if !gpu_ready() {
        return;
    }
    use crate::gpu::dxil::kernel::{translate_pixel, KernelOptions};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC,
    };

    // 4-mip 8x8 CubeArray (6 faces):
    // - Face +Z (4): mip 2 = 0.75 (cmp 0.5 <= 0.75 -> 1.0), mips 0/1/3 = 0.25 (-> 0.0).
    // - Face +X (0, adjacent to +Z's u=+1 edge): mips 0/1 = 0.75 (-> 1.0), mips 2/3 = 0.25 (-> 0.0).
    // - Other faces: 0.25 everywhere.
    let mut data = Vec::new();
    for face in 0..6u32 {
        for level in 0..4u32 {
            let size = 8 >> level;
            let depth = match (face, level) {
                (4, 2) => 0.75f32,
                (0, 0 | 1) => 0.75f32,
                _ => 0.25f32,
            };
            for _ in 0..size * size {
                data.extend_from_slice(&depth.to_le_bytes());
            }
        }
    }
    let res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 8, Height: 8, DepthOrArraySize: 6, MipLevels: 4,
        Format: DXGI_FORMAT_R32_TYPELESS, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    };
    let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
    };
    srv.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 4, NumCubes: 1, ..Default::default() };
    let tex = runner::ViewTexture { res, srv, data, row_bytes: 8 * 4 };
    let sampler = [2 | 2 << 3 | 2 << 6 | 3 << 12, 0xFFF << 12, 1 << 26, 0];
    let mut sgprs = [0; 32];
    sgprs[16..24].copy_from_slice(&tsharp(0, 77, 11));
    sgprs[24..28].copy_from_slice(&sampler);
    let samplers = [crate::gpu::desc::sampler_d3d12(&sampler, true)];
    let t = translate(&draw_passthrough_vs(), &runner::options(Mode::Vertex(draw_vsi()))).unwrap();
    let vs = super::super::dxc::compile(&t.hlsl, "main", "vs_6_6", &[]).unwrap();
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
    ];
    let tri = [[0.0f32, 0.0], [0.0, 32.0], [32.0, 0.0]];
    let verts: Vec<f32> = tri.iter().flat_map(|p| [p[0] / 8.0 - 1.0, 1.0 - p[1] / 8.0, 0.0, 0.0, 0.0, 0.0]).collect();
    let opts = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

    // 1. IMAGE_SAMPLE_C_L at u = +0.98 (s = 1.99, t = 1.5, face = 4): lod 0.0 -> 0.0, lod 2.0 -> 1.0.
    for (lod, want) in [(0.0f32, 0.0f32), (2.0f32, 1.0f32)] {
        let ps = prog(&[
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 240)], None), // cmp = 0.5
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(1.99f32.to_bits())), // s -> u = +0.98
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(1.5f32.to_bits())), // t -> v = 0.0
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 246)], None), // face = 4.0 (+Z)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(lod.to_bits())),
            ("IMAGE_SAMPLE_C_L", "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        let dx = translate_pixel(&ps, opts, &draw_psi()).expect("cube C_L");
        crate::gpu::dxil::validate::validate(&dx.dxil).expect("validate cube C_L");
        let pixels = runner::draw_views(&vs, &dx.dxil, &layout, &verts, 24, &sgprs, &[], std::slice::from_ref(&tex), &samplers, 16, [-1.0; 4]).unwrap();
        for (i, pixel) in pixels.iter().enumerate() {
            assert_eq!(pixel[0], want, "cube C_L lod={lod} pixel ({},{}): got {} want {want}", i % 16, i / 16, pixel[0]);
        }
    }

    // 2. IMAGE_SAMPLE_C_B and IMAGE_SAMPLE_C_B_CL near +Z edge:
    //    s = 1.99 - (pos.x - 0.5) * 0.0625 -> at x=0 u=+0.98, |ddx(u)| = 0.125 (natural LOD = -1.0).
    //    - C_B bias=0.0 -> mip 0 -> 0.0
    //    - C_B bias=3.0 -> mip 2 -> 1.0
    //    - C_B_CL bias=-1.0, min_lod=2.0 -> clamped to mip 2 -> 1.0
    for (op, bias, cl, want) in [
        ("IMAGE_SAMPLE_C_B", 0.0f32, 0.0f32, 0.0f32),
        ("IMAGE_SAMPLE_C_B", 3.0f32, 0.0f32, 1.0f32),
        ("IMAGE_SAMPLE_C_B_CL", -1.0f32, 2.0f32, 1.0f32),
    ] {
        let ps = prog(&[
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(bias.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 240)], None), // cmp = 0.5
            ("V_ADD_F32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 241), ("VSRC1", 2)], None), // pos.x - 0.5
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 255), ("VSRC1", 15)], Some((-0.0625f32).to_bits())),
            ("V_ADD_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 255), ("VSRC1", 15)], Some(1.99f32.to_bits())), // s
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 255)], Some(1.5f32.to_bits())), // t
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 246)], None), // face = 4.0 (+Z)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 255)], Some(cl.to_bits())),
            (op, "ENC_MIMG", &[("VDATA", 20), ("VADDR", 8), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 3)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        let dx = translate_pixel(&ps, opts, &draw_psi()).expect(op);
        crate::gpu::dxil::validate::validate(&dx.dxil).expect(op);
        let pixels = runner::draw_views(&vs, &dx.dxil, &layout, &verts, 24, &sgprs, &[], std::slice::from_ref(&tex), &samplers, 16, [-1.0; 4]).unwrap();
        // Check pixels x=0..16 where s stays strictly inside (1.0, 2.0) on +Z face (u in [0.04, 0.98]).
        for (i, pixel) in pixels.iter().enumerate() {
            assert_eq!(pixel[0], want, "cube {op} bias={bias} cl={cl} pixel ({},{}): got {} want {want}", i % 16, i / 16, pixel[0]);
        }
    }
}

fn compare_mip_bias(direct: bool) {
    if !gpu_ready() {
        return;
    }
    let mut failures = Vec::new();
    // At the final slope column zero supplies bias 0.25, its neighbor 0.75.
    for (op, scale, bias, min_lod, mip, slope) in [
        ("IMAGE_SAMPLE_C_B", 0.125f32, 0.0f32, 0.0f32, 0, 0.0f32),
        ("IMAGE_SAMPLE_C_B", 0.125, 1.0, 0.0, 1, 0.0),
        ("IMAGE_SAMPLE_C_B_CL", 0.25, -1.0, 0.0, 0, 0.0),
        ("IMAGE_SAMPLE_C_B_O", 0.125, 1.0, 0.0, 1, 0.0),
        ("IMAGE_SAMPLE_C_B_CL_O", 0.25, -1.0, 1.0, 1, 0.0),
        ("IMAGE_SAMPLE_C_B", 0.125, 0.0, 0.0, 0, 0.5),
    ] {
        let ps = prog(&[
            // Screen derivatives need coordinates from uncovered neighbors in a partial quad.
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(bias.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 240)], None), // compare 0.5
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None), // zero texel offset for _O
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some(min_lod.to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 16), ("SRC0", 255), ("VSRC1", 2)], Some(slope.to_bits())),
            ("V_ADD_F32", "ENC_VOP2", &[("VDST", 8), ("SRC0", V + 16), ("VSRC1", 8)], None),
            (op, "ENC_MIMG", &[("VDATA", 20), ("VADDR", if op.ends_with("_O") { 7 } else { 8 }), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 1), ("DIM", 1)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 20), ("DONE", 1), ("VM", 1)], None),
        ]);
        let want = |x| if slope == 0.0 { mip } else { u32::from(x > 0) };
        if let Err(error) = check_ps_depth_mip(&ps, scale, want, direct) {
            failures.push(format!("{op}, scale {scale}, bias {bias}, slope {slope}, direct {direct}: {error}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Both depth mips contain a checkerboard, in opposite phases. Check the comparison result at
/// each pixel so that selecting a neighbor's coordinates is distinguishable from selecting its mip.
fn check_ps_depth_mip(ps: &[u8], coord_scale: f32, mip_at: impl Fn(usize) -> u32, direct: bool) -> Result<(), String> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS, DXGI_SAMPLE_DESC};
    let mut data = Vec::new();
    for level in 0..2 {
        let size = 8 >> level;
        for y in 0..size {
            for x in 0..size {
                let depth = if (x + y + level) % 2 == 0 { 0.25f32 } else { 0.75f32 };
                data.extend_from_slice(&depth.to_le_bytes());
            }
        }
    }
    let res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 8, Height: 8, DepthOrArraySize: 1, MipLevels: 2,
        Format: DXGI_FORMAT_R32_TYPELESS, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default()
    };
    let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
    };
    srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 2, ..Default::default() };
    let tex = runner::ViewTexture { res, srv, data, row_bytes: 8 * 4 };
    // Clamp U/V/W, LESS_EQUAL, point min/mag/mip, LOD range 0..15.99.
    let sampler = [2 | 2 << 3 | 2 << 6 | 3 << 12, 0xFFF << 12, 1 << 26, 0];
    let mut sgprs = [0; 32];
    sgprs[16..24].copy_from_slice(&tsharp(0, 77, 9));
    sgprs[24..28].copy_from_slice(&sampler);
    let samplers = [crate::gpu::desc::sampler_d3d12(&sampler, true)];
    // The second triangle cuts through 2x2 quads. Its diagonal is 4*x + 3*y = 48;
    // no pixel center lies exactly on it. Uncovered pixels must retain the clear value.
    for (width, height) in [(32.0, 32.0), (12.0, 16.0)] {
        let tri = [[0.0, 0.0], [0.0, height], [width, 0.0]];
        let pixels = if direct {
            use crate::gpu::dxil::kernel::{translate_pixel, KernelOptions};
            use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT};
            // Same VS, viewport, state and reference as draw_console_views.
            // Only the PS goes through the direct DXIL translator.
            let t = translate(&draw_passthrough_vs(), &runner::options(Mode::Vertex(draw_vsi())))?;
            assert!(t.complete(), "{:?}", t.unsupported_why);
            let vs = super::super::dxc::compile(&t.hlsl, "main", "vs_6_6", &[])?;
            let opts = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let dx = translate_pixel(ps, opts, &draw_psi())?;
            crate::gpu::dxil::validate::validate(&dx.dxil)?;
            let verts: Vec<f32> = tri.iter().flat_map(|p| [p[0] / 8.0 - 1.0, 1.0 - p[1] / 8.0, 0.0, 0.0, 0.0, 0.0]).collect();
            let layout = [
                runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
                runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
            ];
            runner::draw_views(&vs, &dx.dxil, &layout, &verts, 24, &sgprs, &[], std::slice::from_ref(&tex), &samplers, 16, [-1.0; 4])?
        } else {
            draw_console_views(None, Some(ps), &tri, &sgprs, std::slice::from_ref(&tex), &samplers)
        };
        for (i, pixel) in pixels.iter().enumerate() {
            let (x, y) = (i % 16, i / 16);
            let mip = mip_at(x);
            let size = 8u32 >> mip;
            let texel = |p: usize| (((p as f32 + 0.5) * coord_scale * size as f32) as u32).min(size - 1);
            let covered = (x as f32 + 0.5) * height + (y as f32 + 0.5) * width < width * height;
            let expected = if covered { ((texel(x) + texel(y) + mip) % 2) as f32 } else { -1.0 };
            if pixel[0] != expected {
                return Err(format!("{width}x{height} triangle, pixel ({x},{y}): {} instead of {expected} at mip {mip}", pixel[0]));
            }
        }
    }
    Ok(())
}

/// A pixel shader that writes a constant where `v_cmpx` holds, samples a texture with
/// implicit derivatives elsewhere and then goes back to its launch EXEC: every pixel is exported.
/// In a wave64 program NVIDIA's compiler took the upper mask word for the last test of the lane's
/// EXEC bit when it was selected by `lane >= 32`: the pixels of the first branch were discarded.
#[test]
fn gpu_ps_exports_every_pixel_after_a_branch_that_samples() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_SAMPLE_DESC};
    // texel (x, y) holds (x + 1, y + 1, 7, 1)
    let data: Vec<u8> = (0..32 * 32).flat_map(|i| [(i % 32) as f32 + 1.0, (i / 32) as f32 + 1.0, 7.0, 1.0]).flat_map(f32::to_le_bytes).collect();
    let res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 32, Height: 32, DepthOrArraySize: 1, MipLevels: 1,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
    };
    let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT, ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
    };
    srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
    let tex = runner::ViewTexture { res, srv, data, row_bytes: 32 * 16 };
    // clamp U/V/W, point filter
    let sampler = [2 | 2 << 3 | 2 << 6, 0xFFF << 12, 1 << 26, 0];
    let mut sgprs = [0; 32];
    sgprs[16..24].copy_from_slice(&tsharp(0, 77, 9));
    sgprs[24..28].copy_from_slice(&sampler);
    let samplers = [crate::gpu::desc::sampler_d3d12(&sampler, true)];
    let vs = super::super::dxc::compile(
        "struct V { float4 p : SV_Position; float4 c : COLOR0; }; V main(float2 p : POSITION) { V v; v.p = float4(p, 0.5, 1); v.c = 0; return v; }",
        "main", "vs_6_6", &[],
    ).unwrap();
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    // the constant in every pixel, in the left half, in none
    let waves = if runner::wave32_supported() == Ok(true) { &[true, false][..] } else { &[true][..] };
    for (wave64, cut) in waves.iter().flat_map(|&w| [1e9f32, 16.0, -1.0].map(|c| (w, c))) {
        let (mov, wqm, and, andn2) = if wave64 { ("S_MOV_B64", "S_WQM_B64", "S_AND_B64", "S_ANDN2_B64") } else { ("S_MOV_B32", "S_WQM_B32", "S_AND_B32", "S_ANDN2_B32") };
        let code = prog(&[
            (mov, "ENC_SOP1", &[("SDST", 28), ("SSRC0", 126)], None),
            (wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 14), ("SRC0", 255), ("VSRC1", 2)], Some((1.0f32 / 32.0).to_bits())),
            ("V_MUL_F32", "ENC_VOP2", &[("VDST", 15), ("SRC0", 255), ("VSRC1", 3)], Some((1.0f32 / 32.0).to_bits())),
            (mov, "ENC_SOP1", &[("SDST", 30), ("SSRC0", 126)], None),
            ("V_CMPX_GT_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 2)], Some(cut.to_bits())),
            ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 1)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 242)], None),
            (andn2, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 30), ("SSRC1", 126)], None),
            ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),
            ("IMAGE_SAMPLE", "ENC_MIMG", &[("VDATA", 6), ("VADDR", 14), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)], None),
            (mov, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 30)], None),
            (and, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 28)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 7), ("VSRC2", 8), ("VSRC3", 9), ("DONE", 1), ("VM", 1)], None),
        ]);
        let opt = Options { wave64, ..runner::options(Mode::Pixel(draw_psi())) };
        let t = translate(&code, &opt).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        let hlsl = super::super::dxc::compile(&t.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}
{}", t.hlsl));
        let o = crate::gpu::dxil::kernel::KernelOptions { wave64, split: wave64 && opt.split_wave64, mem_windows: 1, sampler_base: 0 };
        let direct = crate::gpu::dxil::kernel::translate_pixel(&code, o, &draw_psi()).expect("direct DXIL").dxil;
        for (path, ps) in [("HLSL", &hlsl), ("direct DXIL", &direct)] {
            let px = runner::draw_views(&vs, ps, &layout, &[-1.0, -1.0, -1.0, 3.0, 3.0, -1.0], 8, &sgprs, &[], std::slice::from_ref(&tex), &samplers, 32, [-1.0; 4]).unwrap();
            let want = |i: usize| if (i % 32) as f32 + 0.5 < cut { 1.0 } else { (i % 32) as f32 + 1.0 };
            let bad: Vec<(usize, usize, f32)> = (0..1024).filter(|&i| px[i][0] != want(i)).map(|i| (i % 32, i / 32, px[i][0])).collect();
            assert!(bad.is_empty(), "wave64 {wave64}, {path}, constant left of x = {cut}: {} of 1024 pixels wrong, first {:?}", bad.len(), &bad[..bad.len().min(4)]);
        }
    }
}

/// `image_sample_o` in a pixel shader, implicit LOD between two mips (trilinear): the console
/// moves each mip's texel coordinate by the offset in that mip's texels. A 4-level texture
/// (8², 4², 2², 1²; level k texel x holds 100·k + x), point min / mag, linear mip, clamp;
/// u = v = pixel centre · 2^0.25 / 8 gives LOD 0.25; offset (+1, 0).
#[test]
fn gpu_ps_image_sample_offset_implicit_lod_between_mips() {
    // S#: clamp u / v / w, point min / mag, MIP_FILTER linear (2), LOD 0..15.99, sampler 0
    implicit_lod_between_mips([2 | 2 << 3 | 2 << 6, 0xFFF << 12, 2 << 26, 0]);
}

/// The same with an aniso point (2) min / mag filter and a 4× anisotropy ratio: a nearest filter
/// with anisotropy on (what a driver writes for one), so the texels are the point filter's.
#[test]
fn gpu_ps_image_sample_with_an_aniso_point_filter_samples_points() {
    implicit_lod_between_mips([2 | 2 << 3 | 2 << 6 | 2 << 9, 0xFFF << 12, 2 << 20 | 2 << 22 | 2 << 26, 0]);
}

fn implicit_lod_between_mips(s_sharp: [u32; 4]) {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC};
    let scale = 2f32.powf(0.25) / 8.0;
    let ps = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 129)], None), // offset x +1, y 0
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 255), ("VSRC1", 2)], Some(scale.to_bits())),
        ("V_MUL_F32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 3)], Some(scale.to_bits())),
        ("IMAGE_SAMPLE_O", "ENC_MIMG", &[("VDATA", 8), ("VADDR", 4), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0x1), ("DIM", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 8), ("VSRC2", 8), ("VSRC3", 8), ("DONE", 1), ("VM", 1)], None),
    ]);
    let mut data = Vec::new();
    for k in 0..4u32 {
        let n = 8 >> k;
        for _y in 0..n {
            for x in 0..n {
                data.extend_from_slice(&[(100 * k + x) as f32; 4].map(f32::to_le_bytes).concat());
            }
        }
    }
    let res = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 8,
        Height: 8,
        DepthOrArraySize: 1,
        MipLevels: 4,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 4, ..Default::default() };
    let tex = runner::ViewTexture { res, srv, data, row_bytes: 8 * 16 };
    let mut sgprs = vec![0u32; 32];
    sgprs[16..24].copy_from_slice(&tsharp(0, 77, 9));
    sgprs[24..28].copy_from_slice(&s_sharp);
    let px = draw_console_views(None, Some(&ps), &[[0.0, 0.0], [0.0, 32.0], [32.0, 0.0]], &sgprs, &[tex], &[crate::gpu::desc::sampler_d3d12(&s_sharp, false)]);
    for y in 0..16 {
        for x in 0..16 {
            let u = (x as f32 + 0.5) * scale;
            let texel = |size: f32| ((u * size).floor() + 1.0).clamp(0.0, size - 1.0);
            let want = 0.75 * texel(8.0) + 0.25 * (100.0 + texel(4.0));
            let got = px[y * 16 + x][0];
            assert!((got - want).abs() < 0.02, "pixel ({x},{y}) = {got}, expected {want}");
        }
    }
}

/// `exp mrtz` carries the sample mask in z (32-bit formats; Mesa, ac_nir_lower_ps_late.c
/// `emit_ps_mrtz_export`), or in the low half of VSRC1 when compressed (UINT16_ABGR): it goes
/// to SV_Coverage when the console's output signature has one. A depth-only PS is as before.
#[test]
fn ps_mrtz_sample_mask_writes_sv_coverage() {
    use super::super::PsInterface;
    let ps = |outputs: Vec<crate::gpu::dxbc::SigElement>, mrtz: &[(&str, u64)]| {
        let code = prog(&[
            ("EXP", "ENC_EXP", mrtz, None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None),
        ]);
        let psi = PsInterface { inputs: vec![], outputs, input_ena: 0x2, attrs: None };
        let pt = translate(&code, &Options { mode: Mode::Pixel(psi), wave64: true, ..Default::default() }).unwrap();
        assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl));
        }
        pt.hlsl
    };
    let target = el("SV_Target", 0, 64, 3, 0, 0xF);
    let h = ps(vec![target.clone(), el("SV_Coverage", 0, 66, 1, 0xFFFF_FFFF, 1)], &[("TGT", 8), ("EN", 0x4), ("VSRC2", 5)]);
    assert!(h.contains("    uint ucl_mask : SV_Coverage;\n") && h.contains("    xo.ucl_mask = 0xFFFFFFFFu;\n") && h.contains("xo.ucl_mask = v5;"), "{h}");
    // compressed: the mask in VSRC1 [15:0] (EN 0xC)
    let h = ps(vec![target.clone(), el("SV_Coverage", 0, 66, 1, 0xFFFF_FFFF, 1)], &[("TGT", 8), ("EN", 0xC), ("COMPR", 1), ("VSRC0", 6), ("VSRC1", 5)]);
    assert!(h.contains("    xo.ucl_mask = 0xFFFFFFFFu;\n") && h.contains("xo.ucl_mask = (v5 & 0xFFFFu);"), "{h}");
    // SV_Coverage in the signature, but mrtz does not enable the mask channel: do not declare it (would zero every sample)
    let h = ps(vec![target.clone(), el("SV_Depth", 0, 65, 3, 0xFFFF_FFFF, 1), el("SV_Coverage", 0, 66, 1, 0xFFFF_FFFF, 1)], &[("TGT", 8), ("EN", 0x1), ("VSRC0", 4)]);
    assert!(!h.contains("SV_Coverage") && !h.contains("ucl_mask"), "{h}");
    // coverage-only PS: UclOut has SV_Coverage and does not need the dummy target
    let h = ps(vec![el("SV_Coverage", 0, 66, 1, 0xFFFF_FFFF, 1)], &[("TGT", 8), ("EN", 0x4), ("VSRC2", 5)]);
    assert!(h.contains("    uint ucl_mask : SV_Coverage;\n") && !h.contains("ucl_unused"), "{h}");
    // no SV_Coverage in the signature: nothing written
    let h = ps(vec![target.clone()], &[("TGT", 8), ("EN", 0x4), ("VSRC2", 5)]);
    assert!(!h.contains("SV_Coverage") && !h.contains("ucl_mask"), "{h}");
    // depth only: the interface and the depth write of before
    let h = ps(vec![target, el("SV_Depth", 0, 65, 3, 0xFFFF_FFFF, 1)], &[("TGT", 8), ("EN", 0x1), ("VSRC0", 4)]);
    assert!(h.contains("struct UclOut {\n    float4 t0 : SV_Target0;\n    float ucl_depth : SV_Depth;\n};\n"), "{h}");
    assert!(h.contains("{ xo.ucl_depth = asfloat(v4); }") && !h.contains("ucl_mask"), "{h}");
}

#[test]
fn ps_interp_p0_preserves_bits_and_p2_converts_to_float() {
    use super::super::PsInterface;
    let ps_code = prog(&[
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 2), ("ATTR", 1), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 1), ("ATTRCHAN", 1)], None),
        ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", 2), ("ATTRCHAN", 0)], None),
        ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 8), ("VSRC", 2), ("ATTR", 3), ("ATTRCHAN", 0)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let psi = PsInterface {
        inputs: vec![
            el("SV_Position", 0, 1, 3, 0, 0xF),
            el("TEXCOORD", 0, 0, 3, 1, 0xF), // float4
            el("TEXCOORD", 1, 0, 1, 2, 0xF), // uint4
            el("TEXCOORD", 2, 0, 2, 3, 0xF), // int4
            el("TEXCOORD", 3, 0, 3, 4, 0xF), // flat float4
        ],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let pt = translate(&ps_code, &Options { mode: Mode::Pixel(psi), wave64: true, ..Default::default() }).unwrap();
    assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
    for read in ["asuint((float)xi.a0[0])", "asuint(xi.a1[0])", "asuint((float)xi.a1[1])", "asuint(xi.a2[0])", "asuint(xi.a3[0])"] {
        assert!(pt.hlsl.contains(read), "{read}:\n{}", pt.hlsl);
    }
    if super::super::dxc::location().is_ok() {
        super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl));
    }
}

/// The ancillary VGPR (SPI_PS_INPUT_ENA bit 13) holds the sample index in [11:8];
/// POS_FIXED_PT (bit 15) the integer pixel x in [15:0] and y in [31:16]. Each starts from its
/// SV_ value, and SV_SampleIndex (which makes the PC PS run per sample) is declared only when
/// the console's input signature has it.
#[test]
fn ps_ancillary_and_pos_fixed_vgprs() {
    use super::super::PsInterface;
    let ps = |ena: u32, inputs: Vec<crate::gpu::dxbc::SigElement>, src: u64| {
        let code = prog(&[
            ("V_BFE_U32", "ENC_VOP3", &[("VDST", 3), ("SRC0", V + src), ("SRC1", 136), ("SRC2", 132)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 1), ("VSRC0", 3), ("DONE", 1), ("VM", 1)], None),
        ]);
        let psi = PsInterface { inputs, outputs: vec![el("SV_Target", 0, 64, 1, 0, 0xF)], input_ena: ena, attrs: None };
        let pt = translate(&code, &Options { mode: Mode::Pixel(psi), wave64: true, ..Default::default() }).unwrap();
        assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
        if super::super::dxc::location().is_ok() {
            super::super::dxc::compile(&pt.hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{}", pt.hlsl));
        }
        pt.hlsl
    };
    // sample index (and render-target array index) in the ancillary VGPR v2
    let h = ps(0x2002, vec![el("SV_SampleIndex", 0, 10, 1, 0, 1)], 2);
    assert!(h.contains("uint ucl_si : SV_SampleIndex;") && !h.contains("uint v2 = 0u;"), "{h}");
    assert!(h.contains("uint v2 = ((xi.ucl_si & 0xFu) << 8);"), "{h}");
    // SV_RenderTargetArrayIndex links to an output of the stage before, which the translated
    // VS / GS do not write (`ranked` drops it): it stays undeclared, its bits 0
    let h = ps(0x2002, vec![el("SV_SampleIndex", 0, 10, 1, 0, 1), el("SV_RenderTargetArrayIndex", 0, 4, 1, 1, 1)], 2);
    assert!(h.contains("uint v2 = ((xi.ucl_si & 0xFu) << 8);") && !h.contains("SV_RenderTargetArrayIndex"), "{h}");
    // the ancillary VGPR without either in the signature: no per-sample PS
    let h = ps(0x2002, vec![], 2);
    assert!(h.contains("uint v2 = 0u;") && !h.contains("SV_SampleIndex"), "{h}");
    // POS_FIXED_PT in v2, from SV_Position
    let h = ps(0x8002, vec![], 2);
    assert!(h.contains("uint v2 = ((uint)xi.ucl_pos.x & 0xFFFFu) | ((uint)xi.ucl_pos.y << 16);"), "{h}");
    // neither: the interface and start values are those of before
    let h = ps(0x0302, vec![el("SV_Position", 0, 1, 3, 0, 0xF)], 2);
    assert!(h.contains("struct UclIn {\n    float4 ucl_pos : SV_Position;\n};\nstruct UclOut {\n    uint4 t0 : SV_Target0;\n};\n"), "{h}");
    assert!(h.contains("uint v2 = asuint(xi.ucl_pos.x);") && h.contains("uint v3 = asuint(xi.ucl_pos.y);") && h.contains("uint v0 = 0u;"), "{h}");
}

/// The list loop of a retail volumetric light PS – a wave32 program under `s_wqm`: per-lane
/// mask words OR-reduced over the wave (`s_or_saveexec -1`, dpp8 x3, dpp,
/// permlanex16, `v_readlane 0`), then a bit loop whose state is written back per lane (`v_mov`)
/// and read with `v_readfirstlane`: `s_ff1`, `1 << (n & 31)`, xor, `s_cmp_eq` / `s_cbranch_scc0`.
/// Exports (iterations, the wave's OR, the pixel's own word, 1).
fn list_loop_ps() -> super::super::Translation {
    use super::super::PsInterface;
    let raw = |b: &[u8]| b.to_vec();
    let head = [
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)], None),
        ins("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
        ins("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 2)], None),
        ins("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 6), ("SRC0", V + 3)], None),
        ins("V_AND_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 135), ("VSRC1", 5)], None),
        ins("V_AND_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 135), ("VSRC1", 6)], None),
        ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 136), ("VSRC1", 6)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 129)], None),
        ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 5), ("VSRC1", 11)], None),
        ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 7), ("SRC0", V + 6), ("VSRC1", 11)], None),
        ins("V_OR_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", V + 7), ("VSRC1", 4)], None),
        // the console's wave OR of v4 over the live lanes, into s3
        ins("S_OR_SAVEEXEC_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 193)], None),
        ins("S_AND_B32", "ENC_SOP2", &[("SDST", 3), ("SSRC0", 20), ("SSRC1", 1)], None),
        ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 128), ("SRC1", V + 4), ("SRC2", 3)], None),
        raw(&[0xe9, 0x00, 0x00, 0x38, 0x00, 0xc1, 0x54, 0xde]), // v_or_b32_dpp8 v0, v0, v0
        raw(&[0xe9, 0x00, 0x00, 0x38, 0x00, 0x12, 0x60, 0x93]),
        raw(&[0xe9, 0x00, 0x00, 0x38, 0x00, 0x24, 0x09, 0x00]),
        raw(&[0xfa, 0x00, 0x00, 0x38, 0x00, 0x40, 0x09, 0xff]), // v_or_b32_dpp v0, v0, v0
        raw(&[0x01, 0x00, 0x78, 0xd7, 0x00, 0x01, 0x01, 0x02]), // v_permlanex16_b32 v1, v0, 0, 0
        raw(&[0x01, 0x01, 0x00, 0x38]),                         // v_or_b32 v0, v1, v0
        raw(&[0x03, 0x00, 0x60, 0xd7, 0x00, 0x01, 0x01, 0x00]), // v_readlane_b32 s3, v0, 0
        raw(&[0x01, 0x03, 0xfe, 0xbe]),                         // s_mov_b32 exec_lo, s1
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None),
        ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 3), ("SSRC1", 128)], None),
    ]
    .concat();
    let body = [
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 8)], None),
        ins("S_FF1_I32_B32", "ENC_SOP1", &[("SDST", 5), ("SSRC0", 4)], None),
        ins("S_AND_B32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 5), ("SSRC1", 159)], None),
        ins("S_LSHL_B32", "ENC_SOP2", &[("SDST", 5), ("SSRC0", 129), ("SSRC1", 12)], None),
        ins("S_XOR_B32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 5), ("SSRC1", 4)], None),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
        ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 5)], None),
    ]
    .concat();
    let tail = [
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 8)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 3)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 12), ("SRC0", V + 12)], None),
        ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 13), ("SRC0", V + 4)], None),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 242)], None),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 12), ("VSRC2", 13), ("VSRC3", 11), ("DONE", 1), ("VM", 1)], None),
    ]
    .concat();
    // head; scc1 → tail; v8 = s3; branch over the write-back; L: v8 = s1; body; scc0 → L; tail
    let mut code = head;
    let skip_all = (4 + 4 + 4 + body.len() + 4) / 4; // v_mov, s_branch, v_mov, body, s_cbranch
    code.extend(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", skip_all as u64)], None));
    code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 3)], None));
    code.extend(ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 1)], None));
    code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 1)], None));
    code.extend(&body);
    let back = (-((4 + body.len() as i64 + 4) / 4)) as u16 as u64;
    code.extend(ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", back)], None));
    code.extend(tail);
    code.extend(ins("S_ENDPGM", "ENC_SOPP", &[], None));
    let psi = PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None };
    translate(&code, &Options { mode: Mode::Pixel(psi), wave64: false, ..Default::default() }).unwrap()
}

/// `list_loop_ps` drawn on two triangles sharing a diagonal: every pixel's bit loop runs
/// popcount(wave OR) times (at most 16), never to the loop budget. The waves on the diagonal start
/// with helper lanes; `v_readfirstlane` read the first of them, whose registers an RDNA2 driver
/// gives as 0 once a wave op ran in the loop, and the loop never saw its state change.
#[test]
fn gpu_ps_readfirstlane_loop_on_a_primitive_edge_ends() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    let vs = super::super::dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
    let pt = list_loop_ps();
    assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
    // the fourth channel: the hardware wave's lane count
    let hlsl = pt.hlsl.replacen("    if (!ucl_live) discard;", "    xo.t0[3] = (float)WaveGetLaneCount();\n    if (!ucl_live) discard;", 1);
    let ps = super::super::dxc::compile(&hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{hlsl}"));
    let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    let size = 32usize;
    let px = runner::draw(&vs, &ps, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
    let lanes: std::collections::BTreeSet<u32> = px.iter().map(|p| p[3] as u32).collect();
    let bad: Vec<(usize, usize, [f32; 4])> = (0..size * size)
        .filter(|&i| {
            let p = px[i];
            let (it, or, own) = (p[0] as u32, p[1] as u32, p[2] as u32);
            own.count_ones() != 2 || or & own != own || it != or.count_ones() || it > 16
        })
        .map(|i| (i % size, i / size, px[i]))
        .collect();
    let max_it = px.iter().map(|p| p[0] as u32).max().unwrap_or(0);
    println!("{:?}: lane counts {lanes:?}; most iterations {max_it}; {} of {} pixels wrong, first {:?}", runner::adapter(), bad.len(), size * size, bad.iter().take(8).collect::<Vec<_>>());
    assert!(bad.is_empty(), "{} pixels wrong (iterations, wave OR, own word, lane count), first {:?}", bad.len(), &bad[..bad.len().min(8)]);
}

/// A wave32 pixel program under `s_wqm` with the march loop of a retail volumetric PS after
/// another loop: every lane counts steps in a vector register, and the loop goes on as long as
/// a lane of the mask taken from EXEC has not reached 6 (`v_cmp_le_f32`, `s_andn2 mask, mask,
/// vcc`, `s_cbranch_scc1`). Exports (passes of the march, the lane's steps, 1, 1).
fn mask_loop_ps() -> super::super::Translation {
    use super::super::PsInterface;
    let before = [
        ins("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 5), ("SRC0", V + 2)], None),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 9), ("SSRC1", 129)], None),
        ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 130)], None),
    ]
    .concat();
    let march = [
        ins("V_ADD_F32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 242), ("VSRC1", 9)], None),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
        ins("V_CMP_LE_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 9)], Some(0x40C0_0000)),
        ins("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 106)], None),
    ]
    .concat();
    let back = |body: &[u8]| (-((body.len() as i64 + 4) / 4)) as u16 as u64;
    let mut code = [
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)], None),
        ins("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 128)], None),
    ]
    .concat();
    code.extend(&before);
    code.extend(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back(&before))], None));
    code.extend(ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)], None));
    code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None));
    code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 126)], None));
    code.extend(&march);
    code.extend(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back(&march))], None));
    code.extend(
        [
            ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
            ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 8)], None),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 242)], None),
            ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 9), ("VSRC2", 11), ("VSRC3", 11), ("DONE", 1), ("VM", 1)], None),
            ins("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat(),
    );
    let psi = PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None };
    translate(&code, &Options { mode: Mode::Pixel(psi), wave64: false, ..Default::default() }).unwrap()
}

/// Draws `mask_loop_ps` on two triangles sharing a diagonal (helper lanes along it): the march
/// ends after its 6 passes in every pixel. A helper lane's steps cannot be read from the second
/// pass on with an RDNA2 driver, its bit stayed in the mask and the loop ran to the loop budget
/// (`mask_live` in the prelude).
#[test]
fn gpu_ps_mask_loop_on_a_primitive_edge_ends() {
    if !gpu_ready() {
        return;
    }
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
    let vs = super::super::dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
    let pt = mask_loop_ps();
    assert!(pt.complete(), "{:?}\n{}", pt.unsupported_why, pt.hlsl);
    assert!(pt.hlsl.contains("scc = (uint)(mask_live("), "{}", pt.hlsl);
    // the fourth channel: the hardware wave's lane count
    let hlsl = pt.hlsl.replacen("    if (!ucl_live) discard;", "    xo.t0[3] = (float)WaveGetLaneCount();\n    if (!ucl_live) discard;", 1);
    let ps = super::super::dxc::compile(&hlsl, "main", "ps_6_6", &[]).unwrap_or_else(|e| panic!("{e}\n{hlsl}"));
    let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
    let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
    let size = 32usize;
    let px = runner::draw(&vs, &ps, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
    let lanes: std::collections::BTreeSet<u32> = px.iter().map(|p| p[3] as u32).collect();
    let bad: Vec<(usize, usize, [f32; 4])> = (0..size * size).filter(|&i| px[i][0] != 6.0 || px[i][1] != 6.0).map(|i| (i % size, i / size, px[i])).collect();
    println!("{:?}: lane counts {lanes:?}; {} of {} pixels wrong, first {:?}", runner::adapter(), bad.len(), size * size, bad.iter().take(8).collect::<Vec<_>>());
    assert!(bad.is_empty(), "{} pixels wrong (passes, steps, 1, lane count), first {:?}", bad.len(), &bad[..bad.len().min(8)]);
}

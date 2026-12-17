#![cfg(feature = "t-recomp")]
//! Instruction semantics checked on the real GPU: small RDNA2 programs are assembled,
//! recompiled to HLSL, compiled with DXC and run as kernels. Skipped (with a note) when
//! there is no D3D12 GPU with SM 6.6 + wave64 or no DXC. Tests that use `gpu_waves` also run
//! as wave32 programs, and only need a GPU and DXC.

use super::runner::{self, KernelState};
use super::{translate, Mode, Options};
use crate::gpu::rdna2::encode;

mod atomics;
mod buffers;
mod bvh;
mod dispatch;
mod float64;
mod geometry;
mod graphics;
mod images;
mod isa_probes;
mod lds;
mod memory_windows;
mod mesh;
mod rounding;
mod scalar;
mod spills;
mod split_wave64;
mod structure;
mod surveys;
mod vector;
mod vector16;

/// A GPU and DXC for the instruction tests. Wave64 programs run natively where the adapter
/// has 64-lane waves and in the split form (`runner::options`) where it has only 32 (an
/// adapter with neither, such as WARP, skips).
fn gpu_ready() -> bool {
    match (runner::adapter(), runner::wave64_programs_supported(), super::dxc::location()) {
        (Ok(_), Ok(true), Ok(_)) => true,
        (a, w, d) => {
            println!("GPU/DXC unavailable – skipping ({:?} / {:?} / {:?})", a.as_ref().err(), w.as_ref().ok(), d.as_ref().err());
            runner::skip_test(if a.is_err() || w.is_err() { "no GPU" } else if d.is_err() { "no DXC" } else { "no wave64" });
            false
        }
    }
}

/// `o` for a program run on this adapter (the split wave64 form where it is needed).
fn on_gpu(o: Options) -> Options {
    Options { split_wave64: runner::split_for(&o.mode), ..o }
}

/// `runner::mesh_draw` needs mesh shaders (not every adapter with wave64 has them).
fn mesh_ready() -> bool {
    match runner::mesh_shaders_supported() {
        Ok(true) => true,
        r => {
            println!("GPU without mesh shaders – skipping ({r:?})");
            runner::skip_test(if r.is_err() { "no GPU" } else { "no mesh shaders" });
            false
        }
    }
}

/// The wave sizes a per-lane test runs in, as the `wave64` option: true where the GPU has
/// wave64, and false on every GPU, so the test also runs on NVIDIA. Empty without a GPU or DXC.
fn gpu_waves() -> Vec<bool> {
    if !gpu_ready() {
        return Vec::new();
    }
    if runner::wave64_supported() == Ok(true) { vec![true, false] } else { vec![false] }
}

/// A kernel compiled as a wave64 or wave32 program, and the code as memory from address 0,
/// where `runner::run_program` puts it.
fn kernel_wave(code: &[u8], wave64: bool) -> (Vec<u8>, Vec<u32>) {
    let mem = code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if runner::direct_dxil() {
        return (runner::direct_kernel(code, wave64).unwrap(), mem);
    }
    let t = translate(code, &Options { wave64, ..Default::default() }).unwrap();
    assert!(t.complete(), "{:?}", t.unsupported_why);
    let dxil = super::dxc::compile(&t.hlsl, "main", "cs_6_6", &[]).unwrap();
    (dxil, code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// `UCL_DIRECT_DXIL=1`: the direct DXIL translator's kernel for a kernel-mode program with
/// one memory window (else `hlsl`, the HLSL path's container).
fn direct_enabled(opt: &Options) -> bool {
    runner::direct_dxil() && opt.mem_windows <= 4 && (opt.hw_wave == 0 || (opt.hw_wave == 32 && !opt.wave64))
}

/// Direct-DXIL refusals the runtime answers with the HLSL path (`dxil::lower`'s s_barrier,
/// `kernel` / `lower_dxil`'s split wave64 LDS): a test takes the HLSL form there, as the runtime.
fn routed_to_hlsl(e: &str) -> bool {
    e.contains("s_barrier in a group of several hardware waves") || e.contains("split wave64 LDS access needs the HLSL path")
}

fn direct_or(code: &[u8], opt: &Options, hlsl: Vec<u8>) -> Vec<u8> {
    use crate::gpu::dxil::kernel::{translate, translate_compute, KernelOptions};
    if !direct_enabled(opt) {
        return hlsl;
    }
    let split = opt.wave64 && (opt.split_wave64 || runner::split_wave64());
    // heap windows: `HEAP_WINDOWS` in the count, as `pso::mem_windows` passes it
    let mem_windows = if opt.heap_windows && opt.mem_windows > 1 { opt.mem_windows | super::HEAP_WINDOWS } else { opt.mem_windows };
    let o = KernelOptions { wave64: opt.wave64, split, mem_windows, sampler_base: opt.static_sampler_base };
    match &opt.mode {
        Mode::Kernel => match translate(code, o) {
            Ok(dxil) => dxil,
            Err(e) if routed_to_hlsl(&e) => hlsl,
            Err(e) => panic!("direct DXIL: {e}"),
        },
        // (what the runtime leaves to the HLSL path: `routed_to_hlsl`)
        Mode::Compute(cs) => match translate_compute(code, o, cs) {
            Ok(k) => k.dxil,
            Err(e) if routed_to_hlsl(&e) => hlsl,
            Err(e) => panic!("direct DXIL: {e}"),
        },
        Mode::Mesh(ms) => match crate::gpu::dxil::kernel::translate_mesh(code, o, ms) {
            Ok(k) => k.dxil,
            Err(e) if routed_to_hlsl(&e) => hlsl,
            Err(e) => panic!("direct DXIL: {e}"),
        },
        Mode::Vertex(vs) => crate::gpu::dxil::kernel::translate_vertex(code, o, vs).unwrap_or_else(|e| panic!("direct DXIL: {e}")).dxil,
        Mode::Pixel(ps) => crate::gpu::dxil::kernel::translate_pixel(code, o, ps).unwrap_or_else(|e| panic!("direct DXIL: {e}")).dxil,
        _ => hlsl,
    }
}

/// `UCL_DIRECT_DXIL=1`: a kernel-mode program the HLSL path only compiles must also go
/// through the direct DXIL translator (and its validator check).
fn direct_check(code: &[u8], opt: &Options) {
    let _ = direct_or(code, opt, Vec::new());
}

/// `runner::run_program` as a wave64 or wave32 program, with the number of lanes that ran.
fn run_wave(code: &[u8], st: &KernelState, wave64: bool) -> (runner::KernelResult, usize) {
    let (dxil, mem) = kernel_wave(code, wave64);
    (runner::run(&dxil, st, &mem).unwrap(), if wave64 { 64 } else { 32 })
}

/// Assemble a program from (name, encoding, fields, literal).
fn prog(list: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
    let mut v = Vec::new();
    for (n, e, f, l) in list {
        v.extend(encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}")));
    }
    v.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    v
}

const V: u64 = 256; // VALU source code of v0

fn f(x: f32) -> u32 {
    x.to_bits()
}

fn pair(v: &[u32], i: usize) -> f64 {
    f64::from_bits(v[i] as u64 | (v[i + 1] as u64) << 32)
}

fn el(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> crate::gpu::dxbc::SigElement {
    crate::gpu::dxbc::SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
}

/// One instruction (programs built in loops).
fn ins(name: &str, enc: &str, fields: &[(&str, u64)], lit: Option<u32>) -> Vec<u8> {
    encode(name, enc, fields, lit).unwrap_or_else(|x| panic!("{name}: {x}"))
}

/// A program from instructions, ending in `s_endpgm`.
fn program_of(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut v: Vec<u8> = parts.concat();
    v.extend(ins("S_ENDPGM", "ENC_SOPP", &[], None));
    v
}

/// The pixel interface of `gpu_graphics_vs_ps_draw`: v0 / v1 = i / j, v2 / v3 = pixel centre
/// x / y, attribute 0 = COLOR.
fn draw_psi() -> super::PsInterface {
    super::PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    }
}

/// The vertex interface of `gpu_graphics_vs_ps_draw`: POSITION in v4 / v5, COLOR in v8..v11;
/// exports pos0 and param0 (COLOR).
fn draw_vsi() -> super::VsInterface {
    super::VsInterface {
        inputs: vec![el("POSITION", 0, 0, 3, 0, 3), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF)],
        attr_base: 4,
        params: None,
    }
}

fn draw_passthrough_vs() -> Vec<u8> {
    prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
    ])
}

/// `draw_console` with initial SGPRs and textures / samplers (see `runner::ViewTexture`).
fn draw_console_views(
    vs: Option<&[u8]>,
    ps: Option<&[u8]>,
    tris_px: &[[f32; 2]],
    sgprs: &[u32],
    textures: &[runner::ViewTexture],
    samplers: &[windows::Win32::Graphics::Direct3D12::D3D12_SAMPLER_DESC],
) -> Vec<[f32; 4]> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32_FLOAT};
    let pass_vs = draw_passthrough_vs();
    let pass_ps = prog(&[
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 2)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 2)], None),
        ("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 0), ("ATTR", 0), ("ATTRCHAN", 3)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 3)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let compile = |code: &[u8], mode: Mode, profile: &str| {
        let t = translate(code, &runner::options(mode)).unwrap();
        assert!(t.complete(), "{:?}", t.unsupported_why);
        super::dxc::compile(&t.hlsl, "main", profile, &[]).unwrap_or_else(|e| panic!("{e}\n{}", t.hlsl))
    };
    let vsb = compile(vs.unwrap_or(&pass_vs), Mode::Vertex(draw_vsi()), "vs_6_6");
    let psb = compile(ps.unwrap_or(&pass_ps), Mode::Pixel(draw_psi()), "ps_6_6");
    // pixels → NDC (y down), COLOR 0
    let verts: Vec<f32> = tris_px.iter().flat_map(|p| [p[0] / 8.0 - 1.0, 1.0 - p[1] / 8.0, 0.0, 0.0, 0.0, 0.0]).collect();
    let layout = [
        runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 },
        runner::VertexElement { semantic: "COLOR", index: 0, format: DXGI_FORMAT_R32G32B32A32_FLOAT, offset: 8 },
    ];
    runner::draw_views(&vsb, &psb, &layout, &verts, 24, sgprs, &[], textures, samplers, 16, [-1.0; 4]).unwrap()
}

/// UCL image descriptor (T#, GFX10 layout): BASE_ADDRESS = SRV heap index, FORMAT, TYPE.
fn tsharp(index: u32, format: u32, ty: u32) -> [u32; 8] {
    [index, format << 20, 0, ty << 28, 0, 0, 0, 0]
}

/// f32 → IEEE half bits (exact for the small values used in tests).
fn half_bits(x: f32) -> u32 {
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    (b >> 16 & 0x8000) | ((e as u32) << 10) | ((b >> 13) & 0x3FF)
}

fn hwreg_imm(id: u64, offset: u64, width: u64) -> u64 {
    id | (offset << 6) | ((width - 1) << 11)
}

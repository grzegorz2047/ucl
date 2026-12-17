//! Pure-Rust built-in DXIL helper shaders emitted directly through UCL's own
//! [`Shader`] / [`GraphicsIo`] IR builder — no `d3dcompiler_47.dll`, no
//! `dxcompiler.dll`, and no `dxil.dll` required at run time on SM 6.6 devices.
//!
//! Controlled by `UCL_BUILTIN_SHADERS`:
//! - unset / `1` / `on` / `true` (default): use pure-Rust built-in DXIL on SM 6.6 devices.
//! - `0` / `off` / `false`: opt out and fall back to runtime `d3dcompiler_47.dll`
//!   (loaded dynamically via `LoadLibraryW`) or `dxcompiler.dll`.

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::gpu::dxil::container::Stage;
use crate::gpu::dxil::graphics::{CompType, GraphicsIo, SemKind, SigElement, StageInfo, Topology};
use crate::gpu::dxil::module::{BinOp, CastOp, Pred};
use crate::gpu::dxil::ops::{AtomicOp, CompType as OpsComp, TexKind};
use crate::gpu::dxil::shader::Shader;

/// Parse `UCL_BUILTIN_SHADERS`: enabled by default; `0` / `off` / `false`
/// (case-insensitive, trimmed) disables built-in pure-Rust shaders.
pub fn parse_enabled(val: Option<&str>) -> bool {
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    !(raw.eq_ignore_ascii_case("0")
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("false"))
}

/// Whether built-in pure-Rust DXIL shaders are enabled (default `true`;
/// set `UCL_BUILTIN_SHADERS=0` to opt out).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("UCL_BUILTIN_SHADERS").ok().as_deref()))
}

/// Pure evaluator for a `CheckFeatureSupport(SHADER_MODEL)` result against SM 6.6.
fn sm66_from_check(ok: bool, highest_sm: i32) -> bool {
    ok && highest_sm >= windows::Win32::Graphics::Direct3D12::D3D_SHADER_MODEL_6_6.0
}

/// Pure gate combining the `UCL_BUILTIN_SHADERS` kill switch and SM 6.6 capability.
fn should_use_builtin(enabled: bool, sm66: bool) -> bool {
    enabled && sm66
}

/// True if `dev` reports at least Shader Model 6.6 (required for built-in SM 6.6 DXIL).
///
/// # Safety
/// `dev` must be a valid live `ID3D12Device`.
pub unsafe fn device_supports_sm66(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_SHADER_MODEL, D3D12_FEATURE_SHADER_MODEL, D3D_SHADER_MODEL_6_6,
    };
    let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    let ok = dev
        .CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&mut sm as *mut D3D12_FEATURE_DATA_SHADER_MODEL).cast(),
            std::mem::size_of_val(&sm) as u32,
        )
        .is_ok();
    sm66_from_check(ok, sm.HighestShaderModel.0)
}

/// True when built-in SM 6.6 DXIL shaders should be used for `dev`.
///
/// # Safety
/// `dev` must be a valid live `ID3D12Device`.
pub unsafe fn use_for_device(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> bool {
    should_use_builtin(enabled(), device_supports_sm66(dev))
}

type D3DCompileFn = unsafe extern "system" fn(
    *const c_void,
    usize,
    *const u8,
    *const c_void,
    *const c_void,
    *const u8,
    *const u8,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

/// Pure check of `D3DCompile`'s `(HRESULT, ppCode)` output before adopting the COM blob.
fn fxc_hr_ok(hr: i32, raw_blob: *const c_void) -> bool {
    hr >= 0 && !raw_blob.is_null()
}

/// Dynamically load `D3DCompile` from `d3dcompiler_47.dll` on demand so `ucl.exe`
/// carries no static PE import on `d3dcompiler_47.dll`.
///
/// Only invoked when `UCL_BUILTIN_SHADERS=0`, on pre-SM-6.6 devices that require
/// SM 5.0 fallback bytecode, or by FXC-specific test helpers.
pub fn compile_fxc_dynamic(src: &str, target: &str) -> Option<Vec<u8>> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    static FN: OnceLock<Option<D3DCompileFn>> = OnceLock::new();
    let f = (*FN.get_or_init(|| unsafe {
        let dll = crate::util::wide("d3dcompiler_47.dll");
        let h = LoadLibraryW(dll.as_ptr());
        if h.is_null() {
            return None;
        }
        GetProcAddress(h, b"D3DCompile\0".as_ptr())
            .map(|p| std::mem::transmute::<usize, D3DCompileFn>(p as usize))
    }))?;

    let mut target_z = Vec::with_capacity(target.len() + 1);
    target_z.extend_from_slice(target.as_bytes());
    target_z.push(0);
    let mut raw_blob: *mut c_void = std::ptr::null_mut();
    // SAFETY: `src` is readable for `src.len()` bytes; `b"main\0"` and `target_z`
    // are NUL-terminated ASCII strings; `raw_blob` receives an owned `ID3DBlob` on success.
    let hr = unsafe {
        f(
            src.as_ptr().cast(),
            src.len(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            b"main\0".as_ptr(),
            target_z.as_ptr(),
            0,
            0,
            &mut raw_blob,
            std::ptr::null_mut(),
        )
    };
    if !fxc_hr_ok(hr, raw_blob) {
        return None;
    }
    // SAFETY: `D3DCompile` returned `hr >= 0` with a valid COM `ID3DBlob` pointer.
    unsafe {
        let blob = ID3DBlob::from_raw(raw_blob);
        let ptr = blob.GetBufferPointer() as *const u8;
        let len = blob.GetBufferSize();
        if ptr.is_null() || len == 0 {
            return None;
        }
        Some(std::slice::from_raw_parts(ptr, len).to_vec())
    }
}

// ------------------------------------------------------------------ fallback / stand-in shaders

/// Stand-in compute shader: `[numthreads(1, 1, 1)] void main() {}`.
pub fn dummy_cs() -> Result<Vec<u8>, String> {
    Shader::new(Stage::Compute, (6, 6)).try_finish([1, 1, 1], None)
}

/// Stand-in vertex shader: `float4 main() : SV_Position { return float4(0, 0, 0, 1); }`.
pub fn dummy_vs() -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Vertex, (6, 6));
    let mut io = GraphicsIo::new(Stage::Vertex);
    let pos = io.output(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
    let zero = s.m.f32c(0.0f32.to_bits());
    let one = s.m.f32c(1.0f32.to_bits());
    for (c, &v) in [zero, zero, zero, one].iter().enumerate() {
        io.store_output(&mut s, pos, 0, c as u8, v);
    }
    s.try_finish_graphics(io, StageInfo::Vertex)
}

/// Stand-in pixel shader: `float4 main() : SV_Target { return float4(1, 0, 1, 1); }`.
pub fn dummy_ps() -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Pixel, (6, 6));
    let mut io = GraphicsIo::new(Stage::Pixel);
    let tgt = io.output(SigElement::new("SV_Target", 0, SemKind::Target, CompType::F32, 4));
    let zero = s.m.f32c(0.0f32.to_bits());
    let one = s.m.f32c(1.0f32.to_bits());
    for (c, &v) in [one, zero, one, one].iter().enumerate() {
        io.store_output(&mut s, tgt, 0, c as u8, v);
    }
    s.try_finish_graphics(io, StageInfo::Pixel { early_depth_stencil: false })
}

/// Trivial no-output pixel shader (`UCL_TWO_PASS_TRIVIAL_PS=1`):
/// `void main(float4 p : SV_Position) {}`.
pub fn trivial_ps() -> Result<Vec<u8>, String> {
    let s = Shader::new(Stage::Pixel, (6, 6));
    let mut io = GraphicsIo::new(Stage::Pixel);
    let _pos = io.input(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
    s.try_finish_graphics(io, StageInfo::Pixel { early_depth_stencil: false })
}

fn build_dummy_ms() -> (Shader, GraphicsIo) {
    let mut s = Shader::new(Stage::Mesh, (6, 6));
    let mut io = GraphicsIo::new(Stage::Mesh);
    let pos = io.output(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
    let gx = s.group_id(0);
    let lim = s.m.i32c(0x7FFF_FFFF);
    let zero = s.m.i32c(0);
    let one = s.m.i32c(1);
    let lt = s.m.cmp(Pred::ULt, gx, lim);
    let n = s.m.select(lt, zero, one);
    io.set_mesh_output_counts(&mut s, n, n);
    let f0 = s.m.f32c(0.0f32.to_bits());
    let f1 = s.m.f32c(1.0f32.to_bits());
    for (c, &v) in [f0, f0, f0, f1].iter().enumerate() {
        io.store_vertex_output(&mut s, pos, 0, c as u8, v, zero);
    }
    io.emit_indices(&mut s, zero, &[zero, zero, zero]);
    (s, io)
}

/// Stand-in mesh shader: emits 0 vertices/primitives for every real dispatch (`g.x < 2^31`)
/// behind a runtime group-ID test so the validator sees every output written without ever
/// emitting even a degenerate triangle on RADV.
pub fn dummy_ms() -> Result<Vec<u8>, String> {
    let (s, io) = build_dummy_ms();
    let info = StageInfo::Mesh {
        numthreads: [1, 1, 1],
        max_vertices: 1,
        max_primitives: 1,
        topology: Topology::Triangle,
        payload_bytes: 0,
    };
    s.try_finish_graphics(io, info)
}

// ------------------------------------------------------------------ runtime helper shaders

/// AMD GPU keep-awake heartbeat compute shader (`gpu_awake.rs`):
/// 64 threads running a 400,000-step LCG and storing 1 uint each to root UAV `u0`.
pub fn gpu_awake_cs() -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Compute, (6, 6));
    let dst = s.raw_uav(0, 0);
    let tid = s.thread_id(0);
    let seed = s.m.i32c(0x9e37_79b9);
    let x0 = s.m.bin(BinOp::Xor, tid, seed);
    let zero = s.m.i32c(0);
    let one = s.m.i32c(1);
    let two = s.m.i32c(2);
    let iters = s.m.i32c(400_000);
    let mul_k = s.m.i32c(1_664_525);
    let add_k = s.m.i32c(1_013_904_223);
    let i32_ty = s.m.i32();

    let entry = s.m.current_block();
    let loop_bb = s.m.new_block();
    let exit_bb = s.m.new_block();
    s.m.br(loop_bb);

    s.m.set_block(loop_bb);
    let i_phi = s.m.phi(i32_ty);
    let x_phi = s.m.phi(i32_ty);
    let x_mul = s.m.bin(BinOp::Mul, x_phi, mul_k);
    let x_next = s.m.bin(BinOp::Add, x_mul, add_k);
    let i_next = s.m.bin(BinOp::Add, i_phi, one);
    let cont = s.m.cmp(Pred::ULt, i_next, iters);
    s.m.cond_br(cont, loop_bb, exit_bb);

    s.m.add_incoming(i_phi, zero, entry);
    s.m.add_incoming(i_phi, i_next, loop_bb);
    s.m.add_incoming(x_phi, x0, entry);
    s.m.add_incoming(x_phi, x_next, loop_bb);

    s.m.set_block(exit_bb);
    let off = s.m.bin(BinOp::Shl, tid, two);
    s.raw_store(dst, off, &[x_next]);
    s.try_finish([64, 1, 1], None)
}

/// Fullscreen triangle vertex shader for `present.rs::Compositor`:
/// root constants `b0` (`float4 uv_rect`), `SV_VertexID` -> `SV_Position` + `TEXCOORD0`.
pub fn present_blit_vs() -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Vertex, (6, 6));
    let mut io = GraphicsIo::new(Stage::Vertex);
    let rect = s.cbv(0, 0, 16);
    let vid = io.input(SigElement::new("SV_VertexID", 0, SemKind::VertexId, CompType::U32, 1));
    let opos = io.output(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
    let ouv = io.output(SigElement::user("TEXCOORD", 0, CompType::F32, 2));

    let id = io.load_input(&mut s, vid, 0, 0);
    let i32_ty = s.m.i32();
    let f32_ty = s.m.f32();
    let zero_i = s.m.i32c(0);
    let one_i = s.m.i32c(1);
    let two_i = s.m.i32c(2);
    let bit0 = s.m.bin(BinOp::And, id, one_i);
    let bit1 = s.m.bin(BinOp::And, id, two_i);
    let b0 = s.m.cmp(Pred::Ne, bit0, zero_i);
    let b1 = s.m.cmp(Pred::Ne, bit1, zero_i);

    let f0 = s.m.f32c(0.0f32.to_bits());
    let f1 = s.m.f32c(1.0f32.to_bits());
    let fm1 = s.m.f32c((-1.0f32).to_bits());
    let f2 = s.m.f32c(2.0f32.to_bits());
    let f3 = s.m.f32c(3.0f32.to_bits());
    let fm3 = s.m.f32c((-3.0f32).to_bits());

    let px = s.m.select(b0, f3, fm1);
    let py = s.m.select(b1, fm3, f1);
    let tx = s.m.select(b0, f2, f0);
    let ty = s.m.select(b1, f2, f0);

    let row = s.cbuffer_load_legacy(rect, zero_i, i32_ty);
    let u0 = s.m.bitcast(row[0], f32_ty);
    let v0 = s.m.bitcast(row[1], f32_ty);
    let u1 = s.m.bitcast(row[2], f32_ty);
    let v1 = s.m.bitcast(row[3], f32_ty);

    let du = s.m.fbin(BinOp::Sub, u1, u0, 0);
    let dv = s.m.fbin(BinOp::Sub, v1, v0, 0);
    let scaled_u = s.m.fbin(BinOp::Mul, du, tx, 0);
    let scaled_v = s.m.fbin(BinOp::Mul, dv, ty, 0);
    let u = s.m.fbin(BinOp::Add, u0, scaled_u, 0);
    let v = s.m.fbin(BinOp::Add, v0, scaled_v, 0);

    for (c, &val) in [px, py, f0, f1].iter().enumerate() {
        io.store_output(&mut s, opos, 0, c as u8, val);
    }
    io.store_output(&mut s, ouv, 0, 0, u);
    io.store_output(&mut s, ouv, 0, 1, v);
    s.try_finish_graphics(io, StageInfo::Vertex)
}

fn present_blit_ps_with_sampler(sampler_reg: u32) -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Pixel, (6, 6));
    let mut io = GraphicsIo::new(Stage::Pixel);
    let tex = s.srv_texture(0, 0, TexKind::D2, OpsComp::F32, 4);
    let smp = s.sampler(sampler_reg, 0, false);
    let _pos = io.input(SigElement::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
    let uv = io.input(SigElement::user("TEXCOORD", 0, CompType::F32, 2));
    let tgt = io.output(SigElement::new("SV_Target", 0, SemKind::Target, CompType::F32, 4));

    let u = io.load_input(&mut s, uv, 0, 0);
    let v = io.load_input(&mut s, uv, 0, 1);
    let color = s.sample(tex, smp, &[u, v], &[], None);
    for (c, &val) in color.iter().enumerate() {
        io.store_output(&mut s, tgt, 0, c as u8, val);
    }
    s.try_finish_graphics(io, StageInfo::Pixel { early_depth_stencil: false })
}

/// Blit pixel shader (linear static sampler `s0`) for `present.rs::Compositor`:
/// `Texture2D tex : register(t0); SamplerState smp : register(s0); return tex.Sample(smp, uv);`.
pub fn present_blit_ps() -> Result<Vec<u8>, String> {
    present_blit_ps_with_sampler(0)
}

/// Blit pixel shader (point static sampler `s1`, used for crisp overlay text) for `present.rs::Compositor`:
/// `Texture2D tex : register(t0); SamplerState smp : register(s1); return tex.Sample(smp, uv);`.
pub fn present_blit_point_ps() -> Result<Vec<u8>, String> {
    present_blit_ps_with_sampler(1)
}

/// 64-byte chunk scatter compute shader for `scatter_upload.rs`:
/// `b0` (`uint chunks`), `t0` (`places`), `t1` (`bytes`), `u0` (`window`), `[numthreads(64, 1, 1)]`.
pub fn scatter_cs() -> Result<Vec<u8>, String> {
    let mut s = Shader::new(Stage::Compute, (6, 6));
    let cb = s.cbv(0, 0, 4);
    let places = s.srv_raw(0, 0);
    let bytes = s.srv_raw(1, 0);
    let window = s.raw_uav(0, 0);

    let i = s.thread_id(0);
    let i32_ty = s.m.i32();
    let zero = s.m.i32c(0);
    let chunks = s.cbuffer_load_legacy(cb, zero, i32_ty)[0];
    let in_bounds = s.m.cmp(Pred::ULt, i, chunks);

    let copy_bb = s.m.new_block();
    let done_bb = s.m.new_block();
    s.m.cond_br(in_bounds, copy_bb, done_bb);

    s.m.set_block(copy_bb);
    let two = s.m.i32c(2);
    let six = s.m.i32c(6);
    let place_off = s.m.bin(BinOp::Shl, i, two);
    let to = s.raw_load(places, place_off, 1)[0];
    let from = s.m.bin(BinOp::Shl, i, six);
    for delta in [0u32, 16, 32, 48] {
        let (src_off, dst_off) = if delta == 0 {
            (from, to)
        } else {
            let d = s.m.i32c(delta);
            (s.m.bin(BinOp::Add, from, d), s.m.bin(BinOp::Add, to, d))
        };
        let vals = s.raw_load(bytes, src_off, 0xF);
        s.raw_store(window, dst_off, &vals);
    }
    s.m.br(done_bb);

    s.m.set_block(done_bb);
    s.try_finish([64, 1, 1], None)
}

/// Layout and range constants shared between `indirect_guard.rs` and [`indirect_guard_cs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndirectGuardConfig {
    pub slot_bytes: u32,
    pub bad_at: u32,
    pub bad_size: u32,
    pub bad_kept: u32,
    pub seen_at: u32,
    pub max_vertices: u32,
    pub max_instances: u32,
}

fn build_indirect_guard_cs(cfg: IndirectGuardConfig) -> Shader {
    let mut s = Shader::new(Stage::Compute, (6, 6));
    let cb = s.cbv(0, 0, 28);
    let args = s.raw_uav(0, 0);
    let outp = s.raw_uav(1, 0);
    let seen = s.raw_uav(2, 0);
    let shown = s.raw_uav(3, 0);

    let i32_ty = s.m.i32();
    let f32_ty = s.m.f32();
    let c0 = s.m.i32c(0);
    let c1 = s.m.i32c(1);
    let c2 = s.m.i32c(2);
    let c4 = s.m.i32c(4);
    let c8 = s.m.i32c(8);
    let c12 = s.m.i32c(12);
    let c16 = s.m.i32c(16);
    let c32 = s.m.i32c(32);
    let c48 = s.m.i32c(48);
    let c65535 = s.m.i32c(65_535);
    let true_i1 = s.m.i1c(true);

    let row0 = s.cbuffer_load_legacy(cb, c0, i32_ty);
    let row1 = s.cbuffer_load_legacy(cb, c1, i32_ty);
    let (max_groups, slot, id_lo, id_hi) = (row0[0], row0[1], row0[2], row0[3]);
    let (at_lo, at_hi, kind) = (row1[0], row1[1], row1[2]);

    let a012 = s.raw_load(args, c0, 0x7);
    let b012 = s.raw_load(shown, c0, 0x7);
    let (ax, ay, az) = (a012[0], a012[1], a012[2]);
    let (bx, by, bz) = (b012[0], b012[1], b012[2]);

    // Conditional 4th dword (Draw / DrawIndexed: offset 12).
    let entry = s.m.current_block();
    let has_w = s.m.cmp(Pred::Ne, kind, c0);
    let load_w_bb = s.m.new_block();
    let after_w_bb = s.m.new_block();
    s.m.cond_br(has_w, load_w_bb, after_w_bb);

    s.m.set_block(load_w_bb);
    let aw_loaded = s.raw_load(args, c12, 1)[0];
    let bw_loaded = s.raw_load(shown, c12, 1)[0];
    s.m.br(after_w_bb);

    s.m.set_block(after_w_bb);
    let aw = s.m.phi(i32_ty);
    let bw = s.m.phi(i32_ty);
    s.m.add_incoming(aw, c0, entry);
    s.m.add_incoming(aw, aw_loaded, load_w_bb);
    s.m.add_incoming(bw, c0, entry);
    s.m.add_incoming(bw, bw_loaded, load_w_bb);

    // Conditional 5th dword (DrawIndexed only: offset 16).
    let has_4 = s.m.cmp(Pred::Eq, kind, c2);
    let load_4_bb = s.m.new_block();
    let after_4_bb = s.m.new_block();
    s.m.cond_br(has_4, load_4_bb, after_4_bb);

    s.m.set_block(load_4_bb);
    let a4_loaded = s.raw_load(args, c16, 1)[0];
    let b4_loaded = s.raw_load(shown, c16, 1)[0];
    s.m.br(after_4_bb);

    s.m.set_block(after_4_bb);
    let a4 = s.m.phi(i32_ty);
    let b4 = s.m.phi(i32_ty);
    s.m.add_incoming(a4, c0, after_w_bb);
    s.m.add_incoming(a4, a4_loaded, load_4_bb);
    s.m.add_incoming(b4, c0, after_w_bb);
    s.m.add_incoming(b4, b4_loaded, load_4_bb);

    // Range validation (float products avoid 32-bit overflow, matching HLSL).
    let ax_zero = s.m.cmp(Pred::Eq, ax, c0);
    let ay_zero = s.m.cmp(Pred::Eq, ay, c0);
    let az_zero = s.m.cmp(Pred::Eq, az, c0);
    let fax = s.m.cast(CastOp::UIToFP, ax, f32_ty);
    let fay = s.m.cast(CastOp::UIToFP, ay, f32_ty);
    let faz = s.m.cast(CastOp::UIToFP, az, f32_ty);
    let fmax_g = s.m.cast(CastOp::UIToFP, max_groups, f32_ty);
    let fxy = s.m.fbin(BinOp::Mul, fax, fay, 0);
    let fxyz = s.m.fbin(BinOp::Mul, fxy, faz, 0);

    let d_zero_xy = s.m.bin(BinOp::Or, ax_zero, ay_zero);
    let d_zero = s.m.bin(BinOp::Or, d_zero_xy, az_zero);
    let d_ax = s.m.cmp(Pred::ULe, ax, max_groups);
    let d_ay = s.m.cmp(Pred::ULe, ay, c65535);
    let d_az = s.m.cmp(Pred::ULe, az, c65535);
    let d_prod = s.m.cmp(Pred::FOLe, fxyz, fmax_g);
    let d_xy = s.m.bin(BinOp::And, d_ax, d_ay);
    let d_zp = s.m.bin(BinOp::And, d_az, d_prod);
    let d_in = s.m.bin(BinOp::And, d_xy, d_zp);
    let ok_dispatch = s.m.bin(BinOp::Or, d_zero, d_in);

    let max_v_i = s.m.i32c(cfg.max_vertices);
    let max_i_i = s.m.i32c(cfg.max_instances);
    let max_v_f = s.m.f32c((cfg.max_vertices as f32).to_bits());
    let dr_ax = s.m.cmp(Pred::ULe, ax, max_v_i);
    let dr_ay = s.m.cmp(Pred::ULe, ay, max_i_i);
    let dr_prod = s.m.cmp(Pred::FOLe, fxy, max_v_f);
    let dr_xy = s.m.bin(BinOp::And, dr_ax, dr_ay);
    let dr_in = s.m.bin(BinOp::And, dr_xy, dr_prod);
    let ok_draw = s.m.bin(BinOp::Or, d_zero_xy, dr_in);

    let is_dispatch = s.m.cmp(Pred::Eq, kind, c0);
    let ok = s.m.select(is_dispatch, ok_dispatch, ok_draw);

    let slot_bytes = s.m.i32c(cfg.slot_bytes);
    let at = s.m.bin(BinOp::Mul, slot, slot_bytes);
    let ox = s.m.select(ok, ax, c0);
    let oy = s.m.select(ok, ay, c0);
    let oz = s.m.select(ok, az, c0);
    let ow = s.m.select(ok, aw, c0);
    let o4 = s.m.select(ok, a4, c0);
    s.raw_store(outp, at, &[ox, oy, oz, ow]);
    let at16 = s.m.bin(BinOp::Add, at, c16);
    s.raw_store(outp, at16, &[o4]);

    let seen_at = s.m.i32c(cfg.seen_at);
    let seen_off = s.m.bin(BinOp::Add, seen_at, at);
    s.raw_store(seen, seen_off, &[ax, ay, az, aw]);
    let seen_off16 = s.m.bin(BinOp::Add, seen_off, c16);
    s.raw_store(seen, seen_off16, &[a4, c1]);

    let ne0 = s.m.cmp(Pred::Ne, ax, bx);
    let ne1 = s.m.cmp(Pred::Ne, ay, by);
    let ne2 = s.m.cmp(Pred::Ne, az, bz);
    let ne3 = s.m.cmp(Pred::Ne, aw, bw);
    let ne4 = s.m.cmp(Pred::Ne, a4, b4);
    let ne01 = s.m.bin(BinOp::Or, ne0, ne1);
    let ne23 = s.m.bin(BinOp::Or, ne2, ne3);
    let ne03 = s.m.bin(BinOp::Or, ne01, ne23);
    let differs = s.m.bin(BinOp::Or, ne03, ne4);
    let not_ok = s.m.bin(BinOp::Xor, ok, true_i1);

    let diff_bb = s.m.new_block();
    let after_diff_bb = s.m.new_block();
    s.m.cond_br(differs, diff_bb, after_diff_bb);
    s.m.set_block(diff_bb);
    let _ = s.raw_atomic(seen, AtomicOp::Add, c4, c1);
    s.m.br(after_diff_bb);

    s.m.set_block(after_diff_bb);
    let bad_cnt_bb = s.m.new_block();
    let after_bad_cnt_bb = s.m.new_block();
    s.m.cond_br(not_ok, bad_cnt_bb, after_bad_cnt_bb);
    s.m.set_block(bad_cnt_bb);
    let _ = s.raw_atomic(seen, AtomicOp::Add, c0, c1);
    s.m.br(after_bad_cnt_bb);

    s.m.set_block(after_bad_cnt_bb);
    let either = s.m.bin(BinOp::Or, not_ok, differs);
    let record_bb = s.m.new_block();
    let write_bad_bb = s.m.new_block();
    let done_bb = s.m.new_block();
    s.m.cond_br(either, record_bb, done_bb);

    s.m.set_block(record_bb);
    let n = s.raw_atomic(seen, AtomicOp::Add, c8, c1);
    let bad_kept = s.m.i32c(cfg.bad_kept);
    let fits = s.m.cmp(Pred::ULt, n, bad_kept);
    s.m.cond_br(fits, write_bad_bb, done_bb);

    s.m.set_block(write_bad_bb);
    let bad_at = s.m.i32c(cfg.bad_at);
    let bad_size = s.m.i32c(cfg.bad_size);
    let n_off = s.m.bin(BinOp::Mul, n, bad_size);
    let r = s.m.bin(BinOp::Add, bad_at, n_off);
    s.raw_store(seen, r, &[ax, ay, az, aw]);
    let r16 = s.m.bin(BinOp::Add, r, c16);
    s.raw_store(seen, r16, &[id_lo, id_hi, at_lo, at_hi]);
    let r32 = s.m.bin(BinOp::Add, r, c32);
    s.raw_store(seen, r32, &[bx, by, bz, bw]);
    let r48 = s.m.bin(BinOp::Add, r, c48);
    let f_diff = s.m.select(differs, c1, c0);
    let f_bad = s.m.select(ok, c0, c2);
    let flags = s.m.bin(BinOp::Or, f_diff, f_bad);
    s.raw_store(seen, r48, &[kind, flags, slot, c1]);
    s.m.br(done_bb);

    s.m.set_block(done_bb);
    s
}

/// ExecuteIndirect count-guard compute shader for `indirect_guard.rs`:
/// `b0` (7 root constants), `u0` (`args`), `u1` (`outp`), `u2` (`seen`), `u3` (`shown`),
/// `[numthreads(1, 1, 1)]`.
pub fn indirect_guard_cs(cfg: IndirectGuardConfig) -> Result<Vec<u8>, String> {
    build_indirect_guard_cs(cfg).try_finish([1, 1, 1], None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::dxil::container::{self, PsvResType};

    fn u32_le(b: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    }

    fn dxbc_part<'a>(blob: &'a [u8], fourcc: &[u8; 4]) -> Option<&'a [u8]> {
        let count = u32_le(blob, 28) as usize;
        (0..count).find_map(|i| {
            let off = u32_le(blob, 32 + 4 * i) as usize;
            (&blob[off..off + 4] == fourcc).then(|| {
                let len = u32_le(blob, off + 4) as usize;
                &blob[off + 8..off + 8 + len]
            })
        })
    }

    fn sig_names(part: &[u8]) -> Vec<(String, u8, u8)> {
        let count = u32_le(part, 0) as usize;
        let base = u32_le(part, 4) as usize;
        (0..count)
            .map(|i| {
                let row = base + i * 32;
                let name_off = u32_le(part, row + 4) as usize;
                let end = part[name_off..].iter().position(|&b| b == 0).unwrap();
                let name = std::str::from_utf8(&part[name_off..name_off + end]).unwrap().to_string();
                let mask = part[row + 24];
                let rw_mask = part[row + 25];
                (name, mask, rw_mask)
            })
            .collect()
    }

    fn psv_resources(psv: &[u8]) -> Vec<(u32, u32, u32)> {
        let count = u32_le(psv, 56) as usize;
        if count == 0 {
            return Vec::new();
        }
        let stride = u32_le(psv, 60) as usize;
        assert_eq!(stride, 24);
        (0..count)
            .map(|i| {
                let at = 64 + i * stride;
                (u32_le(psv, at), u32_le(psv, at + 4), u32_le(psv, at + 8))
            })
            .collect()
    }

    fn assert_valid_container(blob: &[u8], stage: Stage, label: &str) {
        assert!(blob.len() >= 36, "{label}: too short ({})", blob.len());
        assert_eq!(&blob[..4], b"DXBC", "{label}: magic");
        assert_eq!(u32_le(blob, 20), 1, "{label}: version");
        assert_eq!(u32_le(blob, 24) as usize, blob.len(), "{label}: total size");
        let digest = container::hash(&blob[20..]);
        assert_ne!(digest, [0u8; 16], "{label}: zero digest");
        assert_eq!(&blob[4..20], &digest[..], "{label}: retail MD5 digest mismatch");

        let dxil = dxbc_part(blob, b"DXIL").unwrap_or_else(|| panic!("{label}: missing DXIL part"));
        assert!(dxil.len() >= 28, "{label}: short DXIL part");
        assert_eq!(u32_le(dxil, 0), ((stage as u32) << 16) | (6 << 4) | 6, "{label}: stage/SM");
        assert_eq!(&dxil[8..12], b"DXIL", "{label}: program header fourcc");
        assert_eq!(u32_le(dxil, 12), (1 << 8) | 6, "{label}: DXIL 1.6 version");
        assert_eq!(u32_le(dxil, 16), 16, "{label}: bitcode offset");
        let bc_len = u32_le(dxil, 20) as usize;
        assert!(bc_len > 0 && 24 + bc_len == dxil.len(), "{label}: bitcode length");
        assert_eq!(&dxil[24..28], b"BC\xc0\xde", "{label}: LLVM bitcode magic");

        let psv = dxbc_part(blob, b"PSV0").unwrap_or_else(|| panic!("{label}: missing PSV0 part"));
        assert_eq!(u32_le(psv, 0), 52, "{label}: PSVRuntimeInfo3 size");
        assert_eq!(psv[28], stage as u8, "{label}: PSV0 stage");
    }

    fn default_guard_cfg() -> IndirectGuardConfig {
        IndirectGuardConfig {
            slot_bytes: 32,
            bad_at: 32,
            bad_size: 64,
            bad_kept: 128,
            seen_at: 32 + 128 * 64,
            max_vertices: 1 << 28,
            max_instances: 1 << 24,
        }
    }

    #[test]
    fn kill_switch_env_parsing() {
        for on in [None, Some(""), Some("   "), Some("1"), Some("on"), Some("ON"), Some("true"), Some("yes")] {
            assert!(parse_enabled(on), "expected enabled for {on:?}");
        }
        for off in [Some("0"), Some(" 0 "), Some("off"), Some("OFF"), Some("false"), Some("False")] {
            assert!(!parse_enabled(off), "expected disabled for {off:?}");
        }
    }

    #[test]
    fn standin_and_trivial_shaders_have_valid_containers_and_metadata() {
        let cs = dummy_cs().expect("dummy_cs");
        assert_valid_container(&cs, Stage::Compute, "dummy_cs");
        let psv = dxbc_part(&cs, b"PSV0").unwrap();
        assert_eq!([u32_le(psv, 40), u32_le(psv, 44), u32_le(psv, 48)], [1, 1, 1]);
        assert!(psv_resources(psv).is_empty());

        let vs = dummy_vs().expect("dummy_vs");
        assert_valid_container(&vs, Stage::Vertex, "dummy_vs");
        assert!(sig_names(dxbc_part(&vs, b"ISG1").unwrap()).is_empty());
        assert_eq!(sig_names(dxbc_part(&vs, b"OSG1").unwrap()), vec![("SV_Position".into(), 0xF, 0x0)]);
        let psv = dxbc_part(&vs, b"PSV0").unwrap();
        assert_eq!(psv[4], 1, "dummy_vs output_position_present");
        assert!(psv_resources(psv).is_empty());

        let ps = dummy_ps().expect("dummy_ps");
        assert_valid_container(&ps, Stage::Pixel, "dummy_ps");
        assert!(sig_names(dxbc_part(&ps, b"ISG1").unwrap()).is_empty());
        assert_eq!(sig_names(dxbc_part(&ps, b"OSG1").unwrap()), vec![("SV_Target".into(), 0xF, 0x0)]);
        assert!(psv_resources(dxbc_part(&ps, b"PSV0").unwrap()).is_empty());

        let tps = trivial_ps().expect("trivial_ps");
        assert_valid_container(&tps, Stage::Pixel, "trivial_ps");
        assert_eq!(sig_names(dxbc_part(&tps, b"ISG1").unwrap()), vec![("SV_Position".into(), 0xF, 0x0)]);
        assert!(sig_names(dxbc_part(&tps, b"OSG1").unwrap()).is_empty());
        let psv = dxbc_part(&tps, b"PSV0").unwrap();
        assert_eq!((psv[35], psv[36]), (1, 0), "trivial_ps input/output vectors");

        let ms = dummy_ms().expect("dummy_ms");
        assert_valid_container(&ms, Stage::Mesh, "dummy_ms");
        assert!(sig_names(dxbc_part(&ms, b"ISG1").unwrap()).is_empty());
        assert_eq!(sig_names(dxbc_part(&ms, b"OSG1").unwrap()), vec![("SV_Position".into(), 0xF, 0x0)]);
        assert!(sig_names(dxbc_part(&ms, b"PSG1").unwrap()).is_empty());
        let psv = dxbc_part(&ms, b"PSV0").unwrap();
        assert_eq!([u32_le(psv, 40), u32_le(psv, 44), u32_le(psv, 48)], [1, 1, 1]);
        assert_eq!(u16::from_le_bytes(psv[16..18].try_into().unwrap()), 1, "max_vertices");
        assert_eq!(u16::from_le_bytes(psv[18..20].try_into().unwrap()), 1, "max_primitives");
        assert_eq!(psv[31], Topology::Triangle as u8, "triangle topology");
    }

    #[test]
    fn runtime_helper_shaders_have_exact_abi_and_signatures() {
        let awake = gpu_awake_cs().expect("gpu_awake_cs");
        assert_valid_container(&awake, Stage::Compute, "gpu_awake_cs");
        let psv = dxbc_part(&awake, b"PSV0").unwrap();
        assert_eq!([u32_le(psv, 40), u32_le(psv, 44), u32_le(psv, 48)], [64, 1, 1]);
        assert_eq!(psv_resources(psv), vec![(PsvResType::UavRaw as u32, 0, 0)]);

        let bvs = present_blit_vs().expect("present_blit_vs");
        assert_valid_container(&bvs, Stage::Vertex, "present_blit_vs");
        assert_eq!(sig_names(dxbc_part(&bvs, b"ISG1").unwrap()), vec![("SV_VertexID".into(), 0x1, 0x1)]);
        assert_eq!(
            sig_names(dxbc_part(&bvs, b"OSG1").unwrap()),
            vec![("SV_Position".into(), 0xF, 0x0), ("TEXCOORD".into(), 0x3, 0xC)],
        );
        assert_eq!(psv_resources(dxbc_part(&bvs, b"PSV0").unwrap()), vec![(PsvResType::Cbv as u32, 0, 0)]);

        let bps = present_blit_ps().expect("present_blit_ps");
        assert_valid_container(&bps, Stage::Pixel, "present_blit_ps");
        assert_eq!(
            sig_names(dxbc_part(&bps, b"ISG1").unwrap()),
            vec![("SV_Position".into(), 0xF, 0x0), ("TEXCOORD".into(), 0x3, 0x3)],
        );
        assert_eq!(sig_names(dxbc_part(&bps, b"OSG1").unwrap()), vec![("SV_Target".into(), 0xF, 0x0)]);
        assert_eq!(
            psv_resources(dxbc_part(&bps, b"PSV0").unwrap()),
            vec![(PsvResType::Sampler as u32, 0, 0), (PsvResType::SrvTyped as u32, 0, 0)],
        );

        let bpps = present_blit_point_ps().expect("present_blit_point_ps");
        assert_valid_container(&bpps, Stage::Pixel, "present_blit_point_ps");
        assert_eq!(
            sig_names(dxbc_part(&bpps, b"ISG1").unwrap()),
            vec![("SV_Position".into(), 0xF, 0x0), ("TEXCOORD".into(), 0x3, 0x3)],
        );
        assert_eq!(sig_names(dxbc_part(&bpps, b"OSG1").unwrap()), vec![("SV_Target".into(), 0xF, 0x0)]);
        assert_eq!(
            psv_resources(dxbc_part(&bpps, b"PSV0").unwrap()),
            vec![(PsvResType::Sampler as u32, 0, 1), (PsvResType::SrvTyped as u32, 0, 0)],
        );

        let sc = scatter_cs().expect("scatter_cs");
        assert_valid_container(&sc, Stage::Compute, "scatter_cs");
        let psv = dxbc_part(&sc, b"PSV0").unwrap();
        assert_eq!([u32_le(psv, 40), u32_le(psv, 44), u32_le(psv, 48)], [64, 1, 1]);
        assert_eq!(
            psv_resources(psv),
            vec![
                (PsvResType::Cbv as u32, 0, 0),
                (PsvResType::SrvRaw as u32, 0, 0),
                (PsvResType::SrvRaw as u32, 0, 1),
                (PsvResType::UavRaw as u32, 0, 0),
            ],
        );

        let ig = indirect_guard_cs(default_guard_cfg()).expect("indirect_guard_cs");
        assert_valid_container(&ig, Stage::Compute, "indirect_guard_cs");
        let psv = dxbc_part(&ig, b"PSV0").unwrap();
        assert_eq!([u32_le(psv, 40), u32_le(psv, 44), u32_le(psv, 48)], [1, 1, 1]);
        assert_eq!(
            psv_resources(psv),
            vec![
                (PsvResType::Cbv as u32, 0, 0),
                (PsvResType::UavRaw as u32, 0, 0),
                (PsvResType::UavRaw as u32, 0, 1),
                (PsvResType::UavRaw as u32, 0, 2),
                (PsvResType::UavRaw as u32, 0, 3),
            ],
        );
    }

    #[test]
    fn sm66_and_device_gating_logic() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D_SHADER_MODEL_6_0, D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_6,
        };
        assert!(sm66_from_check(true, D3D_SHADER_MODEL_6_6.0));
        assert!(sm66_from_check(true, D3D_SHADER_MODEL_6_6.0 + 1));
        assert!(!sm66_from_check(true, D3D_SHADER_MODEL_6_5.0));
        assert!(!sm66_from_check(true, D3D_SHADER_MODEL_6_0.0));
        assert!(!sm66_from_check(false, D3D_SHADER_MODEL_6_6.0));

        assert!(should_use_builtin(true, true));
        assert!(!should_use_builtin(false, true));
        assert!(!should_use_builtin(true, false));
        assert!(!should_use_builtin(false, false));

        let dummy_ptr = std::ptr::NonNull::<c_void>::dangling().as_ptr().cast_const();
        assert!(fxc_hr_ok(0, dummy_ptr));
        assert!(!fxc_hr_ok(-1, dummy_ptr));
        assert!(!fxc_hr_ok(0, std::ptr::null()));
        assert!(!fxc_hr_ok(-1, std::ptr::null()));
    }

    #[test]
    fn dummy_ms_emits_zero_count_guard_before_outputs() {
        use crate::gpu::dxil::module::{Block, InstInfo, Value};

        let (s, _io) = build_dummy_ms();
        let insts = s.m.block_insts(Block(0));
        let mut set_idx = None;
        let mut svo_idx = None;
        let mut emit_idx = None;

        for (pos, &id) in insts.iter().enumerate() {
            if let InstInfo::Call(name, args) = s.m.inst_info(id) {
                match name {
                    "dx.op.setMeshOutputCounts" => {
                        set_idx = Some(pos);
                        assert_eq!(s.m.const_u64(args[0]), Some(168));
                        assert_eq!(args[1], args[2], "vertex and primitive counts must share n");
                        let Value::Inst(sel_id) = args[1] else {
                            panic!("SetMeshOutputCounts must take dynamic select result, not constant");
                        };
                        let InstInfo::Other(sel_ops) = s.m.inst_info(sel_id) else {
                            panic!("expected select instruction for mesh output count");
                        };
                        assert_eq!(sel_ops.len(), 3, "select takes (cond, true_val, false_val)");
                        assert_eq!(s.m.const_u64(sel_ops[1]), Some(0), "true branch must yield 0");
                        assert_eq!(s.m.const_u64(sel_ops[2]), Some(1), "false branch must yield 1");
                        let Value::Inst(cmp_id) = sel_ops[0] else {
                            panic!("select condition must be dynamic comparison");
                        };
                        let InstInfo::Other(cmp_ops) = s.m.inst_info(cmp_id) else {
                            panic!("expected icmp instruction for group ID guard");
                        };
                        assert_eq!(cmp_ops.len(), 2);
                        let Value::Inst(gid_id) = cmp_ops[0] else {
                            panic!("icmp LHS must be groupId(0)");
                        };
                        let InstInfo::Call(gid_name, gid_args) = s.m.inst_info(gid_id) else {
                            panic!("expected dx.op.groupId.i32 call");
                        };
                        assert_eq!(gid_name, "dx.op.groupId.i32");
                        assert_eq!(s.m.const_u64(gid_args[0]), Some(94));
                        assert_eq!(s.m.const_u64(gid_args[1]), Some(0));
                        assert_eq!(s.m.const_u64(cmp_ops[1]), Some(0x7FFF_FFFF));
                    }
                    "dx.op.storeVertexOutput.f32" if svo_idx.is_none() => svo_idx = Some(pos),
                    "dx.op.emitIndices" => emit_idx = Some(pos),
                    _ => {}
                }
            }
        }
        let set_idx = set_idx.expect("missing SetMeshOutputCounts");
        let svo_idx = svo_idx.expect("missing storeVertexOutput");
        let emit_idx = emit_idx.expect("missing emitIndices");
        assert!(set_idx < svo_idx, "SetMeshOutputCounts must precede vertex stores");
        assert!(set_idx < emit_idx, "SetMeshOutputCounts must precede emitIndices");
    }

    #[test]
    fn indirect_guard_cs_emits_draw_indexed_and_bounds_checks() {
        use crate::gpu::dxil::module::{Block, InstInfo, Value};

        let cfg = default_guard_cfg();
        let s = build_indirect_guard_cs(cfg);
        let mut raw_loads: Vec<(Option<u64>, Option<u64>)> = Vec::new();
        let mut atomics: Vec<(Option<u64>, Option<u64>)> = Vec::new();
        let mut cond_rhs: Vec<u64> = Vec::new();
        let mut other_consts: Vec<u64> = Vec::new();

        for b in 0..s.m.block_count() {
            for &id in s.m.block_insts(Block(b as u32)) {
                match s.m.inst_info(id) {
                    InstInfo::Call("dx.op.rawBufferLoad.i32", args) => {
                        raw_loads.push((s.m.const_u64(args[2]), s.m.const_u64(args[4])));
                    }
                    InstInfo::Call("dx.op.atomicBinOp.i32", args) => {
                        atomics.push((s.m.const_u64(args[2]), s.m.const_u64(args[3])));
                    }
                    InstInfo::Term(Some(Value::Inst(cond_id)), _) => {
                        if let InstInfo::Other(ops) = s.m.inst_info(cond_id) {
                            for v in ops {
                                if let Some(k) = s.m.const_u64(v) {
                                    cond_rhs.push(k);
                                }
                            }
                        }
                    }
                    InstInfo::Other(ops) => {
                        for v in ops {
                            if let Some(k) = s.m.const_u64(v) {
                                other_consts.push(k);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        assert!(raw_loads.contains(&(Some(0), Some(7))), "missing 3-word args/shown load");
        assert!(raw_loads.contains(&(Some(12), Some(1))), "missing Draw/DrawIndexed offset-12 load");
        assert!(raw_loads.contains(&(Some(16), Some(1))), "missing DrawIndexed offset-16 load");
        assert!(atomics.contains(&(Some(0), Some(0))), "missing !ok atomic counter at offset 0");
        assert!(atomics.contains(&(Some(0), Some(4))), "missing differs atomic counter at offset 4");
        assert!(atomics.contains(&(Some(0), Some(8))), "missing bad-record atomic counter at offset 8");
        assert!(cond_rhs.contains(&2), "missing kind == 2 (DrawIndexed) branch");
        assert!(cond_rhs.contains(&(cfg.bad_kept as u64)), "missing bad_kept cap branch");
        assert!(other_consts.contains(&65_535), "missing 65535 dispatch Y/Z clamp");
        assert!(other_consts.contains(&(cfg.max_vertices as u64)), "missing max_vertices bound");
        assert!(other_consts.contains(&(cfg.max_instances as u64)), "missing max_instances bound");
    }

    #[test]
    fn builtin_shaders_pass_validator_when_dxc_present() {
        if crate::gpu::recomp::dxc::location().is_err()
            || !crate::gpu::dxil::validate::validator_supported()
        {
            return;
        }
        let cases: [(&str, Vec<u8>); 11] = [
            ("dummy_cs", dummy_cs().unwrap()),
            ("dummy_vs", dummy_vs().unwrap()),
            ("dummy_ps", dummy_ps().unwrap()),
            ("trivial_ps", trivial_ps().unwrap()),
            ("dummy_ms", dummy_ms().unwrap()),
            ("gpu_awake_cs", gpu_awake_cs().unwrap()),
            ("present_blit_vs", present_blit_vs().unwrap()),
            ("present_blit_ps", present_blit_ps().unwrap()),
            ("present_blit_point_ps", present_blit_point_ps().unwrap()),
            ("scatter_cs", scatter_cs().unwrap()),
            ("indirect_guard_cs", indirect_guard_cs(default_guard_cfg()).unwrap()),
        ];
        for (name, blob) in cases {
            if let Err(e) = crate::gpu::dxil::validate::validate(&blob) {
                let dis = crate::gpu::dxil::validate::disassemble(&blob).unwrap_or_default();
                panic!("validator rejected built-in shader {name}:\n{e}\n--- disassembly ---\n{dis}");
            }
        }
    }

    mod gpu_parity {
        use std::ffi::c_void;
        use std::mem::ManuallyDrop;

        use windows::core::Interface;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
        };

        pub(super) fn gpu_device_sm66() -> Option<ID3D12Device> {
            let Ok(dev) = crate::gpu::recomp::runner::device() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return None;
            };
            if !unsafe { super::super::device_supports_sm66(&dev) } {
                crate::gpu::recomp::runner::skip_test("no SM 6.6");
                return None;
            }
            Some(dev)
        }

        pub(super) unsafe fn create_direct_queue(dev: &ID3D12Device) -> ID3D12CommandQueue {
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("CreateCommandQueue(DIRECT)")
        }

        fn u32s_to_bytes(words: &[u32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(words.len() * 4);
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        }

        fn bytes_to_u32s(bytes: &[u8]) -> Vec<u32> {
            assert_eq!(bytes.len() % 4, 0);
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        unsafe fn create_buffer(
            dev: &ID3D12Device,
            bytes: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
            uav: bool,
        ) -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Alignment: 0,
                Width: bytes.max(256),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if uav {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
            };
            let mut res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut res,
            )
            .expect("CreateCommittedResource(buffer)");
            res.expect("buffer resource")
        }

        unsafe fn create_upload_buffer(dev: &ID3D12Device, data: &[u8]) -> ID3D12Resource {
            let buf = create_buffer(
                dev,
                data.len() as u64,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                false,
            );
            let mut ptr: *mut c_void = std::ptr::null_mut();
            buf.Map(0, None, Some(&mut ptr)).expect("upload Map");
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            buf.Unmap(0, None);
            buf
        }

        unsafe fn read_buffer(rb: &ID3D12Resource, byte_len: usize) -> Vec<u8> {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).expect("readback Map");
            let out = std::slice::from_raw_parts(ptr as *const u8, byte_len).to_vec();
            rb.Unmap(0, None);
            out
        }

        unsafe fn create_root_sig(
            dev: &ID3D12Device,
            desc: &D3D12_ROOT_SIGNATURE_DESC,
        ) -> ID3D12RootSignature {
            let mut blob: Option<ID3DBlob> = None;
            D3D12SerializeRootSignature(desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .expect("D3D12SerializeRootSignature");
            let blob = blob.expect("serialized root signature blob");
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer() as *const u8,
                blob.GetBufferSize(),
            );
            dev.CreateRootSignature(0, bytes).expect("CreateRootSignature")
        }

        pub(super) unsafe fn create_compute_pso(
            dev: &ID3D12Device,
            rs: &ID3D12RootSignature,
            cs: &[u8],
        ) -> ID3D12PipelineState {
            let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: cs.as_ptr() as *const c_void,
                    BytecodeLength: cs.len(),
                },
                ..Default::default()
            };
            let pso: windows::core::Result<ID3D12PipelineState> =
                dev.CreateComputePipelineState(&desc);
            ManuallyDrop::drop(&mut desc.pRootSignature);
            pso.expect("CreateComputePipelineState")
        }

        pub(super) unsafe fn create_present_blit_pso(
            dev: &ID3D12Device,
            rs: &ID3D12RootSignature,
            vs: &[u8],
            ps: &[u8],
        ) -> ID3D12PipelineState {
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(rs.clone())),
                VS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: vs.as_ptr() as *const c_void,
                    BytecodeLength: vs.len(),
                },
                PS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: ps.as_ptr() as *const c_void,
                    BytecodeLength: ps.len(),
                },
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = false.into();
            desc.DepthStencilState.DepthEnable = false.into();
            desc.DepthStencilState.StencilEnable = false.into();
            desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask =
                D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            desc.BlendState.RenderTarget[0].BlendEnable = false.into();
            let pso: windows::core::Result<ID3D12PipelineState> =
                dev.CreateGraphicsPipelineState(&desc);
            ManuallyDrop::drop(&mut desc.pRootSignature);
            pso.expect("CreateGraphicsPipelineState")
        }

        unsafe fn transition_resource(
            list: &ID3D12GraphicsCommandList,
            res: &ID3D12Resource,
            before: D3D12_RESOURCE_STATES,
            after: D3D12_RESOURCE_STATES,
        ) {
            let mut b = [D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: ManuallyDrop::new(Some(res.clone())),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: before,
                        StateAfter: after,
                    }),
                },
            }];
            list.ResourceBarrier(&b);
            ManuallyDrop::drop(&mut (*b[0].Anonymous.Transition).pResource);
        }

        unsafe fn copy_upload_to_tex2d(
            list: &ID3D12GraphicsCommandList,
            dst_tex: &ID3D12Resource,
            upload: &ID3D12Resource,
            fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        ) {
            let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(dst_tex.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let mut src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(upload.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            ManuallyDrop::drop(&mut dst.pResource);
            ManuallyDrop::drop(&mut src.pResource);
        }

        unsafe fn copy_tex2d_to_readback(
            list: &ID3D12GraphicsCommandList,
            readback: &ID3D12Resource,
            fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            src_tex: &ID3D12Resource,
        ) {
            let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let mut src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(src_tex.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            ManuallyDrop::drop(&mut dst.pResource);
            ManuallyDrop::drop(&mut src.pResource);
        }

        unsafe fn execute_and_wait(
            dev: &ID3D12Device,
            queue: &ID3D12CommandQueue,
            list: &ID3D12GraphicsCommandList,
        ) {
            list.Close().expect("CommandList::Close");
            let fence: ID3D12Fence =
                dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("CreateFence");
            let cmd_list: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
            queue.ExecuteCommandLists(&[Some(cmd_list)]);
            queue.Signal(&fence, 1).expect("CommandQueue::Signal");
            crate::gpu::fence::wait(&fence, 1, dev, None, 10_000).expect("fence::wait");
        }

        pub(super) unsafe fn run_gpu_awake(
            dev: &ID3D12Device,
            queue: &ID3D12CommandQueue,
            cs: &[u8],
            init_words: &[u32; 64],
        ) -> [u32; 64] {
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: 1,
                pParameters: &param,
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let rs = create_root_sig(dev, &rs_desc);
            let pso = create_compute_pso(dev, &rs, cs);

            let init_bytes = u32s_to_bytes(init_words);
            let byte_len = init_bytes.len() as u64;
            let upload = create_upload_buffer(dev, &init_bytes);
            let uav = create_buffer(
                dev,
                byte_len,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );
            let readback = create_buffer(
                dev,
                byte_len,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );

            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            list.CopyBufferRegion(&uav, 0, &upload, 0, byte_len);
            transition_resource(
                &list,
                &uav,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, uav.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            transition_resource(
                &list,
                &uav,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyBufferRegion(&readback, 0, &uav, 0, byte_len);

            execute_and_wait(dev, queue, &list);
            let words = bytes_to_u32s(&read_buffer(&readback, byte_len as usize));
            words.try_into().expect("64 u32 words")
        }

        pub(super) unsafe fn run_scatter(
            dev: &ID3D12Device,
            queue: &ID3D12CommandQueue,
            cs: &[u8],
            places: &[u32],
            src_chunks: &[u8],
            init_window: &[u8],
        ) -> Vec<u8> {
            let root = |ty, anonymous| D3D12_ROOT_PARAMETER {
                ParameterType: ty,
                Anonymous: anonymous,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let view = |ty, reg| {
                root(
                    ty,
                    D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: reg,
                            RegisterSpace: 0,
                        },
                    },
                )
            };
            let params = [
                root(
                    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                            Num32BitValues: 1,
                        },
                    },
                ),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ];
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            let rs = create_root_sig(dev, &rs_desc);
            let pso = create_compute_pso(dev, &rs, cs);

            let places_bytes = u32s_to_bytes(places);
            let places_len = places_bytes.len() as u64;
            let src_len = src_chunks.len() as u64;
            let win_len = init_window.len() as u64;

            let up_places = create_upload_buffer(dev, &places_bytes);
            let up_src = create_upload_buffer(dev, src_chunks);
            let up_win = create_upload_buffer(dev, init_window);

            let buf_places = create_buffer(
                dev,
                places_len,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                false,
            );
            let buf_src = create_buffer(
                dev,
                src_len,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                false,
            );
            let buf_win = create_buffer(
                dev,
                win_len,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );
            let readback = create_buffer(
                dev,
                win_len,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );

            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            list.CopyBufferRegion(&buf_places, 0, &up_places, 0, places_len);
            list.CopyBufferRegion(&buf_src, 0, &up_src, 0, src_len);
            list.CopyBufferRegion(&buf_win, 0, &up_win, 0, win_len);
            transition_resource(
                &list,
                &buf_places,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_resource(
                &list,
                &buf_src,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            transition_resource(
                &list,
                &buf_win,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );

            list.SetComputeRootSignature(&rs);
            list.SetPipelineState(&pso);
            list.SetComputeRoot32BitConstant(0, places.len() as u32, 0);
            list.SetComputeRootShaderResourceView(1, buf_places.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, buf_src.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, buf_win.GetGPUVirtualAddress());
            list.Dispatch(places.len().div_ceil(64) as u32, 1, 1);

            transition_resource(
                &list,
                &buf_win,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            list.CopyBufferRegion(&readback, 0, &buf_win, 0, win_len);

            execute_and_wait(dev, queue, &list);
            read_buffer(&readback, init_window.len())
        }

        pub(super) struct IndirectGuardInputs<'a> {
            pub constants: [u32; 7],
            pub args: &'a [u32],
            pub outp: &'a [u32],
            pub seen: &'a [u32],
            pub shown: &'a [u32],
        }

        pub(super) struct IndirectGuardOutputs {
            pub args: Vec<u32>,
            pub outp: Vec<u32>,
            pub seen: Vec<u32>,
            pub shown: Vec<u32>,
        }

        pub(super) unsafe fn create_indirect_guard_root_sig(
            dev: &ID3D12Device,
        ) -> ID3D12RootSignature {
            let root = |ty, anonymous| D3D12_ROOT_PARAMETER {
                ParameterType: ty,
                Anonymous: anonymous,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let uav = |reg| {
                root(
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    D3D12_ROOT_PARAMETER_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR {
                            ShaderRegister: reg,
                            RegisterSpace: 0,
                        },
                    },
                )
            };
            let params = [
                root(
                    D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                            Num32BitValues: 7,
                        },
                    },
                ),
                uav(0),
                uav(1),
                uav(2),
                uav(3),
            ];
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            create_root_sig(dev, &rs_desc)
        }

        pub(super) unsafe fn run_indirect_guard(
            dev: &ID3D12Device,
            queue: &ID3D12CommandQueue,
            rs: &ID3D12RootSignature,
            pso: &ID3D12PipelineState,
            inputs: &IndirectGuardInputs<'_>,
        ) -> IndirectGuardOutputs {
            let args_bytes = u32s_to_bytes(inputs.args);
            let outp_bytes = u32s_to_bytes(inputs.outp);
            let seen_bytes = u32s_to_bytes(inputs.seen);
            let shown_bytes = u32s_to_bytes(inputs.shown);

            let up_args = create_upload_buffer(dev, &args_bytes);
            let up_outp = create_upload_buffer(dev, &outp_bytes);
            let up_seen = create_upload_buffer(dev, &seen_bytes);
            let up_shown = create_upload_buffer(dev, &shown_bytes);

            let buf_args = create_buffer(
                dev,
                args_bytes.len() as u64,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );
            let buf_outp = create_buffer(
                dev,
                outp_bytes.len() as u64,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );
            let buf_seen = create_buffer(
                dev,
                seen_bytes.len() as u64,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );
            let buf_shown = create_buffer(
                dev,
                shown_bytes.len() as u64,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                true,
            );

            let rb_args = create_buffer(
                dev,
                args_bytes.len() as u64,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );
            let rb_outp = create_buffer(
                dev,
                outp_bytes.len() as u64,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );
            let rb_seen = create_buffer(
                dev,
                seen_bytes.len() as u64,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );
            let rb_shown = create_buffer(
                dev,
                shown_bytes.len() as u64,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );

            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            list.CopyBufferRegion(&buf_args, 0, &up_args, 0, args_bytes.len() as u64);
            list.CopyBufferRegion(&buf_outp, 0, &up_outp, 0, outp_bytes.len() as u64);
            list.CopyBufferRegion(&buf_seen, 0, &up_seen, 0, seen_bytes.len() as u64);
            list.CopyBufferRegion(&buf_shown, 0, &up_shown, 0, shown_bytes.len() as u64);

            for buf in [&buf_args, &buf_outp, &buf_seen, &buf_shown] {
                transition_resource(
                    &list,
                    buf,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
            }

            list.SetComputeRootSignature(rs);
            list.SetPipelineState(pso);
            list.SetComputeRoot32BitConstants(
                0,
                inputs.constants.len() as u32,
                inputs.constants.as_ptr() as *const c_void,
                0,
            );
            list.SetComputeRootUnorderedAccessView(1, buf_args.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, buf_outp.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(3, buf_seen.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, buf_shown.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);

            for buf in [&buf_args, &buf_outp, &buf_seen, &buf_shown] {
                transition_resource(
                    &list,
                    buf,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                );
            }

            list.CopyBufferRegion(&rb_args, 0, &buf_args, 0, args_bytes.len() as u64);
            list.CopyBufferRegion(&rb_outp, 0, &buf_outp, 0, outp_bytes.len() as u64);
            list.CopyBufferRegion(&rb_seen, 0, &buf_seen, 0, seen_bytes.len() as u64);
            list.CopyBufferRegion(&rb_shown, 0, &buf_shown, 0, shown_bytes.len() as u64);

            execute_and_wait(dev, queue, &list);

            IndirectGuardOutputs {
                args: bytes_to_u32s(&read_buffer(&rb_args, args_bytes.len())),
                outp: bytes_to_u32s(&read_buffer(&rb_outp, outp_bytes.len())),
                seen: bytes_to_u32s(&read_buffer(&rb_seen, seen_bytes.len())),
                shown: bytes_to_u32s(&read_buffer(&rb_shown, shown_bytes.len())),
            }
        }

        pub(super) struct BlitPass<'a> {
            pub src_w: u32,
            pub src_h: u32,
            pub src_rgba: &'a [[u8; 4]],
            pub dst_w: u32,
            pub dst_h: u32,
            pub uv_rect: [f32; 4],
        }

        pub(super) unsafe fn create_present_blit_root_sig(
            dev: &ID3D12Device,
        ) -> ID3D12RootSignature {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            };
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                            Num32BitValues: 4,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: &range,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                },
            ];
            let samplers = [
                D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    MaxLOD: f32::MAX,
                    ShaderRegister: 0,
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                    ..Default::default()
                },
                D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    MaxLOD: f32::MAX,
                    ShaderRegister: 1,
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
                    ..Default::default()
                },
            ];
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            create_root_sig(dev, &rs_desc)
        }

        pub(super) unsafe fn run_present_blit(
            dev: &ID3D12Device,
            queue: &ID3D12CommandQueue,
            rs: &ID3D12RootSignature,
            pso: &ID3D12PipelineState,
            pass: &BlitPass<'_>,
        ) -> Vec<[u8; 4]> {
            assert_eq!(pass.src_rgba.len(), (pass.src_w * pass.src_h) as usize);

            let src_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: pass.src_w as u64,
                Height: pass.src_h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut src_fps = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()];
            let mut src_total = 0u64;
            dev.GetCopyableFootprints(
                &src_desc,
                0,
                1,
                0,
                Some(src_fps.as_mut_ptr()),
                None,
                None,
                Some(&mut src_total),
            );
            let src_fp = src_fps[0];

            let mut staged = vec![0u8; src_total as usize];
            let src_pitch = src_fp.Footprint.RowPitch as usize;
            let src_row_bytes = (pass.src_w * 4) as usize;
            for y in 0..pass.src_h as usize {
                let row_dst =
                    &mut staged[src_fp.Offset as usize + y * src_pitch..][..src_row_bytes];
                for x in 0..pass.src_w as usize {
                    row_dst[x * 4..x * 4 + 4]
                        .copy_from_slice(&pass.src_rgba[y * pass.src_w as usize + x]);
                }
            }
            let upload = create_upload_buffer(dev, &staged);

            let mut src_tex_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &src_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut src_tex_opt,
            )
            .expect("CreateCommittedResource(src_tex)");
            let src_tex = src_tex_opt.expect("src_tex");

            let dst_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: pass.dst_w as u64,
                Height: pass.dst_h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            };
            let mut dst_fps = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()];
            let mut dst_total = 0u64;
            dev.GetCopyableFootprints(
                &dst_desc,
                0,
                1,
                0,
                Some(dst_fps.as_mut_ptr()),
                None,
                None,
                Some(&mut dst_total),
            );
            let dst_fp = dst_fps[0];

            let mut dst_tex_opt: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &dst_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut dst_tex_opt,
            )
            .expect("CreateCommittedResource(dst_tex)");
            let dst_tex = dst_tex_opt.expect("dst_tex");

            let readback = create_buffer(
                dev,
                dst_total,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );

            let rtv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("CreateDescriptorHeap(RTV)");
            let srv_heap: ID3D12DescriptorHeap = dev
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .expect("CreateDescriptorHeap(SRV)");

            let rtv_cpu = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_desc = D3D12_RENDER_TARGET_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            dev.CreateRenderTargetView(&dst_tex, Some(&rtv_desc), rtv_cpu);

            let mut srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                ..Default::default()
            };
            srv_desc.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
            dev.CreateShaderResourceView(
                &src_tex,
                Some(&srv_desc),
                srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );

            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("CreateCommandAllocator");
            let list: ID3D12GraphicsCommandList = dev
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("CreateCommandList");

            copy_upload_to_tex2d(&list, &src_tex, &upload, src_fp);
            transition_resource(
                &list,
                &src_tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            );

            list.ClearRenderTargetView(rtv_cpu, &[1.0, 0.0, 1.0, 1.0], None);
            list.OMSetRenderTargets(1, Some(&rtv_cpu), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: pass.dst_w as f32,
                Height: pass.dst_h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: pass.dst_w as i32,
                bottom: pass.dst_h as i32,
            }]);
            list.SetGraphicsRootSignature(rs);
            list.SetDescriptorHeaps(&[Some(srv_heap.clone())]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.SetPipelineState(pso);
            list.SetGraphicsRoot32BitConstants(
                0,
                4,
                pass.uv_rect.as_ptr() as *const c_void,
                0,
            );
            list.SetGraphicsRootDescriptorTable(1, srv_heap.GetGPUDescriptorHandleForHeapStart());
            list.DrawInstanced(3, 1, 0, 0);

            transition_resource(
                &list,
                &dst_tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            copy_tex2d_to_readback(&list, &readback, dst_fp, &dst_tex);

            execute_and_wait(dev, queue, &list);

            let raw = read_buffer(&readback, dst_total as usize);
            let dst_pitch = dst_fp.Footprint.RowPitch as usize;
            let mut pixels = Vec::with_capacity((pass.dst_w * pass.dst_h) as usize);
            for y in 0..pass.dst_h as usize {
                let row = &raw[dst_fp.Offset as usize + y * dst_pitch..];
                for x in 0..pass.dst_w as usize {
                    pixels.push([row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]]);
                }
            }
            pixels
        }
    }

    #[test]
    fn gpu_awake_builtin_matches_hlsl_output() {
        let Some(dev) = gpu_parity::gpu_device_sm66() else {
            return;
        };
        let builtin_cs = gpu_awake_cs().expect("built-in gpu_awake_cs");
        let hlsl_cs = compile_fxc_dynamic(super::super::gpu_awake::HEARTBEAT_HLSL, "cs_5_0")
            .expect("FXC compile gpu_awake HLSL");

        let init = [0xDEAD_BEEFu32; 64];
        let expected: [u32; 64] = std::array::from_fn(|tid| {
            let mut x = (tid as u32) ^ 0x9e37_79b9u32;
            for _ in 0..400_000u32 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            }
            x
        });
        assert!(expected.iter().all(|&w| w != 0xDEAD_BEEF));

        let (builtin_out, hlsl_out) = unsafe {
            let queue = gpu_parity::create_direct_queue(&dev);
            (
                gpu_parity::run_gpu_awake(&dev, &queue, &builtin_cs, &init),
                gpu_parity::run_gpu_awake(&dev, &queue, &hlsl_cs, &init),
            )
        };
        assert_eq!(builtin_out, expected, "built-in gpu_awake_cs output mismatch vs LCG oracle");
        assert_eq!(hlsl_out, expected, "FXC gpu_awake HLSL output mismatch vs LCG oracle");
        assert_eq!(builtin_out, hlsl_out, "built-in gpu_awake_cs must match FXC HLSL bit-for-bit");
    }

    #[test]
    fn scatter_builtin_matches_hlsl_output() {
        let Some(dev) = gpu_parity::gpu_device_sm66() else {
            return;
        };
        let builtin_cs = scatter_cs().expect("built-in scatter_cs");
        let hlsl_cs = compile_fxc_dynamic(super::super::scatter_upload::PROGRAM, "cs_5_0")
            .expect("FXC compile scatter HLSL");

        // 67 chunks spans two 64-thread groups (`Dispatch(2, 1, 1)`) and exercises the `i < chunks` tail guard.
        const CHUNKS: usize = 67;
        const WINDOW_SLOTS: usize = 128;
        const CHUNK_BYTES: usize = 64;
        // gcd(37, 128) == 1 guarantees 67 distinct, non-contiguous 64-byte destination offsets.
        let places: Vec<u32> = (0..CHUNKS)
            .map(|c| (((c * 37 + 13) % WINDOW_SLOTS) * CHUNK_BYTES) as u32)
            .collect();
        let mut src_chunks = Vec::with_capacity(CHUNKS * CHUNK_BYTES);
        for c in 0..CHUNKS {
            for w in 0..16u32 {
                let word = (((c as u32) + 1) << 16) ^ w.wrapping_mul(0x0101_0101) ^ 0xA55A_3C3C;
                src_chunks.extend_from_slice(&word.to_le_bytes());
            }
        }
        let init_window = vec![0u8; WINDOW_SLOTS * CHUNK_BYTES];
        let mut expected_window = init_window.clone();
        for (c, &dst_off) in places.iter().enumerate() {
            let dst = dst_off as usize;
            let src = c * CHUNK_BYTES;
            expected_window[dst..dst + CHUNK_BYTES]
                .copy_from_slice(&src_chunks[src..src + CHUNK_BYTES]);
        }
        assert_ne!(expected_window, init_window);

        let (builtin_out, hlsl_out) = unsafe {
            let queue = gpu_parity::create_direct_queue(&dev);
            (
                gpu_parity::run_scatter(&dev, &queue, &builtin_cs, &places, &src_chunks, &init_window),
                gpu_parity::run_scatter(&dev, &queue, &hlsl_cs, &places, &src_chunks, &init_window),
            )
        };
        assert_eq!(builtin_out, expected_window, "built-in scatter_cs payload mismatch vs CPU oracle");
        assert_eq!(hlsl_out, expected_window, "FXC scatter HLSL payload mismatch vs CPU oracle");
        assert_eq!(builtin_out, hlsl_out, "built-in scatter_cs must match FXC HLSL bit-for-bit");
    }

    #[test]
    fn indirect_guard_builtin_matches_hlsl_output() {
        let Some(dev) = gpu_parity::gpu_device_sm66() else {
            return;
        };
        let cfg = super::super::indirect_guard::guard_config();
        assert_eq!(cfg, default_guard_cfg());
        let builtin_cs = indirect_guard_cs(cfg).expect("built-in indirect_guard_cs");
        let hlsl_src = super::super::indirect_guard::program();
        let hlsl_cs =
            compile_fxc_dynamic(&hlsl_src, "cs_5_0").expect("FXC compile indirect_guard HLSL");

        struct Case {
            name: &'static str,
            max_groups: u32,
            slot: u32,
            id: u64,
            at: u64,
            kind: u32,
            args: [u32; 5],
            shown: [u32; 5],
            expect_ok: bool,
            expect_differs: bool,
        }

        let cases = [
            Case {
                name: "valid_dispatch",
                max_groups: 1 << 22,
                slot: 2,
                id: 0x0123_4567_89AB_CDEF,
                at: 0x0000_0001_0000_2000,
                kind: 0,
                args: [64, 32, 2, 0xAAAA_AAAA, 0xBBBB_BBBB],
                shown: [64, 32, 2, 0x1111_1111, 0x2222_2222],
                expect_ok: true,
                expect_differs: false,
            },
            Case {
                name: "zero_dispatch",
                max_groups: 1 << 22,
                slot: 1,
                id: 0x1111_2222_3333_4444,
                at: 0x0000_0001_0000_3000,
                kind: 0,
                args: [0, 70_000, 1, 0, 0],
                shown: [0, 70_000, 1, 0, 0],
                expect_ok: true,
                expect_differs: false,
            },
            Case {
                name: "invalid_dispatch_y_gt_65535_and_differs",
                max_groups: 1 << 22,
                slot: 3,
                id: 0x1234_5678_9ABC_DEF0,
                at: 0x0000_0001_CAFE_BAB0,
                kind: 0,
                args: [4, 70_000, 1, 0, 0],
                shown: [4, 64, 1, 0, 0],
                expect_ok: false,
                expect_differs: true,
            },
            Case {
                name: "invalid_dispatch_product_gt_max",
                max_groups: 1 << 22,
                slot: 4,
                id: 0xFEDC_BA98_7654_3210,
                at: 0x0000_0002_0000_1000,
                kind: 0,
                args: [512, 512, 32, 0, 0],
                shown: [512, 512, 32, 0, 0],
                expect_ok: false,
                expect_differs: false,
            },
            Case {
                name: "valid_draw",
                max_groups: 1 << 22,
                slot: 5,
                id: 0x5555_6666_7777_8888,
                at: 0x0000_0002_0000_4000,
                kind: 1,
                args: [36, 128, 7, 9, 0xCAFE_BABE],
                shown: [36, 128, 7, 9, 0x1234_5678],
                expect_ok: true,
                expect_differs: false,
            },
            Case {
                name: "invalid_draw_indexed_instances_gt_max",
                max_groups: 1 << 22,
                slot: 6,
                id: 0x0102_0304_0506_0708,
                at: 0x0000_0003_DEAD_BEE0,
                kind: 2,
                args: [120, cfg.max_instances + 1, 5, 0xFFFF_FFF0, 3],
                shown: [120, cfg.max_instances + 1, 5, 0xFFFF_FFF0, 99],
                expect_ok: false,
                expect_differs: true,
            },
            Case {
                name: "valid_draw_indexed",
                max_groups: 1 << 22,
                slot: 7,
                id: 0x9999_AAAA_BBBB_CCCC,
                at: 0x0000_0004_0000_5000,
                kind: 2,
                args: [360, 1024, 12, 0xFFFF_FFFC, 42],
                shown: [360, 1024, 12, 0xFFFF_FFFC, 42],
                expect_ok: true,
                expect_differs: false,
            },
        ];

        let seen_words = ((cfg.seen_at + 16 * cfg.slot_bytes) / 4) as usize;

        unsafe {
            let queue = gpu_parity::create_direct_queue(&dev);
            let rs = gpu_parity::create_indirect_guard_root_sig(&dev);
            let builtin_pso = gpu_parity::create_compute_pso(&dev, &rs, &builtin_cs);
            let hlsl_pso = gpu_parity::create_compute_pso(&dev, &rs, &hlsl_cs);

            for case in &cases {
                let mut init_args = vec![0u32; 64];
                init_args[..5].copy_from_slice(&case.args);
                let mut init_shown = vec![0u32; 64];
                init_shown[..5].copy_from_slice(&case.shown);
                let init_outp = vec![0xDEAD_BEEFu32; 128];
                let init_seen = vec![0u32; seen_words];

                let inputs = gpu_parity::IndirectGuardInputs {
                    constants: [
                        case.max_groups,
                        case.slot,
                        case.id as u32,
                        (case.id >> 32) as u32,
                        case.at as u32,
                        (case.at >> 32) as u32,
                        case.kind,
                    ],
                    args: &init_args,
                    outp: &init_outp,
                    seen: &init_seen,
                    shown: &init_shown,
                };

                let builtin_out =
                    gpu_parity::run_indirect_guard(&dev, &queue, &rs, &builtin_pso, &inputs);
                let hlsl_out =
                    gpu_parity::run_indirect_guard(&dev, &queue, &rs, &hlsl_pso, &inputs);

                assert_eq!(builtin_out.args, hlsl_out.args, "{}: u0 (args) mismatch", case.name);
                assert_eq!(builtin_out.outp, hlsl_out.outp, "{}: u1 (outp) mismatch", case.name);
                assert_eq!(builtin_out.seen, hlsl_out.seen, "{}: u2 (seen) mismatch", case.name);
                assert_eq!(builtin_out.shown, hlsl_out.shown, "{}: u3 (shown) mismatch", case.name);

                let loaded_a = [
                    case.args[0],
                    case.args[1],
                    case.args[2],
                    if case.kind != 0 { case.args[3] } else { 0 },
                    if case.kind == 2 { case.args[4] } else { 0 },
                ];
                let loaded_b = [
                    case.shown[0],
                    case.shown[1],
                    case.shown[2],
                    if case.kind != 0 { case.shown[3] } else { 0 },
                    if case.kind == 2 { case.shown[4] } else { 0 },
                ];
                let slot_w = (case.slot * cfg.slot_bytes / 4) as usize;
                let want_outp = if case.expect_ok { loaded_a } else { [0; 5] };
                assert_eq!(
                    &builtin_out.outp[slot_w..slot_w + 5],
                    &want_outp,
                    "{}: outp slot words mismatch",
                    case.name,
                );
                let seen_slot_w = ((cfg.seen_at + case.slot * cfg.slot_bytes) / 4) as usize;
                assert_eq!(
                    &builtin_out.seen[seen_slot_w..seen_slot_w + 6],
                    &[loaded_a[0], loaded_a[1], loaded_a[2], loaded_a[3], loaded_a[4], 1],
                    "{}: seen slot words mismatch",
                    case.name,
                );
                assert_eq!(
                    builtin_out.seen[0],
                    u32::from(!case.expect_ok),
                    "{}: !ok counter mismatch",
                    case.name,
                );
                assert_eq!(
                    builtin_out.seen[1],
                    u32::from(case.expect_differs),
                    "{}: differs counter mismatch",
                    case.name,
                );
                assert_eq!(
                    builtin_out.seen[2],
                    u32::from(!case.expect_ok || case.expect_differs),
                    "{}: bad-record counter mismatch",
                    case.name,
                );
                if !case.expect_ok || case.expect_differs {
                    let rec_w = (cfg.bad_at / 4) as usize;
                    let want_flags =
                        u32::from(case.expect_differs) | if case.expect_ok { 0 } else { 2 };
                    let want_rec = [
                        loaded_a[0],
                        loaded_a[1],
                        loaded_a[2],
                        loaded_a[3],
                        case.id as u32,
                        (case.id >> 32) as u32,
                        case.at as u32,
                        (case.at >> 32) as u32,
                        loaded_b[0],
                        loaded_b[1],
                        loaded_b[2],
                        loaded_b[3],
                        case.kind,
                        want_flags,
                        case.slot,
                        1,
                    ];
                    assert_eq!(
                        &builtin_out.seen[rec_w..rec_w + 16],
                        &want_rec,
                        "{}: bad record mismatch",
                        case.name,
                    );
                }
            }
        }
    }

    #[test]
    fn present_blit_builtin_matches_hlsl_output() {
        let Some(dev) = gpu_parity::gpu_device_sm66() else {
            return;
        };
        let b_vs = present_blit_vs().expect("built-in present_blit_vs");
        let b_ps_linear = present_blit_ps().expect("built-in present_blit_ps");
        let b_ps_point = present_blit_point_ps().expect("built-in present_blit_point_ps");

        let h_vs = compile_fxc_dynamic(super::super::present::COMPOSITOR_VS_HLSL, "vs_5_0")
            .expect("FXC compile compositor VS");
        let h_ps_linear =
            compile_fxc_dynamic(super::super::present::COMPOSITOR_PS_LINEAR_HLSL, "ps_5_0")
                .expect("FXC compile compositor linear PS");
        let h_ps_point =
            compile_fxc_dynamic(super::super::present::COMPOSITOR_PS_POINT_HLSL, "ps_5_0")
                .expect("FXC compile compositor point PS");

        // 16 distinct RGBA8 texels; g >= 31 and r <= 206 guarantees no interpolated pixel
        // collides with the magenta [255, 0, 255, 255] clear color.
        let mut src_rgba = Vec::with_capacity(16);
        for y in 0..4u8 {
            for x in 0..4u8 {
                let idx = y * 4 + x;
                src_rgba.push([x * 63 + 17, y * 63 + 31, idx * 15 + 11, 255 - idx * 12]);
            }
        }

        // Exact dyadic UV crop so every 8x8 pixel center lands strictly inside a texel
        // (at least 1/16 texel away from any boundary) for unambiguous point sampling.
        let crop_uv = [0.25f32, 0.25, 1.0, 0.75];
        let mut expected_point = Vec::with_capacity(64);
        for py in 0..8usize {
            let ty = (py as f32 + 0.5) / 8.0;
            let sy = ((crop_uv[1] + (crop_uv[3] - crop_uv[1]) * ty) * 4.0).floor() as usize;
            for px in 0..8usize {
                let tx = (px as f32 + 0.5) / 8.0;
                let sx = ((crop_uv[0] + (crop_uv[2] - crop_uv[0]) * tx) * 4.0).floor() as usize;
                expected_point.push(src_rgba[sy * 4 + sx]);
            }
        }

        let (b_1to1, h_1to1, b_point, h_point, b_linear, h_linear) = unsafe {
            let queue = gpu_parity::create_direct_queue(&dev);
            let rs = gpu_parity::create_present_blit_root_sig(&dev);
            let b_linear_pso = gpu_parity::create_present_blit_pso(&dev, &rs, &b_vs, &b_ps_linear);
            let h_linear_pso = gpu_parity::create_present_blit_pso(&dev, &rs, &h_vs, &h_ps_linear);
            let b_point_pso = gpu_parity::create_present_blit_pso(&dev, &rs, &b_vs, &b_ps_point);
            let h_point_pso = gpu_parity::create_present_blit_pso(&dev, &rs, &h_vs, &h_ps_point);

            let full_pass = gpu_parity::BlitPass {
                src_w: 4,
                src_h: 4,
                src_rgba: &src_rgba,
                dst_w: 4,
                dst_h: 4,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
            };
            let crop_pass = gpu_parity::BlitPass {
                src_w: 4,
                src_h: 4,
                src_rgba: &src_rgba,
                dst_w: 8,
                dst_h: 8,
                uv_rect: crop_uv,
            };

            (
                gpu_parity::run_present_blit(&dev, &queue, &rs, &b_linear_pso, &full_pass),
                gpu_parity::run_present_blit(&dev, &queue, &rs, &h_linear_pso, &full_pass),
                gpu_parity::run_present_blit(&dev, &queue, &rs, &b_point_pso, &crop_pass),
                gpu_parity::run_present_blit(&dev, &queue, &rs, &h_point_pso, &crop_pass),
                gpu_parity::run_present_blit(&dev, &queue, &rs, &b_linear_pso, &crop_pass),
                gpu_parity::run_present_blit(&dev, &queue, &rs, &h_linear_pso, &crop_pass),
            )
        };

        assert_eq!(b_1to1, src_rgba, "built-in 1:1 linear blit must reproduce source texels");
        assert_eq!(h_1to1, src_rgba, "FXC 1:1 linear blit must reproduce source texels");
        assert_eq!(b_1to1, h_1to1, "built-in 1:1 linear blit must match FXC bit-for-bit");

        assert_eq!(
            b_point, expected_point,
            "built-in cropped point blit (s1) must match CPU point-sample oracle",
        );
        assert_eq!(
            h_point, expected_point,
            "FXC cropped point blit (s1) must match CPU point-sample oracle",
        );
        assert_eq!(b_point, h_point, "built-in point blit must match FXC bit-for-bit");

        assert_eq!(b_linear.len(), 64);
        assert_eq!(h_linear.len(), 64);
        assert_ne!(
            b_linear, b_point,
            "linear blit (s0) must differ from point blit (s1) on upscaled crop",
        );
        assert!(
            !b_linear.contains(&[255, 0, 255, 255]),
            "linear blit left uncovered clear-color pixels",
        );
        for (i, (bp, hp)) in b_linear.iter().zip(&h_linear).enumerate() {
            for c in 0..4 {
                assert!(
                    bp[c].abs_diff(hp[c]) <= 1,
                    "cropped linear blit pixel {i} channel {c}: builtin={bp:?} hlsl={hp:?}",
                );
            }
        }
    }
}

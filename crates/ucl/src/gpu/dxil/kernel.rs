//! Direct translation of an RDNA2 program in the recompiler's kernel ABI
//! (`recomp::runner`): u0 `io` = 128 SGPRs (SCC in slot 125) then 64 lanes ×
//! 256 VGPRs; u1 `res` = the same layout after the program (+ exports);
//! u2 `mem` = flat memory. As the HLSL kernel does, the registers the program
//! touches are loaded at entry and stored at the end (SGPRs + SCC by lane 0,
//! VGPRs by every lane); the rest of `res` stays 0.
//!
//! [`translate_compute`] is the recompiler's compute mode (the real CS ABI,
//! `recomp::CsInterface`): user SGPRs from `io`, then the enabled group ids
//! and TG_SIZE; v0..v2 = thread id in the group; results only through memory.

#[path = "compact_lds.rs"]
pub(crate) mod compact_lds;

#[path = "lds_proof.rs"]
mod lds_proof;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::cfg::{Cfg, Term};
use super::container::Stage;
use super::lower::{ComputeInit, Init, Lw, Partner, LOOP_BUDGET, VAR_BUDGET, VAR_LOOP_PASSES, VAR_SCC, VAR_VGPR};
use super::module::{Block, Pred, Value};
use super::shader::{RawUav, Shader};
use super::ssa::Ssa;
use crate::gpu::rdna2::Decoded;
use crate::gpu::recomp::{CsInterface, GsInterface, MsInterface, PsInterface, VsInterface, KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_VGPRS, MESH_HEADER};

#[derive(Debug, Clone, Copy)]
pub struct KernelOptions {
    /// wave64 program (64-bit EXEC / VCC) or wave32
    pub wave64: bool,
    /// the GPU runs only 32-lane waves: a wave64 program runs as two halves
    pub split: bool,
    /// 4 GiB memory windows the program may address (`recomp::Options::mem_windows`):
    /// `mem` at u2, then `mem1`.. at u3.. (with `recomp::HEAP_WINDOWS`: descriptors
    /// `MEM_HEAP_BASE`.. of the resource heap)
    pub mem_windows: u32,
    /// first register (space 1) of the static samplers (another stage may come first)
    pub sampler_base: u32,
}

/// Version of the direct translator's output, part of the on-disk translation cache's
/// identity (`recomp::pso`): bump it when `pso::direct_compute` / `direct_graphics` change the
/// containers. An edit of `gpu/dxil` needs no bump, `UCL_DIRECT_DXIL_SOURCE_ID` is its hash
/// (the `gpu/dxil` sources are not in build.rs's translator source hash).
pub const TRANSLATOR_VERSION: u32 = 14;

/// Console compute shaders (and the kernel tests) go through this translator, with the HLSL
/// path as the fallback for what it cannot translate yet: the default, and `UCL_DIRECT_DXIL=1`.
/// `UCL_DIRECT_DXIL=0` keeps every stage on the HLSL path.
pub fn enabled() -> bool {
    routing(std::env::var("UCL_DIRECT_DXIL").ok().as_deref()).0
}

/// Console vertex and pixel shaders too (each stage falls back to the HLSL path on its own;
/// the signatures are declared as the HLSL entries declare them, so a direct stage links with
/// an HLSL one): the default, and `UCL_DIRECT_DXIL=all`. `=1` keeps them on the HLSL path.
pub fn enabled_graphics() -> bool {
    routing(std::env::var("UCL_DIRECT_DXIL").ok().as_deref()).1
}

/// (compute, graphics) through this translator for a value of `UCL_DIRECT_DXIL`: `0` none,
/// `1` compute, anything else (unset, `all`) both.
fn routing(v: Option<&str>) -> (bool, bool) {
    match v.map(str::trim) {
        Some("0") => (false, false),
        Some("1") => (true, false),
        _ => (true, true),
    }
}

#[cfg(test)]
#[test]
fn direct_dxil_all_is_the_default() {
    assert_eq!(routing(None), (true, true));
    assert_eq!(routing(Some("all")), (true, true));
    assert_eq!(routing(Some("1")), (true, false));
    assert_eq!(routing(Some("0")), (false, false));
}

/// Translates `code` into a signed DXIL compute container, or names the first
/// instruction it cannot translate.
pub fn translate(code: &[u8], o: KernelOptions) -> Result<Vec<u8>, String> {
    translate_full(code, o).map(|k| k.dxil)
}

/// A translated kernel: the container and the static samplers it samples with
/// (S# built from constants in the code, register `s<i>, space1` — the HLSL
/// kernel's `Translation::static_samplers`).
pub struct Kernel {
    pub dxil: Vec<u8>,
    pub static_samplers: Vec<([u32; 4], bool)>,
    pub dispatch_chain: Option<std::sync::Arc<DispatchChain>>,
}

pub use super::module::split::DispatchChain;

pub fn dispatch_piece_limit() -> usize {
    #[cfg(test)]
    if let Some(lim) = TEST_DISPATCH_PIECE_LIMIT.with(|c| c.get()) {
        return lim;
    }
    std::env::var("UCL_DIRECT_SPLIT_INSTRUCTIONS").ok().and_then(|s| s.parse().ok()).unwrap_or(12_500)
}

#[cfg(test)]
thread_local! {
    static TEST_DISPATCH_PIECE_LIMIT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestDispatchPieceLimitGuard {
    prev: Option<usize>,
}

#[cfg(test)]
impl Drop for TestDispatchPieceLimitGuard {
    fn drop(&mut self) {
        TEST_DISPATCH_PIECE_LIMIT.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_dispatch_piece_limit_for_test(limit: usize) -> TestDispatchPieceLimitGuard {
    let prev = TEST_DISPATCH_PIECE_LIMIT.with(|c| c.replace(Some(limit)));
    TestDispatchPieceLimitGuard { prev }
}

thread_local! {
    static FORCE_DISABLE_BYTE_STORE_CHECK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct ForceDisableByteStoreCheckGuard {
    prev: bool,
}

impl Drop for ForceDisableByteStoreCheckGuard {
    fn drop(&mut self) {
        FORCE_DISABLE_BYTE_STORE_CHECK.with(|c| c.set(self.prev));
    }
}

fn force_disable_byte_store_check() -> ForceDisableByteStoreCheckGuard {
    let prev = FORCE_DISABLE_BYTE_STORE_CHECK.with(|c| c.replace(true));
    ForceDisableByteStoreCheckGuard { prev }
}

static BYTE_STORE_CHECK_USED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BYTE_STORE_CHECK_SPLIT_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(programs_kept_checked, programs_reverted_because_of_pieces)` for `UCL_BYTE_STORE_CHECK=1`.
pub(crate) fn byte_store_check_stats() -> (u64, u64) {
    (
        BYTE_STORE_CHECK_USED.load(std::sync::atomic::Ordering::Relaxed),
        BYTE_STORE_CHECK_SPLIT_FALLBACK.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// `UCL_DIRECT_COMPACT`: `1` forces the compact form, `0` forbids it, unset uses automatic selection.
pub fn compact_mode() -> Option<bool> {
    match std::env::var("UCL_DIRECT_COMPACT").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    }
}

/// Non-default `UCL_DIRECT_COMPACT_NEST` cache tag for the translated cache identity.
pub fn compact_nest_tag() -> Option<String> {
    super::compact::nest_mode().cache_tag()
}

/// PCI vendor ID for NVIDIA GPUs.
pub(super) const NVIDIA_VENDOR_ID: u32 = 0x10DE;
static TARGET_VENDOR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// Test-only override for `nv_user_zero_enabled` (propagated to `ucl-dxil-translate`).
    pub(crate) static NV_USER_ZERO_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Records the active D3D12 adapter's PCI vendor ID so vendor-gated DXIL workarounds
/// activate safely per adapter and partition translated cache keys.
pub fn note_target_vendor(vendor: u32) {
    TARGET_VENDOR.store(vendor, std::sync::atomic::Ordering::Release);
}

/// Last recorded target adapter PCI vendor ID (0 if unknown / unit test default).
pub fn target_vendor() -> u32 {
    TARGET_VENDOR.load(std::sync::atomic::Ordering::Acquire)
}

/// An unknown target (including translation before adapter selection) uses
/// the same conservative lowerings as Intel. Cache by that choice, not PCI ID.
pub(crate) fn intel_workarounds_for(vendor: u32) -> bool {
    matches!(vendor, 0 | 0x8086)
}

pub(crate) fn intel_workarounds_enabled() -> bool {
    intel_workarounds_for(target_vendor())
}

/// Pure policy check for the NVIDIA graphics `IO_USER_ZERO` constant-offset workaround:
/// - `UCL_NV_USER_ZERO_WORKAROUND=0` disables it even on NVIDIA.
/// - `UCL_NV_USER_ZERO_WORKAROUND=1` forces it on (diagnostics / testing).
/// - Unset / other enables it strictly when `vendor == 0x10DE` (NVIDIA).
pub(crate) fn nv_user_zero_for(vendor: u32, env: Option<&str>) -> bool {
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => vendor == NVIDIA_VENDOR_ID,
    }
}

/// Whether the NVIDIA graphics `IO_USER_ZERO` workaround is active for the current process.
pub fn nv_user_zero_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = NV_USER_ZERO_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    nv_user_zero_for(target_vendor(), std::env::var("UCL_NV_USER_ZERO_WORKAROUND").ok().as_deref())
}

/// Whether targeted FP64 `v_rcp_f32` lowering (`exact_rcp`) is active for the current process.
pub fn exact_rcp_enabled() -> bool {
    super::lower_valu::exact_rcp_enabled()
}

/// Whether pixel-shader `rla` keeps the reading lane's own value `v` (and in-range wave read
/// indices) when a partner quad has no live lanes. Default `true`; set `UCL_PS_ABSENT_LANE_OWN=0`
/// to restore the legacy unguarded behavior for side-by-side comparisons.
pub fn ps_absent_lane_own_enabled() -> bool {
    std::env::var("UCL_PS_ABSENT_LANE_OWN").map_or(true, |v| v.trim() != "0")
}

/// Read-only census for pixel shaders: counts cross-quad lane reads (`ds_swizzle_b32` crossing
/// quad boundaries, `v_permlane*16_b32`, `ds_*permute_b32`) and `v_add_*` / `v_xor_*` ops
/// consuming their result registers (potential multi-step add/xor merges that would want `0`
/// instead of own-`v` on empty quads; see `ps_rla_block_fallback_lane`). Zero DXIL impact.
pub(crate) fn count_ps_cross_quad_add_xor(insts: &[Decoded]) -> (usize, usize) {
    let mut xquad_dst: HashSet<u64> = HashSet::new();
    let mut xquad = 0usize;
    let mut add_xor_uses = 0usize;
    for d in insts {
        let name = d.inst.name;
        let is_xquad = match name {
            "DS_SWIZZLE_B32" => {
                let o0 = crate::gpu::rdna2::field_value(d.enc, &d.words, "OFFSET0").unwrap_or(0);
                let o1 = crate::gpu::rdna2::field_value(d.enc, &d.words, "OFFSET1").unwrap_or(0);
                let off16 = (o0 | (o1 << 8)) as u32;
                if off16 >= 0xC000 {
                    true
                } else if off16 & 0x8000 != 0 {
                    false
                } else {
                    let and_m = off16 & 0x1F;
                    let or_m = (off16 >> 5) & 0x1F;
                    let xor_m = (off16 >> 10) & 0x1F;
                    (xor_m & 0x1C) != 0 || (or_m & 0x1C) != 0 || (and_m & 0x1C) != 0x1C
                }
            }
            "V_PERMLANE16_B32" | "V_PERMLANEX16_B32" | "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" => true,
            _ => false,
        };
        let (vr, vw) = crate::gpu::rdna2::vgpr_uses(d);
        if is_xquad {
            xquad += 1;
            for r in vw {
                if r < 256 {
                    xquad_dst.insert(r);
                }
            }
            continue;
        }
        let is_add_xor = matches!(
            name,
            "V_ADD_NC_U32"
                | "V_ADD_NC_I32"
                | "V_ADD_CO_U32"
                | "V_ADD_CO_CI_U32"
                | "V_ADD_U32"
                | "V_ADD_I32"
                | "V_ADD_F32"
                | "V_ADD_F16"
                | "V_ADD3_U32"
                | "V_XOR_B32"
        );
        if is_add_xor && vr.iter().any(|r| xquad_dst.contains(r)) {
            add_xor_uses += 1;
            for r in vw {
                if r < 256 {
                    xquad_dst.insert(r);
                }
            }
        } else {
            for r in vw {
                xquad_dst.remove(&r);
            }
        }
    }
    (xquad, add_xor_uses)
}

/// `translate_full` in the compact form (`compact = true`) or the plain one.
#[cfg(test)]
pub fn translate_full_as(code: &[u8], o: KernelOptions, compact: bool) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, Some(compact), None)
}

/// `translate_full` in the compact form with an explicit dispatch nesting policy.
#[cfg(test)]
pub fn translate_full_nested(code: &[u8], o: KernelOptions, nest: super::compact::Nest) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, Some(true), Some(nest))
}

pub fn translate_full(code: &[u8], o: KernelOptions) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, compact_mode(), None)
}

/// A direct 1-pass `ms_6_6` mesh shader (single-pass equivalent of an eligible NGG
/// `MsInterface` linked to optional PS inputs `ps_inputs`).
pub fn translate_direct_mesh_rodata(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    ps_inputs: Option<&[crate::gpu::dxbc::SigElement]>,
    guest_wave64: bool,
    rodata: &[(u32, Vec<u32>)],
) -> Result<Kernel, String> {
    translate_entry_with(
        code,
        o,
        Entry::DirectMesh {
            ms: ms.clone(),
            ps_inputs: ps_inputs.map(|s| s.to_vec()),
            guest_wave64,
        },
        None,
        None,
        rodata.to_vec(),
        0,
        false,
        true,
    )
}

/// A mesh-mode (NGG) program: the first pass that writes one record per group into
/// `res` (the recompiler's `Mode::Mesh`; the pass-through mesh shader draws them).
pub fn translate_mesh(code: &[u8], o: KernelOptions, ms: &MsInterface) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Mesh(ms.clone()), None, None)
}

/// A vertex shader (the recompiler's `Mode::Vertex`; wave-size independent).
pub fn translate_vertex(code: &[u8], o: KernelOptions, vs: &VsInterface) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Vertex(vs.clone()), None, None)
}

/// A pixel shader (the recompiler's `Mode::Pixel`; wave-size independent).
pub fn translate_pixel(code: &[u8], o: KernelOptions, ps: &PsInterface) -> Result<Kernel, String> {
    translate_pixel_with(code, o, ps, 0, false)
}

/// `translate_pixel` with a bitmask of 32-bit-channel render targets (`ps_rt32_mask`).
pub fn translate_pixel_rt32(code: &[u8], o: KernelOptions, ps: &PsInterface, ps_rt32_mask: u8) -> Result<Kernel, String> {
    translate_pixel_with(code, o, ps, ps_rt32_mask, false)
}

/// `translate_pixel` with explicit `ps_rt32_mask` and `ps_quad_sample_mask` specialization.
pub fn translate_pixel_with(
    code: &[u8],
    o: KernelOptions,
    ps: &PsInterface,
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
) -> Result<Kernel, String> {
    translate_pixel_with_absent_lane(code, o, ps, ps_rt32_mask, ps_quad_sample_mask, ps_absent_lane_own_enabled())
}

/// `translate_pixel_with` with an explicit `ps_absent_lane_own` toggle (for tests and A/B runs).
pub fn translate_pixel_with_absent_lane(
    code: &[u8],
    o: KernelOptions,
    ps: &PsInterface,
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
    ps_absent_lane_own: bool,
) -> Result<Kernel, String> {
    translate_entry_with(
        code,
        o,
        Entry::Pixel(ps.clone()),
        None,
        None,
        Vec::new(),
        ps_rt32_mask,
        ps_quad_sample_mask,
        ps_absent_lane_own,
    )
}

/// A geometry-mode (ES+GS) program: the compute pass that writes one mesh record per
/// group of 21 triangles into `res` (the recompiler's `Mode::Geometry`). Always wave64.
pub fn translate_geometry(code: &[u8], o: KernelOptions, g: &GsInterface) -> Result<Kernel, String> {
    // The split form's ES phase runs in both hardware halves (`Partner::Present`): every ballot
    // and lane read meets at a group barrier, the pattern that hung NVIDIA GPUs (#1727). The
    // HLSL path's exchange spins by default: such a pass is left to it (`UCL_SAFE_BARRIER=0`:
    // as before). The GS alone runs in the lower half without a partner.
    if o.split && g.gs_start != Some(0) && crate::gpu::recomp::emit::safe_barrier_wanted() {
        return Err("split wave64 geometry: the ES phase exchanges at group barriers".into());
    }
    translate_geometry_unrefused(code, o, g)
}

/// `translate_geometry` without the refusal of the split form's ES phase: the translation
/// `UCL_SAFE_BARRIER=0` takes (and what tests of that form check whatever the environment).
pub(crate) fn translate_geometry_unrefused(code: &[u8], o: KernelOptions, g: &GsInterface) -> Result<Kernel, String> {
    translate_entry(code, KernelOptions { wave64: true, ..o }, Entry::Geometry(g.clone()), None, None)
}

/// Whether `entry` uses the measured, one-path heap-window read form (`HEAP_FLAT`).
/// Compute and two-pass Mesh (`cs_6_6`) entries allow flat reads; Vertex, Pixel, and Geometry
/// stages retain the guarded form.
fn reads_heap_flat(entry: &Entry, heap: bool, mem_windows: u32) -> bool {
    let stage_ok = matches!(entry, Entry::Kernel | Entry::Compute(_) | Entry::Mesh(_))
        || (matches!(entry, Entry::Pixel(_)) && super::prelude::ps_heap_flat_enabled());
    heap && stage_ok && mem_windows & crate::gpu::recomp::HEAP_FLAT != 0
}

#[cfg(test)]
#[test]
fn only_compute_programs_read_heap_windows_flat() {
    use crate::gpu::recomp::{GsInterface, MsInterface, HEAP_FLAT, HEAP_WINDOWS};
    let flat = 4 | HEAP_WINDOWS | HEAP_FLAT;
    assert!(reads_heap_flat(&Entry::Kernel, true, flat));
    assert!(reads_heap_flat(&Entry::Compute(CsInterface::default()), true, flat));
    assert!(reads_heap_flat(&Entry::Mesh(MsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Geometry(GsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Vertex(VsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Pixel(PsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Compute(CsInterface::default()), true, 4 | HEAP_WINDOWS));
    assert!(!reads_heap_flat(&Entry::Mesh(MsInterface::default()), true, 4 | HEAP_WINDOWS));
    assert!(!reads_heap_flat(&Entry::Compute(CsInterface::default()), false, flat));
}

/// Whether `entry` uses SM 6.2 native 16-bit buffer stores (`UCL_NATIVE_16BIT_STORE=1`).
/// Enabled for Compute, Mesh, Vertex, and Pixel stages (matching `pso::translated::effective_identity`);
/// Geometry remains on the atomic RMW path.
fn uses_native_16bit_store(entry: &Entry, wanted: bool) -> bool {
    wanted
        && matches!(
            entry,
            Entry::Kernel | Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. } | Entry::Vertex(_) | Entry::Pixel(_)
        )
}

/// Whether `entry` uses uniform memory-window / image heap handles & `st_part` handle sharing
/// (`UCL_UNIFORM_MEM_HANDLES=1`). Restricted to Compute and Mesh stages (matching
/// `pso::translated::effective_identity`); Vertex, Pixel, and Geometry retain non-uniform handles
/// to guarantee zero bindless graphics texture/sampler scalarization.
fn uses_uniform_mem_handles(entry: &Entry, wanted: bool) -> bool {
    wanted && matches!(entry, Entry::Kernel | Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. })
}

#[cfg(test)]
#[test]
fn only_compute_entries_emit_native_16bit_stores() {
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{GsInterface, MsInterface};

    assert!(uses_native_16bit_store(&Entry::Kernel, true));
    assert!(uses_native_16bit_store(&Entry::Compute(CsInterface::default()), true));
    assert!(uses_native_16bit_store(&Entry::Vertex(VsInterface::default()), true));
    assert!(uses_native_16bit_store(&Entry::Pixel(PsInterface::default()), true));
    assert!(uses_native_16bit_store(&Entry::Mesh(MsInterface::default()), true));
    assert!(!uses_native_16bit_store(&Entry::Geometry(GsInterface::default()), true));
    assert!(!uses_native_16bit_store(&Entry::Compute(CsInterface::default()), false));

    // End-to-end translation check: the same 2-byte-aligned GLOBAL_STORE_SHORT emits
    // `rawBufferStore.i16` in compute, mesh, vertex, and pixel stages when
    // `UCL_NATIVE_16BIT_STORE=1` is active, and stays on atomic RMW when off.
    let store_body = |extra: Option<(&str, &str, &[(&str, u64)])>| {
        let mut code = Vec::new();
        for (name, enc, fields) in [
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)][..]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 135)]),
            ("GLOBAL_STORE_SHORT", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)]),
        ] {
            code.extend(encode(name, enc, fields, None).unwrap());
        }
        if let Some((name, enc, fields)) = extra {
            code.extend(encode(name, enc, fields, None).unwrap());
        }
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        code
    };
    let sig = |name: &str, system_value: u32, register: u32| SigElement {
        name: name.into(),
        index: 0,
        system_value,
        component_type: 3,
        register,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let opts = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let msi = MsInterface {
        outputs: vec![sig("SV_Position", 1, 0)],
        threads: 32,
        max_vertices: 32,
        max_primitives: 32,
        params: None,
    };
    let vsi = VsInterface { inputs: vec![], outputs: vec![sig("SV_Position", 1, 0)], attr_base: 4, params: None };
    let psi = PsInterface {
        inputs: vec![sig("SV_Position", 1, 0)],
        outputs: vec![sig("SV_Target", 64, 0)],
        input_ena: 0x2,
        attrs: None,
    };
    let vs_exp = ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2), ("DONE", 1)][..]);
    let ps_exp = ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2), ("DONE", 1), ("VM", 1)][..]);

    let _guard = crate::gpu::recomp::emit::set_native_16bit_store_for_test(true);
    let cs_k = translate_compute(&store_body(None), opts, &cs).expect("translate compute");
    let ms_k = translate_mesh(&store_body(None), opts, &msi).expect("translate mesh");
    let vs_k = translate_vertex(&store_body(Some(vs_exp)), opts, &vsi).expect("translate vertex");
    let ps_k = translate_pixel(&store_body(Some(ps_exp)), opts, &psi).expect("translate pixel");

    for (label, dxil) in [("compute", &cs_k.dxil), ("mesh", &ms_k.dxil), ("vertex", &vs_k.dxil), ("pixel", &ps_k.dxil)] {
        super::validate::validate(dxil).unwrap_or_else(|e| panic!("validate {label} 16-bit store: {e}"));
        let dis = super::validate::disassemble(dxil).expect("disassemble");
        assert!(dis.contains("@dx.op.rawBufferStore.i16("), "{label} stage should emit native 16-bit store:\n{dis}");
    }
}

#[cfg(test)]
#[test]
fn uniform_mem_handles_marks_smem_uniform_and_dedups_st_part_handles() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{GsInterface, MsInterface};

    assert!(uses_uniform_mem_handles(&Entry::Kernel, true));
    assert!(uses_uniform_mem_handles(&Entry::Compute(CsInterface::default()), true));
    assert!(uses_uniform_mem_handles(&Entry::Mesh(MsInterface::default()), true));
    assert!(uses_uniform_mem_handles(&Entry::DirectMesh { ms: MsInterface::default(), ps_inputs: None, guest_wave64: false }, true));
    assert!(!uses_uniform_mem_handles(&Entry::DirectMesh { ms: MsInterface::default(), ps_inputs: None, guest_wave64: false }, false));
    assert!(!uses_uniform_mem_handles(&Entry::Vertex(VsInterface::default()), true));
    assert!(!uses_uniform_mem_handles(&Entry::Pixel(PsInterface::default()), true));
    assert!(!uses_uniform_mem_handles(&Entry::Geometry(GsInterface::default()), true));
    assert!(!uses_uniform_mem_handles(&Entry::Compute(CsInterface::default()), false));

    // Compute kernel doing:
    //  1. S_LOAD_DWORD s4, s[0:1], 0x10 (SMEM scalar load -> uniform heap handle)
    //  2. v0 = (tid.x << 2) + 1, v1 = 0 (dynamic per-lane byte offset into mem[tid])
    //  3. GLOBAL_STORE_BYTE v[0:1], v2 (sub-dword st_part -> 1 shared block-local handle instead of 2)
    let mut code = Vec::new();
    for (name, enc, fields) in [
        ("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 16), ("SOFFSET", 125)][..]),
        ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)]),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 130), ("VSRC1", 0)]),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 129), ("VSRC1", 0)]),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 4)]),
        ("GLOBAL_STORE_BYTE", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)]),
        ("S_ENDPGM", "ENC_SOPP", &[]),
    ] {
        code.extend(encode(name, enc, fields, None).unwrap());
    }
    let opts = KernelOptions {
        wave64: false,
        split: false,
        mem_windows: 4 | crate::gpu::recomp::HEAP_WINDOWS | crate::gpu::recomp::HEAP_FLAT,
        sampler_base: 0,
    };
    let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };

    let base_k = {
        let _g = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(false);
        translate_compute(&code, opts, &cs).expect("translate base")
    };
    let opt_k = {
        let _g = crate::gpu::recomp::emit::set_uniform_mem_handles_for_test(true);
        translate_compute(&code, opts, &cs).expect("translate opt")
    };
    let base_dis = super::validate::disassemble(&base_k.dxil).expect("disassemble base");
    let opt_dis = super::validate::disassemble(&opt_k.dxil).expect("disassemble opt");

    let count = |dis: &str, pat: &str| dis.matches(pat).count();
    let base_total = count(&base_dis, "call %dx.types.Handle @dx.op.createHandleFromHeap(");
    let opt_total = count(&opt_dis, "call %dx.types.Handle @dx.op.createHandleFromHeap(");
    let base_nonunif = count(&base_dis, "i1 false, i1 true)  ; CreateHandleFromHeap");
    let opt_nonunif = count(&opt_dis, "i1 false, i1 true)  ; CreateHandleFromHeap");
    let opt_unif = count(&opt_dis, "i1 false, i1 false)  ; CreateHandleFromHeap");
    assert!(
        opt_total <= base_total && opt_total == 2,
        "expected hoisted st_bytes_rmw + SMEM to use 2 createHandleFromHeap calls ({opt_total} vs {base_total})\n---OPT---\n{opt_dis}"
    );
    assert!(
        opt_unif >= 1 && opt_nonunif < base_nonunif,
        "expected SMEM uniform handle (opt_unif={opt_unif}, opt_nonunif={opt_nonunif}, base_nonunif={base_nonunif})\n---OPT---\n{opt_dis}"
    );
    assert_eq!(count(&opt_dis, "@dx.op.atomicBinOp.i32("), count(&base_dis, "@dx.op.atomicBinOp.i32("), "st_part must preserve all AND+OR atomics");
    assert!(count(&opt_dis, "@dx.op.atomicBinOp.i32(") >= 2);

    // Real GPU execution check on HEAP_WINDOWS (dispatch_on binds ResourceDescriptorHeap[MEM_HEAP_BASE..]):
    // s[0:1] = 0; S_LOAD_DWORD reads mem[4] (0x5A), then each lane k writes 0x5A into byte 1 of mem[k].
    if crate::gpu::recomp::runner::wave32_supported() == Ok(true) {
        if let Ok(dev) = crate::gpu::recomp::runner::device() {
            use windows::Win32::Graphics::Direct3D12::*;
            let rs = crate::gpu::recomp::pso::abi_root_signature(&dev, false).expect("abi rs");
            let make_pso = |dxil: &[u8]| -> ID3D12PipelineState {
                unsafe {
                    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::ManuallyDrop::new(Some(rs.clone())),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
                        ..Default::default()
                    };
                    let pso = dev.CreateComputePipelineState(&desc).expect("CreateComputePipelineState");
                    std::mem::ManuallyDrop::drop(&mut desc.pRootSignature);
                    pso
                }
            };
            let mut init_mem = vec![0u32; 64];
            init_mem[0] = 0xDDCC_BBAA;
            init_mem[4] = 0x0000_005A;
            let base_out = crate::gpu::recomp::runner::dispatch_on(&dev, &make_pso(&base_k.dxil), &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU run base");
            let opt_out = crate::gpu::recomp::runner::dispatch_on(&dev, &make_pso(&opt_k.dxil), &rs, [1, 1, 1], &[0, 0], &init_mem).expect("GPU run opt");
            assert_eq!(opt_out[0], 0xDDCC_5AAA, "lane 0 st_part must update only byte 1 from SMEM value");
            assert_eq!(opt_out[1], 0x0000_5A00, "lane 1 st_part must update byte 1 of mem[1]");
            assert_eq!(opt_out[..32], base_out[..32], "opt and base GPU outputs must match bit-for-bit across all 32 lanes");
        }
    } else {
        crate::gpu::recomp::runner::skip_test("no wave32 GPU");
    }
}

#[cfg(test)]
#[test]
fn pixel_keeps_nonuniform_handles_and_marks_sgprs_divergent_on_any_ps_mask() {
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2;
    use crate::gpu::recomp::{self, ps_masks::Form};

    let enc = |n: &str, e: &str, f: &[(&str, u64)]| rdna2::encode(n, e, f, None).unwrap();
    let ps = PsInterface {
        inputs: vec![SigElement {
            name: "SV_Position".into(),
            index: 0,
            system_value: 1,
            component_type: 3,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
            stream: 0,
        }],
        outputs: vec![SigElement {
            name: "SV_Target".into(),
            index: 0,
            system_value: 64,
            component_type: 3,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
            stream: 0,
        }],
        input_ena: 0x302,
        attrs: None,
    };

    // 1. Pixel shader with ONLY `Form::Own` in `ps_masks` (no `Form::Local`):
    //    `lower_valu.rs` emits per-lane `ballot_ps_local` on `Form::Own` and quad-form compares
    //    whenever `!ps_masks.is_empty()`, so `Lw::new` MUST mark `gfx_sgpr_divergent` and
    //    `has_ps_local_masks` true.
    let mut own_code = Vec::new();
    own_code.extend(enc("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]));
    own_code.extend(enc("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)]));
    own_code.extend(enc("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 128), ("VSRC1", 2)]));
    own_code.extend(enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)]));
    own_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
    let cfg = Cfg::build(&own_code).expect("cfg");
    let leaders: BTreeSet<u64> = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
    let opts_w64 = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let lw = Lw::new(&cfg.insts, &leaders, opts_w64, &Entry::Pixel(ps.clone()));
    assert!(!lw.ps_masks.is_empty(), "expected non-empty ps_masks");
    assert!(
        lw.ps_masks.values().all(|&f| f == Form::Own),
        "test shader should contain only Form::Own (no Form::Local), got {:?}",
        lw.ps_masks
    );
    assert!(lw.gfx_sgpr_divergent, "Form::Own in ps_masks must set gfx_sgpr_divergent");
    assert!(lw.has_ps_local_masks, "non-empty ps_masks must set has_ps_local_masks");
    assert!(!lw.sgprs_uniform(), "sgprs_uniform() must fail closed when !ps_masks.is_empty()");

    // 2. Pixel shader with zero compares/waterfalls/readlanes promotes uniform `u0`
    //    descriptor handles to `nonUniformIndex = false` under default PS uniform refinement.
    let mut img_code = Vec::new();
    img_code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 240)]));
    img_code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 240)]));
    img_code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[("VDATA", 4), ("VADDR", 2), ("SRSRC", 8 / 4), ("SSAMP", 16 / 4), ("DMASK", 0xF), ("DIM", 1)]));
    img_code.extend(enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)]));
    img_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
    let _on = recomp::emit::set_uniform_mem_handles_for_test(true);
    let k = translate_pixel(&img_code, opts_w64, &ps).expect("translate pixel");
    super::validate::validate(&k.dxil).expect("validate pixel");
    let dis = super::validate::disassemble(&k.dxil).expect("disassemble pixel");
    let nonunif = dis
        .lines()
        .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains(", i1 true)"))
        .count();
    let unif = dis
        .lines()
        .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains(", i1 false)"))
        .count();
    assert!(
        unif >= 2 && nonunif == 0,
        "Pixel shader must promote uniform u0 heap handles by default (nonunif={nonunif}, unif={unif}):\n{dis}"
    );
}

/// The entry ABI.
#[derive(Clone)]
pub enum Entry {
    Kernel,
    Compute(CsInterface),
    Mesh(MsInterface),
    DirectMesh {
        ms: MsInterface,
        ps_inputs: Option<Vec<crate::gpu::dxbc::SigElement>>,
        guest_wave64: bool,
    },
    Vertex(VsInterface),
    Pixel(PsInterface),
    Geometry(GsInterface),
}

/// Whether `d` accesses the group's LDS rather than using the DS encoding for a cross-lane
/// operation. GDS is separate global memory and is refused by the instruction lowering itself.
pub(crate) fn real_lds_access(d: &Decoded) -> bool {
    d.enc.name == "ENC_DS"
        && crate::gpu::rdna2::field_value(d.enc, &d.words, "GDS") != Some(1)
        && !matches!(d.inst.name, "DS_SWIZZLE_B32" | "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" | "DS_NOP")
}

/// A compute-mode program (the CS ABI of `cs`).
pub fn translate_compute(code: &[u8], o: KernelOptions, cs: &CsInterface) -> Result<Kernel, String> {
    translate_compute_rodata(code, o, cs, &[])
}

/// `translate_compute` with the constant data after the program (`translate_entry_rodata`).
pub fn translate_compute_rodata(code: &[u8], o: KernelOptions, cs: &CsInterface, rodata: &[(u32, Vec<u32>)]) -> Result<Kernel, String> {
    translate_entry_with(code, o, Entry::Compute(cs.clone()), compact_mode(), None, rodata.to_vec(), 0, false, true)
}

/// `translate_compute` in the compact form (`compact = true`) or the plain one.
#[cfg(test)]
pub(super) fn translate_compute_as(code: &[u8], o: KernelOptions, cs: &CsInterface, compact: bool) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Compute(cs.clone()), Some(compact), None)
}

fn translate_entry(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
) -> Result<Kernel, String> {
    translate_entry_with(code, o, entry, compact, nest, Vec::new(), 0, false, true)
}

/// A program at `entry` with the constant data the console compiler put after it in the code
/// region (`xbox::Fssm::rodata`, the recompiler's `Options::rodata`): `s_getpc_b64` plus the
/// compiler's offset is its address, and dword loads at such an address read the table the
/// module carries (`Lw::rodata_loads`). The compact form as `translate_full` /
/// `translate_compute` take it.
pub fn translate_entry_rodata(code: &[u8], o: KernelOptions, entry: Entry, rodata: &[(u32, Vec<u32>)]) -> Result<Kernel, String> {
    translate_entry_rodata_ps(code, o, entry, rodata, 0, false)
}

pub fn translate_entry_rodata_rt32(code: &[u8], o: KernelOptions, entry: Entry, rodata: &[(u32, Vec<u32>)], ps_rt32_mask: u8) -> Result<Kernel, String> {
    translate_entry_rodata_ps(code, o, entry, rodata, ps_rt32_mask, false)
}

pub fn translate_entry_rodata_ps(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    rodata: &[(u32, Vec<u32>)],
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
) -> Result<Kernel, String> {
    let ps_absent_lane_own = !matches!(entry, Entry::Pixel(_)) || ps_absent_lane_own_enabled();
    translate_entry_rodata_ps_with_absent_lane(code, o, entry, rodata, ps_rt32_mask, ps_quad_sample_mask, ps_absent_lane_own)
}

pub fn translate_entry_rodata_ps_with_absent_lane(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    rodata: &[(u32, Vec<u32>)],
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
    ps_absent_lane_own: bool,
) -> Result<Kernel, String> {
    let compact = if matches!(entry, Entry::Kernel | Entry::Compute(_)) { compact_mode() } else { None };
    translate_entry_with(code, o, entry, compact, None, rodata.to_vec(), ps_rt32_mask, ps_quad_sample_mask, ps_absent_lane_own)
}

#[allow(clippy::too_many_arguments)]
fn translate_entry_with(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
    ps_absent_lane_own: bool,
) -> Result<Kernel, String> {
    // SSA construction recurses along the CFG (one level per guarded memory access between
    // a register's definition and its use): a thread with a large stack for big programs
    let code = code.to_vec();
    #[cfg(test)]
    let no_select_fold = super::module::NO_SELECT_FOLD.with(|c| c.get());
    #[cfg(test)]
    let no_waterfall_collapse = super::waterfall::NO_WATERFALL_COLLAPSE.with(|c| c.get());
    #[cfg(test)]
    let window_probe = super::single_window::probe::current();
    #[cfg(test)]
    let per_access_coherent_test = crate::gpu::recomp::emit::per_access_coherent_test_override();
    #[cfg(test)]
    let coherent_images_test = crate::gpu::recomp::emit::coherent_images_test_override();
    #[cfg(test)]
    let native_16bit_store_test = crate::gpu::recomp::emit::native_16bit_store_test_override();
    #[cfg(test)]
    let byte_store_check_test = crate::gpu::recomp::emit::byte_store_check_test_override();
    #[cfg(test)]
    let piece_limit_test = TEST_DISPATCH_PIECE_LIMIT.with(|c| c.get());
    #[cfg(test)]
    let uniform_mem_handles_test = crate::gpu::recomp::emit::uniform_mem_handles_test_override();
    #[cfg(test)]
    let wave_uniform_handles_test = crate::gpu::recomp::emit::wave_uniform_handles_test_override();
    #[cfg(test)]
    let x64_lds_mask_demand_test = crate::gpu::recomp::emit::x64_lds_mask_demand_test_override();
    #[cfg(test)]
    let x64_global_waitcnt_order_test = crate::gpu::recomp::emit::x64_global_waitcnt_order_test_override();
    #[cfg(test)]
    let x64_pure_lane_w32_test = crate::gpu::recomp::emit::x64_pure_lane_w32_test_override();
    #[cfg(test)]
    let x64_uniform_barrier_sync_test = crate::gpu::recomp::emit::x64_uniform_barrier_sync_test_override();
    #[cfg(test)]
    let x64_partner_present_verified_test = crate::gpu::recomp::emit::x64_partner_present_verified_test_override();
    #[cfg(test)]
    let x64_compute_linearize_test = crate::gpu::recomp::emit::x64_compute_linearize_test_override();
    #[cfg(test)]
    let two_pass_mesh_preclear_nan_test = crate::gpu::recomp::emit::two_pass_mesh_preclear_nan_test_override();
    #[cfg(test)]
    let compute_follow_samplers_test = crate::gpu::recomp::compute_follow_samplers_test_override();
    #[cfg(test)]
    let nv_user_zero_override = NV_USER_ZERO_OVERRIDE.with(|c| c.get());
    #[cfg(test)]
    let point_sample_bias_override = super::lower_image::POINT_SAMPLE_BIAS_OVERRIDE.with(|c| c.get());
    #[cfg(test)]
    let exact_rcp_override = super::lower_valu::EXACT_RCP_OVERRIDE.with(|c| c.get());
    std::thread::Builder::new()
        .name("ucl-dxil-translate".into())
        .stack_size(256 << 20)
        .spawn(move || {
            #[cfg(test)]
            super::module::NO_SELECT_FOLD.with(|c| c.set(no_select_fold));
            #[cfg(test)]
            super::waterfall::NO_WATERFALL_COLLAPSE.with(|c| c.set(no_waterfall_collapse));
            #[cfg(test)]
            let _window_probe = super::single_window::probe::enter(window_probe);
            #[cfg(test)]
            let _per_access_guard = per_access_coherent_test.map(crate::gpu::recomp::emit::set_per_access_coherent_for_test);
            #[cfg(test)]
            let _coherent_images_guard = coherent_images_test.map(crate::gpu::recomp::emit::set_coherent_images_mode_for_test);
            #[cfg(test)]
            let _native16_guard = native_16bit_store_test.map(crate::gpu::recomp::emit::set_native_16bit_store_for_test);
            #[cfg(test)]
            let _byte_store_check_guard = byte_store_check_test.map(crate::gpu::recomp::emit::set_byte_store_check_for_test);
            #[cfg(test)]
            let _piece_limit_guard = piece_limit_test.map(set_dispatch_piece_limit_for_test);
            #[cfg(test)]
            let _uniform_handles_guard = uniform_mem_handles_test.map(crate::gpu::recomp::emit::set_uniform_mem_handles_for_test);
            #[cfg(test)]
            let _wave_uniform_handles_guard = wave_uniform_handles_test.map(crate::gpu::recomp::emit::set_wave_uniform_handles_for_test);
            #[cfg(test)]
            let _lds_mask_guard = x64_lds_mask_demand_test.map(crate::gpu::recomp::emit::set_x64_lds_mask_demand_for_test);
            #[cfg(test)]
            let _global_waitcnt_guard = x64_global_waitcnt_order_test.map(crate::gpu::recomp::emit::set_x64_global_waitcnt_order_for_test);
            #[cfg(test)]
            let _pure_lane_guard = x64_pure_lane_w32_test.map(crate::gpu::recomp::emit::set_x64_pure_lane_w32_for_test);
            #[cfg(test)]
            let _uniform_barrier_guard = x64_uniform_barrier_sync_test.map(crate::gpu::recomp::emit::set_x64_uniform_barrier_sync_for_test);
            #[cfg(test)]
            let _partner_present_guard = x64_partner_present_verified_test.map(crate::gpu::recomp::emit::set_x64_partner_present_verified_for_test);
            #[cfg(test)]
            let _compute_linearize_guard = x64_compute_linearize_test.map(crate::gpu::recomp::emit::set_x64_compute_linearize_for_test);
            #[cfg(test)]
            let _two_pass_preclear_nan_guard = two_pass_mesh_preclear_nan_test.map(crate::gpu::recomp::emit::set_two_pass_mesh_preclear_nan_for_test);
            #[cfg(test)]
            let _compute_follow_samplers_guard = compute_follow_samplers_test.map(crate::gpu::recomp::set_compute_follow_samplers_for_test);
            #[cfg(test)]
            NV_USER_ZERO_OVERRIDE.with(|c| c.set(nv_user_zero_override));
            #[cfg(test)]
            super::lower_image::POINT_SAMPLE_BIAS_OVERRIDE.with(|c| c.set(point_sample_bias_override));
            #[cfg(test)]
            super::lower_valu::EXACT_RCP_OVERRIDE.with(|c| c.set(exact_rcp_override));
            let try_bsc = crate::gpu::recomp::emit::byte_store_check_wanted()
                && !FORCE_DISABLE_BYTE_STORE_CHECK.with(|c| c.get())
                && matches!(entry, Entry::Compute(_))
                && super::code_uses_subdword_store(&code);
            let res = translate_on_this_thread(&code, o, entry.clone(), compact, nest, rodata.clone(), ps_rt32_mask, ps_quad_sample_mask, ps_absent_lane_own);
            if try_bsc {
                if let Ok(ref k) = res {
                    if k.dispatch_chain.is_some() {
                        let _off = force_disable_byte_store_check();
                        let fb = BYTE_STORE_CHECK_SPLIT_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        let used = BYTE_STORE_CHECK_USED.load(std::sync::atomic::Ordering::Relaxed);
                        crate::xlog_info!(
                            "D3D12.X: byte_store_check: fell back to unchecked form (dispatch pieces): used={used}, split_fallback={fb}"
                        );
                        return translate_on_this_thread(&code, o, entry, compact, nest, rodata, ps_rt32_mask, ps_quad_sample_mask, ps_absent_lane_own);
                    }
                    BYTE_STORE_CHECK_USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            res
        })
        .map_err(|e| format!("translator thread: {e}"))?
        .join()
        .map_err(|e| {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            format!("the direct DXIL translator panicked: {msg}")
        })?
}

/// The memory windows of `mem_windows` and whether they come from the descriptor heap
/// (`recomp::HEAP_WINDOWS` in the count, `UCL_HEAP_WINDOWS=1`; Some(globallycoherent), and
/// `mems` then only counts them). Compute work across groups relies on coherent memory
/// (as the HLSL compute mode's `globallycoherent` windows).
fn mem_windows(s: &mut Shader, mem_windows: u32, coherent: bool) -> (Vec<RawUav>, Option<bool>) {
    let heap = mem_windows & crate::gpu::recomp::HEAP_WINDOWS != 0;
    let max = if heap { crate::gpu::uma::MAX_HEAP_WINDOWS as u32 } else { crate::gpu::uma::MAX_WINDOWS as u32 };
    let n = (mem_windows & !crate::gpu::recomp::WINDOW_FLAGS).clamp(1, max);
    if heap && n > 1 {
        let z = s.m.i32c(0);
        return (vec![RawUav { handle: z, binding: None }; n as usize], Some(coherent));
    }
    ((0..n).map(|k| if coherent { s.raw_uav_coherent(2 + k, 0) } else { s.raw_uav(2 + k, 0) }).collect(), None)
}

#[allow(clippy::too_many_arguments)]
fn translate_on_this_thread(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
    ps_absent_lane_own: bool,
) -> Result<Kernel, String> {
    let geo = match &entry {
        Entry::Geometry(g) => Some(g.clone()),
        _ => None,
    };
    let mut cfg = match &geo {
        Some(g) => Cfg::build_geometry(code, g.gs_start)?,
        None => Cfg::build(code)?,
    };
    let ps_mrt_map = match &entry {
        Entry::Pixel(ps) => {
            let map = crate::gpu::recomp::ps_mrt_target_map(ps, &cfg.insts);
            crate::gpu::recomp::log_ps_mrt_compact_map(code, &map);
            let mut rt_export_mask = ps_rt32_mask;
            if super::prelude::ps_direct_mrt_export_enabled() {
                for e in &ps.outputs {
                    if e.name.eq_ignore_ascii_case("SV_Target")
                        && e.index < 8
                        && matches!(e.component_type, 3 | 6)
                    {
                        rt_export_mask |= 1u8 << e.index;
                    }
                }
            }
            crate::gpu::recomp::patch_ps_32bit_exports(&mut cfg.insts, rt_export_mask, &map);
            map
        }
        _ => [None; 8],
    };
    let pos_clip_base = match &entry {
        Entry::Vertex(vs) => crate::gpu::recomp::pos_clip_base(code, &vs.outputs, vs.params.as_deref(), &cfg.insts),
        Entry::Mesh(ms) | Entry::DirectMesh { ms, .. } => {
            crate::gpu::recomp::pos_clip_base(code, &ms.outputs, ms.params.as_deref(), &cfg.insts)
        }
        _ => None,
    };
    let kernel = matches!(entry, Entry::Kernel);
    let follow_loads = !matches!(entry, Entry::Geometry(_));
    let gfx = matches!(entry, Entry::Vertex(_) | Entry::Pixel(_));
    let is_direct_mesh = matches!(entry, Entry::DirectMesh { .. });
    if gfx {
        let upper = crate::gpu::recomp::upper_lanes::analyze_for(&cfg.insts, o.wave64);
        if upper.reads.values().any(|&r| r == crate::gpu::recomp::upper_lanes::Read::Shadow) {
            return Err("graphics v_writelane spill needs the HLSL path".into());
        }
        if o.wave64 && o.split && upper.reads.values().any(|&r| r != crate::gpu::recomp::upper_lanes::Read::Native) {
            return Err("wave64 VS / PS in 32-lane waves: a read of lanes 32–63".into());
        }
    }
    let compute = matches!(entry, Entry::Compute(_));
    let split = o.wave64 && o.split && !gfx;
    if is_direct_mesh && cfg.insts.iter().any(real_lds_access) {
        return Err("direct mesh LDS access is not supported".into());
    }
    // split wave64 LDS keeps the console wave's order through the halves' meets (`Lw::writes_lds`,
    // `lanes::lds_in_order`); `UCL_X_LDS_ORDER=0` leaves that out, and the HLSL path takes it
    if split && !matches!(entry, Entry::Geometry(_)) && !crate::gpu::recomp::emit::lds_order_wanted() && cfg.insts.iter().any(real_lds_access) {
        return Err("split wave64 LDS access needs the HLSL path".into());
    }
    let leaders: BTreeSet<u64> = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
    if gfx && !crate::gpu::recomp::graphics_reductions(&cfg.insts, &leaders, o.wave64).reads.is_empty() {
        return Err("graphics whole-wave reduction needs the HLSL path".into());
    }
    let no_merge_pc = geo.as_ref().and_then(|g| g.gs_start).filter(|&s| s > 0);
    let coherent_images = crate::gpu::recomp::emit::coherent_images_for_insts(&cfg.insts, gfx || is_direct_mesh);
    let waterfall_seeds = super::waterfall::collapse_for_stage(&mut cfg, o.wave64, split, no_merge_pc, coherent_images);
    // With LDS, a removed rendezvous can also order guest memory and larger slots
    // would cut into the guest LDS. By default keep its existing exchange schedule;
    // `UCL_X64_LDS_MASK_DEMAND=1` opts into demand-only mask elimination (1-word slot,
    // 0 extra LDS bytes) paired with LDS WAW ordering; cross-half global `s_waitcnt*`
    // synchronization is opt-in via `UCL_X64_GLOBAL_WAITCNT_ORDER=1`.
    let pure_lane_split = match &entry {
        Entry::Compute(cs) if split && crate::gpu::recomp::emit::x64_pure_lane_w32_wanted() => {
            super::pure_lane::is_eligible(&cfg, cs)
        }
        _ => false,
    };
    let has_lds = cfg.insts.iter().any(real_lds_access);
    let all_masks = std::env::var_os("UCL_X64_ALL_MASKS").is_some();
    let is_mesh = matches!(entry, Entry::Mesh(_) | Entry::DirectMesh { .. });
    let precise_lds_sopk = (compute || is_mesh)
        && split
        && !pure_lane_split
        && crate::gpu::recomp::emit::x64_lds_mask_demand_wanted();
    let has_mesh_loops = is_mesh;
    let allow_batch = !has_lds || (precise_lds_sopk && allow_lds_compare_batch(&entry, &cfg.insts));
    let masks = if (compute || is_mesh)
        && split
        && !pure_lane_split
        && !all_masks
        && (!has_lds || precise_lds_sopk)
    {
        let mut plan = super::mask_exchange::plan_with(&cfg, precise_lds_sopk, allow_batch);
        if has_lds && precise_lds_sopk && allow_batch && compute
            && crate::gpu::recomp::pso::x64_execz_middle_wanted()
            && compact != Some(true)
            && !super::compact::large(&cfg) && !super::compact::atomic_candidate(&cfg)
            && !crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted()
            && crate::gpu::recomp::emit::x64_partner_present_verified_wanted()
            && !crate::gpu::recomp::emit::x64_compute_linearize_wanted()
        {
            if let Entry::Compute(cs) = &entry {
                super::lanes::execz_middle::refine(&mut cfg, cs, &waterfall_seeds, &mut plan);
            }
        }
        plan
    } else {
        Default::default()
    };
    let whole_live = if split && !pure_lane_split && !all_masks {
        let mut wl = crate::gpu::recomp::x64_masks::by_pc(&cfg.insts, kernel);
        wl.extend(masks.demand);
        Some(wl)
    } else {
        None
    };
    let track_global_order = split
        && !pure_lane_split
        && (compute || is_mesh)
        && crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted()
        && super::lanes::has_global_store_and_load(&cfg.insts);
    if matches!(entry, Entry::Pixel(_)) {
        let (xquad, add_xor_uses) = count_ps_cross_quad_add_xor(&cfg.insts);
        if xquad >= 3 && add_xor_uses > 0 {
            let h = crate::gpu::shader::fnv64(code);
            crate::xlog_info!(
                "[SHADER] PS cross-quad add/xor merge candidate: code={h:016x} xquad={xquad} add_xor_uses={add_xor_uses}"
            );
        }
    }
    let (mut lw, uses_lds_storage, storage_slot, has_s_barrier, mesh_spin) = Lw::build_with_slot(
        &cfg.insts,
        &leaders,
        o,
        &entry,
        masks.words,
        pure_lane_split,
        whole_live.clone(),
        ps_absent_lane_own,
    );
    if compute && crate::gpu::recomp::needs_coherent_mem(&cfg.insts) {
        crate::gpu::recomp::log_coherent_mem_trigger("direct", code, &cfg.insts, lw.per_access_coherent);
    }
    lw.mask_batch_end = masks.batch_end;
    lw.waterfall_seeds = waterfall_seeds.clone();
    let (sgpr_div_all, sgpr_div_at_pc, sgpr_div_branch_pcs) =
        compute_sgpr_divergence(&cfg, gfx || !waterfall_seeds.is_empty() || lw.has_ps_local_masks);
    lw.sgpr_divergent_all = sgpr_div_all;
    lw.sgpr_divergent_at_pc = sgpr_div_at_pc;
    lw.sgpr_div_branch_pcs = sgpr_div_branch_pcs;
    if super::lower_valu::exact_rcp_enabled() {
        lw.exact_rcp_pcs = super::lower_valu::find_exact_rcp_pcs(&cfg);
    }
    // In non-kernel entries, constant data after the program is only reachable via `s_getpc_b64`
    // (which supplies `CODE_ADDRESS_HI`). Without `s_getpc_b64`, probing every loaded dword against
    // `ucl_rodata` is dead code (~15% IR bloat on large wave32 compute shaders).
    if kernel || cfg.insts.iter().any(|d| d.inst.name == "S_GETPC_B64") {
        lw.rodata = rodata;
    }
    // Plan compaction BEFORE choosing `uniform_barriers` / `safe_bar` storage: the compact
    // interpreter turns the CFG into a `switch(class)` loop with `VAR_BUDGET` early exits,
    // which cannot use bare `GROUP_SYNC` and must always use `safe_barrier_sync`.
    let plan = match compact {
        _ if !compute && !kernel => None,
        Some(false) => None,
        Some(true) => super::compact::plan(&cfg, &lw),
        None => super::compact::automatic_plan(&cfg, &lw, compute && split),
    };
    if let Some(p) = &plan {
        crate::xlog_info!("[SHADER] direct DXIL compact form: {} blocks of {} kinds", p.order.len(), p.rep.len());
    }
    let mut dm_linear: Option<Vec<super::lanes::DirectMeshDagItem>> = None;
    let mut loop_break_targets: BTreeMap<usize, usize> = BTreeMap::new();
    let uniform_barriers = match &entry {
        Entry::Compute(cs) if split && plan.is_none() => {
            let total_threads: u32 = cs.threads.iter().product();
            let spin = super::lanes::SpinExchangeCtx {
                uses_spin: !pure_lane_split && total_threads >= 33,
                track_global_order,
                whole_live: &lw.whole_live,
                batch_end: &lw.mask_batch_end,
            };
            if !pure_lane_split
                && total_threads > 32
                && crate::gpu::recomp::emit::x64_partner_present_verified_wanted()
            {
                match super::lanes::cfg_compute_partner_present_safe(
                    &cfg,
                    cs,
                    &waterfall_seeds,
                    &spin,
                ) {
                    Some(super::lanes::ComputePartnerPlan::NoSync) => {
                        lw.partner = Partner::Missing;
                        record_compute_partner_telemetry(PartnerTelemetryKind::Missing);
                        true
                    }
                    Some(super::lanes::ComputePartnerPlan::Present(breaks)) => {
                        lw.partner = Partner::Present;
                        loop_break_targets = breaks;
                        record_compute_partner_telemetry(PartnerTelemetryKind::PresentDirect);
                        true
                    }
                    None => {
                        let compute_init_taint = if cs.tg_size {
                            let s = cs.user_sgprs + cs.tgid.iter().filter(|&&b| b).count() as u32;
                            if s < 106 { 1u128 << s } else { 0 }
                        } else {
                            0
                        };
                        if crate::gpu::recomp::emit::x64_compute_linearize_wanted()
                            && cfg.blocks.len() <= 256
                        {
                            if let Some(items) = super::lanes::plan_linearize(
                                &cfg,
                                total_threads,
                                o.wave64,
                                split,
                                super::lanes::LinearizeBarrierMode::Linearize,
                                compute_init_taint,
                                &waterfall_seeds,
                                &spin,
                            ) {
                                lw.partner = Partner::Present;
                                dm_linear = Some(items);
                                record_compute_partner_telemetry(PartnerTelemetryKind::PresentLinear);
                                true
                            } else if crate::gpu::recomp::emit::x64_uniform_barrier_sync_wanted() {
                                record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                                super::lanes::cfg_barriers_are_workgroup_uniform(
                                    &cfg,
                                    cs,
                                    &waterfall_seeds,
                                    &spin,
                                )
                            } else {
                                record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                                false
                            }
                        } else if crate::gpu::recomp::emit::x64_uniform_barrier_sync_wanted() {
                            record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                            super::lanes::cfg_barriers_are_workgroup_uniform(
                                &cfg,
                                cs,
                                &waterfall_seeds,
                                &spin,
                            )
                        } else {
                            record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                            false
                        }
                    }
                }
            } else if crate::gpu::recomp::emit::x64_uniform_barrier_sync_wanted() {
                if !pure_lane_split && total_threads > 32 {
                    record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                }
                super::lanes::cfg_barriers_are_workgroup_uniform(&cfg, cs, &waterfall_seeds, &spin)
            } else {
                if !pure_lane_split && total_threads > 32 {
                    record_compute_partner_telemetry(PartnerTelemetryKind::Spin);
                }
                false
            }
        }
        Entry::Mesh(ms)
            if split
                && ms.threads > 32
                && crate::gpu::recomp::emit::x64_partner_present_verified_wanted() =>
        {
            let has_mem_writes = super::lanes::has_any_mem_store_or_atomic(&cfg.insts);
            let elide_s_barrier = !has_lds && !has_mem_writes;
            let spin = super::lanes::SpinExchangeCtx {
                uses_spin: true,
                track_global_order,
                whole_live: &lw.whole_live,
                batch_end: &lw.mask_batch_end,
            };
            if let Some(breaks) = super::lanes::cfg_direct_mesh_sync_uniform_with_breaks(
                &cfg,
                ms.threads,
                o.wave64,
                split,
                elide_s_barrier,
                &waterfall_seeds,
                &spin,
            ) {
                lw.partner = Partner::Present;
                lw.direct_mesh_elide_barrier = elide_s_barrier;
                if !elide_s_barrier && has_s_barrier && (lw.track_global_order || has_mem_writes) {
                    lw.group_uav_fence = super::ops::barrier::UAV_FENCE_THREAD_GROUP;
                }
                loop_break_targets = breaks;
                true
            } else if !has_lds {
                if let Some(items) = super::lanes::plan_direct_mesh_linearize(
                    &cfg,
                    ms.threads,
                    o.wave64,
                    split,
                    elide_s_barrier,
                    &waterfall_seeds,
                    &spin,
                ) {
                    lw.partner = Partner::Present;
                    lw.direct_mesh_elide_barrier = elide_s_barrier;
                    dm_linear = Some(items);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        }
        Entry::DirectMesh { ms, .. } => {
            // NVIDIA ms_6_6 serializes warps between `GROUP_SYNC` barriers, so `Partner::Spin`
            // and `safe_bar` spin loops always time out. DirectMesh therefore uses `Partner::Present`
            // (`GROUP_SYNC`), elides store-free NGG `S_BARRIER`s, and either proves all interior
            // sync points workgroup-uniform or lowers them in lockstep Condensation-DAG order.
            let elide_s_barrier = !super::lanes::has_any_mem_store_or_atomic(&cfg.insts);
            lw.direct_mesh_elide_barrier = elide_s_barrier;
            if !elide_s_barrier && has_s_barrier {
                lw.group_uav_fence = super::ops::barrier::UAV_FENCE_THREAD_GROUP;
            }
            let spin = super::lanes::SpinExchangeCtx {
                uses_spin: split && ms.threads > 32,
                track_global_order,
                whole_live: &lw.whole_live,
                batch_end: &lw.mask_batch_end,
            };
            if let Some(breaks) = super::lanes::cfg_direct_mesh_sync_uniform_with_breaks(
                &cfg,
                ms.threads,
                o.wave64,
                split,
                elide_s_barrier,
                &waterfall_seeds,
                &spin,
            ) {
                loop_break_targets = breaks;
            } else {
                let Some(items) = super::lanes::plan_direct_mesh_linearize(
                    &cfg,
                    ms.threads,
                    o.wave64,
                    split,
                    elide_s_barrier,
                    &waterfall_seeds,
                    &spin,
                ) else {
                    return Err("direct mesh interior sync is not uniform or linearizable".into());
                };
                dm_linear = Some(items);
            }
            true
        }
        _ => false,
    };
    let mesh_spin = mesh_spin && lw.partner == Partner::Spin;
    lw.uniform_barriers = uniform_barriers;
    let needs_dm_loop_any = dm_linear
        .as_deref()
        .is_some_and(super::lanes::dm_linear_needs_loop_any);
    let guest_lds_bytes = match &entry {
        Entry::Compute(cs) => cs.lds_bytes,
        _ => None,
    };
    let dm_loop_any = if compact_lds::enabled() && compact_lds::install(
        &mut lw, &entry, &cfg, uses_lds_storage, storage_slot, has_s_barrier, mesh_spin,
        uniform_barriers, needs_dm_loop_any,
    ) {
        None
    } else {
        lw.finalize_storage(
            uses_lds_storage,
            storage_slot,
            has_s_barrier,
            mesh_spin,
            uniform_barriers,
            needs_dm_loop_any,
            guest_lds_bytes,
        )?
    };
    if compute && split && lw.partner == Partner::Present && !lw.present_double_buf {
        let n = PARTNER_SINGLE_BUF_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() || n % 64 == 0 {
            crate::xlog_info!(
                "dxil split-wave64 Partner::Present single-buffer fallback #{n}: lds={uses_lds_storage} guest_lds_bytes={guest_lds_bytes:?} xslot={} waves={} lds_top={}",
                lw.xslot,
                lw.waves,
                lw.lds_top,
            );
        }
    }
    let uses_lds = lw.lds.is_some();
    let res = lw.res;
    let io = lw.init.io.expect("the I/O buffer");
    let mut split_tid = None;
    let mut linear_tid = None;
    // a compute program: whether this group runs (`compute_init`: not past a folded dispatch's count)
    let mut group_runs = None;
    let numthreads = match &entry {
        Entry::Kernel => {
            lw.setup_lanes();
            let lane = lw.lane;
            let k = lw.c((KERNEL_VGPRS * 4) as u32);
            let b = lw.mul(lane, k);
            let base = lw.addc(b, (KERNEL_SGPRS * 4) as u32);
            lw.init.vgpr_base = Some(base);
            [if o.wave64 { 64 } else { 32 }, 1, 1]
        }
        Entry::Compute(cs) => {
            let (tid, gtid) = lw.setup_lanes_compute(cs.threads, uses_lds);
            linear_tid = Some(tid);
            lw.safe_barrier_init();
            if split && !uses_lds && cs.threads == [64, 1, 1] { split_tid = Some(tid); }
            group_runs = Some(compute_init(&mut lw, cs, tid, gtid));
            cs.threads
        }
        Entry::Mesh(ms) => {
            let (tid, _) = lw.setup_lanes_compute([ms.threads, 1, 1], uses_lds);
            linear_tid = Some(tid);
            lw.safe_barrier_init();
            mesh_init(&mut lw, ms, tid, io, pos_clip_base);
            [ms.threads, 1, 1]
        }
        Entry::DirectMesh { ms, ps_inputs, guest_wave64 } => {
            let (tid, _) = lw.setup_lanes_compute([ms.threads, 1, 1], false);
            linear_tid = Some(tid);
            lw.safe_barrier_init();
            // `ucl_dm_loop_any[2]` (when `needs_dm_loop_any`) is already allocated in `finalize_storage`
            // above and therefore already included in `lw.s.m.global_bytes_layout(3, false)`.
            super::lower_direct_mesh::direct_mesh_init(
                &mut lw,
                ms,
                ps_inputs.as_deref(),
                *guest_wave64,
                &cfg,
                tid,
                io,
                pos_clip_base,
                0,
            )?;
            [ms.threads, 1, 1]
        }
        Entry::Geometry(g) => {
            let (tid, _) = lw.setup_lanes_compute([64, 1, 1], uses_lds);
            let used: BTreeSet<u64> = cfg.insts.iter().flat_map(|d| {
                let (r, w) = crate::gpu::rdna2::vgpr_uses(d);
                r.into_iter().chain(w)
            }).collect();
            geom_init(&mut lw, g, tid, io, &used);
            [64, 1, 1]
        }
        Entry::Vertex(vs) => {
            lw.setup_lanes_gfx();
            let used: BTreeSet<u64> = cfg.insts.iter().flat_map(|d| {
                let (r, w) = crate::gpu::rdna2::vgpr_uses(d);
                r.into_iter().chain(w)
            }).collect();
            lw.setup_vertex(vs, &used, pos_clip_base);
            [1, 1, 1]
        }
        Entry::Pixel(ps) => {
            lw.setup_lanes_gfx();
            let modes = crate::gpu::recomp::emit::ps_attr_modes(&cfg.insts, ps.input_ena);
            let writes_coverage = cfg.insts.iter().any(|d| {
                if d.enc.name != "ENC_EXP" {
                    return false;
                }
                let tgt = crate::gpu::rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
                if tgt != 8 {
                    return false;
                }
                let en = crate::gpu::rdna2::field_value(d.enc, &d.words, "EN").unwrap_or(0);
                let compr = crate::gpu::rdna2::field_value(d.enc, &d.words, "COMPR").unwrap_or(0) != 0;
                if compr { en & 0xC != 0 } else { en & 0x4 != 0 }
            });
            lw.setup_pixel(ps, &modes, ps_mrt_map, writes_coverage, ps_quad_sample_mask);
            [1, 1, 1]
        }
    };
    // Entry setup may contain real control flow (compute dispatch limits use a guarded
    // prologue). The program must start after that prologue's join, not by appending another
    // branch to the already-terminated physical entry block.
    let prologue = lw.cur();
    // the HLSL kernel loads and stores every register its emitted instructions name: all of
    // them in a program with branches, those up to the first s_endpgm in straight-line code
    let branchy = cfg.insts.iter().any(|d| crate::gpu::rdna2::branch_target(d).is_some());
    (lw.dyn_rm, lw.has_f64_round_op) = super::lower::round_modes(&cfg.insts, !branchy);
    lw.f32_rm = super::lower_round::f32_round_writes(&cfg.insts);
    for d in cfg.insts.iter().filter(|_| kernel) {
        if !branchy && d.inst.name.starts_with("S_ENDPGM") {
            break;
        }
        let (sr, sw) = crate::gpu::rdna2::sgpr_uses(d);
        let (vr, vw) = crate::gpu::rdna2::vgpr_uses(d);
        for r in sr.into_iter().chain(sw) {
            lw.init.touched.insert(r as u32);
        }
        for r in vr.into_iter().chain(vw).filter(|&r| r < 256) {
            lw.init.touched.insert(VAR_VGPR + r as u32);
        }
    }

    let n = cfg.blocks.len();
    let mut heads: Vec<Option<Block>> = vec![None; n];
    let entry = *cfg.rpo.first().ok_or("empty program")?;
    // split geometry mode: the GS's first block is entered from the phase switch (one edge)
    // instead of from the ES blocks that jump there
    if let (Some(g), true) = (&geo, split) {
        let gs_block = (0..n).find(|&b| g.gs_start.is_some_and(|s| s > 0 && cfg.blocks[b].pc == s));
        if let Some(t) = gs_block {
            let gs_preds = cfg.blocks[t].preds.iter().filter(|&&p| cfg.blocks[p].pc >= g.gs_start.unwrap_or(0)).count();
            let es = cfg.blocks[t].preds.len() > gs_preds;
            heads[t] = Some(lw.block(Some(gs_preds + es as usize)));
        }
    }
    // a compute or mesh program's loops: each entry has its own count of passes besides the lane's budget
    let passes = if (compute || has_mesh_loops) && plan.is_none() && !cfg.headers.is_empty() {
        Some(loop_passes(&mut lw, &cfg, numthreads.iter().product()))
    } else {
        None
    };
    // Divergent sync-free loops upstream of a `GROUP_SYNC` break out to their post-loop target on
    // pass/budget exhaustion and use a separate divergent loop budget so shared `VAR_BUDGET` stays
    // workgroup-uniform across all waves and never strands sibling waves at a later `GROUP_SYNC`.
    let div_budget_var = (plan.is_none() && dm_linear.is_none() && !loop_break_targets.is_empty()).then(|| {
        let v = lw.tmp_var();
        let cur = lw.cur();
        let before = lw.s.m.set_insert_before_term(true);
        lw.s.m.set_block(lw.init.entry);
        let init = lw.c(LOOP_BUDGET);
        lw.wr(v, init);
        lw.s.m.set_block(cur);
        lw.s.m.set_insert_before_term(before);
        v
    });
    let mut extra_break_preds = vec![0usize; n];
    if plan.is_none() && dm_linear.is_none() {
        for &brk in loop_break_targets.values() {
            if passes.is_some() {
                extra_break_preds[brk] += 1;
            }
            if div_budget_var.is_some() {
                extra_break_preds[brk] += 1;
            }
        }
    }
    let mut head = |lw: &mut Lw, b: usize| -> Block {
        if let Some(h) = heads[b] {
            return h;
        }
        let preds = cfg.blocks[b].preds.len() + (b == entry) as usize + extra_break_preds[b];
        let h = lw.block(Some(preds));
        heads[b] = Some(h);
        h
    };
    // geometry mode: which blocks are GS code; the split form runs the ES in both hardware
    // waves, then (`switch`: a group barrier) the GS in the lower one with fresh registers
    let gs_start = geo.as_ref().and_then(|g| g.gs_start);
    let in_gs = |b: usize| gs_start.is_some_and(|s| cfg.blocks[b].pc >= s);
    let two_phase = split && gs_start.is_some_and(|s| s > 0);
    let gs_only = split && gs_start == Some(0);
    let es_xn = lw.xn;
    if gs_only {
        lw.partner = Partner::Missing;
        lw.xn = lw.c(0);
    }
    let h0 = if plan.is_some() {
        lw.block(None)
    } else if dm_linear.is_some() {
        lw.block(Some(1))
    } else {
        head(&mut lw, entry)
    };
    let exit = lw.block(None);
    // where `Block(0)` goes
    let mut first = h0;
    let mut spin_exit_guard = None;
    if gs_only {
        // the GS alone: in the lower hardware wave only
        let gate = lw.block(Some(1));
        lw.edge(prologue, gate);
        lw.s.m.set_block(gate);
        let up = lw.upper;
        lw.cond_br(up, exit, h0);
    } else if let Some(st) = group_runs {
        // a folded dispatch's groups past the console's count leave at once (the whole group:
        // no barrier waits on them), and the lanes past a thread limit (`compute_gate`) unless
        // the program has a group barrier, `Partner::Present` (`GROUP_SYNC` exchanges) or turns
        // lanes on itself (`turns_lanes_on`: it reads the registers of all of them)
        let gate = lw.block(Some(1));
        lw.edge(prologue, gate);
        lw.s.m.set_block(gate);
        let leave = !has_s_barrier && lw.partner != Partner::Present && !crate::gpu::recomp::lanes_on::turns_lanes_on(&cfg.insts);
        let runs = compute_gate(&mut lw, &st, leave);
        if leave && lw.partner == Partner::Spin {
            spin_exit_guard = Some(runs);
        }
        lw.cond_br(runs, h0, exit);
        first = gate;
    } else {
        lw.edge(prologue, h0);
    }
    let switch = if two_phase { Some(lw.block(None)) } else { None };
    lw.xdead_exit = ((compute || (is_mesh && !is_direct_mesh)) && !uniform_barriers).then_some(exit);
    // scalar loads the program repeats keep their first values (all single-entry stages;
    // two-phase split Geometry enters GS blocks via `switch` outside the CFG)
    let reloads = if follow_loads && dm_linear.is_none() {
        super::reload::analyze_with_seeds(&cfg, &lw.waterfall_seeds)
    } else {
        Default::default()
    };
    let mut gs_entry: Option<usize> = None;
    if let Some(p) = &plan {
        match nest {
            Some(n) => super::compact::emit_with_nest(&mut lw, &cfg, p, h0, exit, n)?,
            None => super::compact::emit(&mut lw, &cfg, p, h0, exit)?,
        }
    } else if let Some(items) = &dm_linear {
        emit_direct_mesh_linearized(&mut lw, &cfg, items, entry, h0, exit, linear_tid, dm_loop_any, passes.as_ref())?;
    }
    let exec_inv_headers = if plan.is_none() && dm_linear.is_none() && !two_phase {
        Lw::invariant_loop_sgprs(&cfg)
    } else {
        BTreeMap::new()
    };
    for &b in cfg.rpo.iter().filter(|_| plan.is_none() && dm_linear.is_none()) {
        let h = head(&mut lw, b);
        lw.s.m.set_block(h);
        if let Some(&(expected_entry_preds, written_mask)) = exec_inv_headers.get(&b) {
            if !lw.ssa.is_sealed(h) {
                let preds = lw.ssa.preds(h);
                if !preds.is_empty() && preds.len() == expected_entry_preds {
                    let mut cands: Vec<u32> = lw
                        .init
                        .touched
                        .iter()
                        .copied()
                        .filter(|&v| (v <= 105 || v == 126 || v == 127) && (written_mask >> v) & 1 == 0)
                        .collect();
                    if (written_mask >> 126) & 1 == 0 && !cands.contains(&126) {
                        cands.push(126);
                    }
                    if lw.wave64 && (written_mask >> 127) & 1 == 0 && !cands.contains(&127) {
                        cands.push(127);
                    }
                    for v in cands {
                        let v0 = lw.rd_at(preds[0], v);
                        if preds[1..].iter().all(|&p| lw.rd_at(p, v) == v0) {
                            lw.ssa.write(h, v, v0);
                        }
                    }
                }
            }
        }
        let es_block = two_phase && !in_gs(b);
        if two_phase {
            if in_gs(b) {
                lw.partner = Partner::Missing;
                lw.xn = lw.c(0);
            } else {
                lw.partner = Partner::Present;
                lw.xn = es_xn;
            }
        }
        let end = if es_block { switch.unwrap() } else { exit };
        if cfg.headers.contains(&b) {
            let (loop_end, budget_var) = match loop_break_targets.get(&b) {
                Some(&brk) => (head(&mut lw, brk), div_budget_var.unwrap_or(VAR_BUDGET)),
                None => (end, VAR_BUDGET),
            };
            if let Some((cap, inside)) = &passes {
                // this entry of the loop has a pass less (`Em::loop_guard`'s `ucl_n<k>`), and the
                // loops directly inside it start afresh. In a reducible CFG every path that enters
                // a loop, first or again, passes the head of the loop around it, which lies outside
                // the inner one: a reset there is one on each entry. A loop that runs out leaves to
                // `loop_end` (`end`, or the post-loop break block when a divergent sync-free loop
                // precedes a workgroup `GROUP_SYNC`).
                let var = VAR_LOOP_PASSES + b as u32;
                let n = lw.rd(var);
                let none = lw.cmpc(Pred::Eq, n, 0);
                let cont = lw.block(Some(1));
                lw.cond_br(none, loop_end, cont);
                lw.s.m.set_block(cont);
                let one = lw.c(1);
                let n = lw.sub(n, one);
                lw.wr(var, n);
                for &c in inside.get(&b).into_iter().flatten() {
                    lw.wr(VAR_LOOP_PASSES + c as u32, *cap);
                }
            }
            // a lane's loop iterations are capped (the recompiler's LOOP_GUARD)
            let left = lw.rd(budget_var);
            let none = lw.cmpc(Pred::Eq, left, 0);
            let cont = lw.block(Some(1));
            lw.cond_br(none, loop_end, cont);
            lw.s.m.set_block(cont);
            let one = lw.c(1);
            let l = lw.sub(left, one);
            lw.wr(budget_var, l);
        }
        for &i in &cfg.blocks[b].insts {
            lw.reload = reloads.get(b, i);
            lw.inst(&cfg.insts[i])?;
        }
        lw.reload = None;
        match cfg.blocks[b].term {
            Term::Jump(t) if es_block && in_gs(t) => {
                // the ES's s_setpc_b64 into the GS: through the phase switch
                gs_entry = Some(t);
                lw.br(end);
            }
            Term::Jump(t) => {
                let t = head(&mut lw, t);
                lw.br(t);
            }
            Term::Cond(i, t, f) => {
                let c = lw.branch_cond(&cfg.insts[i])?;
                let (t, f) = (head(&mut lw, t), head(&mut lw, f));
                lw.cond_br(c, t, f);
            }
            Term::End => lw.br(end),
        }
    }
    if let Some(sw) = switch {
        lw.s.m.set_block(sw);
        lw.seal(sw);
        lw.partner = Partner::Present;
        lw.xn = es_xn;
        lw.s.barrier(super::ops::barrier::GROUP_SYNC);
        match gs_entry {
            Some(t) => {
                let gs = lw.block(Some(1));
                let up = lw.upper;
                lw.cond_br(up, exit, gs);
                lw.s.m.set_block(gs);
                let vars: Vec<u32> = lw.init.touched.iter().copied().filter(|&v| v < VAR_BUDGET && v != VAR_SCC && v != 126 && v != 127).collect();
                lw.geom_gs_phase_registers(&vars);
                let h = head(&mut lw, t);
                lw.br(h);
            }
            None => lw.br(exit),
        }
    }
    lw.xdead_exit = None;
    if let Some(dead) = lw.mesh_dead.take() {
        lw.s.m.set_block(dead);
        lw.seal(dead);
        let first = lw.s.wave_is_first_lane();
        let _ = lw.guarded(first, &mut |lw| {
            let rec = lw.mesh.as_ref().expect("mesh").rec;
            let res = lw.res.expect("mesh res");
            let off = lw.shlc(rec, 2);
            let z = lw.c(0);
            lw.s.raw_store(res, off, &[z, z]);
            Ok(())
        });
        lw.br(exit);
    }
    lw.s.m.set_block(exit);
    lw.seal(exit);
    // the epilogue uses values of the program's blocks, which were created after `exit`: it goes
    // into a block of its own after them (only a phi may refer to a later block's value).
    // In compact mode, `tail` has no SSA predecessors so epilogue reads load directly from
    // `Init::slots` via `exit` without emitting a phi in `exit` before `Init::load`.
    let tail = if plan.is_some() {
        let t = lw.block(Some(0));
        lw.s.m.br(t);
        t
    } else {
        let t = lw.block(Some(1));
        lw.br(t);
        t
    };
    lw.s.m.set_block(tail);
    lw.safe_barrier_exit();
    if let Some(entered) = spin_exit_guard {
        let _ = lw.guarded(entered, &mut |lw| {
            lw.spin_exchange_exit();
            Ok(())
        });
    } else {
        lw.spin_exchange_exit();
    }
    if let (Some(res), true) = (res, kernel) {
        store_registers(&mut lw, res);
    }
    if gfx {
        lw.finish_gfx();
    }
    if lw.direct_mesh.is_some() {
        lw.direct_mesh_epilogue()?;
    }
    if geo.is_some() {
        if split {
            // the record comes from the lower hardware wave (the GS phase's)
            let epi = lw.block(Some(1));
            let done = lw.block(Some(2));
            let up = lw.upper;
            lw.cond_br(up, done, epi);
            lw.s.m.set_block(epi);
            lw.geom_epilogue();
            lw.br(done);
            lw.s.m.set_block(done);
        } else {
            lw.geom_epilogue();
        }
    }
    lw.s.m.ret();
    lw.s.m.set_block(prologue);
    lw.s.m.br(first);
    let hw = if split || !o.wave64 { 32 } else { 64 };
    let limit = if compute && (!split || split_tid.is_some()) { dispatch_piece_limit() } else { 0 };
    lw.finish_dispatch(numthreads, hw, limit, split_tid)
}

/// Emit a Condensation-DAG lockstep-linearized DirectMesh / two-pass Mesh shader
/// (`Partner::Present`) where every sync block sits in unconditional top-level (or `SyncLoop`-body)
/// control flow (predicating writes and guarding memory ops on `cur_blk == b` when `!always_run`),
/// while non-sync blocks and sync-free natural loops execute inside `guarded(cur_blk == id)`.
/// Single-level sync-bearing natural loops step either in zero-TGSM uniform lockstep or via an
/// 8-byte double-buffered `ucl_dm_loop_any[2]` groupshared flag.
#[allow(clippy::too_many_arguments)]
fn emit_direct_mesh_linearized(
    lw: &mut Lw,
    cfg: &Cfg,
    items: &[super::lanes::DirectMeshDagItem],
    entry: usize,
    h0: Block,
    exit: Block,
    linear_tid: Option<Value>,
    dm_loop_any: Option<(super::ops::GroupShared, u32)>,
    passes: Option<&(Value, std::collections::BTreeMap<usize, Vec<usize>>)>,
) -> Result<(), String> {
    lw.s.m.set_block(h0);
    let cur_blk_var = lw.tmp_var();
    let init_blk = lw.c(entry as u32);
    lw.wr(cur_blk_var, init_blk);
    emit_dm_dag_items(lw, cfg, items, cur_blk_var, linear_tid, dm_loop_any, passes, false)?;
    lw.br(exit);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_dm_dag_items(
    lw: &mut Lw,
    cfg: &Cfg,
    items: &[super::lanes::DirectMeshDagItem],
    cur_blk_var: u32,
    linear_tid: Option<Value>,
    dm_loop_any: Option<(super::ops::GroupShared, u32)>,
    passes: Option<&(Value, std::collections::BTreeMap<usize, Vec<usize>>)>,
    force_guarded: bool,
) -> Result<(), String> {
    use super::lanes::DirectMeshDagItem;
    const SENTINEL_EXIT: u32 = u32::MAX;

    let eval_next = |lw: &mut Lw, b: usize| -> Result<Value, String> {
        Ok(match cfg.blocks[b].term {
            Term::Jump(t) => lw.c(t as u32),
            Term::Cond(bi, t, f) => {
                let c = lw.branch_cond(&cfg.insts[bi])?;
                let fv = lw.c(f as u32);
                lw.selc(c, t as u32, fv)
            }
            Term::End => lw.c(SENTINEL_EXIT),
        })
    };

    for item in items {
        match item {
            DirectMeshDagItem::Block { b, has_sync, always_run } => {
                let b = *b;
                if *always_run && !force_guarded {
                    for &i in &cfg.blocks[b].insts {
                        lw.inst(&cfg.insts[i])?;
                    }
                    let next = eval_next(lw, b)?;
                    lw.wr(cur_blk_var, next);
                } else if *has_sync {
                    let cur = lw.rd(cur_blk_var);
                    let run = lw.cmpc(Pred::Eq, cur, b as u32);
                    lw.block_guard = Some(run);
                    let res = (|| -> Result<(), String> {
                        for &i in &cfg.blocks[b].insts {
                            lw.inst(&cfg.insts[i])?;
                        }
                        Ok(())
                    })();
                    lw.block_guard = None;
                    res?;
                    let next = eval_next(lw, b)?;
                    let updated = lw.sel(run, next, cur);
                    lw.wr(cur_blk_var, updated);
                } else {
                    let cur = lw.rd(cur_blk_var);
                    let run = lw.cmpc(Pred::Eq, cur, b as u32);
                    lw.guarded(run, &mut |lw| {
                        for &i in &cfg.blocks[b].insts {
                            lw.inst(&cfg.insts[i])?;
                        }
                        let next = eval_next(lw, b)?;
                        lw.wr(cur_blk_var, next);
                        Ok(())
                    })?;
                }
            }
            DirectMeshDagItem::Loop { header, blocks } => {
                let cur = lw.rd(cur_blk_var);
                let run = lw.cmpc(Pred::Eq, cur, *header as u32);
                lw.guarded(run, &mut |lw| {
                    let mut in_loop: HashMap<usize, Block> = HashMap::with_capacity(blocks.len());
                    for &b in blocks {
                        in_loop.insert(b, lw.block(None));
                    }
                    let loop_exit = lw.block(None);
                    let budget_exit = lw.block(None);
                    let hdr_blk = in_loop[header];
                    lw.br(hdr_blk);

                    for &b in blocks {
                        let bh = in_loop[&b];
                        lw.s.m.set_block(bh);
                        if cfg.headers.contains(&b) {
                            if let Some((cap, inside)) = passes {
                                let var = VAR_LOOP_PASSES + b as u32;
                                let n = lw.rd(var);
                                let none = lw.cmpc(Pred::Eq, n, 0);
                                let cont = lw.block(Some(1));
                                lw.cond_br(none, budget_exit, cont);
                                lw.s.m.set_block(cont);
                                let one = lw.c(1);
                                let n = lw.sub(n, one);
                                lw.wr(var, n);
                                for &c in inside.get(&b).into_iter().flatten() {
                                    lw.wr(VAR_LOOP_PASSES + c as u32, *cap);
                                }
                            }
                            let left = lw.rd(VAR_BUDGET);
                            let none = lw.cmpc(Pred::Eq, left, 0);
                            let cont = lw.block(Some(1));
                            lw.cond_br(none, budget_exit, cont);
                            lw.s.m.set_block(cont);
                            let one = lw.c(1);
                            let l = lw.sub(left, one);
                            lw.wr(VAR_BUDGET, l);
                        }
                        for &i in &cfg.blocks[b].insts {
                            lw.inst(&cfg.insts[i])?;
                        }
                        match cfg.blocks[b].term {
                            Term::Jump(t) => {
                                if let Some(&tb) = in_loop.get(&t) {
                                    lw.br(tb);
                                } else {
                                    let tv = lw.c(t as u32);
                                    lw.wr(cur_blk_var, tv);
                                    lw.br(loop_exit);
                                }
                            }
                            Term::Cond(bi, t, f) => {
                                let c = lw.branch_cond(&cfg.insts[bi])?;
                                let (tb, t_out) = match in_loop.get(&t) {
                                    Some(&blk) => (blk, None),
                                    None => {
                                        let tr = lw.block(Some(1));
                                        (tr, Some((tr, t as u32)))
                                    }
                                };
                                let (fb, f_out) = match in_loop.get(&f) {
                                    Some(&blk) => (blk, None),
                                    None => {
                                        let tr = lw.block(Some(1));
                                        (tr, Some((tr, f as u32)))
                                    }
                                };
                                lw.cond_br(c, tb, fb);
                                for (tr, target_id) in t_out.into_iter().chain(f_out) {
                                    lw.s.m.set_block(tr);
                                    let tv = lw.c(target_id);
                                    lw.wr(cur_blk_var, tv);
                                    lw.br(loop_exit);
                                }
                            }
                            Term::End => {
                                let tv = lw.c(SENTINEL_EXIT);
                                lw.wr(cur_blk_var, tv);
                                lw.br(loop_exit);
                            }
                        }
                    }

                    lw.seal(budget_exit);
                    lw.s.m.set_block(budget_exit);
                    let end_v = lw.c(SENTINEL_EXIT);
                    lw.wr(cur_blk_var, end_v);
                    lw.br(loop_exit);

                    for &b in blocks {
                        lw.seal(in_loop[&b]);
                    }
                    lw.seal(loop_exit);
                    lw.s.m.set_block(loop_exit);
                    Ok(())
                })?;
            }
            DirectMeshDagItem::SyncLoop { header, body_items, uniform_lockstep } => {
                let header = *header;
                // Loop-local uniform iteration cap: initialized identically across all waves so
                // divergent inner sync-free loops can never cause asymmetric budget exits.
                let iter_var = lw.tmp_var();
                let cap_val = passes
                    .map(|&(cap, _)| cap)
                    .unwrap_or_else(|| lw.c(LOOP_BUDGET));
                lw.wr(iter_var, cap_val);

                if *uniform_lockstep {
                    let loop_head = lw.block(None);
                    let loop_check_cap = lw.block(Some(1));
                    let loop_timeout = lw.block(Some(1));
                    let loop_body = lw.block(Some(1));
                    let loop_done = lw.block(Some(2));
                    lw.br(loop_head);

                    lw.s.m.set_block(loop_head);
                    let cur = lw.rd(cur_blk_var);
                    let active = lw.cmpc(Pred::Eq, cur, header as u32);
                    lw.cond_br(active, loop_check_cap, loop_done);

                    lw.s.m.set_block(loop_check_cap);
                    let left = lw.rd(iter_var);
                    let exhausted = lw.cmpc(Pred::Eq, left, 0);
                    lw.cond_br(exhausted, loop_timeout, loop_body);

                    lw.s.m.set_block(loop_timeout);
                    let end_v = lw.c(SENTINEL_EXIT);
                    lw.wr(cur_blk_var, end_v);
                    lw.br(loop_done);

                    lw.s.m.set_block(loop_body);
                    let one = lw.c(1);
                    let left2 = lw.sub(left, one);
                    lw.wr(iter_var, left2);
                    if let Some((cap, inside)) = passes {
                        for &c in inside.get(&header).into_iter().flatten() {
                            lw.wr(VAR_LOOP_PASSES + c as u32, *cap);
                        }
                    }
                    emit_dm_dag_items(lw, cfg, body_items, cur_blk_var, linear_tid, dm_loop_any, passes, true)?;
                    lw.br(loop_head);

                    lw.seal(loop_head);
                    lw.s.m.set_block(loop_done);
                } else {
                    // Double-buffered 8-byte TGSM lockstep coordination (carved inside `ucl_lds[8192]`
                    // when LDS is active to stay <= 32 KiB, or `ucl_dm_loop_any[2]` otherwise):
                    // guarantees zero WAR/WAW races even when a body iteration executes 0 barriers.
                    let (tgsm, tgsm_base) = dm_loop_any
                        .expect("dm_loop_any storage must be allocated for divergent SyncLoop");
                    let tid = linear_tid.unwrap_or_else(|| lw.s.flattened_thread_id_in_group());
                    let is_tid0 = lw.cmpc(Pred::Eq, tid, 0);
                    lw.guarded(is_tid0, &mut |lw| {
                        let z = lw.c(0);
                        let i0 = lw.c(tgsm_base);
                        let i1 = lw.c(tgsm_base + 1);
                        lw.s.gs_store(tgsm, i0, z);
                        lw.s.gs_store(tgsm, i1, z);
                        Ok(())
                    })?;
                    lw.s.barrier(super::ops::barrier::GROUP_SYNC);

                    let parity_var = lw.tmp_var();
                    let z0 = lw.c(0);
                    lw.wr(parity_var, z0);

                    let loop_head = lw.block(None);
                    let loop_timeout = lw.block(Some(1));
                    let loop_probe = lw.block(Some(1));
                    let loop_body = lw.block(Some(1));
                    let loop_done = lw.block(Some(2));
                    lw.br(loop_head);

                    lw.s.m.set_block(loop_head);
                    let left = lw.rd(iter_var);
                    let exhausted = lw.cmpc(Pred::Eq, left, 0);
                    lw.cond_br(exhausted, loop_timeout, loop_probe);

                    lw.s.m.set_block(loop_timeout);
                    let cur_t = lw.rd(cur_blk_var);
                    let still_in = lw.cmpc(Pred::Eq, cur_t, header as u32);
                    let nxt_t = lw.selc(still_in, SENTINEL_EXIT, cur_t);
                    lw.wr(cur_blk_var, nxt_t);
                    lw.br(loop_done);

                    lw.s.m.set_block(loop_probe);
                    let parity = lw.rd(parity_var);
                    let one = lw.c(1);
                    let next_slot = lw.xor(parity, one);
                    let cur_idx = if tgsm_base == 0 { parity } else { lw.addc(parity, tgsm_base) };
                    let next_idx = if tgsm_base == 0 { next_slot } else { lw.addc(next_slot, tgsm_base) };
                    let cur_p = lw.rd(cur_blk_var);
                    let active = lw.cmpc(Pred::Eq, cur_p, header as u32);
                    let lane31 = lw.lane31;
                    let first_lane = lw.cmpc(Pred::Eq, lane31, 0);
                    let vote = lw.land(active, first_lane);
                    lw.guarded(vote, &mut |lw| {
                        let _ = lw.s.gs_atomic(super::module::RmwOp::Or, tgsm, cur_idx, one);
                        Ok(())
                    })?;
                    lw.s.barrier(super::ops::barrier::GROUP_SYNC);
                    let any_active = lw.s.gs_load(tgsm, cur_idx);
                    lw.guarded(is_tid0, &mut |lw| {
                        let z = lw.c(0);
                        lw.s.gs_store(tgsm, next_idx, z);
                        Ok(())
                    })?;
                    lw.s.barrier(super::ops::barrier::GROUP_SYNC);
                    let stop = lw.cmpc(Pred::Eq, any_active, 0);
                    lw.cond_br(stop, loop_done, loop_body);

                    lw.s.m.set_block(loop_body);
                    let left2 = lw.sub(left, one);
                    lw.wr(iter_var, left2);
                    if let Some((cap, inside)) = passes {
                        for &c in inside.get(&header).into_iter().flatten() {
                            lw.wr(VAR_LOOP_PASSES + c as u32, *cap);
                        }
                    }
                    emit_dm_dag_items(lw, cfg, body_items, cur_blk_var, linear_tid, dm_loop_any, passes, true)?;
                    lw.wr(parity_var, next_slot);
                    lw.br(loop_head);

                    lw.seal(loop_head);
                    lw.s.m.set_block(loop_done);
                }
            }
        }
    }
    Ok(())
}

/// True when a pixel shader uses RDNA2 Primitive Ordered Pixel Shading (POPS):
/// reads `src_pops_exiting_wave_id` (operand 239) or accesses `HW_REG_POPS_PACKER`
/// (hardware register 25 via `S_GETREG_B32` / `S_SETREG*`).
fn uses_pops(insts: &[Decoded]) -> bool {
    const SRC_POPS_EXITING_WAVE_ID: u64 = 239;
    const HW_REG_POPS_PACKER: u64 = 25;
    insts.iter().any(|d| {
        if matches!(d.inst.name, "S_GETREG_B32" | "S_SETREG_B32" | "S_SETREG_IMM32_B32")
            && crate::gpu::rdna2::field_value(d.enc, &d.words, "SIMM16").is_some_and(|v| (v & 0x3F) == HW_REG_POPS_PACKER)
        {
            return true;
        }
        d.ienc.operands.iter().any(|o| {
            let Some(f) = o.field else { return false };
            o.input
                && !o.implicit
                && (o.ty.starts_with("OPR_SRC") || o.ty.starts_with("OPR_SSRC"))
                && crate::gpu::rdna2::field_value(d.enc, &d.words, f) == Some(SRC_POPS_EXITING_WAVE_ID)
        })
    })
}

/// True when a split-wave64 compute shader with guest LDS has enough headroom inside the 32 KiB
/// D3D12 TGSM limit (`ucl_lds[8192]`) to allow 3-word compare batching without overlapping guest
/// LDS (`guest_lds_bytes + batch_scratch_bytes <= 32768`). `Entry::DirectMesh`, `Entry::Mesh`,
/// and shaders with unknown guest LDS size (`lds_bytes == None`) fail closed.
fn allow_lds_compare_batch(entry: &Entry, insts: &[Decoded]) -> bool {
    const TGSM_LIMIT_BYTES: u32 = 32_768;
    let Entry::Compute(cs) = entry else {
        return false;
    };
    let Some(guest_lds_bytes) = cs.lds_bytes else {
        return false;
    };
    let threads = cs.threads.iter().product::<u32>();
    let waves = threads.div_ceil(64).max(1);
    let mut base_slot = 1u32;
    let mut has_s_barrier = false;
    for d in insts {
        let n = d.inst.name;
        if n == "S_BARRIER" {
            has_s_barrier = true;
        }
        if n == "DS_BPERMUTE_B32" {
            base_slot = base_slot.max(32);
        }
        if d.enc.name == "ENC_SMEM"
            && ["GLC", "DLC"]
                .iter()
                .any(|f| crate::gpu::rdna2::field_value(d.enc, &d.words, f) == Some(1))
        {
            let w = match n.rsplit('_').next().unwrap_or("") {
                "DWORDX2" => 2,
                "DWORDX4" => 4,
                "DWORDX8" => 8,
                "DWORDX16" => 16,
                _ => 1,
            };
            base_slot = base_slot.max(w);
        }
    }
    let batch_slot = base_slot.max(3);
    let bar_words = if has_s_barrier { 2 } else { 0 };
    // Exact upper bound on `lanes::setup_storage` split overhead in `ucl_lds[0..8192]`:
    // `slots = 4 * xslot * waves`, `counters = 2 * waves`, `xw = 1`, `safe_bar = 0|2`.
    let scratch_words = 4u32
        .saturating_mul(batch_slot)
        .saturating_mul(waves)
        .saturating_add(2u32.saturating_mul(waves))
        .saturating_add(1 + bar_words);
    let scratch_bytes = scratch_words.saturating_mul(4);
    guest_lds_bytes
        .checked_add(scratch_bytes)
        .is_some_and(|total| total <= TGSM_LIMIT_BYTES)
}

/// Conservative forward CFG fixpoint computing per-SGPR divergence taint (`u128` over `0..=127`,
/// with bit 125 = SCC, 106..=107 = VCC, 124 = M0, 126..=127 = EXEC) for Compute/Mesh/Kernel
/// shaders. Vertex/Pixel stages and collapsed waterfalls pass `fail_closed = true` and return
/// `u128::MAX` (all SGPRs divergent).
///
/// Returns `(shader_union_taint, per_pc_taint_before_inst, divergent_branch_pcs)`.
fn compute_sgpr_divergence(
    cfg: &Cfg,
    fail_closed: bool,
) -> (u128, BTreeMap<u64, u128>, HashSet<u64>) {
    const M0: u128 = 1 << 124;
    const SCC: u128 = 1 << 125;
    const VCC: u128 = 3 << 106;
    const EXEC: u128 = 3 << 126;

    if fail_closed || cfg.blocks.is_empty() || cfg.rpo.is_empty() {
        return (u128::MAX, BTreeMap::new(), HashSet::new());
    }

    // Fast O(N) scan: without any lane-to-SGPR read, system-reg read, or indirect control
    // transfer, no SGPR can ever become wave-divergent on Compute/Mesh/Kernel.
    let has_div_source = cfg.insts.iter().any(|d| {
        let n = d.inst.name;
        (d.inst.flags & crate::gpu::rdna2::F_INDIRECT) != 0
            || matches!(
                n,
                "V_READFIRSTLANE_B32"
                    | "V_READLANE_B32"
                    | "S_GETREG_B32"
                    | "S_SETPC_B64"
                    | "S_SWAPPC_B64"
            )
            || n.starts_with("S_CALL")
    });
    if !has_div_source {
        return (0, BTreeMap::new(), HashSet::new());
    }

    let inst_rw_all = |d: &Decoded| -> (u128, u128, u128) {
        let (mut r, mut uncond_w) = super::pure_lane::inst_sgpr_scc_rw(d);
        let mut all_w = uncond_w;
        let (sr, sw) = crate::gpu::rdna2::sgpr_uses(d);
        for reg in sr {
            if reg <= 127 && reg != 125 {
                r |= 1u128 << reg;
            }
        }
        for reg in sw {
            if reg <= 127 && reg != 125 {
                all_w |= 1u128 << reg;
            }
        }
        if super::pure_lane::is_valu_mask_producer(d) {
            if let Some(dst) = super::pure_lane::valu_mask_dst(d) {
                all_w |= dst;
                uncond_w |= dst;
            }
        }
        let n = d.inst.name;
        if matches!(
            n,
            "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32"
        ) {
            let code = crate::gpu::rdna2::field_value(d.enc, &d.words, "SRC2").unwrap_or(106);
            if code <= 126 && code != 125 {
                r |= 3u128 << code;
            } else if code == 127 {
                r |= 1u128 << 127;
            }
        }
        if n == "V_READFIRSTLANE_B32" {
            r |= EXEC;
        }
        if n.starts_with("S_CMOV")
            || matches!(
                n,
                "S_ADDK_I32"
                    | "S_MULK_I32"
                    | "S_BITSET0_B32"
                    | "S_BITSET1_B32"
                    | "S_BITSET0_B64"
                    | "S_BITSET1_B64"
            )
        {
            if let Some(sdst) = crate::gpu::rdna2::field_value(d.enc, &d.words, "SDST")
                .filter(|&reg| reg <= 127 && reg != 125)
            {
                let width = if n.ends_with("_B64") { 2 } else { 1 };
                let dm = super::lower::sgpr_range_mask(sdst, width) & !SCC;
                r |= dm;
                all_w |= dm;
                uncond_w &= !dm;
            }
        }
        if n.starts_with("S_MOVRELS") {
            let base = crate::gpu::rdna2::field_value(d.enc, &d.words, "SSRC0")
                .unwrap_or(0)
                .min(106);
            r |= M0 | super::lower::sgpr_range_mask(base, 106 - base);
        }
        (r, all_w, uncond_w)
    };

    let branch_reads = |d: &Decoded| -> u128 {
        let n = d.inst.name;
        if n.starts_with("S_CBRANCH_SCC") {
            SCC
        } else if n.starts_with("S_CBRANCH_VCC") {
            VCC
        } else if n.starts_with("S_CBRANCH_EXEC") {
            EXEC
        } else {
            u128::MAX
        }
    };

    let step = |d: &Decoded, div: u128, in_div_branch: bool| -> u128 {
        let n = d.inst.name;
        if (d.inst.flags & crate::gpu::rdna2::F_INDIRECT) != 0
            || matches!(n, "S_SETPC_B64" | "S_SWAPPC_B64")
            || n.starts_with("S_CALL")
        {
            return u128::MAX;
        }
        if matches!(n, "V_READFIRSTLANE_B32" | "V_READLANE_B32" | "S_GETREG_B32") {
            let (_, all_w, _) = inst_rw_all(d);
            let mut dst = all_w;
            for f in ["VDST", "SDST"] {
                if let Some(reg) = crate::gpu::rdna2::field_value(d.enc, &d.words, f)
                    .filter(|&r| r <= 127 && r != 125)
                {
                    dst |= 1u128 << reg;
                }
            }
            return div | dst;
        }
        if n.starts_with("S_MOVRELD") || n.starts_with("S_MOVRELSD") {
            let (r, _, _) = inst_rw_all(d);
            if in_div_branch || ((r | M0) & div) != 0 {
                let base = crate::gpu::rdna2::field_value(d.enc, &d.words, "SDST")
                    .unwrap_or(0)
                    .min(106);
                return div | super::lower::sgpr_range_mask(base, 106 - base);
            }
            return div;
        }
        let (r, all_w, uncond_w) = inst_rw_all(d);
        if in_div_branch || (r & div) != 0 {
            div | all_w
        } else {
            div & !uncond_w
        }
    };

    let nb = cfg.blocks.len();
    let mut ipdom: Option<Vec<Option<usize>>> = None;
    let mut visited = vec![false; nb];
    let mut in_div = vec![0u128; nb];
    let mut cd_div = vec![false; nb];
    let mut cd_expanded = vec![false; nb];
    let entry = cfg.rpo[0];
    visited[entry] = true;

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !visited[b] {
                continue;
            }
            let mut div = in_div[b];
            let in_branch = cd_div[b];
            for &idx in &cfg.blocks[b].insts {
                div = step(&cfg.insts[idx], div, in_branch);
            }
            if !cd_expanded[b] {
                if let Term::Cond(bi, t, f) = cfg.blocks[b].term {
                    if in_branch || (div & branch_reads(&cfg.insts[bi])) != 0 {
                        cd_expanded[b] = true;
                        let ip = ipdom.get_or_insert_with(|| {
                            super::pure_lane::compute_postdominators(cfg)
                        });
                        let stop = ip[b];
                        for target in [t, f] {
                            let region =
                                super::pure_lane::reach_stopping_at(cfg, target, stop, None);
                            for (u, &in_r) in region.iter().enumerate() {
                                if in_r && !cd_div[u] {
                                    cd_div[u] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            for succ in super::pure_lane::block_succs(&cfg.blocks[b].term) {
                if !visited[succ] {
                    visited[succ] = true;
                    in_div[succ] = div;
                    changed = true;
                } else {
                    let next = in_div[succ] | div;
                    if next != in_div[succ] {
                        in_div[succ] = next;
                        changed = true;
                    }
                }
            }
        }
    }

    let mut all_div = 0u128;
    let mut div_at_pc: BTreeMap<u64, u128> = BTreeMap::new();
    let mut div_branch_pcs: HashSet<u64> = HashSet::new();
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        let mut div = in_div[b];
        let in_branch = cd_div[b];
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            div_at_pc
                .entry(d.pc)
                .and_modify(|m| *m |= div)
                .or_insert(div);
            all_div |= div;
            if in_branch {
                div_branch_pcs.insert(d.pc);
            }
            div = step(d, div, in_branch);
            all_div |= div;
        }
    }
    (all_div, div_at_pc, div_branch_pcs)
}

impl Lw {
    /// The translator's state for a program (`insts`, its blocks starting at `leaders`) at
    /// `entry`: the shader with its buffers,
    /// the SSA's entry block, the program's LDS and the split form's exchange storage and
    /// partner. The caller then sets up the lanes for its entry (`setup_lanes*`), lowers the
    /// program's blocks, branches from the entry prologue's exit to the first of them and ends with
    /// [`Lw::finish`]. #1426's block walk (`translate_on_this_thread`) and the recompiler's
    /// per-lane lowering (`recomp::lower_dxil`) both build their `Lw` here.
    pub fn new(insts: &[Decoded], leaders: &BTreeSet<u64>, o: KernelOptions, entry: &Entry) -> Lw {
        let (mut lw, uses_lds, storage_slot, has_s_barrier, mesh_spin) =
            Self::build_with_slot(insts, leaders, o, entry, 1, false, None, true);
        let guest_lds_bytes = match entry {
            Entry::Compute(cs) => cs.lds_bytes,
            _ => None,
        };
        if let Err(e) = lw.finalize_storage(
            uses_lds,
            storage_slot,
            has_s_barrier,
            mesh_spin,
            false,
            false,
            guest_lds_bytes,
        ) {
            lw.exchange_error = Some(e);
        }
        lw
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_storage(
        &mut self,
        uses_lds: bool,
        storage_slot: u32,
        has_s_barrier: bool,
        mesh_spin: bool,
        uniform_barriers: bool,
        needs_dm_loop_any: bool,
        guest_lds_bytes: Option<u32>,
    ) -> Result<Option<(super::ops::GroupShared, u32)>, String> {
        let safe_bar = self.barrier_waves.is_some_and(|w| w > 1)
            && has_s_barrier
            && !uniform_barriers
            && (crate::gpu::recomp::emit::safe_barrier_wanted() || mesh_spin);
        self.setup_storage_with_dm_loop(
            uses_lds,
            storage_slot,
            safe_bar,
            needs_dm_loop_any,
            guest_lds_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_with_slot(
        insts: &[Decoded],
        leaders: &BTreeSet<u64>,
        o: KernelOptions,
        entry: &Entry,
        batch_words: u32,
        pure_lane_split: bool,
        precomputed_whole_live: Option<BTreeMap<u64, u128>>,
        ps_absent_lane_own: bool,
    ) -> (Lw, bool, u32, bool, bool) {
        let split = o.wave64 && o.split;
        let kernel = matches!(entry, Entry::Kernel);
        let cs = match entry {
            Entry::Compute(cs) => Some(cs.clone()),
            _ => None,
        };
        let ms = match entry {
            Entry::Mesh(ms) => Some(ms.clone()),
            _ => None,
        };
        let is_direct_mesh = matches!(entry, Entry::DirectMesh { .. });
        let gfx = matches!(entry, Entry::Vertex(_) | Entry::Pixel(_));
        let split = split && !gfx;
        let stage = match entry {
            Entry::Vertex(_) => Stage::Vertex,
            Entry::Pixel(_) => Stage::Pixel,
            Entry::DirectMesh { .. } => Stage::Mesh,
            _ => Stage::Compute,
        };
        let mut s = Shader::new(stage, (6, 6));
        let io = s.raw_uav(0, 0);
        let res = if kernel || ms.is_some() || matches!(entry, Entry::Geometry(_)) { Some(s.raw_uav(1, 0)) } else { None };
        if stage == Stage::Pixel && uses_pops(insts) {
            s.enable_rov();
        }
        let coherent = cs.is_some() && crate::gpu::recomp::needs_coherent_mem(insts);
        let (mems, heap_mem) = mem_windows(&mut s, o.mem_windows, coherent);
        let per_access_coherent = coherent
            && heap_mem == Some(true)
            && crate::gpu::recomp::emit::per_access_coherent_wanted()
            && !crate::gpu::recomp::has_mem_cache_inv(insts);
        let coherent_images = crate::gpu::recomp::emit::coherent_images_for_insts(insts, gfx || is_direct_mesh);
        let i32 = s.m.i32();
        let z = s.m.i32c(0);
        let mut lw = Lw {
            s,
            ssa: Ssa::new(i32),
            init: Init {
                io: Some(io),
                compute: None,
                vgpr_base: None,
                entry: Block(0),
                touched: BTreeSet::new(),
                slots: HashMap::new(),
                mem: None,
                nv_user_zero: (gfx || is_direct_mesh) && nv_user_zero_enabled(),
                user_zero_val: None,
                io_word_offset: if is_direct_mesh {
                    crate::gpu::recomp::IO_DIRECT_MS_USER_BASE as u32
                } else {
                    0
                },
            },
            wave64: o.wave64,
            split,
            lane: z,
            lane31: z,
            upper: z,
            half: z,
            mems,
            heap_mem,
            per_access_coherent,
            cur_mem_coherent: true,
            force_mem_coherent: false,
            native_16bit_store: uses_native_16bit_store(entry, crate::gpu::recomp::emit::native_16bit_store_wanted()),
            byte_store_check: crate::gpu::recomp::emit::byte_store_check_wanted()
                && !FORCE_DISABLE_BYTE_STORE_CHECK.with(|c| c.get()),
            root_mem_coherent: coherent,
            has_mem_cache_inv: crate::gpu::recomp::has_mem_cache_inv(insts),
            cur_access_marked_coherent: false,
            uniform_mem_handles: uses_uniform_mem_handles(entry, crate::gpu::recomp::emit::uniform_mem_handles_wanted()),
            wave_uniform_handles: uses_uniform_mem_handles(entry, crate::gpu::recomp::emit::uniform_mem_handles_wanted())
                && crate::gpu::recomp::emit::wave_uniform_handles_wanted(),
            uniform_smem_vals: Default::default(),
            gfx_sgpr_divergent: insts.iter().any(|d| matches!(d.inst.name, "V_READFIRSTLANE_B32" | "V_READLANE_B32")),
            sgpr_divergent_all: if gfx
                || insts.iter().any(|d| matches!(d.inst.name, "V_READFIRSTLANE_B32" | "V_READLANE_B32"))
            {
                u128::MAX
            } else {
                0
            },
            sgpr_divergent_at_pc: Default::default(),
            sgpr_div_branch_pcs: Default::default(),
            has_ps_local_masks: false,
            is_kernel_entry: kernel,
            is_compute_entry: matches!(entry, Entry::Compute(_)),
            cur_win_uniform: false,
            cur_win_bounded_fast: None,
            cur_img_srsrc_nonuniform: true,
            cur_img_ssamp_nonuniform: true,
            heap_flat: reads_heap_flat(entry, heap_mem.is_some(), o.mem_windows),
            part_guard: heap_mem.is_some() && o.mem_windows & crate::gpu::recomp::PART_GUARD != 0,
            part_mask: None,
            res,
            fmt_table: None,
            norm_lo_table: None,
            rodata: Vec::new(),
            rodata_table: None,
            fmt_desc_cache: HashMap::new(),
            fmt_comp1_cache: HashMap::new(),
            reload: None,
            uma_base_val: None,
            high_one_slot: None,
            flat_read_high: None,
            ntmp: 0,
            scratch: None,
            static_samplers: Default::default(),
            exact_rcp_pcs: Default::default(),
            static_used: Vec::new(),
            sampler_base: o.sampler_base,
            dyn_rm: false,
            f32_rm: false,
            track_frexp_denorm: crate::gpu::recomp::emit::tracks_frexp_f32_denorm(insts),
            has_f64_round_op: false,
            img_writes: crate::gpu::recomp::emit::image_write_srsrcs(insts),
            coherent_images,
            global_uav_sync: coherent_images && crate::gpu::recomp::emit::has_global_uav_sync(insts),
            coherent_image_load: coherent_images && crate::gpu::recomp::emit::has_glc_or_dlc_image_load(insts),
            max_vgpr: insts
                .iter()
                .flat_map(|d| {
                    let (r, w) = crate::gpu::rdna2::vgpr_uses(d);
                    r.into_iter().chain(w)
                })
                .filter(|&v| v < 256)
                .max()
                .unwrap_or(0),
            exec_cache: HashMap::new(),
            own_bits: HashMap::new(),
            compact_blk_pc: None,
            compact_lit: None,
            xs: None,
            xw: None,
            xc: None,
            barrier_waves: None,
            safe_bar: None,
            group_uav_fence: 0,
            uniform_barriers: false,
            xdead_exit: None,
            mesh_dead: None,
            two_pass_mesh_preclear_nan: crate::gpu::recomp::emit::two_pass_mesh_preclear_nan_wanted(),
            waves: 1,
            cw: z,
            xn: z,
            live_exec: None,
            xslot: 1,
            lds: None,
            lds_top: 8191,
            dpp_enable: None,
            partner: Partner::Present,
            present_double_buf: false,
            mesh: None,
            geom: None,
            gfx: None,
            gfx_half: None,
            whole_live: Default::default(),
            ps_masks: Default::default(),
            ps_absent_lane_own: matches!(entry, Entry::Pixel(_)) && ps_absent_lane_own,
            mask_batch_end: Default::default(),
            waterfall_seeds: Default::default(),
            pending_masks: Vec::new(),
            guard_override: None,
            mask_override: None,
            local_masks: false,
            writes_lds: split && !pure_lane_split && crate::gpu::recomp::emit::lds_order_wanted() && crate::gpu::recomp::emit::writes_lds(insts),
            x64_lds_mask_demand: split
                && !pure_lane_split
                && matches!(entry, Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. })
                && crate::gpu::recomp::emit::x64_lds_mask_demand_wanted(),
            // Opt-in via `UCL_X64_GLOBAL_WAITCNT_ORDER=1`: emit `UAV_FENCE_GLOBAL` + meet on
            // `s_waitcnt*` for cross-half `store -> s_waitcnt -> load` ordering.
            track_global_order: split
                && !pure_lane_split
                && matches!(entry, Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. })
                && crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted()
                && super::lanes::has_global_store_and_load(insts),
            pure_lane_split,
            direct_mesh: None,
            add_tid_lane: None,
            block_guard: None,
            direct_mesh_elide_barrier: false,
            exchange_error: None,
            pc: 0,
        };
        {
            let Lw { s, ssa, init, .. } = &mut lw;
            ssa.expect_preds(s, Block(0), 0, &mut |s, v| init.load(s, v));
        }
        // LDS and the split form's exchange slot size (16 words for a coherent s_load_dwordx16,
        // 32 for ds_bpermute), as the HLSL kernel sizes them
        // geometry mode always has the LDS (the ES ring and the GS output)
        let mut uses_lds = matches!(entry, Entry::Geometry(_));
        let mut slot = batch_words.max(1);
        for d in insts {
            let n = d.inst.name;
            if !is_direct_mesh && real_lds_access(d) {
                uses_lds = true;
            }
            if n == "DS_BPERMUTE_B32" {
                slot = slot.max(32);
            }
            if d.enc.name == "ENC_SMEM" && ["GLC", "DLC"].iter().any(|f| crate::gpu::rdna2::field_value(d.enc, &d.words, f) == Some(1)) {
                let w = match n.rsplit('_').next().unwrap_or("") {
                    "DWORDX2" => 2,
                    "DWORDX4" => 4,
                    "DWORDX8" => 8,
                    "DWORDX16" => 16,
                    _ => 1,
                };
                slot = slot.max(w);
            }
        }
        let follow_samplers = matches!(entry, Entry::Vertex(_) | Entry::Pixel(_))
            || (matches!(entry, Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. })
                && crate::gpu::recomp::compute_follow_samplers_wanted());
        lw.static_samplers = crate::gpu::recomp::constant_samplers(insts, leaders, follow_samplers);
        let group_threads: Option<u32> = match entry {
            Entry::Vertex(_) | Entry::Pixel(_) => None,
            Entry::Kernel => None,
            Entry::Compute(cs) => Some(cs.threads.iter().product()),
            Entry::Mesh(ms) | Entry::DirectMesh { ms, .. } => Some(ms.threads),
            Entry::Geometry(_) => Some(64),
        };
        if let (Some(t), true) = (group_threads, split) {
            lw.waves = t.div_ceil(64).max(1);
        }
        if let (Some(t), Entry::Compute(_) | Entry::Mesh(_) | Entry::DirectMesh { .. }) = (group_threads, entry) {
            let hw_lanes = if split || !o.wave64 { 32 } else { 64 };
            lw.barrier_waves = Some(t.div_ceil(hw_lanes).max(1));
        }
        if let Some(wl) = precomputed_whole_live {
            lw.whole_live = wl;
        } else if split && !pure_lane_split && std::env::var_os("UCL_X64_ALL_MASKS").is_none() {
            lw.whole_live = crate::gpu::recomp::x64_masks::by_pc(insts, kernel);
        }
        if matches!(entry, Entry::Pixel(_)) && !split {
            lw.ps_masks = crate::gpu::recomp::ps_masks::forms(insts, o.wave64);
            // `lower_valu.rs` emits per-lane `ballot_ps_local` for `Form::Own`, `Form::Local`,
            // and quad-form compares whenever `!ps_masks.is_empty()`, making Pixel SGPRs
            // wave-divergent across live/helper lanes.
            if !lw.ps_masks.is_empty() {
                lw.gfx_sgpr_divergent = true;
                lw.sgpr_divergent_all = u128::MAX;
                lw.has_ps_local_masks = true;
            }
        }
        // (before the storage: the spin exchange has its own slots and counters)
        if pure_lane_split {
            lw.partner = Partner::Missing;
        } else if let (Some(t), true) = (group_threads, split) {
            lw.partner = match t {
                0..=32 => Partner::Missing,
                // DirectMesh (`ms_6_6`) uses workgroup-uniform `Partner::Present` (`GROUP_SYNC`),
                // because wave32 mesh hardware does not guarantee concurrent warp progress across
                // TGSM spin-wait loops without `GroupMemoryBarrierWithGroupSync`.
                _ if is_direct_mesh => Partner::Present,
                // One console wave in two hardware halves. The halves of a compute or mesh
                // group meet through the bounded counters, as those of larger groups do: a
                // group barrier at every exchange hung NVIDIA GPUs when several such programs
                // ran at once (device hung, driver event 153: #1727; the change is #1741's).
                // A geometry program sets its partner by phase (`translate_on_this_thread`).
                33..=64 if !matches!(entry, Entry::Compute(_) | Entry::Mesh(_)) => Partner::Present,
                _ => Partner::Spin,
            };
        }
        let has_s_barrier = insts.iter().any(|d| d.inst.name == "S_BARRIER");
        if has_s_barrier && o.wave64 && matches!(entry, Entry::Compute(_))
            && (lw.track_global_order || super::lanes::has_global_store_and_load(insts))
        {
            lw.group_uav_fence = super::ops::barrier::UAV_FENCE_THREAD_GROUP;
        }
        let mesh_spin = matches!(entry, Entry::Mesh(_)) && lw.partner == Partner::Spin;
        (lw, uses_lds, if split { slot } else { 1 }, has_s_barrier, mesh_spin)
    }

    /// Conservative bitmask of SGPRs (`0..=127`) that instruction `d` may write.
    fn inst_written_sgpr_mask(d: &Decoded) -> u128 {
        let n = d.inst.name;
        if n.starts_with("S_MOVRELD") || n.starts_with("S_CALL") || n.starts_with("S_SETPC") || n.starts_with("S_SWAPPC") {
            return u128::MAX;
        }
        let mut mask = 0u128;
        let (_, sw) = crate::gpu::rdna2::sgpr_uses(d);
        for r in sw {
            if r <= 127 {
                mask |= 1u128 << r;
            }
        }
        if d.ienc.operands.iter().any(|o| o.output && o.ty.contains("EXEC"))
            || n.starts_with("V_CMPX_")
            || n.contains("SAVEEXEC")
        {
            mask |= (1u128 << 126) | (1u128 << 127);
        }
        mask
    }

    /// Reducible loop headers mapped to `(entry_pred_count, written_sgpr_mask)` over their natural
    /// loop body. Seeding loop-invariant SGPRs (`0..=105`, `126..=127`) from the already-lowered
    /// entry predecessors avoids creating spurious incomplete loop-header phis, preserving
    /// `Lw::own_bits` (and eliminating dead `WaveActiveBallot` / `select` chains) across the loop
    /// body and post-loop epilogue.
    fn invariant_loop_sgprs(cfg: &Cfg) -> BTreeMap<usize, (usize, u128)> {
        let mut out = BTreeMap::new();
        if cfg.headers.is_empty() || cfg.rpo.is_empty() {
            return out;
        }
        let mut rpo_pos = vec![usize::MAX; cfg.blocks.len()];
        for (pos, &b) in cfg.rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        let entry_block = cfg.rpo[0];
        for &header in &cfg.headers {
            let hpos = rpo_pos[header];
            if hpos == usize::MAX {
                continue;
            }
            let mut back_preds = Vec::new();
            for &p in &cfg.blocks[header].preds {
                if rpo_pos[p] != usize::MAX && rpo_pos[p] >= hpos {
                    back_preds.push(p);
                }
            }
            if back_preds.is_empty() {
                continue;
            }
            let mut loop_body = BTreeSet::new();
            loop_body.insert(header);
            let mut stack = Vec::new();
            for p in back_preds {
                if loop_body.insert(p) {
                    stack.push(p);
                }
            }
            let mut reducible = true;
            while let Some(u) = stack.pop() {
                for &p in &cfg.blocks[u].preds {
                    if rpo_pos[p] == usize::MAX {
                        continue;
                    }
                    if rpo_pos[p] < hpos {
                        // Entry edge into a non-header loop node -> irreducible loop, fail closed.
                        reducible = false;
                        break;
                    }
                    if loop_body.insert(p) {
                        stack.push(p);
                    }
                }
                if !reducible {
                    break;
                }
            }
            if !reducible {
                continue;
            }
            let mut written = 0u128;
            for &u in &loop_body {
                for &i in &cfg.blocks[u].insts {
                    written |= Self::inst_written_sgpr_mask(&cfg.insts[i]);
                }
                if let Term::Cond(i, _, _) = cfg.blocks[u].term {
                    written |= Self::inst_written_sgpr_mask(&cfg.insts[i]);
                }
            }
            if written == u128::MAX {
                continue;
            }
            let mut entry_preds = cfg.blocks[header]
                .preds
                .iter()
                .filter(|&&p| rpo_pos[p] != usize::MAX && !loop_body.contains(&p))
                .count();
            if header == entry_block {
                entry_preds += 1;
            }
            if entry_preds > 0 {
                out.insert(header, (entry_preds, written));
            }
        }
        out
    }

    /// The finished container and the static samplers the program bound, once every block
    /// is closed: `numthreads` and the hardware wave size `hw` for a compute-like entry, the
    /// stage's I/O for a VS / PS.
    pub fn finish(self, numthreads: [u32; 3], hw: u32) -> Result<Kernel, String> {
        self.finish_dispatch(numthreads, hw, 0, None)
    }

    fn finish_dispatch(mut self, numthreads: [u32; 3], hw: u32, limit: usize, split_tid: Option<Value>) -> Result<Kernel, String> {
        if let Some(e) = self.exchange_error.take() {
            return Err(e);
        }
        let ps_uniform_refine = self.s.stage == Stage::Pixel
            && super::prelude::ps_uniform_handles_enabled()
            && self.gfx_half.is_none()
            && !self.is_kernel_entry;
        let refine_uniform_handles =
            (self.uniform_mem_handles && self.gfx_half.is_none() && !self.has_ps_local_masks && !self.is_kernel_entry)
                || ps_uniform_refine;
        let stage = self.s.stage;
        let stage_tag = match stage {
            Stage::Vertex => "VS",
            Stage::Pixel => "PS",
            Stage::Mesh => "MS",
            Stage::Compute => {
                if self.mesh.is_some() {
                    "MS2"
                } else if self.geom.is_some() {
                    "GS"
                } else {
                    "CS"
                }
            }
            _ => "OTHER",
        };
        let static_resolved = if self.static_used.is_empty() { 0 } else { self.static_samplers.len() };
        let track_sampler_telemetry = !self.is_kernel_entry;
        let mut dispatch_chain = None;
        let c = if matches!(stage, Stage::Vertex | Stage::Pixel | Stage::Mesh) {
            let info = match stage {
                Stage::Vertex => super::graphics::StageInfo::Vertex,
                Stage::Pixel => super::graphics::StageInfo::Pixel { early_depth_stencil: false },
                Stage::Mesh => {
                    let dm = self.direct_mesh.as_ref().expect("direct mesh");
                    super::graphics::StageInfo::Mesh {
                        numthreads,
                        max_vertices: dm.ms.max_vertices,
                        max_primitives: dm.ms.max_primitives,
                        topology: super::graphics::Topology::Triangle,
                        payload_bytes: 0,
                    }
                }
                _ => unreachable!(),
            };
            let g_io = if stage == Stage::Mesh {
                self.direct_mesh.take().ok_or("direct mesh without I/O")?.io
            } else {
                self.gfx.take().ok_or("graphics entry without graphics I/O")?.io
            };
            if track_sampler_telemetry {
                record_sampler_telemetry(stage_tag, &self.s.m, static_resolved);
            }
            let auto_early_z = stage == Stage::Pixel && super::prelude::ps_early_z_enabled();
            let hoist_loop_handles = stage == Stage::Pixel && super::prelude::ps_hoist_loop_handles_enabled();
            self.s.try_finish_graphics_with_refine(g_io, info, refine_uniform_handles, true, auto_early_z, hoist_loop_handles)
        } else if limit > 0 && (numthreads == [32, 1, 1] || split_tid.is_some()) && hw == 32 {
            self.s.m.optimize();
            if track_sampler_telemetry {
                record_sampler_telemetry(stage_tag, &self.s.m, static_resolved);
            }
            // A split wave64 compute program that exchanges across halves (`Partner::Spin` or
            // `Partner::Present`) cannot be split across independent dispatches: a later piece
            // would restart group-shared exchange counters/barriers without the partner's state.
            if split_tid.is_some() && self.partner != Partner::Missing {
                let size: usize = (0..self.s.m.block_count()).map(|b| self.s.m.block_insts(Block(b as u32)).len()).sum();
                if size > limit {
                    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if n < 4 || n.is_power_of_two() {
                        crate::xlog_info!("compute split: a split wave64 compute program of {size} instructions stays whole: its halves exchange through group-shared storage/barriers ({} so far)", n + 1);
                    }
                }
            } else {
                dispatch_chain = self.s.split_compute(numthreads, split_tid, limit).map(std::sync::Arc::new);
            }
            // Run per-handle uniformity refinement only when the program stays whole: a split
            // dispatch chain may unpack live handles in a continuation piece's entry block before
            // the branch guard, where lanes that took an early `ret` hold uninitialized scratch.
            if refine_uniform_handles && dispatch_chain.is_none() {
                self.s.m.refine_uniform_heap_handles();
            }
            self.s.finish_optimized(numthreads, Some(hw))
        } else if self.s.stage != Stage::Compute {
            Err(format!("finish of a {:?} entry (only compute; graphics use finish_graphics)", self.s.stage))
        } else {
            if !self.s.m.terminated() {
                self.s.m.ret();
            }
            self.s.m.optimize();
            if track_sampler_telemetry {
                record_sampler_telemetry(stage_tag, &self.s.m, static_resolved);
            }
            if refine_uniform_handles {
                self.s.m.refine_uniform_heap_handles();
            }
            self.s.finish_optimized(numthreads, Some(hw))
        }
        .map_err(|e| format!("direct DXIL builder error: {e}"))?;
        if cfg!(any(test, debug_assertions)) {
            if let Err(e) = super::validate::validate(&c) {
                let dis = super::validate::disassemble(&c).unwrap_or_else(|d| d);
                return Err(format!("direct DXIL failed validation: {e}\n--- disassembly ---\n{dis}"));
            }
        }
        Ok(Kernel { dxil: c, static_samplers: self.static_used.iter().map(|&(w, c, _)| (w, c)).collect(), dispatch_chain })
    }
}

#[derive(Clone, Copy)]
enum PartnerTelemetryKind {
    Missing,
    PresentDirect,
    PresentLinear,
    Spin,
}

static PARTNER_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARTNER_MISSING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARTNER_PRESENT_DIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARTNER_PRESENT_LINEAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARTNER_SPIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PARTNER_SINGLE_BUF_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Unsampled process-wide totals for split-wave64 compute partner classification and
/// `Partner::Present` single-buffer fallbacks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PartnerTelemetryTotals {
    pub total: u64,
    pub missing: u64,
    pub present: u64,
    pub present_linear: u64,
    pub spin: u64,
    pub single_buf_fallback: u64,
}

pub fn partner_telemetry_totals() -> PartnerTelemetryTotals {
    use std::sync::atomic::Ordering::Relaxed;
    PartnerTelemetryTotals {
        total: PARTNER_TOTAL.load(Relaxed),
        missing: PARTNER_MISSING.load(Relaxed),
        present: PARTNER_PRESENT_DIRECT.load(Relaxed),
        present_linear: PARTNER_PRESENT_LINEAR.load(Relaxed),
        spin: PARTNER_SPIN.load(Relaxed),
        single_buf_fallback: PARTNER_SINGLE_BUF_FALLBACKS.load(Relaxed),
    }
}

fn record_compute_partner_telemetry(kind: PartnerTelemetryKind) {
    use std::sync::atomic::Ordering::Relaxed;

    match kind {
        PartnerTelemetryKind::Missing => {
            PARTNER_MISSING.fetch_add(1, Relaxed);
        }
        PartnerTelemetryKind::PresentDirect => {
            PARTNER_PRESENT_DIRECT.fetch_add(1, Relaxed);
        }
        PartnerTelemetryKind::PresentLinear => {
            PARTNER_PRESENT_LINEAR.fetch_add(1, Relaxed);
        }
        PartnerTelemetryKind::Spin => {
            PARTNER_SPIN.fetch_add(1, Relaxed);
        }
    }
    let total = PARTNER_TOTAL.fetch_add(1, Relaxed) + 1;
    if total <= 16 || total.is_power_of_two() || total % 32 == 0 {
        crate::xlog_info!(
            "dxil split-wave64 partner telemetry: total={total} missing={} present={} present_linear={} spin={}",
            PARTNER_MISSING.load(Relaxed),
            PARTNER_PRESENT_DIRECT.load(Relaxed),
            PARTNER_PRESENT_LINEAR.load(Relaxed),
            PARTNER_SPIN.load(Relaxed),
        );
    }
}

/// Per-translation sampler resolution site counts across static vs heap fallback categories.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct SamplerTelemetryCounts {
    static_resolved: usize,
    const_zero_fallback: usize,
    const_cmp_1024_fallback: usize,
    dynamic_heap: usize,
}

fn const_u64_or_fold(m: &super::module::Module, v: Value, depth: u8) -> Option<u64> {
    if let Some(k) = m.const_u64(v) {
        return Some(k);
    }
    if depth == 0 {
        return None;
    }
    if let Some((op, a, b)) = m.bin_of(v) {
        return match op {
            super::module::BinOp::And => {
                let ca = const_u64_or_fold(m, a, depth - 1);
                let cb = const_u64_or_fold(m, b, depth - 1);
                if ca == Some(0) || cb == Some(0) {
                    Some(0)
                } else {
                    Some(ca? & cb?)
                }
            }
            super::module::BinOp::Or => {
                let ca = const_u64_or_fold(m, a, depth - 1)?;
                let cb = const_u64_or_fold(m, b, depth - 1)?;
                Some(ca | cb)
            }
            _ => None,
        };
    }
    if let Value::Inst(id) = v {
        if let super::module::InstInfo::Phi(inc) = m.inst_info(id) {
            let mut val: Option<u64> = None;
            for &(iv, _) in inc {
                if iv == v {
                    continue;
                }
                let c = const_u64_or_fold(m, iv, depth - 1)?;
                if let Some(prev) = val {
                    if prev != c {
                        return None;
                    }
                } else {
                    val = Some(c);
                }
            }
            return val;
        }
    }
    None
}

fn scan_sampler_telemetry(m: &super::module::Module, static_resolved: usize) -> SamplerTelemetryCounts {
    use super::module::InstInfo;
    let nb = m.block_count();
    let mut counts = SamplerTelemetryCounts { static_resolved, ..Default::default() };
    if nb == 0 {
        return counts;
    }
    let mut seen = vec![false; nb];
    let mut stack = vec![0usize];
    seen[0] = true;
    while let Some(b) = stack.pop() {
        for &inst in m.block_insts(Block(b as u32)) {
            match m.inst_info(inst) {
                InstInfo::Call("dx.op.createHandleFromHeap", args) if args.len() >= 3 => {
                    if m.const_u64(args[2]) == Some(1) {
                        match const_u64_or_fold(m, args[1], 4) {
                            Some(0) => counts.const_zero_fallback += 1,
                            Some(1024) => counts.const_cmp_1024_fallback += 1,
                            _ => counts.dynamic_heap += 1,
                        }
                    }
                }
                InstInfo::Term(_, succs) => {
                    for s in succs {
                        let idx = s.0 as usize;
                        if idx < nb && !seen[idx] {
                            seen[idx] = true;
                            stack.push(idx);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    counts
}

static SAMPLER_SHADERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAMPLER_STATIC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAMPLER_CONST_ZERO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAMPLER_CONST_CMP_1024: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SAMPLER_DYNAMIC_HEAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Unsampled process-wide totals for direct DXIL sampler resolution categories.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SamplerTelemetryTotals {
    pub shaders: u64,
    pub static_resolved: u64,
    pub const_zero: u64,
    pub const_cmp_1024: u64,
    pub dynamic_heap: u64,
}

pub fn sampler_telemetry_totals() -> SamplerTelemetryTotals {
    use std::sync::atomic::Ordering::Relaxed;
    SamplerTelemetryTotals {
        shaders: SAMPLER_SHADERS.load(Relaxed),
        static_resolved: SAMPLER_STATIC.load(Relaxed),
        const_zero: SAMPLER_CONST_ZERO.load(Relaxed),
        const_cmp_1024: SAMPLER_CONST_CMP_1024.load(Relaxed),
        dynamic_heap: SAMPLER_DYNAMIC_HEAP.load(Relaxed),
    }
}

/// Emit unsampled final totals for split-wave64 partner classification / single-buffer
/// fallbacks and sampler resolution categories.
pub fn log_final_telemetry() {
    let p = partner_telemetry_totals();
    crate::xlog_info!(
        "dxil split-wave64 partner final: total={} missing={} present={} present_linear={} spin={} single_buf_fallback={}",
        p.total,
        p.missing,
        p.present,
        p.present_linear,
        p.spin,
        p.single_buf_fallback,
    );
    let s = sampler_telemetry_totals();
    crate::xlog_info!(
        "dxil sampler final: shaders={} static={} zero={} cmp1024={} dyn={}",
        s.shaders,
        s.static_resolved,
        s.const_zero,
        s.const_cmp_1024,
        s.dynamic_heap,
    );
}

fn record_sampler_telemetry(stage_tag: &str, m: &super::module::Module, static_resolved: usize) {
    use std::sync::atomic::Ordering::Relaxed;

    let counts = scan_sampler_telemetry(m, static_resolved);
    if counts.static_resolved + counts.const_zero_fallback + counts.const_cmp_1024_fallback + counts.dynamic_heap == 0 {
        return;
    }
    let n = SAMPLER_SHADERS.fetch_add(1, Relaxed) + 1;
    let t_static = SAMPLER_STATIC.fetch_add(counts.static_resolved as u64, Relaxed) + counts.static_resolved as u64;
    let t_zero = SAMPLER_CONST_ZERO.fetch_add(counts.const_zero_fallback as u64, Relaxed) + counts.const_zero_fallback as u64;
    let t_cmp = SAMPLER_CONST_CMP_1024.fetch_add(counts.const_cmp_1024_fallback as u64, Relaxed) + counts.const_cmp_1024_fallback as u64;
    let t_dyn = SAMPLER_DYNAMIC_HEAP.fetch_add(counts.dynamic_heap as u64, Relaxed) + counts.dynamic_heap as u64;
    if n <= 8 || n.is_power_of_two() || n % 64 == 0 {
        let follow = crate::gpu::recomp::compute_follow_samplers_wanted();
        crate::xlog_info!(
            "dxil sampler telemetry [{stage_tag}] shader#{n} follow={follow}: this(static={} zero={} cmp1024={} dyn={}) total(static={t_static} zero={t_zero} cmp1024={t_cmp} dyn={t_dyn})",
            counts.static_resolved,
            counts.const_zero_fallback,
            counts.const_cmp_1024_fallback,
            counts.dynamic_heap,
        );
    }
}

#[cfg(test)]
#[test]
fn compute_dispatch_limit_prologue_reaches_the_program_after_its_guard() {
    let code = crate::gpu::rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap();
    let cs = CsInterface { threads: [64, 1, 1], ..Default::default() };
    let options = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    translate_compute(&code, options, &cs).expect("a guarded dispatch-limit prologue");
}

#[cfg(test)]
#[test]
fn dispatch_chain_native_wave64_builds_whole() {
    use crate::gpu::recomp::runner;

    let threads = [64, 1, 1];
    let cs = CsInterface { threads, ..Default::default() };
    let options = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(threads, false);
    let offset = lw.shlc(tid, 2);
    let width = lw.s.wave_lane_count();
    let mem = lw.mems[0];
    // conditional updates: blocks the optimiser cannot merge into one
    for _ in 0..40 {
        let update = lw.s.m.new_block();
        let join = lw.s.m.new_block();
        let taken = lw.cmp(Pred::ULt, tid, width);
        lw.s.m.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.add(old, width);
        lw.s.raw_store(mem, offset, &[new]);
        lw.s.m.br(join);
        lw.s.m.set_block(join);
    }
    lw.s.m.ret();
    lw.s.m.optimize();
    // Exercise the native-wave admission gate with an otherwise partitionable CFG.
    assert!(lw.s.m.dispatch_plan(64).is_some());
    let program = lw.finish_dispatch(threads, 64, 64, None).unwrap();
    assert!(program.dispatch_chain.is_none());
    super::validate::validate(&program.dxil).expect("valid native wave64 whole shader");

    if !runner::wave64_supported().unwrap_or(false) {
        runner::skip_test("no wave64");
        return;
    }
    let initial: Vec<u32> = (1..=64).collect();
    let expected: Vec<_> = initial.iter().map(|v| v + 40 * 64).collect();
    let result = runner::dispatch(&program.dxil, [1, 1, 1], &[], &initial).unwrap();
    assert_eq!(result, expected);
}

/// A single split wave64 of a compute group meets its other half through group-shared counters
/// its entry zeroes (`Partner::Spin`): its program stays whole above the piece limit too.
#[cfg(test)]
#[test]
fn a_split_wave64_compute_program_stays_whole() {
    let threads = [64, 1, 1];
    let cs = CsInterface { threads, ..Default::default() };
    let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    assert!(lw.partner == Partner::Spin);
    let (tid, _) = lw.setup_lanes_compute(threads, false);
    let offset = lw.shlc(tid, 2);
    let mem = lw.mems[0];
    let half = lw.half;
    let early = lw.exchange(half);
    // conditional updates: blocks the optimiser cannot merge into one (their edges go to the
    // SSA too: the spin exchange reads its running number through it)
    for _ in 0..40 {
        let update = lw.block(Some(1));
        let join = lw.block(Some(2));
        let taken = lw.cmpc(Pred::ULt, tid, 48);
        lw.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.add(old, early);
        lw.s.raw_store(mem, offset, &[new]);
        lw.br(join);
        lw.s.m.set_block(join);
    }
    let late = lw.exchange(tid);
    lw.s.raw_store(mem, offset, &[late]);
    lw.s.m.ret();
    lw.s.m.optimize();
    assert!(lw.s.m.dispatch_plan(64).is_some(), "the program could be cut");
    let program = lw.finish_dispatch(threads, 32, 64, Some(tid)).unwrap();
    assert!(program.dispatch_chain.is_none());
    super::validate::validate(&program.dxil).expect("valid split wave64 whole shader");
}

/// A compute program cut into a dispatch chain applies the thread limits (`compute_gate`) once,
/// in its first piece: a lane past one leaves there with the continuation tag 0, which the later
/// pieces take to their end, and EXEC reaches them as any other value. Each thread adds to its
/// word in 40 blocks the optimiser cannot merge, then stores EXEC's count after them.
#[cfg(test)]
#[test]
fn a_dispatch_chain_leaves_the_lanes_past_a_thread_limit_out() {
    use crate::gpu::recomp::{runner, IO_THREAD_LIMIT};
    let threads = [32, 1, 1];
    let cs = CsInterface { threads, user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1, lds_bytes: None };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs.clone()));
    let (tid, gtid) = lw.setup_lanes_compute(threads, false);
    let st = compute_init(&mut lw, &cs, tid, gtid);
    let gate = lw.block(Some(1));
    lw.edge(Block(0), gate);
    lw.s.m.set_block(gate);
    let runs = compute_gate(&mut lw, &st, true);
    let exec = lw.rd(126);
    let count = lw.s.bit_count(super::ops::BitCount::Countbits, exec);
    let (body, out) = (lw.s.m.new_block(), lw.s.m.new_block());
    lw.s.m.cond_br(runs, body, out);
    lw.s.m.set_block(out);
    lw.s.m.ret();
    lw.s.m.set_block(body);
    let group = lw.s.group_id(0);
    let k = lw.c(32);
    let first = lw.mul(group, k);
    let index = lw.add(first, tid);
    let offset = lw.shlc(index, 2);
    let mem = lw.mems[0];
    for _ in 0..40 {
        let (update, join) = (lw.s.m.new_block(), lw.s.m.new_block());
        let taken = lw.cmpc(Pred::ULt, tid, 32);
        lw.s.m.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.addc(old, 1);
        lw.s.raw_store(mem, offset, &[new]);
        lw.s.m.br(join);
        lw.s.m.set_block(join);
    }
    let at = lw.addc(offset, 4 * 32 * 4);
    lw.s.raw_store(mem, at, &[count]);
    lw.s.m.ret();
    lw.s.m.set_block(Block(0));
    lw.s.m.br(gate);
    lw.s.m.optimize();
    let chain = lw.s.split_compute(threads, None, 64).expect("a chain of pieces");
    assert!(chain.pieces.len() >= 2);
    // the limits are read once, by the first piece
    let load = format!("i32 {}, i32 undef, i8 7, i32 4)", IO_THREAD_LIMIT[0] * 4);
    for (i, piece) in chain.pieces.iter().enumerate() {
        super::validate::validate(piece).unwrap_or_else(|e| panic!("piece {i}: {e}"));
        let Ok(dis) = super::validate::disassemble(piece) else {
            return runner::skip_test("no DXC");
        };
        assert_eq!(dis.matches(&load).count(), (i == 0) as usize, "piece {i}\n{dis}");
    }
    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32 GPU");
    }
    // 4 groups: 128 counters, then 128 counts
    for l in [3 * 32 + 9, 0] {
        let mut io = vec![0u32; 128];
        io[IO_THREAD_LIMIT[0]] = l;
        let (mem, _) = runner::dispatch_split_samples(&chain, [4, 1, 1], &io, &[7u32; 256], u64::MAX, 1, false).unwrap();
        let l = if l == 0 { 128 } else { l };
        for t in 0..128u32 {
            let ran = t < l;
            assert_eq!(mem[t as usize], if ran { 47 } else { 7 }, "limit {l}: thread {t}");
            let n = (l.saturating_sub(t / 32 * 32)).min(32);
            assert_eq!(mem[128 + t as usize], if ran { n } else { 7 }, "limit {l}: thread {t}'s EXEC");
        }
    }
}

/// The kernel's epilogue: SGPRs and SCC from lane 0, every touched VGPR per lane.
fn store_registers(lw: &mut Lw, res: super::shader::RawUav) {
    let touched: Vec<u32> = lw.init.touched.iter().copied().collect();
    let mut sg: BTreeSet<u32> = touched.iter().copied().filter(|&v| v < VAR_VGPR && v != VAR_SCC).collect();
    sg.extend([106, 107, 124, 126, 127]);
    let vg: Vec<u32> = touched.iter().copied().filter(|&v| (VAR_VGPR..VAR_BUDGET).contains(&v)).collect();
    let svals: Vec<(u32, Value)> = sg.iter().map(|&r| (r, lw.rd(r))).collect();
    let scc = lw.rd(VAR_SCC);
    let vvals: Vec<(u32, Value)> = vg.iter().map(|&r| (r - VAR_VGPR, lw.rd(r))).collect();
    let lane = lw.lane;
    let first = lw.cmpc(Pred::Eq, lane, 0);
    let _ = lw.guarded(first, &mut |lw| {
        for &(r, v) in &svals {
            let off = lw.c(r * 4);
            lw.s.raw_store(res, off, &[v]);
        }
        let off = lw.c((KERNEL_SCC_SLOT * 4) as u32);
        lw.s.raw_store(res, off, &[scc]);
        Ok(())
    });
    let base = lw.init.vgpr_base.expect("vgpr base");
    for (r, v) in vvals {
        let k = lw.c(r * 4);
        let off = lw.add(base, k);
        lw.s.raw_store(res, off, &[v]);
    }
}

/// What the compute entry leaves to the block after the entry block (`compute_gate`).
pub struct ComputeStart {
    /// this group runs (not past a folded dispatch's count)
    pub runs: Value,
    /// this lane's thread is below every thread limit of the dispatch (`IO_THREAD_LIMIT`)
    pub inside: Value,
    /// split form: the other half's lanes inside the limits
    pub partner_lanes: Option<Value>,
}

/// The dispatch's thread limits (`recomp::IO_THREAD_LIMIT`, in one load), each less 1: the last
/// thread of an axis that runs. A count of 0 (no limit) wraps around and passes every thread.
pub fn thread_limits(lw: &mut Lw) -> [Value; 3] {
    let io = lw.init.io.expect("the I/O buffer");
    let o = lw.c((crate::gpu::recomp::IO_THREAD_LIMIT[0] * 4) as u32);
    let l = lw.s.raw_load(io, o, 0b111);
    [0, 1, 2].map(|k| lw.addc(l[k], u32::MAX))
}

/// Whether the thread `coords` of the group (x, y, z) is inside the thread limits `last`
/// (`thread_limits`): along each axis the console's group (`groups`, unfolded) times the group
/// size plus its coordinate is at most the last thread that runs.
pub fn inside_limits(lw: &mut Lw, threads: [u32; 3], groups: [Value; 3], last: [Value; 3], coords: [Value; 3]) -> Value {
    let mut inside = lw.b(true);
    for k in 0..3 {
        let n = lw.c(threads[k]);
        let t = lw.mul(groups[k], n);
        let t = lw.add(t, coords[k]);
        let ok = lw.cmp(Pred::ULe, t, last[k]);
        inside = lw.land(inside, ok);
    }
    inside
}

/// Split form: the other half's word of its threads inside the thread limits, from this half
/// alone (an exchange would meet the other half while its lanes are still all there, and count
/// them): lane j of this half tests the other half's j-th thread – in rounds of `r` lanes when
/// this half may have only `r` (a group's last console wave's upper half of 32 + `r` threads)
/// and the other half 32. `tid`: this lane's console thread in the group.
pub fn partner_word(lw: &mut Lw, threads: [u32; 3], groups: [Value; 3], last: [Value; 3], tid: Value) -> Value {
    let [x, y, _] = threads;
    let total: u32 = threads.iter().product();
    let r = match total % 64 {
        m if m > 32 => m - 32,
        _ => 32,
    };
    // the other half's first thread and its count (`Lw::xn`)
    let other = lw.andc(tid, !31);
    let k32 = lw.c(32);
    let other = lw.xor(other, k32);
    let (xn, lane) = (lw.xn, lw.lane31);
    let mut word = lw.c(0);
    for round in 0..32u32.div_ceil(r) {
        let i = lw.addc(lane, round * r);
        let t = lw.add(other, i);
        let (kx, kxy, ky) = (lw.c(x), lw.c(x * y), lw.c(y));
        let cx = lw.bin(super::module::BinOp::URem, t, kx);
        let q = lw.bin(super::module::BinOp::UDiv, t, kx);
        let cy = lw.bin(super::module::BinOp::URem, q, ky);
        let cz = lw.bin(super::module::BinOp::UDiv, t, kxy);
        let inside = inside_limits(lw, threads, groups, last, [cx, cy, cz]);
        let there = lw.cmp(Pred::ULt, i, xn);
        let bit = lw.land(inside, there);
        let w = lw.s.wave_ballot(bit)[0];
        let w = lw.shlc(w, round * r);
        word = lw.or(word, w);
    }
    word
}

/// The compute entry's fixed registers (the HLSL compute mode's prologue): group ids
/// after the user SGPRs, TG_SIZE, SCC = 0, EXEC = the wave's threads below the dispatch's thread
/// limits (`thread_limits`), v0..v2 = thread id. Returns whether this group runs: a dispatch
/// folded into Y (`recomp::IO_GROUP_LIMIT` in `io` not 0, the console's group count in X) takes
/// its group in X from both ids, and the groups past that count do not run; and which lanes are
/// inside the thread limits (`compute_gate` leaves the others out).
pub fn compute_init(lw: &mut Lw, cs: &CsInterface, tid: Value, gtid: [Value; 3]) -> ComputeStart {
    let io = lw.init.io.expect("the I/O buffer");
    let o = lw.c((crate::gpu::recomp::IO_GROUP_LIMIT * 4) as u32);
    let limit = lw.s.raw_load(io, o, 1)[0];
    let (gx, gy) = (lw.s.group_id(0), lw.s.group_id(1));
    let k = lw.c(crate::gpu::recomp::FOLD_X);
    let rows = lw.mul(gy, k);
    let flat = lw.add(gx, rows);
    let folded = lw.cmpc(Pred::Ne, limit, 0);
    let zero = lw.c(0);
    let ids = [lw.sel(folded, flat, gx), lw.sel(folded, zero, gy)];
    let inside = lw.cmp(Pred::ULt, flat, limit);
    let t = lw.b(true);
    let runs = lw.sel(folded, inside, t);
    let groups = [ids[0], ids[1], lw.s.group_id(2)];
    let last = thread_limits(lw);
    let inside = inside_limits(lw, cs.threads, groups, last, gtid);
    let mut sgpr = HashMap::new();
    let mut next = cs.user_sgprs;
    for k in 0..3 {
        if cs.tgid[k] {
            let g = if k < 2 { ids[k] } else { lw.s.group_id(2) };
            sgpr.insert(next, g);
            next += 1;
        }
    }
    let lanes: u32 = if lw.wave64 { 64 } else { 32 };
    let total: u32 = cs.threads.iter().product();
    if cs.tg_size {
        // the group's wave count (a partial last wave counts) | (gi / lanes) << 6
        let w = lw.c(total.div_ceil(lanes));
        let l = lw.c(lanes);
        let i = lw.bin(super::module::BinOp::UDiv, tid, l);
        let i = lw.shlc(i, 6);
        let v = lw.or(w, i);
        sgpr.insert(next, v);
    }
    let zero = lw.c(0);
    sgpr.insert(VAR_SCC, zero);
    let (lo, hi) = entry_exec(lw, total, tid);
    // the wave's threads inside the thread limits: this hardware wave's ballot (all its lanes
    // are here yet), in the split form this half's word and the other half's (`partner_word`)
    let w = lw.s.wave_ballot(inside);
    let (lo, hi, partner_lanes) = if lw.pure_lane_split {
        (w[0], zero, None)
    } else if lw.split {
        let partner = partner_word(lw, cs.threads, groups, last, tid);
        let n = lw.s.bit_count(super::ops::BitCount::Countbits, partner);
        let up = lw.upper;
        (lw.sel(up, partner, w[0]), lw.sel(up, w[0], partner), Some(n))
    } else if lw.wave64 {
        (lw.and(lo, w[0]), lw.and(hi, w[1]), None)
    } else {
        (lw.and(lo, w[0]), hi, None)
    };
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let mut vgpr = HashMap::new();
    for (k, &g) in gtid.iter().enumerate() {
        if k == 0 || cs.tid_components as usize > k {
            vgpr.insert(k as u32, g);
        }
    }
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    ComputeStart { runs, inside, partner_lanes }
}

/// The block after a compute entry's: with `leave` the lanes outside the thread limits go there
/// (the caller branches on the returned condition): they take part in nothing after, as threads
/// the console never started – no memory, no LDS, no ballot, no lane read. EXEC is then the
/// running lanes' bits: every running lane has its bit set (`Lw::live_exec`: the lane bit needs
/// no test, the program's vector writes no guard where they had none before), and a split
/// half meets the other one counting the lanes that run there (`Lw::xn`). Without `leave` (a
/// program with a group barrier, which a lane that left would not reach) they run on with their
/// EXEC bits clear. Returns whether this lane goes on into the program.
pub fn compute_gate(lw: &mut Lw, st: &ComputeStart, leave: bool) -> Value {
    if !leave {
        return st.runs;
    }
    if let Some(n) = st.partner_lanes {
        lw.xn = n;
    }
    let lo = lw.rd(126);
    let hi = if lw.wave64 { lw.rd(127) } else { lw.c(0) };
    lw.live_exec = Some((lo, hi));
    lw.land(st.runs, st.inside)
}

/// A compute program's count of passes for each entry of a loop (the HLSL compute mode's
/// `ucl_cap`): the dispatch's share for a group (`IO_LOOP_BUDGET`, loaded once in the entry
/// block; 0 = not known: `LOOP_BUDGET`) among its `threads`, between `DISPATCH_LOOP_PASSES_MIN`
/// and `LOOP_BUDGET`, set there for every loop. Returns it and the loops directly inside each
/// loop (`cfg::loop_parents`), whose counts that loop's head sets back to it.
fn loop_passes(lw: &mut Lw, cfg: &Cfg, threads: u32) -> (Value, BTreeMap<usize, Vec<usize>>) {
    use crate::gpu::recomp::{DISPATCH_LOOP_PASSES_MIN, IO_LOOP_BUDGET};
    let cur = lw.cur();
    let before = lw.s.m.set_insert_before_term(true);
    lw.s.m.set_block(lw.init.entry);
    let io = lw.init.io.expect("io");
    let off = lw.c(IO_LOOP_BUDGET as u32 * 4);
    let share = lw.s.raw_load(io, off, 1)[0];
    let k = lw.c(threads.max(1));
    let each = lw.bin(super::module::BinOp::UDiv, share, k);
    let lo = lw.c(DISPATCH_LOOP_PASSES_MIN);
    let each = lw.umax(each, lo);
    let hi = lw.c(LOOP_BUDGET);
    let each = lw.umin(each, hi);
    let unknown = lw.cmpc(Pred::Eq, share, 0);
    let cap = lw.sel(unknown, hi, each);
    let mut inside: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (h, around) in super::cfg::loop_parents(cfg) {
        lw.wr(VAR_LOOP_PASSES + h as u32, cap);
        if let Some(p) = around {
            inside.entry(p).or_default().push(h);
        }
    }
    lw.s.m.set_block(cur);
    lw.s.m.set_insert_before_term(before);
    (cap, inside)
}

/// The mesh entry's registers (the HLSL mesh mode's prologue): SGPRs from `io` with the
/// wave index in s3[27:24], SCC 0, EXEC = the wave's threads, v5 = group · threads + slot,
/// other VGPRs 0; and the record slots.
pub fn mesh_init(lw: &mut Lw, ms: &MsInterface, tid: Value, io: super::shader::RawUav, pos_clip_base: Option<u64>) {
    let lanes: u32 = if lw.wave64 { 64 } else { 32 };
    let l = lw.c(lanes);
    let wave = lw.bin(super::module::BinOp::UDiv, tid, l);
    let lane = lw.lane;
    let base = lw.mul(wave, l);
    let slot = lw.add(base, lane);
    let gid = lw.s.group_id(0);
    let kr = lw.c(ms.record_dwords() as u32);
    let rec = lw.mul(gid, kr);
    let kv = lw.c(ms.vert_dwords() as u32);
    let sv = lw.mul(slot, kv);
    let vtx = lw.addc(rec, MESH_HEADER as u32);
    let vtx = lw.add(vtx, sv);
    let prm = lw.addc(rec, (MESH_HEADER + ms.max_vertices as usize * ms.vert_dwords()) as u32);
    let prm = lw.add(prm, slot);
    // A record has room for `max_vertices` vertices and `max_primitives` primitives; a thread
    // past either exports nothing (the console's hardware drops an export past what the program
    // asked room for). `res` is a root UAV: nothing bounds a store there, and one past the last
    // record of the buffer is a store to an unmapped address (a retail title's first frames
    // with mesh programs lost the device to a shader's access to unmapped memory).
    let vok = lw.cmpc(Pred::ULt, slot, ms.max_vertices);
    let pok = lw.cmpc(Pred::ULt, slot, ms.max_primitives);
    let zero = lw.c(0);
    let mut sgpr = HashMap::new();
    let o3 = lw.c(12);
    let s3 = lw.s.raw_load(io, o3, 1)[0];
    let s3 = lw.andc(s3, 0xF0FF_FFFF);
    let w24 = lw.shlc(wave, 24);
    let s3 = lw.or(s3, w24);
    sgpr.insert(3, s3);
    sgpr.insert(VAR_SCC, zero);
    let (lo, hi) = entry_exec(lw, ms.threads, tid);
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let kt = lw.c(ms.threads);
    let group_base_offset = lw.c((crate::gpu::recomp::IO_MESH_GROUP_BASE * 4) as u32);
    let group_base = lw.s.raw_load(io, group_base_offset, 1)[0];
    let console_gid = lw.add(gid, group_base);
    let g = lw.mul(console_gid, kt);
    let v5 = lw.add(g, slot);
    let mut vgpr = HashMap::new();
    vgpr.insert(5, v5);
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    lw.mesh = Some(super::lower::MeshCtx {
        slot,
        rec,
        vtx,
        prm,
        vok,
        pok,
        outputs: ms.outputs.clone(),
        pos_clip_base,
        params: ms.params.clone(),
    });
    mesh_preclear_record(lw, ms, rec, slot, vtx, vok, prm, pok);
}

/// Pre-clear a two-pass mesh record before the translated program runs: recycled `FREE_RES`
/// buffers retain previous draws' headers, vertex positions, and primitive indices, so an
/// early-exiting group or any vertex/primitive slot never exported by a lane would otherwise emit
/// stale stretched triangles. Thread `slot == 0` zeroes `(nv, np)`, every thread marks its stride
/// of primitive slots with bit 31 (`null_prim`, `0x8000_0000`) and each vertex slot's `pos.x`
/// (`rec + MESH_HEADER + v * vert_dwords`) with quiet NaN (`0x7FC0_0000`) using 1-dword stores
/// (`MESH_HEADER = 2` leaves vertex/primitive offsets 8-byte aligned, so multi-dword
/// `rawBufferStore(..., align=4)` is avoided); multi-wave groups sync with `ALL_SYNC` before the
/// body can execute `s_sendmsg(GS_ALLOC_REQ)` or `exp pos/prim`.
#[allow(clippy::too_many_arguments)]
fn mesh_preclear_record(
    lw: &mut Lw,
    ms: &MsInterface,
    rec: Value,
    slot: Value,
    vtx: Value,
    vok: Value,
    prm: Value,
    pok: Value,
) {
    const NULL_PRIM: u32 = 0x8000_0000;
    const QNAN_POS_X: u32 = 0x7FC0_0000;
    let res = lw.res.expect("mesh res");
    let is_first = lw.cmpc(Pred::Eq, slot, 0);
    lw.guarded(is_first, &mut |lw| {
        let off = lw.shlc(rec, 2);
        let z = lw.c(0);
        lw.s.raw_store(res, off, &[z, z]);
        Ok(())
    }).expect("mesh header preclear");

    let tri_base = (MESH_HEADER + ms.max_vertices as usize * ms.vert_dwords()) as u32;
    let threads = ms.threads.max(1);
    let passes = ms.max_primitives.div_ceil(threads);
    if passes <= 4 {
        for pass in 0..passes {
            if pass == 0 {
                lw.guarded(pok, &mut |lw| {
                    let off = lw.shlc(prm, 2);
                    let null = lw.c(NULL_PRIM);
                    lw.s.raw_store(res, off, &[null]);
                    Ok(())
                }).expect("mesh prim preclear pass 0");
            } else {
                let idx = lw.addc(slot, pass * threads);
                let ok = lw.cmpc(Pred::ULt, idx, ms.max_primitives);
                lw.guarded(ok, &mut |lw| {
                    let base = lw.addc(rec, tri_base);
                    let at = lw.add(base, idx);
                    let off = lw.shlc(at, 2);
                    let null = lw.c(NULL_PRIM);
                    lw.s.raw_store(res, off, &[null]);
                    Ok(())
                }).expect("mesh prim preclear stride");
            }
        }
    } else {
        let n = lw.c(passes);
        lw.counted_loop(n, &mut |lw, k| {
            let step = lw.c(threads);
            let off_t = lw.mul(k, step);
            let idx = lw.add(slot, off_t);
            let ok = lw.cmpc(Pred::ULt, idx, ms.max_primitives);
            lw.guarded(ok, &mut |lw| {
                let base = lw.addc(rec, tri_base);
                let at = lw.add(base, idx);
                let off = lw.shlc(at, 2);
                let null = lw.c(NULL_PRIM);
                lw.s.raw_store(res, off, &[null]);
                Ok(())
            }).expect("mesh prim preclear loop");
        });
    }

    // Pre-poison each vertex slot's `pos.x` with qNaN (`0x7FC0_0000`, 1 dword per vertex) when
    // `UCL_TWO_PASS_MESH_PRECLEAR_NAN` is enabled (default ON) so a primitive indexing an
    // unexported vertex from a recycled `FREE_RES` record is cleanly culled by the hardware
    // rasterizer instead of stretching to a previous draw's vertex position.
    if lw.two_pass_mesh_preclear_nan {
        let vd = ms.vert_dwords() as u32;
        let vpasses = ms.max_vertices.div_ceil(threads);
        if vpasses <= 4 {
            for pass in 0..vpasses {
                if pass == 0 {
                    lw.guarded(vok, &mut |lw| {
                        let off = lw.shlc(vtx, 2);
                        let qnan = lw.c(QNAN_POS_X);
                        lw.s.raw_store(res, off, &[qnan]);
                        Ok(())
                    }).expect("mesh vert preclear pass 0");
                } else {
                    let idx = lw.addc(slot, pass * threads);
                    let ok = lw.cmpc(Pred::ULt, idx, ms.max_vertices);
                    lw.guarded(ok, &mut |lw| {
                        let kvd = lw.c(vd);
                        let dv = lw.mul(idx, kvd);
                        let base = lw.addc(rec, MESH_HEADER as u32);
                        let at = lw.add(base, dv);
                        let off = lw.shlc(at, 2);
                        let qnan = lw.c(QNAN_POS_X);
                        lw.s.raw_store(res, off, &[qnan]);
                        Ok(())
                    }).expect("mesh vert preclear stride");
                }
            }
        } else {
            let n = lw.c(vpasses);
            lw.counted_loop(n, &mut |lw, k| {
                let step = lw.c(threads);
                let off_t = lw.mul(k, step);
                let idx = lw.add(slot, off_t);
                let ok = lw.cmpc(Pred::ULt, idx, ms.max_vertices);
                lw.guarded(ok, &mut |lw| {
                    let kvd = lw.c(vd);
                    let dv = lw.mul(idx, kvd);
                    let base = lw.addc(rec, MESH_HEADER as u32);
                    let at = lw.add(base, dv);
                    let off = lw.shlc(at, 2);
                    let qnan = lw.c(QNAN_POS_X);
                    lw.s.raw_store(res, off, &[qnan]);
                    Ok(())
                }).expect("mesh vert preclear loop");
            });
        }
    }

    // Single-wave groups (`threads <= hw_lanes`) omit the barrier because program order within
    // the same lane orders both writes: lane 0 zeroes `(nv, np)` and later writes `GS_ALLOC_REQ`,
    // and lane `j` marks primitive slot `j` null before exporting slot `j`. If `GS_ALLOC_REQ`
    // ever switches to a different lane (e.g. `first_lane_live`), add a UAV memory barrier here.
    let hw_lanes: u32 = if lw.wave64 && !lw.split { 64 } else { 32 };
    if ms.threads > hw_lanes {
        lw.s.barrier(super::ops::barrier::ALL_SYNC);
    }
}

/// EXEC at entry: the console wave's threads (static per wave in the split form: no
/// exchange); a constant when every wave of the group is full, so vector writes need no
/// lane guard.
pub(super) fn entry_exec(lw: &mut Lw, total: u32, tid: Value) -> (Value, Value) {
    let zero = lw.c(0);
    if lw.pure_lane_split {
        let lo = if total % 32 == 0 {
            lw.c(u32::MAX)
        } else {
            let t = lw.s.m.i1c(true);
            lw.s.wave_ballot(t)[0]
        };
        return (lo, zero);
    }
    let wave_threads: u32 = if lw.wave64 { 64 } else { 32 };
    let (lo, hi) = if total % wave_threads == 0 {
        let all = lw.c(u32::MAX);
        (all, if lw.wave64 { all } else { zero })
    } else if lw.split {
        let base = lw.andc(tid, !63);
        let t = lw.c(total);
        let n = lw.sub(t, base);
        let k64 = lw.c(64);
        let n = lw.umin(n, k64);
        let all = lw.c(u32::MAX);
        let one = lw.c(1);
        let n31 = lw.andc(n, 31);
        let part = lw.bin(super::module::BinOp::Shl, one, n31);
        let part = lw.sub(part, one);
        let ge32 = lw.cmpc(Pred::UGe, n, 32);
        let lo = lw.sel(ge32, all, part);
        let k32 = lw.c(32);
        let nh = lw.sub(n, k32);
        let nh31 = lw.andc(nh, 31);
        let parth = lw.bin(super::module::BinOp::Shl, one, nh31);
        let parth = lw.sub(parth, one);
        let ge64 = lw.cmpc(Pred::UGe, n, 64);
        let gt32 = lw.cmpc(Pred::UGt, n, 32);
        let hi = lw.sel(gt32, parth, zero);
        let hi = lw.sel(ge64, all, hi);
        (lo, hi)
    } else {
        let t = lw.s.m.i1c(true);
        let w = lw.s.wave_ballot(t);
        // HLSL ballot(): (m.x, m.y) — the second word is 0 in a 32-lane wave
        (w[0], if lw.wave64 { w[1] } else { zero })
    };
    (lo, hi)
}

/// The geometry entry's registers (the HLSL geometry mode's prologue): the group's
/// primitives from `io`, s2 = the GS output area, s3 = ES vertices | GS primitives << 8,
/// SCC 0, EXEC = every lane; v0 / v1 = LDS offsets of each GS lane's triangle vertices,
/// v2 = primitive id, v5 = vertex id, the fetch shader's VGPRs from the pre-fetched
/// vertices; and the GS state (`lower_geom`).
fn geom_init(lw: &mut Lw, g: &GsInterface, _tid: Value, io: super::shader::RawUav, used: &BTreeSet<u64>) {
    use crate::gpu::recomp::{fetched_registers, GS_PRIMS_PER_GROUP, IO_GS_PRIMS, IO_GS_VERTICES};
    let pg = GS_PRIMS_PER_GROUP;
    let rec_i = g.record();
    let o = lw.c((IO_GS_PRIMS * 4) as u32);
    let total = lw.s.raw_load(io, o, 1)[0];
    let o = lw.c((IO_GS_VERTICES * 4) as u32);
    let vin = lw.s.raw_load(io, o, 1)[0];
    let gid = lw.s.group_id(0);
    let kp = lw.c(pg);
    let p0 = lw.mul(gid, kp);
    let more = lw.cmp(Pred::UGt, total, p0);
    let left = lw.sub(total, p0);
    let left = lw.umin(left, kp);
    let zero = lw.c(0);
    let np = lw.sel(more, left, zero);
    let k3 = lw.c(3);
    let nv = lw.mul(np, k3);
    let kr = lw.c(rec_i.record_dwords() as u32);
    let rec = lw.mul(gid, kr);
    let mut sgpr = HashMap::new();
    let s2 = lw.c(g.es_ring_bytes());
    sgpr.insert(2, s2);
    let np8 = lw.shlc(np, 8);
    let s3 = lw.or(nv, np8);
    sgpr.insert(3, s3);
    sgpr.insert(VAR_SCC, zero);
    if lw.split && g.gs_start == Some(0) {
        // the GS alone runs in the lower hardware wave only: no partner half
        lw.partner = Partner::Missing;
        lw.xn = zero;
    }
    let t = lw.b(true);
    let (lo, hi) = lw.ballot(t);
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let lane = lw.lane;
    let item = g.es_item_bytes() / 4;
    let in_np = lw.cmp(Pred::ULt, lane, np);
    let l3 = lw.mul(lane, k3);
    let ki = lw.c(item);
    let a0 = lw.mul(l3, ki);
    let l31 = lw.addc(l3, 1);
    let a1 = lw.mul(l31, ki);
    let a1 = lw.shlc(a1, 16);
    let v0 = lw.or(a0, a1);
    let v0 = lw.sel(in_np, v0, zero);
    let l32 = lw.addc(l3, 2);
    let v1 = lw.mul(l32, ki);
    let v1 = lw.sel(in_np, v1, zero);
    let v2 = lw.add(p0, lane);
    let p03 = lw.mul(p0, k3);
    let v5 = lw.add(p03, lane);
    let mut vgpr = HashMap::new();
    vgpr.insert(0, v0);
    vgpr.insert(1, v1);
    vgpr.insert(2, v2);
    vgpr.insert(5, v5);
    let nreg = g.input_registers();
    let fetched = fetched_registers(&g.es_inputs);
    let in_nv = lw.cmp(Pred::ULt, lane, nv);
    let mut mem = None;
    for &v in used.iter().filter(|&&v| (9..256).contains(&v)) {
        let k = ((v - 9) / 4) as usize;
        if k >= fetched.len() || fetched[k] >= nreg {
            continue;
        }
        let mem = *mem.get_or_insert_with(|| match lw.heap_mem {
            Some(coherent) => {
                let idx = lw.c(crate::gpu::recomp::MEM_HEAP_BASE);
                lw.s.heap_raw_buffer_uav_with_uniform(idx, coherent, !lw.uniform_mem_handles)
            }
            None => lw.mems[0],
        });
        let (r, c) = (fetched[k], ((v - 9) % 4) as u32);
        // mem.Load(vin + ((p0 * 3 + lane) * nreg + r) * 16 + 4c), 0 past the group's vertices
        let kn = lw.c(nreg);
        let x = lw.mul(v5, kn);
        let x = lw.addc(x, r);
        let x = lw.shlc(x, 4);
        let x = lw.add(vin, x);
        let x = lw.addc(x, 4 * c);
        let val = lw.s.raw_load(mem, x, 1)[0];
        let val = lw.sel(in_nv, val, zero);
        vgpr.insert(v as u32, val);
    }
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
    let i32 = lw.s.m.i32();
    let arr = lw.s.m.array(maxt as u64, i32);
    let tri = lw.s.m.alloca(arr, 4);
    let (emitted, strip, ntri, base) = (lw.tmp_var(), lw.tmp_var(), lw.tmp_var(), lw.tmp_var());
    for v in [emitted, strip, ntri] {
        lw.wr(v, zero);
    }
    let none = lw.c(u32::MAX);
    lw.wr(base, none);
    lw.geom = Some(super::lower_geom::GeomCtx { g: g.clone(), emitted, strip, ntri, base, tri, maxt, rec });
}

#[cfg(test)]
#[test]
fn gpu_compact_slots_use_the_dispatch_prologues_exec_mask() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{runner, IO_THREAD_LIMIT};

    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32");
    }
    // Each active lane stores its id in mem[id]. The execution mask itself
    // is the ALU/store predicate, so a stale full mask overwrites sentinels.
    let mut code = Vec::new();
    for (name, enc, fields) in [
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256)][..]),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 130), ("VSRC1", 0)]),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)]),
        ("S_ENDPGM", "ENC_SOPP", &[]),
    ] {
        code.extend(encode(name, enc, fields, None).unwrap());
    }
    let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let kernel = translate_entry(&code, options, Entry::Compute(cs), Some(true), None).unwrap();
    let initial = [0xa5a5_5a5a; 32];
    for (limit, active) in [(0, 32), (17, 17)] {
        let mut io = [0; 128];
        io[IO_THREAD_LIMIT[0]] = limit;
        let got = runner::dispatch(&kernel.dxil, [1, 1, 1], &io, &initial).unwrap();
        let mut expected = initial;
        for (lane, word) in expected[..active].iter_mut().enumerate() {
            *word = lane as u32;
        }
        assert_eq!(&got[..initial.len()], &expected, "DispatchX thread limit {limit}");
    }
}

#[cfg(test)]
fn encode_wwm_sum_and_prefix_kernel(wave64: bool) -> Vec<u8> {
    use crate::gpu::rdna2::encode;

    let mut code = Vec::new();
    let mut emit = |name: &str, enc: &str, fields: &[(&str, u64)], lit: Option<u32>| {
        code.extend(encode(name, enc, fields, lit).unwrap());
    };
    let dpp8 = |emit: &mut dyn FnMut(&str, &str, &[(&str, u64)], Option<u32>), dst: u64, vsrc: u64, sels: [u64; 8]| {
        emit(
            "V_ADD_NC_U32",
            "VOP2_VOP_DPP8",
            &[
                ("VDST", dst),
                ("SRC0", 0xE9),
                ("VSRC0", vsrc),
                ("VSRC1", vsrc),
                ("LANE_SEL_0", sels[0]),
                ("LANE_SEL_1", sels[1]),
                ("LANE_SEL_2", sels[2]),
                ("LANE_SEL_3", sels[3]),
                ("LANE_SEL_4", sels[4]),
                ("LANE_SEL_5", sels[5]),
                ("LANE_SEL_6", sels[6]),
                ("LANE_SEL_7", sels[7]),
            ],
            None,
        );
    };
    let dpp16 = |emit: &mut dyn FnMut(&str, &str, &[(&str, u64)], Option<u32>), dst: u64, vsrc: u64, ctrl: u64, bc: u64| {
        emit(
            "V_ADD_NC_U32",
            "VOP2_VOP_DPP16",
            &[
                ("VDST", dst),
                ("SRC0", 0xFA),
                ("VSRC0", vsrc),
                ("VSRC1", vsrc),
                ("DPP_CTRL", ctrl),
                ("ROW_MASK", 0xF),
                ("BANK_MASK", 0xF),
                ("BOUND_CTRL", bc),
            ],
            None,
        );
    };
    let emit_total = |emit: &mut dyn FnMut(&str, &str, &[(&str, u64)], Option<u32>), dst_sgpr: u64, inactive_src: u64| {
        let (save, restore) = if wave64 { ("S_OR_SAVEEXEC_B64", "S_MOV_B64") } else { ("S_OR_SAVEEXEC_B32", "S_MOV_B32") };
        emit(save, "ENC_SOP1", &[("SDST", 12), ("SSRC0", 193)], None);
        emit("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", inactive_src), ("SRC1", 266), ("SRC2", 12)], None);
        dpp8(emit, 1, 1, [1, 0, 3, 2, 5, 4, 7, 6]);
        dpp8(emit, 1, 1, [2, 2, 0, 0, 6, 6, 4, 4]);
        dpp8(emit, 1, 1, [4, 4, 4, 4, 0, 0, 0, 0]);
        dpp16(emit, 1, 1, 0x140, 1); // row_mirror
        emit("V_PERMLANEX16_B32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 257), ("SRC1", 128), ("SRC2", 128)], None);
        emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 258), ("VSRC1", 1)], None);
        if wave64 {
            emit("V_READLANE_B32", "ENC_VOP3", &[("VDST", 14), ("SRC0", 257), ("SRC1", 160)], None); // lane 32
            emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 14), ("VSRC1", 1)], None);
        }
        emit("V_READLANE_B32", "ENC_VOP3", &[("VDST", dst_sgpr), ("SRC0", 257), ("SRC1", 128)], None); // lane 0
        emit(restore, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 12)], None);
    };

    // Active lanes: v10 = (tid & 7) + 1; s26 = active lane count.
    emit("V_AND_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 135), ("VSRC1", 0)], None);
    emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 129), ("VSRC1", 10)], None);
    let bcnt = if wave64 { "S_BCNT1_I32_B64" } else { "S_BCNT1_I32_B32" };
    emit(bcnt, "ENC_SOP1", &[("SDST", 26), ("SSRC0", 126)], None);

    // Whole-wave total with neutral 0 -> s27.
    emit_total(&mut emit, 27, 128);

    // Exclusive prefix with neutral 0 -> v4.
    let (save, restore) = if wave64 { ("S_OR_SAVEEXEC_B64", "S_MOV_B64") } else { ("S_OR_SAVEEXEC_B32", "S_MOV_B32") };
    emit(save, "ENC_SOP1", &[("SDST", 12), ("SSRC0", 193)], None);
    emit("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 128), ("SRC1", 266), ("SRC2", 12)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 257)], None);
    for (ctrl, bc) in [(0x111, 1), (0x112, 0), (0x114, 0), (0x118, 0)] {
        dpp16(&mut emit, 2, 2, ctrl, bc); // row_shr:1, 2, 4, 8
    }
    emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 255)], Some(0xffff_0000));
    if wave64 {
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 255)], Some(0xffff_0000));
    }
    // (OP_SEL as compilers write it: bit 0 reads lane 15 though it is out of EXEC)
    emit("V_PERMLANEX16_B32", "ENC_VOP3", &[("VDST", 3), ("SRC0", 258), ("SRC1", 193), ("SRC2", 193), ("OP_SEL", 9)], None);
    emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 259), ("VSRC1", 2)], None);
    if wave64 {
        emit("V_READLANE_B32", "ENC_VOP3", &[("VDST", 14), ("SRC0", 258), ("SRC1", 159)], None); // lane 31
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 128)], None);
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 193)], None);
        emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 14), ("VSRC1", 2)], None);
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None);
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 193)], None);
    } else {
        emit("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)], None);
    }
    emit("V_SUB_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 258), ("VSRC1", 1)], None);
    emit(restore, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 12)], None);

    // Whole-wave biased total with inactive sentinel 1 -> s28 (catches early-return even if exited lanes read 0).
    emit_total(&mut emit, 28, 129);

    // Active-lane stores: [active_count, total, prefix, biased_total] at tid * 16.
    emit("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 132), ("VSRC1", 0)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 26)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 27)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 22), ("SRC0", 4 + 256)], None);
    emit("V_MOV_B32", "ENC_VOP1", &[("VDST", 23), ("SRC0", 28)], None);
    for (i, data) in [20u64, 21, 22, 23].into_iter().enumerate() {
        if i > 0 {
            emit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 132), ("VSRC1", 6)], None);
        }
        emit("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", data), ("SADDR", 0x7D)], None);
    }
    emit("S_ENDPGM", "ENC_SOPP", &[], None);
    code
}

#[cfg(test)]
fn assert_compute_gate_keeps_lanes(dxil: &[u8], what: &str) {
    super::validate::validate(dxil).unwrap_or_else(|e| panic!("{what}: validate failed: {e}"));
    let Ok(dis) = super::validate::disassemble(dxil) else {
        return;
    };
    let Some(cond) = dis.lines().find_map(|l| l.trim().strip_prefix("br i1 ")).and_then(|r| r.split(',').next()) else {
        panic!("{what}: expected entry br i1\n{dis}");
    };
    let Some(def) = dis.lines().find(|l| l.trim().starts_with(&format!("{cond} = "))) else {
        panic!("{what}: missing def for {cond}\n{dis}");
    };
    assert!(!def.contains("= and i1 "), "{what}: lanes past thread limit must stay out of EXEC instead of leaving: {def}\n{dis}");
}

#[cfg(test)]
fn run_wwm_sum_and_prefix_test(wave64: bool, limits: &[u32]) {
    use crate::gpu::recomp::{runner, IO_THREAD_LIMIT};

    let lanes: u32 = if wave64 { 64 } else { 32 };
    let what = if wave64 { "wave64" } else { "wave32" };
    let code = encode_wwm_sum_and_prefix_kernel(wave64);
    let cs = CsInterface { threads: [lanes, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1, lds_bytes: None };

    // Always-on native IR check (verifies `leave = false` even on hosts without native wave64).
    let native_opts = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
    let native = translate_entry(&code, native_opts, Entry::Compute(cs.clone()), Some(true), None).unwrap();
    assert_compute_gate_keeps_lanes(&native.dxil, &format!("{what} native"));

    let supported = if wave64 { runner::wave64_programs_supported() } else { runner::wave32_supported() };
    if supported != Ok(true) {
        return runner::skip_test(&format!("no {what}"));
    }
    let split = wave64 && runner::split_wave64();
    let kernel = if split {
        translate_entry(&code, KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 }, Entry::Compute(cs), Some(true), None).unwrap()
    } else {
        native
    };
    const SENTINEL: u32 = 0xA5A5_5A5A;
    let initial = vec![SENTINEL; lanes as usize * 4];
    for &limit in limits {
        let active = if limit == 0 { lanes } else { limit };
        let mut io = [0u32; 128];
        io[IO_THREAD_LIMIT[0]] = limit;
        let got = runner::dispatch(&kernel.dxil, [1, 1, 1], &io, &initial).unwrap();
        let expected_total: u32 = (0..active).map(|t| (t & 7) + 1).sum();
        let expected_biased: u32 = expected_total + (lanes - active);
        let mut expected = initial.clone();
        let mut running = 0u32;
        for t in 0..active {
            let base = t as usize * 4;
            expected[base] = active;
            expected[base + 1] = expected_total;
            expected[base + 2] = running;
            expected[base + 3] = expected_biased;
            running += (t & 7) + 1;
        }
        assert_eq!(&got[..initial.len()], &expected[..], "{what} split={split} limit={limit} active={active}");
    }
}

#[cfg(test)]
#[test]
fn gpu_wave64_whole_wave_total_and_prefix_with_thread_limits() {
    run_wwm_sum_and_prefix_test(true, &[7, 14, 40, 64, 0]);
}

#[cfg(test)]
#[test]
fn gpu_wave32_whole_wave_total_and_prefix_with_thread_limits() {
    run_wwm_sum_and_prefix_test(false, &[7, 14, 32, 0]);
}

#[cfg(test)]
#[test]
fn lds_compare_batch_gates_on_tgsm_budget_and_skips_direct_mesh() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{emit, runner, MsInterface, KERNEL_SGPRS};

    let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
    let cmp = |dst: u64, src: u64| ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", dst), ("SRC0", src), ("SRC1", 256)]);

    // Split-wave64 compute shader with LDS access + 3 consecutive independent whole-live V_CMPs.
    let code = [
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]), // addr 0
        ins("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)]),
        cmp(2, 128),
        cmp(4, 132),
        cmp(6, 160),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 2), ("SSRC1", 4)]),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 7)]),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)]),
        ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
        ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ins("S_ENDPGM", "ENC_SOPP", &[]),
    ]
    .concat();
    let cfg = Cfg::build(&code).expect("cfg");

    // 1. Unit checks on `allow_lds_compare_batch` TGSM budget gating:
    //    For `[64, 1, 1]` (waves=1, no S_BARRIER, no DS_BPERMUTE):
    //    scratch_words = 4 * 3 * 1 + 2 * 1 + 1 = 15 words = 60 bytes -> max guest LDS = 32708.
    let mk_cs = |lds_bytes: Option<u32>| CsInterface {
        threads: [64, 1, 1],
        tid_components: 1,
        lds_bytes,
        ..Default::default()
    };
    assert!(allow_lds_compare_batch(&Entry::Compute(mk_cs(Some(4096))), &cfg.insts));
    assert!(allow_lds_compare_batch(&Entry::Compute(mk_cs(Some(32_768 - 60))), &cfg.insts));
    assert!(!allow_lds_compare_batch(&Entry::Compute(mk_cs(Some(32_768 - 56))), &cfg.insts));
    assert!(!allow_lds_compare_batch(&Entry::Compute(mk_cs(Some(32_768))), &cfg.insts));
    assert!(!allow_lds_compare_batch(&Entry::Compute(mk_cs(None)), &cfg.insts));

    let ms = MsInterface { outputs: Vec::new(), threads: 64, max_vertices: 64, max_primitives: 64, params: None };
    assert!(!allow_lds_compare_batch(&Entry::Mesh(ms.clone()), &cfg.insts));
    assert!(!allow_lds_compare_batch(&Entry::DirectMesh { ms, ps_inputs: None, guest_wave64: true }, &cfg.insts));

    // 2. Compare DXIL exchange count: `lds_bytes: Some(4096)` batches the 3 compares into
    //    1 exchange (fewer `dx.op.barrier` calls under default-ON `Partner::Present`, and fewer
    //    `atomicrmw` spin exchanges under `UCL_X64_PARTNER_PRESENT_VERIFIED=0`), while
    //    `Some(32_768 - 56)` disables 3-word batching yet fits unbatched `xslot = 1` in 32 KiB.
    //    Full `Some(32_768)` fails closed under `Partner::Present` rather than clamping guest LDS.
    let opts = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let _lds = emit::set_x64_lds_mask_demand_for_test(true);
    let k_fit = translate_compute(&code, opts, &mk_cs(Some(4096))).expect("translate lds fit");
    let k_over = translate_compute(&code, opts, &mk_cs(Some(32_768 - 56))).expect("translate lds batch overflow");
    assert!(
        translate_compute(&code, opts, &mk_cs(Some(32_768))).is_err(),
        "32 KiB guest LDS + Partner::Present scratch must fail closed rather than clamping guest LDS"
    );
    super::validate::validate(&k_fit.dxil).expect("validate lds fit");
    super::validate::validate(&k_over.dxil).expect("validate lds batch overflow");
    if crate::gpu::recomp::dxc::location().is_ok() {
        let dis_fit = super::validate::disassemble(&k_fit.dxil).expect("disasm fit");
        let dis_over = super::validate::disassemble(&k_over.dxil).expect("disasm over");
        let b_fit = dis_fit.matches("@dx.op.barrier(").count();
        let b_over = dis_over.matches("@dx.op.barrier(").count();
        assert!(
            b_fit < b_over,
            "LDS-fit 3-word compare batching under Partner::Present must emit fewer barriers (fit={b_fit}, over={b_over})"
        );
        let _pp_off = emit::set_x64_partner_present_verified_for_test(false);
        let k_fit_spin = translate_compute(&code, opts, &mk_cs(Some(4096))).expect("translate lds fit spin");
        let k_over_spin = translate_compute(&code, opts, &mk_cs(Some(32_768 - 56))).expect("translate lds over spin");
        let dis_fit_s = super::validate::disassemble(&k_fit_spin.dxil).expect("disasm fit spin");
        let dis_over_s = super::validate::disassemble(&k_over_spin.dxil).expect("disasm over spin");
        let a_fit = dis_fit_s.matches("atomicrmw").count();
        let a_over = dis_over_s.matches("atomicrmw").count();
        assert!(
            a_fit < a_over,
            "LDS-fit 3-word compare batching under Partner::Spin must emit fewer atomicrmw exchanges (fit={a_fit}, over={a_over})"
        );
    }

    // 3. Live RTX 3060 GPU parity between batched (fit) and unbatched (overflow) LDS shaders.
    if runner::wave32_supported() == Ok(true) {
        let out_fit = runner::dispatch(&k_fit.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0u32; 64]).unwrap();
        let out_over = runner::dispatch(&k_over.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[0u32; 64]).unwrap();
        assert_eq!(&out_fit[..64], &out_over[..64], "batched LDS compare shader must match unbatched output");
        assert!(out_fit[..64].iter().all(|&v| v == 18), "expected 1 + 16 + 1 = 18 across all 64 lanes");
    }
}

#[cfg(test)]
#[test]
fn per_sgpr_divergence_taint_isolates_tainted_descriptors_from_uniform_smem() {
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{emit, MsInterface, PsInterface, VsInterface, HEAP_FLAT, HEAP_WINDOWS};

    let ins = |n: &str, e: &str, f: &[(&str, u64)]| encode(n, e, f, None).unwrap();
    let count_handles = |dxil: &[u8]| -> (usize, usize) {
        super::validate::validate(dxil).expect("valid DXIL");
        let dis = super::validate::disassemble(dxil).expect("disasm");
        let unif = dis
            .lines()
            .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 false)"))
            .count();
        let nonunif = dis
            .lines()
            .filter(|l| l.contains("@dx.op.createHandleFromHeap(") && l.contains("i1 false, i1 true)"))
            .count();
        (unif, nonunif)
    };

    // (a) Compute shader with BOTH:
    //     1) Tainted `V_READFIRSTLANE_B32 s8, v0` -> SALU `s12 = s8 + 4` -> `S_LOAD_DWORDX4 s[16:19], s[12:13]`
    //        (feeding a tainted MUBUF descriptor load -> MUST stay `nonUniform=true`!), AND
    //     2) Independent untainted `S_LOAD_DWORDX4 s[20:23], s[0:1]` -> feeding a uniform MUBUF
    //        descriptor load (MUST promote to `nonUniform=false`!).
    let mixed_code = [
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)]),
        ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 12), ("SSRC0", 8), ("SSRC1", 132)]),
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 13), ("SSRC0", 128)]),
        ins("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 16), ("SBASE", 12 / 2), ("OFFSET", 0), ("SOFFSET", 125)]),
        ins("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 16 / 4), ("SOFFSET", 128)]),
        ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 3), ("VADDR", 1), ("SRSRC", 20 / 4), ("SOFFSET", 128)]),
        ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 256 + 3), ("VSRC1", 2)]),
        ins("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 20 / 4), ("SOFFSET", 128)]),
        ins("S_ENDPGM", "ENC_SOPP", &[]),
    ]
    .concat();

    // Verify per-SGPR divergence bitset directly: s8, s12, s16..s19 tainted; s0..s1, s20..s23 untainted!
    let cfg = Cfg::build(&mixed_code).expect("cfg mixed");
    let (all_div, _, _) = compute_sgpr_divergence(&cfg, false);
    assert_ne!(all_div & (1u128 << 8), 0, "V_READFIRSTLANE dst s8 must be tainted");
    assert_ne!(all_div & (1u128 << 12), 0, "SALU reading s8 must taint s12");
    assert_ne!(all_div & (0xFu128 << 16), 0, "SMEM from tainted s[12:13] must taint s[16:19]");
    assert_eq!(all_div & (3u128 << 0), 0, "untainted s[0:1] must remain clean");
    assert_eq!(all_div & (0xFu128 << 20), 0, "SMEM from clean s[0:1] must keep s[20:23] clean");

    // Loop & divergent scalar-branch propagation: taint created at loop latch propagates back to
    // header, and SGPR written inside a divergent scalar branch (`s_cmp` on tainted s8) is tainted.
    let loop_and_branch = [
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)]), // s8 = 0 initially
        // loop header (pc=4):
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 9), ("SSRC0", 8)]), // s9 reads loop-carried s8!
        ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 9), ("SSRC1", 128)]),
        ins("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 1)]),
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 129)]), // control-dependent write to s14!
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)]), // taints s8 at latch
        ins("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 132)]),
        ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (-7i16) as u16 as u64)]),
        ins("S_ENDPGM", "ENC_SOPP", &[]),
    ]
    .concat();
    let cfg_lb = Cfg::build(&loop_and_branch).expect("cfg loop_and_branch");
    let (div_lb, _, div_br_pcs) = compute_sgpr_divergence(&cfg_lb, false);
    assert_ne!(div_lb & (1u128 << 9), 0, "loop-carried taint must reach header copy s9");
    assert_ne!(div_lb & (1u128 << 14), 0, "divergent scalar branch must taint s14");
    assert!(!div_br_pcs.is_empty(), "divergent scalar branch region must be recorded");
    assert_eq!(div_lb & (1u128 << 0), 0, "unrelated s0 must remain untainted");

    // Translate Compute with heap windows + `UCL_UNIFORM_MEM_HANDLES=1`:
    // tainted handle (`s[16:19]`) stays nonUniform=true; untainted (`s[0:1]` & `s[20:23]`) promote!
    let cs = CsInterface {
        threads: [32, 1, 1],
        user_sgprs: 4,
        tid_components: 1,
        ..Default::default()
    };
    let opts_heap = KernelOptions {
        wave64: false,
        split: false,
        mem_windows: 4 | HEAP_WINDOWS | HEAP_FLAT,
        sampler_base: 0,
    };
    let _uh = emit::set_uniform_mem_handles_for_test(true);
    let _wh = emit::set_wave_uniform_handles_for_test(false);
    let k_cs = translate_compute(&mixed_code, opts_heap, &cs).expect("translate mixed cs");
    if crate::gpu::recomp::dxc::location().is_ok() {
        let (unif, nonunif) = count_handles(&k_cs.dxil);
        assert!(
            unif >= 2 && nonunif >= 1,
            "Compute must promote untainted SMEM descriptors while keeping tainted V_READFIRSTLANE descriptor nonUniform=true (unif={unif}, nonunif={nonunif})"
        );
    }

    // (b) Pixel and Vertex stages MUST stay unconditionally `NonUniform=true` (fail-closed!).
    let sig = |name: &str, system_value: u32| SigElement {
        name: name.into(),
        index: 0,
        system_value,
        component_type: 3,
        register: 0,
        mask: 0xF,
        rw_mask: 0xF,
        stream: 0,
    };
    let clean_load_ps = [
        ins("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 20 / 4), ("SOFFSET", 128)]),
        ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2), ("DONE", 1), ("VM", 1)]),
        ins("S_ENDPGM", "ENC_SOPP", &[]),
    ]
    .concat();
    let clean_load_vs = [
        ins("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 125)]),
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 1), ("SRSRC", 20 / 4), ("SOFFSET", 128)]),
        ins("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2), ("DONE", 1)]),
        ins("S_ENDPGM", "ENC_SOPP", &[]),
    ]
    .concat();
    let opts_gfx = KernelOptions {
        wave64: true,
        split: false,
        mem_windows: 4 | HEAP_WINDOWS,
        sampler_base: 0,
    };
    let ps = PsInterface {
        inputs: vec![sig("SV_Position", 1)],
        outputs: vec![sig("SV_Target", 64)],
        input_ena: 0x2,
        attrs: None,
    };
    let vs = VsInterface {
        inputs: vec![],
        outputs: vec![sig("SV_Position", 1)],
        attr_base: 4,
        params: None,
    };
    let ms = MsInterface {
        outputs: vec![sig("SV_Position", 1)],
        threads: 32,
        max_vertices: 32,
        max_primitives: 32,
        params: None,
    };
    if crate::gpu::recomp::dxc::location().is_ok() {
        let k_ps = translate_pixel(&clean_load_ps, opts_gfx, &ps).expect("translate ps");
        let (unif_ps, nonunif_ps) = count_handles(&k_ps.dxil);
        assert!(unif_ps >= 1, "Pixel stage with untainted SMEM promotes uniform handles (nonunif={nonunif_ps})");

        let k_vs = translate_vertex(&clean_load_vs, opts_gfx, &vs).expect("translate vs");
        let (unif_vs, nonunif_vs) = count_handles(&k_vs.dxil);
        assert_eq!(unif_vs, 0, "Vertex stage must stay unconditionally nonUniform=true (nonunif={nonunif_vs})");
        assert!(nonunif_vs >= 1);

        // Contrast: Mesh stage with clean SMEM promotes!
        let k_ms = translate_mesh(&clean_load_vs, opts_heap, &ms).expect("translate ms");
        let (unif_ms, _) = count_handles(&k_ms.dxil);
        assert!(unif_ms >= 1, "Mesh stage with untainted SMEM must promote to nonUniform=false");
    }
}

#[cfg(test)]
#[test]
fn compute_follow_samplers_resolves_cross_block_and_preserves_dynamic_slots() {
    use crate::gpu::rdna2::encode;
    let ins = |name: &str, enc: &str, f: &[(&str, u64)], lit: Option<u32>| encode(name, enc, f, lit).unwrap();
    let sample = ins(
        "IMAGE_SAMPLE_L",
        "ENC_MIMG",
        &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 6), ("DMASK", 0xF), ("DIM", 1)],
        None,
    );
    let store = ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 4), ("SADDR", 0x7D)], None);
    let endpgm = ins("S_ENDPGM", "ENC_SOPP", &[], None);
    let linear_clamp: [u32; 4] = [0x0000_0049, 0x0000_0000, 0x0005_0000, 0x0000_0000];
    let build_prog = |words: [u32; 4]| {
        let mut code = Vec::new();
        for (i, w) in words.into_iter().enumerate() {
            code.extend(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 24 + i as u64), ("SSRC0", 255)], Some(w)));
        }
        let body_dwords = ((sample.len() + store.len()) / 4) as u64;
        code.extend(ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", body_dwords)], None));
        code.extend(&sample);
        code.extend(&store);
        code.extend(&endpgm);
        code
    };
    let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 24, ..Default::default() };
    let opts = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

    let static_code = build_prog(linear_clamp);
    let k_off = {
        let _g = crate::gpu::recomp::set_compute_follow_samplers_for_test(false);
        translate_compute(&static_code, opts, &cs).expect("translate cs follow=false")
    };
    assert!(k_off.static_samplers.is_empty(), "compute follow=false must stay block-local");

    let k_on = {
        let _g = crate::gpu::recomp::set_compute_follow_samplers_for_test(true);
        translate_compute(&static_code, opts, &cs).expect("translate cs follow=true")
    };
    assert_eq!(k_on.static_samplers, vec![(linear_clamp, false)]);

    // Legitimate dynamic nonzero heap index (`w[3] & 0xFFF != 0`) stays on the dynamic heap path.
    let dynamic_slot_code = build_prog([linear_clamp[0], linear_clamp[1], linear_clamp[2], 5]);
    let k_dyn = {
        let _g = crate::gpu::recomp::set_compute_follow_samplers_for_test(true);
        translate_compute(&dynamic_slot_code, opts, &cs).expect("translate cs dynamic slot")
    };
    assert!(k_dyn.static_samplers.is_empty(), "nonzero heap slot w[3] must not be promoted to static sampler");
}

#[cfg(test)]
#[test]
fn sampler_telemetry_separates_static_zero_cmp1024_and_dynamic_sites() {
    let mut s = Shader::new(Stage::Compute, (6, 6));
    let c0 = s.m.i32c(0);
    let c1024 = s.m.i32c(1024);
    let c5 = s.m.i32c(5);
    let tid = s.thread_id_in_group(0);
    // Resource heap handle must not be counted as a sampler handle.
    let _res = s.handle_from_heap(c0, false, false);
    // Sampler heap handles: const 0, const 1024 (comparison), const 5 (dynamic nonzero), and runtime SSA.
    let _s0 = s.heap_sampler(c0, false, false);
    let _scmp = s.heap_sampler(c1024, true, false);
    let _s5 = s.heap_sampler(c5, false, false);
    let _sdyn = s.heap_sampler(tid, false, true);
    s.m.ret();
    let counts = scan_sampler_telemetry(&s.m, 3);
    assert_eq!(
        counts,
        SamplerTelemetryCounts {
            static_resolved: 3,
            const_zero_fallback: 1,
            const_cmp_1024_fallback: 1,
            dynamic_heap: 2,
        }
    );
}

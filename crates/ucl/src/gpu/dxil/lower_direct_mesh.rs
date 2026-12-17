//! Direct 1-pass `ms_6_6` mesh shader lowering (`UCL_DIRECT_MESH=1`).
//!
//! Translates qualifying NGG console mesh shaders directly to a single DXIL `ms_6_6` pipeline
//! stage without allocating a two-pass record buffer (`res`), compute->mesh barrier, or
//! passthrough mesh shader:
//! - Guest user SGPRs (`s0..s33`) are read from `io[IO_DIRECT_MS_USER_BASE..]` (`io[40..74]`),
//!   leaving `io[0..34]` intact for the linked pixel shader in the same graphics draw.
//! - `s_sendmsg(9)` (`GS_ALLOC_REQ`) stages `(nv, np)` into an 8-byte groupshared header
//!   (`ucl_dm_stage[2]`), while `exp pos*`, `exp param*`, and `exp prim` stage each thread's
//!   own exported & PS-consumed vertex channels and primitive into compact per-thread SSA slots
//!   (`DmPlanSpec` per-component packing, deduplicated per console register/channel).
//! - Wave64 console NGG shaders with cross-half ops (`v_mbcnt`, `v_readlane`, `v_readfirstlane`,
//!   `s_and_saveexec_b64`, `s_wqm_b64`, `ds_bpermute`, `s_barrier`, etc.) run in `wave64-split`
//!   mode (`Partner::Spin` + `safe_bar` + `xdead_exit`) directly inside `ms_6_6` on `wave32_only`
//!   adapters while strictly respecting the 28 KiB D3D12 mesh-shader TGSM limit.
//! - At epilogue reconvergence, after `safe_barrier_exit()` + `barrier(GROUP_SYNC)`, the stage
//!   clamps/couples `(nv, np)`, calls `SetMeshOutputCounts(nv, np)` uniformly, stores the exact
//!   PS-consumed vertex signature via `storeVertexOutput`, and emits unpacked triangles via
//!   `emitIndices` (culling null/out-of-range primitives to `(0, 0, 0)`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::coverage::DirectMeshRejectReason;
use super::graphics::{CompType as GCt, GraphicsIo, Interp, SemKind, Sig, SigElement as GSig};
use super::lower::{err, ComputeInit, LResult, Lw, VAR_DM_PRIM, VAR_DM_VERT, VAR_DM_VERT_MAX, VAR_SCC};
use super::module::{CastOp, Pred, Value};
use super::ops::{barrier, GroupShared};
use super::shader::RawUav;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded, Variant};
use crate::gpu::recomp::{
    elements_at, output_comp_count, output_comp_start, output_param, pos_clip_exports, ps_attribute_slot,
    ps_interp_f16_target, ps_mov_is_fp16, ps_slot_attribute, ranked, MsInterface, ParamPacking, PsInterface,
    IO_DIRECT_MS_USER_BASE,
};

/// D3D12 / DXIL 6.6 hard groupshared memory limit for `ms_6_6` mesh shaders (28 KiB).
pub const DIRECT_MESH_MAX_TGSM_BYTES: usize = 28 * 1024;
/// Groupshared header bytes reserved for `(nv, np)` (`ucl_dm_stage[2]`).
const DIRECT_MESH_COUNTS_BYTES: usize = 2 * 4;

/// Target adapter wave-execution properties used to prove `ms_6_6` wave-size safety.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectMeshCaps {
    pub wave32_only: bool,
    pub graphics_wave32: bool,
}

/// Result of failing closed or admitting a console NGG mesh shader onto `Entry::DirectMesh`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirectMeshEligibility {
    pub exec_wave64: bool,
    pub split_wave64: bool,
    pub guest_wave64: bool,
    pub has_real_s_barrier: bool,
    pub tgsm_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DmConvKind {
    Raw,
    F16ToF32,
    Sx16,
    ToF16Bits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DmChannelKey {
    Pos0(u8),
    Param(u32, u8, DmConvKind),
}

/// Source of one component `(0..4)` of a compact `TEXCOORD` MS vertex output row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmCompactOutComp {
    /// Single 32-bit (or linear `f16`) channel from MS register `reg`, channel `chan`, with `conv`.
    Single {
        reg: u32,
        chan: u8,
        conv: DmConvKind,
    },
    /// Two flat `f16` channels packed 2:1 into one `u32` (`lo` in `[15:0]`, `hi` in `[31:16]`).
    PackedF16Pair {
        lo: (u32, u8, DmConvKind),
        hi: Option<(u32, u8, DmConvKind)>,
    },
}

/// One dense packed `TEXCOORD{index}` row shared identically between MS `OSG1` and PS `ISG1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmCompactRow {
    pub index: u32,
    pub ct: GCt,
    pub interp: Interp,
    pub cols: u8,
    pub comps: Vec<DmCompactOutComp>,
}

/// How PS `interp_gfx` reconstructs a guest `(slot, comp)` read under [`DmCompactLink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmPsChannelSrc {
    /// Dead or unexported by MS -> constant `0` (0 MS channels).
    ConstZero,
    /// Directly stored in `rows[row_idx]` column `col`.
    Direct {
        row_idx: usize,
        col: u8,
        orig_ct: u32,
        row_ct: GCt,
    },
    /// Flat `f16` channel packed 2:1 into a `u32` at `rows[row_idx]` column `col`.
    PackedF16 {
        row_idx: usize,
        col: u8,
        hi_half: bool,
    },
}

/// Fallback-only dense MS↔PS vertex link plan (`UCL_DIRECT_MESH_COMPACT_LINK=1`) eliminating
/// dead/unexported PS inputs, `cols: 4` padding, and flat `PackedF16` 2x expansion so
/// `[split=32]` `19..21`-row MS↔PS pipelines fit within the 32 KiB `ms_6_6` output budget.
#[derive(Clone, Debug)]
pub struct DmCompactLink {
    pub rows: Vec<DmCompactRow>,
    pub ps_map: BTreeMap<(usize, usize), DmPsChannelSrc>,
    pub orig_rows: u32,
    pub compact_rows: u32,
    pub ps_live_channels: u32,
    pub ms_live_channels: u32,
    pub f16_row_bytes: u32,
    pub digest: u64,
}

#[cfg(test)]
thread_local! {
    static TEST_DIRECT_MESH_COMPACT_LINK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub struct TestDirectMeshCompactLinkGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestDirectMeshCompactLinkGuard {
    fn drop(&mut self) {
        TEST_DIRECT_MESH_COMPACT_LINK.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub fn set_direct_mesh_compact_link_for_test(on: bool) -> TestDirectMeshCompactLinkGuard {
    let prev = TEST_DIRECT_MESH_COMPACT_LINK.with(|c| c.replace(Some(on)));
    TestDirectMeshCompactLinkGuard { prev }
}

/// Opt-in flag (`UCL_DIRECT_MESH_COMPACT_LINK=1`/`true`/`on`, default OFF) enabling
/// fallback-only MS↔PS dense live-channel repacking ([`DmCompactLink`]) when standard
/// DirectMesh rejects a pipeline with [`DirectMeshRejectReason::PassthroughSplit`].
pub fn direct_mesh_compact_link_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DIRECT_MESH_COMPACT_LINK.with(|c| c.get()) {
        return v;
    }
    std::env::var("UCL_DIRECT_MESH_COMPACT_LINK")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

const COMPACT_LINK_SENTINEL: &str = "__UCL_DM_COMPACT_LINK__";
static NEXT_COMPACT_LINK_TOKEN: AtomicU64 = AtomicU64::new(1);
static ACTIVE_COMPACT_LINKS: OnceLock<Mutex<HashMap<u64, Arc<DmCompactLink>>>> = OnceLock::new();

/// RAII token registration keeping a [`DmCompactLink`] accessible across
/// `kernel::translate_*` worker-thread boundaries without polluting unrelated translations.
pub struct CompactLinkGuard {
    token: u64,
}

impl CompactLinkGuard {
    pub fn sentinel(&self) -> SigElement {
        SigElement {
            name: COMPACT_LINK_SENTINEL.into(),
            index: self.token as u32,
            system_value: u32::MAX,
            component_type: 0,
            register: (self.token >> 32) as u32,
            mask: 0,
            rw_mask: 0,
            stream: 0,
        }
    }
}

impl Drop for CompactLinkGuard {
    fn drop(&mut self) {
        if let Some(m) = ACTIVE_COMPACT_LINKS.get() {
            if let Ok(mut map) = m.lock() {
                map.remove(&self.token);
            }
        }
    }
}

pub fn register_compact_link(link: Arc<DmCompactLink>) -> CompactLinkGuard {
    let token = NEXT_COMPACT_LINK_TOKEN.fetch_add(1, Ordering::Relaxed);
    let map = ACTIVE_COMPACT_LINKS.get_or_init(|| Mutex::new(HashMap::new()));
    map.lock().unwrap_or_else(|e| e.into_inner()).insert(token, link);
    CompactLinkGuard { token }
}

/// Strips any trailing [`COMPACT_LINK_SENTINEL`] element from `inputs` and looks up the
/// corresponding [`DmCompactLink`]. O(1) tail check with zero cost on standard paths.
pub(super) fn extract_compact_link<'a>(
    inputs: &'a [SigElement],
) -> (&'a [SigElement], Option<Arc<DmCompactLink>>) {
    let Some(last) = inputs.last() else {
        return (inputs, None);
    };
    if last.system_value != u32::MAX || last.name != COMPACT_LINK_SENTINEL {
        return (inputs, None);
    }
    let token = (last.index as u64) | ((last.register as u64) << 32);
    let link = ACTIVE_COMPACT_LINKS
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|map| map.get(&token).cloned());
    (&inputs[..inputs.len() - 1], link)
}

/// Translates a DirectMesh `ms_6_6` shader using the given fallback [`DmCompactLink`].
#[allow(clippy::too_many_arguments)]
pub fn translate_direct_mesh_with_compact_link(
    code: &[u8],
    o: super::kernel::KernelOptions,
    ms: &MsInterface,
    ps_inputs: &[SigElement],
    guest_wave64: bool,
    rodata: &[(u32, Vec<u32>)],
    link: Arc<DmCompactLink>,
) -> Result<super::kernel::Kernel, String> {
    let guard = register_compact_link(link);
    let mut tagged = Vec::with_capacity(ps_inputs.len() + 1);
    tagged.extend_from_slice(ps_inputs);
    tagged.push(guard.sentinel());
    super::kernel::translate_direct_mesh_rodata(code, o, ms, Some(&tagged), guest_wave64, rodata)
}

/// Translates a linked console `ps_6_6` shader consuming the given fallback [`DmCompactLink`].
#[allow(clippy::too_many_arguments)]
pub fn translate_pixel_with_compact_link(
    code: &[u8],
    o: super::kernel::KernelOptions,
    ps: &PsInterface,
    rodata: &[(u32, Vec<u32>)],
    ps_rt32_mask: u8,
    ps_quad_sample_mask: bool,
    link: Arc<DmCompactLink>,
) -> Result<super::kernel::Kernel, String> {
    let guard = register_compact_link(link);
    let mut tagged_ps = ps.clone();
    tagged_ps.inputs.push(guard.sentinel());
    super::kernel::translate_entry_rodata_ps(
        code,
        o,
        super::kernel::Entry::Pixel(tagged_ps),
        rodata,
        ps_rt32_mask,
        ps_quad_sample_mask,
    )
}

/// Build a minimal `ms_6_6` probe shader emitting `SV_Position` plus `f16_rows` `half4`
/// (`CompType::F16`) vertex outputs with `max_vertices = 128, max_primitives = 1`.
fn build_f16_row_probe_mesh(f16_rows: u32, native16: bool) -> Result<Vec<u8>, String> {
    let mut s = super::shader::Shader::new(super::container::Stage::Mesh, (6, 6));
    if native16 {
        s.require(super::shader::Feature::NativeLowPrecision);
    }
    let mut io = GraphicsIo::new(super::container::Stage::Mesh);
    let pos = io.output(GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4));
    let mut outs = Vec::with_capacity(f16_rows as usize);
    for i in 0..f16_rows {
        outs.push(io.output(GSig::user("TEXCOORD", i, GCt::F16, 4)));
    }
    let tid = s.flattened_thread_id_in_group();
    let v3 = s.m.i32c(3);
    let p1 = s.m.i32c(1);
    io.set_mesh_output_counts(&mut s, v3, p1);
    let f32_0 = s.m.f32c(0);
    let f32_1 = s.m.f32c(0x3F80_0000);
    let f16_ty = s.m.f16();
    let f16_0 = s.m.const_float(f16_ty, 0);
    let lt3 = s.m.cmp(Pred::ULt, tid, v3);
    let then_v = s.m.new_block();
    let after_v = s.m.new_block();
    s.m.cond_br(lt3, then_v, after_v);
    s.m.set_block(then_v);
    for (c, &v) in [f32_0, f32_0, f32_0, f32_1].iter().enumerate() {
        io.store_vertex_output(&mut s, pos, 0, c as u8, v, tid);
    }
    for sig in &outs {
        for c in 0..4u8 {
            io.store_vertex_output(&mut s, *sig, 0, c, f16_0, tid);
        }
    }
    s.m.br(after_v);
    s.m.set_block(after_v);
    let z = s.m.i32c(0);
    let eq0 = s.m.cmp(Pred::Eq, tid, z);
    let then_p = s.m.new_block();
    let done = s.m.new_block();
    s.m.cond_br(eq0, then_p, done);
    s.m.set_block(then_p);
    let i1 = s.m.i32c(1);
    let i2 = s.m.i32c(2);
    io.emit_indices(&mut s, z, &[z, i1, i2]);
    s.m.br(done);
    s.m.set_block(done);
    s.m.ret();
    s.try_finish_graphics(
        io,
        super::graphics::StageInfo::Mesh {
            numthreads: [32, 1, 1],
            max_vertices: 128,
            max_primitives: 1,
            topology: super::graphics::Topology::Triangle,
            payload_bytes: 0,
        },
    )
}

/// Empirically probes whether the loaded DXIL validator (>= 1.8) accounts `CompType::F16`
/// (`half4`) mesh vertex output rows as 8 B/row instead of 16 B/row against the 32 KiB
/// (`32,768` B) mesh output ceiling. Fails closed to `16` when no >= 1.8 validator is loaded
/// or when the validator rejects the 17-row (`1*F32 + 16*F16`, 128-vertex) probe (DXIL 6.6
/// accounts every 4-component signature row as 16 bytes).
pub fn probe_validator_f16_row_bytes() -> u32 {
    static BYTES: OnceLock<u32> = OnceLock::new();
    *BYTES.get_or_init(|| {
        if !super::validate::validator_supported() {
            return 16;
        }
        match build_f16_row_probe_mesh(16, true) {
            Ok(dxil) if super::validate::validate(&dxil).is_ok() => 8,
            _ => 16,
        }
    })
}

fn interp_from_u8(v: u8) -> Interp {
    match v {
        1 => Interp::Constant,
        2 => Interp::Linear,
        3 => Interp::LinearCentroid,
        4 => Interp::LinearNoperspective,
        5 => Interp::LinearNoperspectiveCentroid,
        6 => Interp::LinearSample,
        7 => Interp::LinearNoperspectiveSample,
        _ => Interp::Linear,
    }
}

fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

impl DmCompactLink {
    /// Build a fallback dense live-channel link plan between an NGG mesh shader (`ms_code`, `ms`)
    /// and a linked console pixel shader (`ps_code`, `ps`). Returns `None` (fail closed) on any
    /// decode failure or unresolvable PS `v_interp_*` instruction.
    pub fn build(
        ms_code: &[u8],
        ms: &MsInterface,
        ps_code: &[u8],
        ps: &PsInterface,
    ) -> Option<Self> {
        let ms_cfg = super::cfg::Cfg::build(ms_code).ok()?;
        let ps_cfg = super::cfg::Cfg::build(ps_code).ok()?;
        Self::build_from_insts(ms_code, ms, &ms_cfg.insts, ps, &ps_cfg.insts)
    }

    fn build_from_insts(
        ms_code: &[u8],
        ms: &MsInterface,
        ms_insts: &[Decoded],
        ps: &PsInterface,
        ps_insts: &[Decoded],
    ) -> Option<Self> {
        // Pass 1: PS live-read set (`(slot, comp)` + read kind + `Interp` mode).
        let modes = crate::gpu::recomp::emit::ps_attr_modes(ps_insts, ps.input_ena);
        let ps_slots = ranked(&ps.inputs, false);
        let mut slot_interp = Vec::with_capacity(ps_slots.len());
        let mut slot_ct = Vec::with_capacity(ps_slots.len());
        for (k, e) in ps_slots.iter().enumerate() {
            let attr = ps_slot_attribute(ps, k);
            let attr_info = attr.and_then(|a| ps.attrs.as_deref()?.get(a).copied());
            let m = attr.and_then(|a| modes.get(&(a as u32))).cloned().unwrap_or_default();
            let float = matches!(e.component_type, 3 | 6);
            let interp = if !float || attr_info.is_some_and(|a| a.flat) {
                Interp::Constant
            } else {
                match m.as_str() {
                    "sample" => Interp::LinearSample,
                    "centroid" => Interp::LinearCentroid,
                    "noperspective" => Interp::LinearNoperspective,
                    "noperspective centroid" => Interp::LinearNoperspectiveCentroid,
                    "noperspective sample" => Interp::LinearNoperspectiveSample,
                    "nointerpolation" => Interp::Constant,
                    _ => Interp::Linear,
                }
            };
            slot_interp.push(interp);
            slot_ct.push(e.component_type);
        }

        #[derive(Default, Clone, Copy)]
        struct PsReadFlags {
            has_f32_or_raw: bool,
            has_f16: bool,
        }

        let mut ps_reads: BTreeMap<(usize, usize), PsReadFlags> = BTreeMap::new();
        let mut ps_has_setreg = false;
        for d in ps_insts {
            if d.inst.name.starts_with("S_SETREG") {
                ps_has_setreg = true;
            }
            if d.enc.name != "ENC_VINTRP" && !d.inst.name.starts_with("V_INTERP_") {
                continue;
            }
            let name = d.inst.name.to_ascii_lowercase();
            if matches!(name.as_str(), "v_interp_p1_f32" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16") {
                continue;
            }
            if !matches!(name.as_str(), "v_interp_p2_f32" | "v_interp_mov_f32" | "v_interp_p2_f16") {
                return None;
            }
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let (ij, attr, chan, high) = if d.enc.name == "ENC_VINTRP" {
                (f("VSRC"), f("ATTR"), f("ATTRCHAN"), 0)
            } else {
                let s0 = f("SRC0");
                let s1 = f("SRC1");
                (
                    if s1 >= 256 { s1 - 256 } else { s1 },
                    s0 & 0x3F,
                    (s0 >> 6) & 3,
                    (s0 >> 8) & 1,
                )
            };
            if name == "v_interp_mov_f32" && ij != 2 {
                return None;
            }
            let (slot, comp) = if name == "v_interp_p2_f16" {
                ps_interp_f16_target(ps, attr as usize, chan as usize, high as usize)
                    .or_else(|| ps_attribute_slot(ps, attr as usize, chan as usize).map(|s| (s, chan as usize)))?
            } else {
                let slot = ps_attribute_slot(ps, attr as usize, chan as usize)?;
                (slot, chan as usize)
            };
            if slot >= ps_slots.len() || comp >= 4 {
                return None;
            }
            let entry = ps_reads.entry((slot, comp)).or_default();
            match name.as_str() {
                "v_interp_p2_f16" => entry.has_f16 = true,
                "v_interp_mov_f32" => {
                    if ps_mov_is_fp16(ps, attr as usize, slot) {
                        entry.has_f16 = true;
                    } else {
                        entry.has_f32_or_raw = true;
                    }
                }
                _ => entry.has_f32_or_raw = true,
            }
        }

        // Pass 2: MS live-write set & native-f16 register tracking.
        let pos_clip_base = crate::gpu::recomp::pos_clip_base(ms_code, &ms.outputs, ms.params.as_deref(), ms_insts);
        let orig_plan = DmPlanSpec::compute(ms, Some(&ps.inputs), ms_insts, pos_clip_base);
        let orig_rows = orig_plan.packed_output_rows();

        let ms_slots = ranked(&ms.outputs, true);
        let mut raw32_compr_regs = BTreeSet::new();
        let mut reg_has_non_f16 = BTreeSet::new();
        let mut reg_has_f16 = BTreeSet::new();
        let mut written_reg_chan: BTreeSet<(u32, u8)> = BTreeSet::new();
        for d in ms_insts {
            if d.enc.name != "ENC_EXP" {
                continue;
            }
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
            let enabled = |c: usize| if compr { (en >> (c / 2 * 2)) & 3 != 0 } else { (en >> c) & 1 == 1 };
            match tgt {
                13..=15 => {
                    for (j, _comp_idx, chan) in pos_clip_exports(&ms.outputs, pos_clip_base, tgt) {
                        if enabled(chan) {
                            let e = ms_slots[j];
                            written_reg_chan.insert((e.register, chan as u8));
                            reg_has_non_f16.insert(e.register);
                        }
                    }
                }
                32..=63 => {
                    let k = (tgt - 32) as usize;
                    let Some(param) = output_param(&ms.outputs, ms.params.as_deref(), k) else {
                        continue;
                    };
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in std::iter::once((param.register, 0usize))
                                .chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                reg_has_f16.insert(reg);
                                for j in elements_at(&ms.outputs, true, reg) {
                                    let e = ms_slots[j];
                                    let start = output_comp_start(e);
                                    let n = output_comp_count(e);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan < 4 && (en >> (dword_base + chan / 2)) & 1 != 0 {
                                            written_reg_chan.insert((e.register, chan as u8));
                                        }
                                    }
                                }
                            }
                        }
                        ParamPacking::UnpackedF16 => {
                            reg_has_f16.insert(param.register);
                            for j in elements_at(&ms.outputs, true, param.register) {
                                let e = ms_slots[j];
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        written_reg_chan.insert((e.register, chan as u8));
                                    }
                                }
                            }
                        }
                        ParamPacking::Raw32 => {
                            if compr {
                                raw32_compr_regs.insert(param.register);
                            }
                            for j in elements_at(&ms.outputs, true, param.register) {
                                let e = ms_slots[j];
                                if compr && matches!(e.component_type, 3 | 6) {
                                    reg_has_f16.insert(e.register);
                                } else {
                                    reg_has_non_f16.insert(e.register);
                                }
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        written_reg_chan.insert((e.register, chan as u8));
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Pass 3: Intersect PS live reads with MS live writes & classify into dense buckets.
        let mut ps_map: BTreeMap<(usize, usize), DmPsChannelSrc> = BTreeMap::new();
        let mut flat_f16_map: BTreeMap<(u32, u8, DmConvKind), Vec<(usize, usize)>> = BTreeMap::new();
        let mut flat_u32_map: BTreeMap<(u32, u8, DmConvKind), Vec<(usize, usize, u32)>> = BTreeMap::new();
        let mut interp_map: BTreeMap<u8, BTreeMap<(u32, u8, DmConvKind), (bool, Vec<(usize, usize, u32)>)>> =
            BTreeMap::new();

        let mut ms_live_keys: BTreeSet<(u32, u8)> = BTreeSet::new();
        for (&(slot, comp), &rflags) in &ps_reads {
            let pe = ps_slots[slot];
            let ms_elem = ms_slots.iter().copied().find(|o| {
                o.system_value == 0 && o.name.eq_ignore_ascii_case(&pe.name) && o.index == pe.index
            });
            let Some(o) = ms_elem else {
                ps_map.insert((slot, comp), DmPsChannelSrc::ConstZero);
                continue;
            };
            if comp >= output_comp_count(o) {
                ps_map.insert((slot, comp), DmPsChannelSrc::ConstZero);
                continue;
            }
            let chan = output_comp_start(o) + comp;
            if chan >= 4 || !written_reg_chan.contains(&(o.register, chan as u8)) {
                ps_map.insert((slot, comp), DmPsChannelSrc::ConstZero);
                continue;
            }
            ms_live_keys.insert((o.register, chan as u8));
            let interp = slot_interp[slot];
            let orig_ct = slot_ct[slot];
            let native_f16_reg = reg_has_f16.contains(&o.register) && !reg_has_non_f16.contains(&o.register);
            if interp == Interp::Constant {
                if rflags.has_f16 && !rflags.has_f32_or_raw && (!ps_has_setreg || native_f16_reg) {
                    flat_f16_map
                        .entry((o.register, chan as u8, DmConvKind::ToF16Bits))
                        .or_default()
                        .push((slot, comp));
                } else {
                    let conv = param_conv_kind(o, &raw32_compr_regs);
                    flat_u32_map
                        .entry((o.register, chan as u8, conv))
                        .or_default()
                        .push((slot, comp, orig_ct));
                }
            } else {
                let conv = param_conv_kind(o, &raw32_compr_regs);
                let f16_only = rflags.has_f16 && !rflags.has_f32_or_raw;
                let entry = interp_map
                    .entry(interp as u8)
                    .or_default()
                    .entry((o.register, chan as u8, conv))
                    .or_insert_with(|| (true, Vec::new()));
                entry.0 &= f16_only;
                entry.1.push((slot, comp, orig_ct));
            }
        }

        // Pack rows: flat bucket (2:1 f16 pairs + 4:1 u32 sharing `uint4` rows), then each
        // interpolated bucket (4:1 `float4`, or `half4` when validator counts F16 as 8 B/row).
        let f16_row_bytes = probe_validator_f16_row_bytes();
        let mut rows: Vec<DmCompactRow> = Vec::new();
        let mut next_sem_idx = 0u32;

        // Flat bucket -> `CompType::U32`, `Interp::Constant`.
        enum FlatUnit {
            F16Pair {
                lo: (u32, u8, DmConvKind),
                lo_ps: Vec<(usize, usize)>,
                hi: Option<(u32, u8, DmConvKind)>,
                hi_ps: Vec<(usize, usize)>,
            },
            U32Single {
                src: (u32, u8, DmConvKind),
                ps_targets: Vec<(usize, usize, u32)>,
            },
        }
        let mut flat_units: Vec<FlatUnit> = Vec::new();
        let mut f16_iter = flat_f16_map.into_iter();
        while let Some((lo, lo_ps)) = f16_iter.next() {
            if let Some((hi, hi_ps)) = f16_iter.next() {
                flat_units.push(FlatUnit::F16Pair { lo, lo_ps, hi: Some(hi), hi_ps });
            } else {
                flat_units.push(FlatUnit::F16Pair { lo, lo_ps, hi: None, hi_ps: Vec::new() });
            }
        }
        for (src, ps_targets) in flat_u32_map {
            flat_units.push(FlatUnit::U32Single { src, ps_targets });
        }
        for chunk in flat_units.chunks(4) {
            let row_idx = rows.len();
            let mut comps = Vec::with_capacity(chunk.len());
            for (col, unit) in chunk.iter().enumerate() {
                match unit {
                    FlatUnit::F16Pair { lo, lo_ps, hi, hi_ps } => {
                        comps.push(DmCompactOutComp::PackedF16Pair { lo: *lo, hi: *hi });
                        for &(slot, comp) in lo_ps {
                            ps_map.insert(
                                (slot, comp),
                                DmPsChannelSrc::PackedF16 { row_idx, col: col as u8, hi_half: false },
                            );
                        }
                        for &(slot, comp) in hi_ps {
                            ps_map.insert(
                                (slot, comp),
                                DmPsChannelSrc::PackedF16 { row_idx, col: col as u8, hi_half: true },
                            );
                        }
                    }
                    FlatUnit::U32Single { src, ps_targets } => {
                        comps.push(DmCompactOutComp::Single { reg: src.0, chan: src.1, conv: src.2 });
                        for &(slot, comp, orig_ct) in ps_targets {
                            ps_map.insert(
                                (slot, comp),
                                DmPsChannelSrc::Direct {
                                    row_idx,
                                    col: col as u8,
                                    orig_ct,
                                    row_ct: GCt::U32,
                                },
                            );
                        }
                    }
                }
            }
            rows.push(DmCompactRow {
                index: next_sem_idx,
                ct: GCt::U32,
                interp: Interp::Constant,
                cols: comps.len() as u8,
                comps,
            });
            next_sem_idx += 1;
        }

        // Interpolated buckets (`Linear`, `LinearCentroid`, `LinearNoperspective`, etc.).
        for (interp_u8, entries) in interp_map {
            let interp = interp_from_u8(interp_u8);
            let mut f16_items: Vec<((u32, u8, DmConvKind), Vec<(usize, usize, u32)>)> = Vec::new();
            let mut f32_items: Vec<((u32, u8, DmConvKind), Vec<(usize, usize, u32)>)> = Vec::new();
            for (src, (f16_only, ps_targets)) in entries {
                if f16_row_bytes == 8 && f16_only {
                    f16_items.push((src, ps_targets));
                } else {
                    f32_items.push((src, ps_targets));
                }
            }
            if !f32_items.is_empty() {
                let rem = f16_items.len() % 4;
                if rem != 0 {
                    let split_at = f16_items.len() - rem;
                    f32_items.extend(f16_items.drain(split_at..));
                }
            }
            for (row_ct, list) in [(GCt::F16, f16_items), (GCt::F32, f32_items)] {
                for chunk in list.chunks(4) {
                    let row_idx = rows.len();
                    let mut comps = Vec::with_capacity(chunk.len());
                    for (col, (src, ps_targets)) in chunk.iter().enumerate() {
                        comps.push(DmCompactOutComp::Single { reg: src.0, chan: src.1, conv: src.2 });
                        for &(slot, comp, orig_ct) in ps_targets {
                            ps_map.insert(
                                (slot, comp),
                                DmPsChannelSrc::Direct {
                                    row_idx,
                                    col: col as u8,
                                    orig_ct,
                                    row_ct,
                                },
                            );
                        }
                    }
                    rows.push(DmCompactRow {
                        index: next_sem_idx,
                        ct: row_ct,
                        interp,
                        cols: comps.len() as u8,
                        comps,
                    });
                    next_sem_idx += 1;
                }
            }
        }

        let compact_rows = Self::count_ms_output_rows(ms, &rows);
        let digest = Self::compute_digest(&rows, &ps_map, f16_row_bytes);
        Some(Self {
            rows,
            ps_map,
            orig_rows,
            compact_rows,
            ps_live_channels: ps_reads.len() as u32,
            ms_live_channels: ms_live_keys.len() as u32,
            f16_row_bytes,
            digest,
        })
    }

    fn count_ms_output_rows(ms: &MsInterface, rows: &[DmCompactRow]) -> u32 {
        let mut gfx_io = GraphicsIo::new(super::container::Stage::Mesh);
        let _ = gfx_io.output(GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4));
        for row in rows {
            let _ = gfx_io.output(GSig::user("TEXCOORD", row.index, row.ct, row.cols).interp(row.interp));
        }
        for o in ranked(&ms.outputs, true) {
            if matches!(o.system_value, 2 | 3) {
                let _ = gfx_io.output(GSig::new(&o.name, o.index, sig_sem_kind(o), gct(o.component_type), out_comps(o)));
            }
        }
        gfx_io.output_vectors()
    }

    /// Exact per-vertex output bytes counted by the DXIL validator (`16 B/row` on DXIL 6.6;
    /// `8 B/row` for `CompType::F16` rows only when `probe_validator_f16_row_bytes() == 8`).
    pub fn vertex_bytes(&self) -> u32 {
        let f16_rows = if self.f16_row_bytes == 8 {
            self.rows.iter().filter(|r| r.ct == GCt::F16).count() as u32
        } else {
            0
        };
        let full_rows = self.compact_rows.saturating_sub(f16_rows);
        (full_rows * 16 + f16_rows * 8).max(16)
    }

    fn compute_digest(
        rows: &[DmCompactRow],
        ps_map: &BTreeMap<(usize, usize), DmPsChannelSrc>,
        f16_row_bytes: u32,
    ) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        h = fnv1a_step(h, b"UCLDMCL1");
        h = fnv1a_step(h, &f16_row_bytes.to_le_bytes());
        h = fnv1a_step(h, &(rows.len() as u32).to_le_bytes());
        for r in rows {
            h = fnv1a_step(h, &r.index.to_le_bytes());
            h = fnv1a_step(h, &[r.ct as u8, r.interp as u8, r.cols]);
            for c in &r.comps {
                match *c {
                    DmCompactOutComp::Single { reg, chan, conv } => {
                        h = fnv1a_step(h, &[0, chan, conv as u8]);
                        h = fnv1a_step(h, &reg.to_le_bytes());
                    }
                    DmCompactOutComp::PackedF16Pair { lo, hi } => {
                        h = fnv1a_step(h, &[1, lo.1, lo.2 as u8]);
                        h = fnv1a_step(h, &lo.0.to_le_bytes());
                        if let Some(hi) = hi {
                            h = fnv1a_step(h, &[1, hi.1, hi.2 as u8]);
                            h = fnv1a_step(h, &hi.0.to_le_bytes());
                        } else {
                            h = fnv1a_step(h, &[0]);
                        }
                    }
                }
            }
        }
        for (&(slot, comp), &src) in ps_map {
            h = fnv1a_step(h, &(slot as u32).to_le_bytes());
            h = fnv1a_step(h, &(comp as u32).to_le_bytes());
            match src {
                DmPsChannelSrc::ConstZero => h = fnv1a_step(h, &[0]),
                DmPsChannelSrc::Direct { row_idx, col, orig_ct, row_ct } => {
                    h = fnv1a_step(h, &[1, col, row_ct as u8]);
                    h = fnv1a_step(h, &(row_idx as u32).to_le_bytes());
                    h = fnv1a_step(h, &orig_ct.to_le_bytes());
                }
                DmPsChannelSrc::PackedF16 { row_idx, col, hi_half } => {
                    h = fnv1a_step(h, &[2, col, hi_half as u8]);
                    h = fnv1a_step(h, &(row_idx as u32).to_le_bytes());
                }
            }
        }
        h
    }
}

struct DmOutputSpec {
    name: String,
    index: u32,
    kind: SemKind,
    ct: GCt,
    interp: Option<Interp>,
    cols: u8,
    ms_slot: Option<usize>,
    compact_comps: Option<Vec<DmCompactOutComp>>,
}

struct DmPlanSpec {
    outputs: Vec<DmOutputSpec>,
    channel_to_dword: BTreeMap<DmChannelKey, u32>,
    raw32_compr_regs: BTreeSet<u32>,
    vert_dwords: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum DmOutCompStage {
    Single(Option<u32>),
    PackedF16Pair(Option<u32>, Option<u32>),
}

pub struct DirectMeshOut {
    pub sig: Sig,
    pub cols: u8,
    pub ct: GCt,
    pub stage_comps: [DmOutCompStage; 4],
}

pub struct DirectMeshCtx {
    pub io: GraphicsIo,
    pub ms: MsInterface,
    pub slot: Value,
    pub vok: Value,
    pub pok: Value,
    pub tgsm: GroupShared,
    pub vert_dwords: u32,
    pub pos_clip_base: Option<u64>,
    pub out_elements: Vec<DirectMeshOut>,
    channel_to_dword: BTreeMap<DmChannelKey, u32>,
    raw32_compr_regs: BTreeSet<u32>,
}

fn gct(component_type: u32) -> GCt {
    match component_type {
        1 | 4 => GCt::U32,
        2 | 5 => GCt::I32,
        _ => GCt::F32,
    }
}

fn out_comps(e: &SigElement) -> u8 {
    output_comp_count(e) as u8
}

fn sig_sem_kind(e: &SigElement) -> SemKind {
    match e.system_value {
        2 => SemKind::ClipDistance,
        3 => SemKind::CullDistance,
        _ => SemKind::Arbitrary,
    }
}

fn param_conv_kind(e: &SigElement, raw32_compr_regs: &BTreeSet<u32>) -> DmConvKind {
    if raw32_compr_regs.contains(&e.register) {
        match e.component_type {
            3 | 6 => DmConvKind::F16ToF32,
            2 | 5 => DmConvKind::Sx16,
            _ => DmConvKind::Raw,
        }
    } else {
        DmConvKind::Raw
    }
}

/// Maximum whole-record `max_vertices` that DXIL `ms_6_6` accepts for `vertex_bytes` bytes per
/// vertex output record, accounted in 32-vertex chunks against the 32 KiB mesh payload ceiling.
fn direct_mesh_max_vertices_cap_bytes(vertex_bytes: u32) -> u32 {
    let vbytes = vertex_bytes.max(16);
    (32_768 / vbytes).min(256) / 32 * 32
}

/// Maximum whole-record `max_vertices` that DXIL `ms_6_6` accepts for `total_rows` packed
/// `float4` vertex output rows (including `SV_Position`), accounted in 32-vertex chunks
/// against the 32 KiB mesh payload ceiling.
fn direct_mesh_max_vertices_cap_rows(total_rows: u32) -> u32 {
    direct_mesh_max_vertices_cap_bytes(16 * total_rows.max(1))
}

/// Conservative forward dataflow upper bound on `M0 & 0x3FF` (`vtx_cnt`) across every reachable
/// `S_SENDMSG(GS_ALLOC_REQ)` (`SIMM16 & 0xF == 9`). Fails closed to `ms.max_vertices` on any
/// dynamic/unbounded `M0` source, indirect transfer, or missing `GS_ALLOC_REQ`.
pub(super) fn static_gs_alloc_max_vertices(
    cfg: &super::cfg::Cfg,
    ms: &MsInterface,
    waterfall_seeds: &super::waterfall::WaterfallSeeds,
) -> u32 {
    if cfg.rpo.is_empty() || cfg.blocks.is_empty() {
        return ms.max_vertices;
    }
    const TOP: (u32, Option<u32>) = (0x3FF, None);
    let nb = cfg.blocks.len();
    let mut in_state: Vec<[(u32, Option<u32>); 125]> = vec![[TOP; 125]; nb];
    let mut visited = vec![false; nb];
    let entry = cfg.rpo[0];
    visited[entry] = true;

    let read_src = |st: &[(u32, Option<u32>); 125], code: u64, lit: Option<u32>| -> (u32, Option<u32>) {
        match code {
            0..=124 => st[code as usize],
            125 => (0, Some(0)),
            128..=192 => {
                let k = (code - 128) as u32;
                (k & 0x3FF, Some(k))
            }
            193..=208 => {
                let k = (-((code - 192) as i32)) as u32;
                (k & 0x3FF, Some(k))
            }
            255 => match lit {
                Some(k) => (k & 0x3FF, Some(k)),
                None => TOP,
            },
            _ => TOP,
        }
    };

    let step_inst = |d: &Decoded, st: &mut [(u32, Option<u32>); 125]| {
        let n = d.inst.name;
        if (d.inst.flags & rdna2::F_INDIRECT) != 0
            || matches!(n, "S_SETPC_B64" | "S_SWAPPC_B64")
            || n.starts_with("S_CALL")
        {
            *st = [TOP; 125];
            return;
        }
        if let Some(seeds) = waterfall_seeds.get(&d.pc) {
            for &(sb, _) in seeds {
                if (sb as usize) < 125 {
                    st[sb as usize] = TOP;
                }
            }
        }
        // Snapshot old `SDST` before conservative clobbering for read-modify-write scalar ops.
        let sdst_opt = rdna2::field_value(d.enc, &d.words, "SDST").filter(|&r| r < 125);
        let old_sdst = sdst_opt.map(|r| st[r as usize]).unwrap_or(TOP);
        let s0 = rdna2::field_value(d.enc, &d.words, "SSRC0").map(|c| read_src(st, c, d.literal));
        let s1 = rdna2::field_value(d.enc, &d.words, "SSRC1").map(|c| read_src(st, c, d.literal));

        let computed: Option<(usize, (u32, Option<u32>))> = sdst_opt.and_then(|dst| {
            let di = dst as usize;
            let val = match n {
                "S_MOV_B32" => s0?,
                "S_MOVK_I32" => {
                    let imm = rdna2::field_value(d.enc, &d.words, "SIMM16")? as i16 as i32 as u32;
                    (imm & 0x3FF, Some(imm))
                }
                "S_AND_B32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka & kb;
                            (c & 0x3FF, Some(c))
                        }
                        _ => (a.0.min(b.0), None),
                    }
                }
                "S_OR_B32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka | kb;
                            (c & 0x3FF, Some(c))
                        }
                        _ => (a.0.saturating_add(b.0).min(0x3FF), None),
                    }
                }
                "S_LSHL_B32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka.wrapping_shl(kb & 31);
                            (c & 0x3FF, Some(c))
                        }
                        (None, Some(kb)) => {
                            let sh = kb & 31;
                            if sh >= 10 {
                                (0, None)
                            } else {
                                (a.0.checked_shl(sh).unwrap_or(0x3FF).min(0x3FF), None)
                            }
                        }
                        _ => TOP,
                    }
                }
                "S_LSHR_B32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka.wrapping_shr(kb & 31);
                            (c & 0x3FF, Some(c))
                        }
                        _ => TOP,
                    }
                }
                "S_MIN_U32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka.min(kb);
                            (c & 0x3FF, Some(c))
                        }
                        (Some(ka), None) if ka <= 0x3FF => (ka, None),
                        (None, Some(kb)) if kb <= 0x3FF => (kb, None),
                        _ => TOP,
                    }
                }
                "S_ADD_U32" | "S_ADD_I32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = ka.wrapping_add(kb);
                            (c & 0x3FF, Some(c))
                        }
                        _ => (a.0.saturating_add(b.0).min(0x3FF), None),
                    }
                }
                "S_ADDK_I32" => {
                    let imm = rdna2::field_value(d.enc, &d.words, "SIMM16")? as i16 as i32 as u32;
                    match old_sdst.1 {
                        Some(ka) => {
                            let c = ka.wrapping_add(imm);
                            (c & 0x3FF, Some(c))
                        }
                        None if (imm as i32) >= 0 => (old_sdst.0.saturating_add(imm & 0x3FF).min(0x3FF), None),
                        None => TOP,
                    }
                }
                "S_BFE_U32" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let off = kb & 31;
                            let width = (kb >> 16) & 0x7F;
                            let c = if width == 0 {
                                0
                            } else if width >= 32 {
                                ka >> off
                            } else {
                                (ka >> off) & ((1u32 << width) - 1)
                            };
                            (c & 0x3FF, Some(c))
                        }
                        (None, Some(kb)) => {
                            let width = (kb >> 16) & 0x7F;
                            if width == 0 {
                                (0, Some(0))
                            } else if width < 10 {
                                ((1u32 << width) - 1, None)
                            } else {
                                TOP
                            }
                        }
                        _ => TOP,
                    }
                }
                "S_BCNT1_I32_B32" => (32, None),
                "S_BCNT1_I32_B64" => (64, None),
                "S_PACK_LL_B32_B16" => {
                    let (a, b) = (s0?, s1?);
                    match (a.1, b.1) {
                        (Some(ka), Some(kb)) => {
                            let c = (ka & 0xFFFF) | ((kb & 0xFFFF) << 16);
                            (c & 0x3FF, Some(c))
                        }
                        _ => (a.0, None),
                    }
                }
                "S_BFI_B32" => {
                    let (mask, ins) = (s0?, s1?);
                    match (mask.1, ins.1, old_sdst.1) {
                        (Some(km), Some(ki), Some(ko)) => {
                            let c = (km & ki) | (!km & ko);
                            (c & 0x3FF, Some(c))
                        }
                        (Some(km), _, _) if (km & 0x3FF) == 0 => (old_sdst.0, None),
                        (Some(km), _, _) if (km & 0x3FF) == 0x3FF => (ins.0, None),
                        _ => TOP,
                    }
                }
                "S_CSELECT_B32" => {
                    let (a, b) = (s0?, s1?);
                    (a.0.max(b.0), if a.1 == b.1 { a.1 } else { None })
                }
                "S_CMOV_B32" => {
                    let a = s0?;
                    (old_sdst.0.max(a.0), if old_sdst.1 == a.1 { old_sdst.1 } else { None })
                }
                _ => return None,
            };
            Some((di, val))
        });

        // Conservatively clobber every scalar register written by `d`, including implicit
        // mask/carry outputs (`x64_masks::uses`), SDWA-redirected mask outputs (`valu_mask_dst`),
        // and fail-closed on undecodable mask or implicit scalar writers.
        let clobber_mask = |st: &mut [(u32, Option<u32>); 125], mut mask: u128| {
            mask &= (1u128 << 125) - 1;
            while mask != 0 {
                let r = mask.trailing_zeros() as usize;
                st[r] = TOP;
                mask &= mask - 1;
            }
        };
        let (_, sw) = rdna2::sgpr_uses(d);
        for reg in sw {
            if (reg as usize) < 125 {
                st[reg as usize] = TOP;
            }
        }
        let (_, x64_w) = crate::gpu::recomp::x64_masks::uses(d);
        clobber_mask(st, x64_w);
        if super::pure_lane::is_valu_mask_producer(d) {
            match super::pure_lane::valu_mask_dst(d) {
                Some(mask_dst) => clobber_mask(st, mask_dst),
                None => st.fill(TOP),
            }
        } else if d.variant == rdna2::Variant::Sdwa {
            if let Some(mask_dst) = super::pure_lane::valu_mask_dst(d) {
                clobber_mask(st, mask_dst);
            }
        }
        for o in d.ienc.operands {
            if !o.output {
                continue;
            }
            match o.ty {
                "OPR_VCC" => {
                    st[106] = TOP;
                    st[107] = TOP;
                }
                "OPR_M0" => {
                    st[124] = TOP;
                }
                t if o.implicit && (t.starts_with("OPR_SDST") || t.starts_with("OPR_SREG")) => {
                    st.fill(TOP);
                }
                _ => {}
            }
        }
        if let Some(r) = sdst_opt {
            st[r as usize] = TOP;
        }
        if matches!(n, "V_READLANE_B32" | "V_READFIRSTLANE_B32") {
            match rdna2::field_value(d.enc, &d.words, "VDST") {
                Some(r) if r < 125 => st[r as usize] = TOP,
                Some(r) if r == 125 => {}
                _ => st.fill(TOP),
            }
        }
        if n.starts_with("S_MOVRELD") || n.starts_with("S_MOVRELSD") {
            let base = rdna2::field_value(d.enc, &d.words, "SDST").unwrap_or(0).min(106) as usize;
            for slot in &mut st[base..106] {
                *slot = TOP;
            }
        }
        if d.words.is_empty() {
            st.fill(TOP);
        }
        if let Some((di, val)) = computed {
            st[di] = val;
        }
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &cfg.rpo {
            if !visited[b] {
                continue;
            }
            let mut st = in_state[b];
            for &idx in &cfg.blocks[b].insts {
                step_inst(&cfg.insts[idx], &mut st);
            }
            let succs: [Option<usize>; 2] = match cfg.blocks[b].term {
                super::cfg::Term::Jump(t) => [Some(t), None],
                super::cfg::Term::Cond(_, t, f) => [Some(t), Some(f)],
                super::cfg::Term::End => [None, None],
            };
            for succ in succs.into_iter().flatten() {
                if !visited[succ] {
                    visited[succ] = true;
                    in_state[succ] = st;
                    changed = true;
                } else {
                    let dst = &mut in_state[succ];
                    for r in 0..125 {
                        let hi = dst[r].0.max(st[r].0);
                        let cv = if dst[r].1 == st[r].1 { dst[r].1 } else { None };
                        if dst[r] != (hi, cv) {
                            dst[r] = (hi, cv);
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    let mut seen_alloc = false;
    let mut max_vtx = 0u32;
    for &b in &cfg.rpo {
        if !visited[b] {
            continue;
        }
        let mut st = in_state[b];
        for &idx in &cfg.blocks[b].insts {
            let d = &cfg.insts[idx];
            if d.inst.name == "S_SENDMSG"
                && (rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF) == 9
            {
                seen_alloc = true;
                max_vtx = max_vtx.max(st[124].0);
            }
            step_inst(d, &mut st);
        }
    }
    if !seen_alloc {
        ms.max_vertices
    } else {
        max_vtx.max(1).min(ms.max_vertices)
    }
}

fn check_tgsm_budget(tgsm_bytes: usize) -> Result<(), DirectMeshRejectReason> {
    if tgsm_bytes > DIRECT_MESH_MAX_TGSM_BYTES {
        Err(DirectMeshRejectReason::TgsmBudget)
    } else {
        Ok(())
    }
}

/// Upper-bound groupshared bytes required by `wave64-split` (`ucl_xw`/`ucl_xs`/`ucl_xc`)
/// and multi-wave `safe_bar` (`ucl_bar`) in `setup_storage` (0 guest LDS).
fn split_and_barrier_tgsm_bytes(
    insts: &[Decoded],
    ms: &MsInterface,
    split_wave64: bool,
    batch_words: u32,
) -> usize {
    let mut split_dwords = 0u32;
    if split_wave64 {
        let waves = ms.threads.div_ceil(64).max(1);
        let mut xslot = batch_words.max(1);
        for d in insts {
            if d.inst.name == "DS_BPERMUTE_B32" {
                xslot = xslot.max(32);
            }
            if d.enc.name == "ENC_SMEM"
                && ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1))
            {
                let w = match d.inst.name.rsplit('_').next().unwrap_or("") {
                    "DWORDX2" => 2,
                    "DWORDX4" => 4,
                    "DWORDX8" => 8,
                    "DWORDX16" => 16,
                    _ => 1,
                };
                xslot = xslot.max(w);
            }
        }
        split_dwords += 1; // ucl_xw
        if ms.threads > 32 {
            // Multi-wave Partner::Present (`2 * xslot * waves` dwords; zero `ucl_xc`/`ucl_bar`).
            split_dwords += 2 * xslot * waves;
        }
    }
    split_dwords as usize * 4
}

impl DmPlanSpec {
    /// Compute the exact vertex output elements (matching `emit::passthrough_vertex`) and the
    /// minimal set of staged per-component channels that are both exported and consumed,
    /// deduplicating elements that share a console export register.
    fn compute(
        ms: &MsInterface,
        ps_inputs: Option<&[SigElement]>,
        insts: &[Decoded],
        pos_clip_base: Option<u64>,
    ) -> Self {
        let slots = ranked(&ms.outputs, true);
        let mut outputs = Vec::new();
        outputs.push(DmOutputSpec {
            name: "SV_Position".into(),
            index: 0,
            kind: SemKind::Position,
            ct: GCt::F32,
            interp: None,
            cols: 4,
            ms_slot: None,
            compact_comps: None,
        });
        match ps_inputs {
            None => {
                for (k, e) in slots.iter().enumerate() {
                    outputs.push(DmOutputSpec {
                        name: e.name.clone(),
                        index: e.index,
                        kind: sig_sem_kind(e),
                        ct: gct(e.component_type),
                        interp: None,
                        cols: out_comps(e),
                        ms_slot: Some(k),
                        compact_comps: None,
                    });
                }
            }
            Some(ins) => {
                for e in ranked(ins, false) {
                    let ms_slot = slots.iter().position(|o| {
                        o.system_value == 0 && o.name.eq_ignore_ascii_case(&e.name) && o.index == e.index
                    });
                    outputs.push(DmOutputSpec {
                        name: e.name.clone(),
                        index: e.index,
                        kind: SemKind::Arbitrary,
                        ct: gct(e.component_type),
                        interp: None,
                        cols: 4,
                        ms_slot,
                        compact_comps: None,
                    });
                }
                for (k, o) in slots.iter().enumerate() {
                    if matches!(o.system_value, 2 | 3) {
                        outputs.push(DmOutputSpec {
                            name: o.name.clone(),
                            index: o.index,
                            kind: sig_sem_kind(o),
                            ct: gct(o.component_type),
                            interp: None,
                            cols: out_comps(o),
                            ms_slot: Some(k),
                            compact_comps: None,
                        });
                    }
                }
            }
        }

        // First collect registers exported with `Raw32` + `COMPR=1` (whose component conversion
        // depends on each signature element's `component_type`).
        let mut raw32_compr_regs = BTreeSet::new();
        for d in insts {
            if d.enc.name != "ENC_EXP" {
                continue;
            }
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let (tgt, compr) = (f("TGT"), f("COMPR") != 0);
            if compr && (32..=63).contains(&tgt) {
                let k = (tgt - 32) as usize;
                if let Some(param) = output_param(&ms.outputs, ms.params.as_deref(), k) {
                    if param.packing == ParamPacking::Raw32 {
                        raw32_compr_regs.insert(param.register);
                    }
                }
            }
        }

        let mut written = BTreeSet::new();
        for d in insts {
            if d.enc.name != "ENC_EXP" {
                continue;
            }
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
            let enabled = |c: usize| if compr { (en >> (c / 2 * 2)) & 3 != 0 } else { (en >> c) & 1 == 1 };
            match tgt {
                12 => {
                    for c in 0..4 {
                        if enabled(c) {
                            written.insert(DmChannelKey::Pos0(c as u8));
                        }
                    }
                }
                13..=15 => {
                    for (j, _comp_idx, chan) in pos_clip_exports(&ms.outputs, pos_clip_base, tgt) {
                        if enabled(chan) {
                            let e = slots[j];
                            written.insert(DmChannelKey::Param(
                                e.register,
                                chan as u8,
                                param_conv_kind(e, &raw32_compr_regs),
                            ));
                        }
                    }
                }
                32..=63 => {
                    let k = (tgt - 32) as usize;
                    let Some(param) = output_param(&ms.outputs, ms.params.as_deref(), k) else {
                        continue;
                    };
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in std::iter::once((param.register, 0usize))
                                .chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in elements_at(&ms.outputs, true, reg) {
                                    let e = slots[j];
                                    let start = output_comp_start(e);
                                    let n = output_comp_count(e);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan < 4 && (en >> (dword_base + chan / 2)) & 1 != 0 {
                                            written.insert(DmChannelKey::Param(
                                                e.register,
                                                chan as u8,
                                                param_conv_kind(e, &raw32_compr_regs),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                        ParamPacking::UnpackedF16 | ParamPacking::Raw32 => {
                            for j in elements_at(&ms.outputs, true, param.register) {
                                let e = slots[j];
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        written.insert(DmChannelKey::Param(
                                            e.register,
                                            chan as u8,
                                            param_conv_kind(e, &raw32_compr_regs),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let mut channel_to_dword = BTreeMap::new();
        let mut next_dword = 0u32;
        for (elem_idx, spec) in outputs.iter().enumerate() {
            for c in 0..spec.cols {
                let key = if elem_idx == 0 {
                    Some(DmChannelKey::Pos0(c))
                } else {
                    spec.ms_slot.and_then(|j| {
                        let e = slots[j];
                        let comp = c as usize;
                        if comp >= output_comp_count(e) {
                            return None;
                        }
                        let chan = output_comp_start(e) + comp;
                        (chan < 4).then(|| {
                            DmChannelKey::Param(e.register, chan as u8, param_conv_kind(e, &raw32_compr_regs))
                        })
                    })
                };
                if let Some(k) = key.filter(|k| written.contains(k)) {
                    channel_to_dword.entry(k).or_insert_with(|| {
                        let d = next_dword;
                        next_dword += 1;
                        d
                    });
                }
            }
        }
        Self {
            outputs,
            channel_to_dword,
            raw32_compr_regs,
            vert_dwords: next_dword,
        }
    }

    /// Build a [`DmPlanSpec`] from a fallback [`DmCompactLink`], emitting dense packed
    /// `TEXCOORD` rows (`SV_Position` + `link.rows` + clip/cull) and staging only live channels.
    fn compute_compact(
        ms: &MsInterface,
        link: &DmCompactLink,
        insts: &[Decoded],
        pos_clip_base: Option<u64>,
    ) -> Self {
        let slots = ranked(&ms.outputs, true);
        let mut raw32_compr_regs = BTreeSet::new();
        let mut written_pos0 = [false; 4];
        let mut written_reg_chan: BTreeSet<(u32, u8)> = BTreeSet::new();
        for d in insts {
            if d.enc.name != "ENC_EXP" {
                continue;
            }
            let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
            let (en, tgt, compr) = (f("EN"), f("TGT"), f("COMPR") != 0);
            let enabled = |c: usize| if compr { (en >> (c / 2 * 2)) & 3 != 0 } else { (en >> c) & 1 == 1 };
            match tgt {
                12 => {
                    for c in 0..4 {
                        if enabled(c) {
                            written_pos0[c] = true;
                        }
                    }
                }
                13..=15 => {
                    for (j, _comp_idx, chan) in pos_clip_exports(&ms.outputs, pos_clip_base, tgt) {
                        if enabled(chan) {
                            written_reg_chan.insert((slots[j].register, chan as u8));
                        }
                    }
                }
                32..=63 => {
                    let k = (tgt - 32) as usize;
                    let Some(param) = output_param(&ms.outputs, ms.params.as_deref(), k) else {
                        continue;
                    };
                    if compr && param.packing == ParamPacking::Raw32 {
                        raw32_compr_regs.insert(param.register);
                    }
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in std::iter::once((param.register, 0usize))
                                .chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in elements_at(&ms.outputs, true, reg) {
                                    let e = slots[j];
                                    let start = output_comp_start(e);
                                    let n = output_comp_count(e);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan < 4 && (en >> (dword_base + chan / 2)) & 1 != 0 {
                                            written_reg_chan.insert((e.register, chan as u8));
                                        }
                                    }
                                }
                            }
                        }
                        ParamPacking::UnpackedF16 | ParamPacking::Raw32 => {
                            for j in elements_at(&ms.outputs, true, param.register) {
                                let e = slots[j];
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        written_reg_chan.insert((e.register, chan as u8));
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let mut outputs = Vec::with_capacity(1 + link.rows.len() + 2);
        outputs.push(DmOutputSpec {
            name: "SV_Position".into(),
            index: 0,
            kind: SemKind::Position,
            ct: GCt::F32,
            interp: None,
            cols: 4,
            ms_slot: None,
            compact_comps: None,
        });
        for row in &link.rows {
            outputs.push(DmOutputSpec {
                name: "TEXCOORD".into(),
                index: row.index,
                kind: SemKind::Arbitrary,
                ct: row.ct,
                interp: Some(row.interp),
                cols: row.cols,
                ms_slot: None,
                compact_comps: Some(row.comps.clone()),
            });
        }
        for (k, o) in slots.iter().enumerate() {
            if matches!(o.system_value, 2 | 3) {
                outputs.push(DmOutputSpec {
                    name: o.name.clone(),
                    index: o.index,
                    kind: sig_sem_kind(o),
                    ct: gct(o.component_type),
                    interp: None,
                    cols: out_comps(o),
                    ms_slot: Some(k),
                    compact_comps: None,
                });
            }
        }

        let mut channel_to_dword = BTreeMap::new();
        let mut next_dword = 0u32;
        let mut alloc = |key: DmChannelKey| {
            channel_to_dword.entry(key).or_insert_with(|| {
                let d = next_dword;
                next_dword += 1;
                d
            });
        };
        for (c, &w) in written_pos0.iter().enumerate() {
            if w {
                alloc(DmChannelKey::Pos0(c as u8));
            }
        }
        for spec in &outputs[1..] {
            if let Some(comps) = &spec.compact_comps {
                for comp in comps {
                    match *comp {
                        DmCompactOutComp::Single { reg, chan, conv } => {
                            if written_reg_chan.contains(&(reg, chan)) {
                                alloc(DmChannelKey::Param(reg, chan, conv));
                            }
                        }
                        DmCompactOutComp::PackedF16Pair { lo, hi } => {
                            if written_reg_chan.contains(&(lo.0, lo.1)) {
                                alloc(DmChannelKey::Param(lo.0, lo.1, lo.2));
                            }
                            if let Some(hi) = hi {
                                if written_reg_chan.contains(&(hi.0, hi.1)) {
                                    alloc(DmChannelKey::Param(hi.0, hi.1, hi.2));
                                }
                            }
                        }
                    }
                }
            } else if let Some(j) = spec.ms_slot {
                let e = slots[j];
                let start = output_comp_start(e);
                let n = output_comp_count(e);
                for comp_idx in 0..n {
                    let chan = start + comp_idx;
                    if chan < 4 && written_reg_chan.contains(&(e.register, chan as u8)) {
                        alloc(DmChannelKey::Param(
                            e.register,
                            chan as u8,
                            param_conv_kind(e, &raw32_compr_regs),
                        ));
                    }
                }
            }
        }
        Self {
            outputs,
            channel_to_dword,
            raw32_compr_regs,
            vert_dwords: next_dword,
        }
    }

    /// Exact number of packed DXIL `OSG1` vertex output rows (matching `GraphicsIo::place(Dir::Out)`),
    /// packing narrow clip/cull distances and `<4`-col outputs.
    fn packed_output_rows(&self) -> u32 {
        let mut gfx_io = GraphicsIo::new(super::container::Stage::Mesh);
        for spec in &self.outputs {
            let mut gsig = GSig::new(&spec.name, spec.index, spec.kind, spec.ct, spec.cols);
            if let Some(ip) = spec.interp {
                gsig = gsig.interp(ip);
            }
            let _ = gfx_io.output(gsig);
        }
        gfx_io.output_vectors()
    }
}

fn is_wave64_scalar_mask_op(name: &str) -> bool {
    matches!(
        name,
        "S_BCNT0_I32_B64"
            | "S_BCNT1_I32_B64"
            | "S_FF0_I32_B64"
            | "S_FF1_I32_B64"
            | "S_FLBIT_I32_B64"
            | "S_FLBIT_I32_I64"
            | "S_WQM_B64"
            | "S_BREV_B64"
            | "S_BITCMP0_B64"
            | "S_BITCMP1_B64"
            | "S_BITSET0_B64"
            | "S_BITSET1_B64"
    )
}

/// True if `d` writes `EXEC_LO` (`sreg(126)`) or `EXEC_HI` (`sreg(127)`), including scalar ALU /
/// SMEM destinations in `126..=127`, `V_CMPX_*`, and SDWA `SD=1` overrides targeting `EXEC`.
fn writes_exec(d: &Decoded) -> bool {
    if d.inst.name.starts_with("V_CMPX") {
        return true;
    }
    if rdna2::sgpr_uses(d).1.iter().any(|&r| matches!(r, 126 | 127)) {
        return true;
    }
    if d.ienc
        .operands
        .iter()
        .any(|o| o.output && matches!(o.ty, "OPR_EXEC" | "OPR_SDST_EXEC"))
    {
        return true;
    }
    if d.variant == Variant::Sdwa {
        if let Some(ext) = super::lower::ext_encoding(d) {
            if rdna2::field_value(ext, &d.words, "SD") == Some(1)
                && matches!(rdna2::field_value(ext, &d.words, "SDST"), Some(126 | 127))
            {
                return true;
            }
        }
    }
    false
}

/// Fail-closed gate determining whether a console NGG mesh shader linked with `ps_inputs`
/// can execute as a direct 1-pass `ms_6_6` pipeline on an adapter with `caps`.
pub fn assess_direct_mesh_eligibility(
    code: &[u8],
    ms: &MsInterface,
    ps_inputs: Option<&[SigElement]>,
    guest_wave64: bool,
    caps: DirectMeshCaps,
) -> Result<DirectMeshEligibility, DirectMeshRejectReason> {
    assess_direct_mesh_eligibility_inner(code, ms, ps_inputs, None, guest_wave64, caps)
}

/// Fallback-only eligibility gate for `UCL_DIRECT_MESH_COMPACT_LINK=1`: builds a dense
/// [`DmCompactLink`] from `(ms_code, ms, ps_code, ps)` and verifies the compacted MS↔PS pair
/// fits within the 32 KiB `ms_6_6` output budget and all DirectMesh wave/sync/TGSM invariants.
pub fn assess_direct_mesh_eligibility_compact(
    ms_code: &[u8],
    ms: &MsInterface,
    ps_code: &[u8],
    ps: &PsInterface,
    guest_wave64: bool,
    caps: DirectMeshCaps,
) -> Result<(DirectMeshEligibility, Arc<DmCompactLink>), DirectMeshRejectReason> {
    let link = DmCompactLink::build(ms_code, ms, ps_code, ps)
        .ok_or(DirectMeshRejectReason::PassthroughSplit)?;
    let elig = assess_direct_mesh_eligibility_inner(
        ms_code,
        ms,
        Some(&ps.inputs),
        Some(&link),
        guest_wave64,
        caps,
    )?;
    Ok((elig, Arc::new(link)))
}

fn log_residual_passthrough_split_once(link: &DmCompactLink, max_vertices: u32, eff_vertices: u32, cap: u32) {
    static SEEN: OnceLock<Mutex<BTreeSet<u64>>> = OnceLock::new();
    let set = SEEN.get_or_init(|| Mutex::new(BTreeSet::new()));
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() < 16 && guard.insert(link.digest) {
        crate::xlog_info!(
            "[DIRECT-MESH-SPLIT] residual PassthroughSplit after DmCompactLink: orig_rows={} compact_rows={} vertex_bytes={} f16_row_bytes={} ps_live_ch={} ms_live_ch={} max_verts={} eff_verts={} cap={}",
            link.orig_rows,
            link.compact_rows,
            link.vertex_bytes(),
            link.f16_row_bytes,
            link.ps_live_channels,
            link.ms_live_channels,
            max_vertices,
            eff_vertices,
            cap,
        );
    }
}

fn assess_direct_mesh_eligibility_inner(
    code: &[u8],
    ms: &MsInterface,
    ps_inputs: Option<&[SigElement]>,
    compact_link: Option<&DmCompactLink>,
    guest_wave64: bool,
    caps: DirectMeshCaps,
) -> Result<DirectMeshEligibility, DirectMeshRejectReason> {
    if ms.threads == 0
        || ms.threads > 128
        || ms.max_vertices == 0
        || ms.max_vertices > 256
        || ms.max_primitives == 0
        || ms.max_primitives > 256
    {
        return Err(DirectMeshRejectReason::OutputBudget);
    }

    let report = crate::gpu::recomp::mesh_wave::analyze(code);
    if report.undecoded_at.is_some() || !report.invalid_branch_targets.is_empty() {
        return Err(DirectMeshRejectReason::TranslateFailed);
    }
    let Ok(mut cfg) = super::cfg::Cfg::build(code) else {
        return Err(DirectMeshRejectReason::TranslateFailed);
    };
    if cfg.insts.iter().any(|d| {
        super::kernel::real_lds_access(d)
            || (d.enc.name == "ENC_DS" && rdna2::field_value(d.enc, &d.words, "GDS") == Some(1))
    }) {
        return Err(DirectMeshRejectReason::LdsStage);
    }

    if report.allocation_messages.is_empty() || report.exports.is_empty() {
        return Err(DirectMeshRejectReason::SendmsgOrExport);
    }
    let mut has_wave64_scalar_mask = false;
    let mut has_writes_exec = false;
    let mut has_half_shuffle = false;
    let mut has_dpp = false;
    let mut has_vopc_or_wave = false;
    for d in &cfg.insts {
        let name = d.inst.name;
        if name == "DS_PERMUTE_B32" {
            return Err(DirectMeshRejectReason::Wave64Hazard);
        }
        if name == "S_SENDMSG" {
            let msg = rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 0xF;
            if !matches!(msg, 0 | 9 | 10) {
                return Err(DirectMeshRejectReason::SendmsgOrExport);
            }
        }
        if d.enc.name == "ENC_EXP" {
            let tgt = rdna2::field_value(d.enc, &d.words, "TGT").unwrap_or(0);
            if !matches!(tgt, 9 | 12..=15 | 20 | 32..=63) {
                return Err(DirectMeshRejectReason::SendmsgOrExport);
            }
        }
        if matches!(d.variant, Variant::Dpp8 | Variant::Dpp16) {
            has_dpp = true;
            has_vopc_or_wave = true;
        }
        if matches!(name, "DS_SWIZZLE_B32" | "V_PERMLANE16_B32" | "V_PERMLANEX16_B32") {
            has_half_shuffle = true;
            has_vopc_or_wave = true;
        }
        if is_wave64_scalar_mask_op(name) {
            has_wave64_scalar_mask = true;
            has_vopc_or_wave = true;
        }
        if writes_exec(d) {
            has_writes_exec = true;
            has_vopc_or_wave = true;
        }
        if name.starts_with("V_CMP") || name.contains("_CO_") {
            has_vopc_or_wave = true;
        }
    }

    let cross_half_hazard = !report.mbcnt_hi.is_empty()
        || !report.saveexec.is_empty()
        || !report.wrexec.is_empty()
        || report.cross_half_lane_reads() > 0;
    let needs_split_wave64 = cross_half_hazard
        || !report.whole_mask_branches.is_empty()
        || !report.mask_scc_branches.is_empty()
        || (ms.threads > 32
            && (!report.mbcnt_lo.is_empty() || has_wave64_scalar_mask || has_writes_exec));
    let (exec_wave64, split_wave64) = if caps.wave32_only {
        if guest_wave64 && needs_split_wave64 {
            (true, true)
        } else {
            (false, false)
        }
    } else if !caps.graphics_wave32 {
        if !guest_wave64
            && (cross_half_hazard
                || !report.whole_mask_branches.is_empty()
                || !report.mask_scc_branches.is_empty()
                || !report.mbcnt_lo.is_empty()
                || has_wave64_scalar_mask
                || has_dpp
                || has_half_shuffle
                || has_vopc_or_wave)
        {
            return Err(DirectMeshRejectReason::WaveSizeAmbiguous);
        }
        (guest_wave64, false)
    } else {
        // SM 6.6 `ms_6_6` lacks `[WaveSize]`: adapters with `Min=32, Max>=64` may pick either
        // wave size at runtime, so fail closed unless the shader has <= 32 threads in wave32 mode
        // with no wave-size-sensitive operations.
        if guest_wave64
            || ms.threads > 32
            || cross_half_hazard
            || !report.whole_mask_branches.is_empty()
            || !report.mask_scc_branches.is_empty()
            || !report.mbcnt_lo.is_empty()
            || has_wave64_scalar_mask
            || has_dpp
            || has_half_shuffle
            || has_vopc_or_wave
        {
            return Err(DirectMeshRejectReason::WaveSizeAmbiguous);
        }
        (false, false)
    };

    let pos_clip_base = crate::gpu::recomp::pos_clip_base(code, &ms.outputs, ms.params.as_deref(), &cfg.insts);
    let plan = match compact_link {
        Some(link) => DmPlanSpec::compute_compact(ms, link, &cfg.insts, pos_clip_base),
        None => DmPlanSpec::compute(ms, ps_inputs, &cfg.insts, pos_clip_base),
    };
    let total_rows = plan.packed_output_rows();
    if total_rows == 0 || total_rows > 32 || plan.vert_dwords > VAR_DM_VERT_MAX {
        return Err(DirectMeshRejectReason::OutputBudget);
    }
    let has_real_s_barrier = !report.barriers.is_empty();
    // Run the exact same waterfall collapse + mask-exchange analysis as `kernel.rs` and verify
    // every interior `GROUP_SYNC` point (`S_BARRIER` and cross-half exchanges) is workgroup-uniform.
    let coherent_images = crate::gpu::recomp::emit::coherent_images_for_insts(&cfg.insts, true);
    let waterfall_seeds =
        super::waterfall::collapse_for_stage(&mut cfg, exec_wave64, split_wave64, None, coherent_images);
    let effective_max_vertices = static_gs_alloc_max_vertices(&cfg, ms, &waterfall_seeds);
    let max_verts_cap = match compact_link {
        Some(link) => direct_mesh_max_vertices_cap_bytes(link.vertex_bytes()),
        None => direct_mesh_max_vertices_cap_rows(total_rows),
    };
    if effective_max_vertices > max_verts_cap {
        if let Some(link) = compact_link {
            log_residual_passthrough_split_once(link, ms.max_vertices, effective_max_vertices, max_verts_cap);
        }
        return Err(DirectMeshRejectReason::PassthroughSplit);
    }
    let all_masks = std::env::var_os("UCL_X64_ALL_MASKS").is_some();
    let precise_lds_sopk =
        split_wave64 && crate::gpu::recomp::emit::x64_lds_mask_demand_wanted();
    let masks = if split_wave64 && !all_masks {
        super::mask_exchange::plan_with(&cfg, precise_lds_sopk, true)
    } else {
        Default::default()
    };
    let whole_live = if split_wave64 && !all_masks {
        let mut wl = crate::gpu::recomp::x64_masks::by_pc(&cfg.insts, false);
        wl.extend(masks.demand);
        wl
    } else {
        Default::default()
    };
    let track_global_order = split_wave64
        && crate::gpu::recomp::emit::x64_global_waitcnt_order_wanted()
        && super::lanes::has_global_store_and_load(&cfg.insts);
    let spin = super::lanes::SpinExchangeCtx {
        uses_spin: split_wave64 && ms.threads > 32,
        track_global_order,
        whole_live: &whole_live,
        batch_end: &masks.batch_end,
    };
    let elide_s_barrier = !super::lanes::has_any_mem_store_or_atomic(&cfg.insts);
    let sync_uniform = super::lanes::cfg_direct_mesh_sync_uniform(
        &cfg,
        ms.threads,
        exec_wave64,
        split_wave64,
        elide_s_barrier,
        &waterfall_seeds,
        &spin,
    );
    let dm_linear_plan = if sync_uniform {
        None
    } else {
        let Some(lin) = super::lanes::plan_direct_mesh_linearize(
            &cfg,
            ms.threads,
            exec_wave64,
            split_wave64,
            elide_s_barrier,
            &waterfall_seeds,
            &spin,
        ) else {
            return Err(DirectMeshRejectReason::NonUniformSync);
        };
        Some(lin)
    };

    let split_bar_bytes = split_and_barrier_tgsm_bytes(
        &cfg.insts,
        ms,
        split_wave64,
        if split_wave64 { masks.words.max(1) } else { 1 },
    );
    let loop_any_bytes = if dm_linear_plan
        .as_deref()
        .is_some_and(super::lanes::dm_linear_needs_loop_any)
    {
        8
    } else {
        0
    };
    let tgsm_bytes = DIRECT_MESH_COUNTS_BYTES + split_bar_bytes + loop_any_bytes;
    check_tgsm_budget(tgsm_bytes)?;

    Ok(DirectMeshEligibility {
        exec_wave64,
        split_wave64,
        guest_wave64,
        has_real_s_barrier,
        tgsm_bytes: tgsm_bytes as u32,
    })
}

/// Initialize registers (`s3[27:24]`, `v5`, `SCC=0`, `EXEC`), `GraphicsIo` mesh outputs, and
/// pre-clear the 2-dword groupshared count header `ucl_dm_stage` (`nv`, `np`).
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_init(
    lw: &mut Lw,
    ms: &MsInterface,
    ps_inputs: Option<&[SigElement]>,
    guest_wave64: bool,
    cfg: &super::cfg::Cfg,
    tid: Value,
    io_buf: RawUav,
    pos_clip_base: Option<u64>,
    extra_tgsm_bytes: usize,
) -> LResult<()> {
    let (clean_ps_inputs, compact_link) = match ps_inputs {
        Some(ins) => {
            let (clean, link) = extract_compact_link(ins);
            (Some(clean), link)
        }
        None => (None, None),
    };
    let plan = match compact_link.as_deref() {
        Some(link) => DmPlanSpec::compute_compact(ms, link, &cfg.insts, pos_clip_base),
        None => DmPlanSpec::compute(ms, clean_ps_inputs, &cfg.insts, pos_clip_base),
    };
    if plan.outputs.iter().any(|o| o.ct == GCt::F16) {
        lw.s.require(super::shader::Feature::NativeLowPrecision);
    }
    if plan.vert_dwords > VAR_DM_VERT_MAX {
        return Err(format!(
            "direct mesh staged component count {} exceeds limit ({VAR_DM_VERT_MAX})",
            plan.vert_dwords
        ));
    }
    let existing_tgsm_bytes = lw.s.m.global_bytes_layout(3, false) as usize;
    if existing_tgsm_bytes + DIRECT_MESH_COUNTS_BYTES + extra_tgsm_bytes > DIRECT_MESH_MAX_TGSM_BYTES {
        return Err(format!(
            "direct mesh groupshared budget exceeded ({} > {DIRECT_MESH_MAX_TGSM_BYTES})",
            existing_tgsm_bytes + DIRECT_MESH_COUNTS_BYTES + extra_tgsm_bytes
        ));
    }

    let eff_max_vertices = static_gs_alloc_max_vertices(cfg, ms, &lw.waterfall_seeds);
    let mut ms_eff = ms.clone();
    ms_eff.max_vertices = eff_max_vertices;

    let guest_shift = if guest_wave64 { 6 } else { 5 };
    let guest_wave = lw.lshrc(tid, guest_shift);
    let slot = tid;
    if guest_wave64 && !lw.wave64 {
        lw.add_tid_lane = Some(lw.andc(tid, 63));
    }

    let vok = lw.cmpc(Pred::ULt, slot, ms_eff.max_vertices);
    let pok = lw.cmpc(Pred::ULt, slot, ms_eff.max_primitives);
    let zero = lw.c(0);
    let mut sgpr = HashMap::new();
    let o3 = lw.init.io_offset_in_entry(&mut lw.s, ((IO_DIRECT_MS_USER_BASE + 3) * 4) as u32);
    let s3 = lw.s.raw_load(io_buf, o3, 1)[0];
    let s3 = lw.andc(s3, 0xF0FF_FFFF);
    let w24 = lw.shlc(guest_wave, 24);
    let s3 = lw.or(s3, w24);
    sgpr.insert(3, s3);
    sgpr.insert(VAR_SCC, zero);
    let (lo, hi) = super::kernel::entry_exec(lw, ms.threads, tid);
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);

    // Linearize 3D SV_GroupID when optional grid strides (`IO_DIRECT_MS_DIM_X/XY`) are
    // supplied (`0` on flattened `(groups, 1, 1)` dispatches so `gid = gx`).
    let gx = lw.s.group_id(0);
    let gy = lw.s.group_id(1);
    let gz = lw.s.group_id(2);
    let ox = lw.init.io_offset_in_entry(&mut lw.s, (crate::gpu::recomp::IO_DIRECT_MS_DIM_X * 4) as u32);
    let oxy = lw.init.io_offset_in_entry(&mut lw.s, (crate::gpu::recomp::IO_DIRECT_MS_DIM_XY * 4) as u32);
    let dim_x = lw.s.raw_load(io_buf, ox, 1)[0];
    let dim_xy = lw.s.raw_load(io_buf, oxy, 1)[0];
    let gy_off = lw.mul(gy, dim_x);
    let gz_off = lw.mul(gz, dim_xy);
    let g01 = lw.add(gx, gy_off);
    let gid = lw.add(g01, gz_off);
    let kt = lw.c(ms.threads);
    let g = lw.mul(gid, kt);
    let v5 = lw.add(g, slot);
    let mut vgpr = HashMap::new();
    vgpr.insert(5, v5);
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });

    let slots = ranked(&ms.outputs, true);
    let mut gfx_io = GraphicsIo::new(super::container::Stage::Mesh);
    let mut out_elements = Vec::with_capacity(plan.outputs.len());
    for (elem_idx, spec) in plan.outputs.iter().enumerate() {
        let mut gsig = GSig::new(&spec.name, spec.index, spec.kind, spec.ct, spec.cols);
        if let Some(ip) = spec.interp {
            gsig = gsig.interp(ip);
        }
        let sig = gfx_io.output(gsig);
        let mut stage_comps = [DmOutCompStage::Single(None); 4];
        if let Some(comps) = &spec.compact_comps {
            for (c, comp) in comps.iter().enumerate() {
                stage_comps[c] = match *comp {
                    DmCompactOutComp::Single { reg, chan, conv } => {
                        DmOutCompStage::Single(
                            plan.channel_to_dword.get(&DmChannelKey::Param(reg, chan, conv)).copied(),
                        )
                    }
                    DmCompactOutComp::PackedF16Pair { lo, hi } => {
                        let lo_dw = plan
                            .channel_to_dword
                            .get(&DmChannelKey::Param(lo.0, lo.1, lo.2))
                            .copied();
                        let hi_dw = hi.and_then(|h| {
                            plan.channel_to_dword
                                .get(&DmChannelKey::Param(h.0, h.1, h.2))
                                .copied()
                        });
                        DmOutCompStage::PackedF16Pair(lo_dw, hi_dw)
                    }
                };
            }
        } else {
            for c in 0..spec.cols as usize {
                let key = if elem_idx == 0 {
                    Some(DmChannelKey::Pos0(c as u8))
                } else {
                    spec.ms_slot.and_then(|j| {
                        let e = slots[j];
                        if c >= output_comp_count(e) {
                            return None;
                        }
                        let chan = output_comp_start(e) + c;
                        (chan < 4).then(|| {
                            DmChannelKey::Param(e.register, chan as u8, param_conv_kind(e, &plan.raw32_compr_regs))
                        })
                    })
                };
                if let Some(d) = key.and_then(|k| plan.channel_to_dword.get(&k).copied()) {
                    stage_comps[c] = DmOutCompStage::Single(Some(d));
                }
            }
        }
        out_elements.push(DirectMeshOut {
            sig,
            cols: spec.cols,
            ct: spec.ct,
            stage_comps,
        });
    }

    let i32_ty = lw.s.m.i32();
    let tgsm = lw.s.groupshared("ucl_dm_stage", i32_ty, 2);
    let is_first = lw.cmpc(Pred::Eq, slot, 0);
    lw.guarded(is_first, &mut |lw| {
        let z = lw.c(0);
        let i0 = lw.c(0);
        let i1 = lw.c(1);
        lw.s.gs_store(tgsm, i0, z);
        lw.s.gs_store(tgsm, i1, z);
        Ok(())
    })?;

    lw.direct_mesh = Some(DirectMeshCtx {
        io: gfx_io,
        ms: ms_eff,
        slot,
        vok,
        pok,
        tgsm,
        vert_dwords: plan.vert_dwords,
        pos_clip_base,
        out_elements,
        channel_to_dword: plan.channel_to_dword,
        raw32_compr_regs: plan.raw32_compr_regs,
    });
    Ok(())
}

fn while_idx_lt<F>(lw: &mut Lw, start: Value, limit: Value, step: u32, mut body: F) -> LResult<()>
where
    F: FnMut(&mut Lw, Value) -> LResult<()>,
{
    let ivar = lw.tmp_var();
    lw.wr(ivar, start);
    let head = lw.block(None);
    let lp = lw.block(Some(1));
    let out = lw.block(Some(1));
    lw.br(head);
    lw.s.m.set_block(head);
    let idx = lw.rd(ivar);
    let more = lw.cmp(Pred::ULt, idx, limit);
    lw.cond_br(more, lp, out);
    lw.s.m.set_block(lp);
    body(lw, idx)?;
    let next = lw.addc(idx, step);
    lw.wr(ivar, next);
    lw.br(head);
    lw.seal(head);
    lw.s.m.set_block(out);
    Ok(())
}

impl Lw {
    /// Stage NGG `s_sendmsg(9)` (`GS_ALLOC_REQ`: `M0 = (np << 12) | nv`) into `ucl_dm_stage[0..2]`.
    pub fn direct_mesh_sendmsg(&mut self, d: &Decoded) -> LResult<()> {
        let msg = Self::fv(d, "SIMM16") & 0xF;
        if msg != 9 {
            return Ok(());
        }
        let m0 = self.sreg(124);
        let (slot, tgsm) = {
            let dm = self.direct_mesh.as_ref().expect("direct_mesh");
            (dm.slot, dm.tgsm)
        };
        let first = self.cmpc(Pred::Eq, slot, 0);
        let cond = match self.block_guard {
            Some(g) => self.land(g, first),
            None => first,
        };
        let prev_guard = self.block_guard.take();
        let res = self.guarded(cond, &mut |lw| {
            let nv = lw.andc(m0, 0x3FF);
            let np_shift = lw.lshrc(m0, 12);
            let np = lw.andc(np_shift, 0x7FF);
            let i0 = lw.c(0);
            let i1 = lw.c(1);
            lw.s.gs_store(tgsm, i0, nv);
            lw.s.gs_store(tgsm, i1, np);
            Ok(())
        });
        self.block_guard = prev_guard;
        res
    }

    /// Stage NGG `EXP` (`pos*`, `param*`, `prim`) into the calling thread's per-thread SSA slots.
    pub fn direct_mesh_export(
        &mut self,
        d: &Decoded,
        en: u64,
        tgt: u64,
        compr: bool,
        srcs: &[Value],
    ) -> LResult<()> {
        let comp = |lw: &mut Lw, c: usize| -> Value {
            if compr {
                let r = srcs[c / 2];
                if c % 2 == 0 {
                    lw.andc(r, 0xFFFF)
                } else {
                    lw.lshrc(r, 16)
                }
            } else {
                srcs[c]
            }
        };
        let enabled = |c: usize| if compr { (en >> (c / 2 * 2)) & 3 != 0 } else { (en >> c) & 1 == 1 };
        let (vok, pok, outputs, pos_clip_base, param_table, ch_map, raw32_compr_regs) = {
            let dm = self.direct_mesh.as_ref().expect("direct_mesh");
            (
                dm.vok,
                dm.pok,
                dm.ms.outputs.clone(),
                dm.pos_clip_base,
                dm.ms.params.clone(),
                dm.channel_to_dword.clone(),
                dm.raw32_compr_regs.clone(),
            )
        };
        if tgt == 9 {
            return Ok(());
        }

        // `(ssa var, value)` pairs for this export instruction (deduplicated per channel var).
        let mut st: Vec<(u32, Value)> = Vec::new();
        let mut push_st = |var: u32, v: Value| {
            if let Some(slot) = st.iter_mut().find(|(existing, _)| *existing == var) {
                slot.1 = v;
            } else {
                st.push((var, v));
            }
        };
        match tgt {
            12 => {
                for c in 0..4 {
                    if enabled(c) {
                        if let Some(&dw) = ch_map.get(&DmChannelKey::Pos0(c as u8)) {
                            let v = comp(self, c);
                            push_st(VAR_DM_VERT + dw, v);
                        }
                    }
                }
            }
            13..=15 => {
                let params = ranked(&outputs, true);
                for (j, _comp_idx, chan) in pos_clip_exports(&outputs, pos_clip_base, tgt) {
                    if enabled(chan) {
                        let e = params[j];
                        let key = DmChannelKey::Param(
                            e.register,
                            chan as u8,
                            param_conv_kind(e, &raw32_compr_regs),
                        );
                        if let Some(&dw) = ch_map.get(&key) {
                            let v = comp(self, chan);
                            push_st(VAR_DM_VERT + dw, v);
                        }
                    }
                }
            }
            32..=63 => {
                let k = (tgt - 32) as usize;
                let params = ranked(&outputs, true);
                if let Some(param) = output_param(&outputs, param_table.as_deref(), k) {
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in std::iter::once((param.register, 0usize))
                                .chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in elements_at(&outputs, true, reg) {
                                    let e = params[j];
                                    let start = output_comp_start(e);
                                    let n = output_comp_count(e);
                                    let conv = param_conv_kind(e, &raw32_compr_regs);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan >= 4 || (en >> (dword_base + chan / 2)) & 1 == 0 {
                                            continue;
                                        }
                                        let key = DmChannelKey::Param(e.register, chan as u8, conv);
                                        let key_f16 = DmChannelKey::Param(e.register, chan as u8, DmConvKind::ToF16Bits);
                                        let dw_main = ch_map.get(&key).copied();
                                        let dw_f16 = ch_map.get(&key_f16).copied();
                                        if dw_main.is_some() || dw_f16.is_some() {
                                            let r = srcs[dword_base + chan / 2];
                                            let raw16 = if chan % 2 == 0 {
                                                self.andc(r, 0xFFFF)
                                            } else {
                                                self.lshrc(r, 16)
                                            };
                                            if let Some(dw) = dw_main {
                                                let f = self.s.f16_to_f32(raw16);
                                                let v = self.bits(f);
                                                push_st(VAR_DM_VERT + dw, v);
                                            }
                                            if let Some(dw) = dw_f16 {
                                                push_st(VAR_DM_VERT + dw, raw16);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ParamPacking::UnpackedF16 => {
                            for j in elements_at(&outputs, true, param.register) {
                                let e = params[j];
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                let conv = param_conv_kind(e, &raw32_compr_regs);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let key = DmChannelKey::Param(e.register, chan as u8, conv);
                                        let key_f16 = DmChannelKey::Param(e.register, chan as u8, DmConvKind::ToF16Bits);
                                        let dw_main = ch_map.get(&key).copied();
                                        let dw_f16 = ch_map.get(&key_f16).copied();
                                        if dw_main.is_some() || dw_f16.is_some() {
                                            let raw = comp(self, chan);
                                            let raw16 = self.andc(raw, 0xFFFF);
                                            if let Some(dw) = dw_main {
                                                let f = self.s.f16_to_f32(raw16);
                                                let v = self.bits(f);
                                                push_st(VAR_DM_VERT + dw, v);
                                            }
                                            if let Some(dw) = dw_f16 {
                                                push_st(VAR_DM_VERT + dw, raw16);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        ParamPacking::Raw32 => {
                            for j in elements_at(&outputs, true, param.register) {
                                let e = params[j];
                                let start = output_comp_start(e);
                                let n = output_comp_count(e);
                                let conv = param_conv_kind(e, &raw32_compr_regs);
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        let key = DmChannelKey::Param(e.register, chan as u8, conv);
                                        let key_f16 = DmChannelKey::Param(e.register, chan as u8, DmConvKind::ToF16Bits);
                                        let dw_main = ch_map.get(&key).copied();
                                        let dw_f16 = ch_map.get(&key_f16).copied();
                                        if dw_main.is_some() || dw_f16.is_some() {
                                            let raw = comp(self, chan);
                                            if let Some(dw) = dw_main {
                                                let v = match (e.component_type, compr) {
                                                    (3 | 6, true) => {
                                                        let f = self.s.f16_to_f32(raw);
                                                        self.bits(f)
                                                    }
                                                    (2 | 5, true) => self.sx16(raw),
                                                    _ => raw,
                                                };
                                                push_st(VAR_DM_VERT + dw, v);
                                            }
                                            if let Some(dw) = dw_f16 {
                                                let h16 = match (e.component_type, compr) {
                                                    (3 | 6, true) => self.andc(raw, 0xFFFF),
                                                    (3 | 6, false) => {
                                                        let f = self.f(raw);
                                                        self.f32_to_f16_rne(f)
                                                    }
                                                    (1 | 4, _) => {
                                                        let f32_ty = self.s.m.f32();
                                                        let f = self.s.m.cast(CastOp::UIToFP, raw, f32_ty);
                                                        self.f32_to_f16_rne(f)
                                                    }
                                                    (2 | 5, true) => {
                                                        let sx = self.sx16(raw);
                                                        let f32_ty = self.s.m.f32();
                                                        let f = self.s.m.cast(CastOp::SIToFP, sx, f32_ty);
                                                        self.f32_to_f16_rne(f)
                                                    }
                                                    (2 | 5, false) => {
                                                        let f32_ty = self.s.m.f32();
                                                        let f = self.s.m.cast(CastOp::SIToFP, raw, f32_ty);
                                                        self.f32_to_f16_rne(f)
                                                    }
                                                    _ => self.andc(raw, 0xFFFF),
                                                };
                                                push_st(VAR_DM_VERT + dw, h16);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            20 => {
                push_st(VAR_DM_PRIM, srcs[0]);
            }
            _ => return err(d, "export target"),
        }

        if st.is_empty() {
            return Ok(());
        }
        let act = self.act();
        let act = self.land(act, if tgt == 20 { pok } else { vok });
        for &(var, v) in &st {
            let prev = self.rd(var);
            let next = self.sel(act, v, prev);
            self.wr(var, next);
        }
        Ok(())
    }

    /// Reconverged epilogue at `tail`: syncs `ucl_dm_stage[0..2]` (`nv`, `np`), emits clamped/coupled
    /// `SetMeshOutputCounts(nv, np)`, stores each thread's SSA-staged vertex attributes, and emits indices.
    pub fn direct_mesh_epilogue(&mut self) -> LResult<()> {
        let (slot, tgsm, vert_dwords, ms, out_specs) = {
            let dm = self.direct_mesh.as_ref().expect("direct_mesh");
            let specs: Vec<(Sig, u8, GCt, [DmOutCompStage; 4])> = dm
                .out_elements
                .iter()
                .map(|o| (o.sig, o.cols, o.ct, o.stage_comps))
                .collect();
            (dm.slot, dm.tgsm, dm.vert_dwords, dm.ms.clone(), specs)
        };
        let staged_verts: Vec<Value> = (0..vert_dwords).map(|d| self.rd(VAR_DM_VERT + d)).collect();
        let staged_prim = self.rd(VAR_DM_PRIM);

        self.s.barrier(barrier::GROUP_SYNC);
        let i0 = self.c(0);
        let i1 = self.c(1);
        let raw_nv = self.s.gs_load(tgsm, i0);
        let raw_np = self.s.gs_load(tgsm, i1);
        let mv = self.c(ms.max_vertices);
        let mp = self.c(ms.max_primitives);
        let mut nv = self.umin(raw_nv, mv);
        let mut np = self.umin(raw_np, mp);
        let nz_v = self.cmpc(Pred::Ne, nv, 0);
        let nz_p = self.cmpc(Pred::Ne, np, 0);
        let both = self.land(nz_v, nz_p);
        let z = self.c(0);
        nv = self.sel(both, nv, z);
        np = self.sel(both, np, z);

        {
            let dm = self.direct_mesh.as_mut().expect("direct_mesh");
            dm.io.set_mesh_output_counts(&mut self.s, nv, np);
        }

        let threads = ms.threads.max(1);
        let ok_v = self.cmp(Pred::ULt, slot, nv);
        self.guarded(ok_v, &mut |lw| {
            for &(sig, cols, ct, stage_comps) in &out_specs {
                for c in 0..cols {
                    let val = match stage_comps[c as usize] {
                        DmOutCompStage::Single(dw) => {
                            let raw = match dw {
                                Some(d) => staged_verts[d as usize],
                                None => lw.c(0),
                            };
                            match ct {
                                GCt::F32 => lw.f(raw),
                                GCt::F16 => {
                                    let f = lw.f(raw);
                                    let f16_ty = lw.s.m.f16();
                                    lw.s.m.cast(CastOp::FPTrunc, f, f16_ty)
                                }
                                _ => raw,
                            }
                        }
                        DmOutCompStage::PackedF16Pair(lo_dw, hi_dw) => {
                            let lo = match lo_dw {
                                Some(d) => lw.andc(staged_verts[d as usize], 0xFFFF),
                                None => lw.c(0),
                            };
                            match hi_dw {
                                Some(d) => {
                                    let hi = lw.andc(staged_verts[d as usize], 0xFFFF);
                                    let hi_sh = lw.shlc(hi, 16);
                                    lw.or(lo, hi_sh)
                                }
                                None => lo,
                            }
                        }
                    };
                    let dm = lw.direct_mesh.as_mut().expect("direct_mesh");
                    dm.io.store_vertex_output(&mut lw.s, sig, 0, c, val, slot);
                }
            }
            Ok(())
        })?;
        // Any vertex slot >= `ms.threads` can never be written by an NGG lane (`slot < threads`),
        // so overflow passes (when `max_vertices > threads`) emit zeroed attributes directly.
        if ms.max_vertices > threads {
            let start = self.addc(slot, threads);
            while_idx_lt(self, start, nv, threads, |lw, vidx| {
                for &(sig, cols, ct, _) in &out_specs {
                    let val = match ct {
                        GCt::F32 => {
                            let z = lw.c(0);
                            lw.f(z)
                        }
                        GCt::F16 => {
                            let f16_ty = lw.s.m.f16();
                            lw.s.m.const_float(f16_ty, 0)
                        }
                        _ => lw.c(0),
                    };
                    for c in 0..cols {
                        let dm = lw.direct_mesh.as_mut().expect("direct_mesh");
                        dm.io.store_vertex_output(&mut lw.s, sig, 0, c, val, vidx);
                    }
                }
                Ok(())
            })?;
        }

        let ok_p = self.cmp(Pred::ULt, slot, np);
        self.guarded(ok_p, &mut |lw| {
            let p = staged_prim;
            let x0 = lw.andc(p, 0x1FF);
            let s1 = lw.lshrc(p, 10);
            let x1 = lw.andc(s1, 0x1FF);
            let s2 = lw.lshrc(p, 20);
            let x2 = lw.andc(s2, 0x1FF);
            let null_bit = lw.lshrc(p, 31);
            let is_null = lw.cmpc(Pred::Ne, null_bit, 0);
            let bad0 = lw.cmp(Pred::UGe, x0, nv);
            let bad1 = lw.cmp(Pred::UGe, x1, nv);
            let bad2 = lw.cmp(Pred::UGe, x2, nv);
            let b01 = lw.lor(is_null, bad0);
            let b12 = lw.lor(bad1, bad2);
            let bad = lw.lor(b01, b12);
            let z = lw.c(0);
            let i0 = lw.sel(bad, z, x0);
            let i1 = lw.sel(bad, z, x1);
            let i2 = lw.sel(bad, z, x2);
            let dm = lw.direct_mesh.as_mut().expect("direct_mesh");
            dm.io.emit_indices(&mut lw.s, slot, &[i0, i1, i2]);
            Ok(())
        })?;
        // Any primitive slot >= `ms.threads` was never exported (implicit `NULL_PRIM`), so cull.
        if ms.max_primitives > threads {
            let start = self.addc(slot, threads);
            while_idx_lt(self, start, np, threads, |lw, pidx| {
                let z = lw.c(0);
                let dm = lw.direct_mesh.as_mut().expect("direct_mesh");
                dm.io.emit_indices(&mut lw.s, pidx, &[z, z, z]);
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![cfg(feature = "t-dxil")]
    use super::*;
    use crate::gpu::dxil::{kernel::{translate_direct_mesh_rodata, KernelOptions}, validate};
    use crate::gpu::rdna2::encode;

    fn prog(ops: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
        let mut c = Vec::new();
        for &(n, e, f, lit) in ops {
            c.extend(encode(n, e, f, lit).unwrap_or_else(|err| panic!("{n}: {err}")));
        }
        c.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        c
    }

    fn sig(name: &str, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            system_value: sv,
            component_type: ct,
            register: reg,
            mask,
            rw_mask: mask,
            stream: 0,
        }
    }

    fn minimal_ngg_code(threads_exp_s3_user: bool) -> Vec<u8> {
        const V: u64 = 256;
        let mut ops: Vec<(&str, &str, &[(&str, u64)], Option<u32>)> = vec![
            // M0 = (1 prim << 12) | 3 verts
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            // v1 = tid = v5 & 0x7F
            ("V_AND_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 5)], Some(0x7F)),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 1)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 3), ("VSRC3", 4)], None),
        ];
        if threads_exp_s3_user {
            ops.push(("V_MOV_B32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 16)], None));
            ops.push(("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 6), ("VSRC2", 6), ("VSRC3", 6)], None));
        }
        ops.push(("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 255)], Some((1 << 10) | (2 << 20))));
        ops.push(("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 7), ("DONE", 1)], None));
        prog(&ops)
    }

    #[test]
    fn eligibility_gate_enforces_wave_safety_split_lds_and_tgsm_budget() {
        let ms = MsInterface {
            outputs: vec![sig("SV_Position", 1, 3, 0, 0xF), sig("TEXCOORD", 0, 3, 1, 0xF)],
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            params: None,
        };
        let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };
        let rdna_mixed = DirectMeshCaps { wave32_only: false, graphics_wave32: true };
        let ok_code = minimal_ngg_code(true);

        // Wave32-native qualifies cleanly on RTX 3060.
        let e_w32 = assess_direct_mesh_eligibility(&ok_code, &ms, None, false, rtx3060)
            .expect("wave32 NGG should qualify on wave32_only");
        assert!(!e_w32.exec_wave64);

        // Hazard-free wave64 NGG with threads <= 128 qualifies on RTX 3060 and executes as wave32.
        let e_w64 = assess_direct_mesh_eligibility(&ok_code, &ms, None, true, rtx3060)
            .expect("hazard-free wave64 NGG should qualify on wave32_only");
        assert!(!e_w64.exec_wave64);

        // Ambiguous adapter (WaveMin=32, WaveMax>=64) fails closed for guest wave64.
        assert_eq!(
            assess_direct_mesh_eligibility(&ok_code, &ms, None, true, rdna_mixed),
            Err(DirectMeshRejectReason::WaveSizeAmbiguous)
        );

        // Cross-half hazards now qualify via wave64-split (`Partner::Spin`) on `wave32_only`
        // adapters (`exec_wave64 = true, split_wave64 = true`), while still failing closed with
        // `WaveSizeAmbiguous` on variable-wave adapters.
        for split_op in [
            ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 256)][..]),
            ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)]),
            ("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 8)]),
            ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)]),
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 256), ("SRC1", 160)]),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 0), ("DATA0", 1)]),
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 126)]),
            ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 126)]),
            ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 129)]),
            ("S_CMOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 129)]),
            ("S_CSELECT_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 129), ("SSRC1", 128)]),
            ("S_AND_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 106)]),
            ("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 106)]),
            ("S_NOT_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 129)]),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 127), ("SSRC0", 128)]),
            ("S_MOVK_I32", "ENC_SOPK", &[("SDST", 126), ("SIMM16", 1)]),
            ("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 5)]),
        ] {
            let mut split_code = ok_code[..ok_code.len() - 4].to_vec();
            split_code.extend(encode(split_op.0, split_op.1, split_op.2, None).unwrap());
            split_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let elig = assess_direct_mesh_eligibility(&split_code, &ms, None, true, rtx3060)
                .unwrap_or_else(|r| panic!("{} must qualify via wave64-split on wave32_only, got {r:?}", split_op.0));
            assert!(
                elig.exec_wave64 && elig.split_wave64,
                "{} must enable exec_wave64+split_wave64: {elig:?}",
                split_op.0
            );
            assert_eq!(
                assess_direct_mesh_eligibility(&split_code, &ms, None, true, rdna_mixed),
                Err(DirectMeshRejectReason::WaveSizeAmbiguous),
                "{} must still reject on variable-wave adapters",
                split_op.0
            );
        }

        // Unsupported cross-lane DS_PERMUTE_B32 still fails closed cleanly.
        let mut perm = ok_code[..ok_code.len() - 4].to_vec();
        perm.extend(encode("DS_PERMUTE_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 0), ("DATA0", 1)], None).unwrap());
        perm.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        assert!(
            assess_direct_mesh_eligibility(&perm, &ms, None, true, rtx3060).is_err(),
            "unsupported DS_PERMUTE_B32 must fail closed"
        );

        // Whole-vertex output cap (80 verts x 22 rows -> DXC accounts 96 verts = 33,792 B > 32 KiB)
        // must fail closed when `M0` is dynamic (unbounded), while qualifying when `S_SENDMSG(9)`
        // proves a tight static vertex bound (`ok_code` allocates `nv = 3 <= 64`, or `S_BCNT1_I32_B64` <= 64).
        let dyn_m0_code: Vec<u8> = [
            encode("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 0)], None).unwrap(),
            encode("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None).unwrap(),
            encode("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 3), ("VSRC3", 4), ("DONE", 1)], None).unwrap(),
            encode("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 5), ("DONE", 1)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        let compact_only_ms = MsInterface {
            outputs: std::iter::once(sig("SV_Position", 1, 3, 0, 0xF))
                .chain((0..21).map(|i| SigElement { index: i, ..sig("TEXCOORD", 0, 3, 1 + i, 0xF) }))
                .collect(),
            threads: 128,
            max_vertices: 80,
            max_primitives: 1,
            params: None,
        };
        assert_eq!(
            assess_direct_mesh_eligibility(&dyn_m0_code, &compact_only_ms, None, false, rtx3060),
            Err(DirectMeshRejectReason::PassthroughSplit),
            "dynamic M0 exceeding 32 KiB cap must fail closed"
        );
        assess_direct_mesh_eligibility(&ok_code, &compact_only_ms, None, false, rtx3060)
            .expect("static M0 (nv=3 <= 64) must tighten max_vertices and qualify");
        let k_tight = translate_direct_mesh_rodata(
            &ok_code,
            KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
            &compact_only_ms,
            None,
            false,
            &[],
        )
        .expect("translate tightened static-M0 mesh");
        validate::validate(&k_tight.dxil).expect("validate tightened static-M0 mesh");

        // Real LDS rejects cleanly with LdsStage.
        let mut lds = ok_code[..ok_code.len() - 4].to_vec();
        lds.extend(encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)], None).unwrap());
        lds.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        assert_eq!(
            assess_direct_mesh_eligibility(&lds, &ms, None, false, rtx3060),
            Err(DirectMeshRejectReason::LdsStage)
        );

        // Passthrough split > 1 rejects cleanly with dynamic M0, while qualifying with `S_BCNT1_I32_B64`
        // (`nv <= 64 <= cap(17 rows) = 96`) and with tightly packed narrow `SV_ClipDistance`/`SV_CullDistance` rows.
        let split_ms = MsInterface {
            outputs: std::iter::once(sig("SV_Position", 1, 3, 0, 0xF))
                .chain((0..16).map(|i| SigElement { index: i, ..sig("TEXCOORD", 0, 3, 1 + i, 0xF) }))
                .collect(),
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: None,
        };
        assert_eq!(
            assess_direct_mesh_eligibility(&dyn_m0_code, &split_ms, None, false, rtx3060),
            Err(DirectMeshRejectReason::PassthroughSplit)
        );
        let bcnt64_code: Vec<u8> = [
            encode("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 0)], None).unwrap(),
            encode("S_LSHL_B32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 2), ("SSRC1", 140)], None).unwrap(), // << 12
            encode("S_OR_B32", "ENC_SOP2", &[("SDST", 124), ("SSRC0", 10), ("SSRC1", 11)], None).unwrap(),
            encode("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None).unwrap(),
            encode("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 3), ("VSRC3", 4), ("DONE", 1)], None).unwrap(),
            encode("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 5), ("DONE", 1)], None).unwrap(),
            encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
        ]
        .concat();
        assess_direct_mesh_eligibility(&bcnt64_code, &split_ms, None, false, rtx3060)
            .expect("S_BCNT1_I32_B64 static upper bound (<=64 <= 96) must qualify for 17-row mesh");
        let k_bcnt = translate_direct_mesh_rodata(
            &bcnt64_code,
            KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
            &split_ms,
            None,
            false,
            &[],
        )
        .expect("translate S_BCNT1_I32_B64 tightened mesh");
        validate::validate(&k_bcnt.dxil).expect("validate S_BCNT1_I32_B64 tightened mesh");

        // Packed rows: SV_Position + 14 float4 TEXCOORD + 4 scalar SV_ClipDistance/SV_CullDistance
        // = 19 unpacked elements (old cap 96 < 128), but only 16 packed float4 rows (cap 128 == 128!).
        let packed_clip_ms = MsInterface {
            outputs: std::iter::once(sig("SV_Position", 1, 3, 0, 0xF))
                .chain((0..14).map(|i| SigElement { index: i, ..sig("TEXCOORD", 0, 3, 1 + i, 0xF) }))
                .chain([
                    SigElement { index: 0, ..sig("SV_ClipDistance", 2, 3, 15, 0x1) },
                    SigElement { index: 1, ..sig("SV_ClipDistance", 2, 3, 16, 0x1) },
                    SigElement { index: 0, ..sig("SV_CullDistance", 3, 3, 17, 0x1) },
                    SigElement { index: 1, ..sig("SV_CullDistance", 3, 3, 18, 0x1) },
                ])
                .collect(),
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: None,
        };
        assess_direct_mesh_eligibility(&dyn_m0_code, &packed_clip_ms, None, false, rtx3060)
            .expect("16 packed float4 rows (19 unpacked elements) must fit 128 verts in 32 KiB");
        let k_packed = translate_direct_mesh_rodata(
            &dyn_m0_code,
            KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 },
            &packed_clip_ms,
            None,
            false,
            &[],
        )
        .expect("translate packed clip/cull mesh");
        validate::validate(&k_packed.dxil).expect("validate packed clip/cull mesh");

        // Wide outputs (256 verts x 7 rows -> split=1 at 128B/vert) now fit effortlessly under
        // 28 KiB TGSM via per-thread SSA staging (`ucl_dm_stage[2]` = 8 B), while `check_tgsm_budget`
        // enforces the hard 28,672 B fail-closed ceiling.
        let mut tgsm_code = minimal_ngg_code(false);
        tgsm_code.truncate(tgsm_code.len() - 4);
        for tgt in 32..39u64 {
            tgsm_code.extend(encode("EXP", "ENC_EXP", &[("TGT", tgt), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 3), ("VSRC3", 4)], None).unwrap());
        }
        tgsm_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let tgsm_ms = MsInterface {
            outputs: std::iter::once(sig("SV_Position", 1, 3, 0, 0xF))
                .chain((0..7).map(|i| SigElement { index: i, ..sig("TEXCOORD", 0, 3, 1 + i, 0xF) }))
                .collect(),
            threads: 128,
            max_vertices: 256,
            max_primitives: 128,
            params: None,
        };
        let wide_elig = assess_direct_mesh_eligibility(&tgsm_code, &tgsm_ms, None, false, rtx3060)
            .expect("wide vertex shader with SSA staging must fit 28 KiB TGSM");
        assert_eq!(wide_elig.tgsm_bytes, DIRECT_MESH_COUNTS_BYTES as u32);
        assert_eq!(check_tgsm_budget(DIRECT_MESH_MAX_TGSM_BYTES), Ok(()));
        assert_eq!(
            check_tgsm_budget(DIRECT_MESH_MAX_TGSM_BYTES + 4),
            Err(DirectMeshRejectReason::TgsmBudget)
        );
    }

    #[test]
    fn direct_mesh_translates_and_validates_ms_6_6_with_io_offset_barrier_and_strided_outputs() {
        // Test both wave32-native AND strided (max_vertices=80 > threads=64) with S_BARRIER + user SGPR 16!
        let code = {
            let base = minimal_ngg_code(true);
            let mut c = base[..base.len() - 4].to_vec();
            c.extend(encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap());
            c.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            c
        };
        let ms = MsInterface {
            outputs: vec![sig("SV_Position", 1, 3, 0, 0xF), sig("TEXCOORD", 0, 3, 1, 0xF)],
            threads: 64,
            max_vertices: 80,
            max_primitives: 64,
            params: None,
        };
        let o = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        for guest_w64 in [false, true] {
            let k = translate_direct_mesh_rodata(&code, o, &ms, None, guest_w64, &[])
                .unwrap_or_else(|e| panic!("guest_w64={guest_w64}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("validate guest_w64={guest_w64}: {e}"));
            let psv = crate::gpu::dxbc::psv(&k.dxil).expect("PSV0");
            assert_eq!(psv.kind, Some(13), "PSV0 must report Mesh shader stage");
            if crate::gpu::recomp::dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).expect("disasm");
                assert!(ir.contains("dx.op.setMeshOutputCounts"), "{ir}");
                assert!(ir.contains("dx.op.storeVertexOutput"), "{ir}");
                assert!(ir.contains("dx.op.emitIndices"), "{ir}");
                assert!(ir.contains("ucl_dm_stage"), "{ir}");
                assert!(!ir.contains("ucl_bar"), "DirectMesh S_BARRIER must never emit spin safe_bar:\n{ir}");
                assert!(ir.contains("dx.op.barrier(i32 80, i32 9)"), "must emit GROUP_SYNC at epilogue:\n{ir}");
                let s16_off = format!("i32 {}", (IO_DIRECT_MS_USER_BASE + 16) * 4);
                assert!(ir.contains(&s16_off), "MS SGPR 16 must read io[40+16]:\n{ir}");
                let dim_x_off = format!("i32 {}", crate::gpu::recomp::IO_DIRECT_MS_DIM_X * 4);
                let dim_xy_off = format!("i32 {}", crate::gpu::recomp::IO_DIRECT_MS_DIM_XY * 4);
                assert!(ir.contains(&dim_x_off) && ir.contains(&dim_xy_off), "must read 3D grid strides:\n{ir}");
                assert!(ir.contains("dx.op.groupId.i32(i32 94, i32 0)") && ir.contains("dx.op.groupId.i32(i32 94, i32 1)") && ir.contains("dx.op.groupId.i32(i32 94, i32 2)"), "must linearize 3D groupId:\n{ir}");
            }
        }
    }

    #[test]
    fn dm_plan_spec_packs_components_dedups_shared_registers_and_filters_ps_inputs() {
        const V: u64 = 256;
        // Register 1 is shared between UV0 (.xy, mask 0x3) and UV1 (.zw, mask 0xC);
        // Register 2 (NORMAL0) only writes .xyz (EN=0x7); Register 3 (COLOR0) is unused by PS.
        let ms = MsInterface {
            outputs: vec![
                sig("SV_Position", 1, 3, 0, 0xF),
                SigElement { index: 0, ..sig("TEXCOORD", 0, 3, 1, 0x3) },
                SigElement { index: 1, ..sig("TEXCOORD", 0, 3, 1, 0xC) },
                SigElement { index: 0, ..sig("NORMAL", 0, 3, 2, 0x7) },
                SigElement { index: 0, ..sig("COLOR", 0, 3, 3, 0xF) },
                SigElement { index: 0, ..sig("SV_ClipDistance", 2, 3, 4, 0x3) },
            ],
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: None,
        };
        let code = prog(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", V + 5)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            // param0 -> reg 1 (shared by TEXCOORD0 + TEXCOORD1)
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            // param1 -> reg 2 (NORMAL0, only .xyz enabled)
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0x7), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            // param2 -> reg 3 (COLOR0, exported but unconsumed when ps_inputs omits COLOR0)
            ("EXP", "ENC_EXP", &[("TGT", 34), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            // pos1 -> reg 4 (SV_ClipDistance0, .xy)
            ("EXP", "ENC_EXP", &[("TGT", 13), ("EN", 0x3), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 2), ("DONE", 1)], None),
        ]);
        let cfg = super::super::cfg::Cfg::build(&code).unwrap();
        let clip_base = crate::gpu::recomp::pos_clip_base(&code, &ms.outputs, None, &cfg.insts);
        // Without PS inputs: pos0(4) + shared reg1(4, NOT 8!) + reg2.xyz(3) + reg3(4) + clip.xy(2) = 17
        let plan_all = DmPlanSpec::compute(&ms, None, &cfg.insts, clip_base);
        assert_eq!(plan_all.vert_dwords, 17, "shared register must not duplicate storage");

        // With PS reading only TEXCOORD0 + TEXCOORD1 + NORMAL0 (not COLOR0): 4 + 4 + 3 + 2 = 13
        let ps_ins = vec![
            sig("SV_Position", 1, 3, 0, 0xF),
            SigElement { index: 0, ..sig("TEXCOORD", 0, 3, 1, 0x3) },
            SigElement { index: 1, ..sig("TEXCOORD", 0, 3, 1, 0xC) },
            SigElement { index: 0, ..sig("NORMAL", 0, 3, 2, 0x7) },
        ];
        let plan_ps = DmPlanSpec::compute(&ms, Some(&ps_ins), &cfg.insts, clip_base);
        assert_eq!(plan_ps.vert_dwords, 13, "unconsumed PS outputs must be omitted");
    }

    #[test]
    fn direct_mesh_wave64_split_translates_and_validates_ms_6_6_across_thread_counts() {
        const V: u64 = 256;
        // Full wave64-split mesh shader exercising V_MBCNT_LO/HI, V_READFIRSTLANE, V_READLANE,
        // S_AND_SAVEEXEC_B64, S_WQM_B64, DS_SWIZZLE_B32, DS_BPERMUTE_B32, S_BARRIER, S_SENDMSG(9), EXP.
        let code = prog(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 128)], None),
            ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", V)], None),
            ("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 0), ("SRC1", 134), ("SRC2", V)], None),
            ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 5)], None),
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V), ("SRC1", 165)], None), // lane 37
            ("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", V), ("VSRC1", 0)], None),
            ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 106)], None),
            ("S_WQM_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 126)], None),
            ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 6)], None),
            ("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 3), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 0x04)], None),
            ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 130), ("VSRC1", 0)], None),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 6), ("ADDR", 4), ("DATA0", 3)], None),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
            ("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 10), ("SRC0", V + 6)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 11), ("VSRC3", 12)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 5)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 14), ("VSRC1", 14), ("VSRC2", 14), ("VSRC3", 14)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 255)], Some((1 << 10) | (2 << 20))),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 15), ("DONE", 1)], None),
        ]);
        let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };
        for threads in [32u32, 64, 96, 128] {
            let ms = MsInterface {
                outputs: vec![sig("SV_Position", 1, 3, 0, 0xF), sig("TEXCOORD", 0, 3, 1, 0xF)],
                threads,
                max_vertices: 128,
                max_primitives: 128,
                params: None,
            };
            let elig = assess_direct_mesh_eligibility(&code, &ms, None, true, rtx3060)
                .unwrap_or_else(|r| panic!("threads={threads} should qualify: {r:?}"));
            assert!(elig.exec_wave64 && elig.split_wave64, "threads={threads}: {elig:?}");
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = translate_direct_mesh_rodata(&code, o, &ms, None, true, &[])
                .unwrap_or_else(|e| panic!("translate threads={threads}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("validate threads={threads}: {e}"));
            let psv = crate::gpu::dxbc::psv(&k.dxil).expect("PSV0");
            assert_eq!(psv.kind, Some(13));
            assert_eq!(psv.numthreads, Some([threads, 1, 1]));
            assert!(
                psv.ms_groupshared as usize <= DIRECT_MESH_MAX_TGSM_BYTES,
                "threads={threads} PSV groupshared {} > limit",
                psv.ms_groupshared
            );
            assert!(
                psv.ms_groupshared <= elig.tgsm_bytes,
                "threads={threads} PSV groupshared {} exceeded assessed budget {}",
                psv.ms_groupshared,
                elig.tgsm_bytes
            );
            if crate::gpu::recomp::dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).expect("disasm");
                assert!(ir.contains("dx.op.setMeshOutputCounts"), "{ir}");
                assert!(ir.contains("dx.op.storeVertexOutput"), "{ir}");
                assert!(ir.contains("dx.op.emitIndices"), "{ir}");
                assert!(ir.contains("ucl_xw"), "threads={threads} must emit split wave counter:\n{ir}");
                if threads > 32 {
                    assert!(ir.contains("ucl_xs"), "threads={threads} must allocate Partner::Present exchange storage:\n{ir}");
                    assert!(!ir.contains("ucl_xc") && !ir.contains("ucl_bar"), "threads={threads} must use GROUP_SYNC (no spin counters/safe_bar):\n{ir}");
                } else {
                    assert!(!ir.contains("ucl_xs") && !ir.contains("ucl_xc"), "threads=32 must use Partner::Missing:\n{ir}");
                }
            }
        }
    }

    #[test]
    fn direct_mesh_linearize_handles_divergent_sync_elides_store_free_barriers_and_fails_closed() {
        const V: u64 = 256;
        let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };
        let ms128 = MsInterface {
            outputs: vec![sig("SV_Position", 1, 3, 0, 0xF), sig("TEXCOORD", 0, 3, 1, 0xF)],
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: None,
        };
        let enc = |ops: &[(&str, &str, &[(&str, u64)], Option<u32>)]| -> Vec<u8> {
            let mut v = Vec::new();
            for &(n, e, f, l) in ops {
                v.extend(encode(n, e, f, l).unwrap_or_else(|err| panic!("{n}: {err}")));
            }
            v
        };
        let tail_exp = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 10), ("VSRC2", 10), ("VSRC3", 10)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 10), ("VSRC2", 10), ("VSRC3", 10)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 10), ("DONE", 1)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ]);

        // (a) Divergent wave-ID branch skipping V_READLANE + asymmetric store-free S_BARRIER:
        // must qualify via Condensation-DAG linearization, elide store-free S_BARRIER, and validate.
        let body_sync = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
        ]);
        let mut div_sync = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
            ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (body_sync.len() / 4) as u64)], None),
        ]);
        div_sync.extend_from_slice(&body_sync);
        div_sync.extend_from_slice(&tail_exp);
        let el = assess_direct_mesh_eligibility(&div_sync, &ms128, None, true, rtx3060)
            .expect("acyclic divergent sync with store-free S_BARRIER must qualify");
        assert!(el.exec_wave64 && el.split_wave64);
        let k = translate_direct_mesh_rodata(
            &div_sync,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("linearized DirectMesh must translate");
        validate::validate(&k.dxil).expect("linearized DirectMesh must validate");

        // (b) Store-present + uniform S_BARRIER: must NOT elide S_BARRIER (emits barrier mode 13).
        let store_unif = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", 128)], None),
            ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 0), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 0), ("VSRC2", 0), ("VSRC3", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 0), ("DONE", 1)], None),
        ]);
        assess_direct_mesh_eligibility(&store_unif, &ms128, None, true, rtx3060)
            .expect("store-present uniform S_BARRIER must qualify");
        let ks = translate_direct_mesh_rodata(
            &store_unif,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("store-present uniform DirectMesh must translate");
        validate::validate(&ks.dxil).expect("store-present uniform DirectMesh must validate");
        if crate::gpu::recomp::dxc::create_instance().is_some() {
            let ir = validate::disassemble(&ks.dxil).expect("disasm");
            assert!(
                ir.contains("dx.op.barrier(i32 80, i32 13)"),
                "store-present S_BARRIER must preserve GROUP_SYNC | UAV_FENCE_THREAD_GROUP (13):\n{ir}"
            );
        }

        // (b2) Store-present + uniform S_BARRIER with NO cross-half op (`exec_wave64=false`,
        // `split_wave64=false`) on both guest32 and guest64 on `wave32_only`: must still emit
        // barrier mode 13 (`GROUP_SYNC | TGSM | UAV_FENCE_THREAD_GROUP`).
        let store_unif_w32 = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 145)], None),
            ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
            ("BUFFER_LOAD_DWORD", "ENC_MUBUF", &[("VDATA", 2), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("S_WAITCNT", "ENC_SOPP", &[("SIMM16", 0)], None),
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 0), ("DONE", 1)], None),
        ]);
        for guest_w64 in [false, true] {
            let el = assess_direct_mesh_eligibility(&store_unif_w32, &ms128, None, guest_w64, rtx3060)
                .expect("128t store-present uniform wave32 DirectMesh must qualify");
            assert!(!el.exec_wave64 && !el.split_wave64, "guest_w64={guest_w64} without cross-half ops must run wave32 unsplit");
            let kw = translate_direct_mesh_rodata(
                &store_unif_w32,
                KernelOptions { wave64: el.exec_wave64, split: el.split_wave64, mem_windows: 1, sampler_base: 0 },
                &ms128,
                None,
                guest_w64,
                &[],
            )
            .expect("wave32 store-present DirectMesh must translate");
            validate::validate(&kw.dxil).expect("wave32 store-present DirectMesh must validate");
            if crate::gpu::recomp::dxc::create_instance().is_some() {
                let ir = validate::disassemble(&kw.dxil).expect("disasm");
                assert!(
                    ir.contains("dx.op.barrier(i32 80, i32 13)"),
                    "guest_w64={guest_w64} exec_wave64=false store-present S_BARRIER must emit mode 13:\n{ir}"
                );
            }
        }

        // (c) Store-present + divergent S_BARRIER: must FAIL CLOSED (`NonUniformSync`) for both guest32 and guest64.
        let store_bar_arm = enc(&[
            ("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 0), ("VADDR", 0), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            ("S_BARRIER", "ENC_SOPP", &[], None),
        ]);
        let mut store_div = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
            ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (store_bar_arm.len() / 4) as u64)], None),
        ]);
        store_div.extend_from_slice(&store_bar_arm);
        store_div.extend_from_slice(&tail_exp);
        for guest_w64 in [false, true] {
            assert_eq!(
                assess_direct_mesh_eligibility(&store_div, &ms128, None, guest_w64, rtx3060),
                Err(DirectMeshRejectReason::NonUniformSync),
                "guest_w64={guest_w64} store-present divergent S_BARRIER must fail closed"
            );
        }

        // (d) Cross-half V_READLANE inside a single-entry divergent loop: qualifies via
        //     P5 Step 2 (`ucl_dm_loop_any[2]` lockstep coordination, +8 B TGSM) and validates!
        let loop_sync_body = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ]);
        let back_sync = (-((loop_sync_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut loop_sync = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ]);
        loop_sync.extend_from_slice(&loop_sync_body);
        loop_sync.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_sync)], None).unwrap());
        loop_sync.extend_from_slice(&tail_exp);
        let elig_d = assess_direct_mesh_eligibility(&loop_sync, &ms128, None, true, rtx3060)
            .expect("single-entry divergent sync loop must qualify via ucl_dm_loop_any");
        assert!(elig_d.split_wave64 && elig_d.tgsm_bytes >= (DIRECT_MESH_COUNTS_BYTES + 8) as u32);
        let kd = translate_direct_mesh_rodata(
            &loop_sync,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("divergent sync loop DirectMesh must translate");
        validate::validate(&kd.dxil).expect("divergent sync loop DirectMesh must validate");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis_d = validate::disassemble(&kd.dxil).expect("disasm divergent sync loop");
            assert!(
                dis_d.contains("@ucl_dm_loop_any = external addrspace(3) global [2 x i32]"),
                "divergent SyncLoop must allocate 8-byte double-buffered ucl_dm_loop_any[2]:\n{dis_d}"
            );
            assert!(!dis_d.contains("@ucl_bar"), "must use GROUP_SYNC, not safe_bar:\n{dis_d}");
        }

        // (d1) Step 1: Uniform sync-bearing natural loop wrapping a divergent interior sync diamond:
        //      qualifies with ZERO `ucl_dm_loop_any` (`uniform_lockstep = true`) and validates!
        let inner_arm = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
        ]);
        let inner_tail = enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
        ]);
        let mut uloop_body = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
            ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (inner_arm.len() / 4) as u64)], None),
        ]);
        uloop_body.extend_from_slice(&inner_arm);
        uloop_body.extend_from_slice(&inner_tail);
        let back_u = (-((uloop_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut uloop_sync = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 131)], None), // uniform count = 3
        ]);
        uloop_sync.extend_from_slice(&uloop_body);
        uloop_sync.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_u)], None).unwrap());
        uloop_sync.extend_from_slice(&tail_exp);
        assess_direct_mesh_eligibility(&uloop_sync, &ms128, None, true, rtx3060)
            .expect("uniform sync loop with interior divergent sync diamond must qualify");
        let ku = translate_direct_mesh_rodata(
            &uloop_sync,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("uniform sync loop DirectMesh must translate");
        validate::validate(&ku.dxil).expect("uniform sync loop DirectMesh must validate");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis_u = validate::disassemble(&ku.dxil).expect("disasm uniform sync loop");
            assert!(
                !dis_u.contains("@ucl_dm_loop_any"),
                "uniform SyncLoop (Step 1) must NOT allocate ucl_dm_loop_any:\n{dis_u}"
            );
        }

        // (d2) Nested sync-bearing loops MUST still fail closed (`NonUniformSync`).
        let inner_sync = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 1), ("SSRC1", 128)], None),
        ]);
        let back_in = (-((inner_sync.len() as i64 + 4) / 4)) as u16 as u64;
        let mut outer_body = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 130)], None),
        ]);
        outer_body.extend_from_slice(&inner_sync);
        outer_body.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_in)], None).unwrap());
        outer_body.extend_from_slice(&enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ]));
        let back_out = (-((outer_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut nested_sync = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ]);
        nested_sync.extend_from_slice(&outer_body);
        nested_sync.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_out)], None).unwrap());
        nested_sync.extend_from_slice(&tail_exp);
        assert_eq!(
            assess_direct_mesh_eligibility(&nested_sync, &ms128, None, true, rtx3060),
            Err(DirectMeshRejectReason::NonUniformSync),
            "nested sync-bearing loops must fail closed"
        );

        // (e) Sync-free scalar loop BEFORE a divergent sync block: must qualify & validate!
        let loop_free_body = enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
        ]);
        let back_free = (-((loop_free_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut loop_then_div = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 129)], None),
        ]);
        loop_then_div.extend_from_slice(&loop_free_body);
        loop_then_div.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_free)], None).unwrap());
        loop_then_div.extend_from_slice(&div_sync);
        assess_direct_mesh_eligibility(&loop_then_div, &ms128, None, true, rtx3060)
            .expect("sync-free loop followed by divergent sync block must qualify");
        let kl = translate_direct_mesh_rodata(
            &loop_then_div,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("loop+linearized DirectMesh must translate");
        validate::validate(&kl.dxil).expect("loop+linearized DirectMesh must validate");

        // (f) Hardware wave-range capability classification for DirectMesh.
        use crate::gpu::recomp::pso::direct_mesh_caps_from_wave_range;
        assert_eq!(direct_mesh_caps_from_wave_range(Some((32, 32))), DirectMeshCaps { wave32_only: true, graphics_wave32: true });
        assert_eq!(direct_mesh_caps_from_wave_range(Some((8, 32))), DirectMeshCaps { wave32_only: false, graphics_wave32: true });
        assert_eq!(direct_mesh_caps_from_wave_range(Some((32, 64))), DirectMeshCaps { wave32_only: false, graphics_wave32: true });
        assert_eq!(direct_mesh_caps_from_wave_range(Some((64, 64))), DirectMeshCaps { wave32_only: false, graphics_wave32: false });
        assert_eq!(direct_mesh_caps_from_wave_range(None), DirectMeshCaps { wave32_only: false, graphics_wave32: true });
    }

    /// `#2182` P1 CPU-only IR/plan regression tests:
    /// (a) A split 128t DAG with a wave-dependent sync-free loop BEFORE a uniform counted `SyncLoop`
    ///     MUST force Step-2 (`uniform_lockstep == false`) and emit `@ucl_dm_loop_any` barriers so an
    ///     asymmetric sync-free timeout cannot skip the downstream `SyncLoop`'s `GROUP_SYNC`.
    /// (b) A `SyncLoop` containing an inner sync-free `Loop` MUST also force Step-2 (`uniform_lockstep
    ///     == false`), emit `@ucl_dm_loop_any`, and account for the extra 8 bytes in the TGSM budget.
    #[test]
    fn direct_mesh_dag_forces_step2_lockstep_after_or_containing_sync_free_loop() {
        use super::super::kernel::{translate_direct_mesh_rodata, KernelOptions};
        use super::super::lanes::{dm_linear_needs_loop_any, plan_direct_mesh_linearize, DirectMeshDagItem, SpinExchangeCtx};
        use super::super::validate;
        use crate::gpu::rdna2::encode;

        let enc = |ins: &[(&str, &str, &[(&str, u64)], Option<u32>)]| -> Vec<u8> {
            ins.iter().flat_map(|&(n, e, f, l)| encode(n, e, f, l).unwrap()).collect()
        };
        const V: u64 = 256;
        let ms128 = MsInterface {
            outputs: vec![sig("SV_Position", 1, 3, 0, 0xF), sig("TEXCOORD", 0, 3, 1, 0xF)],
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: None,
        };
        let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };
        let tail_exp = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 10), ("VSRC2", 10), ("VSRC3", 10)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 10), ("VSRC2", 10), ("VSRC3", 10)], None),
            ("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 10), ("DONE", 1)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ]);
        let inner_arm = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
        ]);
        let inner_tail = enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
        ]);
        let mut uloop_body = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 0), ("SSRC1", 128)], None),
            ("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", (inner_arm.len() / 4) as u64)], None),
        ]);
        uloop_body.extend_from_slice(&inner_arm);
        uloop_body.extend_from_slice(&inner_tail);
        let back_u = (-((uloop_body.len() as i64 + 4) / 4)) as u16 as u64;

        // (a) Wave-dependent sync-free loop BEFORE uniform counted `SyncLoop`.
        let pre_loop_body = enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 6), ("SSRC1", 128)], None),
        ]);
        let back_pre = (-((pre_loop_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut pre_then_sync_loop = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
        ]);
        pre_then_sync_loop.extend_from_slice(&pre_loop_body);
        pre_then_sync_loop.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_pre)], None).unwrap());
        pre_then_sync_loop.extend_from_slice(&enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 131)], None), // uniform count = 3
        ]));
        pre_then_sync_loop.extend_from_slice(&uloop_body);
        pre_then_sync_loop.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_u)], None).unwrap());
        pre_then_sync_loop.extend_from_slice(&tail_exp);

        let cfg_a = super::super::cfg::Cfg::build(&pre_then_sync_loop).expect("cfg_a");
        let empty_wl = std::collections::BTreeMap::new();
        let empty_be = std::collections::BTreeMap::new();
        let spin_ctx = SpinExchangeCtx {
            uses_spin: true,
            track_global_order: false,
            whole_live: &empty_wl,
            batch_end: &empty_be,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();
        let plan_a = plan_direct_mesh_linearize(&cfg_a, 128, true, true, true, &empty_seeds, &spin_ctx)
            .expect("shape (a) must linearize");
        assert!(
            dm_linear_needs_loop_any(&plan_a),
            "shape (a): SyncLoop after sync-free Loop MUST force Step-2 (uniform_lockstep=false)"
        );
        assert!(
            plan_a.iter().any(|it| matches!(it, DirectMeshDagItem::SyncLoop { uniform_lockstep: false, .. })),
            "shape (a) plan must mark SyncLoop uniform_lockstep = false: {plan_a:?}"
        );
        let elig_a = assess_direct_mesh_eligibility(&pre_then_sync_loop, &ms128, None, true, rtx3060)
            .expect("shape (a) must qualify when TGSM fits");
        assert!(elig_a.tgsm_bytes >= DIRECT_MESH_COUNTS_BYTES as u32 + 8);
        let ka = translate_direct_mesh_rodata(
            &pre_then_sync_loop,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("shape (a) DirectMesh must translate");
        validate::validate(&ka.dxil).expect("shape (a) DirectMesh must validate");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis_a = validate::disassemble(&ka.dxil).expect("disasm shape (a)");
            assert!(
                dis_a.contains("@ucl_dm_loop_any"),
                "shape (a): Step-2 SyncLoop must emit @ucl_dm_loop_any coordination:\n{dis_a}"
            );
        }

        // (b) Uniform counted `SyncLoop` containing an inner sync-free `Loop`.
        let inner_free_body = enc(&[
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 7), ("SSRC0", 7), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 7), ("SSRC1", 128)], None),
        ]);
        let back_inner_free = (-((inner_free_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut outer_with_inner_free = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 7), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 7), ("SSRC0", 7), ("SSRC1", 129)], None),
        ]);
        outer_with_inner_free.extend_from_slice(&inner_free_body);
        outer_with_inner_free.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_inner_free)], None).unwrap());
        outer_with_inner_free.extend_from_slice(&uloop_body);
        let back_b = (-((outer_with_inner_free.len() as i64 + 4) / 4)) as u16 as u64;
        let mut sync_with_inner_free = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 131)], None), // uniform count = 3
        ]);
        sync_with_inner_free.extend_from_slice(&outer_with_inner_free);
        sync_with_inner_free.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_b)], None).unwrap());
        sync_with_inner_free.extend_from_slice(&tail_exp);

        let cfg_b = super::super::cfg::Cfg::build(&sync_with_inner_free).expect("cfg_b");
        let plan_b = plan_direct_mesh_linearize(&cfg_b, 128, true, true, true, &empty_seeds, &spin_ctx)
            .expect("shape (b) must linearize");
        assert!(
            dm_linear_needs_loop_any(&plan_b),
            "shape (b): SyncLoop containing inner sync-free Loop MUST force Step-2 (uniform_lockstep=false)"
        );
        assert!(
            plan_b.iter().any(|it| matches!(it, DirectMeshDagItem::SyncLoop { uniform_lockstep: false, .. })),
            "shape (b) plan must mark SyncLoop uniform_lockstep = false: {plan_b:?}"
        );
        assess_direct_mesh_eligibility(&sync_with_inner_free, &ms128, None, true, rtx3060)
            .expect("shape (b) must qualify when TGSM fits");
        let kb = translate_direct_mesh_rodata(
            &sync_with_inner_free,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("shape (b) DirectMesh must translate");
        validate::validate(&kb.dxil).expect("shape (b) DirectMesh must validate");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis_b = validate::disassemble(&kb.dxil).expect("disasm shape (b)");
            assert!(
                dis_b.contains("@ucl_dm_loop_any"),
                "shape (b): SyncLoop containing inner sync-free Loop must emit @ucl_dm_loop_any:\n{dis_b}"
            );
        }

        // (c) `#2188`/`#2189` consecutive SyncLoops: divergent Step-2 SyncLoop `H1` (unconditional
        //     `V_READLANE` + wave-dependent `s3` count, no nested Loop) flowing into uniform counted
        //     SyncLoop `H2` (unconditional `V_READLANE`, post-dominating `H1` in original CFG).
        //     If `H1` times out on one wave only, waves enter `H2` with asymmetric `cur` (`H2` vs
        //     `SENTINEL_EXIT`), so BOTH `H1` and `H2` MUST be marked `uniform_lockstep = false`.
        let h1_body = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", V + 5), ("SRC1", 165)], None),
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 6), ("SSRC1", 128)], None),
        ]);
        let back_h1 = (-((h1_body.len() as i64 + 4) / 4)) as u16 as u64;
        let h2_body = enc(&[
            ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 8), ("SRC0", V + 6), ("SRC1", 165)], None),
            ("S_SUB_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 4), ("SSRC1", 129)], None),
            ("S_CMP_GT_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
        ]);
        let back_h2 = (-((h2_body.len() as i64 + 4) / 4)) as u16 as u64;
        let mut h1_then_h2 = enc(&[
            ("S_BFE_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            ("S_ADD_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
        ]);
        h1_then_h2.extend_from_slice(&h1_body);
        h1_then_h2.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_h1)], None).unwrap());
        h1_then_h2.extend_from_slice(&enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 131)], None), // uniform count = 3
        ]));
        h1_then_h2.extend_from_slice(&h2_body);
        h1_then_h2.extend(encode("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back_h2)], None).unwrap());
        h1_then_h2.extend_from_slice(&tail_exp);

        let cfg_c = super::super::cfg::Cfg::build(&h1_then_h2).expect("cfg_c");
        let plan_c = plan_direct_mesh_linearize(&cfg_c, 128, true, true, true, &empty_seeds, &spin_ctx)
            .expect("shape (c) H1->H2 must linearize");
        let sync_loops_c: Vec<bool> = plan_c
            .iter()
            .filter_map(|it| match it {
                DirectMeshDagItem::SyncLoop { uniform_lockstep, .. } => Some(*uniform_lockstep),
                _ => None,
            })
            .collect();
        assert_eq!(
            sync_loops_c,
            vec![false, false],
            "shape (c): BOTH H1 (divergent Step-2) and H2 (subsequent uniform SyncLoop) MUST be uniform_lockstep = false: {plan_c:?}"
        );
        assess_direct_mesh_eligibility(&h1_then_h2, &ms128, None, true, rtx3060)
            .expect("shape (c) must qualify when TGSM fits");
        let kc = translate_direct_mesh_rodata(
            &h1_then_h2,
            KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 },
            &ms128,
            None,
            true,
            &[],
        )
        .expect("shape (c) DirectMesh must translate");
        validate::validate(&kc.dxil).expect("shape (c) DirectMesh must validate");
        if crate::gpu::recomp::dxc::location().is_ok() {
            let dis_c = validate::disassemble(&kc.dxil).expect("disasm shape (c)");
            assert!(
                dis_c.contains("@ucl_dm_loop_any"),
                "shape (c): consecutive SyncLoops must emit @ucl_dm_loop_any:\n{dis_c}"
            );
        }
    }

    /// `#2184` P1 regression tests for `static_gs_alloc_max_vertices`:
    /// (a) Implicit `VCC` clobber by plain `ENC_VOPC` `V_CMP_EQ_U32 0, v0` must invalidate stale
    ///     `vcc_lo = 3` so `S_AND_B32 m0, vcc_lo, 63` produces bound `>= 63` (never `3`).
    /// (b) SDWA redirected mask destination (`SD=1, SDST=s4`) must invalidate stale `s4 = 3` so
    ///     `S_AND_B32 m0, s4, 63` produces bound `>= 63` (never `3`).
    #[test]
    fn static_gs_alloc_max_vertices_clobbers_implicit_vcc_and_sdwa_mask_dst() {
        use crate::gpu::rdna2::encode;

        let enc = |ins: &[(&str, &str, &[(&str, u64)], Option<u32>)]| -> Vec<u8> {
            ins.iter().flat_map(|&(n, e, f, l)| encode(n, e, f, l).unwrap()).collect()
        };
        let ms = MsInterface {
            outputs: vec![sig("SV_Position", 1, 3, 0, 0xF)],
            threads: 64,
            max_vertices: 256,
            max_primitives: 256,
            params: None,
        };
        let empty_seeds: super::super::waterfall::WaterfallSeeds = Default::default();

        // (a) Implicit VCC clobber via plain `ENC_VOPC` `V_CMP_EQ_U32 0, v0`:
        //     `S_MOV_B32 vcc_lo, 3` -> `V_CMP_EQ_U32 0, v0` -> `S_AND_B32 m0, vcc_lo, 63`
        //     -> `S_OR_B32 m0, m0, 0x1000` -> `S_SENDMSG(9)`.
        let code_vcc = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 106), ("SSRC0", 131)], None), // vcc_lo = 3
            ("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)], None), // implicit write to VCC!
            ("S_AND_B32", "ENC_SOP2", &[("SDST", 124), ("SSRC0", 106), ("SSRC1", 191)], None), // m0 = vcc_lo & 63
            ("S_OR_B32", "ENC_SOP2", &[("SDST", 124), ("SSRC0", 124), ("SSRC1", 255)], Some(0x1000)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ]);
        let cfg_vcc = super::super::cfg::Cfg::build(&code_vcc).expect("cfg_vcc");
        let bound_vcc = static_gs_alloc_max_vertices(&cfg_vcc, &ms, &empty_seeds);
        assert!(
            bound_vcc >= 63,
            "implicit ENC_VOPC VCC clobber must not under-approximate max_vertices (got {bound_vcc}, expected >= 63)"
        );

        // (b) SDWA redirected mask destination (`SD=1, SDST=s4`):
        //     `S_MOV_B32 s4, 3` -> SDWA `V_CMP_EQ_U32` (`SD=1, SDST=4`) -> `S_AND_B32 m0, s4, 63`
        //     -> `S_OR_B32 m0, m0, 0x1000` -> `S_SENDMSG(9)`.
        let code_sdwa = enc(&[
            ("S_MOV_B32", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 131)], None), // s4 = 3
            (
                "V_CMP_EQ_U32",
                "VOPC_VOP_SDWA_SDST_ENC",
                &[
                    ("SRC0", 0xF9),
                    ("VSRC0", 0),
                    ("VSRC1", 0),
                    ("SRC0_SEL", 6),
                    ("SRC1_SEL", 6),
                    ("SD", 1),
                    ("SDST", 4),
                ],
                None,
            ),
            ("S_AND_B32", "ENC_SOP2", &[("SDST", 124), ("SSRC0", 4), ("SSRC1", 191)], None), // m0 = s4 & 63
            ("S_OR_B32", "ENC_SOP2", &[("SDST", 124), ("SSRC0", 124), ("SSRC1", 255)], Some(0x1000)),
            ("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            ("S_ENDPGM", "ENC_SOPP", &[], None),
        ]);
        let cfg_sdwa = super::super::cfg::Cfg::build(&code_sdwa).expect("cfg_sdwa");
        let bound_sdwa = static_gs_alloc_max_vertices(&cfg_sdwa, &ms, &empty_seeds);
        assert!(
            bound_sdwa >= 63,
            "SDWA redirected mask destination SDST=s4 must not under-approximate max_vertices (got {bound_sdwa}, expected >= 63)"
        );
    }

    #[test]
    fn direct_mesh_f16_row_validator_accounting_matches_dxil_dll() {
        // Default OFF check & opt-in toggle for `UCL_DIRECT_MESH_COMPACT_LINK`.
        if std::env::var_os("UCL_DIRECT_MESH_COMPACT_LINK").is_none() {
            assert!(
                !direct_mesh_compact_link_wanted(),
                "UCL_DIRECT_MESH_COMPACT_LINK must default OFF"
            );
        }
        {
            let _on = set_direct_mesh_compact_link_for_test(true);
            assert!(direct_mesh_compact_link_wanted());
        }
        // 16 rows (SV_Position + 15 half4) @ 128 verts = 32,768 B -> must ALWAYS validate cleanly.
        let dxil_16 = build_f16_row_probe_mesh(15, true).expect("build 16-row F16 probe");
        validate::validate(&dxil_16).expect("16-row F16 mesh (128 verts) must validate");

        // 17 rows (SV_Position + 16 half4) @ 128 verts: empirically verify validator accounting
        // (16 B/row on DXIL 6.6 -> rejected; 8 B/row if a validator ever supports it -> accepted)
        // matches `probe_validator_f16_row_bytes()`.
        let dxil_17 = build_f16_row_probe_mesh(16, true).expect("build 17-row F16 probe");
        let probed = probe_validator_f16_row_bytes();
        if validate::validator_supported() {
            let ok_17 = validate::validate(&dxil_17).is_ok();
            assert_eq!(
                probed,
                if ok_17 { 8 } else { 16 },
                "probe_validator_f16_row_bytes() must match dxil.dll 17-row F16 validation result"
            );
        } else {
            assert_eq!(probed, 16, "without >= 1.8 validator, probe must fail closed to 16 B/row");
        }
    }

    #[test]
    fn direct_mesh_compact_link_qualifies_20row_split32_mesh_and_validates_ms_and_ps() {
        use crate::gpu::recomp::{OutputParam, PsAttr, PsInterface};

        const V: u64 = 256;
        let rtx3060 = DirectMeshCaps { wave32_only: true, graphics_wave32: true };

        // Construct a 20-row 128v/128t `[split=32]` MS↔PS pair (exceeds 16-row ceiling -> standard
        // DirectMesh rejects with `PassthroughSplit`):
        // - Row 0: `SV_Position`
        // - Params 0..3 (`ParamPacking::PackedF16`): 4 packed params expanding to 8 PS inputs
        //   (`TEXCOORD0..7`, regs 1..=8), of which `TEXCOORD0..3` are flat f16 (16 f16 channels ->
        //   2 `uint4` rows!) and `TEXCOORD4..7` are linear f16 with only `.xy` live in PS (8 ch -> 2 rows).
        // - Params 4..11 (`ParamPacking::Raw32`): 8 float4 params (`TEXCOORD8..15`, regs 9..=16),
        //   of which 4 are dead in PS, 4 have `.xyz` live (12 ch -> 3 rows).
        // - Params 12..14 (`ParamPacking::Raw32`): 3 flat uint params (`TEXCOORD16..18`, regs 17..=19),
        //   each with only `.x` live in PS (3 ch -> 1 `uint4` row).
        // Total unpacked rows = 1 + 8 + 8 + 3 = 20 rows (cap 96 < 128 -> PassthroughSplit).
        // Compact rows = 1 (SV_Position) + 3 (flat: 8 f16 pairs + 3 u32 = 11 u32 -> 3 uint4 rows)
        //              + 5 (linear: 8 + 12 = 20 f32 -> 5 float4 rows) = 9 rows <= 16 (cap 128 == 128!).
        let mut ms_outputs = vec![sig("SV_Position", 1, 3, 0, 0xF)];
        let mut ps_inputs = vec![sig("SV_Position", 1, 3, 0, 0xF)];
        let mut ms_params = Vec::new();
        let mut ps_attrs = Vec::new();

        // 4 PackedF16 params -> 8 registers (1..=8), TEXCOORD0..7
        for p in 0..4u32 {
            let lo_reg = 1 + p * 2;
            let hi_reg = lo_reg + 1;
            let lo_idx = p * 2;
            let hi_idx = lo_idx + 1;
            let is_flat = p < 2;
            ms_outputs.push(SigElement { index: lo_idx, ..sig("TEXCOORD", 0, 6, lo_reg, 0xF) });
            ms_outputs.push(SigElement { index: hi_idx, ..sig("TEXCOORD", 0, 6, hi_reg, 0xF) });
            ps_inputs.push(SigElement { index: lo_idx, ..sig("TEXCOORD", 0, 6, lo_reg, 0xF) });
            ps_inputs.push(SigElement { index: hi_idx, ..sig("TEXCOORD", 0, 6, hi_reg, 0xF) });
            ms_params.push(OutputParam {
                register: lo_reg,
                hi_register: Some(hi_reg),
                packing: ParamPacking::PackedF16,
            });
            ps_attrs.push(PsAttr {
                kind: 6,
                register: lo_reg as u8,
                hi_register: Some(hi_reg as u8),
                mask: 0xF,
                spi_slot: p as u8,
                flags: if is_flat { 25 } else { 26 },
                flat: is_flat,
            });
        }
        // 8 linear float4 params -> regs 9..=16, TEXCOORD8..15
        for i in 0..8u32 {
            let reg = 9 + i;
            let idx = 8 + i;
            ms_outputs.push(SigElement { index: idx, ..sig("TEXCOORD", 0, 3, reg, 0xF) });
            ps_inputs.push(SigElement { index: idx, ..sig("TEXCOORD", 0, 3, reg, 0xF) });
            ms_params.push(OutputParam {
                register: reg,
                hi_register: None,
                packing: ParamPacking::Raw32,
            });
            ps_attrs.push(PsAttr {
                kind: 6,
                register: reg as u8,
                hi_register: None,
                mask: 0xF,
                spi_slot: (4 + i) as u8,
                flags: 2,
                flat: false,
            });
        }
        // 3 flat uint params -> regs 17..=19, TEXCOORD16..18
        for i in 0..3u32 {
            let reg = 17 + i;
            let idx = 16 + i;
            ms_outputs.push(SigElement { index: idx, ..sig("TEXCOORD", 0, 1, reg, 0xF) });
            ps_inputs.push(SigElement { index: idx, ..sig("TEXCOORD", 0, 1, reg, 0xF) });
            ms_params.push(OutputParam {
                register: reg,
                hi_register: None,
                packing: ParamPacking::Raw32,
            });
            ps_attrs.push(PsAttr {
                kind: 6,
                register: reg as u8,
                hi_register: None,
                mask: 0xF,
                spi_slot: (12 + i) as u8,
                flags: 1,
                flat: true,
            });
        }

        let ms = MsInterface {
            outputs: ms_outputs,
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            params: Some(ms_params),
        };
        let ps = PsInterface {
            inputs: ps_inputs.clone(),
            outputs: vec![sig("SV_Target", 64, 3, 0, 0xF)],
            input_ena: 0x302, // linear center I/J in v0/v1 + pos.xy
            attrs: Some(ps_attrs),
        };

        // MS exports dynamic M0 (unbounded -> eff_max_vertices = 128) + pos0 + all 15 params + prim.
        let mut ms_ops: Vec<(&str, &str, Vec<(&str, u64)>, Option<u32>)> = vec![
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 124), ("SSRC0", 0)], None),
            ("S_SENDMSG", "ENC_SOPP", vec![("SIMM16", 9)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 2), ("SRC0", 242)], None), // 1.0f
            ("EXP", "ENC_EXP", vec![("TGT", 12), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)], None),
        ];
        for p in 0..15u64 {
            ms_ops.push((
                "EXP",
                "ENC_EXP",
                vec![("TGT", 32 + p), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 2), ("VSRC2", 2), ("VSRC3", 2)],
                None,
            ));
        }
        ms_ops.push(("EXP", "ENC_EXP", vec![("TGT", 20), ("EN", 1), ("VSRC0", 5), ("DONE", 1)], None));
        let mut ms_code = Vec::new();
        for (n, e, f, l) in &ms_ops {
            ms_code.extend(encode(n, e, f, *l).unwrap());
        }
        ms_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        // PS reads:
        // - attr 0..1 (flat PackedF16): all 8 f16 channels per attr via `v_interp_p2_f16` (16 flat f16 ch)
        // - attr 2..3 (linear PackedF16): only lo.xy + hi.xy via `v_interp_p2_f16` (8 linear f16 ch)
        // - attr 4..7 (linear float4): .xyz via `v_interp_p2_f32` (12 linear f32 ch); attr 8..11 DEAD!
        // - attr 12..14 (flat uint): .x via `v_interp_mov_f32` (3 flat u32 ch)
        // Plus one unexported/dead channel check via extra PS attr if needed.
        let mut ps_code = Vec::new();
        for acc in 10..14u64 {
            ps_code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", acc), ("SRC0", 128)], None).unwrap());
        }
        for attr in 0..2u64 {
            for chan in 0..4u64 {
                for high in 0..2u64 {
                    let s0 = attr | (chan << 6) | (high << 8);
                    ps_code.extend(encode("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", s0), ("SRC1", V)], None).unwrap());
                    ps_code.extend(encode("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", s0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", if high == 1 { 8 } else { 0 })], None).unwrap());
                    ps_code.extend(encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V + 10), ("VSRC1", 4)], None).unwrap());
                }
            }
        }
        for attr in 2..4u64 {
            for chan in 0..2u64 {
                for high in 0..2u64 {
                    let s0 = attr | (chan << 6) | (high << 8);
                    ps_code.extend(encode("V_INTERP_P1LL_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", s0), ("SRC1", V)], None).unwrap());
                    ps_code.extend(encode("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 5), ("SRC0", s0), ("SRC1", V + 1), ("SRC2", V + 5), ("OP_SEL", if high == 1 { 8 } else { 0 })], None).unwrap());
                    ps_code.extend(encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 11), ("SRC0", V + 11), ("VSRC1", 5)], None).unwrap());
                }
            }
        }
        for attr in 4..8u64 {
            for chan in 0..3u64 {
                ps_code.extend(encode("V_INTERP_P1_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 0), ("ATTR", attr), ("ATTRCHAN", chan)], None).unwrap());
                ps_code.extend(encode("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", attr), ("ATTRCHAN", chan)], None).unwrap());
                ps_code.extend(encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 12), ("SRC0", V + 12), ("VSRC1", 6)], None).unwrap());
            }
        }
        for attr in 12..15u64 {
            ps_code.extend(encode("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", attr), ("ATTRCHAN", 0)], None).unwrap());
            ps_code.extend(encode("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 13), ("SRC0", V + 13), ("VSRC1", 7)], None).unwrap());
        }
        ps_code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13), ("DONE", 1), ("VM", 1)], None).unwrap());
        ps_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());

        // 1. Standard DirectMesh MUST reject with `PassthroughSplit` (20 rows -> cap 96 < 128).
        assert_eq!(
            assess_direct_mesh_eligibility(&ms_code, &ms, Some(&ps_inputs), false, rtx3060),
            Err(DirectMeshRejectReason::PassthroughSplit),
            "20-row 128v mesh must reject with PassthroughSplit without compact link"
        );

        // 2. Fallback `DmCompactLink` repacks 20 rows -> 9 rows (cap 128 == 128) and qualifies!
        let (_elig, link) = assess_direct_mesh_eligibility_compact(&ms_code, &ms, &ps_code, &ps, false, rtx3060)
            .expect("20-row 128v mesh must qualify via DmCompactLink");
        assert_eq!(link.orig_rows, 20, "expected 20 original rows");
        assert_eq!(link.compact_rows, 9, "expected 1 SV_Position + 3 flat uint4 + 5 linear float4 = 9 compact rows");
        assert!(
            link.rows.iter().any(|r| r.comps.iter().any(|c| matches!(c, DmCompactOutComp::PackedF16Pair { hi: Some(_), .. }))),
            "flat f16 channels must be packed 2:1 into uint4"
        );

        // 3. Translate & validate BOTH compact MS and compact PS via `dxil.dll`.
        let opts = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let k_ms = translate_direct_mesh_with_compact_link(&ms_code, opts, &ms, &ps_inputs, false, &[], link.clone())
            .expect("translate compact DirectMesh MS");
        validate::validate(&k_ms.dxil).expect("validate compact DirectMesh MS");
        let k_ps = translate_pixel_with_compact_link(&ps_code, opts, &ps, &[], 0, false, link.clone())
            .expect("translate compact DirectMesh PS");
        validate::validate(&k_ps.dxil).expect("validate compact DirectMesh PS");

        // 4. Verify MS OSG1 and PS ISG1 declare identical compact TEXCOORD rows (8 user rows).
        let (_, ms_osg) = crate::gpu::dxbc::signatures(&k_ms.dxil);
        let (ps_isg, _) = crate::gpu::dxbc::signatures(&k_ps.dxil);
        let ms_tex: Vec<(u32, u32, u8)> = ms_osg
            .iter()
            .filter(|e| e.name == "TEXCOORD")
            .map(|e| (e.index, e.component_type, e.mask))
            .collect();
        let ps_tex: Vec<(u32, u32, u8)> = ps_isg
            .iter()
            .filter(|e| e.name == "TEXCOORD")
            .map(|e| (e.index, e.component_type, e.mask))
            .collect();
        assert_eq!(ms_tex.len(), 8, "expected 8 compact TEXCOORD rows (3 flat uint4 + 5 linear float4)");
        assert_eq!(ms_tex, ps_tex, "MS OSG1 and PS ISG1 compact TEXCOORD signatures must match 1:1");
    }
}

//! Direct 1-pass `ms_6_6` mesh shader lowering (`UCL_DIRECT_MESH=1`).
//!
//! Translates qualifying NGG console mesh shaders directly to a single DXIL `ms_6_6` pipeline
//! stage without allocating a two-pass record buffer (`res`), compute->mesh barrier, or
//! passthrough mesh shader:
//! - Guest user SGPRs (`s0..s33`) are read from `io[IO_DIRECT_MS_USER_BASE..]` (`io[40..74]`),
//!   leaving `io[0..34]` intact for the linked pixel shader in the same graphics draw.
//! - `s_sendmsg(9)` (`GS_ALLOC_REQ`), `exp pos*`, `exp param*`, and `exp prim` write into a
//!   tight, per-exported-component groupshared staging array (`ucl_dm_stage`, strictly `<= 28 KB`).
//! - At epilogue reconvergence, after `safe_barrier_exit()` + `barrier(GROUP_SYNC)`, the stage
//!   clamps/couples `(nv, np)`, calls `SetMeshOutputCounts(nv, np)` uniformly, stores the exact
//!   PS-consumed vertex signature via `storeVertexOutput`, and emits unpacked triangles via
//!   `emitIndices` (culling null/out-of-range primitives to `(0, 0, 0)`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::coverage::DirectMeshRejectReason;
use super::graphics::{CompType as GCt, GraphicsIo, SemKind, Sig, SigElement as GSig};
use super::lower::{err, ComputeInit, LResult, Lw, VAR_SCC};
use super::module::{Pred, Value};
use super::ops::{barrier, GroupShared};
use super::shader::RawUav;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded, Variant};
use crate::gpu::recomp::{
    elements_at, output_comp_count, output_comp_start, output_param, pos_clip_exports, ranked,
    MsInterface, ParamPacking, IO_DIRECT_MS_USER_BASE,
};

/// D3D12 / DXIL 6.6 hard groupshared memory limit for `ms_6_6` mesh shaders (28 KiB).
pub const DIRECT_MESH_MAX_TGSM_BYTES: usize = 28 * 1024;
const NULL_PRIM: u32 = 0x8000_0000;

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
    pub guest_wave64: bool,
    pub has_real_s_barrier: bool,
    pub tgsm_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DmChannelKey {
    Pos0(u8),
    Param(usize, u8),
}

struct DmOutputSpec {
    name: String,
    index: u32,
    kind: SemKind,
    ct: GCt,
    cols: u8,
    float: bool,
    ms_slot: Option<usize>,
}

struct DmPlanSpec {
    outputs: Vec<DmOutputSpec>,
    channel_to_dword: BTreeMap<DmChannelKey, u32>,
    vert_dwords: u32,
}

pub struct DirectMeshOut {
    pub sig: Sig,
    pub cols: u8,
    pub float: bool,
    pub stage_dwords: [Option<u32>; 4],
}

pub struct DirectMeshCtx {
    pub io: GraphicsIo,
    pub ms: MsInterface,
    pub slot: Value,
    pub vok: Value,
    pub pok: Value,
    pub tgsm: GroupShared,
    pub vert_dwords: u32,
    pub prim_base: u32,
    pub pos_clip_base: Option<u64>,
    pub out_elements: Vec<DirectMeshOut>,
    channel_to_dword: BTreeMap<DmChannelKey, u32>,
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

impl DmPlanSpec {
    /// Compute the exact vertex output elements (matching `emit::passthrough_vertex`) and the
    /// minimal set of TGSM dwords required for channels that are both exported and consumed.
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
            cols: 4,
            float: true,
            ms_slot: None,
        });
        match ps_inputs {
            None => {
                for (k, e) in slots.iter().enumerate() {
                    outputs.push(DmOutputSpec {
                        name: e.name.clone(),
                        index: e.index,
                        kind: sig_sem_kind(e),
                        ct: gct(e.component_type),
                        cols: out_comps(e),
                        float: !matches!(e.component_type, 1 | 2 | 4 | 5),
                        ms_slot: Some(k),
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
                        cols: 4,
                        float: !matches!(e.component_type, 1 | 2 | 4 | 5),
                        ms_slot,
                    });
                }
                for (k, o) in slots.iter().enumerate() {
                    if matches!(o.system_value, 2 | 3) {
                        outputs.push(DmOutputSpec {
                            name: o.name.clone(),
                            index: o.index,
                            kind: sig_sem_kind(o),
                            ct: gct(o.component_type),
                            cols: out_comps(o),
                            float: !matches!(o.component_type, 1 | 2 | 4 | 5),
                            ms_slot: Some(k),
                        });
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
                    for (j, comp_idx, chan) in pos_clip_exports(&ms.outputs, pos_clip_base, tgt) {
                        if enabled(chan) {
                            written.insert(DmChannelKey::Param(j, comp_idx as u8));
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
                                            written.insert(DmChannelKey::Param(j, comp_idx as u8));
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
                                        written.insert(DmChannelKey::Param(j, comp_idx as u8));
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
                    spec.ms_slot.map(|j| DmChannelKey::Param(j, c))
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
            vert_dwords: next_dword,
        }
    }

    fn stage_dwords(&self, ms: &MsInterface) -> usize {
        2 + ms.max_vertices as usize * self.vert_dwords as usize + ms.max_primitives as usize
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
    let elements = crate::gpu::recomp::emit::passthrough_elements(ms, ps_inputs);
    if ms.threads == 0
        || ms.threads > 128
        || ms.max_vertices == 0
        || ms.max_vertices > 256
        || ms.max_primitives == 0
        || ms.max_primitives > 256
        || elements > 31
    {
        return Err(DirectMeshRejectReason::OutputBudget);
    }
    if crate::gpu::recomp::emit::passthrough_split(ms, elements) != 1 {
        return Err(DirectMeshRejectReason::PassthroughSplit);
    }

    let report = crate::gpu::recomp::mesh_wave::analyze(code);
    if report.undecoded_at.is_some() || !report.invalid_branch_targets.is_empty() {
        return Err(DirectMeshRejectReason::TranslateFailed);
    }
    let Ok(cfg) = super::cfg::Cfg::build(code) else {
        return Err(DirectMeshRejectReason::TranslateFailed);
    };
    if cfg.insts.iter().any(super::kernel::real_lds_access) {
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
    let exec_wave64 = if caps.wave32_only {
        if guest_wave64
            && (cross_half_hazard
                || !report.whole_mask_branches.is_empty()
                || !report.mask_scc_branches.is_empty()
                || (ms.threads > 32
                    && (!report.mbcnt_lo.is_empty() || has_wave64_scalar_mask || has_writes_exec)))
        {
            return Err(DirectMeshRejectReason::Wave64Hazard);
        }
        false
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
        guest_wave64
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
        false
    };

    let pos_clip_base = crate::gpu::recomp::pos_clip_base(code, &ms.outputs, ms.params.as_deref(), &cfg.insts);
    let plan = DmPlanSpec::compute(ms, ps_inputs, &cfg.insts, pos_clip_base);
    let has_real_s_barrier = !report.barriers.is_empty();
    let worst_hw_lanes = if exec_wave64 { 64 } else { 32 };
    let safe_bar_bytes = if has_real_s_barrier
        && ms.threads > worst_hw_lanes
        && crate::gpu::recomp::emit::safe_barrier_wanted()
    {
        8
    } else {
        0
    };
    let tgsm_bytes = plan.stage_dwords(ms) * 4 + safe_bar_bytes;
    if tgsm_bytes > DIRECT_MESH_MAX_TGSM_BYTES {
        return Err(DirectMeshRejectReason::TgsmBudget);
    }

    Ok(DirectMeshEligibility {
        exec_wave64,
        guest_wave64,
        has_real_s_barrier,
        tgsm_bytes: tgsm_bytes as u32,
    })
}

/// Initialize registers (`s3[27:24]`, `v5`, `SCC=0`, `EXEC`), `GraphicsIo` mesh outputs, and
/// pre-clear the compact groupshared staging array `ucl_dm_stage`.
#[allow(clippy::too_many_arguments)]
pub fn direct_mesh_init(
    lw: &mut Lw,
    ms: &MsInterface,
    ps_inputs: Option<&[SigElement]>,
    guest_wave64: bool,
    insts: &[Decoded],
    tid: Value,
    io_buf: RawUav,
    pos_clip_base: Option<u64>,
) -> LResult<()> {
    let plan = DmPlanSpec::compute(ms, ps_inputs, insts, pos_clip_base);
    let safe_bar_bytes = if lw.safe_bar.is_some() { 8 } else { 0 };
    let stage_dwords = plan.stage_dwords(ms);
    if stage_dwords * 4 + safe_bar_bytes > DIRECT_MESH_MAX_TGSM_BYTES {
        return Err(format!(
            "direct mesh groupshared budget exceeded ({} > {DIRECT_MESH_MAX_TGSM_BYTES})",
            stage_dwords * 4 + safe_bar_bytes
        ));
    }

    let guest_shift = if guest_wave64 { 6 } else { 5 };
    let guest_wave = lw.lshrc(tid, guest_shift);
    let slot = tid;
    if guest_wave64 && !lw.wave64 {
        lw.add_tid_lane = Some(lw.andc(tid, 63));
    }

    let vok = lw.cmpc(Pred::ULt, slot, ms.max_vertices);
    let pok = lw.cmpc(Pred::ULt, slot, ms.max_primitives);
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

    let mut gfx_io = GraphicsIo::new(super::container::Stage::Mesh);
    let mut out_elements = Vec::with_capacity(plan.outputs.len());
    for (elem_idx, spec) in plan.outputs.iter().enumerate() {
        let sig = gfx_io.output(GSig::new(&spec.name, spec.index, spec.kind, spec.ct, spec.cols));
        let mut stage_dwords_map = [None; 4];
        for c in 0..spec.cols as usize {
            let key = if elem_idx == 0 {
                Some(DmChannelKey::Pos0(c as u8))
            } else {
                spec.ms_slot.map(|j| DmChannelKey::Param(j, c as u8))
            };
            if let Some(d) = key.and_then(|k| plan.channel_to_dword.get(&k).copied()) {
                stage_dwords_map[c] = Some(d);
            }
        }
        out_elements.push(DirectMeshOut {
            sig,
            cols: spec.cols,
            float: spec.float,
            stage_dwords: stage_dwords_map,
        });
    }

    let i32_ty = lw.s.m.i32();
    let tgsm = lw.s.groupshared("ucl_dm_stage", i32_ty, stage_dwords as u64);
    let vert_dwords = plan.vert_dwords;
    let prim_base = 2 + ms.max_vertices * vert_dwords;

    preclear_direct_mesh_stage(lw, tgsm, slot, ms, vert_dwords, prim_base)?;

    lw.direct_mesh = Some(DirectMeshCtx {
        io: gfx_io,
        ms: ms.clone(),
        slot,
        vok,
        pok,
        tgsm,
        vert_dwords,
        prim_base,
        pos_clip_base,
        out_elements,
        channel_to_dword: plan.channel_to_dword,
    });
    Ok(())
}

fn preclear_direct_mesh_stage(
    lw: &mut Lw,
    tgsm: GroupShared,
    slot: Value,
    ms: &MsInterface,
    vert_dwords: u32,
    prim_base: u32,
) -> LResult<()> {
    let is_first = lw.cmpc(Pred::Eq, slot, 0);
    lw.guarded(is_first, &mut |lw| {
        let z = lw.c(0);
        let i0 = lw.c(0);
        let i1 = lw.c(1);
        lw.s.gs_store(tgsm, i0, z);
        lw.s.gs_store(tgsm, i1, z);
        Ok(())
    })?;

    let threads = ms.threads.max(1);
    if vert_dwords > 0 {
        for_strided(lw, slot, ms.max_vertices, threads, |lw, vidx| {
            let z = lw.c(0);
            let kv = lw.c(vert_dwords);
            let scaled = lw.mul(vidx, kv);
            let base = lw.addc(scaled, 2);
            for d in 0..vert_dwords {
                let at = lw.addc(base, d);
                lw.s.gs_store(tgsm, at, z);
            }
            Ok(())
        })?;
    }

    for_strided(lw, slot, ms.max_primitives, threads, |lw, pidx| {
        let at = lw.addc(pidx, prim_base);
        let null = lw.c(NULL_PRIM);
        lw.s.gs_store(tgsm, at, null);
        Ok(())
    })
}

fn for_strided<F>(lw: &mut Lw, slot: Value, limit: u32, threads: u32, mut body: F) -> LResult<()>
where
    F: FnMut(&mut Lw, Value) -> LResult<()>,
{
    let passes = limit.div_ceil(threads);
    if passes <= 1 {
        let ok = lw.cmpc(Pred::ULt, slot, limit);
        return lw.guarded(ok, &mut |lw| body(lw, slot));
    }
    if passes <= 4 {
        for pass in 0..passes {
            let idx = lw.addc(slot, pass * threads);
            let ok = lw.cmpc(Pred::ULt, idx, limit);
            lw.guarded(ok, &mut |lw| body(lw, idx))?;
        }
        return Ok(());
    }
    let lim_v = lw.c(limit);
    while_idx_lt(lw, slot, lim_v, threads, body)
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
        self.guarded(first, &mut |lw| {
            let nv = lw.andc(m0, 0x3FF);
            let np_shift = lw.lshrc(m0, 12);
            let np = lw.andc(np_shift, 0x7FF);
            let i0 = lw.c(0);
            let i1 = lw.c(1);
            lw.s.gs_store(tgsm, i0, nv);
            lw.s.gs_store(tgsm, i1, np);
            Ok(())
        })
    }

    /// Stage NGG `EXP` (`pos*`, `param*`, `prim`) into the calling thread's `ucl_dm_stage` slot.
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
        let (slot, vok, pok, tgsm, vert_dwords, prim_base, outputs, pos_clip_base, param_table, ch_map) = {
            let dm = self.direct_mesh.as_ref().expect("direct_mesh");
            (
                dm.slot,
                dm.vok,
                dm.pok,
                dm.tgsm,
                dm.vert_dwords,
                dm.prim_base,
                dm.ms.outputs.clone(),
                dm.pos_clip_base,
                dm.ms.params.clone(),
                dm.channel_to_dword.clone(),
            )
        };
        if tgt == 9 {
            return Ok(());
        }

        // `(tgsm dword index, value)` pairs for this export instruction.
        let mut st: Vec<(Value, Value)> = Vec::new();
        let compute_vbase = |lw: &mut Lw| -> Value {
            let kv = lw.c(vert_dwords);
            let scaled = lw.mul(slot, kv);
            lw.addc(scaled, 2)
        };
        match tgt {
            12 => {
                let vb = compute_vbase(self);
                for c in 0..4 {
                    if enabled(c) {
                        if let Some(&dw) = ch_map.get(&DmChannelKey::Pos0(c as u8)) {
                            let v = comp(self, c);
                            st.push((self.addc(vb, dw), v));
                        }
                    }
                }
            }
            13..=15 => {
                let vb = compute_vbase(self);
                for (j, comp_idx, chan) in pos_clip_exports(&outputs, pos_clip_base, tgt) {
                    if enabled(chan) {
                        if let Some(&dw) = ch_map.get(&DmChannelKey::Param(j, comp_idx as u8)) {
                            let v = comp(self, chan);
                            st.push((self.addc(vb, dw), v));
                        }
                    }
                }
            }
            32..=63 => {
                let k = (tgt - 32) as usize;
                let params = ranked(&outputs, true);
                if let Some(param) = output_param(&outputs, param_table.as_deref(), k) {
                    let vb = compute_vbase(self);
                    match param.packing {
                        ParamPacking::PackedF16 => {
                            for (reg, dword_base) in std::iter::once((param.register, 0usize))
                                .chain(param.hi_register.map(|hi| (hi, 2usize)))
                            {
                                for j in elements_at(&outputs, true, reg) {
                                    let e = params[j];
                                    let start = output_comp_start(e);
                                    let n = output_comp_count(e);
                                    for comp_idx in 0..n {
                                        let chan = start + comp_idx;
                                        if chan >= 4 || (en >> (dword_base + chan / 2)) & 1 == 0 {
                                            continue;
                                        }
                                        if let Some(&dw) = ch_map.get(&DmChannelKey::Param(j, comp_idx as u8)) {
                                            let r = srcs[dword_base + chan / 2];
                                            let raw16 = if chan % 2 == 0 {
                                                self.andc(r, 0xFFFF)
                                            } else {
                                                self.lshrc(r, 16)
                                            };
                                            let f = self.s.f16_to_f32(raw16);
                                            let v = self.bits(f);
                                            st.push((self.addc(vb, dw), v));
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
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        if let Some(&dw) = ch_map.get(&DmChannelKey::Param(j, comp_idx as u8)) {
                                            let raw = comp(self, chan);
                                            let raw16 = self.andc(raw, 0xFFFF);
                                            let f = self.s.f16_to_f32(raw16);
                                            let v = self.bits(f);
                                            st.push((self.addc(vb, dw), v));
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
                                for comp_idx in 0..n {
                                    let chan = start + comp_idx;
                                    if chan < 4 && enabled(chan) {
                                        if let Some(&dw) = ch_map.get(&DmChannelKey::Param(j, comp_idx as u8)) {
                                            let raw = comp(self, chan);
                                            let v = match (e.component_type, compr) {
                                                (3 | 6, true) => {
                                                    let f = self.s.f16_to_f32(raw);
                                                    self.bits(f)
                                                }
                                                (2 | 5, true) => self.sx16(raw),
                                                _ => raw,
                                            };
                                            st.push((self.addc(vb, dw), v));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            20 => {
                let p_at = self.addc(slot, prim_base);
                st.push((p_at, srcs[0]));
            }
            _ => return err(d, "export target"),
        }

        if st.is_empty() {
            return Ok(());
        }
        let act = self.act();
        let act = self.land(act, if tgt == 20 { pok } else { vok });
        self.guarded(act, &mut |lw| {
            for &(at, v) in &st {
                lw.s.gs_store(tgsm, at, v);
            }
            Ok(())
        })
    }

    /// Reconverged epilogue at `tail`: syncs `ucl_dm_stage`, emits clamped/coupled
    /// `SetMeshOutputCounts(nv, np)`, stores staged vertex attributes, and emits indices.
    pub fn direct_mesh_epilogue(&mut self) -> LResult<()> {
        let (slot, tgsm, vert_dwords, prim_base, ms, out_specs) = {
            let dm = self.direct_mesh.as_ref().expect("direct_mesh");
            let specs: Vec<(Sig, u8, bool, [Option<u32>; 4])> = dm
                .out_elements
                .iter()
                .map(|o| (o.sig, o.cols, o.float, o.stage_dwords))
                .collect();
            (dm.slot, dm.tgsm, dm.vert_dwords, dm.prim_base, dm.ms.clone(), specs)
        };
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
        let emit_vert = |lw: &mut Lw, vidx: Value| -> LResult<()> {
            let kv = lw.c(vert_dwords);
            let scaled = lw.mul(vidx, kv);
            let vbase = lw.addc(scaled, 2);
            for &(sig, cols, float, stage_dwords) in &out_specs {
                for c in 0..cols {
                    let raw = match stage_dwords[c as usize] {
                        Some(d) => {
                            let at = lw.addc(vbase, d);
                            lw.s.gs_load(tgsm, at)
                        }
                        None => lw.c(0),
                    };
                    let val = if float { lw.f(raw) } else { raw };
                    let dm = lw.direct_mesh.as_mut().expect("direct_mesh");
                    dm.io.store_vertex_output(&mut lw.s, sig, 0, c, val, vidx);
                }
            }
            Ok(())
        };
        if ms.max_vertices <= threads {
            let ok = self.cmp(Pred::ULt, slot, nv);
            self.guarded(ok, &mut |lw| emit_vert(lw, slot))?;
        } else {
            while_idx_lt(self, slot, nv, threads, emit_vert)?;
        }

        let emit_prim = |lw: &mut Lw, pidx: Value| -> LResult<()> {
            let pat = lw.addc(pidx, prim_base);
            let p = lw.s.gs_load(tgsm, pat);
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
            dm.io.emit_indices(&mut lw.s, pidx, &[i0, i1, i2]);
            Ok(())
        };
        if ms.max_primitives <= threads {
            let ok = self.cmp(Pred::ULt, slot, np);
            self.guarded(ok, &mut |lw| emit_prim(lw, slot))?;
        } else {
            while_idx_lt(self, slot, np, threads, emit_prim)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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

        // Cross-half hazards fail closed with Wave64Hazard on guest wave64 (`threads = 64`),
        // including SAVEEXEC/WREXEC, lane shuffles, and direct EXEC (`126`/`127`) writes.
        for bad_op in [
            ("V_MBCNT_HI_U32_B32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 193), ("SRC1", 256)][..]),
            ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)]),
            ("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 8)]),
            ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)]),
            ("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 8), ("ADDR", 0), ("DATA0", 1)]),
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
            let mut bad = ok_code[..ok_code.len() - 4].to_vec();
            bad.extend(encode(bad_op.0, bad_op.1, bad_op.2, None).unwrap());
            bad.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            assert_eq!(
                assess_direct_mesh_eligibility(&bad, &ms, None, true, rtx3060),
                Err(DirectMeshRejectReason::Wave64Hazard),
                "{} must trigger Wave64Hazard",
                bad_op.0
            );
        }

        // Real LDS rejects cleanly with LdsStage.
        let mut lds = ok_code[..ok_code.len() - 4].to_vec();
        lds.extend(encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)], None).unwrap());
        lds.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        assert_eq!(
            assess_direct_mesh_eligibility(&lds, &ms, None, false, rtx3060),
            Err(DirectMeshRejectReason::LdsStage)
        );

        // Passthrough split > 1 rejects cleanly with PassthroughSplit.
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
            assess_direct_mesh_eligibility(&ok_code, &split_ms, None, false, rtx3060),
            Err(DirectMeshRejectReason::PassthroughSplit)
        );

        // Output fit (256 verts x 7 rows -> split=1 at 128B/vert), yet TGSM staging > 28 KiB -> TgsmBudget!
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
        assert_eq!(
            assess_direct_mesh_eligibility(&tgsm_code, &tgsm_ms, None, false, rtx3060),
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
                assert!(ir.contains("ucl_bar"), "multi-wave S_BARRIER must emit safe_bar:\n{ir}");
                let s16_off = format!("i32 {}", (IO_DIRECT_MS_USER_BASE + 16) * 4);
                assert!(ir.contains(&s16_off), "MS SGPR 16 must read io[40+16]:\n{ir}");
                let dim_x_off = format!("i32 {}", crate::gpu::recomp::IO_DIRECT_MS_DIM_X * 4);
                let dim_xy_off = format!("i32 {}", crate::gpu::recomp::IO_DIRECT_MS_DIM_XY * 4);
                assert!(ir.contains(&dim_x_off) && ir.contains(&dim_xy_off), "must read 3D grid strides:\n{ir}");
                assert!(ir.contains("dx.op.groupId.i32(i32 94, i32 0)") && ir.contains("dx.op.groupId.i32(i32 94, i32 1)") && ir.contains("dx.op.groupId.i32(i32 94, i32 2)"), "must linearize 3D groupId:\n{ir}");
            }
        }
    }
}

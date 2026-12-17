//! Pure command planning and raw recording for `UCL_DRED_EI=1` two-pass `ExecuteIndirect` probes.

use super::super::dred::probe::{
    self, Probe, Taken, ARGS_DONE_AT, CMDS, COMPUTE_AT, COUNT_AT, MESH_AT, MESH_DONE_AT, PRIMS_AT,
    REC0_AT, RECCAP_AT, RECL_AT, RECS_DONE_AT, R_ARGS_STAMP, R_COMPUTE, R_COUNT, R_MESH,
    R_MESH_STAMP, R_PRIMS, R_REC0, R_RECCAP, R_RECL, R_RECS_STAMP, R_TITLE, SLOT_BYTES, TITLE_AT,
};
use super::*;

pub(super) struct ArgProbe {
    pub at: u64,
    pub max: u32,
    pub stride: u32,
    pub mesh_offset: u32,
    pub vertices: u32,
    pub scaled: usize,
    pub src_buf: (usize, u64),
    pub count_buf: Option<(usize, u64)>,
    pub cap: u32,
    pub split: u32,
    pub region: u64,
    pub record_bytes: u64,
    pub max_vertices: u32,
    pub vert_dwords: u32,
    pub max_primitives: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProbeCmd {
    Barrier {
        n: u8,
        b: [(usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES); 3],
    },
    Copy {
        dst: usize,
        dst_off: u64,
        src: usize,
        src_off: u64,
        bytes: u32,
        bit: u32,
    },
    Stamp {
        va: u64,
        value: u32,
        bit: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CmdPlan {
    pub cmds: [ProbeCmd; 16],
    pub n: usize,
}

impl CmdPlan {
    pub(super) fn empty() -> Self {
        Self {
            cmds: [ProbeCmd::Stamp { va: 0, value: 0, bit: 0 }; 16],
            n: 0,
        }
    }

    pub(super) fn push(&mut self, cmd: ProbeCmd) {
        debug_assert!(self.n < self.cmds.len(), "CmdPlan overflow (max {})", self.cmds.len());
        self.cmds[self.n] = cmd;
        self.n += 1;
    }
}

/// Distinct values of `[0, 1, 2, max - 1]` that are `< max`, in that order; `u32::MAX` fills the
/// unused slots.
pub(super) fn probe_cmds(max: u32) -> [u32; CMDS] {
    let mut out = [u32::MAX; CMDS];
    if max == 0 {
        return out;
    }
    let candidates = [0, 1, 2, max - 1];
    let mut len = 0usize;
    for k in candidates {
        if k < max && !out[..len].contains(&k) {
            out[len] = k;
            len += 1;
        }
    }
    out
}

/// Build the pure command sequence that copies a two-pass `ExecuteIndirect`'s count, title
/// arguments, and scaled compute/mesh (or Draw) arguments into the probe ring, wrapped in explicit
/// raw transitions and ended by a `MARKER_OUT` stamp.
pub(super) fn plan_arg_probe(p: &ArgProbe, t: &Taken) -> CmdPlan {
    let mut plan = CmdPlan::empty();
    let mut pre = [(0usize, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON); 3];
    pre[0] = (p.scaled, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    pre[1] = (p.src_buf.0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    let mut bn = 2u8;
    if let Some((cb, _)) = p.count_buf {
        if cb != p.src_buf.0 {
            pre[2] = (cb, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            bn = 3;
        }
    }
    plan.push(ProbeCmd::Barrier { n: bn, b: pre });

    if let Some((cb, off)) = p.count_buf {
        plan.push(ProbeCmd::Copy {
            dst: t.ring_raw,
            dst_off: t.slot_off + COUNT_AT as u64,
            src: cb,
            src_off: off,
            bytes: 4,
            bit: R_COUNT,
        });
    }

    let commands = (p.max as u64).saturating_mul(p.stride as u64);
    let cmds = probe_cmds(p.max);
    for (i, k) in cmds.into_iter().enumerate() {
        if k == u32::MAX {
            continue;
        }
        let k_off = (k as u64).saturating_mul(p.stride as u64);
        plan.push(ProbeCmd::Copy {
            dst: t.ring_raw,
            dst_off: t.slot_off + (TITLE_AT + 12 * i) as u64,
            src: p.src_buf.0,
            src_off: p.src_buf.1 + k_off + p.mesh_offset as u64,
            bytes: 12,
            bit: R_TITLE << i,
        });
        plan.push(ProbeCmd::Copy {
            dst: t.ring_raw,
            dst_off: t.slot_off + (COMPUTE_AT + 12 * i) as u64,
            src: p.scaled,
            src_off: p.at + k_off + p.mesh_offset as u64,
            bytes: 12,
            bit: R_COMPUTE << i,
        });
        let (mesh_src_off, mesh_bytes) = if p.vertices == 0 {
            (p.at + commands + k_off + p.mesh_offset as u64, 12u32)
        } else {
            (p.at + 2 * commands + (k as u64) * DRAW_COMMAND_BYTES, DRAW_COMMAND_BYTES as u32)
        };
        plan.push(ProbeCmd::Copy {
            dst: t.ring_raw,
            dst_off: t.slot_off + (MESH_AT + 16 * i) as u64,
            src: p.scaled,
            src_off: mesh_src_off,
            bytes: mesh_bytes,
            bit: R_MESH << i,
        });
    }

    let mut post = [(0usize, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COMMON); 3];
    for i in 0..(bn as usize) {
        let (res, before, after) = pre[i];
        post[i] = (res, after, before);
    }
    plan.push(ProbeCmd::Barrier { n: bn, b: post });
    plan.push(ProbeCmd::Stamp {
        va: t.slot_va + ARGS_DONE_AT as u64,
        value: t.seq as u32,
        bit: R_ARGS_STAMP,
    });
    plan
}

/// Execute `cmds` directly on `this` (raw PC calls, bypassing title hooks) and return the OR of
/// every `Copy`/`Stamp` recorded bit.
pub(super) unsafe fn run_cmds(this: *mut c_void, cmds: &[ProbeCmd]) -> u32 {
    let mut bits = 0u32;
    for &cmd in cmds {
        match cmd {
            ProbeCmd::Barrier { n, b } => {
                super::super::list_x::transitions_raw(this, &b[..n as usize]);
            }
            ProbeCmd::Copy { dst, dst_off, src, src_off, bytes, bit } => {
                super::super::list_x::copy_buffer_region(this, dst, dst_off, src, src_off, bytes as u64);
                bits |= bit;
            }
            ProbeCmd::Stamp { va, value, bit } => {
                super::super::list_x::write_marker_raw(this, va, value);
                bits |= bit;
            }
        }
    }
    bits
}

pub(super) unsafe fn run_plan(this: *mut c_void, plan: &CmdPlan) -> u32 {
    run_cmds(this, &plan.cmds[..plan.n])
}

/// Record index copied into `RECL_AT`: `expected_groups(g, cap, true) - 1`, or `u32::MAX` when
/// the CPU read is absent or yields 0 groups.
pub(super) fn last_record(cpu_groups: Option<[u32; 3]>, cap: u32) -> u32 {
    let Some(g) = cpu_groups else {
        return u32::MAX;
    };
    let n = probe::expected_groups(g, cap, true);
    if n == 0 { u32::MAX } else { n - 1 }
}

/// Build the pure copy+stamp sequence for command 0's record probe (record 0 header, first
/// `min(4, max_primitives)` primitives if `max_primitives > 0`, `last` record header if
/// `last != u32::MAX`, `cap - 1` record header if `cap > 0`, then `RECS_DONE_AT` `MARKER_OUT`
/// stamp as the final entry). Barriers are omitted because `record_records_probe` emits them
/// through the barrier hook.
pub(super) fn plan_record_probe(
    records: usize,
    region_off: u64,
    p: &Probe,
    ring_raw: usize,
    slot_va: u64,
) -> CmdPlan {
    let mut plan = CmdPlan::empty();
    let slot_off = (probe::slot_of(p.seq) * SLOT_BYTES) as u64;
    let rb = p.record_bytes as u64;
    let region_end = region_off.saturating_add(p.region);

    debug_assert!(region_off + 16 <= region_end, "record 0 header past region");
    plan.push(ProbeCmd::Copy {
        dst: ring_raw,
        dst_off: slot_off + REC0_AT as u64,
        src: records,
        src_off: region_off,
        bytes: 16,
        bit: R_REC0,
    });

    if p.max_primitives > 0 {
        let prim_dwords = crate::gpu::recomp::MESH_HEADER as u64
            + (p.max_vertices as u64).saturating_mul(p.vert_dwords as u64);
        let prim_off = region_off + prim_dwords * 4;
        let prim_bytes = p.max_primitives.min(4) * 4;
        debug_assert!(prim_off + prim_bytes as u64 <= region_end, "record 0 primitives past region");
        plan.push(ProbeCmd::Copy {
            dst: ring_raw,
            dst_off: slot_off + PRIMS_AT as u64,
            src: records,
            src_off: prim_off,
            bytes: prim_bytes,
            bit: R_PRIMS,
        });
    }

    if p.last != u32::MAX {
        let off = region_off + (p.last as u64).saturating_mul(rb);
        debug_assert!(off + 16 <= region_end, "record last ({}) past region", p.last);
        plan.push(ProbeCmd::Copy {
            dst: ring_raw,
            dst_off: slot_off + RECL_AT as u64,
            src: records,
            src_off: off,
            bytes: 16,
            bit: R_RECL,
        });
    }

    if p.cap > 0 {
        let off = region_off + ((p.cap - 1) as u64).saturating_mul(rb);
        debug_assert!(off + 16 <= region_end, "record cap-1 ({}) past region", p.cap - 1);
        plan.push(ProbeCmd::Copy {
            dst: ring_raw,
            dst_off: slot_off + RECCAP_AT as u64,
            src: records,
            src_off: off,
            bytes: 16,
            bit: R_RECCAP,
        });
    }

    plan.push(ProbeCmd::Stamp {
        va: slot_va + RECS_DONE_AT as u64,
        value: p.seq as u32,
        bit: R_RECS_STAMP,
    });
    plan
}

/// Pure step sequence for `record_records_probe` so the emitted DRED op order and the
/// `rec_ops` count stay in lockstep between the GPU record path and CPU tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordStep {
    /// Combined UAV + COMMON -> COPY_SOURCE barrier (1 `ResourceBarrier` DRED op).
    OpenBarrier,
    /// `CopyBufferRegion` into the probe ring (1 DRED op).
    Copy(ProbeCmd),
    /// COPY_SOURCE -> COMMON barrier (1 `ResourceBarrier` DRED op).
    CloseBarrier,
    /// `WriteBufferImmediate` `MARKER_OUT` stamp (1 DRED op).
    Stamp(ProbeCmd),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecordSeq {
    pub steps: [RecordStep; 8],
    pub n: usize,
}

/// Build the exact post-compute DRED op sequence for command 0's record probe:
/// OpenBarrier, Copy*, CloseBarrier, Stamp.
pub(super) fn build_record_seq(plan: &CmdPlan) -> RecordSeq {
    debug_assert!(plan.n >= 2 && matches!(plan.cmds[plan.n - 1], ProbeCmd::Stamp { .. }));
    let mut steps = [RecordStep::OpenBarrier; 8];
    let mut n = 0usize;
    steps[n] = RecordStep::OpenBarrier;
    n += 1;
    for &cmd in &plan.cmds[..plan.n - 1] {
        steps[n] = RecordStep::Copy(cmd);
        n += 1;
    }
    steps[n] = RecordStep::CloseBarrier;
    n += 1;
    steps[n] = RecordStep::Stamp(plan.cmds[plan.n - 1]);
    n += 1;
    RecordSeq { steps, n }
}

/// Exact DRED breadcrumb op counts `(arg_ops, rec_ops)` for a probe.
pub(super) fn probe_op_counts(arg_plan: &CmdPlan, p: &Probe) -> (u8, u8) {
    let rec_plan = plan_record_probe(0, 0, p, 0, 0);
    // 2 barrier calls (open + close) + copies + 1 stamp (rec_plan.n = copies + 1 stamp).
    (arg_plan.n as u8, (2 + rec_plan.n) as u8)
}

/// Claim a probe ring slot, record the scaled-arguments probe on `this`, and return the `Probe`
/// metadata to attach to this draw's `EiNote`s.
pub(super) unsafe fn record_arg_probe(
    this: *mut c_void,
    dev: &ID3D12Device,
    p: &ArgProbe,
    commands_at: Option<(usize, usize)>,
) -> Option<Probe> {
    let t = probe::take(dev)?;
    let plan = plan_arg_probe(p, &t);
    let bits = run_plan(this, &plan);
    probe::mark_recorded(t.seq, bits);
    let (cpu_groups, cpu_stale) = super::indirect_executes::cpu_groups(commands_at, p.mesh_offset);
    let last = last_record(cpu_groups, p.cap);
    let mut out = Probe {
        seq: t.seq,
        cmds: probe_cmds(p.max),
        max: p.max,
        cap: p.cap,
        split: p.split,
        region: p.region,
        record_bytes: p.record_bytes as u32,
        max_vertices: p.max_vertices,
        vert_dwords: p.vert_dwords,
        max_primitives: p.max_primitives,
        vertices: p.vertices,
        last,
        cpu_groups,
        cpu_stale,
        has_count: p.count_buf.is_some(),
        predicated: super::super::list_x::predicate_armed(this),
        arg_ops: 0,
        rec_ops: 0,
    };
    let (arg_ops, rec_ops) = probe_op_counts(&plan, &out);
    out.arg_ops = arg_ops;
    out.rec_ops = rec_ops;
    Some(out)
}

/// Record command 0's post-compute record probe in binding op order:
/// UAV+COMMON->COPY_SOURCE barrier, copies, COPY_SOURCE->COMMON barrier, `RECS_DONE_AT` stamp.
pub(super) unsafe fn record_records_probe(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    records: &ID3D12Resource,
    region_off: u64,
    p: &Probe,
) {
    let Some((ring_raw, gpu_va)) = probe::ring_raw() else {
        return;
    };
    let slot_va = gpu_va + (probe::slot_of(p.seq) * SLOT_BYTES) as u64;
    let plan = plan_record_probe(records.as_raw() as usize, region_off, p, ring_raw, slot_va);
    let seq = build_record_seq(&plan);
    let mut bits = 0u32;
    for &step in &seq.steps[..seq.n] {
        match step {
            RecordStep::OpenBarrier => emit_uav_and_transition(
                list,
                Some(records),
                records,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            ),
            RecordStep::Copy(cmd) | RecordStep::Stamp(cmd) => {
                bits |= run_cmds(this, &[cmd]);
            }
            RecordStep::CloseBarrier => {
                emit_transition(list, records, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            }
        }
    }
    probe::mark_recorded(p.seq, bits);
}

/// Pure `MARKER_OUT` completion stamp emitted right after the final pass-through mesh/vertex
/// `ExecuteIndirect` of a probed two-pass draw (`MESH_DONE_AT`).
pub(super) fn plan_mesh_done_probe(p: &Probe, slot_va: u64) -> ProbeCmd {
    ProbeCmd::Stamp {
        va: slot_va + MESH_DONE_AT as u64,
        value: p.seq as u32,
        bit: R_MESH_STAMP,
    }
}

/// Emit the post-mesh `MARKER_OUT` completion stamp into `p`'s probe ring slot and mark
/// `R_MESH_STAMP` in the slot's atomic metadata.
pub(super) unsafe fn record_mesh_done_probe(this: *mut c_void, p: &Probe) {
    let Some((_, gpu_va)) = probe::ring_raw() else {
        return;
    };
    let slot_va = gpu_va + (probe::slot_of(p.seq) * SLOT_BYTES) as u64;
    let cmd = plan_mesh_done_probe(p, slot_va);
    let bits = run_cmds(this, &[cmd]);
    probe::mark_recorded(p.seq, bits);
}

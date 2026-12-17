//! Putting off and replaying the commands of a list with deferred draws.
use super::*;
use std::sync::atomic::AtomicUsize;

/// A UAV barrier on all resources (`all`) or scoped UAV barriers on `uavs`, plus transitions, in
/// one ResourceBarrier call (`Cmd::Barriers`).
unsafe fn emit_barrier_set(
    list: &ID3D12GraphicsCommandList,
    all: bool,
    uavs: &[&ID3D12Resource],
    transitions: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    let uav_cap = if all { 1 } else { uavs.len() };
    let mut b: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(transitions.len() + uav_cap);
    if all {
        b.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        });
    } else {
        for &r in uavs {
            b.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    }),
                },
            });
        }
    }
    for &(r, before, after) in transitions {
        b.push(D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        });
    }
    if b.is_empty() {
        return;
    }
    super::super::real::native_resource_barrier(list.as_raw(), &b);
    for x in &mut b {
        if x.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
            std::mem::ManuallyDrop::drop(&mut (*x.Anonymous.UAV).pResource);
        } else {
            std::mem::ManuallyDrop::drop(&mut (*x.Anonymous.Transition).pResource);
        }
    }
}

/// A command of a run of deferred draws (`batch_commands`); objects by address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Cmd {
    /// one ResourceBarrier call: a UAV barrier on all resources (`all`), scoped UAV barriers on `uavs`, transitions
    Barriers { all: bool, uavs: Vec<usize>, transitions: Vec<(usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)> },
    ComputeRs(usize),
    GraphicsRs(usize),
    Pso(usize),
    ComputeView(u32, u64),
    GraphicsView(u32, u64),
    Dispatch(u32),
    DispatchMesh([u32; 3]),
    /// ExecuteIndirect of `max` commands: signature, max count, argument buffer, offset, graphics vs compute
    Indirect { sig: usize, max: u32, buf: usize, at: u64, graphics: bool },
    /// the title's SetPipelineState to the pipeline `p`, as without a run (`replay_pipeline_bind`)
    Bind(usize),
    /// the title's OMSetStencilRef between deferred draws, replayed before subsequent mesh passes
    StencilRef(u32),
    /// the title's IASetPrimitiveTopology between deferred draws, replayed before subsequent mesh passes
    Topology(u32),
    /// the title's RSSetScissorRects between deferred draws, replayed before subsequent mesh passes
    Scissors(Vec<[i32; 4]>),
    /// the title's RSSetViewports between deferred draws, replayed before subsequent mesh passes
    Viewports(Vec<[u32; 6]>),
    /// the title's OMSetBlendFactor between deferred draws, replayed before subsequent mesh passes
    BlendFactor(Option<[u32; 4]>),
    /// the title's OMSetDepthBounds between deferred draws, replayed before subsequent mesh passes
    DepthBounds(u32, u32),
    /// the title's RSSetDepthBiasX between deferred draws, replayed before subsequent mesh passes
    DepthBias(u32, u32, u32),
    /// an `UCL_GPU_TIMES` span: the rewrites and compute passes (None), the mesh pass of draw `d`
    TimesBegin(Option<usize>),
    TimesEnd,
}

/// Pure planner for Barrier 1 (pre-rewrite / pre-batch) scoped UAV targets of a deferred two-pass
/// run containing one or more `ExecuteIndirect` draws.
///
/// - Whenever `uav_dirty` is `true` (any prior GPU work since the last global `UAV(NULL)`, or a
///   fresh/reset/split list), returns `None` immediately so Barrier 1 fails closed to global
///   `UAV(NULL)` (`all: true`) and never drops a pre-batch flush of prior GPU skinning, bone-matrix,
///   morph, or vertex-generation UAV writes.
/// - Every indirect draw's `per_draw_uavs` entry MUST be `Some(non_empty_list)` (planned via
///   [`plan_scaled_args_barriers`]); if ANY draw is `None` (placement overlap, aliased console
///   buffers, lock contention, or missing UMA window) or empty/zero, returns `None` so the batch
///   falls back conservatively to global `UAV(NULL)` (`all: true`).
/// - When `open` is `true`, the previous batch's pass-2 mesh passes may still be reading `records`
///   (`batch_buf` / `shared`), so `records` is ALWAYS included in the scoped UAV list (preventing
///   a WAR hazard before this batch's pass-1 compute passes overwrite `records`).
pub(super) fn plan_batch_indirect_uavs(
    per_draw_uavs: &[Option<Vec<usize>>],
    records: usize,
    open: bool,
    uav_dirty: bool,
) -> Option<Vec<usize>> {
    if uav_dirty || per_draw_uavs.is_empty() {
        return None;
    }
    let mut out: Vec<usize> = Vec::with_capacity(per_draw_uavs.len() * 2 + usize::from(open));
    for entry in per_draw_uavs {
        let list = entry.as_deref()?;
        if list.is_empty() {
            return None;
        }
        for &r in list {
            if r == 0 {
                return None;
            }
            if !out.contains(&r) {
                out.push(r);
            }
        }
    }
    if open {
        if records == 0 {
            return None;
        }
        if !out.contains(&records) {
            out.push(records);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Probe and collect strong COM handles for every non-UMA-window console buffer referenced by
/// scoped pre-rewrite UAV barriers across all deferred `ExecuteIndirect` draws in `draws` when
/// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1` is active AND `!is_uav_dirty(this)`.
/// Returns `(retain_console_bufs, Some(uav_raws))` only when the list is UAV-clean and every
/// indirect draw's inputs are provably unaliased; otherwise returns `(Vec::new(), None)` to fail
/// closed to global `UAV(NULL)`.
/// Callers MUST retain `retain_console_bufs` on the command list until GPU execution/reset
/// (`list_x::retain_depth_uav_resources`) rather than dropping them immediately after `emit_commands`.
pub(super) unsafe fn probe_batch_indirect_uavs(
    this: *mut c_void,
    draws: &[&DeferredDraw],
    records: usize,
    open: bool,
) -> (Vec<ID3D12Resource>, Option<Vec<usize>>) {
    if !super::super::barrier_stats::scoped_batch_indirect_barriers_enabled()
        || is_uma_uav_dirty(this)
    {
        return (Vec::new(), None);
    }
    let mut has_indirect = false;
    let mut retain: Vec<ID3D12Resource> = Vec::new();
    let mut per_draw: Vec<Option<Vec<usize>>> = Vec::new();
    for d in draws {
        if !d.snap.work.is_indirect() {
            continue;
        }
        has_indirect = true;
        let Some((src, src_len, count)) = d.indirect_input else {
            return (Vec::new(), None);
        };
        let Some(scoped) = probe_scaled_args_barriers(this, src, src_len, count) else {
            return (Vec::new(), None);
        };
        let raws: Vec<usize> = scoped.barriers.iter().map(|r| r.as_raw() as usize).collect();
        for r in scoped.retain {
            let raw = r.as_raw() as usize;
            if !retain.iter().any(|h| h.as_raw() as usize == raw) {
                retain.push(r);
            }
        }
        per_draw.push(Some(raws));
    }
    if !has_indirect {
        return (Vec::new(), None);
    }
    match plan_batch_indirect_uavs(&per_draw, records, open, false) {
        Some(uavs) => (retain, Some(uavs)),
        None => (Vec::new(), None),
    }
}

/// The commands of a run of `steps` with their records in `records`, after a run whose mesh
/// passes may still read them (`open`): the argument rewrites (after a UAV barrier on all
/// resources – or scoped input UAV targets plus `records` when `open` and `!uav_dirty`,
/// `plan_batch_indirect_uavs` – and the argument blocks to UNORDERED_ACCESS in the same call),
/// the blocks to INDIRECT_ARGUMENT, every compute pass, one UAV barrier on the records, every
/// mesh pass in the title's order with the title's pipeline sets between them where they came.
/// A root signature or pipeline is set where it changes (and a pipeline after each of the
/// title's); every pass sets all its root views.
#[cfg(test)]
pub(super) fn batch_commands(steps: &[Step], records: usize, open: bool) -> Vec<Cmd> {
    batch_commands_with(steps, records, open, true, None)
}

pub(super) fn batch_commands_with(
    steps: &[Step],
    records: usize,
    open: bool,
    uav_dirty: bool,
    scoped_indirect_uavs: Option<&[usize]>,
) -> Vec<Cmd> {
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;
    let draws: Vec<DrawSnap> = steps.iter().filter_map(|s| if let Step::Draw(d) = s { Some(*d) } else { None }).collect();
    let has_two_pass = draws.iter().any(|d| d.work.is_two_pass());
    let need_records_open = has_two_pass && open;
    let mut v = Vec::with_capacity(steps.len() * 20 + 8);
    let mut blocks: Vec<(usize, D3D12_RESOURCE_STATES)> = Vec::new();
    for d in &draws {
        if let Some((_, block, before)) = d.work.rewrite_block() {
            if !blocks.iter().any(|b| b.0 == block) {
                blocks.push((block, before));
            }
        }
    }
    if !blocks.is_empty() {
        let transitions = blocks.iter().map(|&(b, s)| (b, s, UAV)).collect();
        if let Some(uavs) = (!uav_dirty)
            .then_some(scoped_indirect_uavs)
            .flatten()
            .filter(|u| !u.is_empty() && (!need_records_open || records != 0) && u.iter().all(|&r| r != 0))
        {
            let mut scoped = Vec::with_capacity(uavs.len() + usize::from(need_records_open));
            for &r in uavs {
                if !scoped.contains(&r) {
                    scoped.push(r);
                }
            }
            if need_records_open && !scoped.contains(&records) {
                scoped.push(records);
            }
            v.push(Cmd::Barriers { all: false, uavs: scoped, transitions });
        } else {
            v.push(Cmd::Barriers { all: true, uavs: Vec::new(), transitions });
        }
    } else if need_records_open {
        v.push(Cmd::Barriers { all: false, uavs: vec![records], transitions: Vec::new() });
    }
    let has_compute_phase = !blocks.is_empty() || has_two_pass;
    let (mut crs, mut grs, mut pso) = (0usize, 0usize, 0usize);
    let mut cviews: [Option<u64>; 6] = [None; 6];
    let mut gviews: [Option<u64>; 6] = [None; 6];
    let set = |v: &mut Vec<Cmd>, now: &mut usize, to: usize, cmd: fn(usize) -> Cmd| {
        if *now != to {
            v.push(cmd(to));
            *now = to;
            true
        } else {
            false
        }
    };
    if has_compute_phase {
        v.push(Cmd::TimesBegin(None));
        for d in &draws {
            if let Some((rewrite, _, _)) = d.work.rewrite_block() {
                if set(&mut v, &mut crs, rewrite.rs, Cmd::ComputeRs) {
                    cviews = [None; 6];
                }
                set(&mut v, &mut pso, rewrite.pso, Cmd::Pso);
                for &(slot, va) in &rewrite.views {
                    let idx = slot as usize;
                    if cviews.get(idx).copied().flatten() != Some(va) {
                        v.push(Cmd::ComputeView(slot, va));
                        if let Some(c) = cviews.get_mut(idx) {
                            *c = Some(va);
                        }
                    }
                }
                v.push(Cmd::Dispatch(rewrite.groups));
            }
        }
        if !blocks.is_empty() {
            v.push(Cmd::Barriers { all: false, uavs: Vec::new(), transitions: blocks.iter().map(|&(b, _)| (b, UAV, ARGS)).collect() });
        }
        for d in &draws {
            if !d.work.is_two_pass() {
                continue;
            }
            let compute = d.compute.expect("two-pass deferred draw must carry compute stage");
            if set(&mut v, &mut crs, compute.rs, Cmd::ComputeRs) {
                cviews = [None; 6];
            }
            set(&mut v, &mut pso, compute.pso, Cmd::Pso);
            for (k, &va) in compute.views.iter().enumerate() {
                if cviews[k] != Some(va) {
                    v.push(Cmd::ComputeView(k as u32, va));
                    cviews[k] = Some(va);
                }
            }
            v.push(match d.work {
                DeferredWork::Mesh { groups, .. } => Cmd::Dispatch(groups),
                DeferredWork::Indirect { block, companion, compute_at, .. } => {
                    Cmd::Indirect { sig: companion, max: 1, buf: block, at: compute_at, graphics: false }
                }
                DeferredWork::DirectMesh { .. } | DeferredWork::DirectMeshIndirect { .. } => {
                    unreachable!("direct-mesh draws have no Pass-1 compute stage")
                }
            });
        }
        v.push(Cmd::TimesEnd);
    }
    if has_two_pass {
        v.push(Cmd::Barriers { all: false, uavs: vec![records], transitions: Vec::new() });
    }
    let mut i = 0;
    for s in steps {
        let d = match s {
            Step::Bind(p) => {
                v.push(Cmd::Bind(*p));
                // (it set the PC pipeline)
                pso = 0;
                continue;
            }
            Step::StencilRef(r) => {
                v.push(Cmd::StencilRef(*r));
                continue;
            }
            Step::Topology(t) => {
                v.push(Cmd::Topology(*t));
                continue;
            }
            Step::Scissors(r) => {
                v.push(Cmd::Scissors(r.clone()));
                continue;
            }
            Step::Viewports(vp) => {
                v.push(Cmd::Viewports(vp.clone()));
                continue;
            }
            Step::BlendFactor(b) => {
                v.push(Cmd::BlendFactor(*b));
                continue;
            }
            Step::DepthBounds(min, max) => {
                v.push(Cmd::DepthBounds(*min, *max));
                continue;
            }
            Step::DepthBias(a, b, c) => {
                v.push(Cmd::DepthBias(*a, *b, *c));
                continue;
            }
            Step::Draw(d) => d,
        };
        v.push(Cmd::TimesBegin(Some(i)));
        i += 1;
        if set(&mut v, &mut grs, d.mesh.rs, Cmd::GraphicsRs) {
            gviews = [None; 6];
        }
        set(&mut v, &mut pso, d.mesh.pso, Cmd::Pso);
        for (k, &va) in d.mesh.views.iter().enumerate() {
            if gviews[k] != Some(va) {
                v.push(Cmd::GraphicsView(k as u32, va));
                gviews[k] = Some(va);
            }
        }
        v.push(match d.work {
            DeferredWork::Mesh { mesh_groups, .. } => Cmd::DispatchMesh([mesh_groups, 1, 1]),
            DeferredWork::Indirect { block, sig, mesh_at, .. } => {
                Cmd::Indirect { sig, max: 1, buf: block, at: mesh_at, graphics: true }
            }
            DeferredWork::DirectMesh { dims } => Cmd::DispatchMesh(dims),
            DeferredWork::DirectMeshIndirect { block, sig, max, mesh_at, .. } => {
                Cmd::Indirect { sig, max, buf: block, at: mesh_at, graphics: true }
            }
        });
        v.push(Cmd::TimesEnd);
    }
    v
}

/// Per-command-list `RunEnd::Full` continuation tracker (`list_raw -> recording serial`):
/// set ONLY when a deferred batch that already satisfied pre-batch global sync (either by
/// emitting Barrier 1 `all: true` or by inheriting an active uninterrupted `RunEnd::Full` chain)
/// flushes mid-run strictly because the batch record buffer filled up (`RunEnd::Full`) inside
/// `batch_region`. Keyed to the monotonic `State::serial` and cleared on any error or non-`Full`
/// flush so a subsequent `RunEnd::Full` batch in the exact same barrier-free draw stream can use
/// scoped `D3D12_BUFFER_BARRIER`s on `records` and `block` without emitting a redundant
/// `D3D12_GLOBAL_BARRIER`.
static CHAIN_SYNCED: super::super::sharded::Sharded<u64> = super::super::sharded::Sharded::new();
static CHAIN_SYNCED_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(super) fn set_chain_synced(this: *mut c_void, serial: u64) {
    if CHAIN_SYNCED.insert(this as usize, serial).is_none() {
        CHAIN_SYNCED_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn take_chain_synced(this: *mut c_void, serial: u64) -> bool {
    if CHAIN_SYNCED_COUNT.load(Ordering::Relaxed) == 0 {
        return false;
    }
    match CHAIN_SYNCED.remove(this as usize) {
        Some(prev) => {
            CHAIN_SYNCED_COUNT.fetch_sub(1, Ordering::Relaxed);
            prev == serial
        }
        None => false,
    }
}

#[inline]
pub(super) fn clear_chain_synced(this: *mut c_void) {
    if CHAIN_SYNCED_COUNT.load(Ordering::Relaxed) != 0 && CHAIN_SYNCED.remove(this as usize).is_some() {
        CHAIN_SYNCED_COUNT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Pure decision helper for whether a deferred batch may reuse the preceding `RunEnd::Full`
/// batch's pre-batch global sync and scope Barrier 1 strictly to `records` + `block`
/// `D3D12_BUFFER_BARRIER`s.
///
/// NEVER elides Barrier 1's global UAV/UMA sync if the current batch contains any
/// `ExecuteIndirect` draw (which reads `src`/`count` UMA windows) OR if `uav_dirty` is `true`
/// (e.g., a prior batch's PS/MS/AS or compute shaders could have written title UAVs / UMA
/// memory). Batches with `ExecuteIndirect` draws must instead scope Barrier 1 to `records` +
/// `block` + ALL referenced indirect UMA window buffers via [`probe_batch_indirect_uavs`] when
/// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1` and `!uav_dirty`, or fail closed to
/// `D3D12_GLOBAL_BARRIER`.
#[inline]
pub(super) const fn can_use_full_chain_scoped_barrier(
    inherited_chain_sync: bool,
    open: bool,
    enhanced: bool,
    scoped_indirect: bool,
    dred_ei: bool,
    has_indirect: bool,
    uav_dirty: bool,
) -> bool {
    inherited_chain_sync
        && open
        && enhanced
        && scoped_indirect
        && !dred_ei
        && !has_indirect
        && !uav_dirty
}

/// Whether `clear_uav_dirty(this)` may run after an Enhanced Barrier handled `Cmd::Barriers`:
/// ONLY after a true full global sync (`force_all && is_full_global`), NEVER after a scoped
/// `D3D12_BUFFER_BARRIER` (`!force_all`) or a narrower non-`SYNC_ALL` global barrier.
#[inline]
pub(super) const fn should_clear_uav_dirty_after_enhanced_barrier(
    force_all: bool,
    is_full_global: bool,
) -> bool {
    force_all && is_full_global
}

/// `cmds` (`batch_commands` of `draws`) on the list `this`.
/// `binds`: the run's pipeline sets (`RunItem::Bind`), in the order of their `Cmd::Bind`s.
#[cfg(test)]
pub(super) unsafe fn emit_commands(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    cmds: &[Cmd],
    draws: &[&DeferredDraw],
    binds: &[(usize, Option<&super::super::pso_async::PipelineResolution>)],
    ei_ctx: Option<(u64, usize, u64, u64, bool)>,
) {
    emit_commands_with_records(this, list, cmds, draws, binds, ei_ctx, 0);
}

unsafe fn emit_commands_with_records(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    cmds: &[Cmd],
    draws: &[&DeferredDraw],
    binds: &[(usize, Option<&super::super::pso_async::PipelineResolution>)],
    ei_ctx: Option<(u64, usize, u64, u64, bool)>,
    records_raw: usize,
) {
    let mut next_bind = binds.iter();
    // (every object here is held by `draws` or the list's state until this returns)
    let res = |raw: usize| {
        let p = raw as *mut c_void;
        ID3D12Resource::from_raw_borrowed(&p).cloned()
    };
    let mut seen_compute_end = false;
    let mut in_rewrite_phase = false;
    for c in cmds {
        match c {
            Cmd::Barriers { all, uavs, transitions } => {
                if !seen_compute_end {
                    if transitions.iter().any(|&(_, _, after)| after == D3D12_RESOURCE_STATE_UNORDERED_ACCESS) {
                        in_rewrite_phase = true;
                    } else if transitions
                        .iter()
                        .any(|&(_, _, after)| after == D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)
                    {
                        in_rewrite_phase = false;
                    }
                }
                let mut held_uavs: Vec<ID3D12Resource> = Vec::with_capacity(uavs.len());
                let mut force_all = *all;
                if !force_all {
                    for &raw in uavs {
                        if let Some(r) = res(raw) {
                            held_uavs.push(r);
                        } else {
                            // Fail closed to global sync if any required scoped target
                            // could not be borrowed.
                            force_all = true;
                            held_uavs.clear();
                            break;
                        }
                    }
                }
                let held: Vec<(ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)> =
                    transitions.iter().filter_map(|&(r, a, b)| Some((res(r)?, a, b))).collect();
                let t: Vec<_> = held.iter().map(|(r, a, b)| (r, *a, *b)).collect();

                // Prefer Enhanced `D3D12_BUFFER_BARRIER`s (combined with `D3D12_GLOBAL_BARRIER`
                // when `force_all`) whenever every transitioned scratch buffer is a verified
                // non-console `COMMON` buffer and every transition maps to an exact buffer
                // sync/access pair. When `!force_all` has mixed verified buffers (e.g. `records`,
                // UMA windows, `block`) plus console buffer UAVs, keep verified buffers strictly on
                // `D3D12_BUFFER_BARRIER` and emit only the console buffer UAVs via legacy
                // `ResourceBarrier` so `block`/`records` never mix enhanced and legacy states.
                let mut enhanced_all_done = false;
                let mut enhanced_clear_uma = false;
                let mut enhanced_clear_rt = false;
                let mut enhanced_flushes_direct_bufs = false;
                if super::super::list_x::enhanced_barriers::enabled() && !super::super::dred::dred_ei() {
                    let tp_buf_enabled =
                        super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled();
                    let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
                    let mut tr_specs: Vec<(
                        &ID3D12Resource,
                        super::super::list_x::enhanced_barriers::BufferBarrierParams,
                    )> = Vec::with_capacity(if tp_buf_enabled { held.len() } else { 0 });
                    let mut can_enhance_tr = tp_buf_enabled && held.len() == transitions.len();
                    if can_enhance_tr {
                        for (r, before, after) in &held {
                            if !is_safe_enhanced_two_pass_buffer(r) {
                                can_enhance_tr = false;
                                break;
                            }
                            if let Some(params) =
                                super::super::list_x::enhanced_barriers::two_pass_scratch_transition_params(
                                    *before,
                                    *after,
                                )
                            {
                                tr_specs.push((r, params));
                            } else {
                                can_enhance_tr = false;
                                break;
                            }
                        }
                    }
                    if force_all && can_enhance_tr && !tr_specs.is_empty() {
                        let gb =
                            super::super::list_x::enhanced_barriers::slot146_fallback_global_barrier(
                                direct,
                            );
                        if super::super::list_x::can_elide_subsumed_global_barrier(
                            this, &gb, direct,
                        ) {
                            if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                                list.as_raw(),
                                &tr_specs,
                            ) {
                                super::super::barrier_stats::note_uav_null_elided_clean(1);
                                enhanced_all_done = true;
                            }
                        } else if super::super::list_x::enhanced_barriers::emit_buffers_and_global_barrier(
                            list.as_raw(),
                            &tr_specs,
                            gb,
                        ) {
                            note_last_global_barrier(this, &gb);
                            enhanced_all_done = true;
                            enhanced_clear_uma = should_clear_uav_dirty_after_enhanced_barrier(
                                true,
                                super::super::list_x::enhanced_barriers::clears_uma_uav_dirty(
                                    &gb,
                                    direct,
                                ),
                            );
                            enhanced_clear_rt = should_clear_uav_dirty_after_enhanced_barrier(
                                true,
                                super::super::list_x::enhanced_barriers::clears_rt_ds_dirty(
                                    &gb,
                                    direct,
                                ),
                            );
                            enhanced_flushes_direct_bufs =
                                super::super::list_x::enhanced_barriers::flushes_uma_buffer_scopes(
                                    &gb,
                                    direct,
                                );
                        }
                    } else if !force_all && can_enhance_tr {
                        let mut enh_uavs: Vec<&ID3D12Resource> = Vec::with_capacity(held_uavs.len());
                        let mut leg_uavs: Vec<&ID3D12Resource> = Vec::new();
                        for r in &held_uavs {
                            if is_safe_enhanced_two_pass_buffer(r) {
                                enh_uavs.push(r);
                            } else {
                                leg_uavs.push(r);
                            }
                        }
                        if !enh_uavs.is_empty() || !tr_specs.is_empty() {
                            let mut specs = Vec::with_capacity(enh_uavs.len() + tr_specs.len());
                            for &r in &enh_uavs {
                                if records_raw != 0 && r.as_raw() as usize == records_raw {
                                    let params = if seen_compute_end {
                                        super::super::list_x::enhanced_barriers::two_pass_records_compute_to_mesh(direct)
                                    } else {
                                        super::super::list_x::enhanced_barriers::two_pass_records_mesh_to_compute(direct)
                                    };
                                    specs.push((r, params));
                                } else {
                                    specs.push((
                                        r,
                                        super::super::list_x::enhanced_barriers::two_pass_uav_buffer_params(direct),
                                    ));
                                }
                            }
                            specs.extend_from_slice(&tr_specs);
                            if super::super::list_x::enhanced_barriers::emit_buffer_barriers(
                                list.as_raw(),
                                &specs,
                            ) {
                                if !leg_uavs.is_empty() {
                                    super::super::barrier_stats::note_pc_barrier_batch(0, 0);
                                    emit_barrier_set(list, false, &leg_uavs, &[]);
                                }
                                if !held_uavs.is_empty() {
                                    super::super::barrier_stats::note_uav_scoped_two_pass();
                                    if !transitions.is_empty() {
                                        super::super::barrier_stats::note_uav_null_elided_scoped(1);
                                    }
                                }
                                enhanced_all_done = true;
                            }
                        }
                    } else if !force_all
                        && !tp_buf_enabled
                        && transitions.is_empty()
                        && !held_uavs.is_empty()
                        && records_raw != 0
                    {
                        let mut has_records = false;
                        let mut other_uavs: Vec<&ID3D12Resource> = Vec::new();
                        for r in &held_uavs {
                            if r.as_raw() as usize == records_raw
                                && is_safe_enhanced_two_pass_buffer(r)
                            {
                                has_records = true;
                            } else {
                                other_uavs.push(r);
                            }
                        }
                        if has_records
                            && super::super::list_x::enhanced_barriers::emit_global_barrier(
                                list.as_raw(),
                                super::super::list_x::enhanced_barriers::two_pass_records_global_barrier(),
                            )
                        {
                            if !other_uavs.is_empty() {
                                super::super::barrier_stats::note_pc_barrier_batch(0, 0);
                                emit_barrier_set(list, false, &other_uavs, &[]);
                                super::super::barrier_stats::note_uav_scoped_two_pass();
                            }
                            enhanced_all_done = true;
                        }
                    }
                }
                if enhanced_all_done {
                    if enhanced_clear_rt {
                        clear_rt_ds_dirty(this);
                    }
                    if enhanced_clear_uma {
                        clear_uma_uav_dirty(this);
                    }
                    if enhanced_flushes_direct_bufs {
                        super::super::list_x::clear_pending_direct_console_buf_write(this);
                    }
                    continue;
                }

                let (mut enhanced_handled, mut elided_global) = (false, false);
                if force_all {
                    if super::super::list_x::enhanced_barriers::enabled() {
                        let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);
                        let gb =
                            super::super::list_x::enhanced_barriers::slot146_fallback_global_barrier(
                                direct,
                            );
                        if super::super::list_x::can_elide_subsumed_global_barrier(
                            this, &gb, direct,
                        ) {
                            super::super::barrier_stats::note_uav_null_elided_clean(1);
                            elided_global = true;
                        } else if super::super::list_x::enhanced_barriers::emit_global_barrier(
                            list.as_raw(),
                            gb,
                        ) {
                            note_last_global_barrier(this, &gb);
                            enhanced_handled = true;
                        }
                    }
                    if !elided_global
                        && !enhanced_handled
                        && super::super::barrier_stats::elide_clean_uav_barriers_enabled()
                        && !is_uma_uav_dirty(this)
                        && !super::super::list_x::has_pending_direct_console_buf_write(this)
                    {
                        super::super::barrier_stats::note_uav_null_elided_clean(1);
                        elided_global = true;
                    }
                }
                let legacy_all = force_all && !enhanced_handled && !elided_global;
                if legacy_all {
                    super::super::barrier_stats::note_uav_null(super::super::barrier_stats::UavNullOrigin::ScaledArgs);
                } else if !force_all && !held_uavs.is_empty() {
                    super::super::barrier_stats::note_uav_scoped_two_pass();
                    if !transitions.is_empty() {
                        super::super::barrier_stats::note_uav_null_elided_scoped(1);
                    }
                }
                let uav_refs: Vec<&ID3D12Resource> = held_uavs.iter().collect();
                if legacy_all || !uav_refs.is_empty() || !t.is_empty() {
                    super::super::barrier_stats::note_pc_barrier_batch(t.len() as u64, 0);
                    emit_barrier_set(list, legacy_all, &uav_refs, &t);
                }
                if legacy_all {
                    clear_after_legacy_uav_barrier(this);
                    super::super::list_x::clear_pending_direct_console_buf_write(this);
                } else if enhanced_handled {
                    clear_uma_uav_dirty(this);
                    super::super::list_x::clear_pending_direct_console_buf_write(this);
                }
            }
            Cmd::ComputeRs(r) => {
                invalidate_pc_root_cache(this, false);
                super::super::real::native_set_compute_root_signature(this, *r);
            }
            Cmd::GraphicsRs(r) => {
                invalidate_pc_root_cache(this, true);
                super::super::real::native_set_graphics_root_signature(this, *r);
            }
            Cmd::Pso(p) => {
                super::super::real::native_set_pipeline_state(this, *p);
                set_pc_bound_pso_if_present(this, 0);
            }
            Cmd::ComputeView(slot, va) => {
                super::super::real::native_set_compute_root_uav(this, *slot, *va);
            }
            Cmd::GraphicsView(slot, va) => {
                super::super::real::native_set_graphics_root_uav(this, *slot, *va);
            }
            Cmd::Dispatch(n) => {
                // UCL's internal `SCALE_ARGS_HLSL` argument-rewrite dispatches write ONLY to
                // UCL-private `block` (immediately transitioned `UAV -> INDIRECT_ARGUMENT` by
                // Barrier 2); every title Pass-1 / Pass-2 dispatch (which may write arbitrary UMA
                // UAVs) still marks `uav_dirty`.
                if !in_rewrite_phase {
                    mark_uav_dirty(this);
                }
                super::super::real::native_dispatch(this, *n, 1, 1);
            }
            Cmd::DispatchMesh([x, y, z]) => {
                mark_rt_ds_dirty(this);
                super::super::real::native_dispatch_mesh(this, *x, *y, *z);
            }
            Cmd::Indirect { sig, max, buf, at, graphics } => {
                if *graphics {
                    mark_rt_ds_dirty(this);
                } else {
                    mark_uav_dirty(this);
                }
                if let Some((serial, rec_ptr, rec_id, rec_bytes, rec_shared)) = ei_ctx {
                    let matched = draws.iter().find_map(|d| match d.snap.work {
                        DeferredWork::Indirect { rewrite, block, sig: mesh_sig, compute_at, mesh_at, .. }
                            if block == *buf && (compute_at == *at || mesh_at == *at) =>
                        {
                            Some((
                                "deferred",
                                rewrite,
                                mesh_sig,
                                mesh_at.saturating_sub(compute_at),
                                d.snap.compute.map_or(0, |c| c.views[1]),
                            ))
                        }
                        DeferredWork::DirectMeshIndirect { rewrite, block, sig: mesh_sig, max: dm_max, mesh_at, .. }
                            if block == *buf && mesh_at == *at =>
                        {
                            let stride = indirect_signature(mesh_sig).record_stride() as u64;
                            Some((
                                "deferred direct-mesh",
                                rewrite,
                                mesh_sig,
                                stride.saturating_mul(dm_max as u64),
                                0,
                            ))
                        }
                        _ => None,
                    });
                    let (kind, stride, types, rec_va, consts_va, fb_va, src_va, count_va) = match matched {
                        Some((kind, rewrite, mesh_sig, stride, rec_va)) => {
                            let consts = rewrite.views[0].1;
                            let fb = if rewrite.views[1].1 != consts { rewrite.views[1].1 } else { 0 };
                            let src = rewrite.views[2].1;
                            let cnt = if rewrite.views[4].1 != consts { rewrite.views[4].1 } else { 0 };
                            (kind, stride, indirect_signature(mesh_sig).arg_types(), rec_va, consts, fb, src, cnt)
                        }
                        None => ("deferred", 0, indirect_signature(*sig).arg_types(), 0, 0, 0, 0, 0),
                    };
                    let scratch_va = res(*buf).map_or(0, |r| r.GetGPUVirtualAddress().saturating_add(*at));
                    let rec_ref = if rec_va != 0 {
                        super::super::dred::BufRef {
                            ptr: rec_ptr,
                            id: rec_id,
                            va: rec_va,
                            len: rec_bytes,
                            shared: rec_shared,
                        }
                    } else {
                        super::super::dred::BufRef::default()
                    };
                    super::super::dred::note_indirect(
                        this,
                        super::super::dred::EiNote {
                            kind,
                            at: crate::log::uptime(),
                            serial,
                            sig: *sig,
                            stride: stride as u32,
                            types,
                            max: *max,
                            k: 0,
                            args: super::super::dred::BufRef::default(),
                            count: super::super::dred::BufRef::default(),
                            scratch: super::super::dred::BufRef {
                                ptr: *buf,
                                id: holder_id(*buf),
                                va: scratch_va,
                                len: stride,
                                shared: false,
                            },
                            records: rec_ref,
                            src_va,
                            count_va,
                            consts_va,
                            fb_va,
                            addr: Vec::new(),
                            cpu_stale: false,
                            probe: None,
                            ..Default::default()
                        },
                    );
                }
                super::super::real::native_execute_indirect(this, *sig, *max, *buf, *at, 0, 0);
            }
            Cmd::Bind(p) => {
                let (pso, resolution) = next_bind.next().copied().unwrap_or((*p, None));
                debug_assert_eq!(pso, *p);
                replay_pipeline_bind(this, pso, resolution);
            }
            Cmd::StencilRef(r) => super::super::list_x::apply_stencil_ref(this, *r),
            Cmd::Topology(t) => super::super::list_x::apply_topology(this, *t),
            Cmd::Scissors(r) => super::super::list_x::apply_scissors(this, r),
            Cmd::Viewports(vp) => super::super::list_x::apply_viewports(this, vp),
            Cmd::BlendFactor(b) => super::super::list_x::apply_blend_factor(this, *b),
            Cmd::DepthBounds(min, max) => super::super::list_x::apply_depth_bounds(this, f32::from_bits(*min), f32::from_bits(*max)),
            Cmd::DepthBias(a, b, c) => super::super::list_x::apply_depth_bias(this, f32::from_bits(*a), f32::from_bits(*b), f32::from_bits(*c)),
            Cmd::TimesBegin(None) => super::super::gpu_times::before(this, 0, super::super::gpu_times::Kind::MeshBatch, [draws.len() as u32, 0, 0], false),
            Cmd::TimesBegin(Some(d)) => {
                let d = &draws[*d];
                let indirect = d.snap.work.is_indirect();
                let kind = if d.snap.work.is_direct_mesh() {
                    super::super::gpu_times::Kind::DirectMesh
                } else {
                    super::super::gpu_times::Kind::Mesh(d.kind)
                };
                super::super::gpu_times::before(this, d.snap.mesh.pso, kind, d.size, indirect);
            }
            Cmd::TimesEnd => {
                seen_compute_end = true;
                super::super::gpu_times::after(this);
            }
        }
    }
}

/// The deferred draws of the list `this`, recorded now (`batch_commands`), for `why`; nothing
/// when it has none.
pub(in crate::hle::d3d12x) unsafe fn flush_two_pass(this: *mut c_void, why: RunEnd) {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        if why != RunEnd::Full {
            clear_chain_synced(this);
        }
        return;
    }
    unmark_deferring(this);
    let dred_ei = super::super::dred::dred_ei();
    let (items, records, open, serial, ei_ctx) = with(this, |s| {
        let (rec, is_shared) = match (&s.batch_buf, &s.shared) {
            (Some(b), _) => (Some(b.res.clone()), false),
            (None, Some(sh)) => (Some(sh.buf.res.clone()), true),
            (None, None) => (None, false),
        };
        let ctx = dred_ei.then(|| {
            let (ptr, id, bytes) = match (&s.batch_buf, &s.shared) {
                (Some(b), _) => (b.res.as_raw() as usize, b.id, b.bytes),
                (None, Some(sh)) => (sh.buf.res.as_raw() as usize, sh.buf.id, sh.buf.bytes),
                (None, None) => (0, 0, 0),
            };
            (s.serial, ptr, id, bytes, is_shared)
        });
        let open = s.batch_open || (is_shared && s.record_open.is_some());
        s.deferred_draw_count = 0;
        s.deferred_has_two_pass = false;
        (std::mem::take(&mut s.deferred), rec, open, s.serial, ctx)
    });
    let inherited_chain_sync = take_chain_synced(this, serial);
    let draws: Vec<&DeferredDraw> = items.iter().filter_map(|i| if let RunItem::Draw(d) = i { Some(d) } else { None }).collect();
    if draws.is_empty() {
        // (queued state sets only: as they would have gone)
        for i in &items {
            match i {
                RunItem::Bind { pso, resolution, .. } => replay_pipeline_bind(this, *pso, resolution.as_ref()),
                RunItem::StencilRef(r) => super::super::list_x::apply_stencil_ref(this, *r),
                RunItem::Topology(t) => super::super::list_x::apply_topology(this, *t),
                RunItem::Scissors(r) => super::super::list_x::apply_scissors(this, r),
                RunItem::Viewports(vp) => super::super::list_x::apply_viewports(this, vp),
                RunItem::BlendFactor(b) => super::super::list_x::apply_blend_factor(this, *b),
                RunItem::DepthBounds(min, max) => super::super::list_x::apply_depth_bounds(this, f32::from_bits(*min), f32::from_bits(*max)),
                RunItem::DepthBias(a, b, c) => super::super::list_x::apply_depth_bias(this, f32::from_bits(*a), f32::from_bits(*b), f32::from_bits(*c)),
                RunItem::Draw(_) => {}
            }
        }
        return;
    }
    let has_two_pass = draws.iter().any(|d| d.snap.work.is_two_pass());
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else { return };
    if has_two_pass && records.is_none() {
        return;
    }
    RUN_ENDS[run_end_index(why)].fetch_add(1, Ordering::Relaxed);
    let steps: Vec<Step> = items.iter().map(RunItem::step).collect();
    let records_raw = if has_two_pass {
        records.as_ref().map_or(0, |r| r.as_raw() as usize)
    } else {
        0
    };
    let effective_open = has_two_pass && open;
    let enhanced_on = super::super::list_x::enhanced_barriers::enabled();
    let scoped_indirect_on = super::super::barrier_stats::scoped_indirect_barriers_enabled();
    let has_indirect = draws.iter().any(|d| d.snap.work.is_indirect());
    let pre_batch_uav_dirty = is_uma_uav_dirty(this);
    let records_enhanced_safe = has_two_pass
        && records.as_ref().is_some_and(|r| is_safe_enhanced_two_pass_buffer(r));
    let blocks_enhanced_safe = draws.iter().all(|d| match d.snap.work.rewrite_block() {
        Some((_, block, _)) => {
            let p = block as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&p)
                .is_some_and(|r| is_safe_enhanced_two_pass_buffer(r))
        }
        None => true,
    });
    let use_chain_scoped = has_two_pass
        && can_use_full_chain_scoped_barrier(
            inherited_chain_sync,
            effective_open,
            enhanced_on,
            scoped_indirect_on,
            dred_ei,
            has_indirect,
            pre_batch_uav_dirty,
        )
        && records_enhanced_safe
        && blocks_enhanced_safe;
    let (uav_dirty, retain_scoped, scoped_raws) = if use_chain_scoped {
        (false, Vec::new(), Some(vec![records_raw]))
    } else {
        let (ret, raws) = probe_batch_indirect_uavs(this, &draws, records_raw, effective_open);
        (pre_batch_uav_dirty, ret, raws)
    };
    let cmds = batch_commands_with(&steps, records_raw, effective_open, uav_dirty, scoped_raws.as_deref());
    let binds: Vec<(usize, Option<&super::super::pso_async::PipelineResolution>)> =
        items.iter().filter_map(|i| if let RunItem::Bind { pso, resolution, .. } = i { Some((*pso, resolution.as_ref())) } else { None }).collect();
    emit_commands_with_records(this, list, &cmds, &draws, &binds, ei_ctx, records_raw);
    let batch_had_global_sync =
        inherited_chain_sync || cmds.iter().any(|c| matches!(c, Cmd::Barriers { all: true, .. }));
    if has_two_pass
        && why == RunEnd::Full
        && batch_had_global_sync
        && enhanced_on
        && scoped_indirect_on
        && !dred_ei
        && !is_uma_uav_dirty(this)
        && records_enhanced_safe
    {
        set_chain_synced(this, serial);
    }
    if !retain_scoped.is_empty() {
        // Keep any non-UMA-window console buffers named by Barrier 1 alive on the command list
        // through GPU execution/reset so the GPU never observes a destroyed ID3D12Resource.
        super::super::list_x::retain_depth_uav_resources(this as usize, retain_scoped);
    }
    with(this, |s| {
        s.pc_bound_pso = 0;
        s.pc_bound_derived_for_base = 0;
        if has_two_pass {
            (s.batch_used, s.batch_open) = (0, true);
            if s.batch_buf.is_none() && s.shared.is_some() {
                s.record_open = Some(WHOLE);
            }
        }
    });
    for d in &draws {
        mesh_work(this, super::super::targets::RAN);
        let (what, size) = match d.snap.work {
            DeferredWork::Mesh { .. } => (super::super::gpu_watchdog::MESH, [d.size[0].saturating_mul(d.size[1]).saturating_mul(d.size[2]), 0, 0]),
            DeferredWork::Indirect { .. } => (super::super::gpu_watchdog::INDIRECT_MESH, [1, 0, 0]),
            DeferredWork::DirectMesh { .. } => (super::super::gpu_watchdog::DIRECT_MESH, d.size),
            DeferredWork::DirectMeshIndirect { max, .. } => (super::super::gpu_watchdog::INDIRECT_DIRECT_MESH, [max, 0, 0]),
        };
        super::super::gpu_watchdog::note(d.raw_pso, what, size);
        count(DRAWS);
    }
    static RUNS: AtomicU64 = AtomicU64::new(0);
    static DRAWN: AtomicU64 = AtomicU64::new(0);
    let n = RUNS.fetch_add(1, Ordering::Relaxed) + 1;
    let drawn = DRAWN.fetch_add(draws.len() as u64, Ordering::Relaxed) + draws.len() as u64;
    if n <= 8 || n.is_power_of_two() {
        let binds = items.len() - draws.len();
        crate::xlog_info!("D3D12.X: deferred two-pass draws: run #{n} of {} with {binds} pipeline sets ({drawn} in all, {:.1} a run); runs ended by: {}", draws.len(), drawn as f64 / n as f64, run_ends_text(8));
    }
}

/// A region of `region` bytes in the batch record buffer of `this` for the next deferred draw
/// (the run so far is recorded first when it does not fit): its GPU address. Prefers the single
/// device-shared two-pass record buffer (`shared_batch_records_for`) on single-direct-queue titles
/// so 40+ concurrent direct lists share one 64 MiB buffer instead of allocating 2+ GiB of private
/// buffers; falls back to a private per-list `batch_buf` only when sharing is disabled or a second
/// direct queue is detected.
unsafe fn batch_region(this: *mut c_void, region: u64) -> Result<u64, String> {
    let bytes = batch_records_bytes();
    let has_buf = with(this, |s| {
        s.batch_buf.is_some() || s.shared.as_ref().is_some_and(|sh| sh.buf.bytes >= region)
    });
    if !has_buf {
        let used_shared = shared_batch_records_for(this, bytes)
            .is_some_and(|sh| sh.buf.bytes >= region);
        if !used_shared {
            let dev = super::super::real::list_device(this).ok_or("no device for two-pass buffer")?;
            let total_cap = two_pass_cap();
            let rec_cap = record_cap(total_cap);
            let buf = match take_free(dev.as_raw() as usize, bytes, bytes) {
                Some(b) => b,
                // Reserve `total_cap - rec_cap` for indirect-argument scratch blocks just like
                // `records_for` and `shared_records_for`, instead of refusing at half budget.
                None => TwoPassBuf::try_make_with_cap(&dev, bytes, "two-pass batch records", rec_cap)?
                    .ok_or_else(|| "the two-pass buffers alive are at their record cap".to_string())?,
            };
            let dred_ei = super::super::dred::dred_ei();
            let (raw, id, buf_bytes, va) = if dred_ei {
                (buf.res.as_raw() as usize, buf.id, buf.bytes, buf.res.GetGPUVirtualAddress())
            } else {
                (0, 0, 0, 0)
            };
            let taken = with(this, |s| {
                mark_two_pass_tracking(this, &mut s.res_untracked);
                (s.batch_buf, s.batch_used, s.batch_open) = (Some(buf), 0, false);
                dred_ei.then(|| (swap_hold(raw, id, buf_bytes, va, this as usize, s.serial), s.serial))
            });
            if let Some((prev, serial)) = taken {
                finish_take(prev, this as usize, serial);
            }
            track_two_pass_list(this as usize);
        }
    }
    let (used, cap) = with(this, |s| {
        let cap = s
            .batch_buf
            .as_ref()
            .map(|b| b.bytes)
            .or_else(|| s.shared.as_ref().map(|sh| sh.buf.bytes))
            .unwrap_or(0);
        (s.batch_used, cap)
    });
    let at = match batch_place(used, region, cap) {
        Some(at) => at,
        None => {
            flush_two_pass(this, RunEnd::Full);
            0
        }
    };
    if at + region > cap {
        return Err("its records are more than the batch record buffer".into());
    }
    let va = with(this, |s| {
        s.batch_used = at + region;
        s.batch_buf
            .as_ref()
            .map(|b| b.res.GetGPUVirtualAddress())
            .or_else(|| s.shared.as_ref().map(|sh| sh.va))
    });
    va.map(|va| va + at).ok_or_else(|| "no batch record buffer".into())
}

/// Queue `OMSetStencilRef` into the list's deferred two-pass run when deferring, so it replays
/// in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_stencil_ref(this: *mut c_void, r: u32) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    with(this, |s| s.deferred.push(RunItem::StencilRef(r)));
    true
}

/// Queue `IASetPrimitiveTopology` into the list's deferred two-pass run when deferring, so it
/// replays in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_topology(this: *mut c_void, t: u32) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    with(this, |s| s.deferred.push(RunItem::Topology(t)));
    true
}

/// Queue `RSSetScissorRects` into the list's deferred two-pass run when deferring, so it
/// replays in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_scissors(this: *mut c_void, rects: &[windows::Win32::Foundation::RECT]) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    let queued: Vec<[i32; 4]> = rects.iter().map(|r| [r.left, r.top, r.right, r.bottom]).collect();
    with(this, |s| s.deferred.push(RunItem::Scissors(queued)));
    true
}

/// Queue `RSSetViewports` into the list's deferred two-pass run when deferring, so it
/// replays in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_viewports(this: *mut c_void, viewports: &[D3D12_VIEWPORT]) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    let queued: Vec<[u32; 6]> = viewports
        .iter()
        .map(|vp| [vp.TopLeftX.to_bits(), vp.TopLeftY.to_bits(), vp.Width.to_bits(), vp.Height.to_bits(), vp.MinDepth.to_bits(), vp.MaxDepth.to_bits()])
        .collect();
    with(this, |s| s.deferred.push(RunItem::Viewports(queued)));
    true
}

/// Queue `OMSetBlendFactor` into the list's deferred two-pass run when deferring, so it
/// replays in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_blend_factor(this: *mut c_void, factor: Option<[u32; 4]>) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    with(this, |s| s.deferred.push(RunItem::BlendFactor(factor)));
    true
}

/// Queue `OMSetDepthBounds` into the list's deferred two-pass run when deferring, so it
/// replays in title order between mesh passes instead of flushing the batch.
pub(in crate::hle::d3d12x) unsafe fn queue_depth_bounds(this: *mut c_void, min: f32, max: f32) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    with(this, |s| s.deferred.push(RunItem::DepthBounds(min.to_bits(), max.to_bits())));
    true
}

/// Queue `RSSetDepthBiasX` into the list's deferred two-pass run when deferring with native
/// dynamic depth bias supported for the list's latest tracked PSO; otherwise flushes the run
/// first so patched-PSO fallback cannot race with deferred `Cmd::Pso` replay.
pub(in crate::hle::d3d12x) unsafe fn queue_depth_bias(
    this: *mut c_void,
    depth_bias: f32,
    depth_bias_clamp: f32,
    slope_scaled_depth_bias: f32,
    supports_native: impl FnOnce(usize) -> bool,
) -> bool {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 || !DEFERRING.contains(this as usize) {
        return false;
    }
    let tracked_pso = with(this, |s| s.pso);
    if supports_native(tracked_pso) {
        with(this, |s| {
            s.deferred.push(RunItem::DepthBias(
                depth_bias.to_bits(),
                depth_bias_clamp.to_bits(),
                slope_scaled_depth_bias.to_bits(),
            ))
        });
        true
    } else {
        let slot = if super::super::real::QUEUE_SHIFTED.load(Ordering::Acquire) { 96 } else { 94 };
        flush_two_pass(this, RunEnd::Call(slot));
        false
    }
}

/// `draw` deferred on `this`; the run is recorded when it reaches `batch_most_for(has_two_pass)`.
unsafe fn push_deferred(this: *mut c_void, draw: DeferredDraw) {
    let is_tp = draw.snap.work.is_two_pass();
    let (n, has_two_pass) = with(this, |s| {
        s.deferred.push(RunItem::Draw(draw));
        s.deferred_draw_count += 1;
        s.deferred_has_two_pass |= is_tp;
        (s.deferred_draw_count, s.deferred_has_two_pass)
    });
    mark_deferring(this);
    if n >= batch_most_for(has_two_pass) {
        flush_two_pass(this, RunEnd::Most);
    }
}

/// What SetPipelineState does on a list: with no deferred draws, what it always did; with them,
/// a two-pass pipeline goes into the run (`RunItem::Bind`) and any other records the run first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OnPipeline {
    Bind,
    Queue,
    FlushThenBind,
}

pub(super) fn on_pipeline(deferring: bool, two_pass: bool) -> OnPipeline {
    match (deferring, two_pass) {
        (false, _) => OnPipeline::Bind,
        (true, true) => OnPipeline::Queue,
        (true, false) => OnPipeline::FlushThenBind,
    }
}

/// A two-pass DispatchMesh of `dims` groups with `tp` (`pso`: its mesh pass's pipeline) deferred
/// on `this` (`UCL_TWO_PASS_BATCH=2`). False: not deferred – the caller records the run so far
/// and this draw at once, as without.
pub(super) unsafe fn defer_dispatch_mesh(this: *mut c_void, tp: &Arc<super::super::real::TwoPassPso>, pso: usize, raw_pso: usize, dims: [u32; 3]) -> bool {
    let groups = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
    let record_bytes = tp.record.record_dwords() as u64 * 4;
    let region = batch_region_bytes((groups as u64).saturating_mul(record_bytes));
    let ty = super::super::list_x::tracked_list_type(this);
    if groups == 0 || defer_check(true, ty, super::super::capture::on(), 1, region, batch_records_bytes()).is_err() {
        return false;
    }
    // (as many groups as the draw alone would have: its region holds them all)
    let n = groups.min(record_groups(region, record_bytes, tp.mesh_groups_per_record));
    if n == 0 {
        return false;
    }
    let Ok(records) = batch_region(this, region) else {
        clear_chain_synced(this);
        return false;
    };
    let Ok((compute, mesh)) = prepare_two_pass_pair(this, pso, tp, records) else {
        clear_chain_synced(this);
        return false;
    };
    let mesh_held = held_pso(mesh.pso);
    let work = DeferredWork::Mesh { groups: n, mesh_groups: n * tp.mesh_groups_per_record };
    push_deferred(this, DeferredDraw { snap: DrawSnap { compute: Some(compute), mesh, work }, _tp: Some(tp.clone()), _mesh_pso: mesh_held, _block: None, raw_pso, kind: tp.kind, size: dims, indirect_input: None });
    true
}

/// A direct 1-pass `ms_6_6` `DispatchMesh` deferred into an active batch run (`UCL_TWO_PASS_BATCH=2`)
/// so interleaved direct mesh draws do not shatter active deferred runs.
pub(super) unsafe fn defer_direct_mesh(
    this: *mut c_void,
    pso: usize,
    raw_pso: usize,
    pc_dims: [u32; 3],
    dims_io: Option<[u32; 3]>,
    title_dims: [u32; 3],
) -> bool {
    let ty = super::super::list_x::tracked_list_type(this);
    if pc_dims[0] == 0
        || defer_check_direct_mesh(true, ty, super::super::capture::on(), 1).is_err()
    {
        return false;
    }
    let effective_pso = if quad_sample_mask_active(this) {
        super::super::real::quad_mask_variant::resolve_graphics_or_base(pso)
    } else {
        pso
    };
    let Ok(mesh) = prepare_direct_mesh_stage(this, effective_pso, dims_io) else {
        clear_chain_synced(this);
        return false;
    };
    let work = DeferredWork::DirectMesh { dims: pc_dims };
    push_deferred(
        this,
        DeferredDraw {
            snap: DrawSnap { compute: None, mesh, work },
            _tp: None,
            _mesh_pso: held_pso(effective_pso),
            _block: None,
            raw_pso,
            kind: "DM",
            size: title_dims,
            indirect_input: None,
        },
    );
    true
}

/// A direct 1-pass `ms_6_6` `ExecuteIndirect` of `max >= 1` commands deferred into the list's
/// unified batch run (`UCL_TWO_PASS_BATCH=2`). Never allocates a two-pass record buffer.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn defer_direct_mesh_indirect(
    this: *mut c_void,
    pso: usize,
    raw_pso: usize,
    sig: usize,
    msig: DispatchMeshSig,
    max: u32,
    src: usize,
    count: Option<usize>,
) -> bool {
    let ty = super::super::list_x::tracked_list_type(this);
    if defer_check_direct_mesh(true, ty, super::super::capture::on(), max).is_err() {
        return false;
    }
    let effective_pso = if quad_sample_mask_active(this) {
        super::super::real::quad_mask_variant::resolve_graphics_or_base(pso)
    } else {
        pso
    };
    let Ok(mesh) = prepare_direct_mesh_stage(this, effective_pso, None) else {
        clear_chain_synced(this);
        return false;
    };
    let Ok((rewrite, block, at, _scale)) = prepare_scaled_args(
        this,
        src,
        count,
        max,
        msig.byte_stride,
        msig.mesh_offset,
        1,
        65_535,
        0,
        None,
        0,
    ) else {
        clear_chain_synced(this);
        return false;
    };
    // Snapshot `before` and flip `scratch_in_args = true` ONLY after all fallible steps succeed.
    let dred_ei = super::super::dred::dred_ei();
    let block_raw = block.as_raw() as usize;
    let before = scratch_state(with(this, |s| {
        if dred_ei {
            push_ei_ref(&mut s.ei_refs, block_raw);
        }
        std::mem::replace(&mut s.scratch_in_args, true)
    }));
    let commands = (max as u64).saturating_mul(msig.byte_stride as u64);
    let work = DeferredWork::DirectMeshIndirect {
        rewrite,
        block: block_raw,
        before,
        sig,
        max,
        mesh_at: at + commands,
    };
    push_deferred(
        this,
        DeferredDraw {
            snap: DrawSnap { compute: None, mesh, work },
            _tp: None,
            _mesh_pso: held_pso(effective_pso),
            _block: Some(block),
            raw_pso,
            kind: "DM",
            size: [max, 0, 0],
            indirect_input: Some((src, (commands as usize).max(4), count)),
        },
    );
    true
}

// Optional headroom for abrupt changes in visibility. Keep the existing batch, record
// and dispatch caps.
pub(super) fn indirect_slice_floor(need: u64, record: u64, split: u32, batch: u64, mb: u64) -> u64 {
    let limit = indirect_record_need(record, split).min(batch);
    need.max((mb.min(32) << 20).min(limit))
}

/// Default `UCL_BATCH_INDIRECT_MIN_MB` slice floor when unset (strictly monotonic and clamp-free
/// across all record sizes and hints):
/// - `0` for smaller `< 32 MiB` batch buffers so `BATCH_INDIRECT_MIN` applies;
/// - `4` MiB for small-record (`< 4096 B`) draws with any known hint (including frustum-culled
///   `Some(0)`, where `4 MiB` already holds `>= 1,024` groups and packs 16 draws per 64 MiB batch);
/// - `16` MiB for all cold (`None`) draws and all large-record (`>= 4096 B`) draws regardless of
///   hint, preserving clamp-free headroom across `0 -> 803` (e.g. `11,520 B` -> `1,456` groups)
///   and `16 -> 682` (e.g. `21,008 B` -> `798` groups) visibility jumps.
/// Any explicit numeric `UCL_BATCH_INDIRECT_MIN_MB` env value (including `0`) overrides the default.
#[inline]
pub(super) const fn default_batch_indirect_min_mb_for(
    override_mb: Option<u64>,
    batch_cap: u64,
    record_bytes: u64,
    hint: Option<u32>,
) -> u64 {
    if let Some(v) = override_mb {
        return v;
    }
    if batch_cap < (32 << 20) {
        return 0;
    }
    if record_bytes < super::indirect_feedback::LARGE_RECORD_THRESHOLD {
        return match hint {
            Some(_) => 4,
            None => 16,
        };
    }
    16
}

#[inline]
pub(super) fn parse_batch_indirect_min_mb_override(raw: Option<&str>) -> Option<u64> {
    raw.and_then(|v| v.trim().parse::<u64>().ok())
}

#[cfg(test)]
#[inline]
fn parse_batch_indirect_min_mb(
    raw: Option<&str>,
    batch_cap: u64,
    record_bytes: u64,
    hint: Option<u32>,
) -> u64 {
    default_batch_indirect_min_mb_for(parse_batch_indirect_min_mb_override(raw), batch_cap, record_bytes, hint)
}

#[cfg(test)]
#[test]
fn slice_floor_covers_modest_spikes_and_preserves_caps() {
    let mib = 1u64 << 20;
    let floor = |record, mb| indirect_slice_floor(8 * mib, record, 1, 32 * mib, mb);
    assert_eq!(floor(21008, 0), 8 * mib);
    assert_eq!(floor(21008, 16) / 21008, 798);
    assert_eq!(floor(33296, 16) / 33296, 503);
    assert_eq!(floor(33296, 64) / 33296, 1007);
    assert_eq!(floor(12816, u64::MAX) / 12816, 2618);
    assert_eq!(indirect_slice_floor(mib, 21008, 1, 4 * mib, 16), 4 * mib);
    assert_eq!(indirect_slice_floor(256, 256, 65535, 32 * mib, 16), 256);
    assert_eq!(indirect_slice_floor(22 * mib, 21008, 1, 32 * mib, 16), 22 * mib);

    // Default floor is strictly monotonic and clamp-free across all record sizes: 16 MiB for all
    // cold `None` draws and all large `>= 4096 B` records regardless of hint (covering 0 -> 803
    // even at 11,520 B and 16 -> 682 at 21,008 B), 4 MiB for small `< 4096 B` records with any
    // hint (>= 1,024 groups), 0 for tiny batch buffers, honoring explicit overrides.
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 21_008, None), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 2_048, None), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 21_008, Some(0)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 21_008, Some(16)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 18_960, Some(138)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 11_520, Some(0)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 6_672, Some(0)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 6_672, Some(80)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 4_096, Some(16)), 16);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 2_048, Some(0)), 4);
    assert_eq!(parse_batch_indirect_min_mb(None, 64 * mib, 2_048, Some(16)), 4);
    assert_eq!(parse_batch_indirect_min_mb(None, 32 * mib, 2_048, Some(16)), 4);
    assert_eq!(parse_batch_indirect_min_mb(None, 16 * mib, 21_008, Some(0)), 0);
    assert_eq!(parse_batch_indirect_min_mb(Some("0"), 64 * mib, 21_008, Some(0)), 0);
    assert_eq!(parse_batch_indirect_min_mb(Some("8"), 64 * mib, 2_048, Some(16)), 8);
    assert_eq!(parse_batch_indirect_min_mb(Some("bad"), 64 * mib, 21_008, Some(0)), 16);

    // Zero -> 803 and warm small (16) -> 682 visibility jumps must stay 1-slice with 0 dropped
    // groups across small, mid, and very-large record sizes.
    for batch_cap in [64 * mib, 32 * mib] {
        for (record_bytes, hint, burst) in [
            (2_048u64, Some(0u32), 803u32),
            (4_095, Some(0), 803),
            (4_096, Some(0), 803),
            (6_672, Some(0), 803),
            (11_520, Some(0), 803),
            (11_520, Some(16), 803),
            (21_008, Some(0), 682),
            (21_008, Some(16), 682),
        ] {
            let mb = parse_batch_indirect_min_mb(None, batch_cap, record_bytes, hint);
            let (reg, sl) = plan_batch_indirect_slices_proactive(record_bytes, 1, hint, batch_cap, mb, true);
            assert_eq!(sl, 1);
            let cap = record_groups(reg, record_bytes, 1);
            assert!(
                cap >= burst,
                "record={record_bytes} hint={hint:?} burst={burst} clamped at cap={cap} (mb={mb})"
            );
        }
    }

    // Small-record (`< 4096 B`) active and frustum-culled indirect draws pack tightly at 4 MiB (16 draws per 64 MiB batch).
    let (small_reg, small_sl) =
        plan_batch_indirect_slices_proactive(2_048, 1, Some(16), 64 * mib, 4, true);
    assert_eq!((small_reg, small_sl), (4 * mib, 1));

    // Verify all 6 observed early burst cases stay 1-slice with 0 clamps inside 64 MiB & 32 MiB.
    for batch_cap in [64 * mib, 32 * mib] {
        for (record_bytes, hint, raw_n) in [
            (6_672u64, Some(80u32), 803u32),
            (18_960, Some(138), 596),
            (14_864, Some(141), 809),
            (12_816, Some(163), 804),
            (23_056, Some(90), 374),
            (21_008, Some(99), 438),
        ] {
            let mb = parse_batch_indirect_min_mb(None, batch_cap, record_bytes, hint);
            let (region, slices) =
                plan_batch_indirect_slices_proactive(record_bytes, 1, hint, batch_cap, mb, true);
            assert_eq!(slices, 1);
            assert!(region <= batch_cap, "slice must fit inside existing shared batch buffer");
            let cap = record_groups(region, record_bytes, 1);
            assert!(
                cap >= raw_n,
                "default floor must cover raw_n={raw_n} for record_bytes={record_bytes} (got cap={cap}, region={region})"
            );
        }
    }
}

#[cfg(test)]
#[test]
fn full_chain_scoped_barrier_gate_and_serial_tracking_fail_closed() {
    // Only true when ALL 7 preconditions hold (specifically `!has_indirect && !uav_dirty`).
    assert!(can_use_full_chain_scoped_barrier(true, true, true, true, false, false, false));
    assert!(!can_use_full_chain_scoped_barrier(false, true, true, true, false, false, false));
    assert!(!can_use_full_chain_scoped_barrier(true, false, true, true, false, false, false));
    assert!(!can_use_full_chain_scoped_barrier(true, true, false, true, false, false, false));
    assert!(!can_use_full_chain_scoped_barrier(true, true, true, false, false, false, false));
    assert!(!can_use_full_chain_scoped_barrier(true, true, true, true, true, false, false));
    assert!(
        !can_use_full_chain_scoped_barrier(true, true, true, true, false, true, false),
        "CHAIN_SYNCED must fail closed whenever the batch contains any ExecuteIndirect draw"
    );
    assert!(
        !can_use_full_chain_scoped_barrier(true, true, true, true, false, false, true),
        "CHAIN_SYNCED must fail closed whenever prior draws/passes left uav_dirty == true"
    );

    // `clear_uma_uav_dirty` after Enhanced Barriers runs for `all == true` + queue-legal
    // shader/UMA global syncs (`clears_uma_uav_dirty`); `clear_rt_ds_dirty` requires full
    // `SYNC_ALL` / full RT+DS+Resolve sync (`clears_rt_ds_dirty`). Scoped buffer barriers and
    // narrow helpers clear neither.
    assert!(should_clear_uav_dirty_after_enhanced_barrier(true, true));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(true, false));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(false, true));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(false, false));
    let full_gb = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL,
        SyncAfter: D3D12_BARRIER_SYNC_ALL,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    let fb_gb = super::super::list_x::enhanced_barriers::slot146_fallback_global_barrier(true);
    let helper_gb =
        super::super::list_x::enhanced_barriers::pre_compute_helper_global_barrier();
    assert!(should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_rt_ds_dirty(&full_gb, true),
    ));
    assert!(should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_uma_uav_dirty(&full_gb, true),
    ));
    assert!(should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_uma_uav_dirty(&fb_gb, true),
    ));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_rt_ds_dirty(&fb_gb, true),
    ));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_uma_uav_dirty(&helper_gb, true),
    ));
    assert!(!should_clear_uav_dirty_after_enhanced_barrier(
        true,
        super::super::list_x::enhanced_barriers::clears_rt_ds_dirty(&helper_gb, true),
    ));

    let fake_list = 0x5EED_C4A1usize as *mut c_void;
    clear_chain_synced(fake_list);
    assert!(!take_chain_synced(fake_list, 42));

    set_chain_synced(fake_list, 42);
    // Stale serial does not match and consumes the entry safely.
    assert!(!take_chain_synced(fake_list, 43));
    assert!(!take_chain_synced(fake_list, 42));

    // Exact serial matches once and is consumed.
    set_chain_synced(fake_list, 99);
    assert!(take_chain_synced(fake_list, 99));
    assert!(!take_chain_synced(fake_list, 99));

    // Explicit clear removes pending entry.
    set_chain_synced(fake_list, 100);
    clear_chain_synced(fake_list);
    assert!(!take_chain_synced(fake_list, 100));

    // `bind::invalidate_caches_if_present` (called on PC `Reset`) and `bind::forget` MUST clear
    // `CHAIN_SYNCED` so a reset/forgotten list can never inherit a stale chain entry.
    set_chain_synced(fake_list, 101);
    invalidate_caches_if_present(fake_list);
    assert!(!take_chain_synced(fake_list, 101));

    set_chain_synced(fake_list, 102);
    forget(fake_list);
    assert!(!take_chain_synced(fake_list, 102));

    // Verify `batch_commands_with` Barrier 1 for RunEnd::Full continuations:
    // 1. Direct-only open continuation emits scoped `records` (`all: false`, 0 globals).
    let stage = StageBind { rs: 1, pso: 2, views: [0; 6] };
    let direct_step = Step::Draw(DrawSnap {
        compute: Some(stage),
        mesh: stage,
        work: DeferredWork::Mesh { groups: 4, mesh_groups: 4 },
    });
    let direct_cmds = batch_commands_with(&[direct_step], 0x900, true, true, None);
    assert_eq!(
        direct_cmds[0],
        Cmd::Barriers { all: false, uavs: vec![0x900], transitions: Vec::new() },
        "direct-only RunEnd::Full continuation must emit scoped records barrier with 0 globals"
    );

    // 2. Indirect Batch 1 (`!inherited_chain_sync`, dirty) emits `all: true` global sync;
    //    Indirect Batch 2 MUST NOT use `CHAIN_SYNCED` (`has_indirect == true` fails closed) and
    //    when Batch 1's shaders left `uav_dirty == true`, `CHAIN_SYNCED` fails closed even for
    //    direct-only Batch 2; indirect Batch 2 only scopes Barrier 1 via explicit indirect UMA
    //    probing (`scoped_raws = Some(...)`) when `!uav_dirty`.
    let rewrite = Rewrite { rs: 10, pso: 11, views: [(0, 1); 5], groups: 1 };
    let ind_step = Step::Draw(DrawSnap {
        compute: Some(stage),
        mesh: stage,
        work: DeferredWork::Indirect {
            rewrite,
            block: 0xB00,
            before: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            companion: 20,
            sig: 21,
            compute_at: 0,
            mesh_at: 16,
        },
    });
    let b1_cmds = batch_commands_with(&[ind_step.clone()], 0x900, true, true, None);
    assert_eq!(
        b1_cmds[0],
        Cmd::Barriers {
            all: true,
            uavs: Vec::new(),
            transitions: vec![(
                0xB00,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
        },
        "first indirect batch on dirty list must emit global Barrier 1"
    );
    assert!(
        !can_use_full_chain_scoped_barrier(true, true, true, true, false, true, false),
        "indirect RunEnd::Full continuation must fail closed on CHAIN_SYNCED"
    );
    assert!(
        !can_use_full_chain_scoped_barrier(true, true, true, true, false, false, true),
        "dirty-list RunEnd::Full continuation must fail closed on CHAIN_SYNCED"
    );
    let b2_dirty_cmds = batch_commands_with(&[ind_step.clone()], 0x900, true, true, Some(&[0x900]));
    assert_eq!(
        b2_dirty_cmds[0],
        Cmd::Barriers {
            all: true,
            uavs: Vec::new(),
            transitions: vec![(
                0xB00,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
        },
        "dirty indirect continuation must keep global Barrier 1 even with scoped probe targets"
    );
    let b2_clean_cmds = batch_commands_with(&[ind_step], 0x900, true, false, Some(&[0x900]));
    assert_eq!(
        b2_clean_cmds[0],
        Cmd::Barriers {
            all: false,
            uavs: vec![0x900],
            transitions: vec![(
                0xB00,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )],
        },
        "clean indirect continuation with probed UMA targets may emit scoped Barrier 1"
    );
}

#[cfg(test)]
#[test]
fn deferred_emit_commands_uses_scoped_buffer_barriers_and_fails_closed_on_console_buffers() {
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no GPU for deferred_commands barrier test");
        return;
    };

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        legacy_calls: AtomicUsize,
    }
    unsafe extern "system" fn fake_addref(_: *mut c_void) -> u32 { 2 }
    unsafe extern "system" fn fake_release(_: *mut c_void) -> u32 { 1 }
    unsafe extern "system" fn fake_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn fake_rb(this: *mut c_void, n: u32, _: *const D3D12_RESOURCE_BARRIER) {
        (*(this as *const FakeList)).legacy_calls.fetch_add(n as usize, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 88];
    orig_vt[1] = fake_addref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[8] = fake_get_type as usize;
    orig_vt[26] = fake_rb as usize;
    let mut ext_vt = [0usize; 89];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake_list = FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        legacy_calls: AtomicUsize::new(0),
    };
    let list_raw = (&fake_list as *const FakeList) as *mut c_void;

    let recorded: Arc<Mutex<Vec<(D3D12_BARRIER_TYPE, u32, Option<(D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC)>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let rec_cb = recorded.clone();
    let _spy = super::super::list_x::enhanced_barriers::set_barrier_spy_for_test(
        move |_list, groups| {
            let mut out = rec_cb.lock().unwrap();
            for g in groups {
                let first_buf = if g.Type == D3D12_BARRIER_TYPE_BUFFER && g.NumBarriers > 0 {
                    let b = unsafe { &*g.Anonymous.pBufferBarriers };
                    Some((b.SyncBefore, b.SyncAfter))
                } else {
                    None
                };
                out.push((g.Type, g.NumBarriers, first_buf));
            }
            true
        },
    );
    let _on = super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(true));

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_raw).unwrap();
        let bdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut rec: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut rec,
        )
        .expect("rec");
        let rec = rec.unwrap();
        let mut blk: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &bdesc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut blk,
        )
        .expect("blk");
        let blk = blk.unwrap();
        let rec_raw = rec.as_raw() as usize;
        let blk_raw = blk.as_raw() as usize;

        // 1. Chained RunEnd::Full scoped Barrier 1 + Barrier 2 + TimesEnd + Barrier 3:
        //    - With `UCL_ENHANCED_TP_BUF_BARRIER=1`: ZERO legacy ResourceBarriers; `records` + `block`
        //      emit `D3D12_BUFFER_BARRIER` with direction-specific syncs.
        //    - With `UCL_ENHANCED_TP_BUF_BARRIER=0` (default): ZERO `D3D12_BUFFER_BARRIER`s;
        //      `block` transitions route cleanly to legacy `ResourceBarrier`, while `records`-only
        //      Barrier 3 (`transitions.is_empty()`) emits `D3D12_GLOBAL_BARRIER`.
        let cmds = [
            Cmd::Barriers {
                all: false,
                uavs: vec![rec_raw],
                transitions: vec![(
                    blk_raw,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )],
            },
            Cmd::Barriers {
                all: false,
                uavs: Vec::new(),
                transitions: vec![(
                    blk_raw,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                )],
            },
            Cmd::TimesEnd,
            Cmd::Barriers {
                all: false,
                uavs: vec![rec_raw],
                transitions: Vec::new(),
            },
        ];
        {
            let _tp_buf =
                super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(true),
                );
            let buf_before = super::super::barrier_stats::enhanced_counts_total().1;
            emit_commands_with_records(list_raw, list, &cmds, &[], &[], None, rec_raw);
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed), 0);
            assert!(super::super::barrier_stats::enhanced_counts_total().1 >= buf_before + 4);
            let ev = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev,
                vec![
                    (
                        D3D12_BARRIER_TYPE_BUFFER,
                        2,
                        Some((D3D12_BARRIER_SYNC_ALL_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING)),
                    ),
                    (
                        D3D12_BARRIER_TYPE_BUFFER,
                        1,
                        Some((D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT)),
                    ),
                    (
                        D3D12_BARRIER_TYPE_BUFFER,
                        1,
                        Some((D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_ALL_SHADING)),
                    ),
                ]
            );
        }
        {
            let _tp_global =
                super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(false),
                );
            let leg_before = fake_list.legacy_calls.load(Ordering::Relaxed);
            emit_commands_with_records(list_raw, list, &cmds, &[], &[], None, rec_raw);
            // With `UCL_ENHANCED_TP_BUF_BARRIER=0`, ZERO `D3D12_BUFFER_BARRIER`s are emitted:
            // Barrier 1 (`UAV(rec)` + `TRANS(blk)` = 2 legacy barriers) and Barrier 2 (`TRANS(blk)`
            // = 1 legacy barrier) stay strictly on legacy `ResourceBarrier`, while `records`-only
            // Barrier 3 (`transitions.is_empty()`) still upgrades to `D3D12_GLOBAL_BARRIER`.
            assert_eq!(
                fake_list.legacy_calls.load(Ordering::Relaxed) - leg_before,
                3,
                "tp_buf_barrier=0 must route Barrier 1 (2) + Barrier 2 (1) to legacy ResourceBarrier"
            );
            let ev = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev,
                vec![(D3D12_BARRIER_TYPE_GLOBAL, 1, None)],
                "tp_buf_barrier=0 must emit only the records-only D3D12_GLOBAL_BARRIER (0 BUFFER barriers)"
            );

            // First-batch `all: true` + `block` transition under `tp_buf_barrier=0`:
            // emits `emit_scaled_args_global_barrier` (GLOBAL only, zero BUFFER) + legacy
            // transition on `block`, clearing `uma_uav_dirty` while preserving `rt_ds_dirty`.
            mark_rt_ds_dirty(list_raw);
            let leg_before_all = fake_list.legacy_calls.load(Ordering::Relaxed);
            let b1_all_off = [Cmd::Barriers {
                all: true,
                uavs: Vec::new(),
                transitions: vec![(
                    blk_raw,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )],
            }];
            emit_commands_with_records(list_raw, list, &b1_all_off, &[], &[], None, rec_raw);
            let ev_all_off = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(
                ev_all_off,
                vec![(D3D12_BARRIER_TYPE_GLOBAL, 1, None)],
                "tp_buf_barrier=0 force_all must emit D3D12_GLOBAL_BARRIER with zero D3D12_BUFFER_BARRIER"
            );
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed) - leg_before_all, 1);
            assert!(!is_uma_uav_dirty(list_raw), "scaled-args global barrier must clear uma_uav_dirty");
            assert!(is_rt_ds_dirty(list_raw), "scaled-args global barrier must preserve rt_ds_dirty");
            clear_rt_ds_dirty(list_raw);
        }

        // 2. With `UCL_ENHANCED_TP_BUF_BARRIER=1`, first-batch Barrier 1 (`all: true`) combines
        //    D3D12_BUFFER_BARRIER + D3D12_GLOBAL_BARRIER (`slot146_fallback_global_barrier(true)`):
        //    clears `uma_uav_dirty` (unlocking scoped indirect Buffer Barriers on subsequent clean
        //    batches) while preserving `rt_ds_dirty`.
        {
            let _tp_buf =
                super::super::list_x::enhanced_barriers::set_enhanced_tp_buf_barrier_for_test(
                    Some(true),
                );
            mark_rt_ds_dirty(list_raw);
            let b1_all = [Cmd::Barriers {
                all: true,
                uavs: Vec::new(),
                transitions: vec![(
                    blk_raw,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )],
            }];
            emit_commands_with_records(list_raw, list, &b1_all, &[], &[], None, rec_raw);
            let ev_all = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(ev_all.len(), 2);
            assert_eq!(ev_all[0].0, D3D12_BARRIER_TYPE_BUFFER);
            assert_eq!(ev_all[1].0, D3D12_BARRIER_TYPE_GLOBAL);
            assert!(
                !is_uma_uav_dirty(list_raw),
                "slot146_fallback_global_barrier must clear uma_uav_dirty"
            );
            assert!(
                is_rt_ds_dirty(list_raw) && is_uav_dirty(list_raw),
                "non-RT/DS slot146_fallback_global_barrier must preserve rt_ds_dirty"
            );
            let blk_uavs = [blk_raw];
            let dummy_stage = StageBind { rs: 1, pso: 2, views: [0; 6] };
            let after_steps = [Step::Draw(DrawSnap {
                compute: Some(dummy_stage),
                mesh: dummy_stage,
                work: DeferredWork::Indirect {
                    rewrite: Rewrite { rs: 3, pso: 4, views: [(0, 1); 5], groups: 1 },
                    block: blk_raw,
                    before: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    companion: 5,
                    sig: 6,
                    compute_at: 0,
                    mesh_at: 16,
                },
            })];
            let after_cmds =
                batch_commands_with(&after_steps, rec_raw, false, is_uma_uav_dirty(list_raw), Some(&blk_uavs));
            assert!(
                matches!(after_cmds[0], Cmd::Barriers { all: false, .. }),
                "clearing uma_uav_dirty must unlock scoped Barrier 1 even while rt_ds_dirty remains set"
            );
            clear_rt_ds_dirty(list_raw);

            // 3. Aliased title console buffer in `uavs` alone fails closed to legacy ResourceBarrier (0 enhanced buffers)
            //    and preserves `uav_dirty`.
            let leg_before_console = fake_list.legacy_calls.load(Ordering::Relaxed);
            mark_uav_dirty(list_raw);
            super::super::real::set_test_console_buffer(rec_raw, Some((0x6E59_0000, 256)));
            let b_console = [Cmd::Barriers {
                all: false,
                uavs: vec![rec_raw],
                transitions: Vec::new(),
            }];
            emit_commands_with_records(list_raw, list, &b_console, &[], &[], None, rec_raw);
            assert!(recorded.lock().unwrap().is_empty());
            assert_eq!(fake_list.legacy_calls.load(Ordering::Relaxed) - leg_before_console, 1);
            assert!(
                is_uma_uav_dirty(list_raw) && is_uav_dirty(list_raw),
                "scoped buffer barrier must preserve uma_uav_dirty"
            );

            // 4. Mixed [console_buf in uavs] + [blk transition]: `blk` MUST stay on D3D12_BUFFER_BARRIER
            //    while ONLY `console_buf` goes to legacy ResourceBarrier(UAV) — zero legacy transitions
            //    on `blk` (no Enhanced/Legacy state mixing hazard).
            let leg_before = fake_list.legacy_calls.load(Ordering::Relaxed);
            let b_mixed = [Cmd::Barriers {
                all: false,
                uavs: vec![rec_raw],
                transitions: vec![(
                    blk_raw,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )],
            }];
            emit_commands_with_records(list_raw, list, &b_mixed, &[], &[], None, 0);
            super::super::real::set_test_console_buffer(rec_raw, None);
            let ev_mixed = std::mem::take(&mut *recorded.lock().unwrap());
            assert_eq!(ev_mixed.len(), 1);
            assert_eq!(ev_mixed[0].0, D3D12_BARRIER_TYPE_BUFFER);
            assert_eq!(ev_mixed[0].1, 1);
            assert_eq!(
                fake_list.legacy_calls.load(Ordering::Relaxed) - leg_before,
                1,
                "mixed batch must emit only 1 legacy barrier (UAV(console_buf)) and keep blk on Enhanced Barriers"
            );
        }

        // 5. With Enhanced Barriers OFF, `all: true` falls back to legacy UAV(NULL) and DOES clear `uav_dirty`.
        {
            let _off = super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
            mark_uav_dirty(list_raw);
            let b_leg_all = [Cmd::Barriers {
                all: true,
                uavs: Vec::new(),
                transitions: Vec::new(),
            }];
            emit_commands_with_records(list_raw, list, &b_leg_all, &[], &[], None, rec_raw);
            assert!(
                !is_uav_dirty(list_raw),
                "legacy global UAV(NULL) barrier must clear uav_dirty"
            );
        }
        forget(list_raw);
    }
}

#[cfg(test)]
mod pso_replay_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
        refs: AtomicUsize,
    }

    unsafe extern "system" fn com_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeCom)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }

    unsafe extern "system" fn com_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeCom)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }

    #[repr(C)]
    struct FakeHookedList {
        vt: *const usize,
        refs: AtomicUsize,
        native_psos: std::sync::Mutex<Vec<usize>>,
        rb_calls: AtomicUsize,
        crs_calls: AtomicUsize,
        grs_calls: AtomicUsize,
        dispatch_calls: AtomicUsize,
        dm_calls: AtomicUsize,
        dm_dims: std::sync::Mutex<Vec<[u32; 3]>>,
        ei_calls: std::sync::Mutex<Vec<(usize, u32, usize, u64)>>,
    }

    unsafe extern "system" fn list_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeHookedList)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }

    unsafe extern "system" fn list_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeHookedList)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }

    unsafe extern "system" fn list_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }

    unsafe extern "system" fn native_set_pso(this: *mut c_void, pso: *mut c_void) {
        (*(this as *const FakeHookedList)).native_psos.lock().unwrap().push(pso as usize);
    }

    unsafe extern "system" fn native_rb(this: *mut c_void, n: u32, _: *const D3D12_RESOURCE_BARRIER) {
        (*(this as *const FakeHookedList)).rb_calls.fetch_add(n as usize, Ordering::SeqCst);
    }

    unsafe extern "system" fn native_crs(this: *mut c_void, _: *mut c_void) {
        (*(this as *const FakeHookedList)).crs_calls.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "system" fn native_grs(this: *mut c_void, _: *mut c_void) {
        (*(this as *const FakeHookedList)).grs_calls.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "system" fn native_dispatch(this: *mut c_void, _: u32, _: u32, _: u32) {
        (*(this as *const FakeHookedList)).dispatch_calls.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "system" fn native_dm(this: *mut c_void, x: u32, y: u32, z: u32) {
        let obj = &*(this as *const FakeHookedList);
        obj.dm_calls.fetch_add(1, Ordering::SeqCst);
        obj.dm_dims.lock().unwrap().push([x, y, z]);
    }

    unsafe extern "system" fn native_ei(
        this: *mut c_void,
        sig: usize,
        max: u32,
        buf: usize,
        off: u64,
        _cnt: usize,
        _cnt_off: u64,
    ) {
        (*(this as *const FakeHookedList)).ei_calls.lock().unwrap().push((sig, max, buf, off));
    }

    unsafe extern "system" fn native_uav(_: *mut c_void, _: u32, _: u64) {}

    fn com_vtable() -> [usize; 3] {
        [0usize, com_add_ref as usize, com_release as usize]
    }

    fn new_com(vt: &[usize; 3]) -> FakeCom {
        FakeCom { vt: vt.as_ptr(), refs: AtomicUsize::new(1) }
    }

    fn com_ptr(com: &FakeCom) -> usize {
        (com as *const FakeCom) as usize
    }

    struct HookedListHarness {
        _orig_vt: Box<[usize; 88]>,
        _ext_vt: Box<[usize; 89]>,
        fake: Box<FakeHookedList>,
        _class: super::super::super::real::TestCommandListClass,
    }

    impl HookedListHarness {
        fn new() -> Self {
            let mut orig_vt = Box::new([0usize; 88]);
            orig_vt[1] = list_add_ref as usize;
            orig_vt[2] = list_release as usize;
            orig_vt[8] = list_get_type as usize;
            orig_vt[14] = native_dispatch as usize;
            orig_vt[25] = native_set_pso as usize;
            orig_vt[26] = native_rb as usize;
            orig_vt[29] = native_crs as usize;
            orig_vt[30] = native_grs as usize;
            orig_vt[41] = native_uav as usize;
            orig_vt[42] = native_uav as usize;
            orig_vt[59] = native_ei as usize;
            orig_vt[79] = native_dm as usize;

            let mut ext_vt = Box::new([0usize; 89]);
            ext_vt[0] = orig_vt.as_ptr() as usize;
            ext_vt[1..].copy_from_slice(&*orig_vt);
            // Wire adopted slot 25 to the production `set_pipeline_state` hook so any
            // non-bypassed call immediately overwrites `State::pso`, `State::resolution`, and `ListState`.
            ext_vt[1 + 25] = super::super::pipeline_binds::set_pipeline_state as usize;

            let ext_ptr = unsafe { ext_vt.as_ptr().add(1) };
            let fake = Box::new(FakeHookedList {
                vt: ext_ptr,
                refs: AtomicUsize::new(1),
                native_psos: std::sync::Mutex::new(Vec::new()),
                rb_calls: AtomicUsize::new(0),
                crs_calls: AtomicUsize::new(0),
                grs_calls: AtomicUsize::new(0),
                dispatch_calls: AtomicUsize::new(0),
                dm_calls: AtomicUsize::new(0),
                dm_dims: std::sync::Mutex::new(Vec::new()),
                ei_calls: std::sync::Mutex::new(Vec::new()),
            });
            let _class = super::super::super::real::test_adopted_command_list_class(
                orig_vt.as_ptr() as usize,
                ext_ptr as usize,
            );
            Self { _orig_vt: orig_vt, _ext_vt: ext_vt, fake, _class }
        }

        fn raw(&self) -> *mut c_void {
            (&*self.fake as *const FakeHookedList) as *mut c_void
        }
    }

    fn make_two_pass_draw(
        crs_raw: usize,
        compute_pso_raw: usize,
        grs_raw: usize,
        mesh_pso_raw: usize,
        title_pso: usize,
        groups: u32,
    ) -> DeferredDraw {
        let tp = Arc::new(super::super::super::real::TwoPassPso {
            feedback_generation: Default::default(),
            compute: 0, // 0 is a no-op in `late_release::hold_pipeline`
            compute_hash: 0,
            compute_rs: crs_raw,
            mesh_rs: grs_raw,
            record: Default::default(),
            mesh_groups_per_record: 1,
            draw: Default::default(),
            kind: "MS",
        });
        let snap = DrawSnap {
            compute: Some(StageBind { rs: crs_raw, pso: compute_pso_raw, views: [0; 6] }),
            mesh: StageBind { rs: grs_raw, pso: mesh_pso_raw, views: [0; 6] },
            work: DeferredWork::Mesh { groups, mesh_groups: groups },
        };
        DeferredDraw {
            snap,
            _tp: Some(tp),
            _mesh_pso: None,
            _block: None,
            raw_pso: title_pso,
            kind: "MS",
            size: [groups, 1, 1],
            indirect_input: None,
        }
    }

    #[test]
    fn cmd_pso_bypasses_set_pipeline_hook_and_preserves_tracked_pipeline_and_resolution() {
        let list_h = HookedListHarness::new();
        let this = list_h.raw();
        let com_vt = com_vtable();
        let pc_crs = new_com(&com_vt);
        let pc_grs = new_com(&com_vt);
        let pc_compute_pso = new_com(&com_vt);
        let pc_mesh_pso = new_com(&com_vt);
        let records_com = new_com(&com_vt);

        let crs_raw = com_ptr(&pc_crs);
        let grs_raw = com_ptr(&pc_grs);
        let compute_pso_raw = com_ptr(&pc_compute_pso);
        let mesh_pso_raw = com_ptr(&pc_mesh_pso);
        let title_pso = 0x7100_D101usize;

        super::super::super::pso_async::submit_lazy(title_pso, false, Box::new(move || mesh_pso_raw), 0);
        assert_eq!(super::super::super::pso_async::resolve_wait(title_pso), mesh_pso_raw);
        let _off = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));

        unsafe {
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
            super::super::super::list_x::on_create(this, 0x7100_D100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
            reset(this, 0x7100_D100, 0);
            super::super::pipeline_binds::set_pipeline_state(this, title_pso as *mut c_void);
            assert_eq!(with(this, |s| (s.pso, s.resolution.is_some(), s.pc_bound_pso)), (title_pso, true, mesh_pso_raw));
            assert_eq!(super::super::super::list_x::bound_pipeline_for_test(this as usize), title_pso);
            list_h.fake.native_psos.lock().unwrap().clear();

            // 1. Direct `emit_commands` with `Cmd::Pso(compute/mesh)` bypasses hook #25, calls
            //    native slot 25 directly, preserves `s.pso`, `s.resolution`, and `ListState::bound_pso`,
            //    and invalidates `pc_bound_pso` / `pc_bound_derived_for_base`.
            let cmds = [
                Cmd::ComputeRs(crs_raw),
                Cmd::Pso(compute_pso_raw),
                Cmd::Dispatch(2),
                Cmd::GraphicsRs(grs_raw),
                Cmd::Pso(mesh_pso_raw),
                Cmd::DispatchMesh([2, 1, 1]),
            ];
            emit_commands(this, list, &cmds, &[], &[], None);

            assert_eq!(*list_h.fake.native_psos.lock().unwrap(), vec![compute_pso_raw, mesh_pso_raw]);
            assert_eq!(list_h.fake.crs_calls.load(Ordering::SeqCst), 1);
            assert_eq!(list_h.fake.grs_calls.load(Ordering::SeqCst), 1);
            assert_eq!(list_h.fake.dispatch_calls.load(Ordering::SeqCst), 1);
            assert_eq!(list_h.fake.dm_calls.load(Ordering::SeqCst), 1);
            with(this, |s| {
                assert_eq!(s.pso, title_pso, "Cmd::Pso must not overwrite tracked title PSO");
                assert!(s.resolution.is_some(), "Cmd::Pso must not wipe tracked PipelineResolution");
                assert_eq!(s.pc_bound_pso, 0, "Cmd::Pso must invalidate pc_bound_pso");
                assert_eq!(s.pc_bound_derived_for_base, 0);
            });
            assert_eq!(
                super::super::super::list_x::bound_pipeline_for_test(this as usize),
                title_pso,
                "Cmd::Pso must not overwrite ListState::bound_pso via hooked SetPipelineState"
            );

            // 2. Full `flush_two_pass(this, RunEnd::Full)` replay keeps `s.pso` / `s.resolution` intact.
            list_h.fake.native_psos.lock().unwrap().clear();
            let rec_ptr = com_ptr(&records_com) as *mut c_void;
            let rec_res = ID3D12Resource::from_raw_borrowed(&rec_ptr).unwrap().clone();
            let rec_raw = rec_res.as_raw() as usize;
            let draw = make_two_pass_draw(crs_raw, compute_pso_raw, grs_raw, mesh_pso_raw, title_pso, 3);
            with(this, |s| {
                s.pc_bound_pso = mesh_pso_raw;
                s.batch_buf = Some(TwoPassBuf { res: rec_res, bytes: 0, dev: 0, id: 0, path: None });
                s.deferred.push(RunItem::Draw(draw));
            });
            mark_deferring(this);
            flush_two_pass(this, RunEnd::Full);

            assert_eq!(*list_h.fake.native_psos.lock().unwrap(), vec![compute_pso_raw, mesh_pso_raw]);
            assert!(list_h.fake.rb_calls.load(Ordering::SeqCst) >= 1);
            assert_eq!(list_h.fake.dispatch_calls.load(Ordering::SeqCst), 2);
            assert_eq!(list_h.fake.dm_calls.load(Ordering::SeqCst), 2);
            with(this, |s| {
                assert_eq!(s.pso, title_pso, "flush_two_pass must preserve title s.pso across RunEnd::Full");
                assert!(s.resolution.is_some(), "flush_two_pass must preserve title s.resolution");
                assert_eq!(s.pc_bound_pso, 0, "flush_two_pass must clear pc_bound_pso");
                assert_eq!(s.pc_bound_derived_for_base, 0);
                assert!(s.batch_buf.as_ref().is_some_and(|b| b.res.as_raw() as usize == rec_raw));
                s.batch_buf.take();
                s.deferred.clear();
            });
            assert_eq!(super::super::super::list_x::bound_pipeline_for_test(this as usize), title_pso);

            forget(this);
            super::super::super::list_x::clear_segment_state(this as usize);
            super::super::super::list_x::on_release(this as usize);
        }
        assert_eq!(super::super::super::pso_async::released(title_pso), mesh_pso_raw);
        assert_eq!(pc_mesh_pso.refs.load(Ordering::SeqCst), 1);
        assert_eq!(records_com.refs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn next_draw_rebinds_title_pso_after_flush_two_pass_binds_pc_pso() {
        let list_h = HookedListHarness::new();
        let this = list_h.raw();
        let com_vt = com_vtable();
        let abi_rs = new_com(&com_vt);
        let tp_crs = new_com(&com_vt);
        let tp_grs = new_com(&com_vt);
        let draw_pc_pso = new_com(&com_vt);
        let tp_compute_pc_pso = new_com(&com_vt);
        let tp_mesh_pc_pso = new_com(&com_vt);
        let rec_com = new_com(&com_vt);

        let abi_rs_raw = com_ptr(&abi_rs);
        let tp_crs_raw = com_ptr(&tp_crs);
        let tp_grs_raw = com_ptr(&tp_grs);
        let draw_pc_pso_raw = com_ptr(&draw_pc_pso);
        let tp_compute_raw = com_ptr(&tp_compute_pc_pso);
        let tp_mesh_raw = com_ptr(&tp_mesh_pc_pso);
        let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
        let first = u.base() as u64;
        let win_vas = [first; 4];
        let _off = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));

        unsafe {
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
            reset(this, 0x7100_D200, 0);
            with(this, |s| s.heap_bound = true);

            let bind_draw = |pso_raw: usize| {
                let mut wanted = SmallU64::<16>::new();
                let prep = with(this, |s| {
                    prepare_abi_bind_locked(
                        s, &u, true, None, abi_rs_raw, win_vas, [0; 3], None, 0, (0, 0), (0, 0),
                        false, false, None, 0, pso_raw, &mut wanted,
                    )
                })
                .unwrap()
                .unwrap();
                let bind_pso = prep.bind_pso;
                let bind_rs = prep.root_plan.bind_rs;
                finish_abi_bind_borrowed(
                    this, list, &u, 0x7100_D201, pso_raw, true, 0, abi_rs_raw, first, win_vas, prep,
                    &wanted, false, false,
                )
                .unwrap();
                (bind_pso, bind_rs)
            };

            // 1. Two consecutive ABI draws with `draw_pc_pso_raw`: first binds, second is elided.
            assert_eq!(bind_draw(draw_pc_pso_raw), (true, true));
            assert_eq!(bind_draw(draw_pc_pso_raw), (false, false));
            assert_eq!(*list_h.fake.native_psos.lock().unwrap(), vec![draw_pc_pso_raw]);
            assert_eq!(with(this, |s| s.pc_bound_pso), draw_pc_pso_raw);

            // 2. A deferred two-pass flush replays a queued `Cmd::Bind` to `draw_pc_pso_raw`, followed
            //    by `Cmd::GraphicsRs(tp_grs)` and `Cmd::Pso(tp_mesh_raw)` onto hardware.
            let rec_ptr = com_ptr(&rec_com) as *mut c_void;
            let rec_res = ID3D12Resource::from_raw_borrowed(&rec_ptr).unwrap().clone();
            let title_draw_pso = 0x7100_D250usize;
            super::super::super::pso_async::submit_lazy(title_draw_pso, false, Box::new(move || draw_pc_pso_raw), 0);
            assert_eq!(super::super::super::pso_async::resolve_wait(title_draw_pso), draw_pc_pso_raw);
            let res_for_bind = super::super::super::pso_async::begin_pipeline_resolution(title_draw_pso);

            let draw = make_two_pass_draw(tp_crs_raw, tp_compute_raw, tp_grs_raw, tp_mesh_raw, title_draw_pso, 1);
            with(this, |s| {
                s.batch_buf = Some(TwoPassBuf { res: rec_res, bytes: 0, dev: 0, id: 0, path: None });
                s.deferred.push(RunItem::Bind { pso: title_draw_pso, resolution: res_for_bind, _held: None });
                s.deferred.push(RunItem::Draw(draw));
            });
            mark_deferring(this);
            flush_two_pass(this, RunEnd::Call(26));

            assert_eq!(
                *list_h.fake.native_psos.lock().unwrap(),
                vec![draw_pc_pso_raw, tp_compute_raw, draw_pc_pso_raw, tp_mesh_raw]
            );
            with(this, |s| {
                assert_eq!(s.pc_bound_pso, 0, "pc_bound_pso must be invalidated after flush_two_pass");
                assert_eq!(s.pc_bound_derived_for_base, 0);
            });

            // 3. The very next draw targeting `draw_pc_pso_raw` MUST NOT be falsely elided: it must
            //    re-emit both `SetGraphicsRootSignature` and `SetPipelineState(draw_pc_pso_raw)`.
            assert_eq!(bind_draw(draw_pc_pso_raw), (true, true));
            assert_eq!(
                *list_h.fake.native_psos.lock().unwrap(),
                vec![draw_pc_pso_raw, tp_compute_raw, draw_pc_pso_raw, tp_mesh_raw, draw_pc_pso_raw]
            );
            assert_eq!(list_h.fake.grs_calls.load(Ordering::SeqCst), 3);

            with(this, |s| {
                s.batch_buf.take();
                s.deferred.clear();
                let blocks = std::mem::take(&mut s.uma);
                for block in blocks {
                    assert!(u.free(block));
                }
            });
            forget(this);
            super::super::super::list_x::clear_segment_state(this as usize);
            super::super::super::list_x::on_release(this as usize);
        }
        assert_eq!(super::super::super::pso_async::released(0x7100_D250), draw_pc_pso_raw);
        assert_eq!(draw_pc_pso.refs.load(Ordering::SeqCst), 1);
        assert_eq!(rec_com.refs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn flush_two_pass_direct_mesh_only_runs_without_records_buffer_and_preserves_batch_state() {
        let list_h = HookedListHarness::new();
        let this = list_h.raw();
        let com_vt = com_vtable();
        let rw_rs = new_com(&com_vt);
        let rw_pso = new_com(&com_vt);
        let dm_rs = new_com(&com_vt);
        let dm_pso = new_com(&com_vt);
        let blk_com = new_com(&com_vt);

        let rw_rs_raw = com_ptr(&rw_rs);
        let rw_pso_raw = com_ptr(&rw_pso);
        let dm_rs_raw = com_ptr(&dm_rs);
        let dm_pso_raw = com_ptr(&dm_pso);
        let blk_raw = com_ptr(&blk_com);
        let _off = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));

        unsafe {
            reset(this, 0x7100_D300, 0);
            let serial = with(this, |s| s.serial);
            let blk_ptr = blk_raw as *mut c_void;
            let blk_res = ID3D12Resource::from_raw_borrowed(&blk_ptr).unwrap().clone();

            let dm_ind = DeferredDraw {
                snap: DrawSnap {
                    compute: None,
                    mesh: StageBind { rs: dm_rs_raw, pso: dm_pso_raw, views: [0x100, 0x200, 0x300, 0x400, 0x500, 0x600] },
                    work: DeferredWork::DirectMeshIndirect {
                        rewrite: Rewrite { rs: rw_rs_raw, pso: rw_pso_raw, views: [(0, 1); 5], groups: 1 },
                        block: blk_raw,
                        before: D3D12_RESOURCE_STATE_COMMON,
                        sig: 0x5160,
                        max: 5,
                        mesh_at: 80,
                    },
                },
                _tp: None,
                _mesh_pso: None,
                _block: Some(blk_res),
                raw_pso: 0x7100_D301,
                kind: "DM",
                size: [5, 0, 0],
                indirect_input: None,
            };
            let dm_dir = DeferredDraw {
                snap: DrawSnap {
                    compute: None,
                    mesh: StageBind { rs: dm_rs_raw, pso: dm_pso_raw, views: [0x180, 0x200, 0x300, 0x400, 0x500, 0x600] },
                    work: DeferredWork::DirectMesh { dims: [128, 600, 1] },
                },
                _tp: None,
                _mesh_pso: None,
                _block: None,
                raw_pso: 0x7100_D301,
                kind: "DM",
                size: [128, 600, 1],
                indirect_input: None,
            };

            with(this, |s| {
                assert!(s.batch_buf.is_none() && s.shared.is_none());
                s.deferred.push(RunItem::Draw(dm_ind));
                s.deferred.push(RunItem::Draw(dm_dir));
            });
            mark_deferring(this);
            flush_two_pass(this, RunEnd::Call(26));

            assert_eq!(list_h.fake.dispatch_calls.load(Ordering::SeqCst), 1, "1 rewrite dispatch");
            assert_eq!(*list_h.fake.ei_calls.lock().unwrap(), vec![(0x5160, 5, blk_raw, 80)]);
            assert_eq!(*list_h.fake.dm_dims.lock().unwrap(), vec![[128, 600, 1]]);
            assert_eq!(*list_h.fake.native_psos.lock().unwrap(), vec![rw_pso_raw, dm_pso_raw]);
            assert!(is_rt_ds_dirty(this), "DirectMesh indirect+direct draws must leave rt_ds_dirty set");
            assert!(!take_chain_synced(this, serial), "pure DirectMesh run must not set CHAIN_SYNCED");
            with(this, |s| {
                assert!(s.batch_buf.is_none(), "pure DirectMesh list must allocate zero batch_buf");
                assert!(s.shared.is_none(), "pure DirectMesh list must claim zero shared record buffer");
                assert_eq!(s.batch_used, 0);
                assert!(!s.batch_open, "pure DirectMesh flush must not flip batch_open");
                assert!(s.record_open.is_none());
                assert_eq!(s.pc_bound_pso, 0);
            });

            forget(this);
            super::super::super::list_x::clear_segment_state(this as usize);
            super::super::super::list_x::on_release(this as usize);
        }
        assert_eq!(blk_com.refs.load(Ordering::SeqCst), 1);
    }

    /// `#2176` P1 end-to-end bind-path verification across direct graphics, DirectMesh, two-pass,
    /// and deferred batches:
    /// - Full mask (`u64::MAX`, `quad_sample_mask_inv == 0`) writes `[0, 0]` to `io[122..=123]` and
    ///   binds the base Early-Z-intact PSO.
    /// - Non-full `#142` mask writes `!mask` to `io[122..=123]` on direct, DirectMesh, and two-pass
    ///   stages AND routes graphics / DirectMesh / two-pass Pass-2 to the specialized
    ///   `quad_sample_mask = true` variant PSO (keeping two-pass Pass-1 compute unchanged).
    #[test]
    fn quad_sample_mask_populates_io_and_selects_variant_across_all_draw_paths() {
        use crate::gpu::recomp::{IO_QUAD_SAMPLE_MASK_HI, IO_QUAD_SAMPLE_MASK_LO};

        let list_h = HookedListHarness::new();
        let this = list_h.raw();
        let com_vt = com_vtable();
        let abi_rs = new_com(&com_vt);
        let var_rs = new_com(&com_vt);
        let base_gfx_pso = new_com(&com_vt);
        let var_gfx_pso = new_com(&com_vt);
        let base_dm_pso = new_com(&com_vt);
        let var_dm_pso = new_com(&com_vt);
        let tp_compute_pso = new_com(&com_vt);
        let base_tp_mesh_pso = new_com(&com_vt);
        let var_tp_mesh_pso = new_com(&com_vt);

        let abi_rs_raw = com_ptr(&abi_rs);
        let var_rs_raw = com_ptr(&var_rs);
        let base_gfx_raw = com_ptr(&base_gfx_pso);
        let var_gfx_raw = com_ptr(&var_gfx_pso);
        let base_dm_raw = com_ptr(&base_dm_pso);
        let var_dm_raw = com_ptr(&var_dm_pso);
        let tp_compute_raw = com_ptr(&tp_compute_pso);
        let base_tp_mesh_raw = com_ptr(&base_tp_mesh_pso);
        let var_tp_mesh_raw = com_ptr(&var_tp_mesh_pso);

        let u = crate::gpu::uma::Uma::with_windows(1, 8 << 20).expect("test UMA");
        let first = u.base() as u64;
        let win_vas = [first; 4];
        let _off = super::super::super::list_x::enhanced_barriers::set_enhanced_barriers_for_test(Some(false));

        super::super::super::real::quad_mask_variant::register_test_variant(base_gfx_raw, var_gfx_raw, abi_rs_raw);
        super::super::super::real::quad_mask_variant::register_test_variant(base_dm_raw, var_dm_raw, abi_rs_raw);
        super::super::super::real::quad_mask_variant::register_test_variant(base_tp_mesh_raw, var_tp_mesh_raw, var_rs_raw);

        unsafe {
            reset(this, 0x7100_E100, 0);
            with(this, |s| s.heap_bound = true);
            let list = ID3D12GraphicsCommandList::from_raw_borrowed(&this).unwrap();
            let read_io_qm = |io_va: u64| -> (u32, u32) {
                let ptr = io_va as *const u32;
                (*ptr.add(IO_QUAD_SAMPLE_MASK_LO), *ptr.add(IO_QUAD_SAMPLE_MASK_HI))
            };
            let run_abi = |mode: AbiBindMode, base_pso: usize| -> (usize, (u32, u32)) {
                let eff_pso = if quad_sample_mask_active(this) {
                    super::super::super::real::quad_mask_variant::resolve_graphics_or_base(base_pso)
                } else {
                    base_pso
                };
                let mut wanted = SmallU64::<16>::new();
                let prep = with(this, |s| {
                    prepare_abi_bind_mode_locked(
                        s, &u, mode, None, abi_rs_raw, win_vas, [0; 3], None, 0, (0, 0), (0, 0),
                        false, false, None, 0, eff_pso, &mut wanted,
                    )
                })
                .unwrap()
                .unwrap();
                let io_va = first + (prep.io_at - u.base()) as u64;
                finish_abi_bind_borrowed(
                    this, list, &u, 0x7100_E101, eff_pso, true, 0, abi_rs_raw, first, win_vas, prep,
                    &wanted, false, false,
                )
                .unwrap();
                (eff_pso, read_io_qm(io_va))
            };

            // 1. Direct graphics draw: default full mask -> base Early-Z PSO & io[122..=123] == (0, 0).
            assert!(!quad_sample_mask_active(this));
            assert_eq!(run_abi(AbiBindMode::Graphics, base_gfx_raw), (base_gfx_raw, (0, 0)));

            // 2. Non-full `#142 SetQuadSampleMaskX`: direct draw selects variant PSO & writes `!mask`.
            let mask: u64 = 0x0000_FFFF_FFFF_0000;
            let inv: u64 = !mask;
            let expect_words = (inv as u32, (inv >> 32) as u32);
            set_quad_sample_mask(this, mask);
            assert!(quad_sample_mask_active(this));
            assert_eq!(run_abi(AbiBindMode::Graphics, base_gfx_raw), (var_gfx_raw, expect_words));

            // 3. DirectMesh path: selects DirectMesh variant PSO & writes `!mask` into `io[122..=123]`.
            assert_eq!(run_abi(AbiBindMode::DirectMesh, base_dm_raw), (var_dm_raw, expect_words));

            // 4. Two-pass stage path: Pass-1 compute stays unchanged, Pass-2 mesh selects variant
            //    `(var_tp_mesh_raw, var_rs_raw)` and writes `!mask` into `io[122..=123]`.
            let io_tp_mesh = with(this, |s| write_two_pass_stage_locked(s, &u, false, 0)).unwrap();
            assert_eq!(read_io_qm(io_tp_mesh as u64), expect_words);
            assert_eq!(
                super::super::super::real::quad_mask_variant::resolve_two_pass_or_base(base_tp_mesh_raw, abi_rs_raw),
                (var_tp_mesh_raw, var_rs_raw),
                "two-pass Pass-2 must resolve to quad-mask variant PSO + RS"
            );

            // 5. Restoring full mask (`u64::MAX`) returns immediately to base Early-Z PSO & `(0, 0)`.
            set_quad_sample_mask(this, u64::MAX);
            assert!(!quad_sample_mask_active(this));
            assert_eq!(run_abi(AbiBindMode::Graphics, base_gfx_raw), (base_gfx_raw, (0, 0)));
            assert_eq!(
                *list_h.fake.native_psos.lock().unwrap(),
                vec![base_gfx_raw, var_gfx_raw, var_dm_raw, base_gfx_raw],
                "SetPipelineState must transition base -> variant -> dm_variant -> base cleanly"
            );

            // 6. Deferred DirectMesh batch interleaving full-mask (`base_dm_raw`) and non-full-mask
            //    (`var_dm_raw`) draws preserves exact per-draw PSO & RS binding order on flush.
            list_h.fake.native_psos.lock().unwrap().clear();
            let dm_full = DeferredDraw {
                snap: DrawSnap {
                    compute: None,
                    mesh: StageBind { rs: abi_rs_raw, pso: base_dm_raw, views: [0x100; 6] },
                    work: DeferredWork::DirectMesh { dims: [4, 1, 1] },
                },
                _tp: None,
                _mesh_pso: None,
                _block: None,
                raw_pso: 0x7100_E200,
                kind: "DM",
                size: [4, 1, 1],
                indirect_input: None,
            };
            let dm_masked = DeferredDraw {
                snap: DrawSnap {
                    compute: None,
                    mesh: StageBind { rs: abi_rs_raw, pso: var_dm_raw, views: [0x180; 6] },
                    work: DeferredWork::DirectMesh { dims: [8, 1, 1] },
                },
                _tp: None,
                _mesh_pso: None,
                _block: None,
                raw_pso: 0x7100_E200,
                kind: "DM",
                size: [8, 1, 1],
                indirect_input: None,
            };
            with(this, |s| {
                s.deferred.push(RunItem::Draw(dm_full));
                s.deferred.push(RunItem::Draw(dm_masked));
            });
            mark_deferring(this);
            flush_two_pass(this, RunEnd::Call(26));
            assert_eq!(
                *list_h.fake.native_psos.lock().unwrap(),
                vec![base_dm_raw, var_dm_raw],
                "deferred batch must bind base PSO for full-mask draw and variant PSO for masked draw"
            );
            let _ = tp_compute_raw;

            with(this, |s| {
                let blocks = std::mem::take(&mut s.uma);
                for block in blocks {
                    assert!(u.free(block));
                }
            });
            forget(this);
            super::super::super::list_x::clear_segment_state(this as usize);
            super::super::super::list_x::on_release(this as usize);
        }

        super::super::super::real::quad_mask_variant::forget_test_variant(base_gfx_raw);
        super::super::super::real::quad_mask_variant::forget_test_variant(base_dm_raw);
        super::super::super::real::quad_mask_variant::forget_test_variant(base_tp_mesh_raw);
    }
}

/// Emit a single-command two-pass `ExecuteIndirect` (`tp.kind == "MS"`, `max == 1`) across
/// `slices > 1` sequential compute+mesh passes reusing the existing batch record buffer (zero
/// extra VRAM). `SCALE_ARGS_HLSL` splits `raw_n` on the GPU into `slices` contiguous chunks of at
/// most `slice_cap` groups; each compute slice passes `IO_MESH_GROUP_BASE = sl * slice_cap` while
/// writing local records `0..sn-1`, and empty tail slices execute as GPU no-ops (`0, 1, 1`).
#[allow(clippy::too_many_arguments)]
unsafe fn emit_sliced_execute_indirect(
    this: *mut c_void,
    tp: &Arc<super::super::real::TwoPassPso>,
    pso: usize,
    raw_pso: usize,
    sig: usize,
    msig: DispatchMeshSig,
    src: usize,
    count_buf: Option<usize>,
    fb_dev: &Option<ID3D12Device>,
    fb_va: Option<u64>,
    fb_slot: u32,
    hint: Option<u32>,
    record_bytes: u64,
    region: u64,
    slice_cap: u32,
    slices: u32,
) -> bool {
    // Flush any queued deferred draws first so draw order stays exact and offset 0 of the batch
    // record buffer is strictly dedicated to this multi-slice draw (even if `used + region` would
    // otherwise still fit inside `batch_cap`).
    flush_two_pass(this, RunEnd::Full);
    let Ok(records_va) = batch_region(this, region) else {
        clear_chain_synced(this);
        return false;
    };
    let Some(list) = ID3D12GraphicsCommandList::from_raw_borrowed(&this) else {
        with(this, |s| s.batch_used = 0);
        clear_chain_synced(this);
        return false;
    };
    let (records_buf, open, serial) = with(this, |s| {
        let (rec, is_shared) = match (&s.batch_buf, &s.shared) {
            (Some(b), _) => (Some(b.res.clone()), false),
            (None, Some(sh)) => (Some(sh.buf.res.clone()), true),
            (None, None) => (None, false),
        };
        let open = s.batch_open || (is_shared && s.record_open.is_some());
        (rec, open, s.serial)
    });
    let Some(records_buf) = records_buf else {
        with(this, |s| s.batch_used = 0);
        clear_chain_synced(this);
        return false;
    };
    ensure_view_heap_cached(this);
    let Ok(mesh) = prepare_two_pass_stage(this, pso, tp, records_va, false, 0) else {
        with(this, |s| s.batch_used = 0);
        clear_chain_synced(this);
        return false;
    };
    let mut computes = Vec::with_capacity(slices as usize);
    for sl in 0..slices {
        match prepare_two_pass_stage(this, pso, tp, records_va, true, sl.saturating_mul(slice_cap)) {
            Ok(st) => computes.push(st),
            Err(_) => {
                with(this, |s| s.batch_used = 0);
                clear_chain_synced(this);
                return false;
            }
        }
    }
    let split = tp.mesh_groups_per_record;
    let Ok((rewrite, block, at, _scale)) = prepare_scaled_args_sliced(
        this,
        src,
        count_buf,
        1,
        msig.byte_stride,
        msig.mesh_offset,
        split,
        slice_cap,
        0,
        fb_va,
        fb_slot,
        slices,
    ) else {
        with(this, |s| s.batch_used = 0);
        clear_chain_synced(this);
        return false;
    };
    let total_cap = slice_cap.saturating_mul(slices);
    if let Some(d) = fb_dev {
        if fb_slot != 0 {
            let dk = d.as_raw() as usize;
            with(this, |s| s.fb_uses.push((dk, fb_slot, total_cap, tp.feedback_generation.clone())));
            track_two_pass_list(this as usize);
        }
    }
    let dred_ei = super::super::dred::dred_ei();
    let block_raw = block.as_raw() as usize;
    let before = scratch_state(with(this, |s| {
        if dred_ei {
            push_ei_ref(&mut s.ei_refs, block_raw);
            push_ei_ref(&mut s.ei_refs, records_buf.as_raw() as usize);
        }
        std::mem::replace(&mut s.scratch_in_args, true)
    }));
    let _inherited_chain_sync = take_chain_synced(this, serial);
    let pre_slice_uav_dirty = is_uma_uav_dirty(this);
    let direct = super::super::list_x::enhanced_barriers::is_direct_list(list);

    super::super::gpu_times::before(
        this,
        pso,
        super::super::gpu_times::Kind::Mesh(tp.kind),
        [1, 0, 0],
        true,
    );

    // Barrier 1 (pre-rewrite): NEVER elide global UAV/UMA sync via `CHAIN_SYNCED` (sliced draws
    // are always `ExecuteIndirect` reading `src`/`count` UMA windows and may follow prior batch
    // UAV writes). Only scope Barrier 1 to `records` + `block` + ALL referenced indirect UMA
    // windows when `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1`, `!is_uav_dirty(this)`, and `!dred_ei`
    // with provably unaliased inputs; otherwise fail closed to global sync.
    let mut b1_done = false;
    let mut retain_scoped = Vec::new();
    if super::super::barrier_stats::scoped_batch_indirect_barriers_enabled()
        && !pre_slice_uav_dirty
        && !dred_ei
    {
        if let Some(scoped) =
            probe_scaled_args_barriers(this, src, (msig.byte_stride as usize).max(4), count_buf)
        {
            let mut uavs: Vec<ID3D12Resource> =
                Vec::with_capacity(scoped.barriers.len() + usize::from(open));
            uavs.extend(scoped.barriers);
            if open && !uavs.iter().any(|r| r.as_raw() == records_buf.as_raw()) {
                uavs.push(records_buf.clone());
            }
            emit_scoped_uavs_and_transition(
                list,
                &uavs,
                &block,
                before,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            super::super::barrier_stats::note_uav_null_elided_scoped(1);
            retain_scoped = scoped.retain;
            b1_done = true;
        }
    }
    if !b1_done {
        emit_uav_and_transition(
            list,
            None,
            &block,
            before,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
    }
    if !retain_scoped.is_empty() {
        super::super::list_x::retain_depth_uav_resources(this as usize, retain_scoped);
    }

    // One GPU `SCALE_ARGS_HLSL` dispatch populates all `slices` pairs of `(compute, mesh)` args.
    invalidate_pc_root_cache(this, false);
    super::super::real::native_set_compute_root_signature(this, rewrite.rs);
    super::super::real::native_set_pipeline_state(this, rewrite.pso);
    for (slot, va) in rewrite.views {
        super::super::real::native_set_compute_root_uav(this, slot, va);
    }
    // Internal `SCALE_ARGS_HLSL` dispatch writes only UCL-private `block` (synced by Barrier 2);
    // title Pass-1 / Pass-2 indirect commands immediately below mark `uav_dirty`.
    super::super::real::native_dispatch(this, rewrite.groups, 1, 1);

    // Barrier 2: `block` UAV -> INDIRECT_ARGUMENT.
    emit_transition(
        list,
        &block,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );

    let slice_stride = 2u64 * msig.byte_stride as u64;
    let use_records_global = super::super::list_x::enhanced_barriers::enabled()
        && !super::super::list_x::enhanced_barriers::enhanced_tp_buf_barrier_enabled()
        && is_safe_enhanced_two_pass_buffer(&records_buf);
    let records_global = super::super::list_x::enhanced_barriers::two_pass_records_global_barrier();
    let c2m = super::super::list_x::enhanced_barriers::two_pass_records_compute_to_mesh(direct);
    let m2c = super::super::list_x::enhanced_barriers::two_pass_records_mesh_to_compute(direct);
    for sl in 0..slices {
        if sl > 0 {
            if use_records_global
                && super::super::list_x::enhanced_barriers::emit_global_barrier(list.as_raw(), records_global)
            {
                // Counted in `enhanced_global` (not a scoped buffer barrier).
            } else {
                emit_uav_barrier_with_params(list, &records_buf, m2c);
            }
        }
        let sl_base = at + (sl as u64) * slice_stride;
        emit_two_pass_stage(list, &computes[sl as usize], true);
        mark_uav_dirty(this);
        super::super::real::native_execute_indirect(
            this,
            msig.companion_dispatch,
            1,
            block_raw,
            sl_base,
            0,
            0,
        );
        if use_records_global
            && super::super::list_x::enhanced_barriers::emit_global_barrier(list.as_raw(), records_global)
        {
            // Counted in `enhanced_global` (not a scoped buffer barrier).
        } else {
            emit_uav_barrier_with_params(list, &records_buf, c2m);
        }
        emit_two_pass_stage(list, &mesh, false);
        mark_rt_ds_dirty(this);
        super::super::real::native_execute_indirect(
            this,
            sig,
            1,
            block_raw,
            sl_base + msig.byte_stride as u64,
            0,
            0,
        );
    }

    super::super::gpu_times::after(this);
    with(this, |s| {
        s.pc_bound_pso = 0;
        s.pc_bound_derived_for_base = 0;
        (s.batch_used, s.batch_open) = (0, true);
        if s.batch_buf.is_none() && s.shared.is_some() {
            s.record_open = Some(WHOLE);
        }
    });
    mesh_work(this, super::super::targets::RAN);
    super::super::gpu_watchdog::note(raw_pso, super::super::gpu_watchdog::INDIRECT_MESH, [1, 0, 0]);
    count(DRAWS);
    static SLICED_LOG: AtomicU64 = AtomicU64::new(0);
    let n = SLICED_LOG.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: two-pass ExecuteIndirect multi-slice #{n}: {slices} slices x {slice_cap} groups (total_cap={total_cap}, record_bytes={record_bytes}, split={split}, hint={hint:?})"
        );
    }
    true
}

// Reserve by record count too. A fixed byte floor protects fewer groups for
// large mesh records. A burst can precede its feedback by several frames.
fn burst_region(region: u64, record: u64, split: u32, batch: u64, groups: u32) -> u64 {
    if groups == 0 || record == 0 { return region; }
    let limit = indirect_record_need(record, split).min(batch);
    let bytes = record.saturating_mul(groups as u64).min(limit);
    region.max(batch_region_bytes(bytes).min(batch))
}

fn burst_groups() -> u32 {
    static GROUPS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *GROUPS.get_or_init(|| std::env::var("UCL_BATCH_INDIRECT_MIN_GROUPS").ok()
        .and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(65535))
}

#[test]
fn burst_floor_protects_large_mesh_records_before_feedback() {
    let batch = 64 << 20;
    for (record, need, count) in [(21008, 12 << 20, 710), (21008, 12 << 20, 803), (23056, 23056 * 592, 806)] {
        let region = batch_region_bytes(need);
        assert!(record_groups(region, record, 1) < count);
        let protected = burst_region(region, record, 1, batch, 1024);
        assert_eq!(record_groups(protected, record, 1), 1024);
        assert_eq!(protected % 256, 0);
        assert_eq!(burst_region(region, record, 1, batch, 0), region);
        assert!(protected <= batch / 2);
    }
    assert_eq!(burst_region(12 << 20, 256, 1, batch, 1024), 12 << 20);
    assert_eq!(burst_region(256, 256, 65535, batch, u32::MAX), 256);
    assert_eq!(burst_region(256, u64::MAX, 1, 4 << 20, u32::MAX), 4 << 20);
    assert_eq!(burst_region(48 << 20, 65536, 1, batch, 1024), 48 << 20);
}

/// A two-pass ExecuteIndirect of one command deferred (`defer_dispatch_mesh`): `sig` with the
/// DispatchMesh signature `msig`, its command at UMA address `src`, its count at `count`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn defer_execute_indirect(this: *mut c_void, tp: &Arc<super::super::real::TwoPassPso>, pso: usize, raw_pso: usize, sig: usize, msig: DispatchMeshSig, max: u32, src: usize, count: Option<usize>) -> bool {
    let record_bytes = tp.record.record_dwords() as u64 * 4;
    let fb_dev = super::super::real::list_device(this);
    let (fb_va, fb_slot, hint, first_nonzero_transition) =
        match fb_dev.as_ref().and_then(|d| feedback_for_pipeline_batch(d, pso, Some(tp), true)) {
            Some((va, slot, h, trans)) => (Some(va), slot, h, trans),
            None => (None, 0, None, false),
        };
    let batch_cap = batch_records_bytes();
    static FLOOR_MB_OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let override_mb = *FLOOR_MB_OVERRIDE.get_or_init(|| {
        parse_batch_indirect_min_mb_override(std::env::var("UCL_BATCH_INDIRECT_MIN_MB").ok().as_deref())
    });
    let mb = default_batch_indirect_min_mb_for(override_mb, batch_cap, record_bytes, hint);
    let split = tp.mesh_groups_per_record;
    let can_slice = tp.kind == "MS";
    let (region, slices) = plan_batch_indirect_slices_for_transition(
        record_bytes,
        split,
        hint,
        batch_cap,
        mb,
        can_slice,
        first_nonzero_transition,
    );
    let region = if can_slice && slices == 1 && max == 1 {
        burst_region(region, record_bytes, split, batch_cap, burst_groups())
    } else {
        region
    };
    let ty = super::super::list_x::tracked_list_type(this);
    if defer_check(true, ty, super::super::capture::on(), max, region, batch_cap).is_err() {
        return false;
    }
    // (the groups a command keeps per slice: as the draw alone, `two_pass_record_buffers_fit_what_their_draws_need`)
    let cap = record_groups(region, record_bytes, tp.mesh_groups_per_record);
    if cap == 0 {
        return false;
    }
    if slices > 1 {
        return emit_sliced_execute_indirect(
            this,
            tp,
            pso,
            raw_pso,
            sig,
            msig,
            src,
            count,
            &fb_dev,
            fb_va,
            fb_slot,
            hint,
            record_bytes,
            region,
            cap,
            slices,
        );
    }
    let Ok(records) = batch_region(this, region) else {
        clear_chain_synced(this);
        return false;
    };
    let Ok((compute, mesh)) = prepare_two_pass_pair(this, pso, tp, records) else {
        clear_chain_synced(this);
        return false;
    };
    let Ok((rewrite, block, at, _scale)) = prepare_scaled_args(this, src, count, 1, msig.byte_stride, msig.mesh_offset, tp.mesh_groups_per_record, cap, 0, fb_va, fb_slot) else {
        clear_chain_synced(this);
        return false;
    };
    if let Some(d) = &fb_dev {
        if fb_slot != 0 {
            let dk = d.as_raw() as usize;
            with(this, |s| s.fb_uses.push((dk, fb_slot, cap, tp.feedback_generation.clone())));
            track_two_pass_list(this as usize);
        }
    }
    // (the block is in INDIRECT_ARGUMENT after the run, `scratch_in_args`)
    let dred_ei = super::super::dred::dred_ei();
    let block_raw = block.as_raw() as usize;
    let before = scratch_state(with(this, |s| {
        if dred_ei {
            push_ei_ref(&mut s.ei_refs, block_raw);
            if let Some(b) = &s.batch_buf {
                push_ei_ref(&mut s.ei_refs, b.res.as_raw() as usize);
            } else if let Some(sh) = &s.shared {
                push_ei_ref(&mut s.ei_refs, sh.buf.res.as_raw() as usize);
            }
        }
        std::mem::replace(&mut s.scratch_in_args, true)
    }));
    let mesh_held = held_pso(mesh.pso);
    let work = DeferredWork::Indirect { rewrite, block: block_raw, before, companion: msig.companion_dispatch, sig, compute_at: at, mesh_at: at + msig.byte_stride as u64 };
    push_deferred(this, DeferredDraw { snap: DrawSnap { compute: Some(compute), mesh, work }, _tp: Some(tp.clone()), _mesh_pso: mesh_held, _block: Some(block), raw_pso, kind: tp.kind, size: [max, 0, 0], indirect_input: Some((src, (msig.byte_stride as usize).max(4), count)) });
    true
}

/// A reference to the pipeline `pso` for as long as a deferred draw names it.
pub(super) unsafe fn held_pso(pso: usize) -> Option<ID3D12PipelineState> {
    let p = pso as *mut c_void;
    if !super::super::real::is_adopted(p) {
        return None;
    }
    ID3D12PipelineState::from_raw_borrowed(&p).cloned()
}

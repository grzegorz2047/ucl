use super::*;

/// A deferred DispatchMesh or ExecuteIndirect as `prepare_two_pass_stage` would snapshot it,
/// draw `k` of a run with one pipeline pair: the title's root arguments of each draw give it
/// io blocks of its own; its records are region `k` of the batch buffer at `0x9000_0000`.
fn snap(k: u64, indirect: Option<usize>) -> DrawSnap {
    let records = 0x9000_0000 + k * 0x1_0000;
    let w = [0x5000_0000, 0x5100_0000, 0x5200_0000, 0x5300_0000];
    let compute = StageBind { rs: 0xC0, pso: 0xC1, views: [0x4000_0000 + k * 0x200, records, w[0], w[1], w[2], w[3]] };
    let mesh = StageBind { rs: 0xA0, pso: 0xA1, views: [0x4000_0100 + k * 0x200, records, w[0], w[1], w[2], w[3]] };
    let work = match indirect {
        None => DeferredWork::Mesh { groups: 3 + k as u32, mesh_groups: 2 * (3 + k as u32) },
        Some(block) => DeferredWork::Indirect {
            rewrite: Rewrite { rs: 0xE0, pso: 0xE1, views: [(0, 0x4100_0000 + k * 0x100), (1, 0x4100_0000 + k * 0x100), (2, 0x4200_0000 + k * 16), (3, 0x7000 + k * 32), (4, 0x4100_0000 + k * 0x100)], groups: 1 },
            block,
            before: D3D12_RESOURCE_STATE_COMMON,
            companion: 0xD0,
            sig: 0xD1,
            compute_at: k * 32,
            mesh_at: k * 32 + 16,
        },
    };
    DrawSnap { compute: Some(compute), mesh, work }
}

/// What the unbatched path records for `d`, as `make_scaled_args_buffer`,
/// `emit_two_pass_stage` and the PC calls after it record it (barriers left out).
fn unbatched_commands(d: &DrawSnap) -> Vec<Cmd> {
    let mut v = Vec::new();
    if let Some((rewrite, _, _)) = d.work.rewrite_block() {
        v.extend([Cmd::ComputeRs(rewrite.rs), Cmd::Pso(rewrite.pso)]);
        v.extend(rewrite.views.iter().map(|&(s, va)| Cmd::ComputeView(s, va)));
        v.push(Cmd::Dispatch(rewrite.groups));
    }
    if let Some(compute) = d.compute {
        v.push(Cmd::ComputeRs(compute.rs));
        v.extend(compute.views.iter().enumerate().map(|(k, &va)| Cmd::ComputeView(k as u32, va)));
        v.push(Cmd::Pso(compute.pso));
        v.push(match d.work {
            DeferredWork::Mesh { groups, .. } => Cmd::Dispatch(groups),
            DeferredWork::Indirect { block, companion, compute_at, .. } => {
                Cmd::Indirect { sig: companion, max: 1, buf: block, at: compute_at, graphics: false }
            }
            DeferredWork::DirectMesh { .. } | DeferredWork::DirectMeshIndirect { .. } => unreachable!(),
        });
    }
    v.push(Cmd::GraphicsRs(d.mesh.rs));
    v.extend(d.mesh.views.iter().enumerate().map(|(k, &va)| Cmd::GraphicsView(k as u32, va)));
    v.push(Cmd::Pso(d.mesh.pso));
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
    v
}

fn steps(draws: &[DrawSnap]) -> Vec<Step> {
    draws.iter().map(|&d| Step::Draw(d)).collect()
}

/// `snap` with the pipeline pair `pipe` (its compute pass's and mesh pass's PC pipelines).
fn snap_on(k: u64, pipe: usize, indirect: Option<usize>) -> DrawSnap {
    let mut d = snap(k, indirect);
    if let Some(c) = d.compute.as_mut() {
        c.pso += pipe * 0x10;
    }
    d.mesh.pso += pipe * 0x10;
    d
}

/// A run across the title's SetPipelineState calls (DispatchMesh and ExecuteIndirect draws
/// on two pipelines, root arguments set between them): the compute passes each with their
/// draw's pipeline, then the mesh passes with each pipeline set (`real::bind_pipeline`, with
/// the depth bias and the rest it records) between them where the title made it, and each
/// mesh pass with its own pipeline after it – what the unbatched path gives every call, in
/// the order it gives the mesh passes and the sets.
#[test]
fn a_run_goes_on_across_pipeline_sets_in_the_titles_order() {
    let (a, b) = (0x7A00usize, 0x7B00usize);
    let run = vec![
        Step::Draw(snap_on(0, 0, None)),
        Step::Draw(snap_on(1, 0, Some(0xB1))),
        Step::Bind(b),
        Step::Draw(snap_on(2, 1, None)),
        Step::Draw(snap_on(3, 1, Some(0xB1))),
        Step::Bind(a),
        Step::Draw(snap_on(4, 0, None)),
    ];
    let cmds = batch_commands(&run, 0x900, false);
    let batched = calls(&cmds);
    let mut alone = Vec::new();
    for s in &run {
        match s {
            Step::Bind(p) => alone.push(calls(&[Cmd::Bind(*p)])[0].clone()),
            Step::StencilRef(r) => alone.push(calls(&[Cmd::StencilRef(*r)])[0].clone()),
            Step::Topology(t) => alone.push(calls(&[Cmd::Topology(*t)])[0].clone()),
            Step::Scissors(r) => alone.push(calls(&[Cmd::Scissors(r.clone())])[0].clone()),
            Step::Viewports(vp) => alone.push(calls(&[Cmd::Viewports(vp.clone())])[0].clone()),
            Step::BlendFactor(b) => alone.push(calls(&[Cmd::BlendFactor(*b)])[0].clone()),
            Step::DepthBounds(mn, mx) => alone.push(calls(&[Cmd::DepthBounds(*mn, *mx)])[0].clone()),
            Step::DepthBias(a, b, c) => alone.push(calls(&[Cmd::DepthBias(*a, *b, *c)])[0].clone()),
            Step::Draw(d) => alone.extend(calls(&unbatched_commands(d))),
        }
    }
    // the mesh passes and the pipeline sets: the same calls with the same state, in order
    let mesh_side = |c: &[Call]| -> Vec<Call> { c.iter().filter(|x| matches!(x.call, Cmd::Bind(_) | Cmd::DispatchMesh(_) | Cmd::Indirect { graphics: true, .. })).cloned().collect() };
    assert_eq!(mesh_side(&batched), mesh_side(&alone));
    assert_eq!(mesh_side(&batched).iter().map(|x| matches!(x.call, Cmd::Bind(_))).collect::<Vec<_>>(), [false, false, true, false, false, true, false]);
    // the compute passes and rewrites: each with its draw's pipeline, root signature, views
    let compute_side = |c: &[Call]| -> Vec<Call> { c.iter().filter(|x| matches!(x.call, Cmd::Dispatch(_) | Cmd::Indirect { graphics: false, .. })).cloned().collect() };
    let (mut got, mut want) = (compute_side(&batched), compute_side(&alone));
    got.sort_by_key(|x| (x.pso, format!("{:?}", x.call)));
    want.sort_by_key(|x| (x.pso, format!("{:?}", x.call)));
    assert_eq!(got, want);
    // no pipeline set among the compute passes; a mesh pass sets its pipeline after a set
    let first_mesh = cmds.iter().position(|c| matches!(c, Cmd::TimesBegin(Some(_)))).unwrap();
    assert!(!cmds[..first_mesh].iter().any(|c| matches!(c, Cmd::Bind(_))));
    for (i, c) in cmds.iter().enumerate() {
        if matches!(c, Cmd::Bind(_)) {
            let next_pso = cmds[i..].iter().position(|c| matches!(c, Cmd::Pso(_))).unwrap();
            let next_call = cmds[i..].iter().position(|c| matches!(c, Cmd::DispatchMesh(_) | Cmd::Indirect { .. })).unwrap();
            assert!(next_pso < next_call, "the mesh pass after a set binds its own pipeline");
        }
    }
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).count(), 3, "still three ResourceBarrier calls");
}

/// A run with the title's stencil reference, topology and scissor sets between its draws: the
/// sets come among the mesh passes where the title made them (each mesh pass draws with the
/// state of its draw, as the unbatched path gives it), none among the compute passes.
#[test]
fn state_sets_in_a_run_come_between_the_mesh_passes_in_the_titles_order() {
    let vp0 = [0.0f32.to_bits(), 0.0f32.to_bits(), 1280.0f32.to_bits(), 720.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()];
    let bf0 = Some([1.0f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits()]);
    let run = vec![
        Step::Draw(snap(0, None)),
        Step::StencilRef(3),
        Step::Viewports(vec![vp0]),
        Step::Draw(snap(1, Some(0xB1))),
        Step::Scissors(vec![[0, 0, 640, 360]]),
        Step::BlendFactor(bf0),
        Step::DepthBounds(0.1f32.to_bits(), 0.9f32.to_bits()),
        Step::DepthBias(1.0f32.to_bits(), 0.0f32.to_bits(), 2.0f32.to_bits()),
        Step::Topology(4),
        Step::Draw(snap(2, None)),
        Step::Scissors(Vec::new()),
        Step::BlendFactor(None),
        Step::Draw(snap(3, None)),
    ];
    let cmds = batch_commands(&run, 0x900, false);
    let mut alone = Vec::new();
    for s in &run {
        match s {
            Step::StencilRef(r) => alone.push(Cmd::StencilRef(*r)),
            Step::Topology(t) => alone.push(Cmd::Topology(*t)),
            Step::Scissors(r) => alone.push(Cmd::Scissors(r.clone())),
            Step::Viewports(vp) => alone.push(Cmd::Viewports(vp.clone())),
            Step::BlendFactor(b) => alone.push(Cmd::BlendFactor(*b)),
            Step::DepthBounds(mn, mx) => alone.push(Cmd::DepthBounds(*mn, *mx)),
            Step::DepthBias(a, b, c) => alone.push(Cmd::DepthBias(*a, *b, *c)),
            Step::Draw(d) => alone.extend(unbatched_commands(d)),
            Step::Bind(p) => alone.push(Cmd::Bind(*p)),
        }
    }
    let is_state = |x: &Cmd| {
        matches!(
            x,
            Cmd::StencilRef(_)
                | Cmd::Topology(_)
                | Cmd::Scissors(_)
                | Cmd::Viewports(_)
                | Cmd::BlendFactor(_)
                | Cmd::DepthBounds(..)
                | Cmd::DepthBias(..)
        )
    };
    let mesh_side = |c: &[Cmd]| -> Vec<Cmd> {
        c.iter()
            .filter(|x| is_state(x) || matches!(x, Cmd::DispatchMesh(_) | Cmd::Indirect { graphics: true, .. }))
            .cloned()
            .collect()
    };
    assert_eq!(mesh_side(&cmds), mesh_side(&alone));
    let first_mesh = cmds.iter().position(|c| matches!(c, Cmd::TimesBegin(Some(_)))).unwrap();
    assert!(!cmds[..first_mesh].iter().any(is_state), "no state set among the compute passes");
}

/// SetPipelineState with no deferred draws binds as it always did; with them a two-pass
/// pipeline goes into the run and any other pipeline records the run first. Into the run, it
/// becomes the pipeline the next draws resolve, and nothing is recorded yet.
#[test]
fn set_pipeline_state_goes_into_a_run_only_with_a_two_pass_pipeline() {
    assert_eq!(on_pipeline(false, true), OnPipeline::Bind);
    assert_eq!(on_pipeline(false, false), OnPipeline::Bind);
    assert_eq!(on_pipeline(true, true), OnPipeline::Queue);
    assert_eq!(on_pipeline(true, false), OnPipeline::FlushThenBind);
    let list = 0x7500_0041usize as *mut c_void;
    let pso = 0x7C00_0041usize;
    real::register_two_pass_for_test(pso, "MS");
    with(list, |s| s.deferred.push(RunItem::Draw(dummy_draw())));
    mark_deferring(list);
    unsafe { set_pipeline_state(list, pso as *mut c_void) };
    assert_eq!(with(list, |s| s.pso), pso);
    assert_eq!(with(list, |s| s.deferred.iter().map(RunItem::step).collect::<Vec<_>>()), [Step::Draw(snap(0, None)), Step::Bind(pso)]);
    assert!(DEFERRING.contains(list as usize), "still deferring");
    forget(list);
}

/// SetDescriptorHeaps between deferred draws records the run first (the heap a pass reads its
/// views and samplers from is the one bound when it was deferred), as do render target,
/// barrier and other calls; the log names the call that ended each run.
#[test]
fn set_descriptor_heaps_between_deferred_draws_records_the_run_first() {
    for newer in [false, true] {
        assert!(flush_wanted(32, newer, true, true));
    }
    assert_eq!(super::super::super::real::list_slot_name(32), "SetDescriptorHeaps");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(32)), false), "SetDescriptorHeaps");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(26)), false), "ResourceBarrier");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(50)), false), "OMSetRenderTargets");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(12)), false), "DrawInstanced");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(29)), false), "EndQuery");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(93)), false), "console list method #93");
    assert_eq!(run_end_name(run_end_index(RunEnd::Call(93)), true), "console list slot #93 (newer layout)");
    assert_eq!(run_end_name(run_end_index(RunEnd::Pipeline), false), "SetPipelineState to a pipeline that is not two-pass");
    assert_eq!(run_end_name(run_end_index(RunEnd::Close), false), "Close");
}

fn dummy_draw() -> DeferredDraw {
    DeferredDraw {
        snap: snap(0, None),
        _tp: Some(Arc::new(super::super::super::real::TwoPassPso { feedback_generation: Default::default(), compute: 0, compute_hash: 0, compute_rs: 0, mesh_rs: 0, record: Default::default(), mesh_groups_per_record: 1, draw: Default::default(), kind: "MS" })),
        _mesh_pso: None,
        _block: None,
        raw_pso: 0,
        kind: "MS",
        size: [1, 1, 1],
        indirect_input: None,
    }
}

/// A run of N DispatchMesh draws, the title's root arguments set between them (an io block
/// each): every compute pass, then one ResourceBarrier call (a UAV barrier on the records),
/// then every mesh pass in the title's order; the root signatures and pipelines set once,
/// each pass with all its root views. After a run whose mesh passes may still read the
/// records, one barrier on them first.
#[test]
fn a_run_of_deferred_draws_records_its_compute_passes_then_one_barrier_then_its_mesh_passes() {
    let n = 5;
    let draws: Vec<DrawSnap> = (0..n).map(|k| snap(k, None)).collect();
    let cmds = batch_commands(&steps(&draws), 0x900, false);
    let mut want = vec![Cmd::TimesBegin(None), Cmd::ComputeRs(0xC0), Cmd::Pso(0xC1)];
    for (i, d) in draws.iter().enumerate() {
        // Draw 0 sets all 6 root UAVs; subsequent draws with the same root signature skip
        // unchanged UMA window slots `u2..u5` and only update `u0` (io) and `u1` (records).
        let compute = d.compute.unwrap();
        let slots = if i == 0 { 0..compute.views.len() } else { 0..2 };
        want.extend(slots.map(|k| Cmd::ComputeView(k as u32, compute.views[k])));
        let DeferredWork::Mesh { groups, .. } = d.work else { unreachable!() };
        want.push(Cmd::Dispatch(groups));
    }
    want.extend([Cmd::TimesEnd, Cmd::Barriers { all: false, uavs: vec![0x900], transitions: vec![] }]);
    for (i, d) in draws.iter().enumerate() {
        want.push(Cmd::TimesBegin(Some(i)));
        if i == 0 {
            want.extend([Cmd::GraphicsRs(0xA0), Cmd::Pso(0xA1)]);
        }
        let slots = if i == 0 { 0..d.mesh.views.len() } else { 0..2 };
        want.extend(slots.map(|k| Cmd::GraphicsView(k as u32, d.mesh.views[k])));
        let DeferredWork::Mesh { mesh_groups, .. } = d.work else { unreachable!() };
        want.extend([Cmd::DispatchMesh([mesh_groups, 1, 1]), Cmd::TimesEnd]);
    }
    assert_eq!(cmds, want);
    let barriers = |c: &[Cmd]| c.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).count();
    assert_eq!(barriers(&cmds), 1, "one ResourceBarrier call for the run");
    let after_open = batch_commands(&steps(&draws), 0x900, true);
    assert_eq!(after_open[0], Cmd::Barriers { all: false, uavs: vec![0x900], transitions: vec![] }, "the last run's mesh passes first");
    assert_eq!(after_open[1..], cmds[..]);
}

/// ExecuteIndirect draws in a run: one ResourceBarrier call before the argument rewrites (a
/// UAV barrier on all resources and each argument block, once, from the state it was in, to
/// UNORDERED_ACCESS), the rewrites, one call taking the blocks to INDIRECT_ARGUMENT, the
/// compute passes, one barrier on the records, the mesh passes.
#[test]
fn a_run_of_deferred_execute_indirects_rewrites_every_argument_first() {
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;
    let mut draws: Vec<DrawSnap> = vec![snap(0, Some(0xB1)), snap(1, None), snap(2, Some(0xB1)), snap(3, Some(0xB2))];
    if let DeferredWork::Indirect { before, .. } = &mut draws[2].work {
        // (a later draw in the block found it left in INDIRECT_ARGUMENT by the first)
        *before = ARGS;
    }
    let cmds = batch_commands(&steps(&draws), 0x900, true);
    let barriers: Vec<&Cmd> = cmds.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers,
        [
            &Cmd::Barriers { all: true, uavs: vec![], transitions: vec![(0xB1, D3D12_RESOURCE_STATE_COMMON, UAV), (0xB2, D3D12_RESOURCE_STATE_COMMON, UAV)] },
            &Cmd::Barriers { all: false, uavs: vec![], transitions: vec![(0xB1, UAV, ARGS), (0xB2, UAV, ARGS)] },
            &Cmd::Barriers { all: false, uavs: vec![0x900], transitions: vec![] },
        ]
    );
    let at = |c: &Cmd| cmds.iter().position(|x| x == c).unwrap();
    let c = calls(&cmds);
    // three rewrites, four compute passes, four mesh passes, in that order
    let kinds: Vec<u8> = c.iter().map(|x| if x.pso == 0xE1 { 0 } else if x.pso == 0xC1 { 1 } else { 2 }).collect();
    assert_eq!(kinds, [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
    assert!(at(barriers[1]) > at(&Cmd::Dispatch(1)) && at(barriers[1]) < at(&Cmd::Indirect { sig: 0xD0, max: 1, buf: 0xB1, at: 0, graphics: false }));
}

/// Each draw of a run runs every call – the rewrite, the compute pass, the mesh pass – with the
/// pipeline, root signature and root views the unbatched path gives it, and its mesh passes
/// keep the title's order.
#[test]
fn deferred_draws_run_with_what_the_unbatched_path_gives_them() {
    let draws: Vec<DrawSnap> = (0..6).map(|k| snap(k, (k % 2 == 1).then_some(0xB0 + k as usize / 4))).collect();
    let batched = calls(&batch_commands(&steps(&draws), 0x900, false));
    let alone: Vec<Vec<Call>> = draws.iter().map(|d| calls(&unbatched_commands(d))).collect();
    let indirect: Vec<usize> = (0..draws.len()).filter(|&k| matches!(draws[k].work, DeferredWork::Indirect { .. })).collect();
    let rewrites: Vec<Call> = indirect.iter().map(|&k| alone[k][0].clone()).collect();
    let compute: Vec<Call> = alone.iter().map(|c| c[c.len() - 2].clone()).collect();
    let mesh: Vec<Call> = alone.iter().map(|c| c[c.len() - 1].clone()).collect();
    let want: Vec<Call> = rewrites.into_iter().chain(compute).chain(mesh).collect();
    assert_eq!(batched, want);
}

/// A run goes on only across the title's root signature and root argument sets, the calls
/// that record nothing, and DispatchMesh / ExecuteIndirect (at their slots of the title's
/// layout): every other title call records it first. Calls from UCL or the runtime, and calls
/// on a list with nothing deferred, do not.
#[test]
fn a_title_call_records_the_deferred_draws_first_unless_it_cannot_change_them() {
    for newer in [false, true] {
        let kept: Vec<usize> = (0..600).filter(|&s| keeps_two_pass_batch(s, newer)).collect();
        let (ei, db, bias, dm) = if newer { (61, 70, 96, 129) } else { (59, 68, 94, 127) };
        let mut want: Vec<usize> = (0..=8).chain(20..=25).chain(33..=46).chain([ei, db, bias, dm]).collect();
        if newer {
            want.push(142);
        }
        assert_eq!(kept, want, "newer layout: {newer}");
        // pipelines, barriers, draws, dispatches, copies, clears, heaps,
        // queries, predication, bundles, markers, Close, Reset, the console's own methods
        for slot in [26, 12, 13, 14, 15, 16, 17, 18, 19, 27, 28, 29, 30, 31, 32, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 9, 10, 11, 60, 67, 78, 81, 85, 93, 104, 105, 106, 124, 125, 139, 146, 148] {
            assert!(flush_wanted(slot, newer, true, true), "slot {slot}, newer layout: {newer}");
        }
        // the other layout's DispatchMesh / ExecuteIndirect / DepthBounds / DepthBias slots are other methods there
        let (other_ei, other_db, other_bias, other_dm) = if newer { (59, 68, 94, 127) } else { (61, 70, 96, 129) };
        assert!(flush_wanted(other_ei, newer, true, true) && flush_wanted(other_dm, newer, true, true));
        assert!(flush_wanted(other_db, newer, true, true) && flush_wanted(other_bias, newer, true, true));
        assert!(!flush_wanted(ei, newer, true, true) && !flush_wanted(36, newer, true, true));
        assert!(!flush_wanted(25, newer, false, true), "UCL's own calls");
        assert!(!flush_wanted(25, newer, true, false), "nothing deferred");
    }
}

/// A two-pass draw is deferred only on a direct list, without a capture, as one command, with
/// records that fit a batch record buffer; otherwise the run is recorded and it goes at once.
#[test]
fn only_single_two_pass_draws_on_direct_lists_are_deferred() {
    let direct = Some(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let mib = 1u64 << 20;
    assert_eq!(defer_check(true, direct, false, 1, 32 * mib, 128 * mib), Ok(()));
    assert_eq!(defer_check(true, direct, false, 1, 128 * mib, 128 * mib), Ok(()));
    assert_eq!(defer_check(false, direct, false, 1, mib, 128 * mib), Err(NoDefer::Off));
    for ty in [Some(D3D12_COMMAND_LIST_TYPE_BUNDLE), Some(D3D12_COMMAND_LIST_TYPE_COMPUTE), None] {
        assert_eq!(defer_check(true, ty, false, 1, mib, 128 * mib), Err(NoDefer::NotDirect));
    }
    assert_eq!(defer_check(true, direct, true, 1, mib, 128 * mib), Err(NoDefer::Capture));
    for commands in [0, 2, 64] {
        assert_eq!(defer_check(true, direct, false, commands, mib, 128 * mib), Err(NoDefer::Commands));
    }
    assert_eq!(defer_check(true, direct, false, 1, 128 * mib + 256, 128 * mib), Err(NoDefer::TooBig));
}

/// Each deferred draw has a region of its own in the batch record buffer, one after the other
/// (256-aligned, as much as the draw alone would have); one that does not fit after them has
/// the run recorded first and starts again at the start. An ExecuteIndirect keeps the groups
/// it had alone.
#[test]
fn deferred_draws_take_regions_of_their_own_until_the_buffer_is_full() {
    let mib = 1u64 << 20;
    assert_eq!(batch_region_bytes(2 * 47_632), 95_488);
    assert_eq!(batch_region_bytes(0), 256);
    let (mut used, mut at) = (0, Vec::new());
    for need in [95_264u64, 32 * mib, 32 * mib, 32 * mib, 32 * mib] {
        let region = batch_region_bytes(need);
        let place = batch_place(used, region, 128 * mib);
        at.push(place);
        used = place.unwrap_or(0) + region;
    }
    assert_eq!(at, [Some(0), Some(95_488), Some(95_488 + 32 * mib), Some(95_488 + 64 * mib), None], "the fifth after a recorded run");
    assert_eq!(batch_place(96 * mib, 32 * mib, 128 * mib), Some(96 * mib), "up to the end");
    assert_eq!(batch_place(u64::MAX - 8, 256, 128 * mib), None);
    for record in [64u64, 4_096, 47_632, 300_000] {
        for split in [1u32, 3] {
            let need = indirect_record_need(record, split);
            assert_eq!(record_groups(batch_region_bytes(need), record, split), record_groups(record_buffer_bytes(need), record, split), "{record} B, split {split}");
        }
    }
}

/// A recording that ends with deferred draws (a Reset with no Close, a list let go) drops them,
/// the list is no longer counted as deferring, and its batch record buffer goes with its others.
#[test]
fn a_recording_that_ends_drops_its_deferred_draws() {
    let list = 0x7500_0031usize as *mut c_void;
    let draw = || DeferredDraw {
        snap: snap(0, None),
        _tp: Some(Arc::new(super::super::super::real::TwoPassPso { feedback_generation: Default::default(), compute: 0, compute_hash: 0, compute_rs: 0, mesh_rs: 0, record: Default::default(), mesh_groups_per_record: 1, draw: Default::default(), kind: "MS" })),
        _mesh_pso: None,
        _block: None,
        raw_pso: 0,
        kind: "MS",
        size: [1, 1, 1],
        indirect_input: None,
    };
    let before = DEFERRING_LISTS.load(Ordering::Relaxed);
    with(list, |s| s.deferred.extend([RunItem::Draw(draw()), RunItem::Draw(draw())]));
    mark_deferring(list);
    mark_deferring(list);
    assert!(DEFERRING.contains(list as usize));
    reset(list, 0, 0);
    assert!(!DEFERRING.contains(list as usize));
    assert!(with(list, |s| s.deferred.is_empty() && s.batch_buf.is_none() && !s.batch_open));
    with(list, |s| s.deferred.push(RunItem::Draw(draw())));
    mark_deferring(list);
    forget(list);
    assert!(!DEFERRING.contains(list as usize));
    // (other tests' lists may come and go meanwhile; this one is counted once and gone)
    assert!(DEFERRING_LISTS.load(Ordering::Relaxed) <= before + 1);
}

#[test]
fn default_batch_record_size_scales_down_on_6gib_caps() {
    let mib = 1u64 << 20;
    assert_eq!(default_batch_records_bytes(256 * mib), 32 * mib);
    assert_eq!(default_batch_records_bytes(512 * mib), 64 * mib);
    assert_eq!(default_batch_records_bytes(1024 * mib), 64 * mib);
    assert_eq!(default_batch_records_bytes(2048 * mib), 64 * mib);
}

#[test]
fn batch_indirect_record_need_uses_safe_floor_and_4x_headroom() {
    let mib = 1u64 << 20;
    let small_rec = 2_048u64;
    let cap = 64 * mib;
    // Cold (None) keeps full indirect_record_need (32 MiB) capped at batch_cap.
    assert_eq!(indirect_record_need_batch(small_rec, 1, None, cap), 32 * mib);
    // Previously frustum-culled small-record PSO (Some(0), < LARGE_RECORD_THRESHOLD) keeps at
    // least BATCH_INDIRECT_MIN (4 MiB), never shrinking to RECORD_MIN (256 KiB).
    assert_eq!(indirect_record_need_batch(small_rec, 1, Some(0), cap), BATCH_INDIRECT_MIN);
    // Small non-zero hint stays at least BATCH_INDIRECT_MIN.
    assert_eq!(indirect_record_need_batch(small_rec, 1, Some(16), cap), BATCH_INDIRECT_MIN);
    // Larger non-zero hint reserves 4x records (e.g. 1024 * 4 * 2 KiB = 8 MiB).
    assert_eq!(indirect_record_need_batch(small_rec, 1, Some(1024), cap), 8 * mib);
    // Very large hint is capped at indirect_record_need and batch_cap.
    assert_eq!(indirect_record_need_batch(small_rec, 1, Some(10_000), cap), 32 * mib);
    assert_eq!(indirect_record_need_batch(small_rec, 1, Some(10_000), 16 * mib), 16 * mib);
    // Records >= LARGE_RECORD_THRESHOLD (4096 B) get LARGE_BATCH_INDIRECT_MIN (8 MiB) floor.
    let large_rec = 4_096u64;
    assert_eq!(indirect_record_need_batch(large_rec, 1, Some(0), cap), LARGE_BATCH_INDIRECT_MIN);
    assert_eq!(indirect_record_need_batch(large_rec, 1, Some(16), cap), LARGE_BATCH_INDIRECT_MIN);
    assert_eq!(indirect_record_need_batch(large_rec, 1, Some(1024), cap), 16 * mib);
}

#[test]
fn indirect_feedback_slot_peak_ever_does_not_decay_past_history_ring() {
    let mut slot = IndirectFeedbackSlot::new();
    assert_eq!(slot.hint(), None);
    // Initial culled window records Some(0).
    slot.apply_window(1);
    assert_eq!(slot.hint(), Some(0));
    // Spike to 600 groups updates peak_ever.
    slot.apply_window(601);
    assert_eq!(slot.hint(), Some(600));
    // 20 subsequent small windows (exceeding FEEDBACK_HISTORY = 16) must not decay below peak_ever.
    for _ in 0..20 {
        slot.apply_window(11);
    }
    assert_eq!(slot.hint(), Some(600));
    // Higher spike raises peak_ever monotonically.
    slot.apply_window(1201);
    assert_eq!(slot.hint(), Some(1200));
}

#[test]
fn batched_indirect_scoped_barriers_cover_all_inputs_and_open_records() {
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    // Two indirect draws spanning UMA windows 0x10 / 0x20 plus unique UAV console buffers 0xA0 / 0xA1.
    let d0 = plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(Some((0xA0, true)))), false, None, false, None);
    let d1 = plan_scaled_args_barriers(true, Some(0x20), false, Some(Ok(Some((0xA1, true)))), true, Some(0x10), false, Some(Ok(Some((0xA0, true)))));
    let draws: Vec<DrawSnap> = vec![snap(0, Some(0xB1)), snap(1, None), snap(2, Some(0xB2))];

    // 1. open == false, uav_dirty == false: Barrier 1 scopes strictly to deduplicated input UMA windows + UAV console buffers,
    //    coalesced with block transitions; Barrier 2 transitions blocks UAV -> ARGS; Barrier 3 scopes to records.
    let uavs_closed = plan_batch_indirect_uavs(&[d0.clone(), d1.clone()], 0x900, false, false).expect("clean scoped plan");
    assert_eq!(uavs_closed, vec![0x10, 0xA0, 0x20, 0xA1]);
    let cmds_closed = batch_commands_with(&steps(&draws), 0x900, false, false, Some(&uavs_closed));
    let barriers_closed: Vec<&Cmd> = cmds_closed.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers_closed,
        [
            &Cmd::Barriers {
                all: false,
                uavs: vec![0x10, 0xA0, 0x20, 0xA1],
                transitions: vec![(0xB1, D3D12_RESOURCE_STATE_COMMON, UAV), (0xB2, D3D12_RESOURCE_STATE_COMMON, UAV)],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![],
                transitions: vec![(0xB1, UAV, ARGS), (0xB2, UAV, ARGS)],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![0x900],
                transitions: vec![],
            },
        ]
    );

    // 2. open == true, uav_dirty == false: previous run's mesh passes may still read `records` (0x900), so Barrier 1 MUST
    //    include `records` alongside every indirect input target (both in planner and in batch_commands_with).
    let uavs_open = plan_batch_indirect_uavs(&[d0, d1], 0x900, true, false).expect("clean scoped plan with open records");
    assert_eq!(uavs_open, vec![0x10, 0xA0, 0x20, 0xA1, 0x900]);
    let cmds_open = batch_commands_with(&steps(&draws), 0x900, true, false, Some(&uavs_closed));
    let barriers_open: Vec<&Cmd> = cmds_open.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers_open[0],
        &Cmd::Barriers {
            all: false,
            uavs: vec![0x10, 0xA0, 0x20, 0xA1, 0x900],
            transitions: vec![(0xB1, D3D12_RESOURCE_STATE_COMMON, UAV), (0xB2, D3D12_RESOURCE_STATE_COMMON, UAV)],
        },
        "batch_commands_with must always include open records in Barrier 1 even if caller omitted it"
    );
}

#[test]
fn batched_indirect_scoped_barriers_fail_closed_on_aliased_or_ambiguous_draw() {
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    let clean = plan_scaled_args_barriers(true, Some(0x10), false, Some(Ok(None)), false, None, false, None);
    let placed_overlap = plan_scaled_args_barriers(true, Some(0x20), true, Some(Ok(None)), false, None, false, None);
    let multi_alias = plan_scaled_args_barriers(true, Some(0x20), false, Some(Err(())), false, None, false, None);

    // Any single aliased / placed-overlapping / empty / zero / dirty-UAV draw fails the whole batch closed to None.
    assert_eq!(plan_batch_indirect_uavs(&[clean.clone(), placed_overlap], 0x900, false, false), None);
    assert_eq!(plan_batch_indirect_uavs(&[clean.clone(), multi_alias], 0x900, true, false), None);
    assert_eq!(plan_batch_indirect_uavs(&[clean.clone(), Some(vec![])], 0x900, false, false), None);
    assert_eq!(plan_batch_indirect_uavs(&[clean.clone(), Some(vec![0])], 0x900, false, false), None);
    assert_eq!(plan_batch_indirect_uavs(&[clean.clone()], 0, true, false), None, "open without valid records must fail closed");
    assert_eq!(plan_batch_indirect_uavs(&[], 0x900, false, false), None);
    assert_eq!(
        plan_batch_indirect_uavs(&[clean], 0x900, false, true),
        None,
        "uav_dirty=true must ALWAYS fail Barrier 1 closed to global UAV(NULL)"
    );

    // batch_commands_with also fails closed to `all: true` on uav_dirty=true, None, empty slice, zero handle, or open with records == 0.
    let draws: Vec<DrawSnap> = vec![snap(0, Some(0xB1))];
    for (records, open, uav_dirty, arg) in [
        (0x900, false, false, None),
        (0x900, false, false, Some(&[][..])),
        (0x900, false, false, Some(&[0x10, 0][..])),
        (0, true, false, Some(&[0x10][..])),
        (0x900, false, true, Some(&[0x10][..])),
        (0x900, true, true, Some(&[0x10, 0x900][..])),
    ] {
        let cmds = batch_commands_with(&steps(&draws), records, open, uav_dirty, arg);
        assert_eq!(
            cmds[0],
            Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![(0xB1, D3D12_RESOURCE_STATE_COMMON, UAV)],
            }
        );
    }
}

#[test]
fn scoped_batch_indirect_barriers_switch_defaults_off_and_toggles_independently() {
    use super::super::super::barrier_stats;

    // Default must be off so existing `UCL_SCOPED_INDIRECT_BARRIERS=1` runs stay unchanged.
    assert!(!barrier_stats::scoped_batch_indirect_barriers_enabled());
    assert!(!barrier_stats::parse_scoped_batch_indirect_barriers(None));
    assert!(!barrier_stats::parse_scoped_batch_indirect_barriers(Some("")));
    assert!(!barrier_stats::parse_scoped_batch_indirect_barriers(Some("0")));
    assert!(!barrier_stats::parse_scoped_batch_indirect_barriers(Some("false")));
    assert!(!barrier_stats::parse_scoped_batch_indirect_barriers(Some("2")));
    assert!(barrier_stats::parse_scoped_batch_indirect_barriers(Some("1")));
    assert!(barrier_stats::parse_scoped_batch_indirect_barriers(Some(" 1 ")));

    // With switch off, `probe_batch_indirect_uavs` immediately returns (empty, None).
    let list_key = 0x7E57_D101usize as *mut c_void;
    forget(list_key);
    let mut indirect_draw = dummy_draw();
    indirect_draw.snap = snap(0, Some(0xB1));
    indirect_draw.indirect_input = Some((0x1000, 16, None));
    let (retain_off, uavs_off) = unsafe { probe_batch_indirect_uavs(list_key, &[&indirect_draw], 0x900, false) };
    assert!(retain_off.is_empty());
    assert_eq!(uavs_off, None);

    // Even with `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1`, a dirty list (`is_uav_dirty(this) == true`,
    // e.g. fresh list or after skinning/vertex-gen dispatches) MUST fail Barrier 1 closed to `None` (`all: true`).
    {
        let _guard = barrier_stats::set_scoped_batch_indirect_barriers_for_test(true);
        assert!(barrier_stats::scoped_batch_indirect_barriers_enabled());
        assert!(!barrier_stats::scoped_indirect_barriers_enabled());

        assert!(is_uav_dirty(list_key), "fresh list must start uav_dirty");
        let (retain_dirty, uavs_dirty) = unsafe { probe_batch_indirect_uavs(list_key, &[&indirect_draw], 0x900, false) };
        assert!(retain_dirty.is_empty());
        assert_eq!(uavs_dirty, None, "dirty list must fail Barrier 1 closed even with switch enabled");

        clear_uav_dirty(list_key);
        mark_uav_dirty(list_key);
        assert!(is_uav_dirty(list_key));
        let (retain_redirty, uavs_redirty) = unsafe { probe_batch_indirect_uavs(list_key, &[&indirect_draw], 0x900, true) };
        assert!(retain_redirty.is_empty());
        assert_eq!(uavs_redirty, None, "re-dirtied list after GPU work must fail Barrier 1 closed");
    }
    forget(list_key);
    assert!(!barrier_stats::scoped_batch_indirect_barriers_enabled());
}

#[test]
fn emit_commands_and_resource_barriers_route_global_uav_through_enhanced_barriers() {
    use super::super::super::barrier_stats;
    use super::super::super::list_x::enhanced_barriers;
    use std::sync::atomic::AtomicUsize;

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        refs: AtomicUsize,
    }
    unsafe extern "system" fn res_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeRes)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CapturedLegacyBarrier {
        Uav(usize),
        Transition {
            res: usize,
            subresource: u32,
            before: D3D12_RESOURCE_STATES,
            after: D3D12_RESOURCE_STATES,
        },
        Other(i32),
    }

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        ty: D3D12_COMMAND_LIST_TYPE,
        legacy_calls: AtomicUsize,
        legacy_barriers: Mutex<Vec<CapturedLegacyBarrier>>,
    }
    unsafe extern "system" fn list_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        (*(this as *const FakeList)).ty
    }
    unsafe extern "system" fn list_resource_barrier(this: *mut c_void, n: u32, p: *const D3D12_RESOURCE_BARRIER) {
        let obj = &*(this as *const FakeList);
        obj.legacy_calls.fetch_add(1, Ordering::SeqCst);
        let slice = std::slice::from_raw_parts(p, n as usize);
        let mut out = obj.legacy_barriers.lock().unwrap();
        for b in slice {
            let item = if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                let raw = (&*(*b.Anonymous.UAV).pResource as *const Option<ID3D12Resource>).cast::<usize>().read();
                CapturedLegacyBarrier::Uav(raw)
            } else if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                let tr = &*b.Anonymous.Transition;
                let raw = (&*tr.pResource as *const Option<ID3D12Resource>).cast::<usize>().read();
                CapturedLegacyBarrier::Transition {
                    res: raw,
                    subresource: tr.Subresource,
                    before: tr.StateBefore,
                    after: tr.StateAfter,
                }
            } else {
                CapturedLegacyBarrier::Other(b.Type.0)
            };
            out.push(item);
        }
    }

    let mut res_vt = Box::new([0usize; 16]);
    res_vt[1] = res_add_ref as usize;
    res_vt[2] = res_release as usize;
    let res_obj = Box::new(FakeRes {
        vt: res_vt.as_ptr(),
        refs: AtomicUsize::new(1),
    });
    let res_raw = &*res_obj as *const FakeRes as usize;
    let res_ptr = res_raw as *mut c_void;

    // Include >= 82 slots so `emit_commands` reading `orig_fn(this, 59)` and `orig_fn(this, 79)`
    // stays safely in bounds.
    let mut orig_vt = Box::new([0usize; 82]);
    orig_vt[8] = list_get_type as usize;
    orig_vt[26] = list_resource_barrier as usize;
    let mut ext_vt = Box::new([0usize; 83]);
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt[..]);

    let direct_obj = Box::new(FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        legacy_calls: AtomicUsize::new(0),
        legacy_barriers: Mutex::new(Vec::new()),
    });
    let comp_obj = Box::new(FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
        legacy_calls: AtomicUsize::new(0),
        legacy_barriers: Mutex::new(Vec::new()),
    });
    let direct_ptr = &*direct_obj as *const FakeList as *mut c_void;
    let comp_ptr = &*comp_obj as *const FakeList as *mut c_void;
    forget(direct_ptr);
    forget(comp_ptr);

    let take_legacy = |obj: &FakeList| -> (usize, Vec<CapturedLegacyBarrier>) {
        (
            obj.legacy_calls.swap(0, Ordering::SeqCst),
            std::mem::take(&mut *obj.legacy_barriers.lock().unwrap()),
        )
    };

    let spy_allow = Arc::new(AtomicBool::new(true));
    let spy_allow_cb = spy_allow.clone();
    let spy_events: Arc<Mutex<Vec<(usize, D3D12_BARRIER_TYPE, Option<D3D12_GLOBAL_BARRIER>)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let spy_events_cb = spy_events.clone();
    let _spy = enhanced_barriers::set_barrier_spy_for_test(move |list, groups| {
        if !spy_allow_cb.load(Ordering::SeqCst) {
            return false;
        }
        let mut out = spy_events_cb.lock().unwrap();
        for g in groups {
            assert_ne!(g.Type, D3D12_BARRIER_TYPE_TEXTURE, "must never emit texture enhanced barriers");
            let gb = if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                Some(unsafe { *g.Anonymous.pGlobalBarriers })
            } else {
                None
            };
            out.push((list, g.Type, gb));
        }
        true
    });

    let uav_null = CapturedLegacyBarrier::Uav(0);
    let scoped_uav = CapturedLegacyBarrier::Uav(res_raw);
    let tr_common_uav = CapturedLegacyBarrier::Transition {
        res: res_raw,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before: D3D12_RESOURCE_STATE_COMMON,
        after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    };
    let tr_args_uav = CapturedLegacyBarrier::Transition {
        res: res_raw,
        subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        after: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    };

    unsafe {
        let direct_list = ID3D12GraphicsCommandList::from_raw_borrowed(&direct_ptr).unwrap();
        let comp_list = ID3D12GraphicsCommandList::from_raw_borrowed(&comp_ptr).unwrap();
        let block_res = ID3D12Resource::from_raw_borrowed(&res_ptr).unwrap();

        // 1. Enhanced Barriers ENABLED: all global scaled-args sites emit D3D12_GLOBAL_BARRIER
        //    with ZERO legacy UAV(NULL), keeping legacy buffer transitions intact.
        {
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            let enh_before = barrier_stats::enhanced_counts_total().0;

            // (a) Cmd::Barriers { all: true } with transitions: enhanced global + legacy transition only.
            mark_rt_ds_dirty(direct_ptr);
            let cmd_with_tr = [Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![(res_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
            }];
            emit_commands(direct_ptr, direct_list, &cmd_with_tr, &[], &[], None);
            let events = std::mem::take(&mut *spy_events.lock().unwrap());
            assert_eq!(events.len(), 1);
            assert_eq!(events[0], (direct_ptr as usize, D3D12_BARRIER_TYPE_GLOBAL, Some(enhanced_barriers::slot146_fallback_global_barrier(true))));
            let (calls, leg) = take_legacy(&direct_obj);
            assert_eq!(calls, 1, "legacy transition batch must still emit once");
            assert_eq!(leg, vec![tr_common_uav], "must emit ONLY the buffer transition, zero UAV(NULL)");
            assert!(
                !is_uma_uav_dirty(direct_ptr),
                "slot146_fallback_global_barrier / emit_scaled_args_global_barrier must clear uma_uav_dirty"
            );
            assert!(
                is_rt_ds_dirty(direct_ptr) && is_uav_dirty(direct_ptr),
                "non-RT/DS slot146_fallback_global_barrier must preserve rt_ds_dirty"
            );
            assert!(
                enhanced_barriers::clears_uma_uav_dirty(
                    &enhanced_barriers::slot146_fallback_global_barrier(true),
                    true,
                ),
                "slot146_fallback_global_barrier covers compute+graphics UMA/UAV scopes"
            );
            assert!(
                !enhanced_barriers::clears_rt_ds_dirty(
                    &enhanced_barriers::slot146_fallback_global_barrier(true),
                    true,
                ),
                "slot146_fallback_global_barrier omitting RT/DSV/Resolve must not clear rt_ds_dirty"
            );
            assert!(
                !enhanced_barriers::clears_uma_uav_dirty(
                    &enhanced_barriers::pre_compute_helper_global_barrier(),
                    true,
                ) && !enhanced_barriers::clears_uav_dirty(
                    &enhanced_barriers::pre_compute_helper_global_barrier(),
                    true,
                ),
                "narrow pre_compute_helper_global_barrier must never clear either dirty flag"
            );
            clear_rt_ds_dirty(direct_ptr);

            // (b) Cmd::Barriers { all: true } without transitions: elided right after (a) with
            //     zero intervening GPU work, then emits cleanly once dirtied again (0 legacy calls).
            let cmd_no_tr = [Cmd::Barriers { all: true, uavs: vec![], transitions: vec![] }];
            emit_commands(direct_ptr, direct_list, &cmd_no_tr, &[], &[], None);
            assert!(
                spy_events.lock().unwrap().is_empty(),
                "repeat Barrier-1 global immediately after subsuming global barrier must elide cleanly"
            );
            assert_eq!(take_legacy(&direct_obj), (0, vec![]));

            mark_uav_dirty(direct_ptr);
            emit_commands(direct_ptr, direct_list, &cmd_no_tr, &[], &[], None);
            let events = std::mem::take(&mut *spy_events.lock().unwrap());
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].2, Some(enhanced_barriers::slot146_fallback_global_barrier(true)));
            let (calls, leg) = take_legacy(&direct_obj);
            assert_eq!(calls, 0);
            assert!(leg.is_empty());

            // (c) emit_uav_barrier(None) on DIRECT and COMPUTE lists: enhanced global, 0 legacy calls.
            emit_uav_barrier(direct_list, None);
            let events = std::mem::take(&mut *spy_events.lock().unwrap());
            assert_eq!(events, vec![(direct_ptr as usize, D3D12_BARRIER_TYPE_GLOBAL, Some(enhanced_barriers::slot146_fallback_global_barrier(true)))]);
            assert_eq!(take_legacy(&direct_obj), (0, vec![]));

            emit_uav_barrier(comp_list, None);
            let events = std::mem::take(&mut *spy_events.lock().unwrap());
            assert_eq!(events, vec![(comp_ptr as usize, D3D12_BARRIER_TYPE_GLOBAL, Some(enhanced_barriers::slot146_fallback_global_barrier(false)))]);
            assert_eq!(take_legacy(&comp_obj), (0, vec![]));

            // (d) emit_uav_and_transition(None, ...): enhanced global + legacy transition only.
            emit_uav_and_transition(
                direct_list,
                None,
                block_res,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let events = std::mem::take(&mut *spy_events.lock().unwrap());
            assert_eq!(events, vec![(direct_ptr as usize, D3D12_BARRIER_TYPE_GLOBAL, Some(enhanced_barriers::slot146_fallback_global_barrier(true)))]);
            assert_eq!(take_legacy(&direct_obj), (1, vec![tr_args_uav]));

            // (e) Scoped emit_uav_barrier(Some) & emit_uav_and_transition(Some) stay legacy scoped.
            emit_uav_barrier(direct_list, Some(block_res));
            assert!(spy_events.lock().unwrap().is_empty());
            assert_eq!(take_legacy(&direct_obj), (1, vec![scoped_uav]));

            emit_uav_and_transition(
                direct_list,
                Some(block_res),
                block_res,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            assert!(spy_events.lock().unwrap().is_empty());
            assert_eq!(take_legacy(&direct_obj), (1, vec![scoped_uav, tr_common_uav]));

            assert!(barrier_stats::enhanced_counts_total().0 >= enh_before + 5);
        }

        // 2. Enhanced Barriers DISABLED: all three sites fall back cleanly to legacy UAV(NULL).
        {
            let _off = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));

            mark_uav_dirty(direct_ptr);
            let cmd = [Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![(res_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
            }];
            emit_commands(direct_ptr, direct_list, &cmd, &[], &[], None);
            assert!(spy_events.lock().unwrap().is_empty());
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null, tr_common_uav]));
            assert!(!is_uav_dirty(direct_ptr));

            mark_uav_dirty(direct_ptr);
            emit_uav_barrier(direct_list, None);
            assert!(spy_events.lock().unwrap().is_empty());
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null]));
            assert!(!is_uav_dirty(direct_ptr));

            mark_uav_dirty(direct_ptr);
            emit_uav_and_transition(
                direct_list,
                None,
                block_res,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            assert!(spy_events.lock().unwrap().is_empty());
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null, tr_args_uav]));
            assert!(!is_uav_dirty(direct_ptr));
        }

        // 3. Enhanced Barriers ENABLED but list lacks ID3D12GraphicsCommandList7 (spy returns false):
        //    all three sites fall back cleanly to legacy UAV(NULL).
        {
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            spy_allow.store(false, Ordering::SeqCst);

            mark_uav_dirty(direct_ptr);
            let cmd = [Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![(res_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
            }];
            emit_commands(direct_ptr, direct_list, &cmd, &[], &[], None);
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null, tr_common_uav]));
            assert!(!is_uav_dirty(direct_ptr));

            mark_uav_dirty(direct_ptr);
            emit_uav_barrier(direct_list, None);
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null]));
            assert!(!is_uav_dirty(direct_ptr));

            mark_uav_dirty(direct_ptr);
            emit_uav_and_transition(
                direct_list,
                None,
                block_res,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            assert_eq!(take_legacy(&direct_obj), (1, vec![uav_null, tr_args_uav]));
            assert!(!is_uav_dirty(direct_ptr));
        }
    }

    forget(direct_ptr);
    forget(comp_ptr);
    assert_eq!(res_obj.refs.load(Ordering::SeqCst), 1, "FakeRes COM refcount must stay balanced");
}

fn direct_mesh_snap(k: u64, pipe: usize, indirect: Option<(usize, u32)>) -> DrawSnap {
    let w = [0x5000_0000, 0x5100_0000, 0x5200_0000, 0x5300_0000];
    let mesh = StageBind {
        rs: 0xAA0,
        pso: 0xAA1 + pipe * 0x10,
        // All DirectMesh draws on a list share the single cached zeroed dummy `u1` (`0x4000_0000`).
        views: [0x4400_0000 + k * 0x200, 0x4000_0000, w[0], w[1], w[2], w[3]],
    };
    let work = match indirect {
        None => DeferredWork::DirectMesh { dims: [64 + k as u32, 2, 1] },
        Some((block, max)) => DeferredWork::DirectMeshIndirect {
            rewrite: Rewrite {
                rs: 0xE0,
                pso: 0xE1,
                views: [
                    (0, 0x4500_0000 + k * 0x100),
                    (1, 0x4500_0000 + k * 0x100),
                    (2, 0x4600_0000 + k * 64),
                    (3, 0x8000 + k * 128),
                    (4, 0x4500_0000 + k * 0x100),
                ],
                groups: max.div_ceil(64),
            },
            block,
            before: D3D12_RESOURCE_STATE_COMMON,
            sig: 0xD2,
            max,
            mesh_at: k * 128 + (max as u64) * 16,
        },
    };
    DrawSnap { compute: None, mesh, work }
}

#[test]
fn direct_mesh_pure_indirect_batch_skips_records_and_phase2_compute() {
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    // 1. defer_check_direct_mesh permits max >= 1 and rejects 0 / non-direct / capture / off.
    let direct = Some(D3D12_COMMAND_LIST_TYPE_DIRECT);
    for commands in [1u32, 4, 64] {
        assert_eq!(defer_check_direct_mesh(true, direct, false, commands), Ok(()));
    }
    assert_eq!(defer_check_direct_mesh(true, direct, false, 0), Err(NoDefer::Commands));
    assert_eq!(defer_check_direct_mesh(false, direct, false, 4), Err(NoDefer::Off));
    assert_eq!(defer_check_direct_mesh(true, Some(D3D12_COMMAND_LIST_TYPE_COMPUTE), false, 4), Err(NoDefer::NotDirect));
    assert_eq!(defer_check_direct_mesh(true, direct, true, 4), Err(NoDefer::Capture));

    // 2. Pure DirectMesh indirect run of N=5 draws with max=4 > 1 spanning 2 blocks:
    //    only 2 barrier commands (zero `records` barrier even with `open=true, records=0`),
    //    zero Phase-2 compute draws, `ComputeRs`/`Pso`/`GraphicsRs` set once.
    let mut draws: Vec<DrawSnap> = (0..5)
        .map(|k| direct_mesh_snap(k, 0, Some((if k < 3 { 0xB1 } else { 0xB2 }, 4))))
        .collect();
    // Draw 1 reuses block 0xB1 with `before = ARGS`; Draw 0's `before = COMMON` must win.
    if let DeferredWork::DirectMeshIndirect { before, .. } = &mut draws[1].work {
        *before = ARGS;
    }
    let cmds = batch_commands_with(&steps(&draws), 0, true, true, None);
    let barriers: Vec<&Cmd> = cmds.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers,
        [
            &Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![
                    (0xB1, D3D12_RESOURCE_STATE_COMMON, UAV),
                    (0xB2, D3D12_RESOURCE_STATE_COMMON, UAV),
                ],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![],
                transitions: vec![(0xB1, UAV, ARGS), (0xB2, UAV, ARGS)],
            },
        ],
        "pure DirectMesh indirect batch must emit ONLY 2 barriers and ZERO records barrier"
    );
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::ComputeRs(_))).count(), 1);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::GraphicsRs(_))).count(), 1);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::Pso(0xE1))).count(), 1);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::Pso(0xAA1))).count(), 1);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::Dispatch(_))).count(), 5);
    assert_eq!(
        cmds.iter().filter(|c| matches!(c, Cmd::Indirect { graphics: false, .. })).count(),
        0,
        "pure DirectMesh batch must emit ZERO Phase-2 compute indirects"
    );
    let gfx_indirects: Vec<u32> = cmds
        .iter()
        .filter_map(|c| match *c {
            Cmd::Indirect { max, graphics: true, .. } => Some(max),
            _ => None,
        })
        .collect();
    assert_eq!(gfx_indirects, vec![4, 4, 4, 4, 4]);
    // GraphicsView u0 changes every draw (5 times), while shared u1..u5 are set ONLY once (draw 0).
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::GraphicsView(0, _))).count(), 5);
    for slot in 1..6u32 {
        assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::GraphicsView(s, _) if *s == slot)).count(), 1);
    }

    // 3. SetPipelineState to a DirectMesh PSO queues `RunItem::Bind` without shattering the run.
    let list = 0x7500_00D1usize as *mut c_void;
    let dm_pso = 0x7C00_00D1usize;
    real::register_direct_mesh_for_test(dm_pso);
    with(list, |s| s.deferred.push(RunItem::Draw(dummy_draw())));
    mark_deferring(list);
    unsafe { set_pipeline_state(list, dm_pso as *mut c_void) };
    assert_eq!(with(list, |s| s.pso), dm_pso);
    assert_eq!(
        with(list, |s| s.deferred.iter().map(RunItem::step).collect::<Vec<_>>()),
        [Step::Draw(snap(0, None)), Step::Bind(dm_pso)]
    );
    assert!(DEFERRING.contains(list as usize), "DirectMesh PSO must keep deferred run alive");
    forget(list);
}

#[test]
fn mixed_two_pass_and_direct_mesh_run_preserves_order_and_batches_rewrites() {
    use D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT as ARGS;
    use D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

    let (dm_pso, tp_pso) = (0x7D01usize, 0x7D02usize);
    let mut dm_ind0 = direct_mesh_snap(1, 0, Some((0xB1, 3)));
    if let DeferredWork::DirectMeshIndirect { before, .. } = &mut dm_ind0.work {
        *before = ARGS;
    }
    let dm_dir = direct_mesh_snap(2, 0, None);
    let dm_ind1 = direct_mesh_snap(4, 1, Some((0xB2, 2)));
    let run = vec![
        Step::Draw(snap_on(0, 0, Some(0xB1))),
        Step::Bind(dm_pso),
        Step::Draw(dm_ind0),
        Step::Draw(dm_dir),
        Step::Bind(tp_pso),
        Step::Draw(snap_on(3, 0, None)),
        Step::Bind(dm_pso),
        Step::Draw(dm_ind1),
    ];

    let cmds = batch_commands(&run, 0x900, false);
    let barriers: Vec<&Cmd> = cmds.iter().filter(|c| matches!(c, Cmd::Barriers { .. })).collect();
    assert_eq!(
        barriers,
        [
            &Cmd::Barriers {
                all: true,
                uavs: vec![],
                transitions: vec![
                    (0xB1, D3D12_RESOURCE_STATE_COMMON, UAV),
                    (0xB2, D3D12_RESOURCE_STATE_COMMON, UAV),
                ],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![],
                transitions: vec![(0xB1, UAV, ARGS), (0xB2, UAV, ARGS)],
            },
            &Cmd::Barriers {
                all: false,
                uavs: vec![0x900],
                transitions: vec![],
            },
        ],
        "mixed run must emit 1 global+block barrier, 1 block UAV->ARGS barrier, and 1 records barrier"
    );

    let batched = calls(&cmds);
    let mut alone = Vec::new();
    for s in &run {
        match s {
            Step::Bind(p) => alone.push(calls(&[Cmd::Bind(*p)])[0].clone()),
            Step::Draw(d) => alone.extend(calls(&unbatched_commands(d))),
            _ => unreachable!(),
        }
    }
    let mesh_side = |c: &[Call]| -> Vec<Call> {
        c.iter()
            .filter(|x| matches!(x.call, Cmd::Bind(_) | Cmd::DispatchMesh(_) | Cmd::Indirect { graphics: true, .. }))
            .cloned()
            .collect()
    };
    assert_eq!(mesh_side(&batched), mesh_side(&alone), "Phase 3 must preserve exact title order and state");

    // Phase 1 rewrites (3 indirect draws: 1 TwoPass + 2 DirectMeshIndirect) precede Phase 2
    // compute passes (2 TwoPass draws only: 1 Indirect + 1 Mesh).
    let compute_side: Vec<Call> = batched
        .iter()
        .filter(|x| matches!(x.call, Cmd::Dispatch(_) | Cmd::Indirect { graphics: false, .. }))
        .cloned()
        .collect();
    assert_eq!(compute_side.len(), 5, "3 rewrites + 2 TwoPass compute passes (0 for DirectMesh)");
    assert!(compute_side[..3].iter().all(|c| c.pso == 0xE1), "all 3 rewrites run together in Phase 1");
    assert!(compute_side[3..].iter().all(|c| c.pso == 0xC1), "only 2 TwoPass compute passes run in Phase 2");
    assert_eq!(cmds.iter().filter(|c| matches!(c, Cmd::ComputeRs(0xE0))).count(), 1);
}

#[test]
fn clean_barrier1_global_elision_after_slot146_enh_on_and_off() {
    use super::super::super::barrier_stats;
    use super::super::super::list_x::enhanced_barriers;
    use std::sync::atomic::AtomicUsize;

    #[repr(C)]
    struct FakeRes {
        vt: *const usize,
        refs: AtomicUsize,
    }
    unsafe extern "system" fn res_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeRes)).refs.fetch_add(1, Ordering::SeqCst) as u32 + 1
    }
    unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeRes)).refs.fetch_sub(1, Ordering::SeqCst) as u32 - 1
    }

    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        legacy_uav_nulls: AtomicUsize,
        legacy_transitions: AtomicUsize,
    }
    unsafe extern "system" fn list_get_type(_: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn list_rb(this: *mut c_void, n: u32, p: *const D3D12_RESOURCE_BARRIER) {
        let obj = &*(this as *const FakeList);
        for b in std::slice::from_raw_parts(p, n as usize) {
            if b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV {
                let raw = (&*(*b.Anonymous.UAV).pResource as *const Option<ID3D12Resource>).cast::<usize>().read();
                if raw == 0 {
                    obj.legacy_uav_nulls.fetch_add(1, Ordering::SeqCst);
                }
            } else if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
                obj.legacy_transitions.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    let mut res_vt = Box::new([0usize; 16]);
    res_vt[1] = res_add_ref as usize;
    res_vt[2] = res_release as usize;
    let res_obj = Box::new(FakeRes { vt: res_vt.as_ptr(), refs: AtomicUsize::new(1) });
    let blk_raw = &*res_obj as *const FakeRes as usize;

    let mut orig_vt = Box::new([0usize; 82]);
    orig_vt[8] = list_get_type as usize;
    orig_vt[26] = list_rb as usize;
    let mut ext_vt = Box::new([0usize; 83]);
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt[..]);
    let list_obj = Box::new(FakeList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        legacy_uav_nulls: AtomicUsize::new(0),
        legacy_transitions: AtomicUsize::new(0),
    });
    let list_ptr = &*list_obj as *const FakeList as *mut c_void;
    forget(list_ptr);

    let globals = Arc::new(Mutex::new(Vec::<D3D12_GLOBAL_BARRIER>::new()));
    let globals_cb = globals.clone();
    let _spy = enhanced_barriers::set_barrier_spy_for_test(move |_list, groups| {
        let mut out = globals_cb.lock().unwrap();
        for g in groups {
            if g.Type == D3D12_BARRIER_TYPE_GLOBAL && g.NumBarriers > 0 {
                out.push(unsafe { *g.Anonymous.pGlobalBarriers });
            }
        }
        true
    });

    let barrier1 = [Cmd::Barriers {
        all: true,
        uavs: vec![],
        transitions: vec![(blk_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)],
    }];

    unsafe {
        let list = ID3D12GraphicsCommandList::from_raw_borrowed(&list_ptr).unwrap();
        let _elide_on = barrier_stats::set_elide_clean_uav_barriers_for_test(true);

        // 1. ENH=1: immediately after #146 full_global_barrier() (no premature mark_rt_ds_dirty!),
        //    Barrier 1 elides its global barrier while still emitting the block transition.
        {
            let _on = enhanced_barriers::set_enhanced_barriers_for_test(Some(true));
            let full_gb = enhanced_barriers::full_global_barrier();
            clear_uav_dirty(list_ptr);
            note_last_global_barrier(list_ptr, &full_gb);
            list_obj.legacy_uav_nulls.store(0, Ordering::SeqCst);
            list_obj.legacy_transitions.store(0, Ordering::SeqCst);
            emit_commands(list_ptr, list, &barrier1, &[], &[], None);
            assert!(globals.lock().unwrap().is_empty(), "subsuming #146 full global must elide Barrier-1 global");
            assert_eq!(list_obj.legacy_uav_nulls.load(Ordering::SeqCst), 0);
            assert_eq!(list_obj.legacy_transitions.load(Ordering::SeqCst), 1);

            // Narrow non-subsuming #146 global barrier MUST NOT elide Barrier-1 global.
            let narrow = enhanced_barriers::split_chain_inter_piece_barrier();
            note_last_global_barrier(list_ptr, &narrow);
            emit_commands(list_ptr, list, &barrier1, &[], &[], None);
            assert_eq!(std::mem::take(&mut *globals.lock().unwrap()).len(), 1);
            assert_eq!(list_obj.legacy_transitions.load(Ordering::SeqCst), 2);

            // Marking rt_ds_dirty invalidates last_global_barrier so Barrier 1 emits again.
            mark_rt_ds_dirty(list_ptr);
            emit_commands(list_ptr, list, &barrier1, &[], &[], None);
            assert_eq!(std::mem::take(&mut *globals.lock().unwrap()).len(), 1);
            assert_eq!(list_obj.legacy_transitions.load(Ordering::SeqCst), 3);
        }

        // 2. ENH=0: clean list (`!is_uma_uav_dirty`) elides legacy UAV(NULL) while keeping block transition;
        //    dirty list emits both UAV(NULL) and block transition.
        {
            let _off = enhanced_barriers::set_enhanced_barriers_for_test(Some(false));
            clear_after_legacy_uav_barrier(list_ptr);
            list_obj.legacy_uav_nulls.store(0, Ordering::SeqCst);
            list_obj.legacy_transitions.store(0, Ordering::SeqCst);
            emit_commands(list_ptr, list, &barrier1, &[], &[], None);
            assert_eq!(list_obj.legacy_uav_nulls.load(Ordering::SeqCst), 0, "clean ENH=0 list must elide UAV(NULL)");
            assert_eq!(list_obj.legacy_transitions.load(Ordering::SeqCst), 1);

            mark_rt_ds_dirty(list_ptr);
            emit_commands(list_ptr, list, &barrier1, &[], &[], None);
            assert_eq!(list_obj.legacy_uav_nulls.load(Ordering::SeqCst), 1, "dirty ENH=0 list must emit UAV(NULL)");
            assert_eq!(list_obj.legacy_transitions.load(Ordering::SeqCst), 2);
        }
    }

    forget(list_ptr);
    assert_eq!(res_obj.refs.load(Ordering::SeqCst), 1);
}

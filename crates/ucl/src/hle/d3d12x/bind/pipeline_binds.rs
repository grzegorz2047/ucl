//! SetPipelineState, and the pipeline a list keeps for its later draws.
use super::*;

/// #25 SetPipelineState: retain one title identity for the native bind and later emission
/// (`UCL_TWO_PASS_BATCH=2`: with deferred draws on the list, a two-pass pipeline is bound in the
/// run, between the mesh passes where it came, `on_pipeline`; another records the run first).
pub(in crate::hle::d3d12x) unsafe extern "system" fn set_pipeline_state(this: *mut c_void, pso: *mut c_void) {
    if pso.is_null() && super::super::list_x::in_deferred_native_reset(this) {
        // The driver still needs its NULL bind and the PC cache must require a rebind.
        // Leave the title PSO, its resolution, and the segment's logical state untouched.
        super::super::real::native_set_pipeline_state(this, 0);
        set_pc_bound_pso_if_present(this, 0);
        return;
    }
    let _detail = crate::stall::detail_span(crate::stall::StallKind::DetailBind);
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::BindState);
    let pso = pso as usize;
    let resolution = super::super::pso_async::begin_pipeline_resolution(pso);
    if resolution.is_none() {
        super::super::pso_manifest::note_ready_compute(pso);
    }
    let deferring = DEFERRING_LISTS.load(Ordering::Relaxed) != 0 && DEFERRING.contains(this as usize);
    let can_queue = deferring && {
        let resolved = super::super::pso_async::resolve(pso);
        super::super::real::is_direct_mesh_exact(resolved)
            || super::super::real::two_pass_of_exact(resolved).is_some()
    };
    match on_pipeline(deferring, can_queue) {
        OnPipeline::Queue => {
            let held = held_pso(pso);
            install_tracked_pipeline_state(this, pso, resolution.clone(), None);
            with(this, |s| s.deferred.push(RunItem::Bind { pso, resolution, _held: held }));
            return;
        }
        OnPipeline::FlushThenBind => flush_two_pass(this, RunEnd::Pipeline),
        OnPipeline::Bind => {}
    }
    let _c = super::super::capture::op(this, || Some(super::super::capture::Op::Pipeline(pso)));
    set_pipeline_state_retained(this, pso, resolution);
}

#[cfg(test)]
pub(super) fn set_tracked_pipeline_state(this: *mut c_void, pso: usize) {
    let resolution = super::super::pso_async::begin_pipeline_resolution(pso);
    install_tracked_pipeline_state(this, pso, resolution, Some(0));
}

fn install_tracked_pipeline_state(
    this: *mut c_void,
    pso: usize,
    resolution: Option<super::super::pso_async::PipelineResolution>,
    pc_bound_pso: Option<usize>,
) {
    let old_resolution = with(this, |s| {
        s.pso = pso;
        if let Some(pc_pso) = pc_bound_pso {
            s.pc_bound_pso = pc_pso;
            s.pc_bound_derived_for_base = 0;
        }
        std::mem::replace(&mut s.resolution, resolution)
    });
    drop(old_resolution);
    super::super::unbound_write_check::stamp_pso(this as usize, pso);
}

/// The native pipeline a SetPipelineState of `pso` binds now from its retained `resolution`
/// (Lazy: never waits), and the exact generation it owns. An unavailable identity binds nothing;
/// one that raw native consumers could still bypass poisons the recording.
unsafe fn native_pipeline_choice(
    this: *mut c_void,
    pso: usize,
    resolution: Option<&super::super::pso_async::PipelineResolution>,
) -> (Option<usize>, Option<super::super::pso_async::NativeGeneration>) {
    use super::super::pso_async::{NativePipelineBindMode, NativePipelineChoice};
    let choice = resolution.map(|r| r.select_for_native_bind(NativePipelineBindMode::Lazy));
    match choice {
        Some(NativePipelineChoice::Exact { raw, generation }) => (Some(raw), Some(generation)),
        Some(NativePipelineChoice::InitialFallback { raw, .. }) => (Some(raw), None),
        Some(NativePipelineChoice::Unavailable) if resolution.unwrap().unavailable_is_emission_guarded() => {
            (None, None)
        }
        Some(NativePipelineChoice::Unavailable) => {
            // Mesh/raw native consumers can bypass retained draw resolution. Preserve root and
            // dynamic state, but make Close/submission reject this whole physical recording.
            super::super::list_x::poison_recording(this as usize);
            (None, None)
        }
        None => (Some(pso), None),
    }
}

pub(super) unsafe fn set_pipeline_state_retained(
    this: *mut c_void,
    pso: usize,
    resolution: Option<super::super::pso_async::PipelineResolution>,
) {
    let (raw, generation) = native_pipeline_choice(this, pso, resolution.as_ref());
    super::super::list_x::record_native_generation(this as usize, generation);
    install_tracked_pipeline_state(this, pso, resolution, raw);
    if let Some(raw) = raw {
        super::super::real::bind_pipeline_exact(this, pso, raw);
    }
    super::super::list_x::on_set_pipeline_state(this, pso);
}

/// A SetPipelineState queued in a run of deferred two-pass draws (`RunItem::Bind`), bound where
/// the run records it: as `set_pipeline_state_retained`, the list's tracked state having taken
/// `pso` and `resolution` when the title made the call.
pub(super) unsafe fn replay_pipeline_bind(this: *mut c_void, pso: usize, resolution: Option<&super::super::pso_async::PipelineResolution>) {
    let (raw, generation) = native_pipeline_choice(this, pso, resolution);
    super::super::list_x::record_native_generation(this as usize, generation);
    if let Some(raw) = raw {
        super::super::real::bind_pipeline_exact(this, pso, raw);
        set_pc_bound_pso_if_present(this, raw);
    }
    super::super::list_x::on_set_pipeline_state(this, pso);
}

/// ClearState(pso) (`real`): the native ClearState with the retained bind of `pso`, then pipeline,
/// root signature, root argument and heap state as at creation.
pub(in crate::hle::d3d12x) unsafe fn clear_pipeline_state(this: *mut c_void, pso: usize) {
    let resolution = super::super::pso_async::begin_pipeline_resolution(pso);
    clear_pipeline_state_retained(this, pso, resolution);
}

pub(super) unsafe fn clear_pipeline_state_retained(
    this: *mut c_void,
    pso: usize,
    resolution: Option<super::super::pso_async::PipelineResolution>,
) {
    use super::super::pso_async::{NativePipelineBindMode, NativePipelineChoice};
    let choice = resolution.as_ref().map(|r| r.select_for_native_bind(NativePipelineBindMode::ForBind));
    let (raw, generation) = match choice {
        Some(NativePipelineChoice::Exact { raw, generation }) => (raw, Some(generation)),
        Some(NativePipelineChoice::InitialFallback { raw, .. }) => (raw, None),
        Some(NativePipelineChoice::Unavailable) => (0, None),
        None => (pso, None),
    };
    super::super::list_x::record_native_generation(this as usize, generation);
    super::super::real::clear_pipeline_exact(this, pso, raw);
    super::super::list_x::on_clear_state(this, pso);
    install_clear_state(this, pso, resolution);
}

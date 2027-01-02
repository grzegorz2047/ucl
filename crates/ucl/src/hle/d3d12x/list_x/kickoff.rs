//! KickoffX, mid-list segment splitting, deferred recording, waits, and stand-in reset.
use super::*;

pub(super) struct KickoffEffects {
    pub(super) waits: Vec<PendingWait>,
    /// GPU writes and immediates into windows read back after the submit (`ListState::clear_sparse_writes`)
    pub(super) sparse_writes: (Vec<(usize, usize)>, Vec<(usize, u64, u8)>),
    /// Explicit GPU consumer read ranges recorded on this kickoff segment (`ListState::clear_sparse_reads`)
    pub(super) sparse_reads: Vec<(usize, usize)>,
    pub(super) texture_writes: Vec<super::super::title_textures::GpuWrite>,
    pub(super) texture_transitions: Vec<super::super::title_textures::Transition>,
    pub(super) uses_shared_view_heap: bool,
    pub(super) write64_signals: Vec<(u64, u64)>,
    pub(super) cpu_writes: Vec<super::super::cpu_writes::Write>,
    pub(super) native_generations: Vec<super::super::pso_async::NativeGeneration>,
    pub(super) depth_uav_retained: Vec<ID3D12Resource>,
}

pub(super) fn take_kickoff_effects(state: &mut ListState) -> KickoffEffects {
    let effects = KickoffEffects {
        waits: std::mem::take(&mut state.pending_waits),
        sparse_writes: state.clear_sparse_writes(),
        sparse_reads: state.clear_sparse_reads(),
        texture_writes: std::mem::take(&mut state.texture_writes),
        texture_transitions: std::mem::take(&mut state.texture_transitions),
        uses_shared_view_heap: std::mem::take(&mut state.uses_shared_view_heap),
        write64_signals: state.clear_write64_signals(),
        cpu_writes: std::mem::take(&mut state.cpu_writes),
        native_generations: state.take_native_generations(),
        depth_uav_retained: state.take_depth_uav_retained(),
    };
    state.written_ranges.clear();
    state.segment_write_producers.clear();
    effects
}

pub(super) fn take_kickoff_effects_before_close(state: &mut ListState, has_fail_closed_standby: bool) -> Option<KickoffEffects> {
    (!has_fail_closed_standby).then(|| take_kickoff_effects(state))
}

pub(super) fn restore_kickoff_native_generations(list: usize, pins: Vec<super::super::pso_async::NativeGeneration>) {
    if pins.is_empty() {
        return;
    }
    let mut pins_opt = Some(pins);
    let restored = LISTS.with_if_present(list, |state| {
        pins_opt
            .take()
            .unwrap()
            .into_iter()
            .filter_map(|pin| state.pin_native_generation(pin))
            .collect::<Vec<_>>()
    });
    match restored {
        Some(redundant) => drop(redundant),
        None => super::super::pso_async::poison_native_generations(pins_opt.unwrap().iter()),
    }
}

pub(super) fn restore_kickoff_depth_uav_retained(list: usize, resources: Vec<ID3D12Resource>) {
    if resources.is_empty() {
        return;
    }
    let mut res_opt = Some(resources);
    let restored = LISTS.with_if_present(list, |state| {
        res_opt
            .take()
            .unwrap()
            .into_iter()
            .filter_map(|res| state.retain_depth_uav(res))
            .collect::<Vec<_>>()
    });
    match restored {
        Some(redundant) => drop(redundant),
        None => super::super::depth_uav::poison_retained(res_opt.unwrap().iter()),
    }
}

pub(super) fn settle_kickoff_standby<T, U>(
    standby: Option<(T, U)>,
    reset_succeeded: bool,
    return_spare: impl FnOnce(T, U),
    fail_closed: impl FnOnce(T, U, bool),
) {
    if let Some((wrapper, standby)) = standby {
        if reset_succeeded {
            return_spare(wrapper, standby);
        } else {
            fail_closed(wrapper, standby, false);
        }
    }
}

/// Recording state that a PC Reset loses and the continuation segment must inherit.
pub(super) struct SplitCarry {
    pub(super) allocator: usize,
    pub(super) last_queue: Option<usize>,
    pub(super) bound_pso: usize,
    pub(super) depth_bias: Option<DepthBias>,
    pub(super) index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub(super) depth_bounds: Option<(f32, f32)>,
    pub(super) predication: Option<D3D12_PREDICATION_OP>,
    pub(super) pred_buf: Option<ID3D12Resource>,
    pub(super) pred_in_state: bool,
    pub(super) active_query: Option<(Query, D3D12_QUERY_TYPE)>,
    pub(super) ended_early: Vec<Query>,
    pub(super) written_ranges: RecordedWriteProducers,
    pub(super) bindings: Bindings,
}

impl SplitCarry {
    pub(super) fn capture(state: &ListState) -> Option<Self> {
        if state.allocator == 0 {
            return None;
        }
        let active_query = state.occlusion.active.map(|(q, ty, _)| (q, ty));
        let mut ended_early = state.occlusion.ended_early.clone();
        ended_early.extend(active_query.map(|(q, _)| q));
        Some(Self {
            allocator: state.allocator,
            last_queue: state.last_queue,
            bound_pso: state.bound_pso,
            depth_bias: state.depth_bias,
            index_buffer: state.index_buffer,
            depth_bounds: state.depth_bounds,
            predication: state.predication,
            pred_buf: state.pred_buf.clone(),
            pred_in_state: state.pred_in_state,
            active_query,
            ended_early,
            written_ranges: state.written_ranges.clone(),
            bindings: state.bindings.clone(),
        })
    }

    pub(super) fn continuation_state(&self, ty: D3D12_COMMAND_LIST_TYPE) -> ListState {
        let mut bindings = self.bindings.clone();
        bindings.fixed_dedup_valid = 0;
        ListState {
            allocator: self.allocator,
            list_type: Some(ty),
            last_queue: self.last_queue,
            bound_pso: self.bound_pso,
            depth_bias: self.depth_bias,
            native_bias: DepthBias::ZERO,
            pso_dirty: false,
            using_fallback_pso: false,
            index_buffer: self.index_buffer,
            depth_bounds: self.depth_bounds,
            occlusion: Occlusion { active: None, ended_early: self.ended_early.clone() },
            written_ranges: self.written_ranges.clone(),
            pred_buf: self.pred_buf.clone(),
            pred_in_state: false,
            predication: self.predication,
            bindings,
            ..Default::default()
        }
    }

    pub(super) fn commit_state(&self, state: &mut ListState) {
        state.occlusion.end_active_early();
        state.pred_in_state = false;
    }

}

/// The title Resets its list (`title_list` `wrapper`) while the GPU has not finished the last
/// submit of the PC list `primary` behind it: a console lets the title submit the new recording
/// at once, the PC does not let `primary` be submitted again yet (#1452, debug layer id 553;
/// NVIDIA removes the device). The new recording goes onto a spare PC list of the wrapper whose
/// submits are done, or a new one, reset like `primary` would be. None: it could not be.
pub(in crate::hle::d3d12x) unsafe fn reset_stand_in(wrapper: *mut c_void, primary: *mut c_void, alloc: usize, pso: usize) -> Option<usize> {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListLifecycle);
    let ty = list_type(primary);
    if ty == D3D12_COMMAND_LIST_TYPE_BUNDLE || alloc == 0 {
        return None;
    }
    let spare = match super::super::title_list::pop_spare(wrapper) {
        Some(p) => p,
        None => {
            let pc_alloc = super::super::alloc_pool::current(alloc);
            let made = real::create_raw_pc_command_list(device_of(primary)?.as_raw(), ty, pc_alloc, 0)?;
            on_create(made, pc_alloc, 0, ty);
            // (closed: it is reset below like a spare)
            let ext = *(made as *const usize);
            let hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(made, PC_CLOSE)(made);
            real::preserve_vtable(made, ext);
            if hr < 0 {
                super::super::title_list::put_spare(wrapper, made);
                return None;
            }
            made
        }
    };
    if reset_pc_inner(spare, alloc, pso) < 0 {
        super::super::title_list::put_spare(wrapper, spare);
        return None;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: a command list reset while its last submit is on the GPU records on another PC list (#{n})");
    }
    Some(spare as usize)
}

/// Deferred mid-list split for `Wait32/64BitValueX` that depends on a producer in the current
/// recording. Closes `list` and opens/reuses a sibling PC list on the same allocator, carrying all
/// bound D3D12 + UCL root-argument state across the split.
///
/// At `ExecuteCommandLists`, `title_list::push_segments` expands the wrapper into `[seg_0, seg_1, ...]`
/// Submission runs segment N's Write64 signal or deferred CPU store before segment N+1's wait.
unsafe fn try_split_for_wait(list: *mut c_void, placement: WaitPlacement) -> Option<*mut c_void> {
    let (reason, why) = match placement {
        WaitPlacement::SplitAfterCpuWrite => (SegmentReason::WaitAfterCpuWrite, "CPU-after-segment write"),
        WaitPlacement::SplitAfterWrite64 => {
            static ENABLED: OnceLock<bool> = OnceLock::new();
            if !*ENABLED.get_or_init(|| std::env::var("UCL_SPLIT_MIDLIST_WAIT").map_or(true, |v| v.trim() != "0")) {
                return None;
            }
            (SegmentReason::WaitAfterWrite64, "Write64")
        }
        _ => return None,
    };
    let next_pc = split_recording(list, reason)?;
    static SPLITS: AtomicU64 = AtomicU64::new(0);
    let n = SPLITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || (n.is_power_of_two() && n <= 256) {
        crate::xlog_info!("D3D12.X: split command list (type {}) around mid-list Wait after {why} (#{n})", list_type(next_pc).0);
    }
    Some(next_pc)
}

pub(super) fn wait_target_after_split(list: *mut c_void, placement: WaitPlacement, continuation: Option<*mut c_void>) -> Option<*mut c_void> {
    match (placement, continuation) {
        (_, Some(next)) => Some(next),
        (WaitPlacement::SplitAfterCpuWrite, None) => None,
        (WaitPlacement::SplitAfterWrite64, None) => Some(list),
        _ => Some(list),
    }
}

/// Defer a direct dispatch against the bind's retained pipeline identity. Address reuse after
/// SetPipelineState cannot redirect either the demand or the later exact emission.
pub(in crate::hle::d3d12x) unsafe fn defer_retained(
    list: *mut c_void,
    resolution: &super::super::pso_async::PipelineResolution,
    what: Deferred,
) -> bool {
    if recording_poisoned(list as usize) {
        return false;
    }
    if !resolution.submit_demand_pending() {
        return false;
    }
    // A configured initial-build timeout may record immediately, but an evicted exact generation
    // has no legal stand-in. Always install its retained ticket before splitting for submit.
    if resolution.is_deferred_restoration() {
        return resolution.need_by_submit()
            && defer_with(list, what, exact_restoration_waits_bounded(super::super::pso_async::waits_bounded()), || {});
    }
    defer_with(list, what, super::super::pso_async::waits_bounded(), || { let _ = resolution.need_by_submit(); })
}

pub(super) fn exact_restoration_waits_bounded(_configured: bool) -> bool { false }

unsafe fn defer_with(list: *mut c_void, what: Deferred, waits_bounded: bool, demand: impl FnOnce()) -> bool {
    // (one the submit records now waits there: `record_deferred`)
    if super::super::pso_async::is_at_submit() {
        return false;
    }
    // (without the allocator swap the submit would reset the list's own allocator while the GPU
    // may still run what its last submit recorded on it: the dispatch waits in the call)
    if !super::super::alloc_pool::enabled() {
        super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Refused);
        return false;
    }
    // A bounded bind records now and waits for the same bound. Deferring it only adds a segment;
    // thousands of these exhausted command-list memory in a retail title with a 1 ms budget.
    let mut refused = false;
    if !defer_pipeline_wait(waits_bounded, demand, || {
        refused = split_recording(list, SegmentReason::DeferredDispatch(what)).is_none();
        !refused
    }) {
        if refused {
            super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Refused);
        }
        return false;
    }
    super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Deferred);
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: dispatch with a pipeline still being built put off to the submit (#{n})");
    }
    true
}

pub(super) fn defer_pipeline_wait(waits_bounded: bool, demand: impl FnOnce(), split: impl FnOnce() -> bool) -> bool {
    if waits_bounded {
        return false;
    }
    // The split can allocate and reset native objects. Let the worker and its compiler/driver
    // admission run concurrently with that preparation; a failed split waits for the same build
    // immediately in the caller.
    demand();
    split()
}

// The list need not expose UAV addresses (e.g. descriptor indexing). A later indirect
// read makes earlier deferred dispatches possible producers, never the reader itself.
#[derive(Default)]
struct ProducerPrefix {
    deferred: usize,
    before_read: usize,
}

impl ProducerPrefix {
    fn visit(&mut self, deferred: bool, reads_indirect: bool) {
        if reads_indirect {
            self.before_read = self.deferred;
        }
        self.deferred += usize::from(deferred);
    }
}

#[test]
fn indirect_reads_protect_only_the_preceding_deferred_segments() {
    let mut prefix = ProducerPrefix::default();
    prefix.visit(false, true);
    prefix.visit(true, false);
    assert_eq!(prefix.before_read, 0);
    prefix.visit(false, true);
    assert_eq!(prefix.before_read, 1);
    prefix.visit(true, false);
    prefix.visit(true, true);
    prefix.visit(true, false);
    assert_eq!(prefix.before_read, 2);
    assert_eq!(prefix.deferred, 4);
    assert_eq!(ProducerPrefix::default().before_read, 0);
}

// vkd3d's original Reset calls the *virtual* SetPipelineState(NULL) on this same
// list. The segment already owns the title bind (including the pending generation).
// Only that native callback must leave it alone. Explicit title resets stay unguarded.
thread_local! {
    static DEFERRED_NATIVE_RESET: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(in crate::hle::d3d12x) fn in_deferred_native_reset(list: *mut c_void) -> bool {
    !list.is_null() && DEFERRED_NATIVE_RESET.with(|active| active.get() == list as usize)
}

pub(in crate::hle::d3d12x) unsafe fn reset_deferred_segment(seg: *mut c_void, pc_alloc: usize) -> i32 {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEFERRED_NATIVE_RESET.with(|active| active.set(self.0));
        }
    }
    let reset = pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(seg, PC_RESET);
    let _restore = Restore(DEFERRED_NATIVE_RESET.with(|active| active.replace(seg as usize)));
    reset(seg, pc_alloc, 0)
}

/// Records the deferred dispatches of `wrapper`'s recording, waiting for their pipelines as a bind did.
pub(in crate::hle::d3d12x) unsafe fn record_deferred(wrapper: *mut c_void) {
    let mut segs = Vec::new();
    super::super::title_list::push_segments(wrapper, &mut segs);
    let Some(&first) = segs.first() else { return };
    let mut prefix = ProducerPrefix::default();
    let trace = super::super::bind::producer_links::enabled();
    let mut inputs = super::super::bind::producer_links::Reads::default();
    segs.retain(|&seg| {
        if seg == first {
            return true;
        }
        let reader = LISTS.with_if_present(seg as usize, |s| s.deferred.as_ref().map(|what| {
            matches!(what, Deferred::Indirect { max, args, .. } if *max != 0 && *args != 0)
        })).flatten();
        // Never nest the list and bind locks. Most recordings have no deferred work.
        let reads = prefix.deferred != 0
            && reader.unwrap_or_else(|| super::super::bind::reads_indirect(seg));
        if trace && reads {
            inputs.collect(seg, prefix.deferred);
        }
        prefix.visit(reader.is_some(), reads);
        reader.is_some()
    });
    if segs.len() < 2 {
        return;
    }
    // (on the primary list, which stays the wrapper's: `deferred_segment`)
    let own = super::super::title_list::backing(wrapper)
        .and_then(|p| LISTS.with_if_present(p as usize, |s| s.own_alloc.clone()).flatten());
    // (its waits and own builds are the submit's: the put-off line)
    let mut at_submit = super::super::pso_async::at_submit();
    let mut last: Option<*mut c_void> = None;
    for (index, &seg) in segs.iter().skip(1).enumerate() {
        at_submit.indirect_follows(index < prefix.before_read);
        let Some((what, ty, heaps)) = LISTS
            .with_if_present(seg as usize, |s| Some((s.deferred.take()?, s.list_type?, s.bindings.heaps.clone())))
            .flatten()
        else {
            continue;
        };
        let Some(own) = own.as_ref() else {
            super::super::bind::dispatch_dropped();
            super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Dropped);
            continue;
        };
        let own = own.as_raw();
        let ext = *(seg as *const usize);
        let mut hr = match last {
            Some(_) => 0,
            None => super::super::alloc_pool::title_reset(own).unwrap_or_else(|| real::reset_pc_allocator(own)),
        };
        if hr >= 0 {
            hr = super::super::alloc_pool::reset_list(seg as usize, own as usize, ty.0, |pc_alloc| {
                reset_deferred_segment(seg, pc_alloc)
            });
        }
        real::preserve_vtable(seg, ext);
        if hr < 0 {
            static RESET_ERR: AtomicU64 = AtomicU64::new(0);
            warn(&RESET_ERR, "deferred dispatch", format_args!("Reset failed ({hr:#x})"));
            super::super::bind::dispatch_dropped();
            super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Dropped);
            continue;
        }
        reset_copy_scratch(seg);
        super::super::bind::reset_uav_dirty(seg);
        if !heaps.is_empty() {
            pc::<unsafe extern "system" fn(*mut c_void, u32, *const usize)>(seg, 28)(seg, heaps.len() as u32, heaps.as_ptr());
        }
        if let Some(last) = last {
            super::super::bind::pass_arena(last, seg);
            real::dispatch_chain::list_follows(last as usize, seg as usize);
        }
        // (a recording of its own, made here and not through `cl_reset`: its pipeline is named
        // before the dispatch, for the device-removal report)
        super::super::dred::reset(seg);
        super::super::submit_markers::begin_list(seg, ty, super::super::submit_markers::Origin::Title);
        let p = super::super::bind::bound_pso(seg);
        if p != 0 {
            super::super::dred::mark_pipeline(seg, p, super::super::pso_async::peek(p));
        }
        let emitted = match what {
            Deferred::Dispatch(x, y, z, flags) => super::super::bind::dispatch_flags(seg, x, y, z, flags),
            Deferred::Indirect { sig, max, args, args_off, count_buf, count_off, signature } => {
                super::super::bind::execute_indirect_retained(
                    seg, sig, max, args, args_off, count_buf, count_off, signature,
                )
            }
        };
        super::super::bind::flush_two_pass(seg, super::super::bind::RunEnd::Segment);
        super::super::gpu_times::before_close(seg);
        super::super::submit_markers::end_list(seg);
        let ext = *(seg as *const usize);
        let hr = segment_close(wrapper, seg);
        real::preserve_vtable(seg, ext);
        if hr < 0 {
            // a recording the runtime refused is not submitted: the segment leaves the recording
            // (a list whose Close failed is still open and cannot be reset), its call is dropped,
            // and the next one does not follow it
            static CLOSE_ERR: AtomicU64 = AtomicU64::new(0);
            warn(&CLOSE_ERR, "deferred call", format_args!("Close failed ({hr:#x}), the call is dropped"));
            if trace && index < prefix.before_read {
                inputs.report(seg, index, false);
            }
            super::super::bind::dispatch_dropped();
            super::super::pso_async::note_put_off(super::super::pso_async::PutOff::Dropped);
            if let Some(last) = last {
                super::super::bind::pass_arena(seg, last);
            }
            super::super::title_list::drop_segment(wrapper, seg);
            continue;
        }
        if trace && index < prefix.before_read {
            inputs.report(seg, index, emitted);
        }
        super::super::pso_async::note_put_off(if emitted {
            super::super::pso_async::PutOff::Recorded
        } else {
            super::super::pso_async::PutOff::Skipped
        });
        last = Some(seg);
    }
}

/// (tests) What the next native Close of a put-off segment of this wrapper does instead
/// (`segment_close`; tests run in parallel, so it is the given wrapper's only).
#[cfg(test)]
pub(super) type CloseHook = Box<dyn FnOnce(*mut c_void) -> i32 + Send>;

#[cfg(test)]
pub(super) static CLOSE_HOOK: Mutex<Vec<(usize, CloseHook)>> = Mutex::new(Vec::new());

/// The native Close of `wrapper`'s put-off segment `p`: its HRESULT.
unsafe fn segment_close(wrapper: *mut c_void, p: *mut c_void) -> i32 {
    #[cfg(test)]
    {
        let hook = {
            let mut g = CLOSE_HOOK.lock().unwrap();
            g.iter().position(|h| h.0 == wrapper as usize).map(|i| g.remove(i).1)
        };
        if let Some(hook) = hook {
            return hook(p);
        }
    }
    let _ = wrapper;
    pc::<unsafe extern "system" fn(*mut c_void) -> i32>(p, PC_CLOSE)(p)
}

/// The allocator `list`'s put-off calls recorded on is reset once the GPU is done with them, so
/// their split dispatches' scratch does not outlive them.
pub(super) unsafe fn reset_own_alloc(list: *mut c_void) {
    let own = LISTS.with_if_present(list as usize, |s| s.own_alloc.clone()).flatten();
    let Some(own) = own else { return };
    let own = own.as_raw();
    // (without `alloc_pool` nothing says whether the GPU is done: the next submit resets it)
    if super::super::alloc_pool::enabled() && !super::super::alloc_pool::allocator_in_flight(own as usize) {
        super::super::alloc_pool::title_reset(own).unwrap_or_else(|| real::reset_pc_allocator(own));
    }
}

/// Ends `list`'s segment and opens the next, carrying its recording state across the boundary.
pub(super) unsafe fn split_recording(list: *mut c_void, reason: SegmentReason) -> Option<*mut c_void> {
    if recording_poisoned(list as usize) {
        return None;
    }
    let wrapper = super::super::title_list::wrapper_of(list)?;
    let ty = list_type(list);
    if ty == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return None;
    }
    let extra_segments = reason.extra_segments();
    let deferred_what = match reason {
        SegmentReason::DeferredDispatch(what) => {
            // (a predicated call stays in its list)
            let plain = LISTS
                .with_if_present(list as usize, |s| s.allocator != 0 && s.predication.is_none())
                .unwrap_or(false);
            if !plain {
                return None;
            }
            Some(what)
        }
        SegmentReason::WaitAfterWrite64 | SegmentReason::WaitAfterCpuWrite => None,
    };
    let carry = LISTS.with_if_present(list as usize, |s| SplitCarry::capture(s)).flatten()?;
    let alloc = carry.allocator;
    let bound_pso = carry.bound_pso;
    let depth_bias = carry.depth_bias;
    let index_buffer = carry.index_buffer;
    let depth_bounds = carry.depth_bounds;
    let predication = carry.predication;
    let pred_buf = &carry.pred_buf;
    let bindings = &carry.bindings;

    let dev = device_of(list)?;
    let dev_raw = dev.as_raw() as usize;
    if !super::super::title_list::prepare_split(wrapper, extra_segments) {
        return None;
    }
    let next_pc = reserve_closed_segment(wrapper, &dev, ty)?;
    if !LISTS.try_reserve(next_pc as usize, 1) {
        super::super::title_list::put_spare(wrapper, next_pc);
        return None;
    }
    // the list that takes the producer's place if its Close fails (`replace_failed`); without
    // one, a failed Close fails the whole recording closed
    let stand = reserve_closed_segment(wrapper, &dev, ty);
    let deferred = if let Some(what) = deferred_what {
        match prepare_deferred_segment(wrapper, list, ty) {
            Some(seg) if LISTS.try_reserve(seg as usize, 1) => Some((seg, ListState {
                list_type: Some(ty),
                bindings: Bindings {
                    heaps: bindings.heaps.clone(),
                    has_sampler_heap: bindings.has_sampler_heap,
                    shared_view_heap: bindings.shared_view_heap,
                    ..Default::default()
                },
                deferred: Some(what),
                ..Default::default()
            })),
            Some(seg) => {
                super::super::title_list::put_spare(wrapper, seg);
                super::super::title_list::put_spare(wrapper, next_pc);
                if let Some(stand) = stand {
                    super::super::title_list::put_spare(wrapper, stand);
                }
                return None;
            }
            None => {
                super::super::title_list::put_spare(wrapper, next_pc);
                if let Some(stand) = stand {
                    super::super::title_list::put_spare(wrapper, stand);
                }
                return None;
            }
        }
    } else {
        None
    };
    let mut continuation_state = carry.continuation_state(ty);
    // (what the segments put in unified memory is held for the PC allocator they record on, as
    // `next_pc`'s: the GPU is done with it when with that list's other segments)
    let on = super::super::alloc_pool::current(alloc);
    let next_bindings = super::super::bind::prepare_split(list, next_pc, on);
    let (init_pso, init_generation) = if ty == D3D12_COMMAND_LIST_TYPE_COPY {
        (0, None)
    } else {
        next_bindings.initial_pipeline()
    };
    if let Some(generation) = init_generation {
        drop(continuation_state.pin_native_generation(generation));
    }
    let deferred_bindings = deferred.as_ref().map(|(seg, _)| super::super::bind::prepare_split(list, *seg, on));

    // Commit starts here: all allocation is complete and the continuation exists closed.
    LISTS.with_if_present(list as usize, |s| carry.commit_state(s))?;
    super::super::bind::flush_two_pass(list, super::super::bind::RunEnd::Segment);
    if let Some(((h, i), qty)) = carry.active_query {
        pc::<QueryFn>(list, PC_END_QUERY)(list, h, qty, i);
    }
    if carry.pred_in_state {
        if let Some(pb) = pred_buf {
            transition(list, pb.as_raw() as usize, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON);
        }
    }

    close_castable_direct_primaries(list);
    super::super::gpu_times::before_close(list);
    super::super::submit_markers::end_list(list);
    let ext = *(list as *const usize);
    let close_hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(list, PC_CLOSE)(list);
    real::preserve_vtable(list, ext);
    static CLOSE_ERR: AtomicU64 = AtomicU64::new(0);
    if close_hr < 0 {
        note_close_failure_detail("mid_list_split", list as usize, ty.0, close_hr);
        // A list whose Close failed removes the device when it is submitted, and no Reset opens
        // it again, but it does not hold its allocator: an empty list closed on that allocator
        // takes its place with what UCL tracked of it (waits, Write64 signals, CPU writes; what
        // it recorded for the GPU is lost), and the recording goes on in `next_pc`. Without such
        // a list the whole recording fails closed until the title's next Reset.
        match stand {
            Some(stand) if record_empty(stand, alloc, ty) => {
                move_list_state(list as usize, stand as usize);
                super::super::title_list::replace_failed(wrapper, list, stand);
                warn(&CLOSE_ERR, "mid-list split", format_args!("Close failed ({close_hr:#x}); what the list recorded before the split is lost"));
            }
            _ => {
                if let Some(stand) = stand {
                    super::super::title_list::quarantine(wrapper, stand);
                }
                super::super::title_list::fail_closed(wrapper, list, next_pc, true);
                if let Some((seg, _)) = deferred {
                    super::super::title_list::put_spare(wrapper, seg);
                }
                warn(&CLOSE_ERR, "mid-list split", format_args!("Close failed ({close_hr:#x}); the recording is lost"));
                return None;
            }
        }
    } else if let Some(stand) = stand {
        super::super::title_list::put_spare(wrapper, stand);
    }
    if !reset_reserved_segment(next_pc, alloc, ty, init_pso) {
        super::super::title_list::fail_closed(wrapper, list, next_pc, false);
        if let Some((seg, _)) = deferred {
            super::super::title_list::put_spare(wrapper, seg);
        }
        static RESET_ERR: AtomicU64 = AtomicU64::new(0);
        warn(&RESET_ERR, "mid-list split", format_args!("continuation Reset failed"));
        return None;
    }

    // the next segment is a recording of its own (reset or made here, not through `cl_reset`)
    super::super::dred::reset(next_pc);
    super::super::submit_markers::begin_list(next_pc, ty, super::super::submit_markers::Origin::Title);
    if init_pso != 0 {
        super::super::dred::mark_pipeline(next_pc, bound_pso, init_pso);
    }

    let old_next = LISTS.replace(next_pc as usize, continuation_state);
    if let Some(ref o) = old_next {
        if o.has_sparse() {
            SPARSE_WRITE_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
        if !o.write64_signals.is_empty() {
            WRITE64_SIGNAL_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    drop(old_next);
    super::super::bind::install_prepared_split(next_bindings);
    super::super::lut3d::list_reset(next_pc as usize);
    restore_bindings(next_pc, bindings, ty);
    super::super::target_uses::reseed_bound_targets(next_pc);

    if ty == D3D12_COMMAND_LIST_TYPE_DIRECT {
        let info = if bound_pso != 0 { device_x::base_depth_bias_info(bound_pso) } else { None };
        let cur_epoch = real::native_pso_bind_epoch(next_pc);
        let mut applied_native = false;
        if let Some((true, static_bias)) = info {
            let target = depth_bias.unwrap_or(static_bias);
            // Reset() bound `init_pso` (loading `static_bias`), so native bias must be emitted
            // whenever `target != static_bias` (including explicit zero overriding non-zero static bias).
            if !native_depth_bias_needs_sync(target, static_bias, static_bias, true) {
                LISTS.with_if_present(next_pc as usize, |s| {
                    s.native_bias = target;
                    s.bindings.native_bias_epoch = cur_epoch;
                });
                applied_native = true;
            } else if try_native_depth_bias(next_pc, target) {
                let synced_epoch = real::native_pso_bind_epoch(next_pc);
                LISTS.with_if_present(next_pc as usize, |s| {
                    s.native_bias = target;
                    s.bindings.native_bias_epoch = synced_epoch;
                });
                applied_native = true;
            }
        } else if bound_pso == 0 {
            if let Some(b) = depth_bias {
                if device_x::dynamic_depth_bias_supported(dev_raw as *mut c_void) && try_native_depth_bias(next_pc, b) {
                    let synced_epoch = real::native_pso_bind_epoch(next_pc);
                    LISTS.with_if_present(next_pc as usize, |s| {
                        s.native_bias = b;
                        s.bindings.native_bias_epoch = synced_epoch;
                    });
                    applied_native = true;
                }
            }
        }
        if needs_fallback_depth_bias_pso(depth_bias, info) && !applied_native {
            LISTS.with_if_present(next_pc as usize, |s| {
                s.pso_dirty = true;
            });
            DEPTH_BIAS_USED.store(true, Ordering::Release);
        }
        if let Some(ref view) = index_buffer {
            set_index_buffer(next_pc, Some(view));
        }
        if let Some((min, max)) = depth_bounds {
            pc::<unsafe extern "system" fn(*mut c_void, f32, f32)>(next_pc, PC_OM_SET_DEPTH_BOUNDS)(next_pc, min, max);
        }
    }
    if ty != D3D12_COMMAND_LIST_TYPE_COPY {
        if let (Some(op), Some(pb)) = (predication, pred_buf) {
            let pb_raw = pb.as_raw() as usize;
            transition(next_pc, pb_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PREDICATION);
            pc::<unsafe extern "system" fn(*mut c_void, usize, u64, D3D12_PREDICATION_OP)>(next_pc, PC_SET_PREDICATION)(next_pc, pb_raw, 0, op);
            LISTS.with_if_present(next_pc as usize, |s| {
                s.pred_in_state = true;
            });
        }
    }

    if let Some((seg, state)) = deferred {
        drop(LISTS.replace(seg as usize, state));
        super::super::bind::install_prepared_split(deferred_bindings.unwrap());
        super::super::bind::pass_arena(list, next_pc);
        super::super::target_uses::reseed_bound_targets(seg);
        super::super::title_list::push_segment(wrapper, seg);
    }
    super::super::title_list::activate_segment(wrapper, list, next_pc);
    Some(next_pc)
}

/// Reserve a known-closed continuation without associating the producer's live allocator with a
/// second recording list. A new object is opened on a private allocator and immediately closed.
unsafe fn reserve_closed_segment(
    wrapper: *mut c_void,
    dev: &ID3D12Device,
    ty: D3D12_COMMAND_LIST_TYPE,
) -> Option<*mut c_void> {
    if let Some(spare) = super::super::title_list::pop_spare(wrapper) {
        note_reserved_closed(spare as usize, ty);
        return Some(spare);
    }
    // CreateCommandList1 produces exactly the allocator-free closed object the transaction
    // needs. Keep the older path as a compatibility fallback for devices without ID3D12Device4.
    #[cfg(test)]
    let close_is_hooked = CLOSE_HOOK.lock().unwrap().iter().any(|h| h.0 == wrapper as usize);
    #[cfg(not(test))]
    let close_is_hooked = false;
    if !close_is_hooked {
        if let Some(made) = real::create_closed_pc_command_list(dev.as_raw(), ty) {
            note_reserved_closed(made as usize, ty);
            return Some(made);
        }
    }
    let temp: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).ok()?;
    if !real::is_adopted(temp.as_raw()) {
        real::adopt(temp.as_raw(), real::Kind::CommandAllocator);
    }
    let made = real::create_raw_pc_command_list(dev.as_raw(), ty, temp.as_raw() as usize, 0)?;
    let ext = *(made as *const usize);
    let hr = segment_close(wrapper, made);
    real::preserve_vtable(made, ext);
    if hr >= 0 {
        note_reserved_closed(made as usize, ty);
        Some(made)
    } else {
        static CLOSE_ERR: AtomicU64 = AtomicU64::new(0);
        warn(&CLOSE_ERR, "put-off segment", format_args!("Close failed ({hr:#x})"));
        real::forget_command_list(made);
        pc::<unsafe extern "system" fn(*mut c_void) -> u32>(made, 2)(made);
        None
    }
}

/// A closed standby must not look recordable if its Reset as the continuation later fails.
pub(super) fn note_reserved_closed(list: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    clear_segment_state(list);
    LISTS.with(list, |s| {
        s.allocator = 0;
        s.list_type = Some(ty);
    });
}

pub(super) unsafe fn reset_reserved_segment(list: *mut c_void, alloc: usize, ty: D3D12_COMMAND_LIST_TYPE, init_pso: usize) -> bool {
    let ext = *(list as *const usize);
    let hr = super::super::alloc_pool::reset_list(list as usize, alloc, ty.0, |pc_alloc| {
        pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(list, PC_RESET)(list, pc_alloc, init_pso)
    });
    real::preserve_vtable(list, ext);
    if hr >= 0 {
        reset_copy_scratch(list);
        super::super::bind::reset_uav_dirty(list);
        true
    } else {
        false
    }
}

#[cfg(test)]
thread_local! {
    /// (tests) `record_empty` fails, as when no list can be recorded in a failed list's place.
    pub(super) static RECORD_EMPTY_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Reset `p`, a closed list, onto `alloc` and close it again, empty.
unsafe fn record_empty(p: *mut c_void, alloc: usize, ty: D3D12_COMMAND_LIST_TYPE) -> bool {
    #[cfg(test)]
    if RECORD_EMPTY_FAILS.with(|f| f.get()) {
        return false;
    }
    if !reset_reserved_segment(p, alloc, ty, 0) {
        return false;
    }
    super::super::submit_markers::begin_list(p, ty, super::super::submit_markers::Origin::Title);
    super::super::submit_markers::end_list(p);
    let ext = *(p as *const usize);
    let hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(p, PC_CLOSE)(p);
    real::preserve_vtable(p, ext);
    hr >= 0
}

/// Transfer the failed recording's holds to its empty stand-in. Discard its GPU writes and
/// transitions. The wrapper's private deferred allocator lives on its original primary.
fn move_list_state(from: usize, to: usize) {
    if from == to {
        return;
    }
    // replace_failed changes the recording's first segment but leaves F_PRIMARY unchanged.
    // record_deferred and final Release both look up own_alloc there. Keep it attached under
    // the same entry lock throughout the move, including when a later Reset reuses the stand-in.
    let recording = LISTS.with_if_present(from, |primary| {
        let own_alloc = primary.own_alloc.take()?;
        let list_type = primary.list_type;
        Some(std::mem::replace(primary, ListState {
            own_alloc: Some(own_alloc),
            list_type,
            ..Default::default()
        }))
    }).flatten();
    let Some(mut s) = recording.or_else(|| LISTS.remove_raw(from)) else { return };
    s.texture_writes.clear();
    s.texture_transitions.clear();
    let moved_named = s.list_named.clone();
    let moved_since = s.list_named_since;
    let dropped_retained = s.take_depth_uav_retained();
    let dropped_old = LISTS.replace(to, s).map(|mut old| {
        old.clear_sparse_writes();
        old.clear_sparse_reads();
        old.clear_write64_signals();
        old.clear_waits();
        old
    });
    if !moved_named.is_empty() {
        super::super::late_release::list_named_rekey(from, to, &moved_named, moved_since);
    }
    drop(dropped_retained);
    drop(dropped_old);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn move_list_state_for_test(from: usize, to: usize) {
    move_list_state(from, to);
}

/// Prepare a closed, empty dispatch segment without publishing it into the recording.
unsafe fn prepare_deferred_segment(wrapper: *mut c_void, list: *mut c_void, ty: D3D12_COMMAND_LIST_TYPE) -> Option<*mut c_void> {
    let dev = device_of(list)?;
    // (kept on the primary PC list: the first segment of a recording can be a spare standing in
    // for it, `title_list::reset`, which goes back to the spares, and a split that takes it
    // again replaces what is kept of it; `record_deferred` looks it up there)
    let first = super::super::title_list::backing(wrapper)? as usize;
    let own = LISTS.with_if_present(first, |s| s.own_alloc.clone()).flatten();
    let _own = match own {
        Some(a) => a,
        None => {
            let a: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).ok()?;
            if !real::is_adopted(a.as_raw()) {
                real::adopt(a.as_raw(), real::Kind::CommandAllocator);
            }
            LISTS.with(first, |s| s.own_alloc = Some(a.clone()));
            a
        }
    };
    reserve_closed_segment(wrapper, &dev, ty)
}

/// Record a `Wait32BitValueX` or `Wait64BitValueX` memory wait on `list`.
///
/// If an earlier write in the same open list already targeted an overlapping UMA range, the
/// `COMMON -> COPY_DEST -> COMMON` barrier around that write already orders subsequent work
/// on the GPU, so we do not stall before submission (which would deadlock waiting on our own
/// unsubmitted list). An overlapping CPU-after-segment write must instead close the producer
/// segment and complete its deferred store before this wait is evaluated. A prior `Write64` to
/// another cell keeps its existing split so its signal runs before the wait.
unsafe fn wait_memory(list: *mut c_void, va: u64, width: u8, comparison: u32, value: u64, mask: u64, what: &str) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = width as u64;
    if !va.is_multiple_of(n) {
        return warn(&N, what, format_args!("{va:#x} is not {n}-byte aligned"));
    }
    // (the wait reads the memory on the CPU: the title's own memory too, which `cpu_writes` fills;
    // in a GPU view at its CPU view, where what the lists write into its tiles is read back)
    let at = cpu_at(va);
    super::super::bind::want_view(super::super::gpu_view_demand::Path::Wait, va, n);
    if real::uma_window_buffer_gpu(va as usize, width as usize).is_none() && !crate::gpu::shader::readable(at as usize, width as usize) {
        return warn(&N, what, format_args!("{va:#x} is not readable memory"));
    }
    if compare_u64(comparison, 0, 0).is_none() {
        return warn(&N, what, format_args!("unknown comparison op {comparison}"));
    }
    if comparison == D3D12_COMPARISON_FUNC_ALWAYS.0 as u32 {
        return;
    }
    if comparison == D3D12_COMPARISON_FUNC_NEVER.0 as u32 {
        return warn(&N, what, format_args!("NEVER comparison at {va:#x} (skipped to avoid hang)"));
    }
    let placement = LISTS.with(list as usize, |s| {
        let placement = s.wait_placement(va, n);
        match placement {
            WaitPlacement::OrderedInSegment => None,
            WaitPlacement::RecordHere => {
                s.push_wait(PendingWait { va: at, width, comparison, value, mask, after_write64: false });
                None
            }
            WaitPlacement::SplitAfterCpuWrite | WaitPlacement::SplitAfterWrite64 => Some(placement),
        }
    });
    let Some(placement) = placement else { return };
    let continuation = try_split_for_wait(list, placement);
    let Some(target) = wait_target_after_split(list, placement, continuation) else {
        static SPLIT_FAILED: AtomicU64 = AtomicU64::new(0);
        return warn(
            &SPLIT_FAILED,
            what,
            format_args!("could not create a segment boundary after the deferred CPU write; the dependent wait was not recorded"),
        );
    };
    LISTS.with(target as usize, |s| {
        let after_write64 = !s.write64_signals.is_empty();
        s.push_wait(PendingWait { va: at, width, comparison, value, mask, after_write64 });
    });
}

/// command list #71 Wait32BitValueX(address, comparison, value, mask, flags)
pub(in crate::hle::d3d12x) unsafe extern "system" fn wait32_x(this: *mut c_void, va: u64, comparison: u32, value: u32, mask: u32, _flags: u32) {
    wait_memory(this, va, 4, comparison, value as u64, mask as u64, "Wait32BitValueX");
}

/// command list #72 Wait64BitValueX(address, comparison, value, flags): the whole 64-bit value
/// is compared. What comes after the value is not a mask: a retail game passes a 32-bit 1 there (the
/// upper half of the stack slot is whatever was left in it – 0x231_0000_0001), and read as a
/// mask its waits for a counter at 2 ≥ 1, 4 ≥ 2 … never held: each timed out (2 s a frame, the
/// game stood still after its first cinematic).
pub(in crate::hle::d3d12x) unsafe extern "system" fn wait64_x(this: *mut c_void, va: u64, comparison: u32, value: u64, _flags: u64, _more: u32) {
    wait_memory(this, va, 8, comparison, value, u64::MAX, "Wait64BitValueX");
}

/// command list #93 KickoffX(): flush commands recorded so far by closing the list, submitting
/// it to a compatible live command queue, and resetting it on the same command allocator so
/// recording can continue seamlessly until the title's normal `Close` + `ExecuteCommandLists`.
///
/// If no compatible queue or allocator is known yet (e.g. a bundle, or a list created before
/// any queue of its type exists), `KickoffX` is a safe logged no-op and the recorded work runs
/// at `Close` + `ExecuteCommandLists`.
///
/// # Safety
/// `this` must be a valid adopted `ID3D12GraphicsCommandList` pointer.
static KICKOFF_TEXTURE_WRITE_COUNT: AtomicU64 = AtomicU64::new(0);

pub(in crate::hle::d3d12x) fn kickoff_texture_write_count() -> u64 {
    KICKOFF_TEXTURE_WRITE_COUNT.load(Ordering::Relaxed)
}

pub unsafe extern "system" fn kickoff_x(this: *mut c_void) {
    static NO_QUEUE: AtomicU64 = AtomicU64::new(0);
    static ERR: AtomicU64 = AtomicU64::new(0);
    let mut physical = Vec::new();
    if !super::super::title_list::wrapper_of(this).is_some_and(|wrapper| super::super::title_list::push_segments(wrapper, &mut physical)) {
        physical.push(this);
    }
    if any_recording_poisoned(&physical) {
        return warn(&ERR, "KickoffX", format_args!("recording is poisoned by an unavailable pipeline bind"));
    }
    let ty = list_type(this);
    if ty == D3D12_COMMAND_LIST_TYPE_BUNDLE {
        return;
    }
    let dev = device_of(this);
    let dev_raw = dev.as_ref().map_or(0, |d| d.as_raw() as usize);
    let Some((alloc, queue)) = LISTS
        .with_if_present(this as usize, |s| {
            if s.allocator == 0 {
                if once(&NO_QUEUE, 4) {
                    crate::xlog_info!("D3D12.X: KickoffX – list allocator unknown, deferring to Close + ExecuteCommandLists");
                }
                return None;
            }
            let Some(q) = pick_queue(s.last_queue, dev_raw, s.list_type.unwrap_or(ty)) else {
                if once(&NO_QUEUE, 4) {
                    crate::xlog_info!("D3D12.X: KickoffX – no live queue of type {} yet, deferring to Close + ExecuteCommandLists", ty.0);
                }
                return None;
            };
            Some((s.allocator, q))
        })
        .unwrap_or_else(|| {
            if once(&NO_QUEUE, 4) {
                crate::xlog_info!("D3D12.X: KickoffX – list allocator unknown, deferring to Close + ExecuteCommandLists");
            }
            None
        })
    else {
        return;
    };
    let Some(queue_pin) = super::super::present::pin_queue_for_internal_work(queue) else {
        return warn(&ERR, "KickoffX", format_args!("selected queue is retiring; deferring to Close + ExecuteCommandLists"));
    };
    if super::super::deferred_queue::is_queue_held(queue) {
        return;
    }
    let wrapper = super::super::title_list::wrapper_of(this);
    let mut standby = if let Some(wrapper) = wrapper {
        let Some(dev) = dev.as_ref() else {
            return warn(&ERR, "KickoffX", format_args!("could not get the command-list device for fail-closed preflight"));
        };
        if !super::super::title_list::prepare_fail_closed(wrapper) {
            return warn(&ERR, "KickoffX", format_args!("could not reserve fail-closed bookkeeping"));
        }
        let Some(standby) = reserve_closed_segment(wrapper, dev, ty) else {
            return warn(&ERR, "KickoffX", format_args!("could not reserve a closed standby"));
        };
        Some((wrapper, standby))
    } else {
        None
    };
    let Some((bound_pso, depth_bias, index_buffer, depth_bounds, predication, pred_buf, pred_in_state, active_query, preclose_effects, current_trace)) =
        LISTS.with_if_present(this as usize, |s| {
            let active_query = s.occlusion.end_active_early();
            let preclose_effects = take_kickoff_effects_before_close(s, standby.is_some());
            let pred_in_state = std::mem::replace(&mut s.pred_in_state, false);
            let pred_buf = s.pred_buf.as_ref().map(|r| r.as_raw() as usize);
            let current_trace = sync_state_tracing().then(|| s.write64_trace.clone()).flatten();
            (s.bound_pso, s.depth_bias, s.index_buffer, s.depth_bounds, s.predication, pred_buf, pred_in_state, active_query, preclose_effects, current_trace)
        })
    else {
        if let Some((wrapper, standby)) = standby {
            super::super::title_list::put_spare(wrapper, standby);
        }
        return;
    };

    super::super::bind::flush_two_pass(this, super::super::bind::RunEnd::Segment);
    // End any active occlusion query before Close (PC forbids closing with an open query).
    if let Some(((h, i), qty)) = active_query {
        pc::<QueryFn>(this, PC_END_QUERY)(this, h, qty, i);
    }
    if pred_in_state {
        if let Some(pb) = pred_buf {
            transition(this, pb, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON);
        }
    }

    close_castable_direct_primaries(this);
    super::super::gpu_times::before_close(this);
    super::super::submit_markers::end_list(this);
    let ext = *(this as *const usize);
    let close_hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(this, PC_CLOSE)(this);
    real::preserve_vtable(this, ext);
    if close_hr < 0 {
        let ty = list_type(this).0;
        note_close_failure_detail("kickoff", this as usize, ty, close_hr);
        if let Some(effects) = preclose_effects {
            restore_kickoff_native_generations(this as usize, effects.native_generations);
            restore_kickoff_depth_uav_retained(this as usize, effects.depth_uav_retained);
        }
        if let Some((wrapper, standby)) = standby {
            super::super::title_list::fail_closed(wrapper, this, standby, true);
        }
        return warn(&ERR, "KickoffX", format_args!("Close failed ({close_hr:#x})"));
    }
    let effects = match preclose_effects {
        Some(effects) => effects,
        None => LISTS.with_if_present(this as usize, take_kickoff_effects).unwrap_or(KickoffEffects {
            waits: Vec::new(), sparse_writes: (Vec::new(), Vec::new()), sparse_reads: Vec::new(), texture_writes: Vec::new(), texture_transitions: Vec::new(), uses_shared_view_heap: false, write64_signals: Vec::new(), cpu_writes: Vec::new(), native_generations: Vec::new(), depth_uav_retained: Vec::new(),
        }),
    };
    let KickoffEffects {
        waits, sparse_writes, sparse_reads, texture_writes, texture_transitions, uses_shared_view_heap,
        write64_signals, cpu_writes, native_generations, depth_uav_retained,
    } = effects;
    let q_raw = queue_pin.as_raw();
    // Track queues whose first submission arrives through KickoffX before lists are prepared, so
    // any completion snapshot taken before or during execution already covers this queue.
    super::super::present::track_queue(q_raw as usize);
    let kickoff_wrapper = super::super::title_list::wrapper_of(this);
    if let Some(wrapper) = kickoff_wrapper {
        record_deferred(wrapper);
    }
    super::super::capture::kickoff(this, queue);

    let own_writes: Vec<_> = submission::window_writes(&sparse_writes.0, &sparse_writes.1).collect();
    let mut kickoff_tracked_writes = sparse_writes.0.clone();
    let mut kickoff_tracked_reads = Vec::new();
    let hot_on = super::super::title_textures::hot_looks_enabled();
    if hot_on {
        for &(at, len) in &sparse_reads {
            super::super::title_textures::coalesce_sparse_read_into(&mut kickoff_tracked_reads, at, len);
        }
        super::super::bind::append_sparse_reads_of(this, &mut kickoff_tracked_reads);
    }
    let prior_peek = super::super::title_list::peek_prior_for_kickoff(this);
    if !prior_peek.is_empty() {
        for &p in &prior_peek {
            LISTS.with_if_present(p as usize, |s| {
                kickoff_tracked_writes.extend_from_slice(&s.sparse_writes);
                if hot_on {
                    for &(at, len) in &s.sparse_reads {
                        super::super::title_textures::coalesce_sparse_read_into(&mut kickoff_tracked_reads, at, len);
                    }
                }
            });
            if hot_on {
                super::super::bind::append_sparse_reads_of(p, &mut kickoff_tracked_reads);
            }
        }
    }
    // Execution order (`rev#4207` #1): prior split segments execute FIRST, then `this`'s own
    // `texture_writes` (captured in the local `texture_writes` vec because `take_kickoff_effects`
    // already drained `LISTS[this].texture_writes`).
    let mut kickoff_texture_writes: Vec<super::super::title_textures::GpuWrite> = Vec::new();
    for &p in &prior_peek {
        LISTS.with_if_present(p as usize, |s| {
            kickoff_texture_writes.extend_from_slice(&s.texture_writes);
        });
    }
    kickoff_texture_writes.extend_from_slice(&texture_writes);
    if !kickoff_texture_writes.is_empty() {
        KICKOFF_TEXTURE_WRITE_COUNT.fetch_add(kickoff_texture_writes.len() as u64, Ordering::Relaxed);
    }
    let _due = real::wait_for_memory_or_stop([this].iter().chain(&prior_peek));
    super::super::target_uses::recheck_lists_before_submit([this].into_iter().chain(prior_peek.iter().copied()));
    let mut guarded_submit = real::begin_guarded_title_submission_with_texture_writes(
        q_raw,
        &[this],
        &kickoff_tracked_writes,
        &kickoff_tracked_reads,
        &kickoff_texture_writes,
    );
    super::super::unbound_write_check::check_submission_iter([this].into_iter().chain(prior_peek.iter().copied()));
    super::super::gpu_profile::note_queue(q_raw);
    type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
    let exec: ExecFn = transmute_copy(&real::orig_fn(q_raw, PC_QUEUE_EXECUTE_COMMAND_LISTS));

    // If this list was previously split mid-recording around a memory wait, flush all earlier closed
    // segments in exact order before submitting `this`, then resume recording on `primary`.
    let kickoff_split = super::super::title_list::reclaim_for_kickoff(this);
    let mut prior_cpu_completions = Vec::new();
    let mut wait_after_cpu_write = false;
    let mut gate = super::super::alloc_pool::SubmissionGate::default();
    let mut fatal_ordering_failure: Option<real::SubmitOrderingFailure> = None;
    let track_shared_view_epochs = super::super::vram::srv_tracking_enabled();
    if let Some((_, ref prior, _)) = kickoff_split {
        if !prior.is_empty() {
            let plan = submission_plan(prior);
            wait_after_cpu_write = plan.cpu_producer_overlaps(&waits, plan.effects.len());
            let mut submitted = Vec::with_capacity(prior.len());
            // (`this` goes out after them)
            let again = |done: &[*mut c_void], left: &[*mut c_void], writes: &[(usize, usize)]| {
                mapped_after_wait(q_raw, done, &[left, &[this]].concat(), &[writes, &own_writes].concat(), Some(&mut guarded_submit))
            };
            let (completions, _) = execute_submission_plan_with_completions(q_raw, &plan, &waits, again, |chunk| {
                match real::submit_ordered_in_queue_turn_with(
                    q_raw as usize,
                    real::SUBMIT_ORDERING_MAX_RETRIES,
                    || real::verify_vram_ordered_for_submit_in_turn(q_raw),
                    || real::verify_sparse_ordered_for_submit_in_turn(q_raw),
                    || real::device_is_removed_nonstopping(),
                    std::thread::yield_now,
                    || {
                        let lists = chunk.lists();
                        if !submit_title_chunk(
                            &mut gate,
                            q_raw,
                            lists,
                            track_shared_view_epochs && chunk.uses_shared_view_heap(),
                            chunk.has_native_generations(),
                            chunk.native_generations(),
                            chunk.has_depth_uav_retained(),
                            chunk.depth_uav_retained(),
                            || {
                                if super::super::dred::dred_ei() {
                                    let _ = super::super::alloc_pool::note_resubmits(q_raw, lists);
                                }
                            },
                            |exec_lists| super::super::deferred_queue::submit_execute_raw(q_raw, exec_lists, || exec(q_raw, exec_lists.len() as u32, exec_lists.as_ptr())),
                        ) {
                            return (false, None);
                        }
                        super::super::gpu_times::executed(q_raw, lists);
                        submitted.extend_from_slice(lists);
                        copy_scratch_submitted(q_raw, lists);
                        on_lists_submitted(lists);
                        let completion = chunk.submit_effects(q_raw);
                        note_submitted(q_raw);
                        (true, completion)
                    },
                ) {
                    Ok(res) => res,
                    Err(kind) => {
                        fatal_ordering_failure = Some(kind);
                        (false, None)
                    }
                }
            });
            prior_cpu_completions = completions;
            // (`UCL_DUMP_TARGETS`' 3D textures: what ran is in their states, the segments record anew)
            super::super::lut3d::submitted(&submitted);
            for &p in &submitted {
                super::super::lut3d::list_reset(p as usize);
                LISTS.with_if_present(p as usize, |s| {
                    s.texture_transitions.clear();
                });
            }
        }
    }
    if fatal_ordering_failure.is_none() && !gate.failed() && !waits.is_empty() {
        if wait_after_cpu_write {
            for completion in prior_cpu_completions.drain(..) {
                let _ = completion.wait();
            }
        }
        if sparse_again_after_split(wait_all_on(q_raw, &waits, &write64_signals), split_sparse_after_cpu_waits_only()) {
            mapped_after_wait(q_raw, &prior_peek, &[this], &own_writes, Some(&mut guarded_submit));
        }
    }

    let one = [this];
    let mut cpu_writes = Some(cpu_writes);
    let current_submitted = if fatal_ordering_failure.is_none() {
        match real::submit_ordered_in_queue_turn_with(
            q_raw as usize,
            real::SUBMIT_ORDERING_MAX_RETRIES,
            || real::verify_vram_ordered_for_submit_in_turn(q_raw),
            || real::verify_sparse_ordered_for_submit_in_turn(q_raw),
            || real::device_is_removed_nonstopping(),
            std::thread::yield_now,
            || {
                let submitted = submit_title_chunk(
                    &mut gate,
                    q_raw,
                    &one,
                    track_shared_view_epochs && uses_shared_view_heap,
                    !native_generations.is_empty(),
                    native_generations.iter(),
                    !depth_uav_retained.is_empty(),
                    depth_uav_retained.iter(),
                    || {
                        if super::super::dred::dred_ei() {
                            let _ = super::super::alloc_pool::note_resubmits(q_raw, &one);
                        }
                    },
                    |exec_lists| super::super::deferred_queue::submit_execute_raw(q_raw, exec_lists, || exec(q_raw, exec_lists.len() as u32, exec_lists.as_ptr())),
                );
                if submitted {
                    if let Some(trace) = &current_trace {
                        mark_trace(trace, ListEvent::Executed);
                    }
                    super::super::gpu_times::executed(q_raw, &one);
                    super::super::lut3d::submitted(&one);
                    super::super::lut3d::list_reset(this as usize);
                    copy_scratch_submitted(q_raw, &one);
                    on_lists_submitted(&one);
                    super::super::title_textures::publish_submission_effects(queue_identity(q_raw as usize), &texture_writes, &texture_transitions);
                    if let Some(w) = kickoff_wrapper {
                        super::super::title_textures::forget_list_closed(w as usize);
                    }
                    signal_write64_pairs(q_raw, &write64_signals);
                    if !sparse_writes.0.is_empty() || !sparse_writes.1.is_empty() || super::super::sparse::has_shader_copy_readbacks() {
                        if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&q_raw) {
                            super::super::sparse::readback_after_execute(q, &sparse_writes.0, &sparse_writes.1);
                        }
                    }
                    if let Some(writes) = cpu_writes.take() {
                        super::super::cpu_writes::after(q_raw, writes);
                    }
                    note_submitted(q_raw);
                }
                submitted
            },
        ) {
            Ok(submitted) => submitted,
            Err(kind) => {
                fatal_ordering_failure = Some(kind);
                false
            }
        }
    } else {
        false
    };
    drop(guarded_submit);
    if let Some(failure) = fatal_ordering_failure {
        drop(queue_pin);
        real::stop_on_submit_ordering_failure(q_raw, failure);
    }
    if !current_submitted {
        if once(&ERR, 8) {
            crate::xlog_warn!("D3D12.X: KickoffX – could not reserve submission retirement state; resetting the unsubmitted recording");
        }
        clear_list_named_resources(this as usize);
    }
    // Submitted or discarded, `this` starts a new recording in the common Reset tail.

    let mut kickoff_branch = if kickoff_split.is_some() {
        super::super::late_release::kickoff_branch::PRIMARY
    } else {
        super::super::late_release::kickoff_branch::SAME
    };
    let mut target = if let Some((primary, _, reclaimed)) = kickoff_split {
        let (ended_early, pred_buf_obj, mut bindings_copy) = LISTS
            .with_if_present(this as usize, |s| {
                (std::mem::take(&mut s.occlusion.ended_early), s.pred_buf.clone(), s.bindings.clone())
            })
            .unwrap_or_else(|| (Vec::new(), None, Bindings::default()));
        bindings_copy.fixed_dedup_valid = 0;
        // (`primary` records on the PC allocator the title's allocator stands for: its Reset below)
        super::super::bind::inherit_for_split(this, primary, super::super::alloc_pool::current(alloc));
        for seg in reclaimed {
            super::super::bind::reset(seg as *mut c_void, 0, 0);
            clear_segment_state(seg);
            super::super::alloc_pool::retire_recording(seg);
        }
        let (old_generations, old_depth_retained, old_named) = LISTS
            .with_if_present(primary as usize, |s| {
                s.allocator = alloc;
                s.bound_pso = bound_pso;
                s.depth_bias = depth_bias;
                s.index_buffer = index_buffer;
                s.depth_bounds = depth_bounds;
                s.predication = predication;
                s.pred_buf = pred_buf_obj;
                s.pred_in_state = false;
                s.occlusion = Occlusion { active: None, ended_early };
                s.written_ranges.clear();
                s.segment_write_producers.clear();
                s.clear_sparse_writes();
                s.clear_sparse_reads();
                s.clear_write64_signals();
                s.clear_waits();
                s.texture_writes.clear();
                s.cpu_writes.clear();
                s.bindings = bindings_copy;
        let old_named = std::mem::take(&mut s.list_named);
        s.list_named_since = None;
        s.submitted_since_reset = false;
        (s.take_native_generations(), s.take_depth_uav_retained(), old_named)
            })
            .unwrap_or_else(|| (Vec::new(), Vec::new(), Vec::new()));
        if !old_named.is_empty() {
            let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
            super::super::late_release::list_named_clear(primary as usize, &raws);
        }
        drop(old_generations);
        drop(old_depth_retained);
        primary
    } else {
        this
    };

    let (init_pso, init_generation) = super::super::bind::initial_pipeline(target);
    let reset_hr = if super::super::deferred_queue::is_list_deferred(target as usize) {
        if let Some((wrapper, standby_pc)) = standby.take() {
            let ext_standby = *(standby_pc as *const usize);
            let hr = super::super::alloc_pool::reset_list(standby_pc as usize, alloc, list_type(standby_pc).0, |pc_alloc| {
                pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(standby_pc, PC_RESET)(standby_pc, pc_alloc, init_pso)
            });
            real::preserve_vtable(standby_pc, ext_standby);
            if hr >= 0 {
                let (ended_early, pred_buf_obj, mut bindings_copy, carried_last_queue) = LISTS
                    .with_if_present(target as usize, |s| {
                        (
                            std::mem::take(&mut s.occlusion.ended_early),
                            s.pred_buf.clone(),
                            s.bindings.clone(),
                            s.last_queue,
                        )
                    })
                    .unwrap_or_else(|| (Vec::new(), None, Bindings::default(), None));
                bindings_copy.fixed_dedup_valid = 0;
                super::super::bind::inherit_for_split(target, standby_pc, super::super::alloc_pool::current(alloc));
                super::super::bind::reset(target, 0, 0);
                real::dispatch_chain::list_reset(target as usize);
                super::super::title_list::swap_in_standby(wrapper, target, standby_pc);
                let mut old_named = Vec::new();
                LISTS.with(standby_pc as usize, |s| {
                    s.allocator = alloc;
                    s.list_type = Some(ty);
                    s.last_queue = carried_last_queue.or(Some(queue));
                    s.bound_pso = bound_pso;
                    s.depth_bias = depth_bias;
                    s.index_buffer = index_buffer;
                    s.depth_bounds = depth_bounds;
                    s.predication = predication;
                    s.pred_buf = pred_buf_obj;
                    s.pred_in_state = false;
                    s.occlusion = Occlusion { active: None, ended_early };
                    s.written_ranges.clear();
                    s.segment_write_producers.clear();
                    s.clear_sparse_writes();
                    s.clear_sparse_reads();
                    s.clear_write64_signals();
                    s.clear_waits();
                    s.texture_writes.clear();
                    s.cpu_writes.clear();
                    s.bindings = bindings_copy;
                    old_named = std::mem::take(&mut s.list_named);
                    s.list_named_since = None;
                    s.submitted_since_reset = false;
                });
                if !old_named.is_empty() {
                    let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
                    super::super::late_release::list_named_clear(standby_pc as usize, &raws);
                }
                kickoff_branch = super::super::late_release::kickoff_branch::STANDBY;
                target = standby_pc;
            } else {
                standby = Some((wrapper, standby_pc));
            }
            hr
        } else {
            if super::super::deferred_queue::wait_list_executed(target as usize, Duration::from_secs(5))
                == super::super::deferred_queue::WaitOutcome::Timeout
            {
                crate::xlog_warn!(
                    "D3D12.X: KickoffX Reset refused – list {:#x} is still queued in deferred_queue after 5 s",
                    target as usize
                );
                0x8000_4005u32 as i32
            } else {
                let ext_closed = *(target as *const usize);
                let hr = super::super::alloc_pool::reset_list(target as usize, alloc, list_type(target).0, |pc_alloc| {
                    pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(target, PC_RESET)(target, pc_alloc, init_pso)
                });
                real::preserve_vtable(target, ext_closed);
                hr
            }
        }
    } else {
        let ext_closed = *(target as *const usize);
        let hr = super::super::alloc_pool::reset_list(target as usize, alloc, list_type(target).0, |pc_alloc| {
            pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(target, PC_RESET)(target, pc_alloc, init_pso)
        });
        real::preserve_vtable(target, ext_closed);
        hr
    };
    settle_kickoff_standby(
        standby,
        reset_hr >= 0,
        |wrapper, standby| super::super::title_list::put_spare(wrapper, standby),
        |wrapper, standby, producer_broken| super::super::title_list::fail_closed(wrapper, target, standby, producer_broken),
    );
    if reset_hr < 0 {
        return warn(&ERR, "KickoffX", format_args!("Reset after kickoff failed ({reset_hr:#x})"));
    }
    super::super::late_release::note_kickoff_branch(kickoff_branch);
    super::super::sparse::forget_buffer_uses(target as usize);
    super::super::bind::reset_uav_dirty(target);
    super::super::bind::invalidate_pc_root_cache_both(target);
    record_native_generation(target as usize, init_generation);
    trace_list(target as usize, ListEvent::Reset);
    super::super::submit_markers::begin_list(target, ty, super::super::submit_markers::Origin::Title);
    if super::super::dred::dred_ei() {
        super::super::dred::reset(target);
        if target == this {
            let (has_res, retired, scratch_used, scratch_taken, marks) = super::super::bind::kept_state(this);
            if has_res || retired > 0 || scratch_used > 0 || scratch_taken > 0 || marks > 0 {
                let n = super::super::bind::note_kickoff_kept_state();
                if n <= 8 || n.is_power_of_two() {
                    crate::xlog_warn!(
                        "D3D12.X: DRED check: KickoffX reset list {:#x} natively with its bind state kept (res_buf {}, {retired} retired, scratch {scratch_used}/{scratch_taken} B, {marks} marks; #{n} so far)",
                        this as usize,
                        if has_res { "y" } else { "n" },
                    );
                }
            }
        }
    }
    reset_copy_scratch(target);
    let bindings = LISTS.with_if_present(target as usize, |s| s.bindings.clone());
    if let Some(b) = bindings {
        restore_bindings(target, &b, ty);
    }
    super::super::target_uses::reseed_bound_targets(target);

    // Reset() cleared the PC list's native RSSetDepthBias state to (0, 0, 0) and bound init_pso.
    LISTS.with_if_present(target as usize, |s| {
        s.native_bias = DepthBias::ZERO;
        s.using_fallback_pso = false;
        s.pso_dirty = false;
        s.bindings.fixed_dedup_valid = 0;
        s.submitted_since_reset = false;
        // (other queues may run between what went and what follows)
        s.depth_in_step.clear();
    });
    if ty == D3D12_COMMAND_LIST_TYPE_DIRECT {
        let info = if bound_pso != 0 { device_x::base_depth_bias_info(bound_pso) } else { None };
        let cur_epoch = real::native_pso_bind_epoch(target);
        let mut applied_native = false;
        if let Some((true, static_bias)) = info {
            let target_bias = depth_bias.unwrap_or(static_bias);
            if !native_depth_bias_needs_sync(target_bias, static_bias, static_bias, true) {
                LISTS.with_if_present(target as usize, |s| {
                    s.native_bias = target_bias;
                    s.bindings.native_bias_epoch = cur_epoch;
                });
                applied_native = true;
            } else if try_native_depth_bias(target, target_bias) {
                let synced_epoch = real::native_pso_bind_epoch(target);
                LISTS.with_if_present(target as usize, |s| {
                    s.native_bias = target_bias;
                    s.bindings.native_bias_epoch = synced_epoch;
                });
                applied_native = true;
            }
        } else if bound_pso == 0 {
            if let Some(b) = depth_bias {
                if device_x::dynamic_depth_bias_supported(dev_raw as *mut c_void) && try_native_depth_bias(target, b) {
                    let synced_epoch = real::native_pso_bind_epoch(target);
                    LISTS.with_if_present(target as usize, |s| {
                        s.native_bias = b;
                        s.bindings.native_bias_epoch = synced_epoch;
                    });
                    applied_native = true;
                }
            }
        }
        if needs_fallback_depth_bias_pso(depth_bias, info) && !applied_native {
            LISTS.with_if_present(target as usize, |s| {
                s.pso_dirty = true;
            });
            DEPTH_BIAS_USED.store(true, Ordering::Release);
        }
        if let Some(ref view) = index_buffer {
            set_index_buffer(target, Some(view));
        }
        if let Some((min, max)) = depth_bounds {
            pc::<unsafe extern "system" fn(*mut c_void, f32, f32)>(target, PC_OM_SET_DEPTH_BOUNDS)(target, min, max);
        }
    }
    if let (Some(op), Some(pb)) = (predication, pred_buf) {
        transition(target, pb, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PREDICATION);
        pc::<unsafe extern "system" fn(*mut c_void, usize, u64, D3D12_PREDICATION_OP)>(target, PC_SET_PREDICATION)(target, pb, 0, op);
        LISTS.with_if_present(target as usize, |s| {
            s.pred_in_state = true;
        });
    }
}

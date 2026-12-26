//! Immutable submission plans, chunk execution, and command queue lifecycle.
use super::*;

/// Immutable effects recorded by one physical command-list segment at submission planning time.
#[derive(Clone, Default)]
pub(super) struct SegmentEffects {
    pub(super) waits: Vec<PendingWait>,
    pub(super) write_producers: RecordedWriteProducers,
    pub(super) write64_signals: Vec<(u64, u64)>,
    pub(super) sparse_writes: Vec<(usize, usize)>,
    pub(super) sparse_reads: Vec<(usize, usize)>,
    /// Immediates into windows the GPU has a copy of: the CPU's view gets them from UCL.
    pub(super) sparse_imm: Vec<(usize, u64, u8)>,
    pub(super) texture_writes: Vec<super::super::title_textures::GpuWrite>,
    pub(super) texture_transitions: Vec<super::super::title_textures::Transition>,
    pub(super) uses_shared_view_heap: bool,
    pub(super) cpu_writes: Vec<super::super::cpu_writes::Write>,
    pub(super) native_generations: Vec<super::super::pso_async::NativeGeneration>,
    pub(super) depth_uav_retained: Vec<ID3D12Resource>,
}

impl SegmentEffects {
    pub(super) fn producer_overlaps(&self, producer: WriteProducer, va: u64, size: u64) -> bool {
        self.write_producers.overlaps(producer, va, size)
    }
}

/// One queue submission's physical lists and their effects, kept in matching chronological order.
pub(in crate::hle::d3d12x) struct SubmissionPlan {
    pub(super) lists: Vec<*mut c_void>,
    pub(super) effects: Vec<SegmentEffects>,
    /// Exact recording tokens captured with `effects`; empty when causal dumps are disabled.
    pub(super) traces: Vec<Option<Arc<Mutex<ListTrace>>>>,
    /// Per-segment dependency on an earlier CPU-after-segment producer; empty on the no-wait fast path.
    pub(super) waits_after_cpu_write: Vec<bool>,
    pub(super) has_waits: bool,
}

impl SubmissionPlan {
    pub(super) fn capture(lists: &[*mut c_void]) -> Self {
        if lists.is_empty() {
            return Self { lists: Vec::new(), effects: Vec::new(), traces: Vec::new(), waits_after_cpu_write: Vec::new(), has_waits: false };
        }
        let tracing = sync_state_tracing();
        let mut effects = Vec::with_capacity(lists.len());
        let mut traces = if tracing { Vec::with_capacity(lists.len()) } else { Vec::new() };
        for &list in lists {
            let (mut eff, tr) = LISTS
                .with_if_present(list as usize, |s| {
                    let eff = SegmentEffects {
                        waits: s.pending_waits.clone(),
                        write_producers: s.segment_write_producers.clone(),
                        write64_signals: s.write64_signals.clone(),
                        sparse_writes: s.sparse_writes.clone(),
                        sparse_reads: s.sparse_reads.clone(),
                        sparse_imm: s.sparse_imm.clone(),
                        texture_writes: s.texture_writes.clone(),
                        texture_transitions: s.texture_transitions.clone(),
                        uses_shared_view_heap: s.uses_shared_view_heap,
                        cpu_writes: s.cpu_writes.clone(),
                        native_generations: s.native_generations.clone(),
                        depth_uav_retained: s.depth_uav_retained.clone(),
                    };
                    let tr = tracing.then(|| s.write64_trace.clone()).flatten();
                    (eff, tr)
                })
                .unwrap_or_else(|| (SegmentEffects::default(), None));
            if super::super::title_textures::hot_looks_enabled() {
                super::super::bind::append_sparse_reads_of(list, &mut eff.sparse_reads);
            }
            effects.push(eff);
            if tracing {
                traces.push(tr);
            }
        }
        let has_waits = effects.iter().any(|e| !e.waits.is_empty());
        let waits_after_cpu_write = if has_waits {
            let mut prior_cpu_writes = RecordedWrites::default();
            effects
                .iter()
                .map(|effects| {
                    let depends = effects.waits.iter().any(|w| prior_cpu_writes.overlaps(w.va, w.width as u64));
                    prior_cpu_writes.extend(effects.write_producers.ranges(WriteProducer::CpuAfterSegment));
                    depends
                })
                .collect()
        } else {
            Vec::new()
        };
        Self { lists: lists.to_vec(), effects, traces, waits_after_cpu_write, has_waits }
    }

    pub(in crate::hle::d3d12x) fn sparse_write_ranges(&self) -> Vec<(usize, usize)> {
        self.effects.iter().flat_map(|e| e.sparse_writes.iter().copied()).collect()
    }

    /// What the lists from `first` on write in the sparse windows, single values too.
    fn window_writes_from(&self, first: usize) -> Vec<(usize, usize)> {
        self.effects[first..].iter().flat_map(|e| window_writes(&e.sparse_writes, &e.sparse_imm)).collect()
    }

    pub(in crate::hle::d3d12x) fn sparse_read_ranges(&self) -> Vec<(usize, usize)> {
        if !super::super::title_textures::hot_looks_enabled() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for e in &self.effects {
            for &(at, len) in &e.sparse_reads {
                super::super::title_textures::coalesce_sparse_read_into(&mut out, at, len);
            }
        }
        out
    }

    pub(in crate::hle::d3d12x) fn has_waits(&self) -> bool {
        self.has_waits
    }

    pub(in crate::hle::d3d12x) fn has_texture_write_for(&self, res: usize) -> bool {
        self.effects
            .iter()
            .any(|ef| ef.texture_writes.iter().any(|w| w.res == res))
    }

    pub(in crate::hle::d3d12x) fn all_texture_writes(&self) -> Vec<super::super::title_textures::GpuWrite> {
        self.effects
            .iter()
            .flat_map(|ef| ef.texture_writes.iter().copied())
            .collect()
    }

    pub(super) fn cpu_producer_overlaps(&self, waits: &[PendingWait], before: usize) -> bool {
        self.effects[..before].iter().any(|e| {
            waits.iter().any(|w| e.producer_overlaps(WriteProducer::CpuAfterSegment, w.va, w.width as u64))
        })
    }

    pub(super) fn chunk_needs_cpu_completion(&self, start: usize, end: usize, external_waits: &[PendingWait]) -> bool {
        self.effects[start..end].iter().any(|producer| {
            self.effects[end..]
                .iter()
                .flat_map(|e| &e.waits)
                .chain(external_waits)
                .any(|w| producer.producer_overlaps(WriteProducer::CpuAfterSegment, w.va, w.width as u64))
        })
    }
}

/// A list's `sparse_writes` and `sparse_imm`, as ranges.
pub(super) fn window_writes<'a>(writes: &'a [(usize, usize)], values: &'a [(usize, u64, u8)]) -> impl Iterator<Item = (usize, usize)> + 'a {
    writes.iter().copied().chain(values.iter().map(|&(va, _, bytes)| (va, (bytes & 0x7f) as usize)))
}

#[derive(Clone, Copy)]
pub(in crate::hle::d3d12x) struct SubmissionChunk<'a> {
    pub(super) lists: &'a [*mut c_void],
    pub(super) effects: &'a [SegmentEffects],
    pub(super) traces: &'a [Option<Arc<Mutex<ListTrace>>>],
    pub(super) needs_cpu_completion: bool,
}

impl<'a> SubmissionChunk<'a> {
    pub(in crate::hle::d3d12x) fn lists(self) -> &'a [*mut c_void] {
        self.lists
    }

    pub(in crate::hle::d3d12x) fn needs_cpu_completion(self) -> bool {
        self.needs_cpu_completion
    }

    pub(in crate::hle::d3d12x) fn uses_shared_view_heap(self) -> bool {
        self.effects.iter().any(|effects| effects.uses_shared_view_heap)
    }

    pub(in crate::hle::d3d12x) fn native_generations(self) -> impl Clone + Iterator<Item = &'a super::super::pso_async::NativeGeneration> {
        self.effects.iter().flat_map(|effects| effects.native_generations.iter())
    }

    pub(in crate::hle::d3d12x) fn has_native_generations(self) -> bool {
        self.effects.iter().any(|effects| !effects.native_generations.is_empty())
    }

    pub(in crate::hle::d3d12x) fn depth_uav_retained(self) -> impl Clone + Iterator<Item = &'a ID3D12Resource> {
        self.effects.iter().flat_map(|effects| effects.depth_uav_retained.iter())
    }

    pub(in crate::hle::d3d12x) fn has_depth_uav_retained(self) -> bool {
        self.effects.iter().any(|effects| !effects.depth_uav_retained.is_empty())
    }

    pub(in crate::hle::d3d12x) unsafe fn submit_effects(self, queue: *mut c_void) -> Option<super::super::cpu_writes::Completion> {
        // The immutable submission plan is now the production path, so record execution here
        // after its caller has successfully submitted this exact chunk. The legacy
        // `signal_write64_fences` path below remains useful to tests but is not reached by the
        // title-facing submit path.
        for trace in self.traces.iter().flatten() {
            mark_trace(trace, ListEvent::Executed);
        }
        submit_segment_effects(queue, self.effects, self.needs_cpu_completion)
    }
}

/// Submit one exact title chunk, adding one shared retirement receipt when a recording
/// can read the shared view heap, owns native pipeline generation pins, or retains `depth_uav`
/// companion resources. The ordinary path stays on `SubmissionGate::submit_gated`; opt-in timing
/// may append a best-effort diagnostic marker.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn submit_title_chunk_gated<'a>(
    gate: &mut super::super::alloc_pool::SubmissionGate,
    queue: *mut c_void,
    lists: &[*mut c_void],
    protect_shared_view: bool,
    protect_native_generations: bool,
    native_generations: impl Iterator<Item = &'a super::super::pso_async::NativeGeneration>,
    protect_depth_uav: bool,
    depth_uav_retained: impl Iterator<Item = &'a ID3D12Resource>,
    prepare: impl FnOnce() -> super::super::alloc_pool::ResubmitWaitOutcome,
    execute: impl FnOnce(&[*mut c_void]),
) -> super::super::alloc_pool::ResubmitWaitOutcome {
    use super::super::alloc_pool::{ReceiptedSubmission, ResubmitWaitOutcome};
    #[cfg(test)]
    let execute = |lists: &[*mut c_void]| {
        let (ordered, inside) = (super::super::vram::ordered_for_test(queue as usize), super::super::real::in_sparse_submit_handoff());
        let marks: Vec<_> = WATCHED.lock().unwrap().iter().map(|&w| super::super::sparse::marks(w)).collect();
        RAN.lock().unwrap().extend(lists.iter().map(|&l| (queue as usize, l as usize, ordered, inside, marks.clone())));
        execute(lists)
    };
    if any_recording_poisoned(lists) {
        gate.mark_aborted();
        return ResubmitWaitOutcome::Removed;
    }
    let per_list_castable: Vec<Vec<super::super::vram::CastableListTransition>> =
        if super::super::vram::any_castable_alias()
            && !lists.is_empty()
            && lists.iter().any(|&l| LISTS.has_castable_ops(l as usize))
        {
            let v: Vec<Vec<_>> = lists
                .iter()
                .map(|&l| {
                    if LISTS.has_castable_ops(l as usize) {
                        LISTS
                            .with_if_present(l as usize, |s| s.castable_transitions.clone())
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            if v.iter().any(|x| !x.is_empty()) { v } else { Vec::new() }
        } else {
            Vec::new()
        };
    let castable_batch = std::cell::RefCell::new(super::super::vram::CastableSubmitBatch::empty());
    let track_gpu_completion = super::super::real::gpu_timing_on();
    if !protect_shared_view && !protect_native_generations && !protect_depth_uav {
        let outcome = gate.submit_gated(
            queue,
            lists,
            || {
                let outcome = prepare();
                if outcome != ResubmitWaitOutcome::Ready {
                    return outcome;
                }
                if !per_list_castable.is_empty() {
                    *castable_batch.borrow_mut() =
                        super::super::vram::prepare_castable_submit_batch(queue, lists, &per_list_castable);
                }
                ResubmitWaitOutcome::Ready
            },
            || {
                let batch = castable_batch.borrow();
                execute(batch.lists_to_execute(lists));
            },
        );
        if outcome == ResubmitWaitOutcome::Ready {
            castable_batch.into_inner().commit_and_retire(queue);
            if track_gpu_completion {
                match super::super::alloc_pool::try_timing_receipt(queue) {
                    Some(receipt) => super::super::real::note_gpu_completion_receipt(receipt, lists.len(), queue as usize),
                    None => super::super::real::note_gpu_completion_receipt_failure(),
                }
            }
        }
        return outcome;
    }
    let mut epoch = None;
    let submitted = gate.submit_receipted_gated(
        queue,
        lists,
        || {
            let outcome = prepare();
            if outcome != ResubmitWaitOutcome::Ready {
                return outcome;
            }
            if !per_list_castable.is_empty() {
                *castable_batch.borrow_mut() =
                    super::super::vram::prepare_castable_submit_batch(queue, lists, &per_list_castable);
            }
            // Reserve the shared-view epoch right before execution (only after `prepare` returns
            // `Ready`) so pending or aborted resubmits never hold an unattached `Reserved` entry.
            if protect_shared_view {
                epoch = Some(super::super::vram::reserve_shared_view_epoch());
            }
            ResubmitWaitOutcome::Ready
        },
        || {
            let batch = castable_batch.borrow();
            execute(batch.lists_to_execute(lists));
        },
    );
    if matches!(submitted, ReceiptedSubmission::Executed(_) | ReceiptedSubmission::ExecutedUntracked) {
        castable_batch.into_inner().commit_and_retire(queue);
    }
    if track_gpu_completion {
        match &submitted {
            ReceiptedSubmission::Executed(receipt) => {
                super::super::real::note_gpu_completion_receipt(receipt.clone(), lists.len(), queue as usize);
            }
            ReceiptedSubmission::ExecutedUntracked => {
                super::super::real::note_gpu_completion_receipt_failure();
            }
            ReceiptedSubmission::NotExecuted | ReceiptedSubmission::Pending => {}
        }
    }
    let pending = matches!(submitted, ReceiptedSubmission::Pending);
    if finish_title_submission(
        submitted,
        epoch,
        protect_shared_view,
        protect_native_generations,
        native_generations,
        protect_depth_uav,
        depth_uav_retained,
    ) {
        ResubmitWaitOutcome::Ready
    } else if pending {
        ResubmitWaitOutcome::Pending
    } else {
        ResubmitWaitOutcome::Removed
    }
}

/// Submit one exact title chunk whose caller has already confirmed resubmit readiness.
#[allow(clippy::too_many_arguments)]
pub(in crate::hle::d3d12x) unsafe fn submit_title_chunk<'a>(
    gate: &mut super::super::alloc_pool::SubmissionGate,
    queue: *mut c_void,
    lists: &[*mut c_void],
    protect_shared_view: bool,
    protect_native_generations: bool,
    native_generations: impl Iterator<Item = &'a super::super::pso_async::NativeGeneration>,
    protect_depth_uav: bool,
    depth_uav_retained: impl Iterator<Item = &'a ID3D12Resource>,
    prepare: impl FnOnce(),
    execute: impl FnOnce(&[*mut c_void]),
) -> bool {
    submit_title_chunk_gated(
        gate,
        queue,
        lists,
        protect_shared_view,
        protect_native_generations,
        native_generations,
        protect_depth_uav,
        depth_uav_retained,
        || {
            prepare();
            super::super::alloc_pool::ResubmitWaitOutcome::Ready
        },
        execute,
    ) == super::super::alloc_pool::ResubmitWaitOutcome::Ready
}

pub(super) fn finish_title_submission<'a>(
    submitted: super::super::alloc_pool::ReceiptedSubmission,
    epoch: Option<super::super::vram::SharedViewEpoch>,
    protect_shared_view: bool,
    protect_native_generations: bool,
    native_generations: impl Iterator<Item = &'a super::super::pso_async::NativeGeneration>,
    protect_depth_uav: bool,
    depth_uav_retained: impl Iterator<Item = &'a ID3D12Resource>,
) -> bool {
    match submitted {
        super::super::alloc_pool::ReceiptedSubmission::NotExecuted
        | super::super::alloc_pool::ReceiptedSubmission::Pending => {
            if let Some(epoch) = epoch {
                super::super::vram::cancel_shared_view_epoch(epoch);
            }
            false
        }
        super::super::alloc_pool::ReceiptedSubmission::Executed(receipt) => {
            if protect_shared_view {
                super::super::vram::attach_shared_view_epoch(
                    epoch.expect("executed shared-view submission without an epoch"),
                    receipt.clone(),
                );
            }
            if protect_native_generations {
                super::super::pso_async::retire_native_generations(receipt.clone(), native_generations);
            }
            if protect_depth_uav {
                super::super::depth_uav::retire_retained(receipt, depth_uav_retained);
            }
            true
        }
        super::super::alloc_pool::ReceiptedSubmission::ExecutedUntracked => {
            if protect_shared_view {
                super::super::vram::poison_shared_view_epoch(
                    epoch.expect("executed shared-view submission without an epoch"),
                );
            }
            if protect_native_generations {
                super::super::pso_async::poison_native_generations(native_generations);
            }
            if protect_depth_uav {
                super::super::depth_uav::poison_retained(depth_uav_retained);
            }
            true
        }
    }
}

fn queue_type_name(ty: D3D12_COMMAND_LIST_TYPE) -> &'static str {
    match ty {
        D3D12_COMMAND_LIST_TYPE_DIRECT => "direct",
        D3D12_COMMAND_LIST_TYPE_BUNDLE => "bundle",
        D3D12_COMMAND_LIST_TYPE_COMPUTE => "compute",
        D3D12_COMMAND_LIST_TYPE_COPY => "copy",
        _ => "other",
    }
}

static LOGGED_QUEUE_TYPES: Mutex<Option<HashMap<usize, D3D12_COMMAND_LIST_TYPE>>> = Mutex::new(None);

/// Known type name (`direct` / `compute` / `copy` / `bundle` / `unknown`) for a created title queue.
pub(in crate::hle::d3d12x) fn queue_type_str(queue: usize) -> &'static str {
    if queue == 0 {
        return "unknown";
    }
    if let Some(&ty) = LOGGED_QUEUE_TYPES.lock().unwrap().as_ref().and_then(|m| m.get(&queue)) {
        return queue_type_name(ty);
    }
    if let Some(ty) = LIVE_QUEUES.lock().unwrap().iter().find(|q| q.queue == queue).map(|q| q.ty) {
        return queue_type_name(ty);
    }
    "unknown"
}

/// Log the type (direct / compute / copy) of a title queue once at creation using its `q<n>` id.
pub(super) fn log_queue_created(queue: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    if queue == 0 {
        return;
    }
    let first = LOGGED_QUEUE_TYPES
        .lock()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(queue, ty)
        .is_none();
    if first {
        crate::xlog_info!(
            "D3D12.X: command queue q{} created (type {}, raw {queue:#x})",
            queue_id(queue),
            queue_type_name(ty)
        );
    }
}

/// Record a newly created title command queue so `KickoffX` can find a compatible queue.
pub fn on_queue_create(queue: usize, device: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    if queue == 0 {
        return;
    }
    log_queue_created(queue, ty);
    let mut g = LIVE_QUEUES.lock().unwrap();
    g.retain(|q| q.queue != queue);
    g.push(QueueInfo { queue, id: new_queue_id(queue), device, ty });
}

fn new_queue_id(raw: usize) -> super::super::title_textures::WriterQueueId {
    let generation = NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed).wrapping_add(1).max(1);
    super::super::title_textures::WriterQueueId { raw, generation }
}

pub(in crate::hle::d3d12x) fn queue_identity(raw: usize) -> Option<super::super::title_textures::WriterQueueId> {
    LIVE_QUEUES.lock().unwrap().iter().find(|q| q.queue == raw).map(|q| q.id)
}

/// Remove a released command queue so `KickoffX` never submits to a dead queue.
pub(in crate::hle::d3d12x) fn on_queue_release(queue: usize) {
    super::super::bind::forget_counted_direct_queue(queue);
    super::super::real::dispatch_chain::forget_counted_queue(queue);
    let mut scratch = COPY_SCRATCH.lock().unwrap();
    scratch.fences.remove(&queue);
    scratch.collect_released();
    drop(scratch);
    stop_queue_submissions(queue);
}

/// Stop non-owning internal users (notably `KickoffX`) from selecting a retiring queue.
pub(in crate::hle::d3d12x) fn stop_queue_submissions(queue: usize) {
    LIVE_QUEUES.lock().unwrap().retain(|q| q.queue != queue);
    every_list(|s| {
        if s.last_queue == Some(queue) {
            s.last_queue = None;
        }
    });
}

/// Remove every cached use of a retired raw queue address before it can be reused. This is later
/// than `on_queue_release`: the retirement marker has completed, so old sync edges are finished.
/// Cached COM fences are extracted and dropped after their locks are gone.
pub(in crate::hle::d3d12x) fn forget_queue(id: super::super::present::QueueId) {
    let queue = id.raw();
    let scratch_fences = {
        let mut scratch = COPY_SCRATCH.lock().unwrap();
        let mut gone = Vec::new();
        if let Some((fence, _)) = scratch.fences.remove(&queue) {
            gone.push(fence);
        }
        for allocation in scratch.active.values_mut() {
            if let Some((fence, _)) = allocation.marks.remove(&queue) {
                gone.push(fence);
            }
        }
        for allocation in &mut scratch.released {
            if let Some((fence, _)) = allocation.marks.remove(&queue) {
                gone.push(fence);
            }
        }
        gone
    };
    drop(scratch_fences);
    LIVE_QUEUES.lock().unwrap().retain(|info| info.queue != queue);
    every_list(|state| {
        if state.last_queue == Some(queue) {
            state.last_queue = None;
        }
    });
    let removed_waits = SYNC_GRAPH.lock().unwrap().as_mut().map_or(0, |graph| graph.forget_queue(queue));
    if removed_waits != 0 {
        ARMED_GPU_WAITS.fetch_sub(removed_waits, Ordering::AcqRel);
    }
    let internal_waits = INTERNAL_WAITS.lock().unwrap().as_mut().and_then(|waits| waits.remove(&queue));
    drop(internal_waits);
    if let Some(logged) = LOGGED_QUEUE_TYPES.lock().unwrap().as_mut() {
        logged.remove(&queue);
    }
    super::super::bind::forget_two_pass_queue_log(queue);
}

/// Associate executed lists with `queue` and keep `queue` at the head of `LIVE_QUEUES`.
pub(in crate::hle::d3d12x) unsafe fn note_queue_for_lists(queue: usize, lists: &[*mut c_void]) {
    if queue == 0 {
        return;
    }
    let seen_ty = {
        let mut g = LIVE_QUEUES.lock().unwrap();
        if let Some(pos) = g.iter().position(|q| q.queue == queue) {
            let info = g.remove(pos);
            let ty = info.ty;
            g.push(info);
            Some(ty)
        } else {
            let raw = queue as *mut c_void;
            if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&raw) {
                let ty = q.GetDesc().Type;
                let mut dev: Option<ID3D12Device> = None;
                let dev_raw = if q.GetDevice(&mut dev).is_ok() {
                    dev.as_ref().map_or(0, |d| d.as_raw() as usize)
                } else {
                    0
                };
                g.push(QueueInfo { queue, id: new_queue_id(queue), device: dev_raw, ty });
                Some(ty)
            } else {
                None
            }
        }
    };
    if let Some(ty) = seen_ty {
        super::super::bind::note_title_direct_queue_seen(queue, ty);
        super::super::real::dispatch_chain::note_title_queue_seen(queue, ty);
    }
    for &l in lists {
        if !l.is_null() {
            LISTS.with(l as usize, |s| s.last_queue = Some(queue));
        }
    }
}

pub(super) fn pick_queue(last_queue: Option<usize>, device: usize, ty: D3D12_COMMAND_LIST_TYPE) -> Option<usize> {
    let g = LIVE_QUEUES.lock().unwrap();
    if let Some(q) = last_queue {
        if g.iter().any(|info| info.queue == q) {
            return Some(q);
        }
    }
    g.iter().rev().find(|info| info.ty == ty && (device == 0 || info.device == 0 || info.device == device)).map(|info| info.queue)
}

/// After `lists` went to `queue`: their writes into memory the GPU does not see (`cpu_writes`).
pub(super) unsafe fn cpu_writes_after(queue: *mut c_void, lists: &[*mut c_void]) {
    let writes: Vec<super::super::cpu_writes::Write> = {
        let of = |&l: &*mut c_void| LISTS.with_if_present(l as usize, |s| s.cpu_writes.clone());
        lists.iter().filter_map(of).flatten().collect()
    };
    super::super::cpu_writes::after(queue, writes);
}

/// After a wait on the CPU inside a submit: what the title committed meanwhile (the thread that
/// writes the value may have) is mapped, and cleared, before the lists that go out now – the
/// submit's own `before_execute` came before the wait. The lists `done` went out already and need
/// nothing any more; those `left` do not run before what they name has memory, and what they write
/// in the sparse windows (`writes`) is marked for the pages shown there now. `guard`: the
/// submit's, whose handoff gates are left for the time that takes; then the queue is ordered
/// behind what was mapped or moved meanwhile, as at the submit's begin.
pub(in crate::hle::d3d12x) unsafe fn mapped_after_wait(queue: *mut c_void, done: &[*mut c_void], left: &[*mut c_void], writes: &[(usize, usize)], mut guard: Option<&mut super::super::real::GuardedTitleSubmission>) {
    use super::super::sparse::{self, PreparationOutcome};
    const TRIES: usize = 3;
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let again = || {
        super::super::real::stop_if_device_removed();
        std::thread::yield_now();
    };
    sparse::only_due_for(done, left);
    // (fails closed as the submit's own preparation does: `real::prepare_title_submission`)
    let (mut waited, mut tries) = (false, 0);
    loop {
        match sparse::before_execute_again(q, writes) {
            PreparationOutcome::Ready => break,
            PreparationOutcome::NoMemory => {
                let there = match guard.as_mut() {
                    Some(g) => g.outside_handoff(queue as usize, || sparse::wait_for_due()),
                    None => sparse::wait_for_due(),
                };
                if !there {
                    super::super::real::stop_if_device_removed();
                    stop_for_unresolved_wait(super::super::real::NO_TILE_MEMORY);
                }
                (waited, tries) = (true, 0);
            }
            PreparationOutcome::RetryRequired if waited && tries + 1 < TRIES => {
                tries += 1;
                again();
            }
            PreparationOutcome::RetryRequired => stop_for_unresolved_wait("sparse upload preparation after a wait inside a submit still failed after bounded retries"),
            PreparationOutcome::ExecutedUntracked => stop_for_unresolved_wait("a sparse upload after a wait inside a submit executed without a retirement signal"),
        }
    }
    // (compaction may have moved video memory while the gates were left)
    if waited && !(0..TRIES).any(|_| super::super::vram::before_execute(q) || { again(); false }) {
        stop_for_unresolved_wait("video memory moved during a wait inside a submit could not be ordered before its remaining lists");
    }
}

/// What reached the driver, in order: the queue, the list, and whether the queue was ordered
/// behind the video memory mapped by then and the submit was inside its handoff gates. And the
/// `sparse::marks` of the tiles that are `WATCHED`, as they were then.
#[cfg(test)]
pub(in crate::hle::d3d12x) static RAN: Mutex<Vec<(usize, usize, bool, bool, Vec<[bool; 3]>)>> = Mutex::new(Vec::new());
#[cfg(test)]
pub(in crate::hle::d3d12x) static WATCHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

pub(super) fn split_sparse_after_cpu_waits_only_for(env: Option<&str>) -> bool {
    env.is_some_and(|v| v.trim().eq_ignore_ascii_case("cpu"))
}

/// `UCL_SPLIT_SPARSE=cpu` (off unless set; `=all` or unset defaults off): after a split at waits
/// that all went to the GPU (or held already), the sparse windows are not brought up to date again
/// (`mapped_after_wait`): the lists before and after the split went out within the submit, as an
/// unsplit submit's do. Note that opt-in `=cpu` skips `mapped_after_wait` when a split wait is
/// GPU-to-GPU or already satisfied.
pub(super) fn split_sparse_after_cpu_waits_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| split_sparse_after_cpu_waits_only_for(std::env::var("UCL_SPLIT_SPARSE").ok().as_deref()))
}

/// Whether a split, whose waits were (`on_cpu`) or were not waited for on the CPU, brings the
/// sparse windows up to date again (`only_after_cpu`: `UCL_SPLIT_SPARSE=cpu`).
pub(super) fn sparse_again_after_split(on_cpu: bool, only_after_cpu: bool) -> bool {
    on_cpu || !only_after_cpu
}

/// Capture every mutable per-list effect once, before any part of this submission reaches the
/// driver. Resetting or re-recording a list after this point cannot change the returned plan.
pub(in crate::hle::d3d12x) fn submission_plan(lists: &[*mut c_void]) -> SubmissionPlan {
    SubmissionPlan::capture(lists)
}

/// Publish the effects of an already-submitted chunk in the same order as the legacy consumers.
unsafe fn submit_segment_effects(queue: *mut c_void, effects: &[SegmentEffects], needs_cpu_completion: bool) -> Option<super::super::cpu_writes::Completion> {
    let texture_writes: Vec<_> = effects.iter().flat_map(|e| e.texture_writes.iter().copied()).collect();
    let texture_transitions: Vec<_> = effects.iter().flat_map(|e| e.texture_transitions.iter().copied()).collect();
    super::super::title_textures::publish_submission_effects(queue_identity(queue as usize), &texture_writes, &texture_transitions);
    let write64_signals: Vec<(u64, u64)> = effects.iter().flat_map(|e| e.write64_signals.iter().copied()).collect();
    signal_write64_pairs(queue, &write64_signals);

    let sparse_writes: Vec<(usize, usize)> = effects.iter().flat_map(|e| e.sparse_writes.iter().copied()).collect();
    let sparse_imm: Vec<(usize, u64, u8)> = effects.iter().flat_map(|e| e.sparse_imm.iter().copied()).collect();
    if !sparse_writes.is_empty() || !sparse_imm.is_empty() || super::super::sparse::has_shader_copy_readbacks() {
        if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
            // (lock order: the queue's submit lease, then the copy back's submit lock; callers are
            // already inside the same lease hold as their ExecuteCommandLists)
            super::super::queue_submit::with(queue as usize, || super::super::sparse::readback_after_execute(q, &sparse_writes, &sparse_imm));
        }
    }

    let cpu_writes: Vec<super::super::cpu_writes::Write> = effects.iter().flat_map(|e| e.cpu_writes.iter().cloned()).collect();
    if needs_cpu_completion {
        super::super::cpu_writes::after_with_completion(queue, cpu_writes)
    } else {
        super::super::cpu_writes::after(queue, cpu_writes);
        None
    }
}

/// Execute a plan and retain completion receipts for its deferred CPU writes. `again` prepares what
/// is left of it once more after a wait inside it: the lists that went out, those that did not, and
/// what these write in the sparse windows.
pub(super) unsafe fn execute_submission_plan_with_completions(
    queue: *mut c_void,
    plan: &SubmissionPlan,
    external_waits: &[PendingWait],
    mut again: impl FnMut(&[*mut c_void], &[*mut c_void], &[(usize, usize)]),
    mut submit: impl FnMut(SubmissionChunk<'_>) -> (bool, Option<super::super::cpu_writes::Completion>),
) -> (Vec<super::super::cpu_writes::Completion>, bool) {
    let chunk = |start, end| SubmissionChunk {
        lists: &plan.lists[start..end],
        effects: &plan.effects[start..end],
        traces: if plan.traces.is_empty() { &[] } else { &plan.traces[start..end] },
        needs_cpu_completion: plan.chunk_needs_cpu_completion(start, end, external_waits),
    };
    if !plan.has_waits {
        let (submitted, completion) = submit(chunk(0, plan.lists.len()));
        return (completion.into_iter().collect(), submitted);
    }
    sync_trace(|| {
        let rows: Vec<String> = plan
            .lists
            .iter()
            .zip(&plan.effects)
            .map(|(l, e)| {
                let wrapper = super::super::title_list::wrapper_of(*l).map_or(0, |p| p as usize) & 0xFFFFF;
                let waits: Vec<String> = e.waits.iter().map(|p| format!("W{:x}>={:x}{}", p.va & 0xFFF, p.value, if p.is_satisfied() { "ok" } else { "" })).collect();
                let writes: Vec<String> = e.write64_signals.iter().map(|p| format!("S{:x}={:x}", p.0 & 0xFFF, p.1)).collect();
                format!("{:x}/{wrapper:x}[{} | {}]", *l as usize & 0xFFFFF, waits.join(" "), writes.join(" "))
            })
            .collect();
        format!("q{} EXECUTE {} lists: {}", queue_id(queue as usize), plan.lists.len(), rows.join(" "))
    });
    let mut completions = Vec::new();
    let mut start = 0usize;
    for (i, effects) in plan.effects.iter().enumerate() {
        if effects.waits.is_empty() {
            continue;
        }
        let after_cpu_write = plan.waits_after_cpu_write[i];
        if !after_cpu_write && effects.waits.iter().all(|w| w.is_satisfied()) {
            continue;
        }
        if i > start {
            sync_trace(|| format!("q{} submit lists {start}..{i}", queue_id(queue as usize)));
            let (submitted, completion) = submit(chunk(start, i));
            if !submitted {
                return (completions, false);
            }
            completions.extend(completion);
        }
        if after_cpu_write {
            for completion in completions.drain(..) {
                let _ = completion.wait();
            }
        }
        let t = Instant::now();
        let on_cpu = wait_all_on(queue, &effects.waits, &effects.write64_signals);
        let t_waited = Instant::now();
        if sparse_again_after_split(on_cpu, split_sparse_after_cpu_waits_only()) {
            again(&plan.lists[..i], &plan.lists[i..], &plan.window_writes_from(i));
        }
        super::super::submit_cost::split(t_waited - t, t_waited.elapsed());
        start = i;
    }
    if start < plan.lists.len() {
        sync_trace(|| format!("q{} submit lists {start}..{}", queue_id(queue as usize), plan.lists.len()));
        let (submitted, completion) = submit(chunk(start, plan.lists.len()));
        if !submitted {
            return (completions, false);
        }
        completions.extend(completion);
    }
    (completions, true)
}

pub(in crate::hle::d3d12x) unsafe fn execute_submission_plan_until_failure_on(
    queue: *mut c_void,
    plan: &SubmissionPlan,
    again: impl FnMut(&[*mut c_void], &[*mut c_void], &[(usize, usize)]),
    submit: impl FnMut(SubmissionChunk<'_>) -> (bool, Option<super::super::cpu_writes::Completion>),
) -> (Vec<super::super::cpu_writes::Completion>, bool) {
    execute_submission_plan_with_completions(queue, plan, &[], again, submit)
}

/// Execute a plan for an ordinary queue submission, retaining deferred CPU-write receipts.
pub(super) unsafe fn execute_submission_plan_with_completions_on(
    queue: *mut c_void,
    plan: &SubmissionPlan,
    mut submit: impl FnMut(SubmissionChunk<'_>) -> Option<super::super::cpu_writes::Completion>,
) -> Vec<super::super::cpu_writes::Completion> {
    execute_submission_plan_with_completions(queue, plan, &[], |done, left, writes| mapped_after_wait(queue, done, left, writes, None), |chunk| (true, submit(chunk))).0
}

/// Execute an immutable submission plan, splitting before an unsatisfied memory wait.
pub(super) unsafe fn execute_submission_plan_on(queue: *mut c_void, plan: &SubmissionPlan, mut submit: impl FnMut(SubmissionChunk<'_>)) {
    let _ = execute_submission_plan_with_completions(queue, plan, &[], |done, left, writes| mapped_after_wait(queue, done, left, writes, None), |chunk| {
        submit(chunk);
        (true, None)
    });
}

/// Submit `lists` through `submit`, splitting the batch before any list whose `Wait32/64BitValueX`
/// condition is not yet satisfied so earlier lists in the same batch can run on the GPU first.
/// When `queue` is non-null, monotonic 64-bit waits backed by a recorded `Write64BitValue*` are
/// bridged to GPU-side `queue.Wait` without blocking the submitter thread on the CPU.
pub(super) unsafe fn execute_with_waits_on(queue: *mut c_void, lists: &[*mut c_void], mut submit: impl FnMut(&[*mut c_void])) {
    let plan = submission_plan(lists);
    execute_submission_plan_on(queue, &plan, |chunk| submit(chunk.lists()));
}

#[cfg(test)]
pub(super) unsafe fn execute_with_waits(lists: &[*mut c_void], submit: impl FnMut(&[*mut c_void])) {
    execute_with_waits_on(std::ptr::null_mut(), lists, submit);
}

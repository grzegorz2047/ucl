//! Per-list state, write producer tracking, PSO generation pins, list lifecycle, and Reset.
use super::*;

// ---------------------------------------------------------------------------------------
// per-list state & live queue tracking (KickoffX, Wait32/64BitValueX, RSSetDepthBiasX,
// index buffer restoration, nested occlusion queries)
// ---------------------------------------------------------------------------------------

/// Canonical half-open UMA ranges written by one command-list recording.
///
/// Keys are starts and values are exclusive ends. Overlapping and adjacent ranges are merged,
/// so lookup examines at most the predecessor and successor around the requested address.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RecordedWrites {
    pub(super) ranges: BTreeMap<u64, u64>,
}

impl RecordedWrites {
    pub(super) fn insert(&mut self, va: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut start = va;
        let mut end = va.saturating_add(size);
        if end <= start {
            return;
        }

        if let Some((&previous_start, &previous_end)) = self.ranges.range(..=start).next_back() {
            if previous_end >= start {
                start = previous_start;
                end = end.max(previous_end);
                self.ranges.remove(&previous_start);
            }
        }
        loop {
            let next = self.ranges.range(start..).next().map(|(&s, &e)| (s, e));
            match next {
                Some((next_start, next_end)) if next_start <= end => {
                    end = end.max(next_end);
                    self.ranges.remove(&next_start);
                }
                _ => break,
            }
        }
        self.ranges.insert(start, end);
    }

    pub(super) fn overlaps(&self, va: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let end = va.saturating_add(size);
        if end <= va {
            return false;
        }
        if self.ranges.range(..=va).next_back().is_some_and(|(_, &range_end)| range_end > va) {
            return true;
        }
        self.ranges.range(va..).next().is_some_and(|(&range_start, _)| range_start < end)
    }

    pub(super) fn clear(&mut self) {
        self.ranges.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub(super) fn extend(&mut self, other: &Self) {
        for (&start, &end) in &other.ranges {
            self.insert(start, end - start);
        }
    }
}

/// When a recorded write becomes visible to later work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WriteProducer {
    InSegmentGpu,
    CpuAfterSegment,
}

/// Exact written ranges kept separately for each visibility class.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RecordedWriteProducers {
    pub(super) in_segment_gpu: RecordedWrites,
    pub(super) cpu_after_segment: RecordedWrites,
}

impl RecordedWriteProducers {
    pub(super) fn ranges(&self, producer: WriteProducer) -> &RecordedWrites {
        match producer {
            WriteProducer::InSegmentGpu => &self.in_segment_gpu,
            WriteProducer::CpuAfterSegment => &self.cpu_after_segment,
        }
    }

    pub(super) fn ranges_mut(&mut self, producer: WriteProducer) -> &mut RecordedWrites {
        match producer {
            WriteProducer::InSegmentGpu => &mut self.in_segment_gpu,
            WriteProducer::CpuAfterSegment => &mut self.cpu_after_segment,
        }
    }

    pub(super) fn insert(&mut self, producer: WriteProducer, va: u64, size: u64) {
        self.ranges_mut(producer).insert(va, size);
    }

    pub(super) fn overlaps(&self, producer: WriteProducer, va: u64, size: u64) -> bool {
        self.ranges(producer).overlaps(va, size)
    }

    pub(super) fn clear(&mut self) {
        self.in_segment_gpu.clear();
        self.cpu_after_segment.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.in_segment_gpu.is_empty() && self.cpu_after_segment.is_empty()
    }
}

#[derive(Default)]
pub(super) struct ListState {
    pub(super) allocator: usize,
    pub(super) list_type: Option<D3D12_COMMAND_LIST_TYPE>,
    pub(super) last_queue: Option<usize>,
    /// Title's currently bound PSO (before dynamic depth-bias override)
    pub(super) bound_pso: usize,
    /// An unavailable non-evictable SetPipelineState made this recording unsafe to submit.
    pub(super) poisoned: bool,
    /// Recipe-backed native generations referenced by this physical recording.
    pub(super) native_generations: Vec<super::super::pso_async::NativeGeneration>,
    /// Allocation identities parallel to `native_generations`, for constant-time deduplication.
    pub(super) native_generation_identities: HashSet<usize>,
    /// Last `NativeGeneration::identity()` pinned in this recording segment (synced to `ListEntry`
    /// so `record_native_generation` skips `LISTS` lock on consecutive matching calls).
    pub(super) last_recorded_gen: usize,
    /// Active `RSSetDepthBiasX` override (None = zero / disabled)
    pub(super) depth_bias: Option<DepthBias>,
    /// Last depth bias sent to `ID3D12GraphicsCommandList9::RSSetDepthBias` on this PC list
    /// since CreateCommandList / Reset / ClearState / KickoffX (resets to ZERO on each).
    pub(super) native_bias: DepthBias,
    /// Cached native `ID3D12GraphicsCommandList9::RSSetDepthBias` dispatch state for this list.
    pub(super) native_depth_bias_cache: NativeDepthBiasCache,
    /// Cached native `ID3D12GraphicsCommandList7::Barrier` dispatch state for this list.
    pub(super) native_barrier_cache: NativeBarrierCache,
    /// True when the PC list's bound PSO needs patching via the fallback cache before the next draw
    pub(super) pso_dirty: bool,
    /// True when a fallback depth-bias derived PSO is currently bound on the PC list
    pub(super) using_fallback_pso: bool,
    /// Bound index buffer (PC address), restored after `DrawIndexedX` and `KickoffX`
    pub(super) index_buffer: Option<D3D12_INDEX_BUFFER_VIEW>,
    /// Last `OMSetDepthBounds` values, restored after `KickoffX`
    pub(super) depth_bounds: Option<(f32, f32)>,
    pub(super) occlusion: Occlusion,
    /// Address ranges written by this list since last Reset/KickoffX, by visibility class.
    pub(super) written_ranges: RecordedWriteProducers,
    /// Writes produced by this physical segment only (not cumulative across a split).
    pub(super) segment_write_producers: RecordedWriteProducers,
    /// Sparse-window `(va, bytes)` ranges written by memory ops (`Write32/64`, `Fill*`,
    /// `CopyMemoryToMemoryX`, timestamps) to copy back to the CPU view after execution.
    pub(super) sparse_writes: Vec<(usize, usize)>,
    /// Coalesced page-aligned `(va, bytes)` console ranges read by explicit GPU consumers on this
    /// physical segment (`Copy*`, `IA*`, `DrawIndexedX`, `ExecuteIndirect`) so cooled write-watch
    /// blocks are rechecked at submit time before `ExecuteCommandLists`.
    pub(super) sparse_reads: Vec<(usize, usize)>,
    /// Writes into title textures produced by this physical segment.
    pub(super) texture_writes: Vec<super::super::title_textures::GpuWrite>,
    /// Ordered state transitions of tracked textures in this physical segment.
    pub(super) texture_transitions: Vec<super::super::title_textures::Transition>,
    /// Canonical resources touched by this command list (rechecked before submit, cleared on Reset).
    pub(super) target_uses: Vec<usize>,
    /// Raw resource pointers currently held in `late_release::LIST_NAMED` by this unsubmitted
    /// recording, with `late_release::list_use` bitmasks (sorted by raw pointer).
    /// Cleared right after native submission or on reset/release.
    pub(super) list_named: Vec<(usize, u8)>,
    /// When this recording first named a resource (used for Commit B's list-age telemetry).
    pub(super) list_named_since: Option<Instant>,
    /// Whether this recording has already been submitted once without an intervening `Reset`.
    pub(super) submitted_since_reset: bool,
    /// A translated draw/dispatch in this physical segment successfully bound the shared view heap.
    pub(super) uses_shared_view_heap: bool,
    /// Bottom-of-pipe immediates into a window the GPU has a copy of: (address, value, bytes).
    /// UCL knows what the GPU writes there, so the CPU's view gets the value from UCL once the
    /// submission is done on the GPU (`sparse::readback_after_execute`), without a copy back.
    pub(super) sparse_imm: Vec<(usize, u64, u8)>,
    /// Non-timestamp 64-bit `(va, value)` writes recorded by `Write64BitValue{Bottom,Top}OfPipeX`
    /// so `ExecuteCommandLists` / `KickoffX` can signal per-address GPU fences for cross-queue
    /// `Wait64BitValueX` without blocking the submitter thread on the CPU.
    pub(super) write64_signals: Vec<(u64, u64)>,
    /// Causal dump token for this exact recording; absent unless scheduled dumps enabled tracing.
    pub(super) write64_trace: Option<Arc<Mutex<ListTrace>>>,
    /// External memory waits recorded on this list
    pub(super) pending_waits: Vec<PendingWait>,
    /// bottom-of-pipe writes into memory the GPU does not see (`cpu_writes`)
    pub(super) cpu_writes: Vec<super::super::cpu_writes::Write>,
    /// Dedicated 256-byte buffer holding the current predicate value (created lazily in COMMON state).
    pub(super) pred_buf: Option<ID3D12Resource>,
    /// True while `pred_buf` is in `D3D12_RESOURCE_STATE_PREDICATION` on this open recording.
    pub(super) pred_in_state: bool,
    /// Active `SetPredicationBufferX` op, restored across `KickoffX`.
    pub(super) predication: Option<D3D12_PREDICATION_OP>,
    /// state a PC Reset clears (restored after KickoffX)
    pub(super) bindings: Bindings,
    /// what this segment records at the submit (`defer`)
    pub(super) deferred: Option<Deferred>,
    /// on a title list's first segment: the allocator its deferred segments record on (the title's may be recording another list by the submit)
    pub(super) own_alloc: Option<ID3D12CommandAllocator>,
    /// depth buffers whose depth plane and twin hold the same on this recording (`depth_uav::plan_barriers`)
    pub(super) depth_in_step: Vec<u64>,
    /// `depth_uav` twins and stencil staging buffers referenced by commands recorded on this list.
    pub(super) depth_uav_retained: Vec<ID3D12Resource>,
    /// Raw resource pointers parallel to `depth_uav_retained`, for constant-time deduplication.
    pub(super) depth_uav_retained_raws: HashSet<usize>,
    /// Per-list current resource state for single-subresource aliased castable primaries (`primary_raw -> state`).
    pub(super) castable_state: HashMap<usize, u32>,
    /// Per-list open split barriers (`BEGIN_ONLY` awaiting matching `END_ONLY`) for aliased castable primaries.
    pub(super) castable_pending_splits: HashMap<usize, super::super::vram::CastableSplitState>,
    /// Ordered first-before / final-after transitions of aliased castable primaries recorded on this
    /// list, reconciled at `ExecuteCommandLists` time if parallel lists ran out of order.
    pub(super) castable_transitions: Vec<super::super::vram::CastableListTransition>,
}

/// A `Dispatch` or a dispatching `ExecuteIndirect` put off to the submit, with its arguments.
pub(in crate::hle::d3d12x) enum Deferred {
    /// x, y, z and `DispatchX`'s flags (0 for `Dispatch`)
    Dispatch(u32, u32, u32, u32),
    /// Raw signature/resources rely on the existing D3D12 caller lifetime requirement through
    /// execution; this stage retains only the immutable classification snapshot.
    Indirect {
        sig: usize, max: u32, args: usize, args_off: u64, count_buf: usize, count_off: u64,
        signature: super::super::bind::IndirectSignatureInfo,
    },
}

/// Why a recording needs a physical command-list boundary.
pub(super) enum SegmentReason {
    WaitAfterWrite64,
    WaitAfterCpuWrite,
    DeferredDispatch(Deferred),
}

impl SegmentReason {
    pub(super) fn extra_segments(&self) -> usize {
        match self {
            Self::WaitAfterWrite64 | Self::WaitAfterCpuWrite => 1,
            Self::DeferredDispatch(_) => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WaitPlacement {
    OrderedInSegment,
    RecordHere,
    SplitAfterCpuWrite,
    SplitAfterWrite64,
}

impl ListState {
    /// Keep one owner of an exact native generation in this recording. Returns a redundant
    /// owner so callers holding `LISTS` can destroy it after releasing the registry lock.
    pub(super) fn pin_native_generation(
        &mut self,
        generation: super::super::pso_async::NativeGeneration,
    ) -> Option<super::super::pso_async::NativeGeneration> {
        let id = generation.identity();
        self.last_recorded_gen = id;
        if self.native_generations.last().is_some_and(|last| last.same(&generation)) {
            return Some(generation);
        }
        if !self.native_generation_identities.insert(id) {
            return Some(generation);
        }
        self.native_generations.push(generation);
        None
    }

    pub(super) fn take_native_generations(&mut self) -> Vec<super::super::pso_async::NativeGeneration> {
        self.native_generation_identities.clear();
        self.last_recorded_gen = 0;
        std::mem::take(&mut self.native_generations)
    }

    /// Keep one strong reference to a `depth_uav` twin or stencil staging buffer referenced on this
    /// recording. Returns a redundant owner so callers holding `LISTS` drop it unlocked.
    pub(super) fn retain_depth_uav(&mut self, resource: ID3D12Resource) -> Option<ID3D12Resource> {
        let raw = resource.as_raw() as usize;
        if self.depth_uav_retained.last().is_some_and(|last| last.as_raw() as usize == raw) {
            return Some(resource);
        }
        if !self.depth_uav_retained_raws.insert(raw) {
            return Some(resource);
        }
        self.depth_uav_retained.push(resource);
        None
    }

    pub(super) fn take_depth_uav_retained(&mut self) -> Vec<ID3D12Resource> {
        self.depth_uav_retained_raws.clear();
        std::mem::take(&mut self.depth_uav_retained)
    }

    pub(super) fn note_write(&mut self, producer: WriteProducer, va: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.written_ranges.insert(producer, va, size);
        self.segment_write_producers.insert(producer, va, size);
        if producer == WriteProducer::InSegmentGpu {
            super::super::sparse::note_gpu_write_range(va as usize, size as usize);
        }
        if producer == WriteProducer::InSegmentGpu && read_back(va) {
            if !self.has_sparse() {
                SPARSE_WRITE_LISTS.fetch_add(1, Ordering::AcqRel);
            }
            self.sparse_writes.push((va as usize, size as usize));
            super::super::sparse::will_write(va as usize, size as usize);
        }
    }

    pub(super) fn has_sparse(&self) -> bool {
        !self.sparse_writes.is_empty() || !self.sparse_imm.is_empty()
    }

    /// `note_write` for an immediate of `bytes` (4 or 8) into a window the GPU has a copy of
    pub(super) fn note_imm(&mut self, va: u64, value: u64, bytes: u8) {
        // (a GPU write of the segment: later waits in it are ordered after it, as `note_write`'s)
        let size = (bytes & 0x7f) as u64;
        self.written_ranges.insert(WriteProducer::InSegmentGpu, va, size);
        self.segment_write_producers.insert(WriteProducer::InSegmentGpu, va, size);
        super::super::sparse::note_gpu_write_range(va as usize, size as usize);
        if !self.has_sparse() {
            SPARSE_WRITE_LISTS.fetch_add(1, Ordering::AcqRel);
        }
        self.sparse_imm.push((va as usize, value, bytes));
        super::super::sparse::will_write(va as usize, (bytes & 0x7f) as usize);
    }

    pub(super) fn clear_sparse_writes(&mut self) -> (Vec<(usize, usize)>, Vec<(usize, u64, u8)>) {
        if !self.has_sparse() {
            return (Vec::new(), Vec::new());
        }
        SPARSE_WRITE_LISTS.fetch_sub(1, Ordering::AcqRel);
        (std::mem::take(&mut self.sparse_writes), std::mem::take(&mut self.sparse_imm))
    }

    #[inline]
    pub(super) fn record_sparse_read(&mut self, at: usize, len: usize) {
        if at != 0 && len != 0 && super::super::title_textures::hot_looks_enabled() {
            super::super::title_textures::coalesce_sparse_read_into(&mut self.sparse_reads, at, len);
        }
    }

    pub(super) fn clear_sparse_reads(&mut self) -> Vec<(usize, usize)> {
        std::mem::take(&mut self.sparse_reads)
    }

    pub(super) fn push_write64_signal(&mut self, va: u64, value: u64) {
        if self.write64_signals.is_empty() {
            WRITE64_SIGNAL_LISTS.fetch_add(1, Ordering::AcqRel);
        }
        self.write64_signals.push((va, value));
    }

    pub(super) fn clear_write64_signals(&mut self) -> Vec<(u64, u64)> {
        if self.write64_signals.is_empty() {
            return Vec::new();
        }
        WRITE64_SIGNAL_LISTS.fetch_sub(1, Ordering::AcqRel);
        std::mem::take(&mut self.write64_signals)
    }

    pub(super) fn has_prior_write(&self, va: u64, size: u64) -> bool {
        // GPU writes are already ordered before later commands in the same physical list.
        self.written_ranges.overlaps(WriteProducer::InSegmentGpu, va, size)
    }

    pub(super) fn wait_placement(&self, va: u64, size: u64) -> WaitPlacement {
        if self.written_ranges.overlaps(WriteProducer::CpuAfterSegment, va, size) {
            WaitPlacement::SplitAfterCpuWrite
        } else if self.has_prior_write(va, size) {
            WaitPlacement::OrderedInSegment
        } else if !self.write64_signals.is_empty() {
            WaitPlacement::SplitAfterWrite64
        } else {
            WaitPlacement::RecordHere
        }
    }

    pub(super) fn clear_waits(&mut self) {
        self.pending_waits.clear();
    }

    pub(super) fn push_wait(&mut self, w: PendingWait) {
        self.pending_waits.push(w);
    }
}

/// Record that a successfully bound translated draw/dispatch can address the shared view heap.
/// Callers gate this with `srv_tracking_enabled` and the heap-binding result.
pub(in crate::hle::d3d12x) fn note_shared_view_heap_use(list: *mut c_void) {
    if list.is_null() {
        return;
    }
    LISTS.with_if_present(list as usize, |state| {
        state.uses_shared_view_heap = true;
    });
}

#[cfg(test)]
pub(super) fn propagate_bundle_shared_view_use(states: &mut HashMap<usize, ListState>, parent: usize, bundle: usize) {
    if states.get(&bundle).is_some_and(|state| state.uses_shared_view_heap) {
        states.entry(parent).or_default().uses_shared_view_heap = true;
    }
}

pub(in crate::hle::d3d12x) fn record_native_generation(list: usize, generation: Option<super::super::pso_async::NativeGeneration>) {
    let Some(generation) = generation else { return };
    let gen_id = generation.identity();
    if gen_id != 0 {
        if let Some(entry) = LISTS.entry_if_present(list) {
            if entry.live.load(Ordering::Acquire) && entry.last_recorded_gen.load(Ordering::Acquire) == gen_id {
                drop(generation);
                return;
            }
        }
    }
    let redundant = LISTS.with(list, |state| state.pin_native_generation(generation));
    drop(redundant);
}

pub(super) fn retain_depth_uav_resource(list: usize, resource: ID3D12Resource) {
    let redundant = LISTS.with(list, |state| state.retain_depth_uav(resource));
    drop(redundant);
}

pub(in crate::hle::d3d12x) fn retain_depth_uav_resources(list: usize, resources: Vec<ID3D12Resource>) {
    if resources.is_empty() {
        return;
    }
    let redundant: Vec<ID3D12Resource> = LISTS.with(list, |state| {
        resources.into_iter().filter_map(|r| state.retain_depth_uav(r)).collect()
    });
    drop(redundant);
}

/// Opaque fixture for measuring the actual exact-generation recording path without a device.
#[cfg(feature = "pipeline-resolution-bench")]
#[doc(hidden)]
pub struct EmissionBookkeepingBench {
    generations: super::super::pso_async::NativeGenerationBenchSet,
    depth_lists: [usize; 4],
    worker_lists: Vec<usize>,
    _keys: Vec<Box<u8>>,
}

#[cfg(feature = "pipeline-resolution-bench")]
impl EmissionBookkeepingBench {
    pub fn new(workers: usize) -> Self {
        assert!(workers != 0);
        let generations = super::super::pso_async::NativeGenerationBenchSet::new(256);
        let keys = (0..4 + workers).map(|index| Box::new(index as u8)).collect::<Vec<_>>();
        let lists = keys.iter().map(|key| (&**key as *const u8) as usize).collect::<Vec<_>>();
        let depth_lists = [lists[0], lists[1], lists[2], lists[3]];
        let worker_lists = lists[4..].to_vec();
        assert!(lists.iter().all(|&list| !LISTS.contains(list)));
        for (slot, depth) in [1usize, 16, 64, 256].into_iter().enumerate() {
            for index in 0..depth {
                record_native_generation(depth_lists[slot], Some(generations.get(index)));
            }
        }
        for (worker, &list) in worker_lists.iter().enumerate() {
            record_native_generation(list, Some(generations.get(worker)));
        }
        Self { generations, depth_lists, worker_lists, _keys: keys }
    }

    /// Depth one hits the last-pin shortcut. Larger depths hit the identity index with an
    /// existing non-last generation.
    #[inline(never)]
    pub fn record_at_depth(&self, slot: usize) {
        record_native_generation(self.depth_lists[slot], Some(self.generations.get(0)));
    }

    #[inline(never)]
    pub fn record_worker(&self, worker: usize) {
        record_native_generation(self.worker_lists[worker], Some(self.generations.get(worker)));
    }

    #[inline(never)]
    pub fn record_workers_serial(&self, workers: usize, batch: usize) {
        for worker in 0..workers {
            for _ in 0..batch {
                self.record_worker(worker);
            }
        }
    }
}

#[cfg(feature = "pipeline-resolution-bench")]
impl Drop for EmissionBookkeepingBench {
    fn drop(&mut self) {
        let removed = self
            .depth_lists
            .iter()
            .chain(&self.worker_lists)
            .filter_map(|&list| LISTS.remove(list))
            .collect::<Vec<_>>();
        drop(removed);
    }
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn native_generation_count_for_test(list: usize) -> usize {
    LISTS.with_if_present(list, |state| state.native_generations.len()).unwrap_or(0)
}

#[cfg(test)]
pub(super) fn depth_uav_retained_count_for_test(list: usize) -> usize {
    LISTS.with_if_present(list, |state| state.depth_uav_retained.len()).unwrap_or(0)
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn bound_pipeline_for_test(list: usize) -> usize {
    LISTS.with_if_present(list, |state| state.bound_pso).unwrap_or(0)
}

pub(in crate::hle::d3d12x) fn poison_recording(list: usize) {
    LISTS.with(list, |s| s.poisoned = true);
    POISONED_EVER.store(true, Ordering::Release);
}

pub(in crate::hle::d3d12x) fn recording_poisoned(list: usize) -> bool {
    if !POISONED_EVER.load(Ordering::Acquire) {
        return false;
    }
    LISTS.with_if_present(list, |s| s.poisoned).unwrap_or(false)
}

pub(in crate::hle::d3d12x) fn any_recording_poisoned(lists: &[*mut c_void]) -> bool {
    if !POISONED_EVER.load(Ordering::Acquire) {
        return false;
    }
    lists.iter().any(|&list| LISTS.with_if_present(list as usize, |s| s.poisoned).unwrap_or(false))
}

pub(super) fn resolve_and_record_pipeline(list: usize, pso: usize) -> usize {
    let (resolved, generation) = super::super::pso_async::resolve_and_pin_if_enabled(pso);
    record_native_generation(list, generation);
    resolved
}

pub(super) fn resolve_and_record_pipeline_lazy(list: usize, pso: usize) -> usize {
    let (resolved, generation) = super::super::pso_async::resolve_and_pin_if_enabled_lazy(pso);
    record_native_generation(list, generation);
    resolved
}

pub(in crate::hle::d3d12x) fn resolve_and_record_pipeline_wait(list: usize, pso: usize) -> usize {
    let (resolved, generation) = super::super::pso_async::resolve_and_pin_if_enabled_wait(pso);
    record_native_generation(list, generation);
    resolved
}

/// Snapshot bundle descriptor, PSO-generation, and `depth_uav` companion use before the bundle may
/// be reset, and invalidate fixed-function state deduplication on `parent` because bundles may
/// update dynamic IA / OM / rasterizer state (topology, blend factor, stencil ref) that persists
/// after `ExecuteBundle`.
pub(in crate::hle::d3d12x) fn on_execute_bundle(parent: usize, bundle: usize) {
    super::super::bind::mark_rt_ds_dirty(parent as *mut c_void);
    super::super::bind::mark_uav_dirty(parent as *mut c_void);
    super::barriers_and_copies::mark_pending_direct_console_buf_write_overflow(parent as *mut c_void);
    super::super::sparse::note_bundle_uses(parent, bundle);
    super::super::bind::invalidate_pc_root_cache_both(parent as *mut c_void);
    real::note_native_pso_bind(parent as *mut c_void);
    let track_descriptors = super::super::vram::srv_tracking_enabled();
    let (pins, depth_retained, bundle_named, poisoned, bundle_shared_view) = LISTS
        .with_if_present(bundle, |s| {
            (
                s.native_generations.clone(),
                s.depth_uav_retained.clone(),
                s.list_named.clone(),
                s.poisoned,
                s.uses_shared_view_heap,
            )
        })
        .unwrap_or_default();
    let need_parent_insert = poisoned
        || (track_descriptors && bundle_shared_view)
        || !pins.is_empty()
        || !depth_retained.is_empty()
        || !bundle_named.is_empty();
    let (redundant_pins, redundant_depth) = if need_parent_insert {
        LISTS.with(parent, |parent_state| {
            parent_state.bindings.fixed_dedup_valid = 0;
            parent_state.depth_bias = None;
            parent_state.native_bias = DepthBias::ZERO;
            parent_state.bindings.depth_clip_enable = None;
            parent_state.bindings.draws_since_bias_set = 0;
            parent_state.bindings.cleared_bias_on_pso_switch = false;
            parent_state.bindings.native_bias_epoch = u64::MAX;
            if poisoned {
                parent_state.poisoned = true;
            }
            if track_descriptors && bundle_shared_view {
                parent_state.uses_shared_view_heap = true;
            }
            if !bundle_named.is_empty() {
                let mut added: Vec<(usize, u8)> = Vec::new();
                for (raw, uses) in bundle_named {
                    if raw != 0 {
                        match parent_state.list_named.binary_search_by_key(&raw, |&(r, _)| r) {
                            Ok(idx) => {
                                let cur = parent_state.list_named[idx].1;
                                if (cur | uses) != cur {
                                    parent_state.list_named[idx].1 = cur | uses;
                                    added.push((raw, uses));
                                }
                            }
                            Err(idx) => {
                                parent_state.list_named.insert(idx, (raw, uses));
                                added.push((raw, uses));
                            }
                        }
                    }
                }
                if !added.is_empty() {
                    let since = *parent_state.list_named_since.get_or_insert_with(Instant::now);
                    super::super::late_release::list_named_add_batch(parent, &added, since);
                }
            }
            let rp = pins
                .into_iter()
                .filter_map(|pin| parent_state.pin_native_generation(pin))
                .collect::<Vec<_>>();
            let rd = depth_retained
                .into_iter()
                .filter_map(|res| parent_state.retain_depth_uav(res))
                .collect::<Vec<_>>();
            (rp, rd)
        })
    } else {
        LISTS.with_if_present(parent, |parent_state| {
            parent_state.bindings.fixed_dedup_valid = 0;
            parent_state.depth_bias = None;
            parent_state.native_bias = DepthBias::ZERO;
            parent_state.bindings.depth_clip_enable = None;
            parent_state.bindings.draws_since_bias_set = 0;
            parent_state.bindings.cleared_bias_on_pso_switch = false;
            parent_state.bindings.native_bias_epoch = u64::MAX;
        });
        (Vec::new(), Vec::new())
    };
    drop(redundant_pins);
    drop(redundant_depth);
}

pub(in crate::hle::d3d12x) unsafe extern "system" fn execute_bundle(this: *mut c_void, bundle: *mut c_void) {
    on_execute_bundle(this as usize, bundle as usize);
    pc::<unsafe extern "system" fn(*mut c_void, *mut c_void)>(this, 27)(this, bundle);
}

/// Record immutable tracked-texture transitions on the physical segment that contains them.
pub(in crate::hle::d3d12x) fn note_texture_transitions(list: usize, transitions: &[(usize, u32, D3D12_RESOURCE_STATES)]) {
    let captured = super::super::title_textures::capture_transitions(transitions);
    if captured.is_empty() {
        return;
    }
    LISTS.with_if_present(list, |state| {
        state.texture_transitions.extend(captured);
    });
}

/// Discard transitions when a translated physical list is about to be recorded from the start.
pub(in crate::hle::d3d12x) fn clear_texture_transitions(list: usize) {
    LISTS.with_if_present(list, |state| {
        state.texture_transitions.clear();
    });
}

/// Discard tracked-texture writes when a translated physical list is about to be replayed from
/// the start (matching `clear_texture_transitions`).
fn requeue_discarded_owed_writes(writes: &mut Vec<super::super::title_textures::GpuWrite>) {
    if super::super::vram::any_owed_init() {
        for w in writes.iter() {
            if super::super::vram::has_owed_init(w.res) {
                super::super::title_textures::requeue_materialized(w.res);
            }
        }
    }
    writes.clear();
}

pub(in crate::hle::d3d12x) fn clear_texture_writes(list: usize) {
    LISTS.with_if_present(list, |state| {
        requeue_discarded_owed_writes(&mut state.texture_writes);
    });
}

#[derive(Clone, Copy)]
pub(super) struct QueueInfo {
    pub(super) queue: usize,
    pub(super) id: super::super::title_textures::WriterQueueId,
    pub(super) device: usize,
    pub(super) ty: D3D12_COMMAND_LIST_TYPE,
}

pub(super) const LIST_SHARDS: usize = 64;
pub(super) const LIST_CACHE_ENTRIES: usize = 4;

pub(super) struct ListEntry {
    pub(super) live: AtomicBool,
    /// Cached `list_type` (`-1` = None, otherwise `D3D12_COMMAND_LIST_TYPE(v)`) for lock-free reads.
    pub(super) list_type: std::sync::atomic::AtomicI32,
    /// True while `state` holds non-empty `castable_*` tracking so non-castable lists skip
    /// `LISTS` take/restore/close/submit locks.
    pub(super) has_castable_ops: AtomicBool,
    /// Last pinned `NativeGeneration::identity()` on this recording segment (0 = none/reset).
    pub(super) last_recorded_gen: AtomicUsize,
    pub(super) state: Mutex<ListState>,
}

impl Default for ListEntry {
    fn default() -> Self {
        Self::from_state(ListState::default())
    }
}

impl ListEntry {
    fn has_castable(state: &ListState) -> bool {
        !state.castable_state.is_empty()
            || !state.castable_pending_splits.is_empty()
            || !state.castable_transitions.is_empty()
    }

    fn from_state(state: ListState) -> Self {
        let ty = state.list_type.map_or(-1, |t| t.0);
        let castable = Self::has_castable(&state);
        let last_gen = state.last_recorded_gen;
        Self {
            live: AtomicBool::new(true),
            list_type: std::sync::atomic::AtomicI32::new(ty),
            has_castable_ops: AtomicBool::new(castable),
            last_recorded_gen: AtomicUsize::new(last_gen),
            state: Mutex::new(state),
        }
    }

    #[inline]
    fn sync_flags(&self, state: &ListState) {
        self.list_type.store(state.list_type.map_or(-1, |t| t.0), Ordering::Release);
        self.has_castable_ops.store(Self::has_castable(state), Ordering::Release);
        self.last_recorded_gen.store(state.last_recorded_gen, Ordering::Release);
    }
}

struct ListStateCache {
    entries: [Option<(usize, std::sync::Weak<ListEntry>)>; LIST_CACHE_ENTRIES],
    next: usize,
}

impl ListStateCache {
    fn get(&mut self, key: usize) -> Option<Arc<ListEntry>> {
        for slot in &mut self.entries {
            let Some((cached_key, cached)) = slot else { continue };
            if *cached_key != key {
                continue;
            }
            let entry = cached.upgrade();
            if entry.as_ref().is_some_and(|e| e.live.load(Ordering::Acquire)) {
                return entry;
            }
            *slot = None;
            return None;
        }
        None
    }

    fn insert(&mut self, key: usize, entry: &Arc<ListEntry>) {
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|(cached, _)| *cached == key))
        {
            *slot = Some((key, Arc::downgrade(entry)));
            return;
        }
        if let Some(slot) = self.entries.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((key, Arc::downgrade(entry)));
            return;
        }
        self.entries[self.next] = Some((key, Arc::downgrade(entry)));
        self.next = (self.next + 1) % LIST_CACHE_ENTRIES;
    }

    fn evict(&mut self, key: usize) {
        for slot in &mut self.entries {
            if slot.as_ref().is_some_and(|(cached, _)| *cached == key) {
                *slot = None;
            }
        }
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.entries = [const { None }; LIST_CACHE_ENTRIES];
        self.next = 0;
    }
}

thread_local! {
    static LIST_CACHE: std::cell::RefCell<ListStateCache> = const {
        std::cell::RefCell::new(ListStateCache {
            entries: [const { None }; LIST_CACHE_ENTRIES],
            next: 0,
        })
    };
}

#[inline]
pub(super) fn list_shard_index(key: usize) -> usize {
    let mut mixed = (key >> 4).wrapping_mul(0x9E37_79B1);
    mixed ^= mixed >> 16;
    mixed & (LIST_SHARDS - 1)
}

pub(super) struct ListStateRegistry {
    pub(super) shards: [Mutex<Option<HashMap<usize, Arc<ListEntry>>>>; LIST_SHARDS],
}

fn clear_detached_list_named(key: usize, old: &mut ListState) {
    let old_named = std::mem::take(&mut old.list_named);
    old.list_named_since = None;
    if !old_named.is_empty() {
        let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
        super::super::late_release::list_named_clear(key, &raws);
    }
}

impl ListStateRegistry {
    const fn new() -> Self {
        Self { shards: [const { Mutex::new(None) }; LIST_SHARDS] }
    }

    fn get_from_shard(&self, key: usize) -> Option<Arc<ListEntry>> {
        self.shards[list_shard_index(key)].lock().unwrap().as_ref()?.get(&key).cloned()
    }

    fn get_or_insert_in_shard(&self, key: usize) -> Arc<ListEntry> {
        self.shards[list_shard_index(key)]
            .lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .entry(key)
            .or_default()
            .clone()
    }

    fn entry_or_insert(&self, key: usize) -> Arc<ListEntry> {
        if let Some(entry) = LIST_CACHE.with(|cache| cache.borrow_mut().get(key)) {
            return entry;
        }
        let entry = self.get_or_insert_in_shard(key);
        LIST_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
        entry
    }

    pub(super) fn entry_if_present(&self, key: usize) -> Option<Arc<ListEntry>> {
        if let Some(entry) = LIST_CACHE.with(|cache| cache.borrow_mut().get(key)) {
            return Some(entry);
        }
        let entry = self.get_from_shard(key)?;
        LIST_CACHE.with(|cache| cache.borrow_mut().insert(key, &entry));
        Some(entry)
    }

    pub(super) fn with<R>(&self, key: usize, f: impl FnOnce(&mut ListState) -> R) -> R {
        loop {
            let entry = self.entry_or_insert(key);
            let mut state = entry.state.lock().unwrap();
            if !entry.live.load(Ordering::Acquire) {
                drop(state);
                LIST_CACHE.with(|cache| cache.borrow_mut().evict(key));
                continue;
            }
            let out = f(&mut state);
            entry.sync_flags(&state);
            return out;
        }
    }

    pub(super) fn with_if_present<R>(&self, key: usize, f: impl FnOnce(&mut ListState) -> R) -> Option<R> {
        loop {
            let entry = self.entry_if_present(key)?;
            let mut state = entry.state.lock().unwrap();
            if !entry.live.load(Ordering::Acquire) {
                drop(state);
                LIST_CACHE.with(|cache| cache.borrow_mut().evict(key));
                continue;
            }
            let out = f(&mut state);
            entry.sync_flags(&state);
            return Some(out);
        }
    }

    pub(super) fn tracked_type(&self, key: usize) -> Option<D3D12_COMMAND_LIST_TYPE> {
        let entry = self.entry_if_present(key)?;
        let ty = entry.list_type.load(Ordering::Acquire);
        (ty >= 0).then_some(D3D12_COMMAND_LIST_TYPE(ty))
    }

    #[inline]
    pub(super) fn has_castable_ops(&self, key: usize) -> bool {
        self.entry_if_present(key)
            .is_some_and(|entry| entry.has_castable_ops.load(Ordering::Acquire))
    }

    pub(super) fn contains(&self, key: usize) -> bool {
        if LIST_CACHE.with(|cache| cache.borrow_mut().get(key)).is_some() {
            return true;
        }
        self.shards[list_shard_index(key)]
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|m| m.contains_key(&key))
    }

    pub(super) fn replace(&self, key: usize, state: ListState) -> Option<ListState> {
        let new_entry = Arc::new(ListEntry::from_state(state));
        let old = {
            let mut shard = self.shards[list_shard_index(key)].lock().unwrap();
            let replaced = shard.get_or_insert_with(HashMap::new).insert(key, Arc::clone(&new_entry));
            if let Some(ref old_entry) = replaced {
                old_entry.live.store(false, Ordering::Release);
            }
            replaced
        };
        LIST_CACHE.with(|cache| cache.borrow_mut().insert(key, &new_entry));
        old.map(|entry| {
            let mut state = {
                let mut g = entry.state.lock().unwrap();
                std::mem::take(&mut *g)
            };
            clear_detached_list_named(key, &mut state);
            state
        })
    }

    pub(super) fn remove(&self, key: usize) -> Option<ListState> {
        let mut state = self.remove_raw(key)?;
        clear_detached_list_named(key, &mut state);
        Some(state)
    }

    /// Remove `key` WITHOUT clearing `late_release::LIST_NAMED` — used exclusively by
    /// `move_list_state(from, to)` which re-keys those entries directly to `to`.
    pub(super) fn remove_raw(&self, key: usize) -> Option<ListState> {
        let removed = {
            let mut shard = self.shards[list_shard_index(key)].lock().unwrap();
            let removed = shard.as_mut().and_then(|m| m.remove(&key));
            if let Some(ref old_entry) = removed {
                old_entry.live.store(false, Ordering::Release);
            }
            removed
        };
        LIST_CACHE.with(|cache| cache.borrow_mut().evict(key));
        removed.map(|entry| {
            let mut g = entry.state.lock().unwrap();
            std::mem::take(&mut *g)
        })
    }

    pub(super) fn try_reserve(&self, key: usize, additional: usize) -> bool {
        let mut shard = self.shards[list_shard_index(key)].lock().unwrap();
        shard.get_or_insert_with(HashMap::new).try_reserve(additional).is_ok()
    }

    pub(super) fn every(&self, mut f: impl FnMut(&mut ListState)) {
        for shard in &self.shards {
            let entries: Vec<Arc<ListEntry>> = {
                let g = shard.lock().unwrap();
                match g.as_ref() {
                    Some(m) if !m.is_empty() => m.values().cloned().collect(),
                    _ => continue,
                }
            };
            for entry in entries {
                let mut state = entry.state.lock().unwrap();
                if entry.live.load(Ordering::Acquire) {
                    f(&mut state);
                    entry.sync_flags(&state);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn all_locks_available(&self) -> bool {
        for shard in &self.shards {
            let Ok(g) = shard.try_lock() else { return false };
            if let Some(m) = g.as_ref() {
                for entry in m.values() {
                    let Ok(s) = entry.state.try_lock() else { return false };
                    drop(s);
                }
            }
            drop(g);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn lock_all_shards(
        &self,
    ) -> Vec<std::sync::MutexGuard<'_, Option<HashMap<usize, Arc<ListEntry>>>>> {
        self.shards.iter().map(|s| s.lock().unwrap()).collect()
    }

    #[cfg(test)]
    pub(super) fn clear_tls_cache_for_test(&self) {
        LIST_CACHE.with(|cache| cache.borrow_mut().clear());
    }
}

pub(super) static LISTS: ListStateRegistry = ListStateRegistry::new();

static POISONED_EVER: AtomicBool = AtomicBool::new(false);

/// `f` with what is kept of every list.
pub(super) fn every_list(f: impl FnMut(&mut ListState)) {
    LISTS.every(f);
}

pub(super) static LIVE_QUEUES: Mutex<Vec<QueueInfo>> = Mutex::new(Vec::new());

pub(super) static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(0);

/// Number of lists with recorded sparse-window memory writes (fast-path guard for post-execute readback).
pub(super) static SPARSE_WRITE_LISTS: AtomicUsize = AtomicUsize::new(0);

/// Number of lists with recorded non-timestamp `Write64BitValue*` signals (fast-path guard).
pub(super) static WRITE64_SIGNAL_LISTS: AtomicUsize = AtomicUsize::new(0);

/// Set once any list uses `RSSetDepthBiasX` (fast-path guard for Draw* hooks).
pub(super) static DEPTH_BIAS_USED: AtomicBool = AtomicBool::new(false);

/// Set once any list uses `SetPredicationBufferX` (fast-path guard for Close/Reset hooks).
pub(super) static PREDICATION_USED: AtomicBool = AtomicBool::new(false);

/// Record a newly created command list's allocator, initial pipeline, and type.
///
/// # Safety
/// `list` must be null or a valid `ID3D12GraphicsCommandList` COM pointer.
pub unsafe fn on_create(list: *mut c_void, alloc: usize, pso: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    on_create_with_backing(list, alloc, alloc, pso, ty)
}

/// Register the exact PC list owned by a console-shaped list. Its adopted Reset and final Release
/// use the normal hooks below, so this state has the same recording and object lifetime as `list`.
pub(in crate::hle::d3d12x) unsafe fn on_console_list_create(list: *mut c_void, alloc: usize, pso: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    on_create(list, alloc, pso, ty)
}

/// Record a newly created command list's logical title allocator and native recording backing.
///
/// # Safety
/// `list` must be null or a valid `ID3D12GraphicsCommandList` COM pointer.
pub(in crate::hle::d3d12x) unsafe fn on_create_with_backing(list: *mut c_void, alloc: usize, backing: usize, pso: usize, ty: D3D12_COMMAND_LIST_TYPE) {
    if list.is_null() {
        return;
    }
    crate::hle::thread_priority::boost_title_record_thread();
    let key = list as usize;
    // (of a list that was here before and whose release was not seen: the GPU may still use it)
    release_copy_scratch(key);
    super::super::real::dispatch_chain::list_reset(key);
    super::super::bind::reset_uav_dirty(list);
    super::super::alloc_pool::created_on(key, backing, ty.0);
    let cur_epoch = real::native_pso_bind_epoch(list);
    let old = LISTS.replace(
        key,
        ListState {
            allocator: alloc,
            list_type: Some(ty),
            bound_pso: pso,
            bindings: Bindings { native_bias_epoch: cur_epoch, ..Default::default() },
            ..Default::default()
        },
    );
    if let Some(ref old) = old {
        if old.has_sparse() {
            SPARSE_WRITE_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
        if !old.write64_signals.is_empty() {
            WRITE64_SIGNAL_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
    }
    drop(old);
    super::super::lut3d::list_reset(key);
    // Dynamic-depth-bias PSOs ignore baked RasterizerState depth bias; seed the list with the
    // initial PSO's static bias if non-zero (CreateCommandList resets RSSetDepthBias to 0).
    if ty != D3D12_COMMAND_LIST_TYPE_BUNDLE && pso != 0 {
        if let Some((true, static_bias)) = device_x::base_depth_bias_info(pso) {
            if !static_bias.is_zero() && try_native_depth_bias(list, static_bias) {
                LISTS.with_if_present(key, |s| {
                    s.native_bias = static_bias;
                });
            }
        }
    }
}

/// Clean up all tracked state when a command list is released for good.
pub(in crate::hle::d3d12x) fn on_release(list: usize) {
    trace_list(list, ListEvent::Released);
    super::super::sparse::forget_buffer_uses(list);
    clear_pending_direct_console_buf_write(list as *mut c_void);
    super::super::alloc_pool::forget_list(list);
    release_copy_scratch(list);
    super::super::real::dispatch_chain::list_reset(list);
    super::super::lut3d::list_reset(list);
    let old = LISTS.remove(list);
    if let Some(old) = old {
        if old.has_sparse() {
            SPARSE_WRITE_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
        if !old.write64_signals.is_empty() {
            WRITE64_SIGNAL_LISTS.fetch_sub(1, Ordering::AcqRel);
        }
        // (the title may release a list the GPU still runs: its allocator must outlive that)
        if let Some(a) = old.own_alloc {
            // (the segments that recorded on it go with the list: they hold its PC allocators no
            // more, which are released with it once the GPU is done with them)
            super::super::alloc_pool::unpin_users(a.as_raw() as usize);
            if unsafe { super::super::alloc_pool::allocator_in_flight(a.as_raw() as usize) } {
                std::mem::forget(a);
            }
        }
    }
}

/// Clear per-recording sync/write tracking on a split segment moved into `title_list`'s spare pool.
pub(in crate::hle::d3d12x) fn clear_segment_state(list: usize) {
    trace_list(list, ListEvent::Reset);
    super::super::sparse::forget_buffer_uses(list);
    clear_pending_direct_console_buf_write(list as *mut c_void);
    super::super::real::dispatch_chain::list_reset(list);
    super::super::lut3d::list_reset(list);
    super::super::bind::invalidate_caches_if_present(list as *mut c_void);
    let cur_epoch = real::native_pso_bind_epoch(list as *mut c_void);
    let Some((old_generations, old_depth_retained, old_castable, old_named)) = LISTS.with_if_present(list, |s| {
        s.bound_pso = 0;
        s.depth_bias = None;
        s.native_bias = DepthBias::ZERO;
        s.pso_dirty = false;
        s.using_fallback_pso = false;
        s.occlusion = Occlusion::default();
        s.written_ranges.clear();
        s.segment_write_producers.clear();
        s.clear_sparse_writes();
        s.clear_sparse_reads();
        super::super::unbound_write_check::forget_list(list);
        s.clear_write64_signals();
        s.clear_waits();
        requeue_discarded_owed_writes(&mut s.texture_writes);
        s.texture_transitions.clear();
        s.target_uses.clear();
        let old_named = std::mem::take(&mut s.list_named);
        s.list_named_since = None;
        s.submitted_since_reset = false;
        s.uses_shared_view_heap = false;
        s.cpu_writes.clear();
        s.depth_bounds = None;
        s.predication = None;
        s.pred_in_state = false;
        s.bindings = Bindings::default();
        s.bindings.native_bias_epoch = cur_epoch;
        s.deferred = None;
        s.depth_in_step.clear();
        s.castable_state.clear();
        s.castable_pending_splits.clear();
        let old_castable = std::mem::take(&mut s.castable_transitions);
        (s.take_native_generations(), s.take_depth_uav_retained(), old_castable, old_named)
    }) else {
        return;
    };
    if !old_named.is_empty() {
        let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
        super::super::late_release::list_named_clear(list, &raws);
    }
    drop(old_generations);
    drop(old_depth_retained);
    drop(old_castable);
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn has_list_state(list: usize) -> bool {
    LISTS.contains(list)
}

/// Forget a released command allocator so `KickoffX` will not reset a list with a dead allocator.
pub(in crate::hle::d3d12x) fn on_allocator_release(alloc: usize) {
    every_list(|s| {
        if s.allocator == alloc {
            s.allocator = 0;
        }
    });
}

pub(super) fn note_write(list: usize, producer: WriteProducer, va: u64, size: u64) {
    LISTS.with(list, |s| s.note_write(producer, va, size));
}

pub(in crate::hle::d3d12x) fn note_texture_write(list: usize, res: usize, subresource: u32) {
    note_texture_write_with_whole(list, res, subresource, false);
}

pub(in crate::hle::d3d12x) fn note_texture_write_with_whole(
    list: usize,
    res: usize,
    subresource: u32,
    overwrites_whole: bool,
) {
    let Some(write) = super::super::title_textures::capture_gpu_write_with_whole(res, subresource, overwrites_whole) else { return };
    LISTS.with(list, |s| s.texture_writes.push(write));
}

/// A PC copy into `[offset, offset + n)` of console buffer `dst` whose memory the GPU only has
/// a copy of in a committed window (`Uma::shadowed`: readback buffers live there, and titles
/// read them through a pointer they keep mapped, without another Map), or placed in a GPU view
/// (what the GPU writes there is its tiles', and the title reads it at the CPU view): the bytes
/// come back to the CPU's view after the submit, like the lists' own memory writes.
pub(super) fn note_copy_into(list: usize, dst: usize, offset: u64, n: u64) {
    if crate::hle::kernelx::window_use::on() {
        if let Some((p, bytes)) = real::console_buffer(dst) {
            let offset = offset.min(bytes as u64);
            crate::hle::kernelx::window_use::written(p + offset as usize, n.min(bytes as u64 - offset) as usize);
        }
    }
    let Some(u) = crate::gpu::uma::get().filter(|u| u.shadowed() || super::super::bind::view_span().1 != 0) else { return };
    let Some((p, bytes)) = real::console_buffer(dst).filter(|&(p, _)| (u.shadowed() && u.is_committed(p)) || u.is_view(p)) else { return };
    let offset = offset.min(bytes as u64);
    let (at, n) = (p as u64 + offset, n.min(bytes as u64 - offset));
    // (a buffer placed in a GPU view is over its tiles already: this counts the path)
    super::super::bind::want_view(super::super::gpu_view_demand::Path::CopyInto, at, n);
    note_write(list, WriteProducer::InSegmentGpu, at, n);
}

/// command list #10 Reset(allocator, initial pipeline) as console code calls it on a PC list.
/// When `this` is the PC list a title's list (`title_list`) records on, the call came through
/// that list's thunk to its PC list – the newer console layout's Reset (#139, allocator, NULL,
/// 0) does, as it is not the title list's own #10 – and it is that list's Reset (`title_list::
/// reset`: the primary PC list again, or a stand-in while the primary's last submit runs). Else
/// `reset_pc`.
///
/// Record a console memory range read by an explicit GPU consumer on `list` so cooled
/// `UCL_WATCH_HOT=1` blocks overlapping it are rechecked via `GetWriteWatch` at submit time.
pub(in crate::hle::d3d12x) fn record_sparse_read(list: *mut c_void, at: usize, len: usize) {
    if at == 0 || len == 0 || !super::super::title_textures::hot_looks_enabled() {
        return;
    }
    LISTS.with_if_present(list as usize, |s| s.record_sparse_read(at, len));
}

/// # Safety
/// `this` must be a valid adopted `ID3D12GraphicsCommandList` pointer.
pub unsafe extern "system" fn reset_x(this: *mut c_void, alloc: usize, pso: usize) -> i32 {
    if let Some(w) = super::super::title_list::wrapper_of(this) {
        let hr = super::super::title_list::reset(w, alloc, pso);
        if hr >= 0 {
            super::super::sparse::forget_buffer_uses(this as usize);
        }
        return hr;
    }
    let hr = reset_pc(this, alloc, pso);
    if hr >= 0 {
        super::super::capture::list_begin(this as usize, pso);
    }
    hr
}

/// Record that unsubmitted command list `list` names `raw` with use-reason bitmask `uses`
/// (`late_release::list_use::*`).
pub(in crate::hle::d3d12x) fn note_list_named_use(list: usize, raw: usize, uses: u8) {
    if list == 0 || raw == 0 {
        return;
    }
    LISTS.with_if_present(list, |s| {
        let changed = match s.list_named.binary_search_by_key(&raw, |&(r, _)| r) {
            Ok(idx) => {
                let cur = s.list_named[idx].1;
                if (cur | uses) != cur {
                    s.list_named[idx].1 = cur | uses;
                    true
                } else {
                    false
                }
            }
            Err(idx) => {
                s.list_named.insert(idx, (raw, uses));
                true
            }
        };
        if changed {
            let since = *s.list_named_since.get_or_insert_with(Instant::now);
            super::super::late_release::list_named_add(list, raw, since, uses);
        }
    });
}

/// Record multiple raw resource pointers named by `list` with `uses` under one lock pair.
pub(in crate::hle::d3d12x) fn note_list_named_many_use(list: usize, raws: &[usize], uses: u8) {
    if list == 0 || raws.is_empty() {
        return;
    }
    LISTS.with_if_present(list, |s| {
        let mut added = [(0usize, 0u8); 16];
        let mut n = 0usize;
        let mut overflow = Vec::new();
        for &raw in raws {
            if raw == 0 {
                continue;
            }
            let changed = match s.list_named.binary_search_by_key(&raw, |&(r, _)| r) {
                Ok(idx) => {
                    let cur = s.list_named[idx].1;
                    if (cur | uses) != cur {
                        s.list_named[idx].1 = cur | uses;
                        true
                    } else {
                        false
                    }
                }
                Err(idx) => {
                    s.list_named.insert(idx, (raw, uses));
                    true
                }
            };
            if changed {
                if n < added.len() {
                    added[n] = (raw, uses);
                    n += 1;
                } else {
                    overflow.push((raw, uses));
                }
            }
        }
        if n > 0 {
            let since = *s.list_named_since.get_or_insert_with(Instant::now);
            if overflow.is_empty() {
                super::super::late_release::list_named_add_batch(list, &added[..n], since);
            } else {
                overflow.extend_from_slice(&added[..n]);
                super::super::late_release::list_named_add_batch(list, &overflow, since);
            }
        }
    });
}

/// Clear all resources held in `late_release::LIST_NAMED` by `list`.
pub(in crate::hle::d3d12x) fn clear_list_named_resources(list: usize) {
    if list == 0 {
        return;
    }
    let Some(old_named) = LISTS.with_if_present(list, |s| {
        s.list_named_since = None;
        std::mem::take(&mut s.list_named)
    }) else {
        return;
    };
    if !old_named.is_empty() {
        let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
        super::super::late_release::list_named_clear(list, &raws);
    }
}

/// Called strictly AFTER native `ExecuteCommandLists` returns (or enqueues FIFO into `deferred_queue`).
/// Clears active list-use holds and counts any list submitted again without an intervening `Reset`.
pub(in crate::hle::d3d12x) fn on_lists_submitted(lists: &[*mut c_void]) {
    for &list in lists {
        let key = list as usize;
        if key == 0 {
            continue;
        }
        let Some((old_named, resub, list_ty, target_uses_len, has_rt)) = LISTS.with_if_present(key, |s| {
            let resub = s.submitted_since_reset;
            let list_ty = s.list_type.map_or(-1, |t| t.0);
            let target_uses_len = s.target_uses.len();
            let has_rt = s.bindings.render_targets.is_some();
            s.submitted_since_reset = true;
            s.list_named_since = None;
            (std::mem::take(&mut s.list_named), resub, list_ty, target_uses_len, has_rt)
        }) else {
            continue;
        };
        if resub {
            super::super::late_release::note_list_resubmit_without_reset();
            static RESUB_LOG: AtomicU64 = AtomicU64::new(0);
            let n = RESUB_LOG.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 {
                crate::xlog_info!(
                    "D3D12.X: late-release resubmit-without-reset (#{n}/8): type={list_ty}, named={}, target_uses={target_uses_len}, has_rt={has_rt}",
                    old_named.len(),
                );
            }
        }
        if !old_named.is_empty() {
            super::super::late_release::note_list_named_at_submit();
            let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
            super::super::late_release::list_named_clear(key, &raws);
        }
    }
}

/// Record one canonical resource touched by `list` (kept sorted & deduped; cleared on list Reset).
pub(in crate::hle::d3d12x) fn record_target_use(list: usize, res: usize) {
    record_target_use_with_kind(list, res, 0);
}

/// Record one canonical resource touched by `list` with optional `late_release::list_use` bits.
pub(in crate::hle::d3d12x) fn record_target_use_with_kind(list: usize, res: usize, uses: u8) {
    if list == 0 || res == 0 {
        return;
    }
    LISTS.with_if_present(list, |s| {
        if let Err(idx) = s.target_uses.binary_search(&res) {
            s.target_uses.insert(idx, res);
        }
        let changed = match s.list_named.binary_search_by_key(&res, |&(r, _)| r) {
            Ok(idx) => {
                let cur = s.list_named[idx].1;
                if (cur | uses) != cur {
                    s.list_named[idx].1 = cur | uses;
                    true
                } else {
                    false
                }
            }
            Err(idx) => {
                s.list_named.insert(idx, (res, uses));
                true
            }
        };
        if changed {
            let since = *s.list_named_since.get_or_insert_with(Instant::now);
            super::super::late_release::list_named_add(list, res, since, uses);
        }
    });
}

/// Record multiple canonical resources touched by `list` under one lock acquisition (sorted & deduped).
pub(in crate::hle::d3d12x) fn record_target_uses(list: usize, resources: &[usize]) {
    record_target_uses_with_kind(list, resources, 0);
}

/// Record multiple canonical resources touched by `list` with optional `late_release::list_use` bits.
pub(in crate::hle::d3d12x) fn record_target_uses_with_kind(list: usize, resources: &[usize], uses: u8) {
    if list == 0 || resources.is_empty() {
        return;
    }
    LISTS.with_if_present(list, |s| {
        let mut added = Vec::new();
        for &res in resources {
            if res != 0 {
                if let Err(idx) = s.target_uses.binary_search(&res) {
                    s.target_uses.insert(idx, res);
                }
                let changed = match s.list_named.binary_search_by_key(&res, |&(r, _)| r) {
                    Ok(idx) => {
                        let cur = s.list_named[idx].1;
                        if (cur | uses) != cur {
                            s.list_named[idx].1 = cur | uses;
                            true
                        } else {
                            false
                        }
                    }
                    Err(idx) => {
                        s.list_named.insert(idx, (res, uses));
                        true
                    }
                };
                if changed {
                    added.push((res, uses));
                }
            }
        }
        if !added.is_empty() {
            let since = *s.list_named_since.get_or_insert_with(Instant::now);
            super::super::late_release::list_named_add_batch(list, &added, since);
        }
    });
}

/// Append `list`'s recorded target keys into `out` without clearing them (lists may re-execute).
pub(in crate::hle::d3d12x) fn collect_target_uses_into(list: usize, out: &mut Vec<usize>) {
    if list == 0 {
        return;
    }
    LISTS.with_if_present(list, |s| {
        if !s.target_uses.is_empty() {
            out.extend_from_slice(&s.target_uses);
        }
    });
}

#[cfg(test)]
pub(in crate::hle::d3d12x) fn clear_target_uses_for_test(list: usize) {
    LISTS.with_if_present(list, |s| {
        s.target_uses.clear();
    });
}

/// Reset of the PC list `this` (allocator, initial pipeline): updates allocator/pipeline and
/// clears per-recording state (queries, index buffer, depth bias, pending waits, written ranges)
///
/// # Safety
/// `this` must be a valid adopted `ID3D12GraphicsCommandList` pointer.
pub(in crate::hle::d3d12x) unsafe fn reset_pc(this: *mut c_void, alloc: usize, pso: usize) -> i32 {
    let _t = crate::hle::api_cost::time_if(super::super::write_watch_stats::deep(), crate::hle::api_cost::Call::ListLifecycle);
    reset_pc_inner(this, alloc, pso)
}

pub(super) unsafe fn reset_pc_inner(this: *mut c_void, alloc: usize, pso: usize) -> i32 {
    crate::hle::thread_priority::boost_title_record_thread();
    // A failed native Reset leaves the old recording alive. Do not discard its tracked state or
    // transfer its allocations until the driver accepts the new recording.
    let ext = *(this as *const usize);
    let prepared = super::super::bind::PreparedNativePipeline::new(pso);
    let resolved = prepared.raw();
    // (the PC allocator the title's allocator stands for now: `alloc_pool`)
    let ty = LISTS.tracked_type(this as usize).map_or(-1, |t| t.0);
    if super::super::deferred_queue::wait_list_executed(this as usize, Duration::from_secs(5))
        == super::super::deferred_queue::WaitOutcome::Timeout
    {
        crate::xlog_warn!(
            "D3D12.X: reset_pc_inner refused – list {:#x} is still queued in deferred_queue after 5 s",
            this as usize
        );
        return 0x8000_4005u32 as i32;
    }
    let mut on = alloc;
    let hr = super::super::alloc_pool::reset_list(this as usize, alloc, ty, |pc_alloc| {
        on = pc_alloc;
        pc::<unsafe extern "system" fn(*mut c_void, usize, usize) -> i32>(this, PC_RESET)(this, pc_alloc, resolved)
    });
    real::preserve_vtable(this, ext);
    if hr < 0 {
        return hr;
    }
    trace_list(this as usize, ListEvent::Reset);
    clear_pending_direct_console_buf_write(this);
    super::super::sparse::forget_buffer_uses(this as usize);

    reset_copy_scratch(this);
    reset_own_alloc(this);
    let cur_epoch = real::native_pso_bind_epoch(this);
    let (is_bundle, old_generations, old_depth_retained, old_castable, old_named) = LISTS.with(this as usize, |s| {
        s.allocator = alloc;
        s.bound_pso = pso;
        s.poisoned = false;
        s.depth_bias = None;
        s.native_bias = DepthBias::ZERO;
        s.pso_dirty = false;
        s.using_fallback_pso = false;
        s.index_buffer = None;
        s.depth_bounds = None;
        s.occlusion = Occlusion::default();
        s.written_ranges.clear();
        s.segment_write_producers.clear();
        s.clear_sparse_writes();
        s.clear_sparse_reads();
        super::super::unbound_write_check::forget_list(this as usize);
        s.clear_write64_signals();
        s.clear_waits();
        requeue_discarded_owed_writes(&mut s.texture_writes);
        s.texture_transitions.clear();
        s.target_uses.clear();
        let old_named = std::mem::take(&mut s.list_named);
        s.list_named_since = None;
        s.submitted_since_reset = false;
        s.uses_shared_view_heap = false;
        s.cpu_writes.clear();
        let old_generations = s.take_native_generations();
        let old_depth_retained = s.take_depth_uav_retained();
        s.predication = None;
        s.pred_in_state = false;
        s.bindings = Bindings::default();
        s.bindings.native_bias_epoch = cur_epoch;
        s.depth_in_step.clear();
        s.castable_state.clear();
        s.castable_pending_splits.clear();
        let old_castable = std::mem::take(&mut s.castable_transitions);
        (s.list_type == Some(D3D12_COMMAND_LIST_TYPE_BUNDLE), old_generations, old_depth_retained, old_castable, old_named)
    });
    if !old_named.is_empty() {
        let raws: Vec<usize> = old_named.iter().map(|&(r, _)| r).collect();
        super::super::late_release::list_named_clear(this as usize, &raws);
    }
    drop(old_generations);
    drop(old_depth_retained);
    drop(old_castable);
    // (what the new recording puts in unified memory belongs to the PC allocator it is on)
    prepared.commit(this, on);
    super::super::lut3d::list_reset(this as usize);
    super::super::dred::reset(this);
    // (the switch is checked first: with it off a reset must not pay a GetType call)
    if super::super::submit_markers::on() {
        super::super::submit_markers::begin_list(this, list_type(this), super::super::submit_markers::Origin::Title);
    }
    if pso != 0 && resolved != 0 {
        super::super::dred::mark_pipeline(this, pso, resolved);
    }
    if !is_bundle && pso != 0 {
        if let Some((true, static_bias)) = device_x::base_depth_bias_info(pso) {
            if !static_bias.is_zero() && try_native_depth_bias(this, static_bias) {
                LISTS.with_if_present(this as usize, |s| {
                    s.native_bias = static_bias;
                });
            }
        }
    }
    hr
}

/// Strictly non-blocking check counting how many live recorded command lists still reference
/// `title_key` or `real_raw` in `texture_writes` or `texture_transitions`.
/// Returns `(matched_lists, skipped_contended_shards_or_lists)`.
pub(in crate::hle::d3d12x) fn try_count_recorded_lists_referencing(
    title_key: usize,
    real_raw: usize,
) -> (usize, usize) {
    if title_key == 0 && real_raw == 0 {
        return (0, 0);
    }
    let matches_key = |res: usize| res != 0 && (res == title_key || res == real_raw);
    let mut matched = 0usize;
    let mut skipped = 0usize;
    for shard in &LISTS.shards {
        let Ok(g) = shard.try_lock() else {
            skipped += 1;
            continue;
        };
        let entries: Vec<Arc<ListEntry>> = match g.as_ref() {
            Some(m) if !m.is_empty() => m.values().cloned().collect(),
            _ => continue,
        };
        drop(g);
        for entry in entries {
            let Ok(state) = entry.state.try_lock() else {
                skipped += 1;
                continue;
            };
            if !entry.live.load(Ordering::Acquire) {
                continue;
            }
            if state.texture_writes.iter().any(|w| matches_key(w.res))
                || state.texture_transitions.iter().any(|t| matches_key(t.res))
            {
                matched += 1;
            }
        }
    }
    (matched, skipped)
}

//! Draws put off until their pipeline is built: which lists have them, and why a run of them ends.
use super::*;

/// Lists with deferred draws, and how many (the hook in front of every list call looks at the
/// count first).
pub(super) static DEFERRING: super::super::sharded::Sharded<u8> = super::super::sharded::Sharded::new();
pub(super) static DEFERRING_LISTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn mark_deferring(list: *mut c_void) {
    if DEFERRING.insert(list as usize, 1).is_none() {
        DEFERRING_LISTS.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn unmark_deferring(list: *mut c_void) {
    if DEFERRING.remove(list as usize).is_some() {
        DEFERRING_LISTS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// What a deferred draw runs besides its mesh/graphics stage (and optional Pass-1 compute stage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeferredWork {
    /// Two-pass DispatchMesh: the compute pass's groups, the mesh pass's
    Mesh { groups: u32, mesh_groups: u32 },
    /// Two-pass ExecuteIndirect of one command: its argument rewrite into `block` (in `before`
    /// until the run), the companion Dispatch signature and the DispatchMesh one, where each
    /// pass's command is
    Indirect { rewrite: Rewrite, block: usize, before: D3D12_RESOURCE_STATES, companion: usize, sig: usize, compute_at: u64, mesh_at: u64 },
    /// Direct 1-pass `ms_6_6` DispatchMesh with planned PC grid `[dx, dy, dz]`
    DirectMesh { dims: [u32; 3] },
    /// Direct 1-pass `ms_6_6` ExecuteIndirect of `max >= 1` commands: its argument rewrite into
    /// `block` (in `before` until the run), the DispatchMesh signature, command count, and mesh
    /// command array offset in `block`.
    DirectMeshIndirect { rewrite: Rewrite, block: usize, before: D3D12_RESOURCE_STATES, sig: usize, max: u32, mesh_at: u64 },
}

impl DeferredWork {
    #[inline]
    pub(super) const fn is_two_pass(self) -> bool {
        matches!(self, Self::Mesh { .. } | Self::Indirect { .. })
    }

    #[inline]
    pub(super) const fn is_direct_mesh(self) -> bool {
        matches!(self, Self::DirectMesh { .. } | Self::DirectMeshIndirect { .. })
    }

    #[inline]
    pub(super) const fn is_indirect(self) -> bool {
        matches!(self, Self::Indirect { .. } | Self::DirectMeshIndirect { .. })
    }

    #[inline]
    pub(super) const fn rewrite_block(self) -> Option<(Rewrite, usize, D3D12_RESOURCE_STATES)> {
        match self {
            Self::Indirect { rewrite, block, before, .. }
            | Self::DirectMeshIndirect { rewrite, block, before, .. } => {
                Some((rewrite, block, before))
            }
            Self::Mesh { .. } | Self::DirectMesh { .. } => None,
        }
    }
}

/// What a deferred draw records: everything it reads was fixed when the title made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DrawSnap {
    pub(super) compute: Option<StageBind>,
    pub(super) mesh: StageBind,
    pub(super) work: DeferredWork,
}

/// What a run holds (`State::deferred`): a deferred draw, or a SetPipelineState of the title to a
/// two-pass pipeline between them, recorded (`replay_pipeline_bind`: the PC pipeline its retained
/// bind selects and what `list_x::on_set_pipeline_state` sets with it, such as the depth bias)
/// where it came among the mesh passes. The reference keeps the pipeline until then.
pub(super) enum RunItem {
    Draw(DeferredDraw),
    Bind { pso: usize, resolution: Option<super::super::pso_async::PipelineResolution>, _held: Option<ID3D12PipelineState> },
    StencilRef(u32),
    Topology(u32),
    Scissors(Vec<[i32; 4]>),
    Viewports(Vec<[u32; 6]>),
    BlendFactor(Option<[u32; 4]>),
    DepthBounds(u32, u32),
    DepthBias(u32, u32, u32),
}

/// A run item as `batch_commands` takes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Draw(DrawSnap),
    Bind(usize),
    StencilRef(u32),
    Topology(u32),
    Scissors(Vec<[i32; 4]>),
    Viewports(Vec<[u32; 6]>),
    BlendFactor(Option<[u32; 4]>),
    DepthBounds(u32, u32),
    DepthBias(u32, u32, u32),
}

impl RunItem {
    pub(super) fn step(&self) -> Step {
        match self {
            RunItem::Draw(d) => Step::Draw(d.snap),
            RunItem::Bind { pso, .. } => Step::Bind(*pso),
            RunItem::StencilRef(r) => Step::StencilRef(*r),
            RunItem::Topology(t) => Step::Topology(*t),
            RunItem::Scissors(r) => Step::Scissors(r.clone()),
            RunItem::Viewports(v) => Step::Viewports(v.clone()),
            RunItem::BlendFactor(b) => Step::BlendFactor(*b),
            RunItem::DepthBounds(min, max) => Step::DepthBounds(*min, *max),
            RunItem::DepthBias(a, b, c) => Step::DepthBias(*a, *b, *c),
        }
    }
}

/// A deferred two-pass or direct-mesh draw (`RunItem::Draw`).
pub(super) struct DeferredDraw {
    pub(super) snap: DrawSnap,
    /// (what the snapshot names stays alive until the run is recorded)
    pub(super) _tp: Option<Arc<super::super::real::TwoPassPso>>,
    pub(super) _mesh_pso: Option<ID3D12PipelineState>,
    pub(super) _block: Option<ID3D12Resource>,
    /// the pipeline the title bound, for the counts; the kind and size for `UCL_GPU_TIMES`
    pub(super) raw_pso: usize,
    pub(super) kind: &'static str,
    pub(super) size: [u32; 3],
    /// Console UMA input range `(src, stride_bytes, count)` of a deferred `ExecuteIndirect`,
    /// used by `flush_two_pass` to plan scoped pre-rewrite UAV barriers when
    /// `UCL_SCOPED_BATCH_INDIRECT_BARRIERS=1` is active (`None` for direct `DispatchMesh`).
    pub(super) indirect_input: Option<(usize, usize, Option<usize>)>,
}

/// Why a two-pass draw is recorded at once rather than deferred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NoDefer {
    /// `UCL_TWO_PASS_BATCH` is not 2
    Off,
    /// not a direct list (a bundle cannot hold the barriers; a compute list draws nothing)
    NotDirect,
    /// `UCL_CAPTURE_FRAME` records each call where it is made
    Capture,
    /// an ExecuteIndirect of more than one command (each runs its passes in turn)
    Commands,
    /// its records are more than a batch record buffer
    TooBig,
}

/// Whether a two-pass draw of `commands` commands whose records take `region` bytes is deferred.
pub(super) fn defer_check(on: bool, ty: Option<D3D12_COMMAND_LIST_TYPE>, capture: bool, commands: u32, region: u64, batch_bytes: u64) -> Result<(), NoDefer> {
    if !on {
        return Err(NoDefer::Off);
    }
    if ty != Some(D3D12_COMMAND_LIST_TYPE_DIRECT) {
        return Err(NoDefer::NotDirect);
    }
    if capture {
        return Err(NoDefer::Capture);
    }
    if commands != 1 {
        return Err(NoDefer::Commands);
    }
    if region > batch_bytes {
        return Err(NoDefer::TooBig);
    }
    Ok(())
}

/// Whether a direct 1-pass `ms_6_6` draw of `commands` commands (`>= 1`) is deferred.
pub(super) fn defer_check_direct_mesh(
    on: bool,
    ty: Option<D3D12_COMMAND_LIST_TYPE>,
    capture: bool,
    commands: u32,
) -> Result<(), NoDefer> {
    if !on {
        return Err(NoDefer::Off);
    }
    if ty != Some(D3D12_COMMAND_LIST_TYPE_DIRECT) {
        return Err(NoDefer::NotDirect);
    }
    if capture {
        return Err(NoDefer::Capture);
    }
    if commands == 0 {
        return Err(NoDefer::Commands);
    }
    Ok(())
}

/// Where in a batch record buffer of `bytes` with `used` taken a draw's `region` goes: None, the
/// run so far is recorded first and it goes at the start.
pub(super) fn batch_place(used: u64, region: u64, bytes: u64) -> Option<u64> {
    (used.saturating_add(region) <= bytes).then_some(used)
}

/// Bytes of a draw's region: its records, 256-aligned.
pub(super) fn batch_region_bytes(need: u64) -> u64 {
    need.max(1).next_multiple_of(256)
}

/// Console list slots a run of deferred draws goes on across (`before_list_call`): QueryInterface,
/// AddRef, Release and the private data / name / device / type ones (they record nothing), the
/// compute and graphics root signature and root argument sets (kept by UCL, `put_in`: nothing
/// reaches the PC list), SetPipelineState, ExecuteIndirect and DispatchMesh (at their slots of
/// the title's layout, `real::NEWER_LIST_SLOTS`; they go into the run or record it first
/// themselves: `set_pipeline_state`). Everything else – barriers, copies, clears, other draws,
/// dispatches, render targets, viewports, heaps, queries, predication, bundles, Close, Reset,
/// the console's own methods – records the run first.
/// Layout-invariant console list slots that never break a deferred two-pass batch across either
/// runtime vtable layout (`0..=8`: IUnknown/ID3D12Object/DeviceChild/Pageable/Device,
/// `20..=25`: IA/RS/OM fixed state + SetPipelineState, `33..=46`: SetCompute/GraphicsRoot*).
#[inline]
pub(in crate::hle::d3d12x) const fn keeps_two_pass_batch_layout_invariant(slot: usize) -> bool {
    matches!(slot, 0..=8 | 20..=25 | 33..=46)
}

pub(super) fn keeps_two_pass_batch(slot: usize, newer_layout: bool) -> bool {
    let (ei, db, bias, dm) = if newer_layout { (61, 70, 96, 129) } else { (59, 68, 94, 127) };
    keeps_two_pass_batch_layout_invariant(slot)
        || slot == ei
        || slot == db
        || slot == bias
        || slot == dm
        || (newer_layout && slot == 142)
}

/// Whether a list call through `slot` records the list's deferred draws first.
pub(super) fn flush_wanted(slot: usize, newer_layout: bool, from_title: bool, deferring: bool) -> bool {
    deferring && from_title && !keeps_two_pass_batch(slot, newer_layout)
}

/// What ended a run (`flush_two_pass`), for the log: a title call through a console list slot
/// (`before_list_call`), or one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hle::d3d12x) enum RunEnd {
    Call(usize),
    /// the list's Close
    Close,
    /// a PC Close of a segment of the list (`list_x`)
    Segment,
    /// `UCL_TWO_PASS_BATCH_MOST` draws
    Most,
    /// the next draw's records did not fit
    Full,
    /// a DispatchMesh / ExecuteIndirect not deferred
    Draw,
    /// a SetPipelineState to a pipeline that is not two-pass
    Pipeline,
}

/// Console slots counted apart in `RUN_ENDS`; the other ends after them.
const RUN_END_SLOTS: usize = 640;
pub(super) static RUN_ENDS: [AtomicU64; RUN_END_SLOTS + 6] = [const { AtomicU64::new(0) }; RUN_END_SLOTS + 6];

pub(super) fn run_end_index(e: RunEnd) -> usize {
    match e {
        RunEnd::Call(s) => s.min(RUN_END_SLOTS - 1),
        RunEnd::Close => RUN_END_SLOTS,
        RunEnd::Segment => RUN_END_SLOTS + 1,
        RunEnd::Most => RUN_END_SLOTS + 2,
        RunEnd::Full => RUN_END_SLOTS + 3,
        RunEnd::Draw => RUN_END_SLOTS + 4,
        RunEnd::Pipeline => RUN_END_SLOTS + 5,
    }
}

/// The name of `RUN_ENDS[i]` (a slot by the PC method the title's layout has there).
pub(super) fn run_end_name(i: usize, newer_layout: bool) -> String {
    match i.checked_sub(RUN_END_SLOTS) {
        None if newer_layout && i >= 59 => format!("console list slot #{i} (newer layout)"),
        None => super::super::real::list_slot_name(i),
        Some(0) => "Close".into(),
        Some(1) => "a Close of UCL's (list segment, KickoffX)".into(),
        Some(2) => "UCL_TWO_PASS_BATCH_MOST draws".into(),
        Some(3) => "the batch record buffer full".into(),
        Some(4) => "a DispatchMesh / ExecuteIndirect not deferred".into(),
        _ => "SetPipelineState to a pipeline that is not two-pass".into(),
    }
}

/// The run ends counted so far, most first: "name count, …" (the first `n`).
pub(super) fn run_ends_text(n: usize) -> String {
    let mut v: Vec<(u64, usize)> = RUN_ENDS.iter().enumerate().map(|(i, c)| (c.load(Ordering::Relaxed), i)).filter(|e| e.0 > 0).collect();
    v.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let newer = super::super::real::QUEUE_SHIFTED.load(Ordering::Acquire);
    v.iter().take(n).map(|&(c, i)| format!("{} {c}", run_end_name(i, newer))).collect::<Vec<_>>().join(", ")
}

/// In front of every command list slot with `UCL_TWO_PASS_BATCH=2` (`real::class_for`): a title
/// call on a list with deferred draws records them first, unless the slot keeps the run
/// (`keeps_two_pass_batch`). Calls from UCL and the runtime go on as they are.
pub(in crate::hle::d3d12x) unsafe extern "system" fn before_list_call(caller: usize, slot: u64, frame: *const u64) -> usize {
    if DEFERRING_LISTS.load(Ordering::Relaxed) == 0 {
        return 0;
    }
    let slot = slot as usize;
    let newer = super::super::real::QUEUE_SHIFTED.load(Ordering::Acquire);
    // Cheap slot + lock-free caller checks run BEFORE hashing the sharded `DEFERRING` map so
    // kept root/pipeline/draw calls and UCL/runtime internal list calls take zero locks.
    if keeps_two_pass_batch(slot, newer) || crate::modules::image_base_for_addr(caller).is_none() {
        return 0;
    }
    let this = *frame.add(0x80 / 8) as *mut c_void;
    let deferring = DEFERRING.contains(this as usize);
    if flush_wanted(slot, newer, true, deferring) {
        let _def_span = super::super::barrier_stats::title_other_span(
            super::super::barrier_stats::TitleOtherPart::DefDraw,
        );
        flush_two_pass(this, RunEnd::Call(slot));
    }
    0
}

#[cfg(test)]
mod before_list_call_fast_skip_tests {
    #![cfg(feature = "t-d3d12x-bind-pso")]
    use super::*;

    #[test]
    fn before_list_call_skips_kept_slots_and_non_title_callers_without_reading_frame() {
        let list = 0x7500_00F1usize as *mut c_void;
        mark_deferring(list);
        unsafe {
            // Kept slot (e.g. SetGraphicsRoot32BitConstants #36, SetPipelineState #25):
            // returns before dereferencing `frame` or touching `DEFERRING`.
            assert_eq!(before_list_call(0x1_4000_1234, 36, std::ptr::null()), 0);
            assert_eq!(before_list_call(0x1_4000_1234, 25, std::ptr::null()), 0);
            // Non-kept slot (ResourceBarrier #26) from a non-title caller address (not mapped):
            // returns before dereferencing `frame` or locking `DEFERRING`.
            assert_eq!(before_list_call(0x0000_0000_0000_1234, 26, std::ptr::null()), 0);
        }
        assert!(DEFERRING.contains(list as usize), "skipped calls must not flush or unmark");
        unmark_deferring(list);
        for slot in 0..=200 {
            if keeps_two_pass_batch_layout_invariant(slot) {
                assert!(keeps_two_pass_batch(slot, false), "slot {slot} older layout invariant mismatch");
                assert!(keeps_two_pass_batch(slot, true), "slot {slot} newer layout invariant mismatch");
            }
        }
    }
}

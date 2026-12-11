//! `UCL_DRED=1`: which translated pipeline a command list had bound where the GPU faulted.
//!
//! DRED's breadcrumbs give the operations a list got through, not which pipeline was bound, so
//! a page fault in a translated shader names no console shader. With `UCL_DRED=1` every
//! `SetPipelineState` UCL records for the title is followed by a `SetMarker`, and UCL keeps the
//! pipeline's label (its console shaders' hashes) in the list's order. The runtime kept no
//! marker text here (breadcrumb contexts came back empty: Windows 26300, NVIDIA 621.40), but it
//! records each marker as an operation, so the markers before the operation DRED stopped at
//! give the label bound there. DRED's count can lag behind the GPU (NVIDIA: a fault in the
//! second dispatch left the first one not done), so the labels bound after it are given too.
//! The title's own markers are counted, unlabelled, to keep the count in step; DRED gave the
//! list's name and not its pointer, so UCL names each list `ucl list 0x…` it marks.
//! With `UCL_DRED=pagefault` there are no breadcrumbs, so nothing is recorded into the lists:
//! the labels are kept (the report names pipelines by them), the markers are not.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12GraphicsCommandList, D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT,
    D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER, D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
};

pub(super) mod probe;

/// Metadata attached to a split-compute `dispatch_chain::execute_indirect` marker so DRED
/// breadcrumbs can decode the exact `(round, piece)` (or `whole` tail / slicer / restore) with
/// zero extra `SetMarker` ops per inner round or piece.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SplitChainMeta {
    pub(super) cs_hash: u64,
    pub(super) pieces: u32,
    pub(super) rounds: u32,
    pub(super) has_whole: bool,
    pub(super) ei_ord: u32,
}

/// One decoded `ExecuteIndirect` step inside a split-compute `dispatch_chain::execute_indirect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SplitChainStep {
    Whole,
    Piece { round: u32, piece: u32 },
}

/// Decoded DRED breadcrumb position inside a split-compute `dispatch_chain::execute_indirect`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SplitChainAt {
    Slicer,
    Whole { on_barrier: bool },
    Piece { round: u32, piece: u32, on_barrier: bool },
    TrailingBarrier,
    Restore,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BufRef {
    pub(super) ptr: usize,
    pub(super) id: u64,
    pub(super) va: u64,
    pub(super) len: u64,
    pub(super) shared: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AddrClass {
    Zero,
    TitleVa(Option<u64>),
    PcLive,
    Unknown,
    Unread,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct EiNote {
    pub(super) kind: &'static str,
    pub(super) at: f64,
    pub(super) serial: u64,
    pub(super) sig: usize,
    pub(super) stride: u32,
    pub(super) types: u16,
    pub(super) max: u32,
    pub(super) k: u32,
    pub(super) args: BufRef,
    pub(super) count: BufRef,
    pub(super) scratch: BufRef,
    pub(super) records: BufRef,
    pub(super) src_va: u64,
    pub(super) count_va: u64,
    pub(super) consts_va: u64,
    pub(super) fb_va: u64,
    pub(super) addr: Vec<(u64, AddrClass)>,
    pub(super) cpu_stale: bool,
    pub(super) probe: Option<probe::Probe>,
    pub(super) split_chain: Option<SplitChainMeta>,
    pub(super) title_pso: usize,
    pub(super) mesh_pso: usize,
    pub(super) compute_pso: usize,
    pub(super) pso_label: Option<String>,
    pub(super) root_args: Option<String>,
    /// True when the recording path captured root arguments, bound console heaps, and stage views.
    /// False for paths that do not snapshot roots (such as deferred notes), so reports never
    /// mislabel uncaptured roots as "nothing bound".
    pub(super) roots_captured: bool,
    pub(super) root_layout: Option<Arc<super::console_list::Layout>>,
    pub(super) root_bytes: Vec<u8>,
    pub(super) heaps: [u32; 2],
    /// `(heap_obj, generation)` of `heaps[0..2]` at EI record time, so removal-time peeks can
    /// detect when a heap was destroyed/recreated over the same shadow address range.
    pub(super) heap_ids: [Option<(usize, u64)>; 2],
    /// `(param_index, Some((heap_obj, generation)))` for each `Param::Table` at EI record time.
    pub(super) table_heap_ids: Vec<(usize, Option<(usize, u64)>)>,
    pub(super) abi_views: [u64; 6],
}

#[derive(Clone, Debug)]
enum Mark {
    Title,
    Pipeline(String),
    SplitPipeline { label: String, meta: SplitChainMeta },
    Indirect(Arc<EiNote>),
}

/// Static UTF-16 marker text (`"ucl pipeline\0"`) so `mark_pipeline` allocates nothing for `SetMarker`.
const PIPELINE_MARKER_W: &[u16] = &[
    b'x' as u16,
    b'c' as u16,
    b'l' as u16,
    b' ' as u16,
    b'p' as u16,
    b'i' as u16,
    b'p' as u16,
    b'e' as u16,
    b'l' as u16,
    b'i' as u16,
    b'n' as u16,
    b'e' as u16,
    0,
];

/// Static UTF-16 marker text (`"ucl indirect\0"`) so `note_indirect` allocates nothing for `SetMarker`.
const INDIRECT_MARKER_W: &[u16] = &[
    b'x' as u16,
    b'c' as u16,
    b'l' as u16,
    b' ' as u16,
    b'i' as u16,
    b'n' as u16,
    b'd' as u16,
    b'i' as u16,
    b'r' as u16,
    b'e' as u16,
    b'c' as u16,
    b't' as u16,
    0,
];

/// translated pipeline → its label
static LABELS: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);
/// PC command list → its last `RECORDINGS` recordings, oldest first: each marker in list order
static MARKS: Mutex<Option<HashMap<usize, Vec<Vec<Mark>>>>> = Mutex::new(None);
/// Latched once device removal is detected so title threads continuing before DRED dumps cannot
/// push empty recordings or erase the faulting list's markers.
static FROZEN_AFTER_REMOVAL: AtomicBool = AtomicBool::new(false);

/// Recordings kept per list: a list can be Reset and recorded again while an earlier
/// submission of it still runs, and that one can be the one that faults.
const RECORDINGS: usize = 4;

thread_local! {
    /// UCL's own marker is being recorded: the list's SetMarker hook must not count it again
    static OWN_MARKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Suppresses per-piece `mark_pipeline` inside split-compute `dispatch_chain::execute_indirect`
    /// once the outer `mark_split_pipeline` marker has been emitted for the title EI.
    static SUPPRESS_PIPELINE_MARKERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Freeze `MARKS` against further `reset`, `forget_list`, and recording mutations once device
/// removal is detected so the faulting list's markers remain intact for the DRED report.
pub(super) fn freeze_after_removal() {
    FROZEN_AFTER_REMOVAL.store(true, Ordering::Release);
}

/// Run `f` with `mark_pipeline` / `mark_split_pipeline` suppressed on the current thread.
pub(super) fn without_pipeline_markers<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SUPPRESS_PIPELINE_MARKERS.with(|c| c.set(self.0));
        }
    }
    let prev = SUPPRESS_PIPELINE_MARKERS.with(|c| c.replace(true));
    let _reset = Reset(prev);
    f()
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::gpu::agility::dred_request(std::env::var_os("UCL_DRED")).is_some())
}

/// The breadcrumbs are on too, which the markers are for (not with `UCL_DRED=pagefault`).
fn markers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::gpu::agility::dred_request(std::env::var_os("UCL_DRED")) == Some(true))
}

fn ei_enabled(markers: bool, raw: Option<&str>) -> bool {
    markers && matches!(raw.map(str::trim), Some("1" | "true" | "on"))
}

/// Per-op `ExecuteIndirect` DRED notes and two-pass ownership checks (`UCL_DRED_EI=1`, only
/// together with `UCL_DRED=1` markers mode). Unset costs one cached `OnceLock` read.
pub fn dred_ei() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("UCL_DRED_EI").ok();
        ei_enabled(markers(), raw.as_deref())
    })
}

/// Name a translated pipeline by its console shaders (`("ms", bytes)`, …).
pub fn label(pso: usize, shaders: &[(&str, Option<&[u8]>)]) {
    if !on() || pso == 0 {
        return;
    }
    let text = shaders.iter().filter_map(|(k, b)| b.map(|b| format!("{k} {:016x}", crate::gpu::shader::fnv64(b)))).collect::<Vec<_>>().join(" ");
    LABELS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, text);
}

/// Name an UCL-owned pipeline (such as scale-args or two-pass compute) for DRED reports
/// (`UCL_DRED_EI=1` only, leaving plain `UCL_DRED=1` reports unchanged).
pub fn name(pso: usize, text: impl Into<String>) {
    if !dred_ei() || pso == 0 {
        return;
    }
    LABELS.lock().unwrap().get_or_insert_with(HashMap::new).insert(pso, text.into());
}

pub(super) fn label_of(pso: usize) -> Option<String> {
    LABELS.lock().unwrap().as_ref()?.get(&pso).cloned()
}

unsafe fn emit_ucl_marker(list: *mut c_void, first: bool, text_w: &[u16]) {
    if let Some(l) = ID3D12GraphicsCommandList::from_raw_borrowed(&list) {
        // DRED's node may give the list's name and not its pointer (NVIDIA, Windows 26300)
        if first {
            let _ = l.SetName(&windows::core::HSTRING::from(format!("ucl list {:#x}", list as usize)));
        }
        OWN_MARKER.with(|f| f.set(true));
        l.SetMarker(0, Some(text_w.as_ptr() as *const c_void), (text_w.len() * 2) as u32);
        OWN_MARKER.with(|f| f.set(false));
    }
}

/// After `SetPipelineState(pso)` on `list`: a marker, and the label of what is bound now.
/// `pso` is the title's object, `bound` what reached the PC list (a stand-in while it builds).
pub unsafe fn mark_pipeline(list: *mut c_void, pso: usize, bound: usize) {
    if !markers()
        || list.is_null()
        || FROZEN_AFTER_REMOVAL.load(Ordering::Acquire)
        || SUPPRESS_PIPELINE_MARKERS.with(|c| c.get())
    {
        return;
    }
    // nothing labelled: a stand-in still building (named by what it is being built from), or a
    // pipeline of PC shaders
    let text = label_of(bound)
        .or_else(|| super::pso_async::describe(pso))
        .unwrap_or_else(|| format!("pipeline {pso:#x} (a stand-in, or not translated)"));
    let first = push_ucl_mark(list as usize, Mark::Pipeline(text));
    emit_ucl_marker(list, first, PIPELINE_MARKER_W);
}

/// Emit a single outer pipeline marker for a split-compute `dispatch_chain::execute_indirect`
/// call (instead of marking every inner `(round, piece)` bind). Carries `meta` so DRED can decode
/// `(round, piece)` directly from the subsequent `ExecuteIndirect` breadcrumbs.
pub(super) unsafe fn mark_split_pipeline(
    list: *mut c_void,
    pso: usize,
    bound: usize,
    meta: SplitChainMeta,
) {
    if !markers()
        || list.is_null()
        || FROZEN_AFTER_REMOVAL.load(Ordering::Acquire)
        || SUPPRESS_PIPELINE_MARKERS.with(|c| c.get())
    {
        return;
    }
    let base = label_of(bound)
        .or_else(|| super::pso_async::describe(pso))
        .unwrap_or_else(|| format!("cs {:016x}", meta.cs_hash));
    let whole_tag = if meta.has_whole { "+whole" } else { "" };
    let ord_tag = if meta.ei_ord != 0 {
        format!(" ei#{}", meta.ei_ord)
    } else {
        String::new()
    };
    let label = format!("{base} (split {}p x {}r{whole_tag}{ord_tag})", meta.pieces, meta.rounds);
    let first = push_ucl_mark(list as usize, Mark::SplitPipeline { label, meta });
    emit_ucl_marker(list, first, PIPELINE_MARKER_W);
}

/// Disarm split-chain step attribution on the most recent `Mark::SplitPipeline` of `list` when
/// slicer recording or ABI root binding failed before any inner `ExecuteIndirect` was emitted,
/// while preserving the marker entry so `MARKS` stays aligned with DRED's `SetMarker` count.
pub(super) fn clear_last_split_meta(list: *mut c_void) {
    if !markers() || list.is_null() || FROZEN_AFTER_REMOVAL.load(Ordering::Acquire) {
        return;
    }
    let mut g = MARKS.lock().unwrap();
    if let Some(Mark::SplitPipeline { meta, .. }) = g
        .as_mut()
        .and_then(|m| m.get_mut(&(list as usize)))
        .and_then(|recs| recs.last_mut())
        .and_then(|cur| cur.last_mut())
    {
        meta.pieces = 0;
    }
}

/// Before an `ExecuteIndirect` on `list`: emit an unallocated `SetMarker` and attach `note` to
/// the current recording (`UCL_DRED_EI=1` only). Never holds `MARKS` across driver calls.
pub(super) unsafe fn note_indirect(list: *mut c_void, note: EiNote) {
    if !dred_ei() || list.is_null() || FROZEN_AFTER_REMOVAL.load(Ordering::Acquire) {
        return;
    }
    // (`UCL_AFTERMATH=1` too: the dump's marker names the EI the same way the log does)
    crate::gpu::aftermath::ei_marker(list, || format!("ucl EI serial {} {} k{} at {:.3} s", note.serial, note.kind, note.k, note.at));
    let note = Arc::new(note);
    if note.probe.is_some() && super::submit_markers::on() {
        super::submit_markers::attach_ei_probe(list as usize, Arc::clone(&note));
    }
    let first = push_ucl_mark(list as usize, Mark::Indirect(note));
    emit_ucl_marker(list, first, INDIRECT_MARKER_W);
}

/// The title's own `SetMarker` on `list`: counted, so the labels after it stay in step.
pub fn title_marker(list: *mut c_void) {
    if markers()
        && !FROZEN_AFTER_REMOVAL.load(Ordering::Acquire)
        && !OWN_MARKER.with(|f| f.get())
    {
        push(list as usize, Mark::Title);
    }
}

fn push(list: usize, mark: Mark) {
    let mut g = MARKS.lock().unwrap();
    let recordings = g.get_or_insert_with(HashMap::new).entry(list).or_default();
    if recordings.is_empty() {
        recordings.push(Vec::new());
    }
    recordings.last_mut().unwrap().push(mark);
}

/// Push an UCL mark under one `MARKS` lock and report whether this recording had no prior UCL
/// mark (so the caller should name the command list before emitting `SetMarker`).
fn push_ucl_mark(list: usize, mark: Mark) -> bool {
    let mut g = MARKS.lock().unwrap();
    let recordings = g.get_or_insert_with(HashMap::new).entry(list).or_default();
    if recordings.is_empty() {
        recordings.push(Vec::new());
    }
    let cur = recordings.last_mut().unwrap();
    let first = !cur.iter().any(|m| !matches!(m, Mark::Title));
    cur.push(mark);
    first
}

fn reset_list_in(
    marks: &Mutex<Option<HashMap<usize, Vec<Vec<Mark>>>>>,
    frozen: &AtomicBool,
    list: usize,
) {
    if frozen.load(Ordering::Acquire) {
        return;
    }
    let mut g = marks.lock().unwrap();
    let recordings = g.get_or_insert_with(HashMap::new).entry(list).or_default();
    recordings.push(Vec::new());
    if recordings.len() > RECORDINGS {
        recordings.remove(0);
    }
}

/// A list was Reset: a new recording, as DRED's history of it starts again too.
pub fn reset(list: *mut c_void) {
    if markers() {
        reset_list_in(&MARKS, &FROZEN_AFTER_REMOVAL, list as usize);
    }
}

fn forget_list_in(
    marks: &Mutex<Option<HashMap<usize, Vec<Vec<Mark>>>>>,
    frozen: &AtomicBool,
    list: usize,
) {
    if frozen.load(Ordering::Acquire) {
        return;
    }
    if let Some(m) = marks.lock().unwrap().as_mut() {
        m.remove(&list);
    }
}

/// A list was released: its address may be another list's next.
pub fn forget_list(list: *mut c_void) {
    if markers() {
        forget_list_in(&MARKS, &FROZEN_AFTER_REMOVAL, list as usize);
    }
}

/// A pipeline was released: its address may be another pipeline's next.
pub fn forget_pso(pso: usize) {
    if on() {
        if let Some(m) = LABELS.lock().unwrap().as_mut() {
            m.remove(&pso);
        }
    }
}

/// The recording a DRED history is of: the newest one with as many markers as the history
/// (else the newest).
fn recording_of<'a>(recordings: &'a [Vec<Mark>], history: &[i32]) -> Option<&'a Vec<Mark>> {
    let total = markers_before(history, history.len());
    recordings.iter().rev().find(|r| r.len() == total).or(recordings.last())
}

/// How many markers come before operation `done` of a list's history.
fn markers_before(history: &[i32], done: usize) -> usize {
    history.iter().take(done).filter(|&&op| op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0).count()
}

/// The list a DRED node is about: its pointer, or the one in the name UCL gave it.
pub fn node_list(ptr: usize, name: Option<&str>) -> usize {
    if ptr != 0 {
        return ptr;
    }
    name.and_then(|n| n.strip_prefix("ucl list 0x")).and_then(|h| usize::from_str_radix(h, 16).ok()).unwrap_or(0)
}

/// The labels of the pipelines bound after operation `done` (DRED's count can lag behind the
/// GPU: the faulting operation may be one of the later ones).
pub fn bound_after(list: usize, history: &[i32], done: usize) -> Vec<String> {
    let (n, total) = (markers_before(history, done), markers_before(history, history.len()));
    let g = MARKS.lock().unwrap();
    let Some(marks) = g.as_ref().and_then(|m| m.get(&list)).and_then(|r| recording_of(r, history)) else { return Vec::new() };
    marks
        .iter()
        .take(total)
        .skip(n)
        .filter_map(|m| match m {
            Mark::Pipeline(s) | Mark::SplitPipeline { label: s, .. } => Some(s.clone()),
            Mark::Title | Mark::Indirect(_) => None,
        })
        .collect()
}

const OP_DISPATCH: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPhase {
    BeforeSlicerDispatch,
    AfterSlicerDispatch,
    InChain,
    AfterTrailingBarrier,
}

#[derive(Clone, Debug)]
struct ActiveSplit {
    meta: SplitChainMeta,
    note: Option<Arc<EiNote>>,
    phase: SplitPhase,
    ei_count: usize,
}

impl ActiveSplit {
    fn total_eis(&self) -> usize {
        (self.meta.has_whole as usize)
            .saturating_add((self.meta.rounds as usize).saturating_mul(self.meta.pieces as usize))
    }
}

/// Map the `ei_index`-th `ExecuteIndirect` (0-based) emitted after a split-compute chain's outer
/// marker to `Whole` (when `meta.has_whole` is true and `ei_index == 0`) or `Piece { round, piece }`.
pub(super) fn decode_split_chain_step(meta: &SplitChainMeta, ei_index: usize) -> Option<SplitChainStep> {
    if meta.pieces == 0 || meta.rounds == 0 {
        return None;
    }
    let total = (meta.has_whole as usize)
        .saturating_add((meta.rounds as usize).saturating_mul(meta.pieces as usize));
    if ei_index >= total {
        return None;
    }
    if meta.has_whole {
        if ei_index == 0 {
            return Some(SplitChainStep::Whole);
        }
        let k = ei_index - 1;
        return Some(SplitChainStep::Piece {
            round: (k / meta.pieces as usize) as u32,
            piece: (k % meta.pieces as usize) as u32,
        });
    }
    Some(SplitChainStep::Piece {
        round: (ei_index / meta.pieces as usize) as u32,
        piece: (ei_index % meta.pieces as usize) as u32,
    })
}

fn step_split(
    active: &mut Option<ActiveSplit>,
    op: i32,
    next_op: Option<i32>,
    mark: Option<&Mark>,
) -> Option<(SplitChainMeta, SplitChainAt, Option<Arc<EiNote>>)> {
    if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
        match mark {
            Some(Mark::SplitPipeline { meta, .. }) if meta.pieces > 0 && meta.rounds > 0 => {
                *active = Some(ActiveSplit {
                    meta: *meta,
                    note: None,
                    phase: SplitPhase::BeforeSlicerDispatch,
                    ei_count: 0,
                });
                return Some((*meta, SplitChainAt::Slicer, None));
            }
            Some(Mark::Indirect(note)) => {
                if let Some(meta) = note.split_chain.filter(|m| m.pieces > 0 && m.rounds > 0) {
                    *active = Some(ActiveSplit {
                        meta,
                        note: Some(Arc::clone(note)),
                        phase: SplitPhase::InChain,
                        ei_count: 0,
                    });
                    return Some((meta, SplitChainAt::Slicer, Some(Arc::clone(note))));
                }
                *active = None;
                return None;
            }
            _ => {
                *active = None;
                return None;
            }
        }
    }

    let state = active.as_mut()?;
    let meta = state.meta;
    let note = state.note.clone();
    match state.phase {
        SplitPhase::BeforeSlicerDispatch => {
            if op == OP_DISPATCH {
                state.phase = SplitPhase::AfterSlicerDispatch;
                return Some((meta, SplitChainAt::Slicer, note));
            }
            if op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER.0 {
                return Some((meta, SplitChainAt::Slicer, note));
            }
            *active = None;
            None
        }
        SplitPhase::AfterSlicerDispatch => {
            if op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER.0 {
                state.phase = SplitPhase::InChain;
                return Some((meta, SplitChainAt::Slicer, note));
            }
            *active = None;
            None
        }
        SplitPhase::InChain => {
            if op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0 {
                let idx = state.ei_count;
                if let Some(step) = decode_split_chain_step(&meta, idx) {
                    state.ei_count = idx + 1;
                    let at = match step {
                        SplitChainStep::Whole => SplitChainAt::Whole { on_barrier: false },
                        SplitChainStep::Piece { round, piece } => {
                            SplitChainAt::Piece { round, piece, on_barrier: false }
                        }
                    };
                    return Some((meta, at, note));
                }
                *active = None;
                return None;
            }
            if op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER.0 {
                if state.ei_count == state.total_eis() {
                    state.phase = SplitPhase::AfterTrailingBarrier;
                    return Some((meta, SplitChainAt::TrailingBarrier, note));
                }
                if next_op == Some(D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0) {
                    if let Some(step) = decode_split_chain_step(&meta, state.ei_count) {
                        let at = match step {
                            SplitChainStep::Whole => SplitChainAt::Whole { on_barrier: true },
                            SplitChainStep::Piece { round, piece } => {
                                SplitChainAt::Piece { round, piece, on_barrier: true }
                            }
                        };
                        return Some((meta, at, note));
                    }
                }
                *active = None;
                return None;
            }
            *active = None;
            None
        }
        SplitPhase::AfterTrailingBarrier => {
            let restore = op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER.0;
            *active = None;
            if restore {
                return Some((meta, SplitChainAt::Restore, note));
            }
            None
        }
    }
}

fn ops_in(marks: Option<&[Mark]>, history: &[i32], from: usize, to: usize) -> String {
    let end = to.min(history.len());
    if from >= end {
        return String::new();
    }
    let mut mark_idx = 0usize;
    let mut active_split: Option<ActiveSplit> = None;
    let mut out = Vec::new();
    for (op_idx, &op) in history.iter().enumerate().take(end) {
        let next_op = history.get(op_idx + 1).copied();
        let mark = if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
            let m = marks.and_then(|ms| ms.get(mark_idx));
            mark_idx += 1;
            m
        } else {
            None
        };
        let split = step_split(&mut active_split, op, next_op, mark);
        if op_idx < from {
            continue;
        }
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
            let text = match mark {
                Some(Mark::Pipeline(l)) | Some(Mark::SplitPipeline { label: l, .. }) => format!("[{l}]"),
                Some(Mark::Indirect(_)) => "{ei}".to_string(),
                Some(Mark::Title) | None => "marker".to_string(),
            };
            out.push(text);
        } else if op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0 {
            match split {
                Some((_, SplitChainAt::Whole { .. }, _)) => out.push("ExecuteIndirect(whole)".to_string()),
                Some((_, SplitChainAt::Piece { round, piece, .. }, _)) => {
                    out.push(format!("ExecuteIndirect(r{round}p{piece})"))
                }
                _ => out.push(op_name(op)),
            }
        } else {
            out.push(op_name(op));
        }
    }
    out.join(" ")
}

/// Operations `from..to` of a list's DRED history by name; a marker of UCL's shows as the label
/// of the pipeline bound from there, or `{ei}` for an ExecuteIndirect note. From the first
/// operation not done to the list's end it is what the list was about to run: DRED's count can
/// lag, so the one that faulted is among them.
pub fn ops(list: usize, history: &[i32], from: usize, to: usize) -> String {
    let g = MARKS.lock().unwrap();
    let marks = g.as_ref().and_then(|m| m.get(&list)).and_then(|r| recording_of(r, history)).map(Vec::as_slice);
    ops_in(marks, history, from, to)
}

fn split_chain_at_in(
    marks: Option<&[Mark]>,
    history: &[i32],
    done: usize,
) -> Option<(SplitChainMeta, SplitChainAt)> {
    if done >= history.len() {
        return None;
    }
    let mut mark_idx = 0usize;
    let mut active_split: Option<ActiveSplit> = None;
    for (op_idx, &op) in history.iter().enumerate().take(done + 1) {
        let next_op = history.get(op_idx + 1).copied();
        let mark = if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
            let m = marks.and_then(|ms| ms.get(mark_idx));
            mark_idx += 1;
            m
        } else {
            None
        };
        let split = step_split(&mut active_split, op, next_op, mark);
        if op_idx == done {
            return split.map(|(meta, at, _)| (meta, at));
        }
    }
    None
}

/// If breadcrumb `done` of `list` falls inside a split-compute `dispatch_chain::execute_indirect`,
/// return its outer chain metadata and decoded `(round, piece)` / `whole` / `slicer` / `restore` step.
pub(super) fn split_chain_at(
    list: usize,
    history: &[i32],
    done: usize,
) -> Option<(SplitChainMeta, SplitChainAt)> {
    let g = MARKS.lock().unwrap();
    let marks = g.as_ref().and_then(|m| m.get(&list)).and_then(|r| recording_of(r, history)).map(Vec::as_slice);
    split_chain_at_in(marks, history, done)
}

/// One matched `ExecuteIndirect` breadcrumb entry: `(op_index, optional_note, optional_split_step)`.
pub(super) type MatchedEi = (usize, Option<Arc<EiNote>>, Option<SplitChainStep>);

/// Pure matcher over one recording's marks: for every `ExecuteIndirect` (op 5) in
/// `[done - radius, done + radius]`, return its matched `EiNote` and (for split-compute chains)
/// its decoded `SplitChainStep`.
fn indirect_notes_with_steps_in(
    marks: Option<&[Mark]>,
    history: &[i32],
    done: usize,
    radius: usize,
) -> Vec<MatchedEi> {
    if history.is_empty() {
        return Vec::new();
    }
    let lo = done.saturating_sub(radius);
    let hi = done.saturating_add(radius).min(history.len() - 1);
    if lo > hi {
        return Vec::new();
    }
    let mut mark_idx = 0usize;
    let mut pending: Option<Arc<EiNote>> = None;
    let mut active_split: Option<ActiveSplit> = None;
    let mut out = Vec::new();
    for (op_idx, &op) in history.iter().enumerate().take(hi + 1) {
        let next_op = history.get(op_idx + 1).copied();
        let mark = if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
            let m = marks.and_then(|ms| ms.get(mark_idx));
            mark_idx += 1;
            m
        } else {
            None
        };
        let split = step_split(&mut active_split, op, next_op, mark);
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER.0 {
            pending = match mark {
                Some(Mark::Indirect(note)) if note.split_chain.is_none() => Some(Arc::clone(note)),
                _ => None,
            };
        } else if op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT.0 {
            let (note, step) = match split {
                Some((_, SplitChainAt::Whole { .. }, split_note)) => {
                    pending = None;
                    (split_note, Some(SplitChainStep::Whole))
                }
                Some((_, SplitChainAt::Piece { round, piece, .. }, split_note)) => {
                    pending = None;
                    (split_note, Some(SplitChainStep::Piece { round, piece }))
                }
                _ => (pending.take(), None),
            };
            if op_idx >= lo {
                out.push((op_idx, note, step));
            }
        }
    }
    out
}

/// Breadcrumb radius around DRED's `done` position when matching ExecuteIndirect notes.
/// A probed max-1 two-pass EI has 11 ops from its compute EI to its mesh EI (records barrier,
/// up to 4 copies, barrier, stamp, plan barrier, pipeline marker, EI marker) and up to 16 ops
/// before it for the arguments group.
pub(super) const EI_RADIUS: usize = 24;

fn indirect_notes_with_steps_r(
    list: usize,
    history: &[i32],
    done: usize,
    radius: usize,
) -> Vec<MatchedEi> {
    let g = MARKS.lock().unwrap();
    let marks = g.as_ref().and_then(|m| m.get(&list)).and_then(|r| recording_of(r, history)).map(Vec::as_slice);
    indirect_notes_with_steps_in(marks, history, done, radius)
}

/// For each `ExecuteIndirect` op within `±EI_RADIUS` of `done` in `history`, its matched `EiNote`
/// and decoded `SplitChainStep` (if inside a split-compute `dispatch_chain::execute_indirect`).
pub(super) fn indirect_notes_with_steps(
    list: usize,
    history: &[i32],
    done: usize,
) -> Vec<MatchedEi> {
    indirect_notes_with_steps_r(list, history, done, EI_RADIUS)
}

#[cfg(test)]
fn indirect_notes_r(list: usize, history: &[i32], done: usize, radius: usize) -> Vec<(usize, Option<Arc<EiNote>>)> {
    indirect_notes_with_steps_r(list, history, done, radius)
        .into_iter()
        .map(|(op, note, _)| (op, note))
        .collect()
}

#[cfg(test)]
pub(super) fn indirect_notes(list: usize, history: &[i32], done: usize) -> Vec<(usize, Option<Arc<EiNote>>)> {
    indirect_notes_r(list, history, done, EI_RADIUS)
}

/// A breadcrumb operation by name (D3D12_AUTO_BREADCRUMB_OP), the ones a title's lists hold.
fn op_name(op: i32) -> String {
    let name = match op {
        3 => "Draw",
        4 => "DrawIndexed",
        5 => "ExecuteIndirect",
        6 => "Dispatch",
        7 => "CopyBufferRegion",
        8 => "CopyTextureRegion",
        9 => "CopyResource",
        10 => "CopyTiles",
        11 => "ResolveSubresource",
        12 => "ClearRTV",
        13 => "ClearUAV",
        14 => "ClearDSV",
        15 => "Barrier",
        18 => "ResolveQueryData",
        23 | 24 => "AtomicCopy",
        25 => "ResolveSubresourceRegion",
        26 => "WriteBufferImmediate",
        42 => "DispatchMesh",
        45 => "Barrier2",
        46 => "Begin",
        n => return format!("op{n}"),
    };
    name.to_string()
}

/// The label of the pipeline `list` had bound at operation `done` of its DRED history.
pub fn bound_at(list: usize, history: &[i32], done: usize) -> Option<String> {
    let n = markers_before(history, done);
    let g = MARKS.lock().unwrap();
    let marks = recording_of(g.as_ref()?.get(&list)?, history)?;
    marks.get(..n.min(marks.len()))?.iter().rev().find_map(|m| match m {
        Mark::Pipeline(s) | Mark::SplitPipeline { label: s, .. } => Some(s.clone()),
        Mark::Title | Mark::Indirect(_) => None,
    })
}

#[cfg(test)]
mod tests;

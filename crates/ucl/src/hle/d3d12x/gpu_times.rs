//! `UCL_GPU_TIMES=<frames>[,<after_s>]`: the GPU time each program of a few frames takes.
//!
//! From the first present `after_s` seconds (default 0) after the first present on, every draw,
//! dispatch, ExecuteIndirect and two-pass DispatchMesh of console code recorded on a direct or
//! compute list gets a timestamp query after it (the first of a list's recording one before it
//! too), resolved into a readback buffer before the list closes. A call's interval is its stamp
//! minus the one before it on its list: one query between two calls, not two a call. A list's
//! calls count for the frame of its submit (the frame ends at the next PresentX). The first frame
//! (its lists began before the stamps did) and frames with fewer than `MIN_CALLS` calls measured
//! do not count, as the dump switches skip frames with little work (`targets`, `capture`). After
//! `frames` frames (16 at most) one table is logged (`D3D12.X: GPU times:`): each frame's wall
//! time, measured sum and per-submit totals, then the `TOP` programs by GPU time per frame.
//!
//! What it does not tell: on a desktop GPU a timestamp is written once the work before it is done,
//! and the work after it may already run, so intervals bracket calls coarsely – fine for ranking,
//! not exact per call. An interval also holds what was recorded between the two calls (barriers,
//! copies, clears, UCL's own passes). The direct and compute queues run side by side, so their
//! sums can pass the wall time. Bundles and copy lists get no stamps; a list submitted twice
//! counts once; a list recorded before the measuring began is not measured. Unset, no query heap
//! is made and each hook checks one cached value.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute, ManuallyDrop};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::{Interface, HRESULT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::gpu_profile::{pc_fn, stamps, Stamps};
use super::sharded::Sharded;

/// timestamps the query heap has for each measured frame (two frames more: the first, which does
/// not count, and one light frame)
const PER_FRAME: u32 = 1 << 16;
const FRAMES_MOST: u32 = 16;
/// queries a list takes at a time, in a row (one resolve each)
const BLOCK: u32 = 64;
/// calls measured a frame needs to count
const MIN_CALLS: u64 = 100;
/// programs the table lists
const TOP: usize = 60;
/// how long the report waits for the GPU to write the frames' stamps
const READ_WAIT: Duration = Duration::from_secs(10);
/// bounded timeout per post-submit queue drain in `UCL_GPU_TIMES_SYNC=1` mode
const SYNC_DRAIN_TIMEOUT_MS: u32 = 500;

fn parse_sync_flag(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("1"))
}

/// Opt-in `UCL_GPU_TIMES_SYNC=1` (default OFF): isolates each measured call with UAV barriers
/// plus dedicated `[start, end]` timestamps and drains each Direct/Compute submit before
/// returning so cross-queue overlap does not skew per-program timing.
fn sync_times() -> bool {
    static SYNC: OnceLock<bool> = OnceLock::new();
    *SYNC.get_or_init(|| parse_sync_flag(std::env::var("UCL_GPU_TIMES_SYNC").ok().as_deref()))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Config {
    frames: u32,
    /// none before this long after the first present
    after: Duration,
}

/// `<frames>[,<after_s>]` (frames: 1 ..= `FRAMES_MOST`)
fn parse(v: &str) -> Option<Config> {
    let mut it = v.split(',').map(str::trim);
    let frames = it.next()?.parse::<u32>().ok().filter(|&n| n > 0)?.min(FRAMES_MOST);
    let after = match it.next() {
        Some(s) => Duration::try_from_secs_f64(s.parse::<f64>().ok()?).ok()?,
        None => Duration::ZERO,
    };
    it.next().is_none().then_some(Config { frames, after })
}

fn config() -> Option<Config> {
    static C: OnceLock<Option<Config>> = OnceLock::new();
    *C.get_or_init(|| {
        let v = std::env::var("UCL_GPU_TIMES").ok()?;
        let c = parse(&v);
        if c.is_none() {
            crate::xlog_warn!("D3D12.X: UCL_GPU_TIMES={v:?} is not <frames>[,<seconds after the first present>]: nothing measured");
        }
        c
    })
}

const UNSET: u8 = 0;
const OFF: u8 = 1;
/// the switch is on, the measuring has not begun
const WAITING: u8 = 2;
const RECORDING: u8 = 3;
/// the frames were taken (or the heap could not be made)
const DONE: u8 = 4;
static STATE: AtomicU8 = AtomicU8::new(UNSET);

fn state() -> u8 {
    let s = STATE.load(Ordering::Relaxed);
    if s != UNSET {
        return s;
    }
    let _ = STATE.compare_exchange(UNSET, if config().is_some() { WAITING } else { OFF }, Ordering::Relaxed, Ordering::Relaxed);
    STATE.load(Ordering::Relaxed)
}

/// The switch is on and the frames are not measured yet: pipelines note their console shaders.
pub(super) fn enabled() -> bool {
    matches!(state(), WAITING | RECORDING)
}

#[inline]
fn recording() -> bool {
    state() == RECORDING
}

/// What a call ran.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub(super) enum Kind {
    Compute,
    Graphics,
    /// a pipeline UCL built from a console MS or GS ("MS" / "GS"): a compute pass and a mesh pass
    Mesh(&'static str),
    /// a direct 1-pass `ms_6_6` pipeline (`UCL_DIRECT_MESH=1`)
    DirectMesh,
    /// an ExecuteIndirect with a PC pipeline
    Pc,
    /// the argument rewrites and compute passes of a run of deferred two-pass draws
    /// (`UCL_TWO_PASS_BATCH=2`), all programs together; their mesh passes are `Mesh`
    MeshBatch,
}

/// A program: the kind of call and its console shaders' dump hashes – CS, or VS / MS / GS and
/// PS (0: none) – or, where they are not known, the pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
struct Program {
    kind: Kind,
    a: u64,
    b: u64,
    pso: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Op {
    program: Program,
    /// a dispatch's groups, a draw's (vertices or indices, instances, 0), an ExecuteIndirect's
    /// (max count, 0, 0)
    size: [u32; 3],
    indirect: bool,
}

/// A measured call: the queries before and after it.
#[derive(Clone, Copy, Debug)]
struct Span {
    start: u32,
    dispatch: Option<u32>,
    end: u32,
    op: Op,
}

/// A PC list's recording.
#[derive(Default)]
struct Rec {
    /// the stamp after the last call (or the opening one): the next call's start
    last: Option<u32>,
    /// the call begun and not ended
    open: Option<(u32, Option<u32>, Op)>,
    spans: Vec<Span>,
    /// its queries: blocks (first, used)
    runs: Vec<(u32, u32)>,
    /// the calls of the recording closed last, resolved, waiting for its submit
    closed: Option<Vec<Span>>,
}

static RECS: Sharded<Rec> = Sharded::new();

struct Heap {
    _heap: ID3D12QueryHeap,
    _buf: ID3D12Resource,
    heap: usize,
    buf: usize,
    /// the readback buffer's mapping: a u64 a query
    words: usize,
    count: u32,
    next: AtomicU32,
}

// SAFETY: the mapping lives as long as `_buf`; D3D12 objects are free-threaded.
unsafe impl Send for Heap {}
unsafe impl Sync for Heap {}

impl Heap {
    unsafe fn make(dev: &ID3D12Device, count: u32) -> Result<Heap, String> {
        let mut heap: Option<ID3D12QueryHeap> = None;
        let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: count, NodeMask: 0 };
        dev.CreateQueryHeap(&desc, &mut heap).map_err(|e| format!("no timestamp query heap of {count} ({e})"))?;
        let heap = heap.ok_or("no timestamp query heap")?;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 8 * count as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buf).map_err(|e| format!("no readback buffer ({e})"))?;
        let buf = buf.ok_or("no readback buffer")?;
        let mut p = std::ptr::null_mut();
        buf.Map(0, None, Some(&mut p)).map_err(|e| format!("the readback buffer does not map ({e})"))?;
        // (0: not written yet)
        std::ptr::write_bytes(p.cast::<u8>(), 0, 8 * count as usize);
        Ok(Heap { heap: heap.as_raw() as usize, buf: buf.as_raw() as usize, _heap: heap, _buf: buf, words: p as usize, count, next: AtomicU32::new(0) })
    }

    /// `n` queries in a row (None: the heap is used up)
    fn take(&self, n: u32) -> Option<u32> {
        if self.full() {
            return None;
        }
        let first = self.next.fetch_add(n, Ordering::Relaxed);
        (first.checked_add(n)? <= self.count).then_some(first)
    }

    fn full(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.count
    }

    fn word(&self, q: u32) -> u64 {
        assert!(q < self.count);
        unsafe { (*(self.words as *const AtomicU64).add(q as usize)).load(Ordering::Acquire) }
    }
}

static HEAP: OnceLock<Heap> = OnceLock::new();

/// The next query of a recording whose blocks are `runs`: the next of its last block, or the
/// first of a block `take` gives (None: no more).
fn next_query(runs: &mut Vec<(u32, u32)>, take: impl FnOnce() -> Option<u32>) -> Option<u32> {
    match runs.last_mut() {
        Some((first, used)) if *used < BLOCK => {
            *used += 1;
            Some(*first + *used - 1)
        }
        _ => {
            let first = take()?;
            runs.push((first, 1));
            Some(first)
        }
    }
}

type EndQueryFn = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32);
type ResolveFn = unsafe extern "system" fn(*mut c_void, usize, D3D12_QUERY_TYPE, u32, u32, usize, u64);
type GetTypeFn = unsafe extern "system" fn(*mut c_void) -> D3D12_COMMAND_LIST_TYPE;
type ResourceBarrierFn = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_RESOURCE_BARRIER);
const END_QUERY: usize = offset_of!(ID3D12GraphicsCommandList_Vtbl, EndQuery) / size_of::<usize>();
const RESOLVE: usize = offset_of!(ID3D12GraphicsCommandList_Vtbl, ResolveQueryData) / size_of::<usize>();
const GET_TYPE: usize = offset_of!(ID3D12CommandList_Vtbl, GetType) / size_of::<usize>();
const RESOURCE_BARRIER: usize = offset_of!(ID3D12GraphicsCommandList_Vtbl, ResourceBarrier) / size_of::<usize>();

unsafe fn list_type(list: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
    let f: GetTypeFn = transmute(pc_fn(list, GET_TYPE));
    f(list)
}

unsafe fn uav_barrier(list: *mut c_void) {
    let b = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: ManuallyDrop::new(None),
            }),
        },
    };
    let f: ResourceBarrierFn = transmute(pc_fn(list, RESOURCE_BARRIER));
    f(list, 1, &b);
}

/// A timestamp on `list` (the PC's own EndQuery) in the next query of its recording.
unsafe fn stamp(heap: &Heap, r: &mut Rec, list: *mut c_void) -> Option<u32> {
    let q = next_query(&mut r.runs, || heap.take(BLOCK))?;
    let f: EndQueryFn = transmute(pc_fn(list, END_QUERY));
    f(list, heap.heap, D3D12_QUERY_TYPE_TIMESTAMP, q);
    Some(q)
}

fn open_state(
    r: &mut Rec,
    op: Op,
    split: bool,
    sync: bool,
    mut emit_uav: impl FnMut(),
    mut emit_stamp: impl FnMut(&mut Rec) -> Option<u32>,
) -> bool {
    if sync {
        emit_uav();
        let Some(start) = emit_stamp(r) else { return false };
        let dispatch = (split && op.program.kind == Kind::Compute).then_some(start);
        r.last = Some(start);
        r.open = Some((start, dispatch, op));
        return true;
    }
    let previous = r.last;
    let Some(start) = (match r.last {
        Some(q) => Some(q),
        None => emit_stamp(r),
    }) else {
        return false;
    };
    let dispatch = if split && op.program.kind == Kind::Compute {
        if previous.is_some() { emit_stamp(r) } else { Some(start) }
    } else {
        None
    };
    r.last = Some(start);
    r.open = Some((start, dispatch, op));
    true
}

fn shut_state(
    r: &mut Rec,
    sync: bool,
    mut emit_uav: impl FnMut(),
    mut emit_stamp: impl FnMut(&mut Rec) -> Option<u32>,
) -> bool {
    let Some((start, dispatch, op)) = r.open.take() else { return true };
    if sync {
        emit_uav();
    }
    let end = emit_stamp(r);
    if let Some(end) = end {
        r.spans.push(Span { start, dispatch, end, op });
    }
    r.last = if sync { None } else { end };
    end.is_some()
}

/// Before call `op`: it starts at the stamp after the list's last call, or at one made now
/// (or a dedicated barrier + fresh stamp when `UCL_GPU_TIMES_SYNC=1`). False: the heap is full.
unsafe fn open(heap: &Heap, r: &mut Rec, list: *mut c_void, op: Op) -> bool {
    open_with_options(heap, r, list, op, split_compute_times(), sync_times())
}

unsafe fn open_with_options(heap: &Heap, r: &mut Rec, list: *mut c_void, op: Op, split: bool, sync: bool) -> bool {
    open_state(r, op, split, sync, || uav_barrier(list), |r| stamp(heap, r, list))
}

#[cfg(test)]
unsafe fn open_with_split(heap: &Heap, r: &mut Rec, list: *mut c_void, op: Op, split: bool) -> bool {
    open_with_options(heap, r, list, op, split, false)
}

/// After the call `open` began: its end stamp (preceded by a UAV barrier in sync mode).
/// False: the heap is used up.
unsafe fn shut_with_sync(heap: &Heap, r: &mut Rec, list: *mut c_void, sync: bool) -> bool {
    shut_state(r, sync, || uav_barrier(list), |r| stamp(heap, r, list))
}

#[cfg(test)]
unsafe fn shut(heap: &Heap, r: &mut Rec, list: *mut c_void) -> bool {
    shut_with_sync(heap, r, list, false)
}

/// Before `list` closes: its stamps resolved into the readback buffer, its calls kept for its
/// submit. Returns the calls of an earlier recording that was never submitted.
unsafe fn resolve(heap: &Heap, r: &mut Rec, list: *mut c_void) -> usize {
    if !r.runs.is_empty() {
        let f: ResolveFn = transmute(pc_fn(list, RESOLVE));
        for &(first, used) in &r.runs {
            f(list, heap.heap, D3D12_QUERY_TYPE_TIMESTAMP, first, used, heap.buf, 8 * first as u64);
        }
    }
    r.runs.clear();
    r.last = None;
    r.open = None;
    let spans = std::mem::take(&mut r.spans);
    r.closed.replace(spans).map_or(0, |old| old.len())
}

/// calls not measured since the last present (the heap was used up), and calls of recordings
/// closed again before their submit
static UNMEASURED: AtomicU64 = AtomicU64::new(0);
static NOT_SUBMITTED: AtomicU64 = AtomicU64::new(0);

fn program_of(pso: usize, kind: Kind) -> Program {
    match super::real::pso_shaders(super::pso_async::resolve(pso)) {
        Some((a, b)) if a != 0 && kind != Kind::Pc => Program { kind, a, b, pso: 0 },
        _ => Program { kind, a: 0, b: 0, pso },
    }
}

/// Before the PC call of a call of `kind` with pipeline `pso` (as bound) on `list`.
pub(super) unsafe fn before(list: *mut c_void, pso: usize, kind: Kind, size: [u32; 3], indirect: bool) {
    if !recording() || list.is_null() {
        return;
    }
    let Some(heap) = HEAP.get() else { return };
    let ty = list_type(list);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return;
    }
    let op = Op { program: program_of(pso, kind), size, indirect };
    if !RECS.with(list as usize, |r| open(heap, r, list, op)) {
        UNMEASURED.fetch_add(1, Ordering::Relaxed);
    }
}

/// `before` for a call `gpu_profile::begin` sees.
pub(super) unsafe fn before_op(list: *mut c_void, pso: usize, kind: super::gpu_profile::Kind, size: [u32; 3]) {
    if !recording() {
        return;
    }
    use super::gpu_profile::Kind as P;
    let (kind, indirect) = match kind {
        P::Dispatch => (Kind::Compute, false),
        P::IndirectDispatch => (Kind::Compute, true),
        P::Draw => (Kind::Graphics, false),
        P::IndirectDraw => (Kind::Graphics, true),
        P::PcIndirect => (Kind::Pc, true),
    };
    before(list, pso, kind, size, indirect);
}

/// After the PC call `before` saw on `list`.
pub(super) unsafe fn after(list: *mut c_void) {
    if !recording() || list.is_null() {
        return;
    }
    let Some(heap) = HEAP.get() else { return };
    let sync = sync_times();
    if !RECS.with(list as usize, |r| shut_with_sync(heap, r, list, sync)) {
        UNMEASURED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Before the PC Close of `list`.
pub(super) unsafe fn before_close(list: *mut c_void) {
    if !recording() || list.is_null() {
        return;
    }
    let Some(heap) = HEAP.get() else { return };
    let dropped = RECS.with(list as usize, |r| resolve(heap, r, list));
    NOT_SUBMITTED.fetch_add(dropped as u64, Ordering::Relaxed);
}

/// A PC submit of `lists`.
struct Submit {
    ty: D3D12_COMMAND_LIST_TYPE,
    /// the queue's timestamp ticks a second
    hz: u64,
    /// lists in it, and of them the ones with no call measured
    lists: usize,
    bare: usize,
    spans: Vec<Span>,
}

struct Frame {
    first: bool,
    began: Instant,
    submits: Vec<Submit>,
}

impl Frame {
    fn new(first: bool) -> Frame {
        Frame { first, began: Instant::now(), submits: Vec::new() }
    }
}

/// A frame taken for the report.
struct Taken {
    /// the present that ended it
    present: u64,
    wall: Duration,
    unmeasured: u64,
    dropped: u64,
    submits: Vec<Submit>,
}

static FRAME: Mutex<Option<Frame>> = Mutex::new(None);
static TAKEN: Mutex<Vec<Taken>> = Mutex::new(Vec::new());

struct SyncQueueFence {
    fence: ID3D12Fence,
    next: Mutex<u64>,
}

// SAFETY: ID3D12Fence is free-threaded; `next` serializes monotonic signal values on this queue.
unsafe impl Send for SyncQueueFence {}
unsafe impl Sync for SyncQueueFence {}

static SYNC_QUEUES: Mutex<Option<HashMap<usize, Arc<SyncQueueFence>>>> = Mutex::new(None);
static SYNC_DRAINS: AtomicU64 = AtomicU64::new(0);
static SYNC_DRAINS_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Opt-in `UCL_GPU_TIMES_SYNC=1` post-submit drain. Must be called strictly outside submit /
/// allocator locks (`q_execute_command_lists` after `note_execute`) so concurrent cross-queue
/// signals are never blocked; skips when held queues or armed GPU waits are active.
pub(super) unsafe fn after_submit_sync(queue: *mut c_void, lists: &[*mut c_void]) {
    if !recording() || !sync_times() || queue.is_null() || lists.is_empty() {
        return;
    }
    let ty = list_type(lists[0]);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return;
    }
    if super::deferred_queue::has_held_queues() || super::list_x::has_armed_gpu_waits() {
        SYNC_DRAINS_SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let raw_dev = super::real::device_raw();
    let Some(dev) = ID3D12Device::from_raw_borrowed(&raw_dev) else { return };
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return };
    let qf = {
        let mut map = SYNC_QUEUES.lock().unwrap();
        let map = map.get_or_insert_with(HashMap::new);
        if let Some(existing) = map.get(&(queue as usize)) {
            Arc::clone(existing)
        } else {
            let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return };
            let entry = Arc::new(SyncQueueFence { fence, next: Mutex::new(0) });
            map.insert(queue as usize, Arc::clone(&entry));
            entry
        }
    };
    let signaled = {
        let mut next = qf.next.lock().unwrap();
        let val = next.saturating_add(1);
        if super::real::native_queue_signal(q, &qf.fence, val).is_ok() {
            *next = val;
            Some(val)
        } else {
            None
        }
    };
    if let Some(val) = signaled {
        let _ = crate::gpu::fence::wait(&qf.fence, val, dev, None, SYNC_DRAIN_TIMEOUT_MS);
        SYNC_DRAINS.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe fn frequency(queue: *mut c_void) -> u64 {
    const SLOT: usize = offset_of!(ID3D12CommandQueue_Vtbl, GetTimestampFrequency) / size_of::<usize>();
    let f: unsafe extern "system" fn(*mut c_void, *mut u64) -> HRESULT = transmute(pc_fn(queue, SLOT));
    let mut hz = 0u64;
    if f(queue, &mut hz).is_ok() {
        hz
    } else {
        0
    }
}

/// `queue` (the PC queue) executes `lists` (PC lists).
pub(super) unsafe fn executed(queue: *mut c_void, lists: &[*mut c_void]) {
    if !recording() || queue.is_null() || lists.is_empty() {
        return;
    }
    let ty = list_type(lists[0]);
    if ty != D3D12_COMMAND_LIST_TYPE_DIRECT && ty != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        return;
    }
    let (mut spans, mut bare) = (Vec::new(), 0);
    for &l in lists {
        match RECS.with(l as usize, |r| r.closed.take()) {
            Some(s) if !s.is_empty() => spans.extend(s),
            _ => bare += 1,
        }
    }
    let s = Submit { ty, hz: frequency(queue), lists: lists.len(), bare, spans };
    if let Some(f) = FRAME.lock().unwrap().as_mut() {
        f.submits.push(s);
    }
}

/// The title presents (the `present`th PresentX): a frame ends.
pub(super) unsafe fn present(present: u64) {
    let s = state();
    if s != WAITING && s != RECORDING {
        return;
    }
    let Some(c) = config() else { return };
    static T0: OnceLock<Instant> = OnceLock::new();
    let t0 = *T0.get_or_init(Instant::now);
    if s == WAITING {
        if t0.elapsed() < c.after {
            return;
        }
        let sync_on = sync_times();
        let per_frame = if sync_on { PER_FRAME * 2 } else { PER_FRAME };
        let count = (c.frames + 2) * per_frame;
        let raw = super::real::device_raw();
        let made = match ID3D12Device::from_raw_borrowed(&raw) {
            Some(dev) => Heap::make(dev, count),
            None => Err("no device".into()),
        };
        match made {
            Ok(h) => {
                let _ = HEAP.set(h);
            }
            Err(e) => {
                STATE.store(DONE, Ordering::Relaxed);
                crate::xlog_warn!("D3D12.X: GPU times: {e}: nothing measured");
                return;
            }
        }
        *FRAME.lock().unwrap() = Some(Frame::new(true));
        STATE.store(RECORDING, Ordering::Relaxed);
        crate::xlog_info!(
            "D3D12.X: GPU times: measuring {} frame(s) from present {present} on, in a query heap of {count} timestamps ({per_frame} for each frame){}",
            c.frames,
            if sync_on { " [UCL_GPU_TIMES_SYNC=1]" } else { "" }
        );
        return;
    }
    let Some(f) = std::mem::replace(&mut *FRAME.lock().unwrap(), Some(Frame::new(false))) else { return };
    let (unmeasured, dropped) = (UNMEASURED.swap(0, Ordering::Relaxed), NOT_SUBMITTED.swap(0, Ordering::Relaxed));
    let calls: usize = f.submits.iter().map(|s| s.spans.len()).sum();
    let full = HEAP.get().is_some_and(Heap::full);
    let mut taken = TAKEN.lock().unwrap();
    if !f.first && calls as u64 >= MIN_CALLS {
        taken.push(Taken { present, wall: f.began.elapsed(), unmeasured, dropped, submits: f.submits });
    }
    if (taken.len() as u32) < c.frames && !full {
        return;
    }
    STATE.store(DONE, Ordering::Relaxed);
    *FRAME.lock().unwrap() = None;
    *SYNC_QUEUES.lock().unwrap() = None;
    let sync_on = sync_times();
    let (sync_drains, sync_skipped) = (
        SYNC_DRAINS.swap(0, Ordering::Relaxed),
        SYNC_DRAINS_SKIPPED.swap(0, Ordering::Relaxed),
    );
    let frames = std::mem::take(&mut *taken);
    let _ = std::thread::Builder::new()
        .name("ucl-gpu-times".into())
        .spawn(move || report(frames, c, full, sync_on, sync_drains, sync_skipped));
}

fn split_compute_times() -> bool {
    static SPLIT: OnceLock<bool> = OnceLock::new();
    *SPLIT.get_or_init(|| std::env::var("UCL_GPU_COMPUTE_SPLIT").is_ok_and(|s| s.trim() == "1"))
}

fn split_ns(start: u64, middle: u64, end: u64, hz: u64) -> Option<(u64, u64)> {
    if hz == 0 || start == 0 || middle < start || end < middle { return None; }
    Some((ticks_ns(middle - start, hz), ticks_ns(end - middle, hz)))
}

struct SplitSubmitRead {
    ty: D3D12_COMMAND_LIST_TYPE,
    hz: u64,
    calls: Vec<(Program, u64, u64, u64)>,
}

#[derive(Default)]
struct SplitTotal {
    lead_ns: u64,
    work_ns: u64,
    valid: u64,
    bad: u64,
    direct_calls: u64,
    compute_calls: u64,
    work_samples: Vec<u64>,
}

fn compute_split_lines(
    submits: &[SplitSubmitRead],
    frame_count: usize,
    wave: &dyn Fn(u64) -> Option<&'static str>,
) -> Vec<String> {
    let mut by_program: HashMap<Program, SplitTotal> = HashMap::new();
    let (mut direct_lead, mut direct_work, mut direct_pairs) = (0u64, 0u64, 0u64);
    let (mut compute_lead, mut compute_work, mut compute_pairs) = (0u64, 0u64, 0u64);
    for sub in submits {
        for &(program, start, mid, end) in &sub.calls {
            let totals = by_program.entry(program).or_default();
            if let Some((lead, work)) = split_ns(start, mid, end, sub.hz) {
                totals.lead_ns += lead;
                totals.work_ns += work;
                totals.valid += 1;
                totals.work_samples.push(work);
                if sub.ty == D3D12_COMMAND_LIST_TYPE_DIRECT {
                    totals.direct_calls += 1;
                    direct_lead += lead;
                    direct_work += work;
                    direct_pairs += 1;
                } else if sub.ty == D3D12_COMMAND_LIST_TYPE_COMPUTE {
                    totals.compute_calls += 1;
                    compute_lead += lead;
                    compute_work += work;
                    compute_pairs += 1;
                }
            } else {
                totals.bad += 1;
            }
        }
    }
    if by_program.is_empty() {
        return Vec::new();
    }
    let divisor = 1e6 * frame_count.max(1) as f64;
    let mut out = vec![format!(
        "queues: direct lead={:.3} dispatch={:.3} ms/frame ({direct_pairs} pairs), compute lead={:.3} dispatch={:.3} ms/frame ({compute_pairs} pairs)",
        direct_lead as f64 / divisor,
        direct_work as f64 / divisor,
        compute_lead as f64 / divisor,
        compute_work as f64 / divisor,
    )];
    let mut rows: Vec<_> = by_program.into_iter().collect();
    rows.sort_unstable_by_key(|(p, t)| (std::cmp::Reverse(t.lead_ns + t.work_ns), *p));
    for (p, t) in rows.into_iter().take(12) {
        let (mean, p50, p95, max) = sample_percentiles_ns(&t.work_samples);
        let q = queue_label(t.direct_calls, t.compute_calls);
        out.push(format!(
            "[{q}] {} lead={:.3} dispatch={:.3} ms/frame (call mean {:.3} / p50 {:.3} / p95 {:.3} / max {:.3} ms) pairs={} invalid={}",
            program_text(&p, wave),
            t.lead_ns as f64 / divisor,
            t.work_ns as f64 / divisor,
            mean as f64 / 1e6,
            p50 as f64 / 1e6,
            p95 as f64 / 1e6,
            max as f64 / 1e6,
            t.valid,
            t.bad,
        ));
    }
    out
}

// Preserve the original interval, call counts and ranking. An extra timestamp
// immediately before compute separates the preceding commands on the same list.
// Never combine timestamps from different queues or from different recordings.
fn report_compute_split(frames: &[Taken], heap: &Heap) {
    let submits: Vec<SplitSubmitRead> = frames
        .iter()
        .flat_map(|f| &f.submits)
        .map(|sub| SplitSubmitRead {
            ty: sub.ty,
            hz: sub.hz,
            calls: sub
                .spans
                .iter()
                .filter_map(|sp| {
                    sp.dispatch.map(|mid| {
                        (sp.op.program, heap.word(sp.start), heap.word(mid), heap.word(sp.end))
                    })
                })
                .collect(),
        })
        .filter(|sub| !sub.calls.is_empty())
        .collect();
    for line in compute_split_lines(&submits, frames.len(), &super::gpu_profile::wave_of) {
        crate::xlog_info!("D3D12.X: GPU compute split: {line}");
    }
}

/// Waits for the GPU to write the frames' stamps (`READ_WAIT` at most) and logs the table.
fn report(frames: Vec<Taken>, c: Config, full: bool, sync_on: bool, sync_drains: u64, sync_skipped: u64) {
    let Some(heap) = HEAP.get() else { return };
    let deadline = Instant::now() + READ_WAIT;
    let all = || frames.iter().flat_map(|f| &f.submits).flat_map(|s| &s.spans).all(|s| {
        heap.word(s.start) != 0 && heap.word(s.end) != 0 && s.dispatch.is_none_or(|mid| heap.word(mid) != 0)
    });
    while !all() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    if split_compute_times() {
        report_compute_split(&frames, heap);
    }
    let reads: Vec<FrameRead> = frames
        .iter()
        .map(|f| FrameRead {
            present: f.present,
            wall: f.wall,
            unmeasured: f.unmeasured,
            dropped: f.dropped,
            submits: f
                .submits
                .iter()
                .map(|s| SubmitRead { ty: s.ty, hz: s.hz, lists: s.lists, bare: s.bare, calls: s.spans.iter().map(|sp| (sp.op, heap.word(sp.start), heap.word(sp.end))).collect() })
                .collect(),
        })
        .collect();
    for line in lines_with_mode(&reads, &c, full, heap.count, &super::gpu_profile::wave_of, sync_on, sync_drains, sync_skipped) {
        crate::xlog_info!("D3D12.X: GPU times: {line}");
    }
}

// ---------------------------------------------------------------------------------------
// the table (no GPU)
// ---------------------------------------------------------------------------------------

struct SubmitRead {
    ty: D3D12_COMMAND_LIST_TYPE,
    hz: u64,
    lists: usize,
    bare: usize,
    /// each call and its two stamps as read back
    calls: Vec<(Op, u64, u64)>,
}

struct FrameRead {
    present: u64,
    wall: Duration,
    unmeasured: u64,
    dropped: u64,
    submits: Vec<SubmitRead>,
}

#[derive(Default, Clone, Debug, PartialEq)]
struct Total {
    calls: u64,
    ns: u64,
    /// the longest call, and its size
    max: u64,
    size: [u32; 3],
    indirect: bool,
    /// per-call durations (ns) across measured frames, for median / p95
    samples: Vec<u64>,
    direct_calls: u64,
    compute_calls: u64,
}

#[derive(Default, Debug, PartialEq)]
struct FrameSum {
    present: u64,
    wall: Duration,
    calls: u64,
    ns: u64,
    /// first stamp to last, where every submit's queue has the same clock
    span: Option<u64>,
    direct_calls: u64,
    direct_ns: u64,
    direct_span: Option<u64>,
    compute_calls: u64,
    compute_ns: u64,
    compute_span: Option<u64>,
    /// True cross-queue overlap (intersection of merged direct and compute intervals on a common clock).
    cross_queue_overlap: Option<u64>,
    unmeasured: u64,
    dropped: u64,
    /// stamps not written by the time the report read them, and written out of order
    pending: u64,
    bad: u64,
    bare: usize,
    /// (queue type, lists, calls, ns) of each submit
    submits: Vec<(i32, usize, u64, u64)>,
}

fn ticks_ns(ticks: u64, hz: u64) -> u64 {
    (ticks as u128 * 1_000_000_000 / hz.max(1) as u128) as u64
}

/// `(mean, median/p50, p95, max)` in nanoseconds over a program's per-call samples.
fn sample_percentiles_ns(samples: &[u64]) -> (u64, u64, u64, u64) {
    let n = samples.len();
    if n == 0 {
        return (0, 0, 0, 0);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let sum: u128 = sorted.iter().map(|&x| x as u128).sum();
    let mean = (sum / n as u128) as u64;
    let p50 = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        ((sorted[n / 2 - 1] as u128 + sorted[n / 2] as u128) / 2) as u64
    };
    let p95_idx = ((95 * n).div_ceil(100)).saturating_sub(1).min(n - 1);
    let p95 = sorted[p95_idx];
    let max = sorted[n - 1];
    (mean, p50, p95, max)
}

fn total_stats_ns(t: &Total) -> (u64, u64, u64, u64) {
    if !t.samples.is_empty() {
        return sample_percentiles_ns(&t.samples);
    }
    let mean = if t.calls > 0 { t.ns / t.calls } else { 0 };
    (mean, mean, t.max, t.max)
}

fn queue_label(direct_calls: u64, compute_calls: u64) -> &'static str {
    match (direct_calls > 0, compute_calls > 0) {
        (true, false) => "direct",
        (false, true) => "compute",
        (true, true) => "direct+compute",
        (false, false) => "other",
    }
}

/// Merge overlapping or adjacent half-open `[start, end)` tick intervals.
fn merge_intervals(mut iv: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    iv.retain(|&(a, b)| b > a);
    if iv.len() <= 1 {
        return iv;
    }
    iv.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(iv.len());
    for (a, b) in iv {
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                last.1 = last.1.max(b);
                continue;
            }
        }
        merged.push((a, b));
    }
    merged
}

/// Total intersecting tick duration between two sorted, merged half-open interval lists.
fn intersect_intervals_ticks(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let (mut i, mut j, mut total) = (0usize, 0usize, 0u64);
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if hi > lo {
            total = total.saturating_add(hi - lo);
        }
        if a[i].1 < b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

/// The programs' totals over all `frames`, and each frame's sums.
fn summarize(frames: &[FrameRead]) -> (HashMap<Program, Total>, Vec<FrameSum>) {
    let mut totals: HashMap<Program, Total> = HashMap::new();
    let mut sums = Vec::new();
    for f in frames {
        let mut s = FrameSum { present: f.present, wall: f.wall, unmeasured: f.unmeasured, dropped: f.dropped, ..Default::default() };
        let one_clock = f.submits.windows(2).all(|w| w[0].hz == w[1].hz);
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        let (mut direct_clock, mut direct_one_clock, mut d_lo, mut d_hi) = (None::<u64>, true, u64::MAX, 0u64);
        let (mut compute_clock, mut compute_one_clock, mut c_lo, mut c_hi) = (None::<u64>, true, u64::MAX, 0u64);
        let mut direct_iv: Vec<(u64, u64)> = Vec::new();
        let mut compute_iv: Vec<(u64, u64)> = Vec::new();
        for sub in &f.submits {
            s.bare += sub.bare;
            let is_direct = sub.ty == D3D12_COMMAND_LIST_TYPE_DIRECT;
            let is_compute = sub.ty == D3D12_COMMAND_LIST_TYPE_COMPUTE;
            if sub.hz != 0 {
                if is_direct {
                    match direct_clock {
                        None => direct_clock = Some(sub.hz),
                        Some(hz) if hz != sub.hz => direct_one_clock = false,
                        _ => {}
                    }
                } else if is_compute {
                    match compute_clock {
                        None => compute_clock = Some(sub.hz),
                        Some(hz) if hz != sub.hz => compute_one_clock = false,
                        _ => {}
                    }
                }
            }
            let (mut calls, mut ns) = (0, 0);
            for &(op, start, end) in &sub.calls {
                let t = match stamps(start, end) {
                    Stamps::Pending => {
                        s.pending += 1;
                        continue;
                    }
                    Stamps::Bad => {
                        s.bad += 1;
                        continue;
                    }
                    Stamps::Span(t) if sub.hz != 0 => ticks_ns(t, sub.hz),
                    Stamps::Span(_) => {
                        s.bad += 1;
                        continue;
                    }
                };
                (lo, hi) = (lo.min(start), hi.max(end));
                calls += 1;
                ns += t;
                let total = totals.entry(op.program).or_default();
                total.calls += 1;
                total.ns += t;
                total.samples.push(t);
                if is_direct {
                    (d_lo, d_hi) = (d_lo.min(start), d_hi.max(end));
                    direct_iv.push((start, end));
                    total.direct_calls += 1;
                } else if is_compute {
                    (c_lo, c_hi) = (c_lo.min(start), c_hi.max(end));
                    compute_iv.push((start, end));
                    total.compute_calls += 1;
                }
                if t >= total.max {
                    (total.max, total.size, total.indirect) = (t, op.size, op.indirect);
                }
            }
            s.calls += calls;
            s.ns += ns;
            if is_direct {
                s.direct_calls += calls;
                s.direct_ns += ns;
            } else if is_compute {
                s.compute_calls += calls;
                s.compute_ns += ns;
            }
            s.submits.push((sub.ty.0, sub.lists, calls, ns));
        }
        if one_clock && hi > lo {
            let hz = f.submits.first().map_or(0, |sub| sub.hz);
            s.span = f.submits.first().map(|sub| ticks_ns(hi - lo, sub.hz));
            if hz != 0 {
                let d_merged = merge_intervals(direct_iv);
                let c_merged = merge_intervals(compute_iv);
                let ov_ticks = intersect_intervals_ticks(&d_merged, &c_merged);
                s.cross_queue_overlap = Some(ticks_ns(ov_ticks, hz));
            }
        }
        if direct_one_clock && d_hi > d_lo {
            s.direct_span = direct_clock.map(|hz| ticks_ns(d_hi - d_lo, hz));
        }
        if compute_one_clock && c_hi > c_lo {
            s.compute_span = compute_clock.map(|hz| ticks_ns(c_hi - c_lo, hz));
        }
        sums.push(s);
    }
    (totals, sums)
}

/// The `n` programs of `totals` with the most GPU time, most first (ties: more calls first).
fn ranked(totals: &HashMap<Program, Total>, n: usize) -> Vec<(Program, Total)> {
    let mut v: Vec<(Program, Total)> = totals.iter().map(|(p, t)| (*p, t.clone())).collect();
    v.sort_by(|a, b| b.1.ns.cmp(&a.1.ns).then(b.1.calls.cmp(&a.1.calls)).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

/// A shader as the target dump names it: its `real::shader_key` and its dump hash.
fn shader_text(stage: &str, hash: u64) -> String {
    format!("{stage} {:016x} (dump hash {hash:016x})", super::real::shader_key_of_hash(hash))
}

fn program_text(p: &Program, wave: &dyn Fn(u64) -> Option<&'static str>) -> String {
    let ps = |b: u64| if b != 0 { shader_text("ps", b) } else { "no ps".into() };
    match p.kind {
        Kind::Compute if p.a != 0 => format!("compute {}{}", shader_text("cs", p.a), wave(p.a).map_or(String::new(), |w| format!(", {w}"))),
        Kind::Graphics if p.a != 0 => format!("graphics {}, {}", shader_text("vs", p.a), ps(p.b)),
        Kind::Mesh(k) if p.a != 0 => format!("mesh two-pass {}, {}", shader_text(&k.to_lowercase(), p.a), ps(p.b)),
        Kind::DirectMesh if p.a != 0 => format!("mesh direct {}, {}", shader_text("ms", p.a), ps(p.b)),
        Kind::Compute => format!("compute pipeline {:#x} (its CS not known)", p.pso),
        Kind::Graphics => format!("graphics pipeline {:#x} (its shaders not known)", p.pso),
        Kind::Mesh(k) => format!("mesh two-pass {k} pipeline {:#x} (its shaders not known)", p.pso),
        Kind::DirectMesh => format!("mesh direct pipeline {:#x} (its shaders not known)", p.pso),
        Kind::Pc => format!("PC pipeline {:#x}", p.pso),
        Kind::MeshBatch => "mesh two-pass compute passes of deferred draws (all programs)".into(),
    }
}

fn size_text(kind: Kind, size: [u32; 3], indirect: bool) -> String {
    match (kind, indirect) {
        (Kind::MeshBatch, _) => format!("{} draws", size[0]),
        (_, true) => format!("ExecuteIndirect, max count {}", size[0]),
        (Kind::Graphics, false) => format!("{} vertices or indices x {} instances", size[0], size[1]),
        _ => format!("{}x{}x{} groups", size[0], size[1], size[2]),
    }
}

fn queue_name(ty: i32) -> &'static str {
    match D3D12_COMMAND_LIST_TYPE(ty) {
        D3D12_COMMAND_LIST_TYPE_DIRECT => "direct",
        D3D12_COMMAND_LIST_TYPE_COMPUTE => "compute",
        _ => "other",
    }
}

/// The report's lines (each logged after `D3D12.X: GPU times: `).
#[cfg(test)]
fn lines(frames: &[FrameRead], c: &Config, full: bool, heap_count: u32, wave: &dyn Fn(u64) -> Option<&'static str>) -> Vec<String> {
    lines_with_mode(frames, c, full, heap_count, wave, false, 0, 0)
}

fn lines_with_mode(
    frames: &[FrameRead],
    c: &Config,
    full: bool,
    heap_count: u32,
    wave: &dyn Fn(u64) -> Option<&'static str>,
    sync_on: bool,
    sync_drains: u64,
    sync_skipped: u64,
) -> Vec<String> {
    let (totals, sums) = summarize(frames);
    let n = frames.len().max(1) as f64;
    let ms = |ns: u64| ns as f64 / 1e6;
    let per_frame = if sync_on { PER_FRAME * 2 } else { PER_FRAME };
    let mut out = vec![
        format!(
            "{} frame(s) measured (of {} asked for; a frame counts with {MIN_CALLS} calls measured or more, not before {} s after the first present); {}",
            frames.len(),
            c.frames,
            c.after.as_secs_f64(),
            if sync_on {
                "UCL_GPU_TIMES_SYNC=1: each call gets UAV barriers + dedicated [start, end] timestamps and post-submit queue drains"
            } else {
                "a call's time is its timestamp minus the one before it on its list (one query between two calls)"
            }
        ),
        "caveats: a desktop GPU writes a timestamp once the work before it is done while later work may already run, so a call's time is coarse (fine for ranking) and holds what was recorded between the two calls (barriers, copies, clears, UCL's own passes); the direct and compute queues overlap, so sums can pass the wall time; bundles and copy lists get no stamps, a list submitted twice counts once, lists recorded before the measuring began are not measured".into(),
    ];
    if sync_on {
        out.push(format!(
            "sync mode (UCL_GPU_TIMES_SYNC=1): {sync_drains} submit(s) drained, {sync_skipped} skipped due to held/armed GPU waits"
        ));
    }
    let unmeasured: u64 = sums.iter().map(|s| s.unmeasured).sum();
    if full || unmeasured > 0 {
        out.push(format!("the query heap ({heap_count} timestamps, {per_frame} for each frame) ran out: {unmeasured} call(s) in the frames counted were not measured"));
    }
    let fmt_span = |sp: Option<u64>| sp.map_or_else(|| "n/a".into(), |ns| format!("{:.2} ms", ms(ns)));
    for s in &sums {
        out.push(format!(
            "frame ending at present {}: wall {:.2} ms, GPU first to last stamp {}, measured {:.2} ms in {} calls; not measured: {} (heap full), {} not read back, {} out of order, {} of a recording never submitted; {} list(s) submitted with no call measured",
            s.present,
            s.wall.as_secs_f64() * 1e3,
            s.span.map_or("n/a (queues with different clocks)".into(), |ns| format!("{:.2} ms", ms(ns))),
            ms(s.ns),
            s.calls,
            s.unmeasured,
            s.pending,
            s.bad,
            s.dropped,
            s.bare
        ));
        out.push(format!(
            "frame ending at present {}: queues: direct {:.2} ms ({} calls, span {}), compute {:.2} ms ({} calls, span {}), cross-queue overlap {}",
            s.present,
            ms(s.direct_ns),
            s.direct_calls,
            fmt_span(s.direct_span),
            ms(s.compute_ns),
            s.compute_calls,
            fmt_span(s.compute_span),
            fmt_span(s.cross_queue_overlap),
        ));
        let subs: Vec<String> = s.submits.iter().enumerate().map(|(k, &(ty, lists, calls, ns))| format!("#{k} {} {lists} lists {calls} calls {:.3} ms", queue_name(ty), ms(ns))).collect();
        out.push(format!("frame ending at present {}: {} submit(s): {}", s.present, subs.len(), subs.join(" | ")));
    }
    let direct_total_ns: u64 = sums.iter().map(|s| s.direct_ns).sum();
    let direct_total_calls: u64 = sums.iter().map(|s| s.direct_calls).sum();
    let compute_total_ns: u64 = sums.iter().map(|s| s.compute_ns).sum();
    let compute_total_calls: u64 = sums.iter().map(|s| s.compute_calls).sum();
    out.push(format!(
        "per-queue average over {} frame(s): direct {:.2} ms/frame ({:.1} calls/frame), compute {:.2} ms/frame ({:.1} calls/frame), sum {:.2} ms/frame",
        frames.len(),
        ms(direct_total_ns) / n,
        direct_total_calls as f64 / n,
        ms(compute_total_ns) / n,
        compute_total_calls as f64 / n,
        ms(direct_total_ns + compute_total_ns) / n,
    ));
    let top = ranked(&totals, TOP);
    out.push(format!("the {} of {} programs with the most GPU time, ms per frame averaged over {} frame(s):", top.len(), totals.len(), frames.len()));
    for (i, (p, t)) in top.iter().enumerate() {
        let (mean, p50, p95, max) = total_stats_ns(t);
        let q = queue_label(t.direct_calls, t.compute_calls);
        out.push(format!(
            "{:>2}. {:>8.3} ms/frame  [{q}] {}: {} calls ({:.1}/frame), call mean {:.3} / p50 {:.3} / p95 {:.3} / max {:.3} ms ({})",
            i + 1,
            ms(t.ns) / n,
            program_text(p, wave),
            t.calls,
            t.calls as f64 / n,
            ms(mean),
            ms(p50),
            ms(p95),
            ms(max),
            size_text(p.kind, t.size, t.indirect)
        ));
    }
    out
}

#[cfg(test)]
mod tests;

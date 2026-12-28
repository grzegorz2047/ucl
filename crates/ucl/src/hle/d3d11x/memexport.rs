//! Xbox 360 memory export from vertex shaders of the ERA virtual GPU.
//!
//! These shaders write guest memory through typed views of all of it at u56 (bytes) and
//! u60 (dwords). On the host the views have buffers of their own, so the exported range
//! must match guest memory before the draw and is copied back after it. A stream constant
//! in the guest registers describes the range.
//!
//! Emulated titles repeat the same exports every frame. Once a source has written a range
//! several times without a change, its results are still read back and compared, but some
//! frames later, so the CPU doesn't wait for the GPU. If such a result does change the
//! range, guest memory gets it then, and all sources of the range have to wait again.
//!
//! An end-of-pipe write tells the title that the exports before it are in guest memory. Its
//! value waits in a queue until the GPU has finished their copies, and the title goes on.
//! The render thread lands finished copies at its next end-of-pipe write or flush. If it
//! stays away, the helper thread `ucl-eop-writes` does it.
//!
//! Each range also knows which draws did not change its data (`Range::seen`). Such a draw changes
//! nothing if it runs once more with the same inputs (see `unchanged`).
use super::constant_ring::vertex_registers;
use super::*;
use crate::hle::d3d11x_dxbc::{BYTE_SLOT, DWORD_SLOT, NOTE_SLOT};
use crate::hle::kernelx::process::enter_no_suspend;
use crate::hle::kernelx::{era32, memory_changes};
use std::thread::Thread;
use std::time::Duration;
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device5, ID3D11DeviceContext4, ID3D11Fence, D3D11_FENCE_FLAG_NONE,
};

const CS_GET_UAVS: usize = 106;
const OM_GET_TARGETS_AND_UAVS: usize = 90;
const MAX_RANGE: usize = 32 << 20;
/// Bytes of all remembered ranges together.
const BUDGET: usize = 64 << 20;
const OWN_BUDGET: usize = 32 << 20;
/// Export draws batched before forcing a synchronous flush.
const BATCH_LIMIT: u32 = 256;
/// Copies of one range that can be on their way. A new one may replace the newest, never the
/// oldest, so a value that waits for the oldest does not starve.
const MAX_COPIES: usize = 3;
const MAX_SEEN: usize = 256;
const MAX_QUEUED: usize = 1024;
/// How long the render thread has to stay away before the helper uses its context.
const RENDER_IDLE_US: u64 = 4000;
/// The same while a value waits for a compute output. The title may be reading it in a loop.
const VALUE_IDLE_US: u64 = 500;
/// Window within which repeated title flushes without an export copy or signal are joined.
const FLUSH_JOIN_US: u64 = 4000;
const HELPER_STEP: Duration = Duration::from_micros(500);
const D3D11_MAP_FLAG_DO_NOT_WAIT: u32 = 0x10_0000;
const DXGI_ERROR_WAS_STILL_DRAWING: HRESULT = 0x887A_000A_u32 as i32;

struct Target { va: usize, len: usize, buf: RetainedPc }

/// Global monotonic write generation stamped by `finish()` so distinct contexts
/// never collide when caching GPU-forwarded spans or raw buffer SRVs.
static WRITE_GEN: AtomicU64 = AtomicU64::new(1);
static OWN_COUNT: AtomicUsize = AtomicUsize::new(0);

/// A copy of a range on its way to guest memory.
struct Readback {
    buf: RetainedPc,
    /// Fence value that says when the GPU has finished the copy. 0: only `Map` can tell.
    fence: u64,
    /// `range_gen` of the first draw after the copy, 0 if there is none.
    next_gen: u64,
    /// `range_gen` of the last draw before the copy, 0 if something else may be in it.
    last: u64,
}

/// The value of an end-of-pipe write that waits for the exports before it.
struct QueuedValue {
    dst: usize,
    val: u64,
    is64: bool,
    /// Draws with a smaller `range_gen` came before the write.
    before: u64,
}

impl QueuedValue {
    fn len(&self) -> usize { if self.is64 { 8 } else { 4 } }

    fn overlaps(&self, lo: usize, hi: usize) -> bool { self.dst < hi && lo < self.dst + self.len() }

    unsafe fn writable(&self) -> bool {
        writable_cpu_prefix(self.dst as *const c_void, self.len()) >= self.len()
    }
}

unsafe fn write_value(dst: usize, val: u64, is64: bool) {
    // The exported bytes go first.
    std::sync::atomic::fence(Ordering::Release);
    if is64 {
        ptr::write_volatile(dst as *mut u64, val);
    } else {
        ptr::write_volatile(dst as *mut u32, val as u32);
    }
}

/// Tells which copies the GPU has finished without a call of `Map` for each of them.
struct Fence { ctx: ID3D11DeviceContext4, fence: ID3D11Fence, last: u64 }

impl Fence {
    /// `None` on a system without `ID3D11Fence`.
    unsafe fn new(dev: *mut c_void, inner: *mut c_void) -> Option<Fence> {
        let dev: ID3D11Device5 = ID3D11Device::from_raw_borrowed(&dev)?.cast().ok()?;
        let ctx: ID3D11DeviceContext4 = ID3D11DeviceContext::from_raw_borrowed(&inner)?.cast().ok()?;
        let mut fence: Option<ID3D11Fence> = None;
        dev.CreateFence(0, D3D11_FENCE_FLAG_NONE, &mut fence).ok()?;
        Some(Fence { ctx, fence: fence?, last: 0 })
    }

    unsafe fn signal(&mut self) -> Option<u64> {
        self.ctx.Signal(&self.fence, self.last + 1).ok()?;
        self.last += 1;
        Some(self.last)
    }
}

/// Extra state for a range backed by its own host buffer instead of `u56`/`u60`.
struct Own {
    uav: RetainedPc,
    stride: u32,
    aliases: Vec<usize>,
    map_epoch: u64,
    changes: u64,
}

impl Own {
    fn new(uav: RetainedPc, stride: u32, aliases: Vec<usize>, map_epoch: u64, changes: u64) -> Self {
        OWN_COUNT.fetch_add(1, Ordering::Release);
        Self { uav, stride, aliases, map_epoch, changes }
    }
    #[cfg(test)]
    fn test(aliases: Vec<usize>) -> Self { Self::new(RetainedPc(ptr::null_mut()), 4, aliases, 0, 0) }
}

impl Drop for Own {
    fn drop(&mut self) { OWN_COUNT.fetch_sub(1, Ordering::Release); }
}

/// One exported range. `data` is what guest memory and the host view held last, in guest order.
struct Range {
    dword: bool,
    lo: usize,
    va: [usize; 2],
    data: Vec<u8>,
    /// Value of `OVERWRITTEN` (0 for own ranges) for which the host view holds `data`.
    host: Option<u64>,
    buf: RetainedPc,
    /// Staging buffers without a copy in them.
    idle: Vec<RetainedPc>,
    /// Copies of a dirty range that are not in guest memory yet, the oldest first.
    copies: VecDeque<Readback>,
    /// Draws have written this range in `buf` and guest memory doesn't have all of it yet.
    dirty: bool,
    used: u64,
    /// Global write generation stamped by `finish()`.
    range_gen: u64,
    /// `range_gen` of the first draw whose result guest memory doesn't have.
    first_gen: u64,
    /// Draws (by `range_gen`) that leave `data` as it is if they run again: a copy made right after
    /// the draw landed completely and became `data`, which has not changed since.
    seen: VecDeque<u64>,
    /// A draw into the range is between `begin` and `finish`, so a copy may hold a part of it.
    open: bool,
    own: Option<Own>,
}

struct Inner {
    ctx: usize,
    inner: *mut c_void,
    owner_tid: u32,
    detached: bool,
    shader: bool,
    shader_id: usize,
    byte: Target,
    dword: Target,
    /// The buffer of the view at `NOTE_SLOT`.
    note: RetainedPc,
    ranges: Vec<Range>,
    dirty: usize,
    dirty_draws: u32,
    /// Fences of the title and what `WRITE_GEN` was then: draws with a smaller `range_gen` came
    /// before the fence. Only fences that dirty ranges may still hold back.
    fences: Vec<(u64, u64)>,
    flush_requested: bool,
    clock: u64,
    /// Counts what this context has published so a late older update is ignored.
    meta_seq: u64,
    /// Values in the order of the title. Empty if no range is dirty.
    queued: VecDeque<QueuedValue>,
    fence: Option<Fence>,
    fence_tried: bool,
    /// The helper has flushed the context since the last copy.
    submitted: bool,
    /// Another thread polls a fence, so the helper should not wait until the context is idle.
    asked: bool,
    /// Timestamp (`now_us`) of the last host `Flush` on this context.
    flushed_us: u64,
    /// A title `Flush` was left out within `FLUSH_JOIN_US` and has not been submitted yet.
    left_out: bool,
    /// When the render thread used the context last.
    used_us: u64,
    /// Set from `begin` to `finish` if the draw exports: the values of `OVERWRITTEN` for which
    /// the host views were made ready.
    drawing: Option<[u64; 2]>,
    /// Set by `begin` if the draw writes a range that isn't among its exports.
    missed: bool,
    /// Gives the helper the lock of the D3D11 context.
    multithread: Option<ID3D11Multithread>,
}

// SAFETY: Access to `Inner` (including its raw PC context pointer) is serialized by
// the per-context `Mutex<Inner>` and either `ID3D11Multithread` or owner-thread checks.
// `detach()` clears `inner` and `ranges` under the lock before `ctx_release` releases it.
unsafe impl Send for Inner {}

impl Inner {
    fn new(ctx: usize, inner: *mut c_void) -> Self {
        let none = || Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        Inner {
            ctx, inner, owner_tid: 0, detached: false, shader: false, shader_id: 0,
            byte: none(), dword: none(), note: RetainedPc(ptr::null_mut()), ranges: Vec::new(),
            dirty: 0, dirty_draws: 0, fences: Vec::new(), flush_requested: false, clock: 0,
            meta_seq: 0,
            queued: VecDeque::new(), fence: None, fence_tried: false, submitted: false, asked: false,
            flushed_us: 0, left_out: false, used_us: 0,
            drawing: None, missed: false, multithread: None,
        }
    }

    /// Index of the range that the draw `gen` would leave as it is, if guest memory and the host
    /// view hold its data and nothing on its way to guest memory can change that. `at`: where the
    /// range was.
    fn unchanged(&self, (at, gen): (usize, u64)) -> Option<usize> {
        let has = |r: &Range| r.has_seen(gen);
        let at = if self.ranges.get(at).is_some_and(has) { at } else { self.ranges.iter().position(has)? };
        let r = &self.ranges[at];
        let (lo, len) = (r.lo, r.data.len());
        let touches = |o: &Range| {
            o.clashes(lo, len, &r.va) || r.vas().any(|v| o.overlaps_va(v, len))
        };
        let good = !r.open
            && r.host == Some(r.epoch())
            && (self.dirty == 0 || !self.ranges.iter().any(|o| o.dirty && touches(o)))
            && !r.vas().any(|v| self.queued_in(v, v.saturating_add(len)))
            // Never a page watch: writes by the system don't end one.
            && holds_bytes(r.va[0], &r.data);
        good.then_some(at)
    }

    /// True if the helper may use the context. During a draw it must not: a title that changes
    /// the range then costs `host`, and with it the result of the draw.
    fn unused(&self, now: u64) -> bool {
        let waits = !self.queued.is_empty() && self.ranges.iter().any(|r| r.dirty && r.own.is_some());
        let idle = if waits { VALUE_IDLE_US } else { RENDER_IDLE_US };
        self.drawing.is_none() && (self.asked || now.saturating_sub(self.used_us) >= idle)
    }

    /// True between `begin_dispatch` and `finish_dispatch`.
    fn dispatching(&self) -> bool { self.ranges.iter().any(|r| r.open && r.own.is_some()) }

    /// True if a queued value belongs into `[lo, hi)`.
    fn queued_in(&self, lo: usize, hi: usize) -> bool {
        self.queued.iter().any(|w| w.overlaps(lo, hi))
    }

    /// Queues a value behind all exports so far. False if the queue is full or the page is not
    /// there yet: the write must not fault in the helper.
    unsafe fn enqueue(&mut self, dst: usize, val: u64, is64: bool) -> bool {
        let w = QueuedValue { dst, val, is64, before: WRITE_GEN.load(Ordering::Relaxed) };
        if self.queued.len() >= MAX_QUEUED || !w.writable() { return false; }
        self.queued.push_back(w);
        true
    }

    /// Gives the new copies the fence value that follows them.
    unsafe fn signal(&mut self) {
        self.submitted = false;
        let Some(value) = self.fence.as_mut().and_then(|f| f.signal()) else { return };
        for r in &mut self.ranges {
            for c in &mut r.copies {
                if c.fence == 0 { c.fence = value; }
            }
        }
    }

    /// Call it after ranges have become clean. Writes the values that waited only for these.
    /// Returns `true` if `dirty`, `fences`, `flush_requested`, or `queued` changed.
    unsafe fn settled(&mut self) -> bool {
        let mut changed = false;
        let dirty = self.ranges.iter().filter(|r| r.dirty).count();
        if dirty != self.dirty {
            self.dirty = dirty;
            changed = true;
        }
        if !self.ranges.iter().any(|r| r.dirty && r.own.is_none()) {
            self.dirty_draws = 0;
        }
        if self.dirty == 0 {
            if !self.fences.is_empty() {
                self.fences.clear();
                changed = true;
            }
            if self.flush_requested {
                self.flush_requested = false;
                changed = true;
            }
        }
        while let Some(w) = self.queued.front() {
            if self.ranges.iter().any(|r| r.dirty && r.first_gen < w.before) { return changed; }
            // The title may have freed the page in the meantime. Ask again before giving up, as
            // `tex_watch` can protect a page between its release and the check.
            if (0..3).any(|_| w.writable()) { write_value(w.dst, w.val, w.is64); }
            self.queued.pop_front();
            changed = true;
        }
        changed
    }

    /// The earliest fence that may still have to wait, 0 if there is none.
    fn dirty_fence(&self) -> u64 {
        self.fences.iter().map(|f| f.0).min().unwrap_or(0)
    }

    /// Remembers that `fence` covers the exports so far.
    unsafe fn add_fence(&mut self, fence: u64) {
        let Some(oldest) = self.ranges.iter().filter(|r| r.dirty).map(|r| r.first_gen).min() else { return };
        self.fences.retain(|&(_, before)| oldest < before);
        let now = WRITE_GEN.load(Ordering::Relaxed);
        // Without a draw in between the fence before it tells the same.
        if self.fences.iter().any(|&(f, before)| before == now && f <= fence) { return; }
        if self.fences.len() >= MAX_QUEUED { flush_dirty_inner(self, None, None, false, false); }
        if self.dirty != 0 { self.fences.push((fence, now)); }
    }

    /// Whether exports before `fence` are still on their way to guest memory, plus whether the
    /// poll mutated dirty/fence/queued state that must be republished to `DIRTY`. Never waits for
    /// the GPU. `None`: they need a flush, as no copy that has been started holds them.
    unsafe fn poll_fence(&mut self, fence: u64) -> Option<(bool, bool)> {
        if !MT_PROTECTED.load(Ordering::Acquire) { return None; }
        let before = self.fences.iter().filter(|f| f.0 <= fence).map(|f| f.1).max()?;
        // The context must not be used here during a draw. The thread can't be suspended during such
        // a dispatch, so that is over soon, and the next poll goes on.
        if self.drawing.is_some() {
            return self.dispatching().then(|| (self.ranges.iter().any(|r| r.dirty && r.first_gen < before), false));
        }
        let held = |g: &Inner| g.ranges.iter().any(|r| r.dirty && r.first_gen < before);
        let started = |r: &Range| r.copies.iter().any(|c| c.next_gen == 0 || c.next_gen >= before);
        // The render thread may be suspended inside a D3D11 call, which holds the lock of the
        // context. Another thread would wait for it here with `Inner` locked, so it leaves the
        // copies to the helper.
        let mine = self.owner_tid == 0 || self.owner_tid == cur_tid();
        let changed = if mine && held(self) { land_ready(self) } else { false };
        if !held(self) {
            self.fences.retain(|f| f.1 > before);
            return Some((false, true));
        }
        if self.ranges.iter().any(|r| r.dirty && r.first_gen < before && !started(r)) { return None; }
        if !mine {
            let helper = helper().filter(|_| self.multithread.is_some())?;
            self.asked = true;
            helper.unpark();
            return Some((true, changed));
        }
        // The title may do nothing but ask from now on.
        if !self.submitted {
            host_flush(self.inner);
            self.submitted = true;
            self.flushed_us = now_us();
            self.left_out = false;
        }
        Some((true, changed))
    }

    fn on_its_way(&self) -> bool {
        !self.queued.is_empty() || self.ranges.iter().any(|r| !r.copies.is_empty())
    }
}

pub(super) struct State(Option<Arc<Mutex<Inner>>>);

impl Default for State {
    fn default() -> Self {
        State(None)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.detach_inner();
    }
}

struct DirtyEntry {
    ctx: usize,
    owner_tid: u32,
    earliest_fence: u64,
    spans: Vec<(usize, usize)>,
    seq: u64,
    state: Arc<Mutex<Inner>>,
}

// Lock order (strictly acyclic):
// 1. `kernelx::process::enter_no_suspend()` — entered before `DIRTY`, any `Mutex<Inner>`,
//    or `WRITTEN`, dropped after all of them so `priority.rs` cannot suspend a lock holder.
// 2. Per-context `Mutex<Inner>` — NEVER hold across another `Inner`, `vertex_registers`,
//    `readable_cpu_prefix`, `overwritten_all`, or re-entrant calls.
// 3. `DIRTY` registry mutex — snapshot `Arc` entries or update. May be taken under `Inner`,
//    NEVER the other way round. A thread other than the render thread has to update it under
//    `Inner`, or it could remove an entry that a draw has made since.
// 4. Leaf locks: `WRITTEN`, `CE_UAV_SHADOWS` and the state of `tex_watch`. NEVER call D3D11 while holding one.
//
// D3D11 has a lock of its own per context. Threads take it under `Inner` with every call. The
// scheduler can suspend the render thread inside such a call, and only the title decides when it
// goes on. So the helper takes this lock first, while it holds nothing, and then only tries `Inner`.
static DIRTY: Mutex<Vec<DirtyEntry>> = Mutex::new(Vec::new());
static DIRTY_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(super) fn dirty_count() -> usize {
    DIRTY_COUNT.load(Ordering::Relaxed)
}
static DIRTY_LO: AtomicUsize = AtomicUsize::new(usize::MAX);
static DIRTY_HI: AtomicUsize = AtomicUsize::new(0);
static MT_PROTECTED: AtomicBool = AtomicBool::new(false);

pub(super) fn set_multithread_protected(protected: bool) {
    MT_PROTECTED.store(protected, Ordering::Release);
}

#[inline]
fn cur_tid() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn can_touch_inner(owner_tid: u32, tid: u32) -> bool {
    MT_PROTECTED.load(Ordering::Acquire) || owner_tid == 0 || owner_tid == tid
}

fn refresh_dirty_bounds(reg: &[DirtyEntry]) {
    let (mut lo, mut hi) = (usize::MAX, 0usize);
    for e in reg {
        for &(s_lo, s_hi) in &e.spans {
            if s_lo < s_hi {
                lo = lo.min(s_lo);
                hi = hi.max(s_hi);
            }
        }
    }
    DIRTY_LO.store(lo, Ordering::Release);
    DIRTY_HI.store(hi, Ordering::Release);
}

fn unregister_arc(arc: &Arc<Mutex<Inner>>) {
    let mut reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    reg.retain(|e| !Arc::ptr_eq(&e.state, arc));
    refresh_dirty_bounds(&reg);
    DIRTY_COUNT.store(reg.len(), Ordering::Release);
}

fn sync_dirty_entry(
    arc: &Arc<Mutex<Inner>>, meta: (usize, u32, u64, bool, bool, Vec<(usize, usize)>, u64),
) {
    let (ctx, owner_tid, earliest_fence, has_dirty, detached, spans, seq) = meta;
    let mut reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    if reg.iter().any(|e| Arc::ptr_eq(&e.state, arc) && e.seq > seq) {
        return;
    }
    if !has_dirty || detached {
        reg.retain(|e| !Arc::ptr_eq(&e.state, arc));
    } else if let Some(entry) = reg.iter_mut().find(|e| Arc::ptr_eq(&e.state, arc)) {
        entry.ctx = ctx;
        entry.owner_tid = owner_tid;
        entry.earliest_fence = earliest_fence;
        entry.spans = spans;
        entry.seq = seq;
    } else {
        reg.push(DirtyEntry { ctx, owner_tid, earliest_fence, spans, seq, state: Arc::clone(arc) });
    }
    refresh_dirty_bounds(&reg);
    DIRTY_COUNT.store(reg.len(), Ordering::Release);
}

struct DirtySnap {
    state: Arc<Mutex<Inner>>,
    ctx: usize,
    owner_tid: u32,
    earliest_fence: u64,
    seq: u64,
}

enum DirtySnapshot {
    Empty,
    One(DirtySnap),
    Many(Vec<DirtySnap>),
}

impl DirtySnapshot {
    fn push(&mut self, item: DirtySnap) {
        match self {
            Self::Empty => *self = Self::One(item),
            Self::One(_) => {
                let Self::One(first) = std::mem::replace(self, Self::Empty) else { unreachable!() };
                *self = Self::Many(vec![first, item]);
            }
            Self::Many(items) => items.push(item),
        }
    }
}

struct DirtySnapshotIter {
    one: Option<DirtySnap>,
    many: std::vec::IntoIter<DirtySnap>,
}

impl Iterator for DirtySnapshotIter {
    type Item = DirtySnap;

    fn next(&mut self) -> Option<Self::Item> {
        self.one.take().or_else(|| self.many.next())
    }
}

impl IntoIterator for DirtySnapshot {
    type Item = DirtySnap;
    type IntoIter = DirtySnapshotIter;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Empty => DirtySnapshotIter { one: None, many: Vec::new().into_iter() },
            Self::One(item) => DirtySnapshotIter { one: Some(item), many: Vec::new().into_iter() },
            Self::Many(items) => DirtySnapshotIter { one: None, many: items.into_iter() },
        }
    }
}

#[cfg(test)]
static TEST_SNAP_INLINE: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TEST_SNAP_SPILLED: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TEST_POLL_SYNC_SKIPPED: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TEST_POLL_SYNC_FULL: AtomicUsize = AtomicUsize::new(0);

fn snapshot_dirty_entries(filter_fence: Option<u64>) -> DirtySnapshot {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return DirtySnapshot::Empty; }
    let mut snap = DirtySnapshot::Empty;
    let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    for e in reg.iter() {
        if filter_fence.is_none_or(|f| e.earliest_fence != 0 && e.earliest_fence <= f) {
            snap.push(DirtySnap {
                state: Arc::clone(&e.state),
                ctx: e.ctx,
                owner_tid: e.owner_tid,
                earliest_fence: e.earliest_fence,
                seq: e.seq,
            });
        }
    }
    drop(reg);
    #[cfg(test)]
    match &snap {
        DirtySnapshot::Empty => {}
        DirtySnapshot::One(_) => { TEST_SNAP_INLINE.fetch_add(1, Ordering::Relaxed); }
        DirtySnapshot::Many(_) => { TEST_SNAP_SPILLED.fetch_add(1, Ordering::Relaxed); }
    }
    snap
}

fn snapshot_dirty(filter_fence: Option<u64>) -> Vec<Arc<Mutex<Inner>>> {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return Vec::new(); }
    let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    reg.iter()
        .filter(|e| filter_fence.is_none_or(|f| e.earliest_fence != 0 && e.earliest_fence <= f))
        .map(|e| Arc::clone(&e.state))
        .collect()
}

fn entry_meta(g: &mut Inner) -> (usize, u32, u64, bool, bool, Vec<(usize, usize)>, u64) {
    let mut spans = Vec::new();
    if g.dirty != 0 {
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for r in &g.ranges {
            if !r.dirty || r.own.is_some() { continue; }
            for base in r.vas() {
                lo = lo.min(base);
                hi = hi.max(base.saturating_add(r.data.len()));
            }
        }
        if lo < hi { spans.push((lo, hi)); }
        // A read of a value that still waits has to find this context too.
        let mut values: Vec<_> = g.queued.iter().map(|w| (w.dst, w.dst + w.len())).collect();
        values.sort_unstable();
        values.dedup_by(|next, last| {
            let near = next.0 <= last.1.saturating_add(4096);
            if near { last.1 = last.1.max(next.1); }
            near
        });
        spans.extend(values);
        for r in &g.ranges {
            if !r.dirty || r.own.is_none() { continue; }
            for base in r.vas() {
                let end = base.saturating_add(r.data.len());
                if base < end { spans.push((base, end)); }
            }
        }
    }
    g.meta_seq = g.meta_seq.wrapping_add(1);
    (g.ctx, g.owner_tid, g.dirty_fence(), g.dirty != 0, g.detached, spans, g.meta_seq)
}

impl State {
    fn get(&self) -> Option<Arc<Mutex<Inner>>> {
        self.0.as_ref().map(Arc::clone)
    }

    fn ensure(&mut self, ctx: usize, inner: *mut c_void) -> Arc<Mutex<Inner>> {
        if let Some(arc) = &self.0 {
            return Arc::clone(arc);
        }
        let arc = Arc::new(Mutex::new(Inner::new(ctx, inner)));
        self.0 = Some(Arc::clone(&arc));
        arc
    }

    fn detach_inner(&mut self) {
        let Some(arc) = self.0.take() else { return };
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        unregister_arc(&arc);
        let bufs = [g.byte.buf.as_ptr(), g.dword.buf.as_ptr(), g.note.as_ptr()];
        for (idx, buf) in bufs.into_iter().enumerate() {
            if !buf.is_null() {
                let _ = VIEWS[idx].compare_exchange(
                    buf as usize, 0, Ordering::Release, Ordering::Relaxed,
                );
            }
        }
        g.byte = Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        g.dword = Target { va: 0, len: 0, buf: RetainedPc(ptr::null_mut()) };
        g.note = RetainedPc(ptr::null_mut());
        // The title has flushed these exports and may read them after the release.
        if can_touch_inner(g.owner_tid, cur_tid()) {
            if g.on_its_way() || g.ranges.iter().any(|r| r.dirty && r.own.is_some()) {
                unsafe { flush_dirty_inner(&mut g, None, None, false, false); }
            }
            if g.left_out {
                unsafe { host_flush(g.inner); }
                g.submitted = true;
                g.flushed_us = now_us();
                g.left_out = false;
            }
        }
        g.detached = true;
        g.inner = ptr::null_mut();
        g.fence = None;
        g.multithread = None;
        g.drawing = None;
        g.ranges.clear();
        unsafe { g.settled(); }
    }
}

/// Detaches export state and nulls PC `inner` before `ctx_release` releases it.
pub(super) unsafe fn detach(this: *mut c_void) {
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return;
    }
    (*(this as *mut D3D11ContextXV2Obj)).mem_export.detach_inner();
}

unsafe fn state_arc(this: *mut c_void, create: bool) -> Option<Arc<Mutex<Inner>>> {
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return None;
    }
    let v2 = &mut *(this as *mut D3D11ContextXV2Obj);
    if create {
        Some(v2.mem_export.ensure(this as usize, ctx_inner(this)))
    } else {
        v2.mem_export.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stream { base: usize, start: usize, count: usize, size: usize }

impl Stream {
    /// Stream constants keep the address behind a 01 tag and biased floats in y and w.
    fn decode(w: [u32; 4]) -> Option<Stream> {
        if w[0] >> 30 != 1 || w[1] >> 24 != 0x4b || w[3] >> 23 != 0x96 { return None; }
        let size = match (w[2] >> 8) & 0x3f {
            2 => 1,
            6 | 7 | 14 | 25 | 31 | 36 => 4,
            26 | 32 | 37 => 8,
            38 => 16,
            _ => return None,
        };
        let (start, count) = ((w[1] & 0xff_ffff) as usize, (w[3] & 0x7f_ffff) as usize);
        (start < count).then_some(Stream { base: (w[0] << 2) as usize, start, count, size })
    }

    fn range(&self) -> (usize, usize) {
        let lo = self.base + self.start * self.size;
        (lo & !3, (self.base + self.count * self.size).next_multiple_of(4))
    }
}

/// True if the shader declares one of the export views.
fn declared(blob: &[u8]) -> bool {
    let rd = |o: usize| blob.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let diag = d3d11_diag_enabled();
    let mut uav_ops: Vec<(u32, u32, u32)> = Vec::new();
    let mut found = false;
    let mut scan = || -> Option<()> {
        if rd(0)? != u32::from_le_bytes(*b"DXBC") { return None; }
        for i in 0..rd(28)?.min(64) as usize {
            let c = rd(32 + 4 * i)? as usize;
            let tag = rd(c)?.to_le_bytes();
            if &tag != b"SHEX" && &tag != b"SHDR" { continue; }
            let end = rd(c + 12)? as usize;
            let mut at = 2usize;
            while at < end {
                let op = rd(c + 8 + 4 * at)?;
                let len = if op & 0x7ff == 0x35 { rd(c + 12 + 4 * at)? } else { (op >> 24) & 0x7f };
                if len == 0 { return None; }
                // dcl_uav_typed, _raw, _structured
                if (0x9c..=0x9e).contains(&(op & 0x7ff)) {
                    let op_tok1 = rd(c + 12 + 4 * at).unwrap_or(0);
                    let reg = rd(c + 16 + 4 * at)?;
                    if diag { uav_ops.push((op & 0x7ff, op_tok1, reg)); }
                    if matches!(reg, BYTE_SLOT | DWORD_SLOT) {
                        found = true;
                        if !diag { return Some(()); }
                    }
                }
                at += len as usize;
            }
        }
        Some(())
    };
    let _ = scan();
    if diag && !uav_ops.is_empty() {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 16 {
            crate::xlog_info!("d3d11x: DIAG memexport::declared(len={}) hit={found} uav_ops={uav_ops:#x?}", blob.len());
        }
    }
    found
}

pub(super) unsafe fn declared_raw(bc: *const c_void, len: usize) -> bool {
    !bc.is_null() && len >= 32 && declared(std::slice::from_raw_parts(bc.cast(), len))
}

unsafe fn flush_dirty_inner(
    g: &mut Inner,
    range: Option<(usize, usize)>,
    buf_filter: Option<*mut c_void>,
    drop_only: bool,
    views_only: bool,
) {
    if g.inner.is_null() {
        g.ranges.clear();
        g.settled();
        return;
    }
    let host_ok = |r: &Range| r.host == Some(r.epoch());
    let inner = g.inner;
    let wanted = |r: &Range| {
        r.dirty
            && (!views_only || r.own.is_none())
            && buf_filter.is_none_or(|buf| r.buf.as_ptr() == buf)
            && range.is_none_or(|(lo, hi)| {
                r.vas().any(|v| v < hi && lo < v.saturating_add(r.data.len()))
            })
    };
    if !g.ranges.iter().any(wanted) { return; }
    // Copy every dirty range before the first `Map` so one GPU wait covers all of them.
    if !drop_only {
        let mut any_copied = false;
        let mut others = false;
        for r in g.ranges.iter_mut().filter(|r| r.dirty && (!views_only || r.own.is_none()) && host_ok(r)) {
            if r.fetch(inner) {
                any_copied = true;
                others |= !wanted(r);
            }
        }
        if any_copied { g.submitted = false; }
        if others { g.signal(); }
    }
    for r in g.ranges.iter_mut() {
        if !wanted(r) { continue; }
        r.dirty = false;
        if !drop_only && host_ok(r) {
            r.take(inner);
        } else {
            r.host = None;
            r.discard();
        }
    }
    g.settled();
}

/// Writes the copies that the GPU has finished to guest memory, and then the values that waited
/// only for these. Never waits for the GPU, unless the title has changed a range in between.
/// Returns `true` if any stale range was discarded, any copy was popped/settled, or `settled` changed state.
unsafe fn land_ready(g: &mut Inner) -> bool {
    if g.inner.is_null() || g.dirty == 0 { return false; }
    let inner = g.inner;
    // `u64::MAX` after the loss of the device. `Map` fails then, and nothing waits any longer.
    let done = g.fence.as_ref().map_or(0, |f| f.fence.GetCompletedValue());
    let mut settled = false;
    let mut changed = false;
    for r in g.ranges.iter_mut().filter(|r| r.dirty) {
        let host_now = Some(r.epoch());
        if r.host != host_now {
            r.dirty = false;
            r.host = None;
            r.discard();
            changed = true;
            continue;
        }
        while let Some(c) = r.copies.front() {
            if c.fence > done { break; }
            if r.own.is_some()
                && r.copies.get(1).is_some_and(|n| n.fence != 0 && n.fence <= done)
            {
                if let Some(old) = r.copies.pop_front() {
                    r.idle.push(old.buf);
                    changed = true;
                }
                continue;
            }
            let (staging, last) = (c.buf.as_ptr(), c.last);
            if !r.land(inner, staging, D3D11_MAP_FLAG_DO_NOT_WAIT, last) { break; }
            let Some(c) = r.copies.pop_front() else { break };
            changed = true;
            r.idle.push(c.buf);
            r.dirty = c.next_gen != 0;
            r.first_gen = c.next_gen;
            if r.dirty && r.host.is_none() {
                // The title has changed the range since the draw. Land the later draws now, as
                // a range without `host` loses its results.
                r.host = host_now;
                r.settle(inner);
                settled = true;
            }
        }
    }
    if settled { g.submitted = false; }
    changed |= g.settled();
    changed
}

/// Starts to read back all dirty ranges. False if there is no staging buffer for one of them, or
/// if the helper could not lock the context.
unsafe fn fetch_dirty(g: &mut Inner, v2: &D3D11ContextXV2Obj) -> bool {
    if g.multithread.is_none() {
        g.multithread = ID3D11DeviceContext::from_raw_borrowed(&g.inner).and_then(|c| c.cast().ok());
        if g.multithread.is_none() { return false; }
    }
    if !g.fence_tried {
        g.fence_tried = true;
        g.fence = Fence::new(unwrap_pc_device(v2.dev_wrapper), g.inner);
    }
    let inner = g.inner;
    let mut copied = false;
    for r in g.ranges.iter_mut().filter(|r| r.dirty && !r.fetched()) {
        if r.host != Some(r.epoch()) { continue; }
        if r.idle.is_empty() && r.copies.len() < MAX_COPIES {
            let Some(staging) = new_staging(v2, r.data.len()) else {
                if copied { g.submitted = false; }
                return false;
            };
            r.idle.push(staging);
        }
        copied |= r.fetch(inner);
    }
    if copied { g.signal(); }
    true
}

fn now_us() -> u64 {
    (crate::log::uptime() * 1e6) as u64
}

/// The thread that lands copies while the render thread sleeps, waits or has ended. The
/// context is multithread protected then. `None` if the thread could not start.
fn helper() -> Option<&'static Thread> {
    static HELPER: OnceLock<Option<Thread>> = OnceLock::new();
    HELPER
        .get_or_init(|| {
            // The tests call `land_idle` themselves.
            if cfg!(test) { return Some(std::thread::current()); }
            let started = std::thread::Builder::new().name("ucl-eop-writes".into()).spawn(run_helper);
            started.ok().map(|h| h.thread().clone())
        })
        .as_ref()
}

fn run_helper() {
    loop {
        std::thread::park();
        loop {
            std::thread::sleep(HELPER_STEP);
            if !unsafe { land_idle(now_us()) } { break; }
        }
    }
}

/// Holds the lock that D3D11 takes in every call on a context.
struct ContextLock(ID3D11Multithread);

impl ContextLock {
    unsafe fn enter(multithread: ID3D11Multithread) -> ContextLock {
        multithread.Enter();
        ContextLock(multithread)
    }
}

impl Drop for ContextLock {
    fn drop(&mut self) {
        unsafe { self.0.Leave(); }
    }
}

/// One round of the helper. False if nothing is on its way.
unsafe fn land_idle(now: u64) -> bool {
    let mut waiting = false;
    let dirty = {
        let _no_suspend = enter_no_suspend();
        snapshot_dirty(None)
    };
    for arc in dirty {
        let multithread = {
            let _no_suspend = enter_no_suspend();
            let g = arc.lock().unwrap_or_else(|e| e.into_inner());
            if !g.on_its_way() { continue; }
            if !g.unused(now) {
                waiting = true;
                continue;
            }
            g.multithread.clone()
        };
        // Without it no value is queued, and the copies can wait for the next flush.
        let Some(multithread) = multithread else { continue };
        // This can take long, so no other lock may be held here.
        let _context = ContextLock::enter(multithread);
        let _no_suspend = enter_no_suspend();
        let mut g = match arc.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            // Its owner may need the context.
            Err(std::sync::TryLockError::WouldBlock) => {
                waiting = true;
                continue;
            }
        };
        // The render thread may be back by now.
        if g.unused(now) {
            g.asked = false;
            land_ready(&mut g);
            // The GPU may not have got the copies yet, if the title only waits for the value.
            if g.on_its_way() && !g.submitted {
                g.submitted = true;
                g.flushed_us = now_us();
                g.left_out = false;
                if let Some(ctx) = ID3D11DeviceContext::from_raw_borrowed(&g.inner) { ctx.Flush(); }
            }
            sync_dirty_entry(&arc, entry_meta(&mut g));
        }
        waiting |= g.on_its_way();
    }
    waiting
}

/// Starts to read back the exports so far and queues `value` behind them, without waiting for
/// the GPU. False if the caller has to flush and to write the value.
unsafe fn defer(this: *mut c_void, value: Option<(usize, u64, bool)>) -> bool {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return value.is_none(); }
    let Some(arc) = state_arc(this, false) else { return false };
    if !MT_PROTECTED.load(Ordering::Acquire) { return false; }
    let Some(helper) = helper() else { return false };
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let _no_suspend = enter_no_suspend();
    let deferred = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread presents during a draw. `finish` still needs `drawing`, and a flush keeps it.
        if g.drawing.is_some() && g.owner_tid != cur_tid() {
            if value.is_some() || !g.dispatching() { return false; }
            let started = fetch_dirty(&mut g, v2);
            sync_dirty_entry(&arc, entry_meta(&mut g));
            if started { helper.unpark(); }
            return started;
        }
        g.used_us = now_us();
        g.drawing = None;
        land_ready(&mut g);
        let deferred = if g.dirty == 0 {
            value.is_none()
        } else {
            fetch_dirty(&mut g, v2) && value.is_none_or(|(dst, val, is64)| g.enqueue(dst, val, is64))
        };
        sync_dirty_entry(&arc, entry_meta(&mut g));
        deferred
    };
    if deferred { helper.unpark(); }
    deferred
}

/// Writes the value of an end-of-pipe event once the exports before it are in guest memory.
pub(super) unsafe fn write_eop(this: *mut c_void, dst: usize, val: u64, is64: bool) {
    if defer(this, (dst != 0).then_some((dst, val, is64))) { return; }
    flush_all(this);
    if dst == 0 { return; }
    // Another context may have queued an older value for this address.
    before_cpu_read(dst, if is64 { 8 } else { 4 });
    write_value(dst, val, is64);
}

/// What the newest value that this context has queued for the 4 bytes at `address` leaves there.
/// `None` if there is none or if it covers only a part of them.
pub(super) unsafe fn queued_word(this: *mut c_void, address: usize) -> Option<u32> {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return None; }
    let end = address.checked_add(4)?;
    let arc = state_arc(this, false)?;
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    let w = g.queued.iter().rev().find(|w| w.overlaps(address, end))?;
    // 4 is the upper half of a 64-bit value.
    let at = address.checked_sub(w.dst)?;
    if at + 4 > w.len() { return None; }
    Some((w.val >> (8 * at)) as u32)
}

/// Call it when the title flushes the context or presents a frame. The exports land later.
pub(super) unsafe fn flushed(this: *mut c_void) {
    if !defer(this, None) { flush_all(this); }
}

/// Call it before a predicate is set, as the GPU may skip a copy after that.
pub(super) unsafe fn before_predicate(this: *mut c_void) {
    if OWN_COUNT.load(Ordering::Acquire) != 0 { flushed(this); }
}

unsafe fn host_flush(inner: *mut c_void) {
    if !inner.is_null() {
        let f: unsafe extern "system" fn(*mut c_void) = std::mem::transmute(pc_slot(inner, 111));
        f(inner);
    }
}

/// Submits host work on `this`. Title flushes (`title == true`) within `FLUSH_JOIN_US` of the
/// previous host flush are joined when no export copy or fence signal happened since. Non-title
/// callers (`title == false`) only submit a left-out flush before a nonblocking poll.
pub(super) unsafe fn submit(this: *mut c_void, title: bool) {
    if !MT_PROTECTED.load(Ordering::Acquire) {
        if title { host_flush(ctx_inner(this)); }
        return;
    }
    let Some(arc) = state_arc(this, false) else {
        if title { host_flush(ctx_inner(this)); }
        return;
    };
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    if g.detached {
        drop(g);
        if title { host_flush(ctx_inner(this)); }
        return;
    }
    let now = now_us();
    if title {
        g.used_us = now;
        if g.submitted && now.saturating_sub(g.flushed_us) < FLUSH_JOIN_US {
            g.left_out = true;
            return;
        }
        host_flush(g.inner);
        g.submitted = true;
        g.flushed_us = now;
        g.left_out = false;
    } else if g.left_out {
        host_flush(g.inner);
        g.submitted = true;
        g.flushed_us = now;
        g.left_out = false;
    }
}

/// Follows the vertex shader of an ABI v2 context.
pub(super) unsafe fn shader(this: *mut c_void, shd: *mut c_void) {
    let Some(arc) = state_arc(this, true) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return; }
        g.owner_tid = tid;
        if g.flush_requested && g.dirty != 0 {
            flush_dirty_inner(&mut g, None, None, false, false);
        }
        g.shader = child_kind_of(shd) == Some(ChildKind::State)
            && (*(shd as *const D3D11ChildObj)).mem_export != 0;
        g.shader_id = shd as usize;
        entry_meta(&mut g)
    };
    sync_dirty_entry(&arc, meta);
}

/// Follows the export views of an immediate context.
pub(super) unsafe fn bind(this: *mut c_void, start: u32, num: u32, views: *const *mut c_void) {
    if views.is_null() || num > 64 { return; }
    let Some(arc) = state_arc(this, true) else { return };
    let tid = cur_tid();
    let mut changed = [false; 2];
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return; }
        g.owner_tid = tid;
        if g.flush_requested && g.dirty != 0 {
            flush_dirty_inner(&mut g, None, None, false, false);
        }
        for i in 0..num {
            let slot = start.wrapping_add(i);
            let is_dword = slot == DWORD_SLOT;
            if !matches!(slot, BYTE_SLOT | DWORD_SLOT | NOTE_SLOT) { continue; }
            let view = *views.add(i as usize);
            let (mut va, mut buf) = (0, ptr::null_mut());
            if child_kind_of(view) == Some(ChildKind::View) {
                let child = &*(view as *const D3D11ChildObj);
                let res = child.xbox_data[0] as usize as *mut c_void;
                if child_kind_of(res) == Some(ChildKind::Resource) {
                    va = child.placement_va as usize;
                    buf = unwrap_pc_child(res);
                }
            }
            if slot == NOTE_SLOT {
                if g.note.as_ptr() != buf {
                    VIEWS[2].store(buf as usize, Ordering::Release);
                    WRITES.fetch_add(1, Ordering::Release);
                    g.note = RetainedPc::from_raw(buf);
                }
                continue;
            }
            let (old_va, old_buf) = {
                let target = if is_dword { &g.dword } else { &g.byte };
                (target.va, target.buf.as_ptr())
            };
            if old_va != va || old_buf != buf {
                if g.dirty != 0 && !old_buf.is_null() {
                    flush_dirty_inner(&mut g, None, Some(old_buf), false, true);
                }
                let mut d = D3D11_BUFFER_DESC::default();
                if !buf.is_null() {
                    let get: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
                        std::mem::transmute(pc_slot(buf, 10));
                    get(buf, &mut d);
                }
                VIEWS[usize::from(is_dword)].store(buf as usize, Ordering::Release);
                let target = if is_dword { &mut g.dword } else { &mut g.byte };
                *target = Target { va, len: d.ByteWidth as usize, buf: RetainedPc::from_raw(buf) };
                changed[usize::from(is_dword)] = true;
            }
        }
        entry_meta(&mut g)
    };
    sync_dirty_entry(&arc, meta);
    for (i, &c) in changed.iter().enumerate() {
        if c { OVERWRITTEN[i].fetch_add(1, Ordering::Release); }
    }
}

/// Exported ranges with the number of the last write.
static WRITTEN: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());
const WRITTEN_CAP: usize = 256;

fn note(list: &mut Vec<(usize, usize, u64)>, lo: usize, hi: usize) -> bool {
    let next = list.iter().map(|e| e.2).max().unwrap_or(0) + 1;
    let full = list.len() >= WRITTEN_CAP;
    match list.iter_mut().find(|e| (e.0, e.1) == (lo, hi)) {
        Some(e) => e.2 = next,
        None if full => { list.clear(); return false; }
        None => list.push((lo, hi, next)),
    }
    true
}

/// Generation of the CPU copy of a guest range. It changes when an export writes the range,
/// and unlike `CE_UAV_READBACK_GEN` it leaves every other cached texture alone.
pub(super) fn generation(va: usize, len: usize) -> u64 {
    let _no_suspend = enter_no_suspend();
    let last = WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|e| va < e.1 && e.0 < va.saturating_add(len))
        .map(|e| e.2)
        .max();
    CE_UAV_READBACK_GEN.load(Ordering::Acquire).wrapping_add(last.unwrap_or(0))
}

/// Currently bound host export buffers (`[0]` = byte view `u56`, `[1]` = dword view `u60`) and
/// `[2]` = the one of the notes at `u61`.
/// Assumes a single immediate context binds export views; if a second context ever bound
/// `u56`/`u60`, `VIEWS` tracks only the most recent binding. `detach_inner` clears matching
/// entries via `compare_exchange`, keeping overwrite/dispatch checks lock-free.
static VIEWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// Per-view counters (`[0]` = byte view `u56`, `[1]` = dword view `u60`) of events after which
/// that host view may differ from the remembered data. Keeping one counter per view ensures
/// rebinding or overwriting one view never invalidates dirty ranges belonging to the other view.
static OVERWRITTEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Counts the writes to the buffers in `VIEWS` that aren't exports.
static WRITES: AtomicU64 = AtomicU64::new(0);

/// Another number whenever something but an export may have written the buffers of the views. What
/// a draw did before says nothing about the next one then.
pub(super) fn other_writes() -> u64 { WRITES.load(Ordering::Acquire) }

#[inline]
fn overwritten_epoch(dword: bool) -> u64 {
    OVERWRITTEN[usize::from(dword)].load(Ordering::Acquire)
}

fn settle_or_drop_for_overwrite(buf_filter: Option<*mut c_void>) {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return; }
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    for arc in snapshot_dirty(None) {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.dirty != 0 {
            let drop_only = !can_touch_inner(g.owner_tid, tid);
            unsafe { flush_dirty_inner(&mut g, None, buf_filter, drop_only, true); }
        }
        sync_dirty_entry(&arc, entry_meta(&mut g));
    }
}

/// Call it when anything but an export has written a host buffer.
#[inline]
pub(super) fn overwritten(pc_buf: *mut c_void) {
    super::placement_uavs::overwritten(pc_buf);
    end_results(pc_buf);
}

/// As `overwritten`. For each view with this buffer it returns what `OVERWRITTEN` was before.
fn end_results(pc_buf: *mut c_void) -> [Option<u64>; 2] {
    let addr = pc_buf as usize;
    super::constant_ring::overwritten(addr);
    let hit = VIEWS.each_ref().map(|v| addr != 0 && v.load(Ordering::Acquire) == addr);
    if hit == [false; 3] { return [None; 2]; }
    settle_or_drop_for_overwrite(Some(pc_buf));
    WRITES.fetch_add(1, Ordering::Release);
    [0, 1].map(|i| hit[i].then(|| OVERWRITTEN[i].fetch_add(1, Ordering::Release)))
}

/// Makes the results in both views void, so all of them have to land first.
pub(super) fn overwritten_all() {
    super::constant_ring::overwritten(super::constant_ring::ALL);
    settle_or_drop_for_overwrite(None);
    WRITES.fetch_add(1, Ordering::Release);
    OVERWRITTEN[0].fetch_add(1, Ordering::Release);
    OVERWRITTEN[1].fetch_add(1, Ordering::Release);
}

/// True if a write through some view can matter.
fn views_matter() -> bool {
    super::constant_ring::writable() || VIEWS.iter().any(|v| v.load(Ordering::Acquire) != 0)
}

pub(super) unsafe fn overwritten_view(pc_view: *mut c_void) {
    if pc_view.is_null() || !views_matter() { return; }
    end_results(resource_of(pc_view).as_ptr());
}

unsafe fn resource_of(pc_view: *mut c_void) -> RetainedPc {
    let get: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) = std::mem::transmute(pc_slot(pc_view, 7));
    let mut res = RetainedPc(ptr::null_mut());
    get(pc_view, &mut res.0);
    res
}

unsafe fn compute_views(inner: *mut c_void) -> [RetainedPc; 64] {
    let get: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) = std::mem::transmute(pc_slot(inner, CS_GET_UAVS));
    let mut views = [ptr::null_mut::<c_void>(); 64];
    get(inner, 0, views.len() as u32, views.as_mut_ptr());
    views.map(RetainedPc)
}

unsafe fn invalidate_own(
    arc: &Arc<Mutex<Inner>>, inner: *mut c_void, views: &[RetainedPc; 64], cands: &[*mut c_void], mask: u16,
) {
    let hit: Vec<_> = views.iter().enumerate()
        .filter(|(s, v)| (mask == 0 || *s >= 8 || (mask & (1u16 << s)) != 0) && !v.as_ptr().is_null())
        .map(|(_, v)| resource_of(v.as_ptr()).as_ptr())
        .filter(|res| cands.contains(res)).collect();
    if hit.is_empty() { return; }
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = false;
        for r in &mut g.ranges {
            if r.own.is_some() && !r.open && hit.contains(&r.buf.as_ptr()) {
                if r.dirty { r.settle(inner); }
                r.host = None; r.range_gen = 0; r.seen.clear();
                changed = true;
            }
        }
        if !changed { return; }
        g.settled();
        entry_meta(&mut g)
    };
    sync_dirty_entry(arc, meta);
}

fn own_candidates(g: &Inner) -> Vec<*mut c_void> {
    g.ranges.iter()
        .filter(|r| r.own.is_some() && !r.open && (r.dirty || r.host.is_some() || r.range_gen != 0))
        .map(|r| r.buf.as_ptr()).collect()
}

/// Call it before a dispatch. View exports land first only if it can write their buffer;
/// bound own buffers that are not open for this dispatch are settled and invalidated.
pub(super) unsafe fn before_dispatch(this: *mut c_void, inner: *mut c_void) {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 && OWN_COUNT.load(Ordering::Acquire) == 0 { return; }
    let Some(arc) = state_arc(this, false) else { return };
    let (dirty_views, own_cands): (Vec<_>, Vec<_>) = {
        let _no_suspend = enter_no_suspend();
        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
        (g.ranges.iter().filter(|r| r.dirty && r.own.is_none()).map(|r| r.buf.as_ptr()).collect(), own_candidates(&g))
    };
    if dirty_views.is_empty() && own_cands.is_empty() { return; }
    let views = compute_views(inner);
    if !dirty_views.is_empty()
        && views.iter().any(|v| !v.as_ptr().is_null() && dirty_views.contains(&resource_of(v.as_ptr()).as_ptr()))
    {
        flush_context(this, true);
    }
    if !own_cands.is_empty() {
        let mask = if (*(this as *const D3D11ContextXObj)).abi_v2 == 1 { (*(this as *const D3D11ContextXV2Obj)).cs_uav_mask } else { 0 };
        invalidate_own(&arc, inner, &views, &own_cands, mask);
    }
}

/// Call it after a dispatch, which can write the same buffers.
pub(super) unsafe fn dispatched(inner: *mut c_void) {
    if !views_matter() { return; }
    for v in compute_views(inner) { overwritten_view(v.as_ptr()); }
}

/// Call it before a draw that can write the views at `slots` (a bit for each) in a way that isn't
/// followed. The exports so far in the buffers of these views land first.
unsafe fn before_other_writes(inner: *mut c_void, slots: u64) {
    if slots == 0 || !views_matter() { return; }
    let first = slots.trailing_zeros();
    let count = 64 - slots.leading_zeros() - first;
    let get: unsafe extern "system" fn(
        *mut c_void, u32, *mut *mut c_void, *mut *mut c_void, u32, u32, *mut *mut c_void,
    ) = std::mem::transmute(pc_slot(inner, OM_GET_TARGETS_AND_UAVS));
    let mut views = [ptr::null_mut::<c_void>(); 64];
    get(inner, 0, ptr::null_mut(), ptr::null_mut(), first, count, views.as_mut_ptr());
    for (i, view) in views.map(RetainedPc).iter().enumerate().take(count as usize) {
        if slots >> (first as usize + i) & 1 != 0 { overwritten_view(view.as_ptr()); }
    }
}

/// Call it before a command of a software command list runs. Copies and updates report the
/// buffer they write themselves.
pub(super) unsafe fn before_recorded(this: *mut c_void, inner: *mut c_void, cmd: &RecCmd) {
    match cmd {
        RecCmd::SetShader { pc_slot, views, .. } => export_skip::shader_replayed(this, *pc_slot, *views),
        RecCmd::Begin(q) => export_skip::query_begins(this, ptr::null_mut(), q.as_ptr()),
        RecCmd::End(q) => export_skip::query_ends(this, q.as_ptr()),
        RecCmd::Draw { .. } | RecCmd::DrawIndexed { .. } | RecCmd::DrawInstanced { .. }
        | RecCmd::DrawIndexedInstanced { .. } | RecCmd::DrawAuto | RecCmd::DrawInstancedIndirect { .. }
        | RecCmd::DrawIndexedInstancedIndirect { .. } => before_other_writes(inner, !0),
        RecCmd::Dispatch { .. } | RecCmd::DispatchIndirect { .. } => {
            if OWN_COUNT.load(Ordering::Acquire) != 0 {
                if let Some(arc) = state_arc(this, false) {
                    let cands = {
                        let _no_suspend = enter_no_suspend();
                        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
                        own_candidates(&g)
                    };
                    if !cands.is_empty() { invalidate_own(&arc, inner, &compute_views(inner), &cands, 0); }
                }
            }
            dispatched(inner);
        }
        RecCmd::ClearUavUint { uav, .. } | RecCmd::ClearUavFloat { uav, .. } => {
            overwritten_view(uav.as_ptr());
            super::placement_uavs::overwritten_view(uav.as_ptr());
        }
        RecCmd::SetPredication { pred, .. } if !pred.as_ptr().is_null() => before_predicate(this),
        _ => {}
    }
}

/// Returns the aliased address for `other` only when `[lo, hi)` fits inside `other.len`.
fn other_range_va(base: usize, len: usize, lo: usize, hi: usize) -> usize {
    if base != 0 && hi <= len { base.checked_add(lo).unwrap_or(0) } else { 0 }
}

/// Returns `true` if `[va, va + len)` may overlap any dirty export range across contexts.
pub(super) fn overlaps_dirty(va: usize, len: usize) -> bool {
    if len == 0 || DIRTY_COUNT.load(Ordering::Acquire) == 0 { return false; }
    let Some(hi) = va.checked_add(len) else { return true; };
    if hi <= DIRTY_LO.load(Ordering::Acquire) || va >= DIRTY_HI.load(Ordering::Acquire) {
        return false;
    }
    let _no_suspend = enter_no_suspend();
    let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    reg.iter().any(|e| e.spans.iter().any(|&(s_lo, s_hi)| s_lo < s_hi && va < s_hi && hi > s_lo))
}

/// True if another context holds a dirty span overlapping `[va, va + len)`.
/// Caller must hold `enter_no_suspend`.
fn other_context_dirty(skip: &Arc<Mutex<Inner>>, va: usize, len: usize) -> bool {
    if len == 0 || DIRTY_COUNT.load(Ordering::Acquire) == 0 { return false; }
    let Some(hi) = va.checked_add(len) else { return true; };
    if hi <= DIRTY_LO.load(Ordering::Acquire) || va >= DIRTY_HI.load(Ordering::Acquire) { return false; }
    let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    reg.iter().any(|e| !Arc::ptr_eq(&e.state, skip) && e.spans.iter().any(|&(s_lo, s_hi)| s_lo < s_hi && va < s_hi && hi > s_lo))
}

/// Flushes dirty export ranges overlapping `[va, va + len)` across all contexts.
pub(super) fn before_cpu_read(va: usize, len: usize) {
    if !overlaps_dirty(va, len) { return; }
    let Some(hi) = va.checked_add(len) else { before_cpu_read_all(); return; };
    flush_registry_matching(Some((va, hi)), None, None);
}

/// Lands the compute outputs in `[va, va + len)` before the title makes it read-only, as they
/// could not be written after that.
pub(super) fn before_read_only(va: usize, len: usize) {
    if OWN_COUNT.load(Ordering::Acquire) == 0 || !overlaps_dirty(va, len) { return; }
    let own = {
        let _no_suspend = enter_no_suspend();
        snapshot_dirty(None).iter().any(|arc| {
            let g = arc.lock().unwrap_or_else(|e| e.into_inner());
            let found = g.ranges.iter().any(|r| r.dirty && r.own.is_some() && r.overlaps_va(va, len));
            found
        })
    };
    if own { before_cpu_read(va, len); }
}

/// Flushes all dirty export ranges across all contexts before an unbounded CPU read.
pub(super) fn before_cpu_read_all() {
    if DIRTY_COUNT.load(Ordering::Acquire) == 0 { return; }
    flush_registry_matching(None, None, None);
}

fn flush_registry_matching(
    range: Option<(usize, usize)>, filter_fence: Option<u64>, skip: Option<&Arc<Mutex<Inner>>>,
) -> i32 {
    let tid = cur_tid();
    let mut pending = 0i32;
    let _no_suspend = enter_no_suspend();
    for snap in snapshot_dirty_entries(filter_fence) {
        if skip.is_some_and(|s| Arc::ptr_eq(s, &snap.state)) { continue; }
        let mut g = snap.state.lock().unwrap_or_else(|e| e.into_inner());
        let fence_ok = filter_fence.is_none_or(|f| (1..=f).contains(&g.dirty_fence()));
        let polled = filter_fence.filter(|_| g.dirty != 0 && fence_ok).and_then(|f| unsafe { g.poll_fence(f) });
        if let Some((waits, _)) = polled {
            pending |= i32::from(waits);
        } else if g.dirty != 0 && fence_ok {
            if can_touch_inner(g.owner_tid, tid) {
                // A queued value in the range has to land too, after all exports before it.
                let range = range.filter(|&(lo, hi)| !g.queued_in(lo, hi));
                unsafe { flush_dirty_inner(&mut g, range, None, false, false); }
            } else {
                g.flush_requested = true;
                pending = 1;
            }
        }
        let unchanged_entry = matches!(polled, Some((true, false)))
            && !g.detached
            && g.dirty != 0
            && snap.seq != 0
            && snap.seq == g.meta_seq
            && snap.ctx == g.ctx
            && snap.owner_tid == g.owner_tid
            && snap.earliest_fence == g.dirty_fence();
        if unchanged_entry {
            #[cfg(test)]
            TEST_POLL_SYNC_SKIPPED.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        #[cfg(test)]
        TEST_POLL_SYNC_FULL.fetch_add(1, Ordering::Relaxed);
        sync_dirty_entry(&snap.state, entry_meta(&mut g));
    }
    pending
}

unsafe fn flush_context(this: *mut c_void, views_only: bool) {
    let Some(arc) = state_arc(this, false) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    if g.dirty != 0 {
        if can_touch_inner(g.owner_tid, tid) {
            flush_dirty_inner(&mut g, None, None, false, views_only);
        } else {
            g.flush_requested = true;
        }
    }
    sync_dirty_entry(&arc, entry_meta(&mut g));
}

/// Flushes all dirty export ranges belonging to `this`.
pub(super) unsafe fn flush_all(this: *mut c_void) { flush_context(this, false); }

/// Flushes dirty view export ranges belonging to `this`, leaving own ranges in place.
pub(super) unsafe fn flush_views(this: *mut c_void) { flush_context(this, true); }

/// Associates `fence` with any currently dirty ranges on `this` and starts to read them back.
pub(super) unsafe fn note_fence(this: *mut c_void, fence: u64) {
    if fence == 0 { return; }
    let Some(arc) = state_arc(this, false) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return; }
        g.owner_tid = tid;
        if g.flush_requested && g.dirty != 0 {
            flush_dirty_inner(&mut g, None, None, false, false);
        }
        if g.dirty != 0 && MT_PROTECTED.load(Ordering::Acquire) {
            fetch_dirty(&mut g, &*(this as *const D3D11ContextXV2Obj));
        }
        g.add_fence(fence);
        entry_meta(&mut g)
    };
    sync_dirty_entry(&arc, meta);
}

/// Associates `fence` with all currently dirty contexts (used by DMA fences).
pub(super) fn note_fence_all(fence: u64) {
    if fence == 0 || DIRTY_COUNT.load(Ordering::Acquire) == 0 { return; }
    let _no_suspend = enter_no_suspend();
    for arc in snapshot_dirty(None) {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { g.add_fence(fence); }
        sync_dirty_entry(&arc, entry_meta(&mut g));
    }
}

/// Lands what the GPU has finished of the exports before `fence`. Returns `1` if some of them are
/// still on their way or if a context must wait for its owner.
pub(super) fn flush_for_fence(fence: u64) -> i32 {
    if fence == 0 || DIRTY_COUNT.load(Ordering::Acquire) == 0 { return 0; }
    flush_registry_matching(None, Some(fence), None)
}

unsafe fn new_staging(v2: &D3D11ContextXV2Obj, len: usize) -> Option<RetainedPc> {
    let d = D3D11_BUFFER_DESC {
        ByteWidth: len as u32,
        Usage: D3D11_USAGE_STAGING,
        CPUAccessFlags: 0x20000, // D3D11_CPU_ACCESS_READ
        ..Default::default()
    };
    let dev = unwrap_pc_device(v2.dev_wrapper);
    if dev.is_null() { return None; }
    let create: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev, 3));
    let mut made = ptr::null_mut();
    (create(dev, &d, ptr::null(), &mut made) >= 0 && !made.is_null()).then_some(RetainedPc(made))
}

fn swap(bytes: &mut [u8]) {
    for d in bytes.chunks_exact_mut(4) { d.reverse(); }
}

unsafe fn writable(va: usize, len: usize) -> bool {
    let mut at = 0;
    while at < len {
        let n = writable_cpu_prefix((va + at) as *const c_void, len - at);
        if n == 0 { return false; }
        at += n;
    }
    true
}

/// Compares a result with the remembered data in pieces, passing each changed dword
/// `(offset, old, new)` to `write`. Only commits `new` into `data` when `write` returns `true`.
/// Returns `(changed, written)`.
fn merge_checked(
    data: &mut [u8],
    result: &[u8],
    dword: bool,
    mut write: impl FnMut(usize, [u8; 4], [u8; 4]) -> bool,
) -> (usize, usize) {
    let mut changed = 0;
    let mut written = 0;
    let mut piece = [0u8; 4096];
    for (n, (old, new)) in data.chunks_mut(4096).zip(result.chunks(4096)).enumerate() {
        let new = {
            piece[..new.len()].copy_from_slice(new);
            if dword {
                swap(&mut piece[..new.len()]);
            }
            &piece[..new.len()]
        };
        if *old == *new {
            continue;
        }
        for (i, (a, b)) in old.chunks_exact_mut(4).zip(new.chunks_exact(4)).enumerate() {
            if a != b {
                changed += 1;
                let prev: [u8; 4] = a.try_into().unwrap();
                let next: [u8; 4] = b.try_into().unwrap();
                if write(n * 4096 + 4 * i, prev, next) {
                    a.copy_from_slice(&next);
                    written += 1;
                }
            }
        }
    }
    (changed, written)
}

#[cfg(test)]
fn merge(
    data: &mut [u8],
    result: &[u8],
    dword: bool,
    mut write: impl FnMut(usize, [u8; 4]),
) -> usize {
    merge_checked(data, result, dword, |at, _, new| {
        write(at, new);
        true
    })
    .0
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ExportSpan {
    pub src_buf: *mut c_void,
    pub src_off: u32,
    pub dword: bool,
    pub range_gen: u64,
}

impl Range {
    fn epoch(&self) -> u64 {
        if self.own.is_some() { 0 } else { overwritten_epoch(self.dword) }
    }

    fn vas(&self) -> impl Iterator<Item = usize> + '_ {
        self.va
            .into_iter()
            .chain(self.own.iter().flat_map(|o| o.aliases.iter().copied()))
            .filter(|&v| v != 0)
    }

    fn overlaps(&self, lo: usize, hi: usize) -> bool { self.lo < hi && lo < self.lo + self.data.len() }

    fn overlaps_va(&self, va: usize, len: usize) -> bool {
        let hi = va.saturating_add(len);
        self.vas().any(|v| v < hi && va < v.saturating_add(self.data.len()))
    }

    fn clashes(&self, lo: usize, len: usize, vas: &[usize]) -> bool {
        if self.own.is_some() {
            vas.iter().any(|&v| v != 0 && self.overlaps_va(v, len))
        } else {
            self.overlaps(lo, lo.saturating_add(len))
        }
    }

    fn has_seen(&self, gen: u64) -> bool { self.seen.binary_search(&gen).is_ok() }

    /// True if the newest copy holds the result of the last draw.
    fn fetched(&self) -> bool { self.copies.back().is_some_and(|c| c.next_gen == 0) }

    /// Starts to read back what the host view holds now. False if that is on its way already.
    unsafe fn fetch(&mut self, inner: *mut c_void) -> bool {
        if self.fetched() { return false; }
        let idle = self.idle.pop().or_else(|| self.copies.pop_back().map(|c| c.buf));
        let Some(staging) = idle else { return false };
        let copy: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw) =
            std::mem::transmute(pc_slot(inner, 46));
        let area = D3D11BoxRaw { left: self.lo as u32, top: 0, front: 0, right: (self.lo + self.data.len()) as u32, bottom: 1, back: 1 };
        copy(inner, staging.as_ptr(), 0, 0, 0, 0, self.buf.as_ptr(), 0, &area);
        let last = if self.open { 0 } else { self.range_gen };
        self.copies.push_back(Readback { buf: staging, fence: 0, last, next_gen: 0 });
        true
    }

    fn discard(&mut self) {
        self.idle.extend(self.copies.drain(..).map(|c| c.buf));
    }

    /// Takes over what the dirty draws so far have written.
    unsafe fn settle(&mut self, inner: *mut c_void) {
        if !self.dirty { return; }
        self.dirty = false;
        if self.host != Some(self.epoch()) {
            self.host = None;
            self.discard();
            return;
        }
        self.fetch(inner);
        self.take(inner);
    }

    /// Waits for the newest copy and takes it into guest memory. It includes the older ones.
    unsafe fn take(&mut self, inner: *mut c_void) {
        let newest = self.copies.pop_back();
        self.discard();
        let Some(c) = newest else { self.host = None; return };
        self.land(inner, c.buf.as_ptr(), 0, c.last);
        self.idle.push(c.buf);
    }

    /// Takes a result from `staging` into guest memory. False if the GPU still writes it, which
    /// only `D3D11_MAP_FLAG_DO_NOT_WAIT` in `flags` can report. `last` as in `Readback`.
    unsafe fn land(&mut self, inner: *mut c_void, staging: *mut c_void, flags: u32, last: u64) -> bool {
        let is_own = self.own.is_some();
        let (mut refused_all, mut refused) = (false, Vec::new());
        // Only the address that is written: the title may have freed another one of the same memory.
        if let Some(o) = &self.own {
            let base = self.va[0];
            match base.checked_add(self.data.len()).and_then(|hi| memory_changes::after(o.changes, base, hi)) {
                None => refused_all = true,
                Some(parts) => refused.extend(parts.into_iter().map(|(a, b)| (a - base, b - base))),
            }
        }
        let map: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
            std::mem::transmute(pc_slot(inner, 14));
        let unmap: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) = std::mem::transmute(pc_slot(inner, 15));
        let mut m = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
        let hr = map(inner, staging, 0, 1, flags, &mut m);
        if hr == DXGI_ERROR_WAS_STILL_DRAWING { return false; }
        if hr < 0 || m.p_data.is_null() {
            self.host = None;
            return true;
        }
        let (len, va) = (self.data.len(), self.va[0]);
        let result = std::slice::from_raw_parts(m.p_data as *const u8, len);
        // Addresses come in rising order. The memory before `ok_to` is writable, and the block
        // before `tried_to` has been asked for. The page before `bad_to` can't be written.
        let (mut ok_to, mut tried_to, mut bad_to) = (0usize, 0usize, 0usize);
        // Write only what the shader changed. Check writability per 4 KiB page, which also ends
        // the watch of that page, and skip any dword whose live guest value already changed since
        // `self.data`. Pages without a change stay watched, so what was made from them stays valid.
        let (changed, copied) = merge_checked(&mut self.data, result, self.dword, |at, old, new| {
            if refused_all || refused.iter().any(|&(lo, hi)| at < hi && at + 4 > lo) { return false; }
            let Some(dst_addr) = va.checked_add(at) else {
                return false;
            };
            if dst_addr < bad_to { return false; }
            if dst_addr + 4 > ok_to {
                let page = dst_addr & !0xfff;
                // A large output changes most of its pages. One question for many of them says no
                // if one is watched, and then each page is asked for as it is reached.
                if is_own && page >= tried_to {
                    let len = (256 * 4096).min((va + len).next_multiple_of(4096) - page);
                    tried_to = page + len;
                    if resident_pages(page as *const c_void, len, 0x04 | 0x40) { ok_to = tried_to; }
                }
                if dst_addr + 4 > ok_to {
                    if writable_cpu_prefix(dst_addr as *const c_void, 4) < 4 {
                        bad_to = page + 4096;
                        return false;
                    }
                    if dst_addr + 4 <= page + 4096 { ok_to = page + 4096; }
                }
            }
            let dst = dst_addr as *mut u8;
            let mut live = [0u8; 4];
            ptr::copy_nonoverlapping(dst, live.as_mut_ptr(), 4);
            if live != old {
                return false;
            }
            ptr::copy_nonoverlapping(new.as_ptr(), dst, 4);
            true
        });
        unmap(inner, staging, 0);
        if copied != 0 { self.seen.clear(); }
        // `data` is what the draw left now. The numbers only grow, so the list stays sorted.
        if !is_own && copied == changed && last != 0 && self.host.is_some() {
            if self.seen.len() >= MAX_SEEN { self.seen.pop_front(); }
            self.seen.push_back(last);
        }
        if refused_all || !refused.is_empty() { self.host = None; }
        if d3d11_diag_enabled() {
            static DIAG_TAKE: AtomicU32 = AtomicU32::new(0);
            if DIAG_TAKE.fetch_add(1, Ordering::Relaxed) < 16 {
                let p0 = page_protect(self.va[0]);
                let p1 = page_protect(self.va[1]);
                crate::xlog_info!(
                    "d3d11x: DIAG memexport::take va0={:#x}(prot={p0:#x}) va1={:#x}(prot={p1:#x}) len={len:#x} dword={} changed={changed} copied={copied}",
                    self.va[0], self.va[1], self.dword
                );
            }
        }
        if changed == 0 { return true; }
        // Some guest values are not from this buffer, so `data` no longer describes them.
        if copied < changed { self.host = None; }
        if copied == 0 { return true; }
        for va in self.vas() {
            let Some(hi) = va.checked_add(len) else { continue };
            ce_uav_shadow_remove(va);
            if !note(&mut WRITTEN.lock().unwrap_or_else(|e| e.into_inner()), va, hi) {
                CE_UAV_READBACK_GEN.fetch_add(1 << 32, Ordering::Release);
            }
        }
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_info!(
                "d3d11x: memory export va={va:#x} len={len:#x} changed={changed} copied={copied} dwords"
            );
        }
        true
    }
}

unsafe fn page_protect(va: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    if va == 0 { return 0; }
    let mut mbi = std::mem::zeroed::<MEMORY_BASIC_INFORMATION>();
    if VirtualQuery(va as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0 {
        mbi.Protect
    } else {
        0
    }
}

/// Diagnostic inspection of memory-export state at draws when `UCL_D3D11_DIAG=1`.
pub(super) unsafe fn diag_draw(this: *mut c_void, inner: *mut c_void, kind: &str, args: [u32; 4], pt: u32) {
    if !d3d11_diag_enabled() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return; }
    let Some(arc) = state_arc(this, false) else { return };
    let (is_export_shd, shd_id, byte_info, dword_info) = {
        let _no_suspend = enter_no_suspend();
        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.shader, g.shader_id,
            (g.byte.va, g.byte.len, g.byte.buf.as_ptr() as usize),
            (g.dword.va, g.dword.len, g.dword.buf.as_ptr() as usize),
        )
    };
    if !is_export_shd && pt != 1 { return; }
    static N_PT1: AtomicU32 = AtomicU32::new(0);
    static N_SHD: AtomicU32 = AtomicU32::new(0);
    let log_it = if pt == 1 {
        N_PT1.fetch_add(1, Ordering::Relaxed) < 12
    } else {
        N_SHD.fetch_add(1, Ordering::Relaxed) < 12
    };
    if !log_it { return; }

    let (ring_active, t64_bound, t65_bound) = super::constant_ring::vs_slots_bound(inner);
    let vregs = vertex_registers(inner).map(|v| v.0);
    let vreg_count = vregs.as_ref().map(|v| v.len());
    let ring_streams: Vec<Stream> = vregs
        .as_ref()
        .map(|regs| regs.iter().copied().filter_map(Stream::decode).collect())
        .unwrap_or_default();
    crate::xlog_info!(
        "d3d11x: DIAG memexport::draw kind={kind} args={args:?} pt={pt} shd_flag={is_export_shd} shd={:#x} byte=({:#x},{:#x},{:#x}) dword=({:#x},{:#x},{:#x}) ring=(act={ring_active},t64={t64_bound},t65={t65_bound}) vregs={vreg_count:?} ring_streams={ring_streams:x?}",
        shd_id,
        byte_info.0, byte_info.1, byte_info.2,
        dword_info.0, dword_info.1, dword_info.2,
    );

    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let mut vscbs = [ptr::null_mut::<c_void>(); 6];
    let get_vscb: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) =
        std::mem::transmute(pc_slot(inner, 72));
    get_vscb(inner, 0, vscbs.len() as u32, vscbs.as_mut_ptr());
    let vscbs = vscbs.map(RetainedPc);
    let copy_sub: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, *mut c_void, u32, *const D3D11BoxRaw) =
        std::mem::transmute(pc_slot(inner, 46));
    let map_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut D3D11MappedSubresourceRaw) -> HRESULT =
        std::mem::transmute(pc_slot(inner, 14));
    let unmap_fn: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
        std::mem::transmute(pc_slot(inner, 15));
    for (ci, cb) in vscbs.iter().enumerate() {
        let p = cb.as_ptr();
        if p.is_null() { continue; }
        let mut bd = D3D11_BUFFER_DESC::default();
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
            std::mem::transmute(pc_slot(p, 10));
        get_desc(p, &mut bd);
        let len = (bd.ByteWidth as usize).min(4096) & !15;
        let mut le_streams = Vec::new();
        let mut be_streams = Vec::new();
        let mut head = [0u32; 4];
        if len >= 16 {
            if let Some(stg) = new_staging(v2, len) {
                let area = D3D11BoxRaw { left: 0, top: 0, front: 0, right: len as u32, bottom: 1, back: 1 };
                copy_sub(inner, stg.as_ptr(), 0, 0, 0, 0, p, 0, &area);
                let mut m = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
                if map_fn(inner, stg.as_ptr(), 0, 1, 0, &mut m) >= 0 && !m.p_data.is_null() {
                    let bytes = std::slice::from_raw_parts(m.p_data as *const u8, len);
                    for (idx, chunk) in bytes.chunks_exact(16).enumerate() {
                        let w_le: [u32; 4] = std::array::from_fn(|k| u32::from_le_bytes(chunk[k * 4..k * 4 + 4].try_into().unwrap()));
                        let w_be: [u32; 4] = w_le.map(u32::swap_bytes);
                        if idx == 0 { head = w_le; }
                        if let Some(s) = Stream::decode(w_le) { le_streams.push((idx, s)); }
                        if let Some(s) = Stream::decode(w_be) { be_streams.push((idx, s)); }
                    }
                    unmap_fn(inner, stg.as_ptr(), 0);
                }
            }
        }
        let pend = v2.pending_cbs[0][ci];
        crate::xlog_info!(
            "d3d11x: DIAG memexport::vscb[{ci}] bw={} shd_sz={} pend_va={:#x} head={head:08x?} le_streams={le_streams:x?} be_streams={be_streams:x?}",
            bd.ByteWidth, v2.shader_cb_sizes[0][ci], pend.base_va
        );
    }
}

#[cfg(test)]
thread_local! {
    static TEST_VERTEX_REGS: std::cell::RefCell<Option<(Vec<[u32; 4]>, u64)>> =
        const { std::cell::RefCell::new(None) };
    static TEST_AFTER_PEEK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
    static TEST_LAST_BEGIN_REGS: std::cell::RefCell<Option<Vec<[u32; 4]>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn run_after_peek() {
    if let Some(f) = TEST_AFTER_PEEK.with(|c| c.borrow_mut().take()) { f(); }
}

/// As `vertex_registers`.
#[inline]
pub(super) unsafe fn current_vertex_registers(inner: *mut c_void) -> Option<(Vec<[u32; 4]>, u64)> {
    #[cfg(test)]
    if let Some(regs) = TEST_VERTEX_REGS.with(|c| c.borrow().clone()) {
        return Some(regs);
    }
    vertex_registers(inner)
}

/// As `current_vertex_registers`, reading guest constants directly without uploading.
#[inline]
pub(super) unsafe fn current_vertex_registers_late(this: *mut c_void, inner: *mut c_void) -> Option<(Vec<[u32; 4]>, u64)> {
    #[cfg(test)]
    if let Some(regs) = TEST_VERTEX_REGS.with(|c| c.borrow().clone()) {
        return Some(regs);
    }
    super::constant_ring::peek_vertex_registers(this, inner)
}

/// Makes the export views match guest memory for the coming draw. Returns the exported
/// ranges as indices. Call `finish` with them right after the draw.
pub(super) unsafe fn begin(this: *mut c_void, inner: *mut c_void) -> Vec<usize> {
    begin_decoded(this, inner, None)
}

/// The same if the registers of the vertex shader may be known already.
pub(super) unsafe fn begin_decoded(
    this: *mut c_void, inner: *mut c_void, registers: Option<Vec<[u32; 4]>>,
) -> Vec<usize> {
    #[cfg(test)]
    TEST_LAST_BEGIN_REGS.with(|c| *c.borrow_mut() = registers.clone());
    begin_with(this, inner, || registers.or_else(|| Some(current_vertex_registers(inner)?.0)))
}

/// `drawing` is set together with the first index in the result, so it stays clear on every
/// return without exports.
unsafe fn begin_with(
    this: *mut c_void, inner: *mut c_void, registers: impl FnOnce() -> Option<Vec<[u32; 4]>>,
) -> Vec<usize> {
    let mut out = Vec::new();
    if this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 { return out; }
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    before_other_writes(inner, v2.export_skip.unfollowed());
    let Some(arc) = state_arc(this, false) else { return out };
    let tid = cur_tid();
    let (is_export_shd, bufs, note) = {
        let _no_suspend = enter_no_suspend();
        let meta = {
            let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
            g.drawing = None;
            g.missed = false;
            if g.detached { return out; }
            g.owner_tid = tid;
            g.used_us = now_us();
            if g.flush_requested && g.dirty != 0 {
                flush_dirty_inner(&mut g, None, None, false, false);
            }
            // The helper stays away while this thread draws, so look for finished copies here.
            if g.fence.is_some() && !g.queued.is_empty() {
                land_ready(&mut g);
            }
            (g.shader, [g.byte.buf.as_ptr(), g.dword.buf.as_ptr()], g.note.as_ptr(), entry_meta(&mut g))
        };
        sync_dirty_entry(&arc, meta.3);
        (meta.0, meta.1, meta.2)
    };
    if !is_export_shd { return out; }
    // Exports are followed here, but not by the constants.
    for buf in bufs.into_iter().chain([note]) { super::constant_ring::overwritten(buf as usize); }
    let Some(registers) = registers() else {
        // The draw still writes the host views, and nobody knows where.
        for buf in bufs { overwritten(buf); }
        return out;
    };
    let streams: Vec<Stream> = registers.iter().copied().filter_map(Stream::decode).collect();
    // Host buffers that the draw writes, but not into its exports.
    let mut unseen: Vec<*mut c_void> = Vec::new();
    for s in streams {
        let (lo, hi) = s.range();
        let (dword, len) = (s.size >= 4, hi - lo);
        let (covered, base_va, va, other_va, buf, view_len) = {
            let _no_suspend = enter_no_suspend();
            let g = arc.lock().unwrap_or_else(|e| e.into_inner());
            if g.detached { return out; }
            let covered = out
                .iter()
                .filter_map(|&i| g.ranges.get(i))
                .any(|r| r.dword == dword && r.lo <= lo && hi <= r.lo + r.data.len());
            let (target, other) = if dword { (&g.dword, &g.byte) } else { (&g.byte, &g.dword) };
            let other_va = other_range_va(other.va, other.len, lo, hi);
            (covered, target.va, target.va.wrapping_add(lo), other_va, target.buf.as_ptr(), target.len)
        };
        if covered { continue; }
        // Not `readable_cpu_prefix`: it flushes, ending any active batch on this range.
        let readable = if buf.is_null() || len > MAX_RANGE || hi > view_len {
            0
        } else if resident_pages(va as *const c_void, len, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80) {
            len
        } else {
            readable_run(va as *const c_void, len)
        };
        if buf.is_null() || len > MAX_RANGE || hi > view_len || readable < len {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!("d3d11x: memory export skipped {s:x?} va={va:#x} view={view_len:#x}");
            }
            // The draw still writes the host view, but only this one.
            unseen.push(buf);
            continue;
        }
        let vas = [va, other_va];
        let _no_suspend = enter_no_suspend();
        // An older result must not land on top of this one.
        let meta = {
            let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
            if g.detached { return out; }
            let target = if dword { &g.dword } else { &g.byte };
            if target.va != base_va || target.buf.as_ptr() != buf || target.len != view_len {
                unseen.extend([buf, target.buf.as_ptr()]);
                continue;
            }
            // The draw comes after the queued values, so their place in the range has to be right.
            if vas.iter().any(|&v| v != 0 && g.queued_in(v, v.saturating_add(len))) {
                flush_dirty_inner(&mut g, None, None, false, false);
            }
            // The entry for the same range is another one if the other view has moved since.
            let same = |r: &Range| {
                r.own.is_none()
                    && (r.dword, r.lo, r.data.len(), r.va, r.buf.as_ptr()) == (dword, lo, len, vas, buf)
            };
            for r in g.ranges.iter_mut() {
                if r.dirty && r.clashes(lo, len, &vas) && !same(r) { r.settle(inner); }
            }
            let pos = g.ranges.iter().position(same);
            let i = match pos {
                Some(i) => i,
                None => {
                    if out.is_empty() {
                        while g.ranges.iter().filter(|r| r.own.is_none()).map(|r| r.data.len()).sum::<usize>() + len > BUDGET {
                            let Some(old) = (0..g.ranges.len())
                                .filter(|&i| g.ranges[i].own.is_none())
                                .min_by_key(|&i| g.ranges[i].used)
                            else {
                                break;
                            };
                            let mut r = g.ranges.swap_remove(old);
                            if r.dirty { r.settle(inner); }
                        }
                    }
                    let Some(staging) = new_staging(v2, len) else {
                        g.settled();
                        sync_dirty_entry(&arc, entry_meta(&mut g));
                        unseen.push(buf);
                        continue;
                    };
                    g.ranges.push(Range {
                        dword, lo, va: vas, data: vec![0; len], host: None,
                        buf: RetainedPc::from_raw(buf), idle: vec![staging], copies: VecDeque::new(),
                        dirty: false, used: 0, range_gen: 0, first_gen: 0, seen: VecDeque::new(), open: false,
                        own: None,
                    });
                    g.ranges.len() - 1
                }
            };
            g.clock += 1;
            let clock = g.clock;
            let r = &mut g.ranges[i];
            r.used = clock;
            let guest = std::slice::from_raw_parts(va as *const u8, len);
            let mut differs = *r.data != *guest;
            if differs && r.dirty {
                r.settle(inner);
                differs = *r.data != *guest;
            }
            let epochs = [overwritten_epoch(false), overwritten_epoch(true)];
            let now = Some(epochs[usize::from(dword)]);
            r.open = true;
            if differs || r.host != now {
                // Without a difference the bytes stay: the title can be changing them right now.
                if differs {
                    r.seen.clear();
                    r.data.copy_from_slice(guest);
                }
                r.host = now;
                // The view holds guest bytes now and not what the last draw wrote. A draw that
                // gives the range a new number may not follow.
                r.range_gen = 0;
                let mut upload = r.data.clone();
                if dword { swap(&mut upload); }
                let update: unsafe extern "system" fn(
                    *mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32,
                ) = std::mem::transmute(pc_slot(inner, 48));
                let area = D3D11BoxRaw {
                    left: lo as u32, top: 0, front: 0, right: hi as u32, bottom: 1, back: 1,
                };
                update(inner, buf, 0, &area, upload.as_ptr().cast(), 0, 0);
            }
            g.settled();
            if !out.contains(&i) { out.push(i); }
            if g.drawing.is_none() { g.drawing = Some(epochs); }
            entry_meta(&mut g)
        };
        sync_dirty_entry(&arc, meta);
    }
    if !unseen.is_empty() {
        let _no_suspend = enter_no_suspend();
        let ended: Vec<_> = unseen.into_iter().map(end_results).collect();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        g.missed = true;
        // The ranges in `out` were made ready before that, and nothing has written them since.
        if let Some(ready_for) = &mut g.drawing {
            for before in ended {
                for (epoch, b) in ready_for.iter_mut().zip(before) {
                    if b == Some(*epoch) { *epoch += 1; }
                }
            }
        }
    }
    out
}

fn own_aliases(va: usize, len: usize) -> Option<(u64, Vec<usize>)> {
    let _no_suspend = enter_no_suspend();
    let me = era32::map_epoch();
    let info = era32::aliases_of_range(va, len);
    #[cfg(test)]
    let info = info.or_else(|| tests::own_test_aliases(va, len));
    let info = info?;
    let (end, p_lo) = (va.checked_add(len)?, va & !0xfff);
    let pages = (end.next_multiple_of(0x1000) - p_lo) / 0x1000;
    if pages == 0 || info.len() != pages { return None; }
    let mut base = info[0].1.clone();
    base.sort_unstable(); base.dedup();
    if base.len() != info[0].1.len() || !base.contains(&p_lo) { return None; }
    for (k, (_, row)) in info.iter().enumerate().skip(1) {
        let mut got = row.clone();
        got.sort_unstable(); got.dedup();
        if got.len() != base.len() || !base.iter().zip(&got).all(|(&a0, &ak)| a0.checked_add(k * 0x1000) == Some(ak)) {
            return None;
        }
    }
    let off = va & 0xfff;
    let mut out = Vec::with_capacity(base.len().saturating_sub(1));
    for a0 in base {
        let a = a0.checked_add(off)?;
        a.checked_add(len)?;
        if a != va { out.push(a); }
    }
    (era32::map_epoch() == me).then_some((me, out))
}

unsafe fn retain_pair(r: &Range) -> (*mut c_void, *mut c_void) {
    let add = |p: *mut c_void| {
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(p, 1));
        f(p); p
    };
    (add(r.buf.as_ptr()), add(r.own.as_ref().unwrap().uav.as_ptr()))
}

unsafe fn new_own_res(v2: &D3D11ContextXV2Obj, len: usize, stride: u32) -> Option<(RetainedPc, RetainedPc, RetainedPc)> {
    let (len_u32, dev) = (u32::try_from(len).ok()?, unwrap_pc_device(v2.dev_wrapper));
    if stride == 0 || len_u32 % stride != 0 || dev.is_null() { return None; }
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: len_u32, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x88, CPUAccessFlags: 0,
        MiscFlags: 0x40, StructureByteStride: stride,
    };
    let mk_buf: unsafe extern "system" fn(*mut c_void, *const D3D11_BUFFER_DESC, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev, 3));
    let mut raw_buf = ptr::null_mut();
    if mk_buf(dev, &desc, ptr::null(), &mut raw_buf) < 0 || raw_buf.is_null() { return None; }
    let buf = RetainedPc(raw_buf);
    let uav_d = D3D11BufferUavDescRaw { format: 0, view_dimension: 1, first_element: 0, num_elements: len_u32 / stride, flags: 0 };
    let mk_uav: unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_void, *mut *mut c_void) -> HRESULT =
        std::mem::transmute(pc_slot(dev, 8));
    let mut raw_uav = ptr::null_mut();
    if mk_uav(dev, buf.as_ptr(), (&uav_d as *const D3D11BufferUavDescRaw).cast(), &mut raw_uav) < 0 || raw_uav.is_null() {
        return None;
    }
    Some((buf, RetainedPc(raw_uav), new_staging(v2, len)?))
}

fn find_own(ranges: &[Range], buf: *mut c_void, va: usize, len: usize, stride: u32) -> Option<usize> {
    ranges.iter().position(|r| r.buf.as_ptr() == buf && r.va[0] == va && r.data.len() == len && r.own.as_ref().is_some_and(|o| o.stride == stride))
}

fn own_slot_clashes(ranges: &[Range], active: &[*mut c_void; 8], len: usize, vas: impl IntoIterator<Item = usize>) -> bool {
    let vas: Vec<_> = vas.into_iter().collect();
    ranges.iter().any(|o| o.own.is_some() && active.contains(&o.buf.as_ptr()) && vas.iter().any(|&v| o.overlaps_va(v, len)))
}

/// Finds or creates an own export range for `(va, len, stride)`, returning retained `(buf, uav)`.
pub(super) unsafe fn own_buffer(this: *mut c_void, slot: usize, va: usize, len: usize, stride: u32) -> Option<(*mut c_void, *mut c_void)> {
    if !MT_PROTECTED.load(Ordering::Acquire) || helper().is_none() || stride == 0 || len == 0 || len % stride as usize != 0
        || this.is_null() || (*(this as *const D3D11ContextXObj)).abi_v2 != 1
    {
        return None;
    }
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    if !v2.recorder.is_null() || v2.inner.is_null() || v2.dev_wrapper.is_null() { return None; }
    let mut active = [ptr::null_mut::<c_void>(); 8];
    for (i, s) in v2.ce_inline_uavs.iter().enumerate() { if i != slot && s.active && s.own { active[i] = s.gpu_buf; } }
    let (arc, cur_epoch) = (state_arc(this, true)?, era32::map_epoch());
    {
        let _no_suspend = enter_no_suspend();
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return None; }
        if let Some(i) = g.ranges.iter().position(|r| r.va[0] == va && r.data.len() == len && r.own.as_ref().is_some_and(|o| o.stride == stride && o.map_epoch == cur_epoch)) {
            if own_slot_clashes(&g.ranges, &active, len, g.ranges[i].vas().collect::<Vec<_>>()) { return None; }
            g.clock += 1; let c = g.clock; g.ranges[i].used = c;
            return Some(retain_pair(&g.ranges[i]));
        }
    }
    let (me, aliases) = own_aliases(va, len)?;
    let _no_suspend = enter_no_suspend();
    let (pair, meta) = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached || own_slot_clashes(&g.ranges, &active, len, std::iter::once(va).chain(aliases.iter().copied())) { return None; }
        if let Some(i) = g.ranges.iter().position(|r| r.va[0] == va && r.data.len() == len && r.own.as_ref().is_some_and(|o| o.stride == stride)) {
            g.clock += 1; let c = g.clock;
            let r = &mut g.ranges[i];
            let o = r.own.as_mut().unwrap(); o.aliases = aliases; o.map_epoch = me; r.used = c;
            (retain_pair(r), r.dirty.then(|| entry_meta(&mut g)))
        } else {
            while g.ranges.iter().filter(|r| r.own.is_some()).map(|r| r.data.len()).sum::<usize>() + len > OWN_BUDGET {
                let old = (0..g.ranges.len()).filter(|&i| {
                    let r = &g.ranges[i];
                    r.own.is_some() && !r.dirty && !r.open && !active.contains(&r.buf.as_ptr())
                }).min_by_key(|&i| g.ranges[i].used)?;
                g.ranges.swap_remove(old);
            }
            let (buf, uav, staging) = new_own_res(v2, len, stride)?;
            g.clock += 1; let used = g.clock;
            g.ranges.push(Range {
                dword: false, lo: 0, va: [va, 0], data: vec![0; len], host: None,
                buf, idle: vec![staging], copies: VecDeque::new(),
                dirty: false, used, range_gen: 0, first_gen: 0, seen: VecDeque::new(), open: false,
                own: Some(Own::new(uav, stride, aliases, me, 0)),
            });
            (retain_pair(g.ranges.last().unwrap()), None)
        }
    };
    if let Some(m) = meta { sync_dirty_entry(&arc, m); }
    Some(pair)
}

/// Prepares an own compute range before a dispatch. False falls back to today's path.
pub(super) unsafe fn begin_dispatch(
    this: *mut c_void, inner: *mut c_void, buf: *mut c_void, va: usize, len: usize, stride: u32,
) -> bool {
    if !MT_PROTECTED.load(Ordering::Acquire) || dispatch_prefixes(va, len).0 < len { return false; }
    // The GPU may skip the dispatch then, and the upload before it.
    let get_predication: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut i32) =
        std::mem::transmute(pc_slot(inner, 86));
    let mut predicate = RetainedPc(ptr::null_mut());
    get_predication(inner, &mut predicate.0, ptr::null_mut());
    if !predicate.as_ptr().is_null() { return false; }
    let Some(arc) = state_arc(this, false) else { return false };
    let (mut vas, saved_epoch) = {
        let _no_suspend = enter_no_suspend();
        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
        let Some(i) = (!g.detached).then(|| find_own(&g.ranges, buf, va, len, stride)).flatten() else { return false };
        (g.ranges[i].vas().collect::<Vec<_>>(), g.ranges[i].own.as_ref().unwrap().map_epoch)
    };
    let refreshed = if saved_epoch != era32::map_epoch() {
        let Some((me, aliases)) = own_aliases(va, len) else { return false };
        vas.clear(); vas.push(va); vas.extend(aliases.iter().copied());
        Some((me, aliases))
    } else { None };
    for &v in &vas {
        if overlaps_dirty(v, len) {
            if let Some(hi) = v.checked_add(len) { flush_registry_matching(Some((v, hi)), None, Some(&arc)); }
        }
    }
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let (ok, meta) = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached || g.inner.is_null() { return false; }
        g.owner_tid = tid; g.used_us = now_us();
        if g.flush_requested && g.dirty != 0 { flush_dirty_inner(&mut g, None, None, false, false); }
        let Some(i) = find_own(&g.ranges, buf, va, len, stride) else { return false };
        if let Some((me, aliases)) = refreshed {
            let o = g.ranges[i].own.as_mut().unwrap(); o.aliases = aliases; o.map_epoch = me;
        }
        let vas: Vec<usize> = g.ranges[i].vas().collect();
        if vas.iter().any(|&v| g.queued_in(v, v.saturating_add(len))) { flush_dirty_inner(&mut g, None, None, false, false); }
        let prev = g.ranges[i].own.as_ref().unwrap().changes;
        if (g.ranges[i].host.is_some() || g.ranges[i].dirty)
            && memory_changes::after(prev, va, va.saturating_add(len)).is_none_or(|p| !p.is_empty())
        {
            let r = &mut g.ranges[i];
            r.discard(); r.dirty = false; r.host = None; r.range_gen = 0; r.seen.clear();
        }
        for j in 0..g.ranges.len() {
            if j != i && g.ranges[j].dirty && vas.iter().any(|&v| g.ranges[j].overlaps_va(v, len)) { g.ranges[j].settle(inner); }
        }
        let changes_now = memory_changes::now();
        let mut differs = g.ranges[i].host.is_none() || !holds_bytes(va, &g.ranges[i].data);
        if differs && g.ranges[i].dirty { g.ranges[i].settle(inner); differs = !holds_bytes(va, &g.ranges[i].data); }
        let mut ok = true;
        if differs || g.ranges[i].host.is_none() {
            let r = &mut g.ranges[i];
            if super::constant_ring::read_guest(va, &mut r.data) {
                let update: unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const D3D11BoxRaw, *const c_void, u32, u32) =
                    std::mem::transmute(pc_slot(inner, 48));
                let area = D3D11BoxRaw { left: 0, top: 0, front: 0, right: len as u32, bottom: 1, back: 1 };
                update(inner, buf, 0, &area, r.data.as_ptr().cast(), len as u32, 0);
                r.host = Some(0);
            } else { r.host = None; ok = false; }
            r.range_gen = 0; r.seen.clear();
        }
        if ok {
            g.clock += 1; let c = g.clock;
            let r = &mut g.ranges[i];
            r.used = c; r.open = true; r.own.as_mut().unwrap().changes = changes_now;
            if g.drawing.is_none() { g.drawing = Some([overwritten_epoch(false), overwritten_epoch(true)]); }
        }
        g.settled();
        (ok, entry_meta(&mut g))
    };
    sync_dirty_entry(&arc, meta);
    ok
}

/// Marks an own compute range dirty after a dispatch.
pub(super) unsafe fn finish_dispatch(this: *mut c_void, buf: *mut c_void, va: usize, len: usize, stride: u32) {
    let Some(arc) = state_arc(this, false) else { return };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        if g.detached { return; }
        g.owner_tid = tid; g.used_us = now_us();
        if let Some(i) = find_own(&g.ranges, buf, va, len, stride) {
            let r = &mut g.ranges[i];
            r.host = Some(0); r.range_gen = WRITE_GEN.fetch_add(1, Ordering::Relaxed);
            if !r.dirty { r.first_gen = r.range_gen; }
            if let Some(c) = r.copies.back_mut().filter(|c| c.next_gen == 0) { c.next_gen = r.range_gen; }
            r.dirty = true; r.open = false;
        }
        if !g.ranges.iter().any(|r| r.open) { g.drawing = None; }
        g.dirty = g.ranges.iter().filter(|r| r.dirty).count();
        entry_meta(&mut g)
    };
    sync_dirty_entry(&arc, meta);
}

/// The only dirty range overlapping `[va, va + len)`, or (when `clean_own`) the newest clean own
/// range covering it. Returns `None` if a queued value overlaps or multiple dirty ranges overlap.
fn find_span_range<'a>(g: &'a Inner, va: usize, len: usize, clean_own: bool) -> Option<&'a Range> {
    if g.detached || g.inner.is_null() || g.queued_in(va, va.saturating_add(len)) {
        return None;
    }
    let mut hit: Option<&Range> = None;
    for r in &g.ranges {
        if !r.dirty || !r.overlaps_va(va, len) {
            continue;
        }
        if hit.is_some() {
            return None;
        }
        hit = Some(r);
    }
    if hit.is_some() || !clean_own {
        return hit;
    }
    let end = va.checked_add(len)?;
    g.ranges.iter().filter(|r| {
        !r.dirty && r.own.is_some() && !r.open && r.host == Some(0) && r.range_gen != 0
            && !r.buf.as_ptr().is_null()
            && r.vas().any(|b| va >= b && end <= b.saturating_add(r.data.len()))
    }).max_by_key(|r| r.range_gen)
}

/// Returns the host GPU export span if `[va, va + len)` is fully covered by a single dirty
/// export range (or, when `clean_own`, a clean already-landed own range) whose baseline guest
/// bytes have not been modified by the CPU.
pub(super) unsafe fn find_gpu_span(
    this: *mut c_void, va: usize, len: usize, clean_own: bool,
) -> Option<ExportSpan> {
    if this.is_null() || len == 0 || (*(this as *const D3D11ContextXObj)).abi_v2 != 1 {
        return None;
    }
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    if !v2.recorder.is_null() || v2.inner.is_null() {
        return None;
    }
    let end = va.checked_add(len)?;
    // Most memory holds no export, so look for one before the pages are asked. The state can
    // change until the lock is taken again below, where everything is checked once more.
    if !overlaps_dirty(va, len) && !(clean_own && OWN_COUNT.load(Ordering::Acquire) != 0) {
        return None;
    }
    let arc = state_arc(this, false)?;
    {
        let _no_suspend = enter_no_suspend();
        find_span_range(&arc.lock().unwrap_or_else(|e| e.into_inner()), va, len, clean_own)?;
    }
    // Check readability outside `Inner` and without calling `readable_cpu_prefix` (which flushes).
    if !resident_pages(va as *const c_void, len, 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80)
        && readable_run(va as *const c_void, len) < len
    {
        return None;
    }
    let match_base = |r: &Range| -> Option<usize> {
        r.vas().find(|&b| va >= b && end <= b.saturating_add(r.data.len()))
    };
    let build_span = |r: &Range, base: usize| -> Option<ExportSpan> {
        let rel = va - base;
        let src_off = r.lo.checked_add(rel)?;
        let src_end = src_off.checked_add(len)?;
        if src_end > r.lo.saturating_add(r.data.len()) {
            return None;
        }
        let src_off_u32 = u32::try_from(src_off).ok()?;
        let _ = u32::try_from(src_end).ok()?;
        let guest = std::slice::from_raw_parts(va as *const u8, len);
        if r.data[rel..rel + len] != *guest {
            return None;
        }
        Some(ExportSpan {
            src_buf: r.buf.as_ptr(),
            src_off: src_off_u32,
            dword: r.dword,
            range_gen: r.range_gen,
        })
    };
    let alias_check = {
        let _no_suspend = enter_no_suspend();
        let g = arc.lock().unwrap_or_else(|e| e.into_inner());
        let r = find_span_range(&g, va, len, clean_own)?;
        let base = match_base(r)?;
        if r.host != Some(r.epoch())
            || r.buf.as_ptr().is_null()
            || r.range_gen == 0
        {
            return None;
        }
        if let Some(o) = &r.own {
            if base != r.va[0] && o.map_epoch != era32::map_epoch() { return None; }
            if r.dirty && memory_changes::after(o.changes, va, end).is_none_or(|p| !p.is_empty()) {
                return None;
            }
            if !r.dirty {
                let rel = va - base;
                if r.vas().any(|b| {
                    let a = b.saturating_add(rel);
                    g.queued_in(a, a.saturating_add(len)) || other_context_dirty(&arc, a, len)
                }) {
                    return None;
                }
            }
        }
        if r.va[1] == 0 || r.va[1] == r.va[0] {
            return build_span(r, base);
        }
        (r.va[0], r.va[1], r.data.len(), r.range_gen, base)
    };
    let (va0, va1, data_len, gen0, base) = alias_check;
    // Prove dual-VA aliasing outside `Mutex<Inner>` and `_no_suspend` to preserve lock order.
    let proven = crate::hle::kernelx::mirrors::same_backing(va0, va1, data_len)
        || era32::same_backing(va0, va1, data_len);
    if !proven {
        return None;
    }
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    let r = find_span_range(&g, va, len, clean_own)?;
    if r.va != [va0, va1]
        || r.data.len() != data_len
        || r.range_gen != gen0
        || r.host != Some(r.epoch())
        || r.buf.as_ptr().is_null()
    {
        return None;
    }
    build_span(r, base)
}

/// The range whose data is still the result of the export `src` after it has landed, with the
/// offset of `va` in it. `src` is a host buffer, an offset in it, a `range_gen` and a byte swap.
/// A refused dword and an overwritten view end `host`, new guest bytes end `range_gen`.
fn landed_range(g: &Inner, va: usize, len: usize, src: (usize, u32, u64, u32)) -> Option<(&Range, usize)> {
    let (buf, off, range_gen, _) = src;
    let end = va.checked_add(len)?;
    let r = g.ranges.iter().find(|r| range_gen != 0 && r.range_gen == range_gen)?;
    if r.dirty || r.buf.as_ptr() as usize != buf || r.host != Some(r.epoch()) {
        return None;
    }
    let rel = (off as usize).checked_sub(r.lo)?;
    let inside = |b: usize| {
        b.checked_add(rel) == Some(va) && end <= b.saturating_add(r.data.len())
    };
    r.vas().any(inside).then_some((r, rel))
}

/// True if the export `src` has landed at `va` and no later one has replaced it. What the title
/// has written since is unknown, so the caller needs a clean watch token or `export_landed`.
pub(super) unsafe fn export_current(
    this: *mut c_void, va: usize, len: usize, src: (usize, u32, u64, u32),
) -> bool {
    let Some(arc) = state_arc(this, false) else { return false };
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    landed_range(&g, va, len, src).is_some()
}

/// As `export_current`, for a compute output only. False if a value or another export for this
/// memory still waits.
pub(super) unsafe fn output_current(
    this: *mut c_void, va: usize, len: usize, src: (usize, u32, u64, u32),
) -> bool {
    if OWN_COUNT.load(Ordering::Acquire) == 0 || overlaps_dirty(va, len) { return false; }
    let Some(arc) = state_arc(this, false) else { return false };
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    landed_range(&g, va, len, src).is_some_and(|(r, _)| r.own.is_some())
}

/// True if the export `src` has landed at `va` and guest memory still holds the same bytes. What
/// was made from the export on the GPU is up to date then.
pub(super) unsafe fn export_landed(
    this: *mut c_void, va: usize, len: usize, src: (usize, u32, u64, u32),
) -> bool {
    let Some(arc) = state_arc(this, false) else { return false };
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    landed_range(&g, va, len, src).is_some_and(|(r, rel)| holds_bytes(va, &r.data[rel..rel + len]))
}

/// True if guest memory at `va` holds `bytes`.
fn holds_bytes(va: usize, bytes: &[u8]) -> bool {
    // Another thread can unmap the memory meanwhile, so it isn't read directly.
    super::constant_ring::equals_guest(va, bytes)
}

/// The buffers behind the host views at u56, u60 and u61, 0 without a view. `None` if the GPU can
/// also write one as a stream output or a target, which nobody notices.
pub(super) unsafe fn view_buffers(views: &[RetainedPc; 3]) -> Option<[usize; 3]> {
    let mut bufs = [0; 3];
    for (out, view) in bufs.iter_mut().zip(views).filter(|(_, v)| !v.as_ptr().is_null()) {
        let res = resource_of(view.as_ptr());
        let get_type: unsafe extern "system" fn(*mut c_void, *mut u32) = std::mem::transmute(pc_slot(res.as_ptr(), 7));
        let mut dim = 0u32;
        get_type(res.as_ptr(), &mut dim);
        if dim != 1 { return None; } // D3D11_RESOURCE_DIMENSION_BUFFER
        let get_desc: unsafe extern "system" fn(*mut c_void, *mut D3D11_BUFFER_DESC) =
            std::mem::transmute(pc_slot(res.as_ptr(), 10));
        let mut d = D3D11_BUFFER_DESC::default();
        get_desc(res.as_ptr(), &mut d);
        if d.BindFlags & 0x70 != 0 { return None; }
        *out = res.as_ptr() as usize;
    }
    Some(bufs)
}

/// True if `bufs` (see `view_buffers`) are the ones that are followed here, and the bound vertex
/// shader exports. The last one may be missing, but not be the buffer of an export.
pub(super) unsafe fn views_followed(this: *mut c_void, bufs: &[usize; 3]) -> bool {
    let Some(arc) = state_arc(this, false) else { return false };
    let _no_suspend = enter_no_suspend();
    let g = arc.lock().unwrap_or_else(|e| e.into_inner());
    let own = [&g.byte.buf, &g.dword.buf, &g.note].map(|b| b.as_ptr() as usize);
    // Writes from elsewhere are only noticed for `VIEWS`.
    g.shader
        && (own[2] == 0 || !own[..2].contains(&own[2]))
        && bufs[..2] == own[..2]
        && (bufs[2] == 0 || bufs[2] == own[2])
        && VIEWS.iter().zip(own).all(|(v, o)| v.load(Ordering::Acquire) == o)
}

/// True if a draw that left `left` (see `finish`) would change nothing if it ran again with the
/// same inputs. It is a use of the ranges as well.
pub(super) unsafe fn unchanged(this: *mut c_void, left: &mut [(usize, u64)]) -> bool {
    let Some(arc) = state_arc(this, false) else { return false };
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    // As in `begin`: the thread is using the context, so the helper stays away from it, and queued
    // values must not wait longer because draws are left out.
    g.owner_tid = cur_tid();
    g.used_us = now_us();
    if g.fence.is_some() && !g.queued.is_empty() {
        land_ready(&mut g);
        sync_dirty_entry(&arc, entry_meta(&mut g));
    }
    if left.is_empty() || g.detached || g.flush_requested { return false; }
    for l in left {
        let Some(at) = g.unchanged(*l) else { return false };
        l.0 = at;
        g.clock += 1;
        g.ranges[at].used = g.clock;
    }
    true
}

/// Call it after `finish`, which returned `new`, if an earlier draw with the same inputs left `old`.
/// True if `old` is still good or can get so when a copy lands. Else `new` has to replace it. As
/// more draws into the same ranges may follow, `copy` reads back now what this one left.
pub(super) unsafe fn observe(
    this: *mut c_void, old: &mut [(usize, u64)], new: &[(usize, u64)], copy: bool,
) -> bool {
    let Some(arc) = state_arc(this, false) else { return false };
    let v2 = &*(this as *const D3D11ContextXV2Obj);
    let _no_suspend = enter_no_suspend();
    let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
    let good = old.len() == new.len() && old.iter().zip(new).all(|(o, n)| {
        g.ranges.get(n.0).is_some_and(|r| r.has_seen(o.1) || r.copies.iter().any(|c| c.last == o.1))
    });
    if good {
        for (o, n) in old.iter_mut().zip(new) { o.0 = n.0; }
        return true;
    }
    if !copy || g.inner.is_null() { return false; }
    let (inner, mut copied) = (g.inner, false);
    for &(at, gen) in new {
        let Some(r) = g.ranges.get_mut(at) else { continue };
        if !r.dirty || r.range_gen != gen || r.host != Some(r.epoch()) { continue; }
        if r.idle.is_empty() {
            if r.copies.len() >= MAX_COPIES { continue; }
            let Some(staging) = new_staging(v2, r.data.len()) else { continue };
            r.idle.push(staging);
        }
        copied |= r.fetch(inner);
    }
    if copied { g.signal(); }
    false
}

/// Marks exported ranges dirty after a draw; flushes synchronously at `BATCH_LIMIT`. Returns what
/// the draw left: each range with its new `range_gen`. Empty if that isn't all.
pub(super) unsafe fn finish(
    this: *mut c_void, _inner: *mut c_void, exports: Vec<usize>, _draw: [u32; 4],
) -> Vec<(usize, u64)> {
    let mut left = Vec::with_capacity(exports.len());
    if exports.is_empty() { return left; }
    let Some(arc) = state_arc(this, false) else { return left };
    let tid = cur_tid();
    let _no_suspend = enter_no_suspend();
    let meta = {
        let mut g = arc.lock().unwrap_or_else(|e| e.into_inner());
        let ready_for = g.drawing.take();
        if g.detached { return left; }
        g.owner_tid = tid;
        g.used_us = now_us();
        for &i in &exports {
            if let Some(r) = g.ranges.get_mut(i) {
                let view = usize::from(r.dword);
                let host_now = r.epoch();
                // A flush since `begin` clears `host` if the title has changed a dword of the
                // range. Only exports have written the host view, so the result still counts.
                // `land` compares each dword with guest memory again.
                if ready_for.is_some_and(|e| e[view] == host_now) { r.host = Some(host_now); }
                r.range_gen = WRITE_GEN.fetch_add(1, Ordering::Relaxed);
                if !r.dirty { r.first_gen = r.range_gen; }
                if let Some(c) = r.copies.back_mut().filter(|c| c.next_gen == 0) { c.next_gen = r.range_gen; }
                r.dirty = true;
                r.open = false;
                left.push((i, r.range_gen));
            }
        }
        if g.missed || left.len() != exports.len() { left.clear(); }
        // The draw wrote these bytes of the host view. Another entry for them (the other view was
        // elsewhere then) has to upload its data again before it is used.
        for &i in &exports {
            let Some(r) = g.ranges.get(i) else { continue };
            let (buf, lo, hi) = (r.buf.as_ptr(), r.lo, r.lo + r.data.len());
            for (j, o) in g.ranges.iter_mut().enumerate() {
                if !o.dirty && o.buf.as_ptr() == buf && o.overlaps(lo, hi) && !exports.contains(&j) { o.host = None; }
            }
        }
        g.dirty = g.ranges.iter().filter(|r| r.dirty).count();
        g.dirty_draws = g.dirty_draws.saturating_add(1);
        if g.dirty_draws >= BATCH_LIMIT {
            flush_dirty_inner(&mut g, None, None, false, true);
        }
        entry_meta(&mut g)
    };
    sync_dirty_entry(&arc, meta);
    left
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::queries::{device_timestamp, wait_on_address, write_timestamp, WAIT_TIMEOUT_HR};
    use windows::Win32::Graphics::Direct3D11::{
        ID3D11Buffer, ID3D11ShaderResourceView, ID3D11Texture2D, D3D11_MAP_READ, D3D11_QUERY, D3D11_QUERY_DESC,
    };
    use crate::gpu::recomp::runner::skip_test;

    #[test]
    fn ctx_draw_expanded_fallback_auto_and_indirect_track_memexport() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        #[repr(C)]
        struct DummyBuf { vtbl: *const usize }
        #[repr(C)]
        struct MockDev { vtbl: *const usize, bufs: Vec<Box<DummyBuf>> }
        #[repr(C)]
        struct MockCtx {
            vtbl: *const usize,
            draw_indexed: Vec<(u32, u32, i32)>,
            draw_non_indexed: u32,
            draw_auto: u32,
            draw_idx_ind: Vec<u32>,
            draw_ind: Vec<u32>,
            updates: u32,
        }
        unsafe extern "system" fn noop(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn create_buf(
            this: *mut c_void, _: *const D3D11_BUFFER_DESC, _: *const D3D11_SUBRESOURCE_DATA, out: *mut *mut c_void,
        ) -> HRESULT {
            let d = &mut *(this as *mut MockDev);
            let mut buf = Box::new(DummyBuf { vtbl: d.vtbl });
            *out = ptr::addr_of_mut!(*buf).cast();
            d.bufs.push(buf);
            S_OK
        }
        unsafe extern "system" fn draw_indexed(this: *mut c_void, count: u32, start: u32, base: i32) {
            (&mut *(this as *mut MockCtx)).draw_indexed.push((count, start, base));
        }
        unsafe extern "system" fn draw(this: *mut c_void, _: u32, _: u32) {
            (&mut *(this as *mut MockCtx)).draw_non_indexed += 1;
        }
        unsafe extern "system" fn draw_auto(this: *mut c_void) {
            (&mut *(this as *mut MockCtx)).draw_auto += 1;
        }
        unsafe extern "system" fn draw_idx_ind(this: *mut c_void, _: *mut c_void, off: u32) {
            (&mut *(this as *mut MockCtx)).draw_idx_ind.push(off);
        }
        unsafe extern "system" fn draw_ind(this: *mut c_void, _: *mut c_void, off: u32) {
            (&mut *(this as *mut MockCtx)).draw_ind.push(off);
        }
        unsafe extern "system" fn update_sub(
            this: *mut c_void, _: *mut c_void, _: u32, _: *const D3D11BoxRaw, _: *const c_void, _: u32, _: u32,
        ) {
            (&mut *(this as *mut MockCtx)).updates += 1;
        }
        unsafe extern "system" fn set_ib(_: *mut c_void, _: *mut c_void, _: u32, _: u32) {}
        unsafe extern "system" fn set_topo(_: *mut c_void, _: u32) {}
        unsafe extern "system" fn get_ib(_: *mut c_void, out: *mut *mut c_void, fmt: *mut u32, off: *mut u32) {
            *out = ptr::null_mut();
            *fmt = 0;
            *off = 0;
        }
        static DVT: OnceLock<[usize; 4]> = OnceLock::new();
        static CVT: OnceLock<[usize; 81]> = OnceLock::new();
        let dvt = DVT.get_or_init(|| {
            let mut v = [0usize; 4];
            v[1] = noop as usize;
            v[2] = noop as usize;
            v[3] = create_buf as usize;
            v
        });
        let cvt = CVT.get_or_init(|| {
            let mut v = [0usize; 81];
            v[1] = noop as usize;
            v[2] = noop as usize;
            v[12] = draw_indexed as usize;
            v[13] = draw as usize;
            v[19] = set_ib as usize;
            v[24] = set_topo as usize;
            v[38] = draw_auto as usize;
            v[39] = draw_idx_ind as usize;
            v[40] = draw_ind as usize;
            v[48] = update_sub as usize;
            v[80] = get_ib as usize;
            v
        });
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Stream { base: 0, start: 0, count: 4, size: 4 } -> range (0, 16), dword = true.
        let _regs = VertexRegs::set(&[[1 << 30, 0x4b00_0000, 6 << 8, (0x96 << 23) | 4]]);
        unsafe {
            set_multithread_protected(true);
            let page = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!page.is_null());
            let mut dev = Box::new(MockDev { vtbl: dvt.as_ptr(), bufs: Vec::new() });
            let mut export_buf = Box::new(DummyBuf { vtbl: dvt.as_ptr() });
            let mut mctx = Box::new(MockCtx {
                vtbl: cvt.as_ptr(),
                draw_indexed: Vec::new(),
                draw_non_indexed: 0,
                draw_auto: 0,
                draw_idx_ind: Vec::new(),
                draw_ind: Vec::new(),
                updates: 0,
            });
            let mut dw = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: (dev.as_mut() as *mut MockDev).cast(),
                ctx_wrapper: ptr::null_mut(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = (dw.as_mut() as *mut D3D11DeviceXObj).cast();
            ctx.inner = (mctx.as_mut() as *mut MockCtx).cast();
            let this: *mut c_void = (ctx.as_mut() as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            {
                let mut g = arc.lock().unwrap();
                g.shader = true;
                g.inner = ctx.inner;
                g.dword = Target {
                    va: page as usize,
                    len: 64,
                    buf: RetainedPc::from_raw(ptr::addr_of_mut!(*export_buf).cast()),
                };
            }

            let clear_dirty = || -> u64 {
                let mut g = arc.lock().unwrap();
                let prev = g.ranges[0].range_gen;
                g.ranges[0].dirty = false;
                g.dirty = 0;
                prev
            };
            let assert_finished = |prev_gen: u64, label: &str| {
                let g = arc.lock().unwrap();
                assert_eq!(g.ranges.len(), 1, "{label}: expected one export range");
                assert!(g.ranges[0].dirty, "{label}: finish did not mark range dirty");
                assert!(g.ranges[0].range_gen > prev_gen, "{label}: finish did not bump range_gen");
            };

            // 1) DI_PT_QUADLIST (19) expanded draw.
            let qtopo = (19u64 << 41) | 65;
            ctx.udm_topology = qtopo;
            ctx.last_topology = qtopo;
            ctx_draw(this, 4, 2);
            assert_eq!(mctx.draw_indexed, [(6, 0, 2)]);
            assert_eq!(mctx.draw_non_indexed, 0);
            assert_finished(0, "quadlist");

            // 2) DI_PT_TRIFAN (5) expanded draw.
            let prev = clear_dirty();
            let ftopo = (5u64 << 41) | 65;
            ctx.udm_topology = ftopo;
            ctx.last_topology = ftopo;
            ctx_draw(this, 4, 3);
            assert_eq!(mctx.draw_indexed, [(6, 0, 2), (6, 0, 3)]);
            assert_eq!(mctx.draw_non_indexed, 0);
            assert_finished(prev, "trifan");

            // 3) Failed expansion (null dev_wrapper) falls back to plain Draw.
            let prev = clear_dirty();
            ctx.udm_topology = qtopo;
            ctx.last_topology = qtopo;
            let saved_dw = ctx.dev_wrapper;
            ctx.dev_wrapper = ptr::null_mut();
            ctx_draw(this, 4, 5);
            ctx.dev_wrapper = saved_dw;
            assert_eq!(mctx.draw_non_indexed, 1);
            assert_finished(prev, "quadlist_fallback");

            // 4) DrawAuto.
            let prev = clear_dirty();
            ctx_draw_auto(this);
            assert_eq!(mctx.draw_auto, 1);
            assert_finished(prev, "draw_auto");

            // 5) DrawIndexedInstancedIndirect.
            let prev = clear_dirty();
            ctx_draw_indexed_instanced_indirect(this, ptr::null_mut(), 16);
            assert_eq!(mctx.draw_idx_ind, [16]);
            assert_finished(prev, "draw_indexed_instanced_indirect");

            // 6) DrawInstancedIndirect.
            let prev = clear_dirty();
            ctx_draw_instanced_indirect(this, ptr::null_mut(), 32);
            assert_eq!(mctx.draw_ind, [32]);
            assert_finished(prev, "draw_instanced_indirect");

            assert!(mctx.updates >= 1, "begin should upload the export range on first draw");
            detach(this);
            // QUAD_IBS / FAN_IBS retain raw pointers keyed by `pc_dev as usize`.
            std::mem::forget(dev.bufs);
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    fn shader(op: u32, reg: u32) -> Vec<u8> {
        let code = [0x10050u32, 7, op | (4 << 24), 0x0011_e000, reg, 0x4444, 0x0100_003e];
        let mut b = b"DXBC".to_vec();
        for w in [0u32, 0, 0, 0, 1, 0, 1, 36] { b.extend(w.to_le_bytes()); }
        b.extend(b"SHEX");
        b.extend((code.len() as u32 * 4).to_le_bytes());
        for w in code { b.extend(w.to_le_bytes()); }
        b
    }

    #[test]
    fn finds_export_views_only() {
        assert!(declared(&shader(0x9c, 56)) && declared(&shader(0x9c, 60)));
        assert!(!declared(&shader(0x9c, 61))); // assert buffer
        assert!(!declared(&shader(0x9c, 0)) && !declared(&shader(0x58, 60)));
        assert!(!declared(&shader(0x9c, 60)[..50]) && !declared(b"DXBC"));
    }

    #[test]
    fn decodes_stream_constants() {
        let s = Stream::decode([0x4000_0000 | 0x1000, 0x4b00_0002, 6 << 8, 0x4b00_0010]).unwrap();
        assert_eq!((s.base, s.size, s.range()), (0x4000, 4, (0x4008, 0x4040)));
        assert_eq!(Stream::decode([0x4000_1000, 0x4b00_0001, 2 << 8, 0x4b00_0006]).unwrap().range(), (0x4000, 0x4008));
        assert!(Stream::decode([0x3f80_0000; 4]).is_none());
        assert!(Stream::decode([0x4000_1000, 0x4b00_0010, 6 << 8, 0x4b00_0010]).is_none());
    }

    #[test]
    fn merges_only_changed_dwords() {
        let mut data = vec![0u8; 5000];
        let mut result = data.clone();
        assert_eq!(merge(&mut data, &result, true, |_, _| panic!("nothing changed")), 0);
        result[4096..4100].copy_from_slice(&[1, 2, 3, 4]);
        result[8..12].copy_from_slice(&[5, 6, 7, 8]);
        let mut writes = Vec::new();
        assert_eq!(merge(&mut data, &result, true, |at, d| writes.push((at, d))), 2);
        assert_eq!(writes, [(8, [8, 7, 6, 5]), (4096, [4, 3, 2, 1])]);
        assert_eq!(data[4096..4100], [4, 3, 2, 1]);
        assert_eq!(merge(&mut data, &result, true, |_, _| panic!("already merged")), 0);
        assert_eq!(merge(&mut data, &result, false, |_, _| {}), 2); // byte view: no swap
    }

    #[test]
    fn numbers_writes_per_range() {
        let mut list = Vec::new();
        assert!(note(&mut list, 0, 16) && note(&mut list, 16, 32) && note(&mut list, 0, 16));
        assert_eq!(list, [(0, 16, 3), (16, 32, 2)]);
        while list.len() < WRITTEN_CAP { let n = list.len() * 16; assert!(note(&mut list, n, n + 16)); }
        assert!(note(&mut list, 0, 16)); // a known range still fits
        assert!(!note(&mut list, 1 << 20, 2 << 20) && list.is_empty());
    }

    #[test]
    fn other_range_va_checks_bounds_and_overflow() {
        assert_eq!(other_range_va(0, 64, 0, 16), 0);
        assert_eq!(other_range_va(0x1000, 64, 8, 64), 0x1008);
        assert_eq!(other_range_va(0x1000, 64, 8, 65), 0);
        assert_eq!(other_range_va(usize::MAX - 4, usize::MAX, 8, 16), 0);
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[repr(C)]
    struct MockObj { vtbl: *const usize, id: usize }

    #[repr(C)]
    struct MockCtx {
        vtbl: *const usize,
        gpu: [Vec<u8>; 2],
        stg: [Vec<u8>; 2],
        ops: Vec<(u8, usize)>,
    }

    fn mock_vtbl() -> &'static [usize; 47] {
        unsafe extern "system" fn query(_: *mut c_void, _: *const c_void, _: *mut *mut c_void) -> HRESULT { E_NOINTERFACE }
        unsafe extern "system" fn rel(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn copy(
            c: *mut c_void, dst: *mut c_void, _: u32, _: u32, _: u32, _: u32,
            _: *mut c_void, _: u32, _: *const D3D11BoxRaw,
        ) {
            let m = &mut *(c as *mut MockCtx);
            let id = (*(dst as *const MockObj)).id;
            m.stg[id].clear();
            m.stg[id].extend_from_slice(&m.gpu[id]);
            m.ops.push((b'C', id));
        }
        unsafe extern "system" fn map(
            c: *mut c_void, dst: *mut c_void, _: u32, _: u32, _: u32,
            out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            let m = &mut *(c as *mut MockCtx);
            let id = (*(dst as *const MockObj)).id;
            m.ops.push((b'M', id));
            (*out).p_data = m.stg[id].as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(c: *mut c_void, dst: *mut c_void, _: u32) {
            let m = &mut *(c as *mut MockCtx);
            m.ops.push((b'U', (*(dst as *const MockObj)).id));
        }
        static V: std::sync::OnceLock<[usize; 47]> = std::sync::OnceLock::new();
        V.get_or_init(|| {
            let mut v = [0usize; 47];
            v[0] = query as usize;
            v[2] = rel as usize;
            v[14] = map as usize;
            v[15] = unmap as usize;
            v[46] = copy as usize;
            v
        })
    }

    fn mock_range(va: [usize; 2], len: usize, id: usize, host: Option<u64>) -> Range {
        let vtbl = mock_vtbl().as_ptr();
        let buf = Box::into_raw(Box::new(MockObj { vtbl, id }));
        let stg = Box::into_raw(Box::new(MockObj { vtbl, id }));
        Range {
            dword: false, lo: 0, va, data: vec![0; len], host,
            buf: RetainedPc(buf.cast()), idle: vec![RetainedPc(stg.cast())], copies: VecDeque::new(),
            dirty: false, used: 0, range_gen: 0, first_gen: 0, seen: VecDeque::new(), open: false,
            own: None,
        }
    }

    unsafe fn make_ctx(mock: &mut MockCtx) -> Box<D3D11ContextXV2Obj> {
        let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
        ctx.abi_v2 = 1;
        ctx.inner = (mock as *mut MockCtx).cast();
        ctx
    }

    fn mock_ctx(g0: &[u8], g1: &[u8]) -> MockCtx {
        MockCtx {
            vtbl: mock_vtbl().as_ptr(),
            gpu: [g0.to_vec(), g1.to_vec()],
            stg: [vec![0; g0.len()], vec![0; g1.len()]],
            ops: Vec::new(),
        }
    }

    #[test]
    fn take_skips_unwritable_and_reused_guest_memory() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let va = guest.as_mut_ptr() as usize;
        let mut ctx = mock_ctx(&[1, 2, 3, 4, 5, 6, 7, 8], &[]);
        let inner = (&mut ctx as *mut MockCtx).cast();
        // The title reused the first dword, the second one is untouched.
        guest[0..4].copy_from_slice(&[9; 4]);
        let mut r = mock_range([va, 0], 8, 0, Some(overwritten_epoch(false)));
        unsafe {
            r.fetch(inner);
            r.take(inner);
        }
        assert_eq!(&guest[..], &[9, 9, 9, 9, 5, 6, 7, 8]);
        assert_eq!(r.host, None);
        let mut r = mock_range([0x1000, 0], 8, 0, Some(0));
        unsafe {
            r.fetch(inner);
            r.take(inner);
        }
        assert_eq!(r.host, None);
        unsafe extern "system" fn fail_map(
            _: *mut c_void, _: *mut c_void, _: u32, _: u32, _: u32, _: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT { -1 }
        let mut fvt = *mock_vtbl();
        fvt[14] = fail_map as usize;
        let mut fctx = MockCtx { vtbl: fvt.as_ptr(), gpu: [vec![0; 8], vec![]], stg: [vec![0; 8], vec![]], ops: Vec::new() };
        let mut rf = mock_range([va, 0], 8, 0, Some(overwritten_epoch(false)));
        unsafe {
            rf.fetch((&mut fctx as *mut MockCtx).cast());
            rf.take((&mut fctx as *mut MockCtx).cast());
        }
        assert_eq!(rf.host, None);
    }

    #[test]
    fn landing_ends_the_watch_only_of_pages_that_change() {
        use crate::hle::d3d11x::tex_watch::tests as watch;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE,
        };
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _watch = watch::lock();
        unsafe {
            let p = VirtualAlloc(ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            let va = p as usize;
            assert_ne!(va, 0);
            let pages = [va, va + 4096];
            let prot = || pages.map(|a| page_protect(a));
            // Returns the protection afterwards, or `None` if another test has ended the watch.
            let land = |result: &[u8]| {
                let epochs = watch::epochs();
                watch::watch_pages(&pages);
                let mut data = mock_range([va, 0], 8192, 0, Some(overwritten_epoch(false)));
                data.data.copy_from_slice(std::slice::from_raw_parts(va as *const u8, 8192));
                let mut ctx = mock_ctx(result, &[]);
                data.fetch((&mut ctx as *mut MockCtx).cast());
                data.take((&mut ctx as *mut MockCtx).cast());
                assert!(data.host.is_some());
                assert_eq!(std::slice::from_raw_parts(va as *const u8, 8192), result);
                let after = prot();
                (watch::epochs() == epochs).then_some(after)
            };
            let mut result = vec![0u8; 8192];
            // The draw has written what was there before.
            let same = (0..100).find_map(|_| land(&result));
            assert_eq!(same, Some([PAGE_READONLY; 2]));
            // Now it changes one dword of the second page.
            let one = (1..100).find_map(|n| {
                result[4096 + 8] = n;
                watch::rest();
                land(&result)
            });
            assert_eq!(one, Some([PAGE_READONLY, PAGE_READWRITE]));

            crate::hle::d3d11x::tex_watch::unprotect_all();
            assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn va_overflow_does_not_poison_written() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 16];
        let mut ctx = mock_ctx(&[3; 16], &[]);
        let inner = (&mut ctx as *mut MockCtx).cast();
        let mut r = mock_range([guest.as_mut_ptr() as usize, usize::MAX - 4], 16, 0, Some(0));
        unsafe {
            r.fetch(inner);
            r.take(inner);
        }
        assert_eq!(guest, [3; 16]);
        assert!(!WRITTEN.is_poisoned());
    }

    #[test]
    fn defers_fence_flushes_until_matching_is_fence_pending() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut mock = mock_ctx(&[1, 2, 3, 4, 0, 0, 0, 0], &[]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            arc.lock().unwrap().ranges.push(mock_range([guest.as_mut_ptr() as usize, 0], 8, 0, host));
            finish(this, ctx.inner, vec![0], [0; 4]);
            note_fence(this, 10);
            assert_eq!(flush_for_fence(9), 0);
            assert!(mock.ops.is_empty());
            assert_eq!(flush_for_fence(10), 0);
            assert_eq!(mock.ops, [(b'C', 0), (b'M', 0), (b'U', 0)]);
            assert_eq!(&guest[0..4], &[1, 2, 3, 4]);
            detach(this);
        }
    }

    #[test]
    fn flush_copies_all_dirty_ranges_before_first_map() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g0 = vec![0u8; 4];
        let mut g1 = vec![0u8; 4];
        let mut mock = mock_ctx(&[1, 2, 3, 4], &[5, 6, 7, 8]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(mock_range([g0.as_mut_ptr() as usize, 0], 4, 0, host));
                g.ranges.push(mock_range([g1.as_mut_ptr() as usize, 0], 4, 1, host));
            }
            finish(this, ctx.inner, vec![0, 1], [0; 4]);
            // Asking for range 0 copies BOTH ranges before mapping range 0.
            before_cpu_read(g0.as_ptr() as usize, 4);
            assert_eq!(mock.ops, [(b'C', 0), (b'C', 1), (b'M', 0), (b'U', 0)]);
            assert_eq!(&g0[..], &[1, 2, 3, 4]);
            assert_eq!(&g1[..], &[0, 0, 0, 0]);
            // Asking for range 1 reuses the already-copied staging buffer without re-copying.
            before_cpu_read(g1.as_ptr() as usize, 4);
            assert_eq!(mock.ops, [(b'C', 0), (b'C', 1), (b'M', 0), (b'U', 0), (b'M', 1), (b'U', 1)]);
            assert_eq!(&g1[..], &[5, 6, 7, 8]);
            detach(this);
        }
    }

    #[test]
    fn reexport_after_fetch_copies_again() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g0 = vec![0u8; 4];
        let mut g1 = vec![0u8; 4];
        let mut mock = mock_ctx(&[1, 2, 3, 4], &[5, 6, 7, 8]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(mock_range([g0.as_mut_ptr() as usize, 0], 4, 0, host));
                g.ranges.push(mock_range([g1.as_mut_ptr() as usize, 0], 4, 1, host));
            }
            finish(this, ctx.inner, vec![0, 1], [0; 4]);
            before_cpu_read(g0.as_ptr() as usize, 4);
            assert_eq!(mock.ops, [(b'C', 0), (b'C', 1), (b'M', 0), (b'U', 0)]);
            // Export range 1 again with new GPU bytes: `fetched` must clear and copy again.
            mock.gpu[1] = vec![9, 10, 11, 12];
            finish(this, ctx.inner, vec![1], [0; 4]);
            before_cpu_read(g1.as_ptr() as usize, 4);
            assert_eq!(
                mock.ops,
                [(b'C', 0), (b'C', 1), (b'M', 0), (b'U', 0), (b'C', 1), (b'M', 1), (b'U', 1)]
            );
            assert_eq!(&g1[..], &[9, 10, 11, 12]);
            detach(this);
        }
    }

    #[test]
    fn dirty_range_dropped_when_overwritten_before_flush() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut mock = mock_ctx(&[99; 8], &[]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(mock_range([guest.as_mut_ptr() as usize, 0], 8, 0, host));
                g.ranges[0].dirty = true;
                g.dirty = 1;
            }
            OVERWRITTEN[0].fetch_add(1, Ordering::Release);
            {
                let mut g = arc.lock().unwrap();
                flush_dirty_inner(&mut g, None, None, false, false);
                assert_eq!(g.dirty, 0);
                assert_eq!(g.ranges[0].host, None);
            }
            assert!(mock.ops.is_empty());
            assert_eq!(&guest[0..4], &[0, 0, 0, 0]);
            detach(this);
        }
    }

    #[test]
    fn cross_thread_flush_and_overwrite_respect_mt_protected() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut mock = mock_ctx(&[7, 8, 9, 10, 0, 0, 0, 0], &[]);
        unsafe {
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            {
                let mut g = arc.lock().unwrap();
                g.owner_tid = cur_tid().wrapping_add(1);
                g.ranges.push(mock_range([guest.as_mut_ptr() as usize, 0], 8, 0, host));
                g.ranges[0].dirty = true;
                g.dirty = 1;
                g.fences.push((42, u64::MAX));
                sync_dirty_entry(&arc, entry_meta(&mut g));
            }
            set_multithread_protected(false);
            assert_eq!(flush_for_fence(42), 1);
            assert!(mock.ops.is_empty());
            assert!(arc.lock().unwrap().flush_requested);
            settle_or_drop_for_overwrite(None);
            assert!(mock.ops.is_empty());
            assert_eq!(arc.lock().unwrap().dirty, 0);
            assert_eq!(arc.lock().unwrap().ranges[0].host, None);
            {
                let mut g = arc.lock().unwrap();
                g.ranges[0].host = Some(overwritten_epoch(false));
                g.ranges[0].dirty = true;
                g.dirty = 1;
                g.fences.push((43, u64::MAX));
                sync_dirty_entry(&arc, entry_meta(&mut g));
            }
            set_multithread_protected(true);
            assert_eq!(flush_for_fence(43), 0);
            assert_eq!(&guest[0..4], &[7, 8, 9, 10]);
            detach(this);
        }
    }

    #[test]
    fn detach_unregisters_and_stops_cross_thread_access() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 8];
        let mut mock = mock_ctx(&[1; 8], &[]);
        unsafe {
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(false));
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(mock_range([guest.as_mut_ptr() as usize, 0], 8, 0, host));
                g.ranges[0].dirty = true;
                g.dirty = 1;
                g.fences.push((5, u64::MAX));
                sync_dirty_entry(&arc, entry_meta(&mut g));
            }
            assert!(DIRTY_COUNT.load(Ordering::Acquire) >= 1);
            detach(this);
            assert!(arc.lock().unwrap().detached);
            assert_eq!(flush_for_fence(5), 0);
            assert!(mock.ops.is_empty());
        }
    }

    #[test]
    fn find_gpu_span_checks_coverage_readability_and_proven_alias() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_NOACCESS, PAGE_READWRITE,
        };
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            set_multithread_protected(true);
            let page = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            let page2 = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!page.is_null() && !page2.is_null());
            let (va, alias) = (page as usize, page2 as usize);
            let mut mock = mock_ctx(&[1, 2, 3, 4], &[]);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(true));
            let mut r = mock_range([va, 0], 4, 0, host);
            r.dword = true;
            r.lo = 16;
            let bp = r.buf.as_ptr();
            arc.lock().unwrap().ranges.push(r);

            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            // The pages are asked only if an export is there.
            let asked = || PAGE_CHECKS.with(|n| n.replace(0));
            asked();
            let far = Box::new([0u8; 16]);
            assert!(find_gpu_span(this, far.as_ptr() as usize, 4, false).is_none());
            assert!(find_gpu_span(this, va + 4, 4, false).is_none());
            assert_eq!(asked(), 0);
            let span = find_gpu_span(this, va, 4, false).unwrap();
            assert_eq!(asked(), 1);
            assert_eq!((span.src_buf, span.src_off, span.dword), (bp, 16, true));
            assert!(span.range_gen > 0);
            assert!(find_gpu_span(this, va, 8, false).is_none());

            // Unproven distinct dual-target alias must still be declined on both addresses.
            arc.lock().unwrap().ranges[0].va[1] = va + 16;
            assert!(find_gpu_span(this, va, 4, false).is_none());
            assert!(find_gpu_span(this, va + 16, 4, false).is_none());

            // Proven paired GPU/CPU alias is accepted on both va[0] and va[1].
            arc.lock().unwrap().ranges[0].va[1] = alias;
            let meta = entry_meta(&mut arc.lock().unwrap());
            sync_dirty_entry(&arc, meta);
            assert!(find_gpu_span(this, alias, 4, false).is_none());
            {
                let _pair = crate::hle::kernelx::mirrors::test_pair_guard(alias, va, 4096);
                let s0 = find_gpu_span(this, va, 4, false).unwrap();
                let s1 = find_gpu_span(this, alias, 4, false).unwrap();
                assert_eq!((s0.src_buf, s0.src_off), (bp, 16));
                assert_eq!((s1.src_buf, s1.src_off), (bp, 16));
            }
            arc.lock().unwrap().ranges[0].va[1] = 0;

            // CPU modification invalidates span.
            ptr::write_volatile(page as *mut u8, 0xAA);
            assert!(find_gpu_span(this, va, 4, false).is_none());
            ptr::write_volatile(page as *mut u8, 0);

            // PAGE_NOACCESS is rejected without faulting or flushing dirty exports.
            let mut old_prot = 0u32;
            assert_ne!(VirtualProtect(page, 4096, PAGE_NOACCESS, &mut old_prot), 0);
            assert!(find_gpu_span(this, va, 4, false).is_none());
            assert!(mock.ops.is_empty());
            assert_eq!(arc.lock().unwrap().dirty, 1);
            assert_ne!(VirtualProtect(page, 4096, PAGE_READWRITE, &mut old_prot), 0);
            assert!(find_gpu_span(this, va, 4, false).is_some());

            // Second context gets a strictly greater global range_gen.
            let mut ctx2 = make_ctx(&mut mock);
            let this2: *mut c_void = (&mut *ctx2 as *mut D3D11ContextXV2Obj).cast();
            let arc2 = state_arc(this2, true).unwrap();
            let mut r2 = mock_range([va, 0], 4, 0, host);
            r2.lo = 16;
            arc2.lock().unwrap().ranges.push(r2);
            finish(this2, ctx2.inner, vec![0], [16, 1, 0, 0]);
            let gen2 = arc2.lock().unwrap().ranges[0].range_gen;
            assert!(gen2 > span.range_gen);

            detach(this2);
            detach(this);
            assert_ne!(VirtualFree(page2, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn ce_inline_vb_forwards_dirty_memexport_on_gpu_without_flush() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let guest_sample = [0x11u8, 0x22, 0x33, 0x44];
        for dword in [false, true] {
            let mut host = guest_sample;
            if dword {
                apply_gcn_endian_swap(&mut host, 2);
            }
            for endian in 0..=3u32 {
                let mut expected = guest_sample;
                apply_gcn_endian_swap(&mut expected, endian);
                let mut via_net = host;
                apply_gcn_endian_swap(&mut via_net, ce_export_net_swap(dword, endian));
                assert_eq!(via_net, expected, "dword={dword} endian={endian}");
            }
        }
        #[repr(C)]
        struct VbObj {
            vtbl: *const usize,
            id: usize,
        }
        #[repr(C)]
        struct MockDev {
            vtbl: *const usize,
            created: Vec<(u32, u32, u32)>,
            bufs: Vec<Box<VbObj>>,
        }
        #[repr(C)]
        struct MockVbCtx {
            vtbl: *const usize,
            copies: Vec<(usize, usize, u32, u32)>,
            binds: Vec<(u32, usize, u32)>,
            maps: usize,
        }
        unsafe extern "system" fn rel(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn create_buf(
            d: *mut c_void,
            desc: *const D3D11_BUFFER_DESC,
            _: *const c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let md = &mut *(d as *mut MockDev);
            let bd = &*desc;
            md.created.push((bd.ByteWidth, bd.Usage.0 as u32, bd.BindFlags));
            let mut b = Box::new(VbObj { vtbl: md.vtbl, id: md.bufs.len() + 1 });
            *out = ptr::addr_of_mut!(*b).cast();
            md.bufs.push(b);
            S_OK
        }
        unsafe extern "system" fn set_vb(
            c: *mut c_void,
            slot: u32,
            _: u32,
            vbs: *const *mut c_void,
            strides: *const u32,
            _: *const u32,
        ) {
            (&mut *(c as *mut MockVbCtx)).binds.push((slot, (*vbs) as usize, *strides));
        }
        unsafe extern "system" fn copy(
            c: *mut c_void,
            dst: *mut c_void,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
            src: *mut c_void,
            _: u32,
            area: *const D3D11BoxRaw,
        ) {
            let a = &*area;
            (&mut *(c as *mut MockVbCtx)).copies.push((dst as usize, src as usize, a.left, a.right));
        }
        unsafe extern "system" fn map(
            c: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: u32,
            _: u32,
            _: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            (&mut *(c as *mut MockVbCtx)).maps += 1;
            S_OK
        }
        unsafe {
            set_multithread_protected(true);
            let mut dev_vt = [0usize; 12];
            dev_vt[2] = rel as usize;
            dev_vt[3] = create_buf as usize;
            let mut ctx_vt = [0usize; 47];
            ctx_vt[2] = rel as usize;
            ctx_vt[14] = map as usize;
            ctx_vt[18] = set_vb as usize;
            ctx_vt[46] = copy as usize;
            let mut mdev = MockDev { vtbl: dev_vt.as_ptr(), created: Vec::new(), bufs: Vec::new() };
            let mut mctx = MockVbCtx {
                vtbl: ctx_vt.as_ptr(),
                copies: Vec::new(),
                binds: Vec::new(),
                maps: 0,
            };
            let mut dev_wrap = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(mdev).cast(),
                ctx_wrapper: ptr::null_mut(),
            };
            let guest = [0u8; 64];
            let va = guest.as_ptr() as usize;
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(dev_wrap).cast();
            ctx.inner = ptr::addr_of_mut!(mctx).cast();
            let this: *mut c_void = ptr::addr_of_mut!(ctx).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(true));
            let mut r = mock_range([va, 0], 64, 0, host);
            r.dword = true;
            r.lo = 64;
            let bp = r.buf.as_ptr();
            arc.lock().unwrap().ranges.push(r);
            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);

            // 1) Identity CE VB bind (u60 + endian=2): allocates DEFAULT VB, copies on GPU.
            assert!(upload_and_bind_ce_inline_vb(this, ctx.inner, 2, va + 16, 32, 16, 2));
            let gpu_vb = ctx.ce_gpu_vbs[2].buf as usize;
            assert_ne!(gpu_vb, 0);
            assert_eq!(mctx.maps, 0);
            assert_eq!(arc.lock().unwrap().dirty, 1);
            assert_eq!(
                mdev.created,
                [(4096, D3D11_USAGE_DEFAULT.0 as u32, D3D11_BIND_VERTEX_BUFFER.0 as u32)]
            );
            assert_eq!(mctx.copies, [(gpu_vb, bp as usize, 80, 112)]);
            assert_eq!(mctx.binds, [(2, gpu_vb, 16)]);

            // 2) Repeat bind with unchanged export gen: cache hit skips CopySubresourceRegion.
            assert!(upload_and_bind_ce_inline_vb(this, ctx.inner, 2, va + 16, 32, 16, 2));
            assert_eq!(mdev.created.len(), 1);
            assert_eq!(mctx.copies.len(), 1);
            assert_eq!(mctx.binds.len(), 2);
            assert_eq!(mctx.maps, 0);

            // 3) New export draw bumps range_gen: reuses DEFAULT VB, issues one fresh GPU copy.
            finish(this, ctx.inner, vec![0], [16, 2, 0, 0]);
            assert!(upload_and_bind_ce_inline_vb(this, ctx.inner, 2, va + 16, 32, 16, 2));
            assert_eq!(mdev.created.len(), 1);
            assert_eq!(mctx.copies.len(), 2);
            assert_eq!(mctx.binds.len(), 3);
            assert_eq!(mctx.maps, 0);

            // 4) Unaligned mismatched-endian request declines GPU copy without touching pc_dev.
            let span = find_gpu_span(this, va + 16, 30, false).unwrap();
            assert!(!upload_and_bind_ce_gpu_vb(this, ctx.inner, 2, span, 30, 15, 0));
            assert_eq!(mctx.maps, 0);

            // 5) A dword export is swapped by aligned dwords, so an unaligned request
            // with the same byte order declines too.
            let span = find_gpu_span(this, va + 16, 30, false).unwrap();
            assert!(!upload_and_bind_ce_gpu_vb(this, ctx.inner, 2, span, 30, 15, 2));
            let span = find_gpu_span(this, va + 18, 8, false).unwrap();
            assert!(!upload_and_bind_ce_gpu_vb(this, ctx.inner, 2, span, 8, 8, 2));
            assert_eq!((mctx.copies.len(), mctx.binds.len(), mctx.maps), (2, 3, 0));
            detach(this);
        }
    }

    #[test]
    fn a_kept_vertex_buffer_is_not_used_while_an_export_is_pending() {
        use crate::hle::d3d11x::tex_watch::tests as watch;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        unsafe extern "system" fn create(this: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
            *out = this;
            S_OK
        }
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _watch = watch::lock();
        watch::watch_plain_pages();
        let mut vt = *mock_vtbl();
        vt[3] = create as usize;
        let mut dev = MockObj { vtbl: vt.as_ptr(), id: 0 };
        let mut mock = mock_ctx(&[0; 64], &[]);
        unsafe {
            set_multithread_protected(true);
            let va = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(va, 0);
            let guest = || std::slice::from_raw_parts(va as *const u8, 64);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            arc.lock().unwrap().ranges.push(mock_range([va, 0], 64, 0, Some(overwritten_epoch(false))));
            let mut cache = vb_cache::VbCache::default();
            loop {
                let epochs = watch::epochs();
                while cache.get(va, 64, 0).is_none() {
                    tex_watch::on_frame();
                    cache.make(ptr::addr_of_mut!(dev).cast(), guest(), 0);
                }
                finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
                assert!(cache.get(va, 64, 0).is_none());
                // The export brings the bytes that are there already.
                before_cpu_read(va, 64);
                let kept = cache.get(va, 64, 0).is_some();
                if watch::epochs() == epochs {
                    assert!(kept);
                    break;
                }
            }
            mock.gpu[0].fill(1);
            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            before_cpu_read(va, 64);
            assert_eq!(guest(), [1u8; 64]);
            assert!(cache.get(va, 64, 0).is_none());
            detach(this);
            tex_watch::unprotect_all();
            assert_ne!(VirtualFree(va as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn a_watched_raw_buffer_waits_for_a_pending_export() {
        use crate::hle::d3d11x::tex_watch::tests as watch;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        unsafe extern "system" fn noop() -> u32 { 0 }
        unsafe extern "system" fn create(this: *mut c_void, _: usize, _: usize, out: *mut *mut c_void) -> HRESULT {
            *out = this;
            S_OK
        }
        unsafe extern "system" fn update(
            c: *mut c_void, _: *mut c_void, _: u32, _: *const c_void, src: *const c_void, _: u32, _: u32,
        ) {
            (&mut *(c as *mut MockCtx)).ops.push((b'W', usize::from(*src.cast::<u8>())));
        }
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _watch = watch::lock();
        watch::watch_plain_pages();
        let mut vt = [noop as usize; 128];
        for (d, s) in vt.iter_mut().zip(mock_vtbl()) {
            if *s != 0 { *d = *s; }
        }
        (vt[3], vt[7], vt[48]) = (create as usize, create as usize, update as usize);
        let mut dev = MockObj { vtbl: vt.as_ptr(), id: 0 };
        let mut mock = mock_ctx(&[0; 64], &[]);
        mock.vtbl = vt.as_ptr();
        unsafe {
            set_multithread_protected(true);
            let va = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(va, 0);
            let mut wrap = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(dev).cast(),
                ctx_wrapper: ptr::null_mut(),
            };
            let mut ctx = make_ctx(&mut mock);
            ctx.dev_wrapper = ptr::addr_of_mut!(wrap).cast();
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            arc.lock().unwrap().ranges.push(mock_range([va, 0], 64, 0, Some(overwritten_epoch(false))));
            // 32 dwords. The export covers only half of them, so it can't be copied on the GPU.
            let words = [va as u32, (va >> 32) as u32 & 0xFFF | 4 << 16, 32, 4 << 15 | 4 << 12];
            let watched = (1..=200u8).any(|n| {
                watch::rest();
                let cache = Mutex::new(RawBufCache::default());
                let look = || {
                    PAGE_CHECKS.with(|n| n.set(0));
                    assert!(!get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache).is_null());
                    PAGE_CHECKS.with(|n| n.get())
                };
                for _ in 0..3 { look(); }
                let watched = look() == 0;
                mock.gpu[0].fill(n);
                finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
                look();
                assert_eq!(std::slice::from_raw_parts(va as *const u8, 64), [n; 64]);
                assert_eq!(mock.ops.last(), Some(&(b'W', usize::from(n))));
                watched
            });
            assert!(watched);
            detach(this);
            tex_watch::unprotect_all();
            assert_ne!(VirtualFree(va as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn gpu_buf_swap_rejects_invalid_and_unaligned_requests() {
        unsafe {
            let fake = 0x1000usize as *mut c_void;
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 0, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 6, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 2, fake, 8, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 8, 0));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 8, 4));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 67_107_844, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, 0, fake, 0x8000_0004, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, fake, fake, u32::MAX - 3, fake, 8, 2));
            assert!(!gpu_buf_swap::copy_swapped(ptr::null_mut(), fake, fake, 0, fake, 8, 2));
            assert!(!gpu_buf_swap::copy_swapped(fake, ptr::null_mut(), fake, 0, fake, 8, 2));
        }
    }

    #[test]
    fn global_gpu_cache_flush_preserves_dirty_exports_while_ranged_flush_drains_overlap() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 4];
        let mut mock = mock_ctx(&[4, 3, 2, 1], &[]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let va = guest.as_mut_ptr() as usize;
            let host = Some(overwritten_epoch(false));
            arc.lock().unwrap().ranges.push(mock_range([va, 0], 4, 0, host));

            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            ctx_flush_gpu_cache_range(this, 0, ptr::null(), 0);
            assert!(mock.ops.is_empty());
            assert_eq!(arc.lock().unwrap().dirty, 1);

            ctx_flush_gpu_cache_range(this, 0, (va + 0x1000) as *const c_void, 16);
            assert!(mock.ops.is_empty());
            assert_eq!(arc.lock().unwrap().dirty, 1);

            ctx_flush_gpu_cache_range(this, 0, va as *const c_void, 4);
            assert_eq!(mock.ops, [(b'C', 0), (b'M', 0), (b'U', 0)]);
            assert_eq!(arc.lock().unwrap().dirty, 0);
            assert_eq!(&guest[..], &[4, 3, 2, 1]);
            detach(this);
        }
    }

    #[test]
    fn placement_constants_get_an_export_that_a_global_cache_flush_left_dirty() {
        unsafe extern "system" fn bind(_: *mut c_void, _: u32, _: u32, _: *const *mut c_void) {}
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 4];
        let mut mock = mock_ctx(&[4, 3, 2, 1], &[0; 4]);
        let mut vt = *mock_vtbl();
        vt[7] = bind as usize;
        mock.vtbl = vt.as_ptr();
        mock.stg[1] = vec![0; 4];
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let mut dev = MockObj { vtbl: vt.as_ptr(), id: 0 };
            let mut wrap = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(dev).cast(),
                ctx_wrapper: ptr::null_mut(),
            };
            ctx.dev_wrapper = ptr::addr_of_mut!(wrap).cast();
            let mut cb = MockObj { vtbl: vt.as_ptr(), id: 1 };
            ctx.cb_buckets[0][0][0] = ptr::addr_of_mut!(cb).cast();
            ctx.shader_cb_known[0] = true;
            ctx.shader_cb_sizes[0][0] = 4;
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let va = guest.as_mut_ptr() as usize;
            let host = Some(overwritten_epoch(false));
            arc.lock().unwrap().ranges.push(mock_range([va, 0], 4, 0, host));
            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            ctx_flush_gpu_cache_range(this, 0, ptr::null(), 0);
            assert_eq!(arc.lock().unwrap().dirty, 1);

            ctx.pending_cbs[0][0] = PendingPlaceCb { base_va: va, dirty: true, uploaded_bytes: 0 };
            v2_flush_pending_cbs(this);
            assert_eq!(arc.lock().unwrap().dirty, 0);
            assert_eq!(&guest[..], &[4, 3, 2, 1]);
            assert_eq!(mock.stg[1], [4, 3, 2, 1]);
            assert!(!ctx.pending_cbs[0][0].dirty);
            detach(this);
        }
    }

    #[test]
    fn constants_in_pages_seen_before_get_an_export_that_came_since() {
        unsafe extern "system" fn bind(_: *mut c_void, _: u32, _: u32, _: *const *mut c_void) {}
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest = vec![0u8; 4];
        let mut mock = mock_ctx(&[4, 3, 2, 1], &[0; 16]);
        mock.stg[1].fill(0xEE);
        let mut vt = *mock_vtbl();
        vt[7] = bind as usize;
        mock.vtbl = vt.as_ptr();
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let mut dev = MockObj { vtbl: vt.as_ptr(), id: 0 };
            let mut wrap = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(dev).cast(),
                ctx_wrapper: ptr::null_mut(),
            };
            ctx.dev_wrapper = ptr::addr_of_mut!(wrap).cast();
            let mut cb = MockObj { vtbl: vt.as_ptr(), id: 1 };
            ctx.cb_buckets[0][0][0] = ptr::addr_of_mut!(cb).cast();
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let va = guest.as_mut_ptr() as usize;
            assert_eq!(va >> 44, 0);
            // A raw descriptor of 4 bytes for VS CB0
            let batch = [(3 << 16) | 0x1C40, va as u32, (va >> 32) as u32, 4, 0];
            ctx_set_fast_resources_from_batch_debug(this, batch.as_ptr().cast(), 20);
            assert_eq!(mock.stg[1], [0; 16]);

            let host = Some(overwritten_epoch(false));
            arc.lock().unwrap().ranges.push(mock_range([va, 0], 4, 0, host));
            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            assert_eq!(arc.lock().unwrap().dirty, 1);
            ctx_set_fast_resources_from_batch_debug(this, batch.as_ptr().cast(), 20);
            assert_eq!(arc.lock().unwrap().dirty, 0);
            assert_eq!(&guest[..], &[4, 3, 2, 1]);
            assert_eq!((&mock.stg[1][..4], &mock.stg[1][4..]), (&[4, 3, 2, 1][..], &[0; 12][..]));
            detach(this);
        }
    }

    #[test]
    fn raw_gcn_buf_srv_copies_dirty_memexport_on_gpu_with_guards() {
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
        };
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        #[repr(C)]
        struct RawObj {
            vtbl: *const usize,
            id: usize,
        }
        #[repr(C)]
        struct Dev {
            vtbl: *const usize,
            created: Vec<(u32, bool)>,
            objs: Vec<Box<RawObj>>,
        }
        #[repr(C)]
        struct Ctx {
            vtbl: *const usize,
            stg: [u8; 64],
            copies: Vec<(usize, usize, u32, u32)>,
            maps: usize,
            updates: usize,
        }
        unsafe extern "system" fn rel(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn mk_b(
            d: *mut c_void,
            desc: *const D3D11_BUFFER_DESC,
            init: *const D3D11_SUBRESOURCE_DATA,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let md = &mut *(d as *mut Dev);
            md.created.push(((*desc).ByteWidth, init.is_null()));
            let mut b = Box::new(RawObj { vtbl: md.vtbl, id: md.objs.len() });
            *out = ptr::addr_of_mut!(*b).cast();
            md.objs.push(b);
            S_OK
        }
        unsafe extern "system" fn mk_s(
            d: *mut c_void,
            _: *mut c_void,
            _: *const c_void,
            out: *mut *mut c_void,
        ) -> HRESULT {
            let md = &mut *(d as *mut Dev);
            let mut s = Box::new(RawObj { vtbl: md.vtbl, id: md.objs.len() });
            *out = ptr::addr_of_mut!(*s).cast();
            md.objs.push(s);
            S_OK
        }
        unsafe extern "system" fn cp(
            c: *mut c_void,
            dst: *mut c_void,
            _: u32,
            _: u32,
            _: u32,
            _: u32,
            src: *mut c_void,
            _: u32,
            a: *const D3D11BoxRaw,
        ) {
            (&mut *(c as *mut Ctx)).copies.push((dst as usize, src as usize, (*a).left, (*a).right));
        }
        unsafe extern "system" fn map(
            c: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: u32,
            _: u32,
            out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            let m = &mut *(c as *mut Ctx);
            (*out).p_data = m.stg.as_mut_ptr();
            m.maps += 1;
            S_OK
        }
        unsafe extern "system" fn unmap(_: *mut c_void, _: *mut c_void, _: u32) {}
        unsafe extern "system" fn upd(
            c: *mut c_void,
            _: *mut c_void,
            _: u32,
            _: *const c_void,
            _: *const c_void,
            _: u32,
            _: u32,
        ) {
            (&mut *(c as *mut Ctx)).updates += 1;
        }
        let mk_words = |va: usize, end: u32, st: u32, n: u32, df: u32, nf: u32| {
            [
                va as u32,
                (((va >> 32) as u32) & 0x0FFF) | (end << 14) | (st << 16),
                n,
                (df << 15) | (nf << 12),
            ]
        };
        unsafe {
            set_multithread_protected(true);
            // A replaced view waits in a global queue, so its vtable must outlive this test.
            let dvt = Box::leak(Box::new([0usize; 12]));
            dvt[2] = rel as usize;
            dvt[3] = mk_b as usize;
            dvt[7] = mk_s as usize;
            let mut cvt = [0usize; 49];
            cvt[2] = rel as usize;
            cvt[14] = map as usize;
            cvt[15] = unmap as usize;
            cvt[46] = cp as usize;
            cvt[48] = upd as usize;

            let page = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!page.is_null());
            assert_eq!((page as usize) >> 44, 0);
            let va = page as usize;
            let mut md = Dev { vtbl: dvt.as_ptr(), created: Vec::new(), objs: Vec::new() };
            let mut mc = Ctx {
                vtbl: cvt.as_ptr(),
                stg: [0; 64],
                copies: Vec::new(),
                maps: 0,
                updates: 0,
            };
            let mut dw = D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(md).cast(),
                ctx_wrapper: ptr::null_mut(),
            };
            let mut ctx = D3D11ContextXV2Obj::test_context();
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(dw).cast();
            ctx.inner = ptr::addr_of_mut!(mc).cast();
            let this: *mut c_void = (&mut ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let host = Some(overwritten_epoch(true));
            let mut r = mock_range([va, 0], 64, 0, host);
            r.dword = true;
            r.lo = 64;
            let bp = r.buf.as_ptr();
            arc.lock().unwrap().ranges.push(r);
            let cache = Mutex::new(RawBufCache::default());
            let words = mk_words(va + 16, 2, 4, 8, 4, 4);

            // 1) GPU miss/hit/refresh: pSysMem=null + CopySubresourceRegion + zero flush.
            finish(this, ctx.inner, vec![0], [16, 1, 0, 0]);
            let srv = get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache);
            assert!(!srv.is_null());
            assert_eq!(md.created, [(32, true)]);
            assert_eq!(mc.copies.len(), 1);
            assert_eq!((mc.copies[0].1, mc.copies[0].2, mc.copies[0].3), (bp as usize, 80, 112));
            assert_eq!(mc.maps, 0);

            assert_eq!(get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache), srv);
            assert_eq!(mc.copies.len(), 1);
            assert_eq!(mc.maps, 0);

            finish(this, ctx.inner, vec![0], [16, 2, 0, 0]);
            assert_eq!(get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache), srv);
            assert_eq!((md.created.len(), mc.copies.len(), mc.maps), (1, 2, 0));

            // 2) CPU fallback after GPU populate flushes, forces UpdateSubresource, then re-caches.
            *(page as *mut u8).add(16) = 0xAA;
            assert_eq!(get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache), srv);
            assert_eq!((mc.maps, mc.updates, arc.lock().unwrap().dirty), (1, 1, 0));
            assert_eq!(get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache), srv);
            assert_eq!(mc.updates, 1);

            // 3) Unaligned with and without a swap, byte_width mismatch (recreates), and CE UAV
            // shadow.
            *(page as *mut u8).add(16) = 0;
            for (n, end) in [(1, 0), (2, 2)] {
                arc.lock().unwrap().ranges[0].host = Some(overwritten_epoch(true));
                finish(this, ctx.inner, vec![0], [16, 2 + n, 0, 0]);
                let unaligned = mk_words(va + 17, end, 1, 8, 1, 4);
                let srv = get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, unaligned, &cache);
                assert!(!srv.is_null());
                assert_eq!(md.created.last(), Some(&(8, false)));
                assert_eq!((mc.copies.len(), mc.maps), (3 + n as usize, 1 + n as usize));
            }

            arc.lock().unwrap().ranges[0].host = Some(overwritten_epoch(true));
            finish(this, ctx.inner, vec![0], [16, 5, 0, 0]);
            let dev_key = ptr::addr_of_mut!(md) as usize;
            cache.lock().unwrap().map.get_mut(&(dev_key, words)).unwrap().byte_width = 16;
            let srv2 = get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache);
            assert!(!srv2.is_null() && srv2 != srv);
            assert_eq!(md.created.last(), Some(&(32, false)));
            assert_eq!(cache.lock().unwrap().map.get(&(dev_key, words)).unwrap().byte_width, 32);

            arc.lock().unwrap().ranges[0].host = Some(overwritten_epoch(true));
            finish(this, ctx.inner, vec![0], [16, 6, 0, 0]);
            ce_uav_shadow_store_write(va + 16, &[0x55; 32]);
            assert_eq!(get_or_create_raw_gcn_buf_srv_in(this, ctx.inner, words, &cache), srv2);
            assert_eq!(mc.updates, 2);
            ce_uav_shadow_remove(va + 16);

            detach(this);
            // The queue may still hold these views.
            std::mem::forget(md.objs);
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn bind_rebind_one_view_preserves_dirty_range_of_other_view() {
        #[repr(C)]
        struct BufObj { vtbl: *const usize, byte_width: u32, id: usize }
        unsafe extern "system" fn add_rel(_: *mut c_void) -> u32 { 0 }
        unsafe extern "system" fn get_desc(this: *mut c_void, out: *mut D3D11_BUFFER_DESC) {
            *out = D3D11_BUFFER_DESC { ByteWidth: (*(this as *const BufObj)).byte_width, ..Default::default() };
        }
        unsafe extern "system" fn copy(c: *mut c_void, dst: *mut c_void, _: u32, _: u32, _: u32, _: u32, _: *mut c_void, _: u32, _: *const D3D11BoxRaw) {
            let m = &mut *(c as *mut MockCtx);
            let id = (*(dst as *const MockObj)).id;
            m.stg[id].clear();
            m.stg[id].extend_from_slice(&m.gpu[id]);
            m.ops.push((b'C', id));
        }
        unsafe extern "system" fn map(c: *mut c_void, dst: *mut c_void, _: u32, _: u32, _: u32, out: *mut D3D11MappedSubresourceRaw) -> HRESULT {
            let m = &mut *(c as *mut MockCtx);
            let id = (*(dst as *const MockObj)).id;
            m.ops.push((b'M', id));
            (*out).p_data = m.stg[id].as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(c: *mut c_void, dst: *mut c_void, _: u32) {
            let m = &mut *(c as *mut MockCtx);
            m.ops.push((b'U', (*(dst as *const MockObj)).id));
        }
        static BV: OnceLock<[usize; 11]> = OnceLock::new();
        static CV: OnceLock<[usize; 47]> = OnceLock::new();
        let bv = BV.get_or_init(|| { let mut v = [0usize; 11]; v[1] = add_rel as usize; v[2] = add_rel as usize; v[10] = get_desc as usize; v });
        let cv = CV.get_or_init(|| { let mut v = [0usize; 47]; v[1] = add_rel as usize; v[2] = add_rel as usize; v[14] = map as usize; v[15] = unmap as usize; v[46] = copy as usize; v });

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            set_multithread_protected(true);
            let mut guest_byte = [0u8; 4];
            let mut guest_dword = [0u8; 4];
            let mut mock = mock_ctx(&[0x11, 0x22, 0x33, 0x44], &[0x44, 0x33, 0x22, 0x11]);
            mock.vtbl = cv.as_ptr();
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();

            let mut buf_b1 = BufObj { vtbl: bv.as_ptr(), byte_width: 4, id: 0 };
            let mut buf_b2 = BufObj { vtbl: bv.as_ptr(), byte_width: 4, id: 0 };
            let mut buf_d = BufObj { vtbl: bv.as_ptr(), byte_width: 4, id: 1 };

            let mk_res = |inner: *mut c_void| -> Box<D3D11ChildObj> {
                let mut o = std::mem::MaybeUninit::<D3D11ChildObj>::zeroed();
                let p = o.as_mut_ptr();
                ptr::addr_of_mut!((*p).vtbl).write(child_res_vtbl() as *const _);
                ptr::addr_of_mut!((*p).inner).write(inner);
                Box::new(o.assume_init())
            };
            let mk_view = |res: *mut c_void, va: *mut c_void| -> Box<D3D11ChildObj> {
                let mut o = std::mem::MaybeUninit::<D3D11ChildObj>::zeroed();
                let p = o.as_mut_ptr();
                ptr::addr_of_mut!((*p).vtbl).write(child_view_vtbl() as *const _);
                ptr::addr_of_mut!((*p).placement_va).write(va);
                ptr::addr_of_mut!((*p).xbox_data[0]).write(res as usize as u64);
                Box::new(o.assume_init())
            };
            let mut res_b1 = mk_res(ptr::addr_of_mut!(buf_b1).cast());
            let mut res_b2 = mk_res(ptr::addr_of_mut!(buf_b2).cast());
            let mut res_d = mk_res(ptr::addr_of_mut!(buf_d).cast());
            let mut view_b1 = mk_view(res_b1.as_mut() as *mut D3D11ChildObj as *mut c_void, guest_byte.as_mut_ptr().cast());
            let mut view_b2 = mk_view(res_b2.as_mut() as *mut D3D11ChildObj as *mut c_void, guest_byte.as_mut_ptr().cast());
            let mut view_d = mk_view(res_d.as_mut() as *mut D3D11ChildObj as *mut c_void, guest_dword.as_mut_ptr().cast());

            let views_init = [view_b1.as_mut() as *mut D3D11ChildObj as *mut c_void];
            bind(this, BYTE_SLOT, 1, views_init.as_ptr());
            let views_d = [view_d.as_mut() as *mut D3D11ChildObj as *mut c_void];
            bind(this, DWORD_SLOT, 1, views_d.as_ptr());

            let byte_epoch = Some(overwritten_epoch(false));
            let dword_epoch = Some(overwritten_epoch(true));
            let mut r_byte = mock_range([guest_byte.as_mut_ptr() as usize, 0], 4, 0, byte_epoch);
            r_byte.buf = RetainedPc(ptr::addr_of_mut!(buf_b1).cast());
            r_byte.dirty = true;
            let mut r_dword = mock_range([guest_dword.as_mut_ptr() as usize, 0], 4, 1, dword_epoch);
            r_dword.dword = true;
            r_dword.buf = RetainedPc(ptr::addr_of_mut!(buf_d).cast());
            r_dword.dirty = true;
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(r_byte);
                g.ranges.push(r_dword);
                g.dirty = 2;
            }
            sync_dirty_entry(&arc, entry_meta(&mut arc.lock().unwrap()));

            // Rebinding only u56 (byte view) settles u56 and bumps ONLY OVERWRITTEN[0].
            let e0_before = overwritten_epoch(false);
            let e1_before = overwritten_epoch(true);
            let views_b2 = [view_b2.as_mut() as *mut D3D11ChildObj as *mut c_void];
            bind(this, BYTE_SLOT, 1, views_b2.as_ptr());
            assert_eq!(overwritten_epoch(false), e0_before + 1);
            assert_eq!(overwritten_epoch(true), e1_before);
            assert_eq!(guest_byte, [0x11, 0x22, 0x33, 0x44]);
            assert_eq!(guest_dword, [0, 0, 0, 0]);
            assert_eq!(arc.lock().unwrap().dirty, 1);

            // Flushing afterwards MUST still write back the untouched u60 (dword) range.
            {
                let mut g = arc.lock().unwrap();
                flush_dirty_inner(&mut g, None, None, false, false);
                assert_eq!(g.dirty, 0);
            }
            assert_eq!(guest_dword, [0x11, 0x22, 0x33, 0x44]);

            // Prevent RetainedPc::drop on stack BufObj inside mock ranges.
            let mut g = arc.lock().unwrap();
            for r in &mut g.ranges { r.buf = RetainedPc(ptr::null_mut()); }
            drop(g);
            detach(this);
        }
    }

    const WARP_LEN: usize = 2048;
    const MARK: [u8; WARP_LEN] = [0xee; WARP_LEN];

    fn pattern(n: u8) -> Vec<u8> {
        (0..WARP_LEN).map(|i| (i as u8).wrapping_mul(7).wrapping_add(n) ^ (i >> 8) as u8).collect()
    }

    fn swapped(bytes: &[u8]) -> Vec<u8> {
        let mut out = bytes.to_vec();
        swap(&mut out);
        out
    }

    /// One page of guest memory with a linear texture of 16 rows of 128 bytes, and a context on
    /// a WARP device whose draws export to all of the texture.
    struct WarpExport {
        dev: ID3D11Device,
        imm: ID3D11DeviceContext,
        ctx: Box<D3D11ContextXV2Obj>,
        _dw: Box<D3D11DeviceXObj>,
        view: ID3D11Buffer,
        va: usize,
        words: [u32; 8],
        _regs: VertexRegs,
        _locks: [std::sync::MutexGuard<'static, ()>; 2],
    }

    impl WarpExport {
        fn new(data_fmt: u32, width: u32, height: u32, dst_sel: u32) -> Option<Self> {
            use crate::hle::d3d11x::tex_watch::tests as watch;
            use windows_sys::Win32::System::Memory::{
                VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE,
            };
            let locks = [TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), watch::lock()];
            let fxc = crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic;
            unsafe {
                let (mut dev, mut imm) = (None, None);
                if D3D11CreateDevice(
                    None, D3D_DRIVER_TYPE_WARP, Default::default(), D3D11_CREATE_DEVICE_FLAG(0),
                    Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
                    D3D11_SDK_VERSION, Some(&mut dev), None, Some(&mut imm),
                ).is_err() || fxc("[numthreads(1,1,1)] void main(){}", "cs_5_0").is_none() {
                    skip_test("no D3D11 WARP device or no FXC");
                    return None;
                }
                let (dev, imm): (ID3D11Device, ID3D11DeviceContext) = (dev.unwrap(), imm.unwrap());
                // Other tests can flush this export from their threads.
                let _ = imm.cast::<ID3D11Multithread>().unwrap().SetMultithreadProtected(true);
                set_multithread_protected(true);
                watch::watch_plain_pages();
                let va = VirtualAlloc(ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
                assert_ne!(va, 0);
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: WARP_LEN as u32, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x88, ..Default::default()
                };
                let mut view = None;
                dev.CreateBuffer(&desc, None, Some(&mut view)).unwrap();
                let view: ID3D11Buffer = view.unwrap();
                let mut dw = Box::new(D3D11DeviceXObj {
                    vtbl: ptr::null(), refs: AtomicU32::new(1), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                    inner: dev.as_raw(), ctx_wrapper: ptr::null_mut(),
                });
                let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
                ctx.abi_v2 = 1;
                ctx.dev_wrapper = (dw.as_mut() as *mut D3D11DeviceXObj).cast();
                ctx.inner = imm.as_raw();
                let arc = state_arc((ctx.as_mut() as *mut D3D11ContextXV2Obj).cast(), true).unwrap();
                {
                    let mut g = arc.lock().unwrap();
                    g.shader = true;
                    g.dword = Target { va, len: WARP_LEN, buf: RetainedPc::from_raw(view.as_raw()) };
                }
                // Linear 2D without mips, the bytes of each dword swapped.
                let words = [
                    (va >> 8) as u32, ((va >> 40) & 0xff) as u32 | (data_fmt << 20),
                    (width - 1) | ((height - 1) << 14), dst_sel | (8 << 20) | (9 << 28),
                    (width - 1) << 13, 0, 0, 2 << 21,
                ];
                // One stream of 512 dwords at address 0 of the view.
                let regs = VertexRegs::set(&[[1 << 30, 0x4b00_0000, 6 << 8, (0x96 << 23) | 512]]);
                Some(WarpExport { dev, imm, ctx, _dw: dw, view, va, words, _regs: regs, _locks: locks })
            }
        }

        fn this(&mut self) -> *mut c_void {
            (self.ctx.as_mut() as *mut D3D11ContextXV2Obj).cast()
        }

        fn state(&mut self) -> Arc<Mutex<Inner>> {
            unsafe { state_arc(self.this(), false).unwrap() }
        }

        unsafe fn guest(&self) -> Vec<u8> {
            std::slice::from_raw_parts(self.va as *const u8, WARP_LEN).to_vec()
        }

        unsafe fn title_writes(&self) {
            let p = self.va as *mut u32;
            p.write_volatile(!p.read_volatile());
        }

        /// Does what an export draw with the result `pattern(n)` does.
        unsafe fn export(&mut self, n: u8) {
            let exports = begin(self.this(), self.imm.as_raw());
            assert_eq!(exports, [0]);
            let host = swapped(&pattern(n));
            self.imm.UpdateSubresource(&*self.view, 0, None, host.as_ptr().cast(), 0, 0);
            finish(self.this(), self.imm.as_raw(), exports, [0; 4]);
        }

        unsafe fn bind(&mut self) -> *mut c_void {
            let srv = get_or_create_raw_gcn_srv(self.this(), self.imm.as_raw(), self.words);
            assert!(!srv.is_null());
            srv
        }

        /// Exports `pattern(n)` and makes the texture from it before it lands.
        unsafe fn export_and_bind(&mut self, n: u8) -> *mut c_void {
            self.export(n);
            let srv = self.bind();
            assert_eq!(self.state().lock().unwrap().dirty, 1, "copied on the CPU");
            assert_eq!(self.pixels(srv), swapped(&pattern(n)));
            srv
        }

        unsafe fn texture(srv: *mut c_void) -> ID3D11Texture2D {
            let view = ID3D11ShaderResourceView::from_raw_borrowed(&srv).unwrap();
            view.GetResource().unwrap().cast().unwrap()
        }

        /// Puts other bytes into the texture, so a later upload shows.
        unsafe fn mark(&self, srv: *mut c_void) {
            let tex = Self::texture(srv);
            self.imm.UpdateSubresource(&*tex, 0, None, MARK.as_ptr().cast(), 128, 0);
        }

        unsafe fn pixels(&self, srv: *mut c_void) -> Vec<u8> {
            let tex = Self::texture(srv);
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            tex.GetDesc(&mut desc);
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = 0x20000; // D3D11_CPU_ACCESS_READ
            let mut copy = None;
            self.dev.CreateTexture2D(&desc, None, Some(&mut copy)).unwrap();
            let copy: ID3D11Texture2D = copy.unwrap();
            self.imm.CopyResource(&*copy, &*tex);
            let mut m = D3D11_MAPPED_SUBRESOURCE::default();
            self.imm.Map(&*copy, 0, D3D11_MAP_READ, 0, Some(&mut m)).unwrap();
            let mut out = Vec::with_capacity(WARP_LEN);
            for row in 0..WARP_LEN / 128 {
                let p = (m.pData as *const u8).add(row * m.RowPitch as usize);
                out.extend_from_slice(std::slice::from_raw_parts(p, 128));
            }
            self.imm.Unmap(&*copy, 0);
            out
        }
    }

    impl Drop for WarpExport {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
            unsafe {
                crate::hle::d3d11x::tex_watch::unprotect_all();
                detach(self.this());
                for v in &VIEWS { v.store(0, Ordering::Release); }
                VirtualFree(self.va as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }

    #[test]
    fn a_texture_made_from_an_export_stays_after_the_same_bytes_have_landed() {
        use windows_sys::Win32::System::Memory::PAGE_READONLY;
        let Some(mut t) = WarpExport::new(35, 64, 64, 0xfac) else { return }; // BC1
        unsafe {
            let srv = loop {
                let epochs = crate::hle::d3d11x::tex_watch::tests::epochs();
                let srv = t.export_and_bind(1);
                before_cpu_read(t.va, WARP_LEN);
                assert_eq!(t.guest(), pattern(1));
                t.mark(srv);
                assert_eq!(t.bind(), srv);
                assert_eq!(t.pixels(srv), MARK);
                // The page is watched now, so the next bind doesn't compare the bytes.
                let watched = page_protect(t.va) == PAGE_READONLY;
                t.state().lock().unwrap().ranges[0].data[0] ^= 1;
                assert_eq!(t.bind(), srv);
                t.state().lock().unwrap().ranges[0].data[0] ^= 1;
                let kept = t.pixels(srv) == MARK;
                if crate::hle::d3d11x::tex_watch::tests::epochs() == epochs {
                    assert!(watched && kept);
                    break srv;
                }
            };

            let cases = ["title write", "begin without a draw", "overwritten view", "new export", "refused dword"];
            for (n, case) in (2u8..).zip(cases) {
                assert_eq!(t.export_and_bind(n), srv, "{case}");
                before_cpu_read(t.va, WARP_LEN);
                t.mark(srv);
                assert_eq!(t.bind(), srv, "{case}");
                assert_eq!(t.pixels(srv), MARK, "{case}");
                match case {
                    "title write" => t.title_writes(),
                    "begin without a draw" => {
                        t.title_writes();
                        assert_eq!(begin(t.this(), t.imm.as_raw()), [0]);
                    }
                    "overwritten view" => { OVERWRITTEN[1].fetch_add(1, Ordering::Release); }
                    "new export" => {
                        t.export(100);
                        before_cpu_read(t.va, WARP_LEN);
                        assert_eq!(t.guest(), pattern(100));
                    }
                    _ => {
                        // The title is faster than the landing, which leaves its dword alone.
                        assert_eq!(t.export_and_bind(101), srv);
                        t.mark(srv);
                        t.title_writes();
                    }
                }
                assert_eq!(t.bind(), srv, "{case}");
                assert_eq!(t.pixels(srv), swapped(&t.guest()), "{case}");
            }
            assert_eq!(t.guest()[4..], pattern(101)[4..]);
        }
    }

    #[test]
    fn an_exported_bgra_texture_stays_bound_while_gpu_and_cpu_update_it_in_turn() {
        // Four bytes per texel, components in the order B, G, R, A.
        let Some(mut t) = WarpExport::new(10, 32, 16, 6 | 5 << 3 | 4 << 6 | 7 << 9) else { return };
        unsafe {
            let srv = t.export_and_bind(1);
            let (tex, view) = (WarpExport::texture(srv), ID3D11ShaderResourceView::from_raw_borrowed(&srv).unwrap());
            t.imm.PSSetShaderResources(3, Some(&[Some(view.clone())]));
            for n in 2..5 {
                assert_eq!(t.export_and_bind(n), srv);
                before_cpu_read(t.va, WARP_LEN);
                t.title_writes();
                assert_eq!(t.bind(), srv);
                assert_eq!(t.pixels(srv), swapped(&t.guest()));
                let mut bound: [Option<ID3D11ShaderResourceView>; 1] = [None];
                t.imm.PSGetShaderResources(3, Some(&mut bound));
                assert_eq!(bound[0].as_ref(), Some(view));
                assert_eq!(WarpExport::texture(srv), tex);
            }
        }
    }

    /// Sets the vertex constants that `begin` sees on this thread.
    struct VertexRegs;

    impl VertexRegs {
        fn set(regs: &[[u32; 4]]) -> Self {
            TEST_VERTEX_REGS.with(|c| *c.borrow_mut() = Some((regs.to_vec(), !0)));
            VertexRegs
        }
    }

    impl Drop for VertexRegs {
        fn drop(&mut self) {
            TEST_VERTEX_REGS.with(|c| *c.borrow_mut() = None);
        }
    }

    type CreateShader =
        unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> HRESULT;

    /// An export shader on `WarpExport` whose result depends on a constant buffer, on the guest
    /// constant register c5, and on a raw buffer.
    struct Repeated {
        t: WarpExport,
        ring: ID3D11Buffer,
        regs: Vec<[u32; 4]>,
        uav: RetainedPc,
        vs: *mut c_void,
        last: u64,
    }

    impl Repeated {
        const VS: &str = "cbuffer B : register(b1) { uint4 k; }\n\
            Buffer<uint> data : register(t0);\n\
            Texture1D<uint> table : register(t64);\n\
            StructuredBuffer<uint4> ring : register(t65);\n\
            RWBuffer<uint> dwords : register(u60);\n\
            float4 main(uint id : SV_VertexID) : SV_Position {\n\
                dwords[id] = k.x * id + ring[table.Load(int2(1, 0)) * 4 + 1].x + data[id & 15];\n\
                return 0;\n\
            }";

        unsafe fn new() -> Option<Self> {
            let mut t = WarpExport::new(10, 32, 16, 0xfac)?;
            if t.dev.GetFeatureLevel().0 < D3D_FEATURE_LEVEL_11_1.0 {
                skip_test("no views for vertex shaders");
                return None;
            }
            // Table entry n names block n. The other constant is the stream of `WarpExport`.
            let table: Vec<u16> = (0..64).collect();
            let mut regs = vec![[0u32; 4]; 256];
            regs[0] = [1 << 30, 0x4b00_0000, 6 << 8, (0x96 << 23) | 512];
            let init = |p: *const c_void| D3D11_SUBRESOURCE_DATA { pSysMem: p, SysMemPitch: 0, SysMemSlicePitch: 0 };
            let desc = D3D11_TEXTURE1D_DESC {
                Width: 64, MipLevels: 1, ArraySize: 1, Format: DXGI_FORMAT(57), // R16_UINT
                Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, ..Default::default()
            };
            let mut tex = None;
            t.dev.CreateTexture1D(&desc, Some(&init(table.as_ptr().cast())), Some(&mut tex)).unwrap();
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: 4096, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, MiscFlags: 0x40,
                StructureByteStride: 16, ..Default::default()
            };
            let mut ring: Option<ID3D11Buffer> = None;
            t.dev.CreateBuffer(&desc, Some(&init(regs.as_ptr().cast())), Some(&mut ring)).unwrap();
            let (tex, ring) = (tex.unwrap(), ring.unwrap());
            let mut srvs: [Option<ID3D11ShaderResourceView>; 2] = [None, None];
            t.dev.CreateShaderResourceView(&tex, None, Some(&mut srvs[0])).unwrap();
            t.dev.CreateShaderResourceView(&ring, None, Some(&mut srvs[1])).unwrap();
            t.imm.VSSetShaderResources(64, Some(&srvs));

            // DXGI_FORMAT_R32_UINT, D3D11_UAV_DIMENSION_BUFFER, first element, elements, flags
            let desc = [42u32, 1, 0, 512, 0];
            let mut uav = None;
            t.dev.CreateUnorderedAccessView(&t.view, Some(desc.as_ptr().cast()), Some(&mut uav)).unwrap();
            let uav = RetainedPc(uav.unwrap().into_raw());
            for (v, buf) in VIEWS.iter().zip([0, t.view.as_raw() as usize, 0]) { v.store(buf, Ordering::Release); }
            t.ctx.udm_topology = 1;
            let mut r = Repeated { t, ring, regs, uav, vs: ptr::null_mut(), last: 0 };
            r.targets(ptr::null_mut(), ptr::null_mut(), true);
            r.vs = r.shader(Self::VS, "vs_5_0", dev_create_vs);
            ctx_vs_set_shader(r.t.this(), r.vs);
            r.constant(3);
            r.register(5, 100);
            r.data(2048, 1);
            Some(r)
        }

        unsafe fn shader(&mut self, code: &str, target: &str, create: CreateShader) -> *mut c_void {
            let code = crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic(code, target).expect(target);
            let mut out = ptr::null_mut();
            let hr = create(self.dev(), code.as_ptr().cast(), code.len(), ptr::null_mut(), &mut out);
            assert_eq!(hr, S_OK, "{target}");
            out
        }

        fn dev(&mut self) -> *mut c_void { (self.t._dw.as_mut() as *mut D3D11DeviceXObj).cast() }

        /// The host's method `slot` of the context.
        unsafe fn set(&self, slot: usize, object: *mut c_void, value: usize, more: usize) {
            let f: unsafe extern "system" fn(*mut c_void, *mut c_void, usize, usize) =
                std::mem::transmute(pc_slot(self.t.imm.as_raw(), slot));
            f(self.t.imm.as_raw(), object, value, more);
        }

        unsafe fn targets(&self, color: *mut c_void, depth: *mut c_void, view: bool) {
            // OMSetRenderTargetsAndUnorderedAccessViews
            let f: unsafe extern "system" fn(
                *mut c_void, u32, *const *mut c_void, *mut c_void, u32, u32, *const *mut c_void, *const u32,
            ) = std::mem::transmute(pc_slot(self.t.imm.as_raw(), 34));
            let uav = if view { self.uav.as_ptr() } else { ptr::null_mut() };
            f(self.t.imm.as_raw(), u32::from(!color.is_null()), &color, depth, DWORD_SLOT, 1, &uav, ptr::null());
        }

        unsafe fn constant(&mut self, k: u32) {
            let bytes: Vec<u8> = [k, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            upload_and_bind_dynamic_cb_imm(self.t.this(), 0, 1, &bytes, None);
        }

        unsafe fn register(&mut self, i: usize, v: u32) {
            self.regs[i][0] = v;
            self.t.imm.UpdateSubresource(&self.ring, 0, None, self.regs.as_ptr().cast(), 0, 0);
            self.known_registers(!0);
        }

        fn known_registers(&self, known: u64) {
            TEST_VERTEX_REGS.with(|c| *c.borrow_mut() = Some((self.regs.clone(), known)));
        }

        /// Writes the raw buffer and binds the view that its descriptor gets.
        unsafe fn data(&mut self, at: usize, v: u32) {
            let va = self.t.va + at;
            for i in 0..16 { (va as *mut u32).add(i).write_volatile(v); }
            // 16 records of 4 bytes, R32_UINT
            let words = [va as u32, (va >> 32) as u32 & 0xFFF | 4 << 16, 16, 4 << 15 | 4 << 12];
            let srv = get_or_create_raw_gcn_buf_srv(self.t.this(), self.t.imm.as_raw(), words);
            self.t.imm.VSSetShaderResources(0, Some(&[ID3D11ShaderResourceView::from_raw_borrowed(&srv).cloned()]));
        }

        /// True if the draw ran.
        unsafe fn runs(&mut self) -> bool {
            ctx_draw(self.t.this(), 512, 0);
            before_cpu_read(self.t.va, WARP_LEN);
            let gen = self.t.state().lock().unwrap().ranges[0].range_gen;
            std::mem::replace(&mut self.last, gen) != gen
        }

        /// The dwords in guest memory that aren't the result for `k` and `sum`.
        unsafe fn wrong(&self, k: u32, sum: u32) -> usize {
            let want = (0..512u32).map(|i| (k * i + sum).to_be_bytes());
            self.t.guest().chunks_exact(4).zip(want).filter(|(a, b)| *a != &b[..]).count()
        }

        /// True if the draw ran. Its result has to be right in both cases.
        unsafe fn draw(&mut self, k: u32, sum: u32) -> bool {
            let ran = self.runs();
            assert_eq!(self.wrong(k, sum), 0, "wrong result for {k} and {sum}");
            ran
        }

        /// True if a draw would be left out.
        unsafe fn skips(&mut self) -> bool { self.skips_with(512, 0) }

        unsafe fn skips_with(&mut self, count: u32, start: u32) -> bool {
            export_skip::repeats(self.t.this(), self.t.imm.as_raw(), count, start).is_ok()
        }

        unsafe fn replay(&mut self, cmd: RecCmd) { replay_recorded_cmds(self.t.this(), &[cmd], 0, false); }

        unsafe fn texture(&self, format: i32, bind: u32) -> ID3D11Texture2D {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: 4, Height: 4, MipLevels: 1, ArraySize: 1, Format: DXGI_FORMAT(format),
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind, ..Default::default()
            };
            let mut tex = None;
            self.t.dev.CreateTexture2D(&desc, None, Some(&mut tex)).unwrap();
            tex.unwrap()
        }
    }

    #[test]
    fn a_repeated_export_draw_is_left_out_until_an_input_changes() {
        unsafe {
            let Some(mut r) = Repeated::new() else { return };
            assert!(r.draw(3, 101));
            assert!(!r.draw(3, 101));
            assert!(!r.skips_with(511, 0) && !r.skips_with(512, 1) && !r.skips_with(0, 0));
            r.register(5, 200);
            assert!(r.draw(3, 201));
            r.register(9, 1); // not used
            assert!(!r.draw(3, 201));
            r.constant(4);
            assert!(r.draw(4, 201));
            r.constant(3); // both results are known, but only one is there
            assert!(r.draw(3, 201));
            assert!(!r.draw(3, 201));

            for v in [2, 1, 2] {
                r.data(2048, v);
                assert!(r.draw(3, 200 + v), "{v}");
                assert!(!r.draw(3, 200 + v), "{v}");
            }
            r.data(3072, 2); // the same at another address
            assert!(!r.draw(3, 202));
            r.data(3072, 3);
            assert!(r.draw(3, 203));

            r.t.title_writes();
            assert!(r.draw(3, 203));
            overwritten(r.t.view.as_raw());
            assert!(r.draw(3, 203));
            r.replay(RecCmd::Draw { count: 3, start: 0 });
            assert!(r.draw(3, 203));
            assert!(!r.draw(3, 203));
            child_release(r.vs);
        }
    }

    #[test]
    fn a_constant_change_between_peek_and_refresh_uses_uploaded_registers_and_forgets_pending() {
        unsafe {
            let Some(mut r) = Repeated::new() else { return };
            let (imm, ring) = (r.t.imm.clone(), r.ring.clone());
            let mut raced = r.regs.clone();
            raced[5][0] = 200;
            TEST_AFTER_PEEK.with(|c| *c.borrow_mut() = Some(Box::new(move || {
                unsafe { imm.UpdateSubresource(&ring, 0, None, raced.as_ptr().cast(), 0, 0); }
                TEST_VERTEX_REGS.with(|v| *v.borrow_mut() = Some((raced, !0)));
            })));
            assert!(r.runs());
            assert_eq!(r.wrong(3, 201), 0);
            assert_eq!(TEST_LAST_BEGIN_REGS.with(|c| c.borrow().as_ref().unwrap()[5][0]), 200);
            // The peeked inputs (100) must not have been recorded as having produced this draw.
            r.register(5, 100);
            assert!(!r.skips());
            assert!(r.draw(3, 101));
            child_release(r.vs);
        }
    }

    #[test]
    fn draws_with_either_host_shader_of_a_converted_shader_are_left_out() {
        const PS: &str = "Texture1D<uint> table : register(t64);\n\
            StructuredBuffer<float4> ring : register(t65);\n\
            float4 main() : SV_Target { return ring[table.Load(int2(1, 0)) * 4]; }";
        unsafe {
            D3D11_STD_ABI.store(false, Ordering::Release);
            D3D11X_ABI_V2.store(true, Ordering::Release);
            let Some(mut r) = Repeated::new() else { return };
            let this = r.t.this();
            let converted = |w: *mut c_void| {
                let pc = (*w.cast::<D3D11ChildObj>()).table_shader.as_ptr();
                assert!(!pc.is_null());
                pc
            };
            assert!(r.draw(3, 101) && !r.draw(3, 101));
            // `constant_ring` binds the other shader on the host together with a view of a buffer.
            r.set(11, converted(r.vs), 0, 0); // VSSetShader
            assert!(r.skips());
            let table: Vec<u16> = (0..64).collect();
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: 128, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, ..Default::default()
            };
            let init = D3D11_SUBRESOURCE_DATA { pSysMem: table.as_ptr().cast(), SysMemPitch: 0, SysMemSlicePitch: 0 };
            let (mut buf, mut view) = (None, None);
            r.t.dev.CreateBuffer(&desc, Some(&init), Some(&mut buf)).unwrap();
            let buf: ID3D11Buffer = buf.unwrap();
            let desc = [57u32, 1, 0, 64, 0, 0]; // R16_UINT, a buffer with 64 elements
            r.t.dev.CreateShaderResourceView(&buf, Some(desc.as_ptr().cast()), Some(&mut view)).unwrap();
            r.t.imm.VSSetShaderResources(64, Some(&[view]));
            r.register(5, 200);
            assert!(r.draw(3, 201) && !r.draw(3, 201));
            r.set(11, ptr::null_mut(), 0, 0);
            assert!(!r.skips());
            ctx_vs_set_shader(this, r.vs); // the one as it came
            assert!(r.skips());

            let ps = r.shader(PS, "ps_5_0", dev_create_ps);
            r.set(9, converted(ps), 0, 0); // PSSetShader
            assert!(r.skips());
            ctx_ps_set_shader(this, ps);
            assert!(r.skips());
            for w in [r.vs, ps] { child_release(w); }
        }
    }

    #[test]
    fn a_shader_that_exports_what_its_note_tells_runs_twice_first() {
        // One vertex of the first run finds 0 and exports something else.
        const VS: &str = "cbuffer B : register(b1) { uint4 k; }\n\
            Texture1D<uint> table : register(t64);\n\
            StructuredBuffer<uint4> ring : register(t65);\n\
            RWBuffer<uint> dwords : register(u60);\n\
            struct Note { uint taken; uint vertex; };\n\
            RWStructuredBuffer<Note> note : register(u61);\n\
            float4 main(uint id : SV_VertexID) : SV_Position {\n\
                uint found, v = ring[table.Load(int2(1, 0)) * 4 + 1].x;\n\
                InterlockedCompareExchange(note[0].taken, 0, 1, found);\n\
                if (!found) { note[0].vertex = id; v = 0xFFFF; }\n\
                dwords[id] = k.x * id + v;\n\
                return 0;\n\
            }";
        unsafe {
            let Some(mut r) = Repeated::new() else { return };
            let vs = r.shader(VS, "vs_5_0", dev_create_vs);
            ctx_vs_set_shader(r.t.this(), vs);
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: 8, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x80, MiscFlags: 0x40, StructureByteStride: 8,
                ..Default::default()
            };
            let (mut note, mut view) = (None, None);
            r.t.dev.CreateBuffer(&desc, None, Some(&mut note)).unwrap();
            let note: ID3D11Buffer = note.unwrap();
            r.t.dev.CreateUnorderedAccessView(&note, None, Some(&mut view)).unwrap();
            let view = RetainedPc(view.unwrap().into_raw());
            r.t.state().lock().unwrap().note = RetainedPc::from_raw(note.as_raw());
            VIEWS[2].store(note.as_raw() as usize, Ordering::Release);

            // OMSetRenderTargetsAndUnorderedAccessViews with u60 and u61
            let set: unsafe extern "system" fn(
                *mut c_void, u32, *const *mut c_void, *mut c_void, u32, u32, *const *mut c_void, *const u32,
            ) = std::mem::transmute(pc_slot(r.t.imm.as_raw(), 34));
            let bind = |r: &Repeated, note: *mut c_void| {
                let views = [r.uav.as_ptr(), note];
                set(r.t.imm.as_raw(), 0, ptr::null(), ptr::null_mut(), DWORD_SLOT, 2, views.as_ptr(), ptr::null());
            };
            // Without the view of the note every run is a first one.
            bind(&r, ptr::null_mut());
            for _ in 0..3 { assert!(r.runs()); }
            bind(&r, view.as_ptr());
            for _ in 0..2 {
                r.t.imm.UpdateSubresource(&note, 0, None, [0u32; 2].as_ptr().cast(), 0, 0);
                overwritten(note.as_raw());
                assert!(r.runs());
                assert_eq!(r.wrong(3, 100), 1);
                assert!(r.draw(3, 100));
                assert!(!r.draw(3, 100));
            }
            // Other inputs count from the start, though the note is taken by now.
            r.constant(4);
            assert!(r.draw(4, 100) && r.draw(4, 100) && !r.draw(4, 100));
            for shader in [vs, r.vs] { child_release(shader); }
        }
    }

    /// Each step makes a draw run that would be left out else.
    #[test]
    fn a_draw_that_does_more_than_export_or_has_an_unknown_input_runs() {
        unsafe {
            let Some(mut r) = Repeated::new() else { return };
            let none = ptr::null_mut::<c_void>();
            let this = r.t.this();
            assert!(r.draw(3, 101) && !r.draw(3, 101));

            r.known_registers(!(1 << 2)); // c8 to c11, not used
            assert!(r.skips());
            r.known_registers(!(1 << 1));
            assert!(!r.skips());
            r.known_registers(!0);
            r.t.ctx.shader_cb_known[0] = false;
            assert!(!r.skips());
            r.t.ctx.shader_cb_known[0] = true;
            r.t.ctx.udm_topology = 4;
            assert!(!r.skips());
            r.t.ctx.udm_topology = 1;
            assert!(r.skips());

            // A view that nobody has filled here
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: 64, Usage: D3D11_USAGE_DEFAULT, BindFlags: 0x08, ..Default::default()
            };
            let mut buf = None;
            r.t.dev.CreateBuffer(&desc, None, Some(&mut buf)).unwrap();
            let desc = [42u32, 1, 0, 16, 0, 0];
            let mut srv = None;
            r.t.dev.CreateShaderResourceView(&buf.unwrap(), Some(desc.as_ptr().cast()), Some(&mut srv)).unwrap();
            r.t.imm.VSSetShaderResources(0, Some(&[srv]));
            assert!(!r.skips());
            r.data(2048, 1);
            assert!(r.skips());

            let query = |kind: i32| {
                let mut q = None;
                r.t.dev.CreateQuery(&D3D11_QUERY_DESC { Query: D3D11_QUERY(kind), MiscFlags: 0 }, Some(&mut q)).unwrap();
                q.unwrap().into_raw()
            };
            // D3D11_QUERY_OCCLUSION twice, D3D11_QUERY_TIMESTAMP_DISJOINT
            let (occlusion, recorded, disjoint) = (query(1), RetainedPc(query(1)), query(3));
            let dev = r.dev();
            let [occlusion, disjoint] = [occlusion, disjoint].map(|q| wrap_child(q, ChildKind::State, dev));
            ctx_begin(this, disjoint);
            assert!(r.skips());
            ctx_end(this, disjoint);
            ctx_begin(this, occlusion);
            assert!(!r.skips());
            ctx_end(this, occlusion);
            assert!(r.skips());
            ctx_begin(this, occlusion); // it never ends
            assert!(!r.skips());
            child_release(occlusion);
            assert!(r.skips());
            r.replay(RecCmd::Begin(RetainedPc::from_raw(recorded.as_ptr())));
            assert!(!r.skips());
            r.replay(RecCmd::End(RetainedPc::from_raw(recorded.as_ptr())));
            assert!(r.skips());

            // D3D11_QUERY_OCCLUSION_PREDICATE
            let desc = D3D11_QUERY_DESC { Query: D3D11_QUERY(5), MiscFlags: 0 };
            let mut predicate = None;
            r.t.dev.CreatePredicate(&desc, Some(&mut predicate)).unwrap();
            let predicate = RetainedPc(predicate.unwrap().into_raw());
            for slot in [27, 28] { r.set(slot, predicate.as_ptr(), 0, 0); } // Begin, End
            r.set(30, predicate.as_ptr(), 1, 0); // SetPredication
            assert!(!r.skips());
            r.set(30, none, 0, 0);
            assert!(r.skips());

            let types = "struct C { float e[3] : SV_TessFactor; float i : SV_InsideTessFactor; };\n\
                struct P { float4 p : SV_Position; };\n";
            let hs = format!("{types}C pc(InputPatch<P, 3> v) {{ C c = (C)0; return c; }}\n\
                [domain(\"tri\")] [partitioning(\"integer\")] [outputtopology(\"triangle_cw\")]\n\
                [outputcontrolpoints(3)] [patchconstantfunc(\"pc\")]\n\
                P main(InputPatch<P, 3> v, uint n : SV_OutputControlPointID) {{ return v[n]; }}");
            let ds = format!("{types}[domain(\"tri\")] float4 main(C c, float3 u : SV_DomainLocation,\n\
                const OutputPatch<P, 3> v) : SV_Position {{ return v[0].p * u.x; }}");
            let gs = format!("{types}[maxvertexcount(1)]\n\
                void main(point P v[1], inout PointStream<P> s) {{ s.Append(v[0]); }}");
            type Set = unsafe extern "system" fn(*mut c_void, *mut c_void);
            let stages: [(&str, &str, CreateShader, Set); 4] = [
                (&hs, "hs_5_0", dev_create_hs, ctx_hs_set_shader),
                (&ds, "ds_5_0", dev_create_ds, ctx_ds_set_shader),
                (&gs, "gs_5_0", dev_create_gs, ctx_gs_set_shader),
                ("RWBuffer<uint> b : register(u2); float4 main() : SV_Target { b[0] = 1; return 0; }",
                    "ps_5_0", dev_create_ps, ctx_ps_set_shader),
            ];
            for (code, target, create, set) in stages {
                let shader = r.shader(code, target, create);
                set(this, shader);
                assert!(!r.skips(), "{target}");
                set(this, none);
                assert!(r.skips(), "{target}");
                child_release(shader);
            }

            // Command lists: a shader that writes the view, and any vertex shader
            r.replay(RecCmd::SetShader { pc_slot: 9, obj: RetainedPc(none), views: 1 << DWORD_SLOT });
            assert!(!r.skips());
            ctx_ps_set_shader(this, none);
            assert!(r.skips());
            let obj = RetainedPc::from_raw(unwrap_pc_child(r.vs));
            r.replay(RecCmd::SetShader { pc_slot: 11, obj, views: 1 << DWORD_SLOT });
            assert!(!r.skips());
            ctx_vs_set_shader(this, r.vs);
            assert!(r.skips());

            // A pixel shader matters if it can write a target.
            let ps = r.shader("float4 main() : SV_Target { return 1; }", "ps_5_0", dev_create_ps);
            ctx_ps_set_shader(this, ps);
            assert!(r.skips());
            let mut color = None;
            r.t.dev.CreateRenderTargetView(&r.texture(28, 0x20), None, Some(&mut color)).unwrap(); // R8G8B8A8_UNORM
            let color = RetainedPc(color.unwrap().into_raw());
            r.targets(color.as_ptr(), none, true);
            assert!(!r.skips());
            // D3D11_BLEND_DESC without a write mask
            let mut desc = [0u32; 66];
            for target in desc[2..].chunks_mut(8) { target.copy_from_slice(&[0, 2, 1, 1, 2, 1, 1, 0]); }
            let mut blend = None;
            r.t.dev.CreateBlendState(desc.as_ptr().cast(), Some(&mut blend)).unwrap();
            let blend = RetainedPc(blend.unwrap().into_raw());
            r.set(35, blend.as_ptr(), 0, 0xFFFF_FFFF); // OMSetBlendState
            assert!(r.skips());
            r.set(35, none, 0, 0xFFFF_FFFF);
            ctx_ps_set_shader(this, none);
            assert!(r.skips());

            let mut depth = None;
            r.t.dev.CreateDepthStencilView(&r.texture(45, 0x40), None, Some(&mut depth)).unwrap(); // D24_UNORM_S8_UINT
            let depth = RetainedPc(depth.unwrap().into_raw());
            r.targets(none, depth.as_ptr(), true);
            assert!(!r.skips(), "the default writes depth");
            // Depth writes, stencil, its operation if both tests pass: keep or count up
            for (writes, stencil, pass, skips) in
                [(0, 0, 4, true), (0, 1, 1, true), (0, 1, 4, false), (1, 0, 1, false)]
            {
                let desc = [writes, writes, 8, stencil, 0xFFFF, 1, 1, pass, 8, 1, 1, 1, 8u32];
                let mut state = None;
                r.t.dev.CreateDepthStencilState(desc.as_ptr().cast(), Some(&mut state)).unwrap();
                let state = RetainedPc(state.unwrap().into_raw());
                r.set(36, state.as_ptr(), 0, 0); // OMSetDepthStencilState
                assert_eq!(r.skips(), skips, "{writes} {stencil} {pass}");
            }

            // Without the view, and with it again: what is known about a view goes with it.
            r.targets(none, none, false);
            assert!(!r.skips());
            r.targets(none, none, true);
            assert!(r.draw(3, 101) && !r.draw(3, 101));

            // A buffer that can be a target too
            for (bind, refused) in [(0x80, false), (0xA0, true)] {
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: 64, Usage: D3D11_USAGE_DEFAULT, BindFlags: bind, ..Default::default()
                };
                let (mut buf, mut uav) = (None, None);
                r.t.dev.CreateBuffer(&desc, None, Some(&mut buf)).unwrap();
                let buf: ID3D11Buffer = buf.unwrap();
                let desc = [42u32, 1, 0, 16, 0]; // R32_UINT
                r.t.dev.CreateUnorderedAccessView(&buf, Some(desc.as_ptr().cast()), Some(&mut uav)).unwrap();
                let views = [RetainedPc(none), RetainedPc(none), RetainedPc(uav.unwrap().into_raw())];
                assert_eq!(view_buffers(&views).is_none(), refused);
            }
            for w in [r.vs, ps, disjoint] { child_release(w); }
        }
    }

    #[test]
    fn a_draw_keeps_what_an_earlier_draw_exported_before_the_other_view_moved() {
        #[repr(C)]
        struct Buf { vtbl: *const usize, bytes: [u8; 16] }
        #[repr(C)]
        struct Dev { vtbl: *const usize, made: Vec<*mut Buf> }
        #[repr(C)]
        struct Gpu { vtbl: *const usize, view: [u8; 16] }
        unsafe extern "system" fn refs(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn create(
            this: *mut c_void, _: *const D3D11_BUFFER_DESC, _: *const c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            let dev = &mut *this.cast::<Dev>();
            let buf = Box::into_raw(Box::new(Buf { vtbl: dev.vtbl, bytes: [0; 16] }));
            dev.made.push(buf);
            *out = buf.cast();
            S_OK
        }
        unsafe extern "system" fn map(
            _: *mut c_void, res: *mut c_void, _: u32, _: u32, _: u32, out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            (*out).p_data = ptr::addr_of_mut!((*res.cast::<Buf>()).bytes).cast();
            S_OK
        }
        unsafe extern "system" fn unmap(_: *mut c_void, _: *mut c_void, _: u32) {}
        unsafe extern "system" fn copy(
            this: *mut c_void, dst: *mut c_void, _: u32, _: u32, _: u32, _: u32,
            _: *mut c_void, _: u32, _: *const D3D11BoxRaw,
        ) {
            (*dst.cast::<Buf>()).bytes = (*this.cast::<Gpu>()).view;
        }
        unsafe extern "system" fn update(
            this: *mut c_void, _: *mut c_void, _: u32, _: *const D3D11BoxRaw, data: *const c_void, _: u32, _: u32,
        ) {
            (*this.cast::<Gpu>()).view = ptr::read_unaligned(data.cast());
        }
        let mut dev_vtbl = [0usize; 11];
        (dev_vtbl[1], dev_vtbl[2], dev_vtbl[3]) = (refs as usize, refs as usize, create as usize);
        let mut vtbl = [0usize; 49];
        (vtbl[14], vtbl[15], vtbl[46], vtbl[48]) = (map as usize, unmap as usize, copy as usize, update as usize);

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // 16 bytes of dwords at offset 0, then bytes at offset 0 of a view that isn't bound.
        let dwords = [1 << 30, 0x4b00_0000, 6 << 8, 0x4b00_0004];
        let bytes = [1 << 30, 0x4b00_0000, 2 << 8, 0x4b00_0004];
        for (regs, moved) in [(&[dwords][..], true), (&[dwords, bytes][..], false)] {
            let _regs = VertexRegs::set(regs);
            unsafe {
                set_multithread_protected(true);
                let mut dev = Dev { vtbl: dev_vtbl.as_ptr(), made: Vec::new() };
                let mut gpu = Gpu { vtbl: vtbl.as_ptr(), view: [0; 16] };
                let gpu: *mut Gpu = &mut gpu;
                let mut view = Buf { vtbl: dev_vtbl.as_ptr(), bytes: [0; 16] };
                let guest = Box::into_raw(Box::new([0u8; 16]));
                let mut wrapper = D3D11DeviceXObj {
                    vtbl: ptr::null(), refs: AtomicU32::new(1), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                    inner: ptr::addr_of_mut!(dev).cast(), ctx_wrapper: ptr::null_mut(),
                };
                let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
                ctx.abi_v2 = 1;
                ctx.dev_wrapper = ptr::addr_of_mut!(wrapper).cast();
                ctx.inner = gpu.cast();
                let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
                let arc = state_arc(this, true).unwrap();
                {
                    let mut g = arc.lock().unwrap();
                    g.shader = true;
                    g.inner = ctx.inner;
                    let buf = RetainedPc::from_raw(ptr::addr_of_mut!(view).cast());
                    g.dword = Target { va: guest as usize, len: 16, buf };
                }

                let exports = begin(this, ctx.inner);
                assert_eq!(exports, [0]);
                (&mut (*gpu).view)[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
                finish(this, ctx.inner, exports, [0; 4]);

                // Another byte view with the same offsets, then a draw that writes the rest.
                let elsewhere = Target { va: 0x10_0000, len: 16, buf: RetainedPc(ptr::null_mut()) };
                let first = moved.then(|| std::mem::replace(&mut arc.lock().unwrap().byte, elsewhere));
                let exports = begin(this, ctx.inner);
                assert_eq!(exports, [usize::from(moved)]);
                (&mut (*gpu).view)[8..].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
                finish(this, ctx.inner, exports, [0; 4]);

                flush_dirty_inner(&mut arc.lock().unwrap(), None, None, false, false);
                assert_eq!(*guest, [4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13], "moved: {moved}");

                // The first byte view is back, and guest memory is as the first draw left it. The
                // host view is not: the second draw wrote the rest.
                if let Some(first) = first {
                    arc.lock().unwrap().byte = first;
                    *guest = [4, 3, 2, 1, 8, 7, 6, 5, 0, 0, 0, 0, 0, 0, 0, 0];
                    let exports = begin(this, ctx.inner);
                    assert_eq!(exports, [0]);
                    assert_eq!((*gpu).view, [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]);
                    finish(this, ctx.inner, exports, [0; 4]);
                    flush_dirty_inner(&mut arc.lock().unwrap(), None, None, false, false);
                    assert_eq!(*guest, [4, 3, 2, 1, 8, 7, 6, 5, 0, 0, 0, 0, 0, 0, 0, 0]);
                }
                sync_dirty_entry(&arc, entry_meta(&mut arc.lock().unwrap()));
                detach(this);
                for b in dev.made { drop(Box::from_raw(b)); }
                drop(Box::from_raw(guest));
            }
        }
    }

    #[test]
    fn overwritten_one_buffer_preserves_dirty_range_of_other_view() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest_byte = [0u8; 4];
        let mut guest_dword = [0u8; 4];
        let mut mock = mock_ctx(&[0xAA, 0xBB, 0xCC, 0xDD], &[0x04, 0x03, 0x02, 0x01]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();

            let mut r_byte = mock_range([guest_byte.as_mut_ptr() as usize, 0], 4, 0, Some(overwritten_epoch(false)));
            let byte_buf = r_byte.buf.as_ptr();
            r_byte.dirty = true;
            let mut r_dword = mock_range([guest_dword.as_mut_ptr() as usize, 0], 4, 1, Some(overwritten_epoch(true)));
            let dword_buf = r_dword.buf.as_ptr();
            r_dword.dword = true;
            r_dword.dirty = true;
            VIEWS[0].store(byte_buf as usize, Ordering::Release);
            VIEWS[1].store(dword_buf as usize, Ordering::Release);
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(r_byte);
                g.ranges.push(r_dword);
                g.dirty = 2;
            }
            sync_dirty_entry(&arc, entry_meta(&mut arc.lock().unwrap()));

            let e0_before = overwritten_epoch(false);
            let e1_before = overwritten_epoch(true);
            overwritten(byte_buf);
            assert_eq!(overwritten_epoch(false), e0_before + 1);
            assert_eq!(overwritten_epoch(true), e1_before);
            assert_eq!(guest_byte, [0xAA, 0xBB, 0xCC, 0xDD]);
            assert_eq!(guest_dword, [0, 0, 0, 0]);
            assert_eq!(arc.lock().unwrap().dirty, 1);

            {
                let mut g = arc.lock().unwrap();
                flush_dirty_inner(&mut g, None, None, false, false);
                assert_eq!(g.dirty, 0);
            }
            assert_eq!(guest_dword, [0x01, 0x02, 0x03, 0x04]);

            VIEWS[0].store(0, Ordering::Release);
            VIEWS[1].store(0, Ordering::Release);
            detach(this);
        }
    }

    #[test]
    fn dirty_bounds_skips_disjoint_and_ignores_stale_meta_seq() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let arc_a = Arc::new(Mutex::new(Inner::new(0xA000, ptr::null_mut())));
        let arc_b = Arc::new(Mutex::new(Inner::new(0xB000, ptr::null_mut())));
        let base_a = 0x2000_0000usize;
        let base_b = 0x2001_0000usize;

        sync_dirty_entry(&arc_a, (0xA000, 1, 0, true, false, vec![(base_a, base_a + 64)], 2));
        sync_dirty_entry(&arc_b, (0xB000, 1, 0, true, false, vec![(base_b, base_b + 64)], 2));
        assert!(!overlaps_dirty(base_a - 64, 64));
        assert!(!overlaps_dirty(base_a + 64, 64));
        assert!(!overlaps_dirty(base_b + 64, 64));
        assert!(overlaps_dirty(base_a + 32, 64));
        assert!(overlaps_dirty(base_b, 16));

        // A stale lower-seq update must not shrink bounds or clear a live entry.
        sync_dirty_entry(&arc_a, (0xA000, 1, 0, false, false, Vec::new(), 1));
        assert!(overlaps_dirty(base_a, 16));

        // Disjoint before_cpu_read returns cleanly without touching either entry.
        before_cpu_read(base_a + 128, 64);
        assert!(overlaps_dirty(base_a, 16) && overlaps_dirty(base_b, 16));

        unregister_arc(&arc_a);
        assert!(!overlaps_dirty(base_a, 64));
        assert!(overlaps_dirty(base_b, 64));
        unregister_arc(&arc_b);
        assert!(!overlaps_dirty(base_b, 64));
    }

    fn take_poll_stats() -> (usize, usize, usize, usize) {
        (
            TEST_SNAP_INLINE.swap(0, Ordering::Relaxed),
            TEST_SNAP_SPILLED.swap(0, Ordering::Relaxed),
            TEST_POLL_SYNC_SKIPPED.swap(0, Ordering::Relaxed),
            TEST_POLL_SYNC_FULL.swap(0, Ordering::Relaxed),
        )
    }

    #[test]
    fn fence_poll_unchanged_skips_dirty_sync_and_allocation() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            note_fence(rig.this(), 10);
            let seq0 = rig.state().lock().unwrap().meta_seq;

            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));
            assert_eq!(rig.state().lock().unwrap().meta_seq, seq0);
            assert_eq!(&rig.gpu.ops[..], b"CSF");

            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));
            assert_eq!(rig.state().lock().unwrap().meta_seq, seq0);
            assert_eq!(&rig.gpu.ops[..], b"CSF");

            rig.gpu.done = 1;
            assert_eq!(flush_for_fence(10), 0);
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            assert_eq!(rig.title().0, 1);
            assert_eq!(dirty_count(), 0);
            assert!(rig.state().lock().unwrap().meta_seq > seq0);
            detach(rig.this());
        }
    }

    #[test]
    fn fence_poll_partial_readiness_and_queued_write_triggers_full_sync() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            rig.eop(77);
            note_fence(rig.this(), 10);
            rig.draw(2);
            note_fence(rig.this(), 12);

            let state = rig.state();
            let seq0 = state.lock().unwrap().meta_seq;
            let spans_before = {
                let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                reg.iter().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap().spans.len()
            };
            assert_eq!(spans_before, 2);

            rig.gpu.done = 1;
            take_poll_stats();
            assert_eq!(flush_for_fence(12), 1);
            assert_eq!(rig.title(), (1, 77));
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            let seq1 = state.lock().unwrap().meta_seq;
            assert!(seq1 > seq0);
            let spans_after = {
                let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                reg.iter().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap().spans.len()
            };
            assert_eq!(spans_after, 1);

            // Stale-host discard on a second dirty range while the first still holds the fence
            // must also trigger a full DIRTY sync.
            let mut guest2 = Box::new([0u8; 8]);
            let mut r2 = mock_range([guest2.as_mut_ptr() as usize, 0], 8, 1, Some(overwritten_epoch(true)));
            r2.dword = true;
            r2.dirty = true;
            r2.first_gen = 1;
            r2.range_gen = 1;
            r2.idle = vec![RetainedPc(mock_staging())];
            {
                let mut g = state.lock().unwrap();
                g.ranges.push(r2);
                g.dirty = g.ranges.iter().filter(|r| r.dirty).count();
                let meta = entry_meta(&mut g);
                sync_dirty_entry(&state, meta);
            }
            let seq2 = state.lock().unwrap().meta_seq;
            OVERWRITTEN[1].fetch_add(1, Ordering::Release);
            take_poll_stats();
            assert_eq!(flush_for_fence(12), 1);
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            assert!(state.lock().unwrap().meta_seq > seq2);
            assert_eq!(state.lock().unwrap().dirty, 1);

            rig.gpu.done = 2;
            assert_eq!(flush_for_fence(12), 0);
            assert_eq!(rig.title(), (2, 77));
            detach(rig.this());
        }
    }

    #[test]
    fn fence_poll_stale_publication_or_owner_mismatch_triggers_full_sync() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            note_fence(rig.this(), 10);
            let state = rig.state();

            // Sub-case A: stale published seq.
            {
                let mut reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                let e = reg.iter_mut().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap();
                e.seq = e.seq.wrapping_sub(1);
            }
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            {
                let g = state.lock().unwrap();
                let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                let e = reg.iter().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap();
                assert_eq!(e.seq, g.meta_seq);
            }
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));

            // Sub-case B: owner_tid drift via `unchanged` without republishing DIRTY.
            let other_tid = cur_tid().wrapping_add(1);
            {
                let mut g = state.lock().unwrap();
                g.owner_tid = other_tid;
                let meta = entry_meta(&mut g);
                sync_dirty_entry(&state, meta);
            }
            assert!(!unchanged(rig.this(), &mut []));
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            {
                let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                let e = reg.iter().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap();
                assert_eq!(e.owner_tid, cur_tid());
            }
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));

            // Sub-case C: earliest_fence mismatch.
            {
                let mut reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                let e = reg.iter_mut().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap();
                e.earliest_fence = 5;
            }
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 0, 1));
            {
                let reg = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
                let e = reg.iter().find(|e| Arc::ptr_eq(&e.state, &state)).unwrap();
                assert_eq!(e.earliest_fence, 10);
            }
            detach(rig.this());
        }
    }

    #[test]
    fn fence_poll_two_contexts_one_ready_one_pending_and_non_owner_helper() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig_a = Rig::new(true);
            let mut rig_b = Rig::new(true);
            rig_a.draw(1);
            note_fence(rig_a.this(), 10);
            rig_b.draw(2);
            note_fence(rig_b.this(), 10);
            assert_eq!(dirty_count(), 2);

            rig_a.gpu.done = 1;
            rig_b.gpu.done = 0;
            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (0, 1, 1, 1));
            assert_eq!(rig_a.title().0, 1);
            assert_eq!(rig_b.title().0, 0);
            assert_eq!(dirty_count(), 1);
            assert_eq!(&rig_b.gpu.ops[..], b"CSF");

            take_poll_stats();
            assert_eq!(flush_for_fence(10), 1);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));

            let used = {
                let state_b = rig_b.state();
                let mut g = state_b.lock().unwrap();
                g.asked = false;
                g.used_us
            };
            take_poll_stats();
            let pending = std::thread::spawn(|| flush_for_fence(10)).join().unwrap();
            assert_eq!(pending, 1);
            assert!(rig_b.state().lock().unwrap().asked);
            assert_eq!(take_poll_stats(), (1, 0, 1, 0));

            rig_b.gpu.done = 1;
            assert!(!land_idle(used));
            assert_eq!(rig_b.title().0, 2);
            assert_eq!(dirty_count(), 0);
            let after = std::thread::spawn(|| flush_for_fence(10)).join().unwrap();
            assert_eq!(after, 0);

            detach(rig_a.this());
            detach(rig_b.this());
        }
    }

    /// Device, context, fence and compute view in one object, as their slots don't collide.
    #[repr(C)]
    struct MockGpu {
        vtbl: *const usize,
        /// What the draws so far have written.
        out: [u8; 8],
        ops: Vec<u8>,
        fenced: bool,
        busy: bool,
        done: u64,
        view_of: *mut c_void,
        lock: MockLock,
        /// The value of the title and what it was each time after exported bytes landed.
        watched: *const u32,
        seen: Vec<u32>,
    }

    /// The lock of the context. If `state` is set, the render thread had it and draws again.
    #[repr(C)]
    struct MockLock { vtbl: *const usize, held: bool, state: *const Mutex<Inner>, state_was_free: bool }

    fn lock_vtbl() -> &'static [usize; 5] {
        unsafe extern "system" fn refs(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn enter(l: *mut c_void) {
            let l = &mut *(l as *mut MockLock);
            l.held = true;
            if let Some(state) = l.state.as_ref() {
                l.state_was_free = state.try_lock().map(|mut g| g.drawing = Some([0; 2])).is_ok();
            }
        }
        unsafe extern "system" fn leave(l: *mut c_void) { (*(l as *mut MockLock)).held = false; }
        static V: OnceLock<[usize; 5]> = OnceLock::new();
        V.get_or_init(|| [0, refs as usize, refs as usize, enter as usize, leave as usize])
    }

    #[repr(C)]
    struct MockStaging { vtbl: *const usize, bytes: [u8; 8] }

    unsafe fn mock_staging() -> *mut c_void {
        Box::into_raw(Box::new(MockStaging { vtbl: gpu_vtbl().as_ptr(), bytes: [0; 8] })).cast()
    }

    fn gpu_vtbl() -> &'static [usize; 160] {
        unsafe extern "system" fn query(g: *mut c_void, iid: *const c_void, out: *mut *mut c_void) -> HRESULT {
            if *iid.cast::<windows_core::GUID>() == ID3D11Multithread::IID {
                *out = ptr::addr_of_mut!((*(g as *mut MockGpu)).lock).cast();
                return S_OK;
            }
            if !(*(g as *mut MockGpu)).fenced { return E_NOINTERFACE; }
            *out = g;
            S_OK
        }
        unsafe extern "system" fn refs(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn create_buffer(
            _: *mut c_void, _: *const D3D11_BUFFER_DESC, _: *const c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            *out = mock_staging();
            S_OK
        }
        unsafe extern "system" fn view_resource(g: *mut c_void, out: *mut *mut c_void) {
            *out = (*(g as *mut MockGpu)).view_of;
        }
        unsafe extern "system" fn completed(g: *mut c_void) -> u64 { (*(g as *mut MockGpu)).done }
        unsafe extern "system" fn map(
            g: *mut c_void, staging: *mut c_void, _: u32, _: u32, flags: u32, out: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT {
            let g = &mut *(g as *mut MockGpu);
            if g.busy && flags & D3D11_MAP_FLAG_DO_NOT_WAIT != 0 {
                g.ops.push(b'B');
                return DXGI_ERROR_WAS_STILL_DRAWING;
            }
            g.ops.push(b'M');
            (*out).p_data = (*(staging as *mut MockStaging)).bytes.as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(g: *mut c_void, _: *mut c_void, _: u32) {
            let g = &mut *(g as *mut MockGpu);
            if !g.watched.is_null() { g.seen.push(ptr::read_volatile(g.watched)); }
        }
        unsafe extern "system" fn copy(
            g: *mut c_void, staging: *mut c_void, _: u32, _: u32, _: u32, _: u32,
            _: *mut c_void, _: u32, _: *const D3D11BoxRaw,
        ) {
            let g = &mut *(g as *mut MockGpu);
            g.ops.push(b'C');
            (*(staging as *mut MockStaging)).bytes = g.out;
        }
        unsafe extern "system" fn update(
            g: *mut c_void, _: *mut c_void, _: u32, _: *const D3D11BoxRaw, _: *const c_void, _: u32, _: u32,
        ) {
            (*(g as *mut MockGpu)).ops.push(b'W');
        }
        unsafe extern "system" fn create_fence(
            g: *mut c_void, _: u64, _: i32, _: *const c_void, out: *mut *mut c_void,
        ) -> HRESULT {
            *out = g;
            S_OK
        }
        unsafe extern "system" fn get_uavs(g: *mut c_void, _: u32, n: u32, out: *mut *mut c_void) {
            for i in 0..n as usize { *out.add(i) = ptr::null_mut(); }
            *out = g;
        }
        unsafe extern "system" fn flush(g: *mut c_void) { (*(g as *mut MockGpu)).ops.push(b'F'); }
        unsafe extern "system" fn get_data(
            g: *mut c_void, _: *mut c_void, _: *mut c_void, _: u32, _: u32,
        ) -> HRESULT {
            (*(g as *mut MockGpu)).ops.push(b'G');
            S_OK
        }
        unsafe extern "system" fn get_targets_and_uavs(
            g: *mut c_void, _: u32, _: *mut *mut c_void, _: *mut *mut c_void, start: u32, n: u32,
            out: *mut *mut c_void,
        ) {
            for i in 0..n { *out.add(i as usize) = if start + i == BYTE_SLOT { g } else { ptr::null_mut() }; }
        }
        unsafe extern "system" fn get_cs(
            _: *mut c_void, _: *mut *mut c_void, _: *mut *mut c_void, _: *mut u32,
        ) {}
        // For Draw, Dispatch and ClearUnorderedAccessViewUint
        unsafe extern "system" fn nothing(_: *mut c_void) {}
        unsafe extern "system" fn signal(g: *mut c_void, _: *mut c_void, _: u64) -> HRESULT {
            (*(g as *mut MockGpu)).ops.push(b'S');
            S_OK
        }
        static V: OnceLock<[usize; 160]> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = [0usize; 160];
            v[0] = query as usize;
            v[1] = refs as usize;
            v[2] = refs as usize;
            v[3] = create_buffer as usize;
            v[7] = view_resource as usize;
            v[8] = completed as usize;
            v[14] = map as usize;
            v[15] = unmap as usize;
            v[46] = copy as usize;
            v[48] = update as usize;
            v[68] = create_fence as usize;
            v[CS_GET_UAVS] = get_uavs as usize;
            v[107] = get_cs as usize;
            v[29] = get_data as usize;
            for slot in [13, 41, 51] { v[slot] = nothing as usize; }
            v[OM_GET_TARGETS_AND_UAVS] = get_targets_and_uavs as usize;
            v[111] = flush as usize;
            v[147] = signal as usize;
            v
        })
    }

    struct Rig {
        gpu: Box<MockGpu>,
        _dev: Box<D3D11DeviceXObj>,
        ctx: Box<D3D11ContextXV2Obj>,
        guest: Box<[u8; 8]>,
        value: Box<u32>,
    }

    impl Rig {
        unsafe fn new(fenced: bool) -> Rig {
            set_multithread_protected(true);
            let mut value = Box::new(0u32);
            let mut gpu = Box::new(MockGpu {
                vtbl: gpu_vtbl().as_ptr(), out: [0; 8], ops: Vec::new(), fenced, busy: false, done: 0,
                view_of: ptr::null_mut(),
                lock: MockLock { vtbl: lock_vtbl().as_ptr(), held: false, state: ptr::null(), state_was_free: false },
                watched: ptr::addr_of_mut!(*value), seen: Vec::new(),
            });
            let mut dev = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(),
                refs: AtomicU32::new(1),
                abi_v2: 1,
                magic: DEVICE_WRAPPER_MAGIC,
                inner: ptr::addr_of_mut!(*gpu).cast(),
                ctx_wrapper: ptr::null_mut(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1;
            ctx.dev_wrapper = ptr::addr_of_mut!(*dev).cast();
            ctx.inner = ptr::addr_of_mut!(*gpu).cast();
            let mut rig = Rig { gpu, _dev: dev, ctx, guest: Box::new([0; 8]), value };
            let host = Some(overwritten_epoch(false));
            let mut r = mock_range([rig.guest.as_mut_ptr() as usize, 0], 8, 0, host);
            r.idle = vec![RetainedPc(mock_staging())];
            let state = state_arc(rig.this(), true).unwrap();
            {
                let mut g = state.lock().unwrap();
                g.shader = true;
                // The mocks don't count references.
                g.byte = Target { va: r.va[0], len: 8, buf: RetainedPc(r.buf.as_ptr()) };
                g.ranges.push(r);
            }
            rig
        }

        fn this(&mut self) -> *mut c_void { ptr::addr_of_mut!(*self.ctx).cast() }

        unsafe fn state(&mut self) -> Arc<Mutex<Inner>> { state_arc(self.this(), false).unwrap() }

        unsafe fn begin(&mut self, registers: Option<Vec<[u32; 4]>>) -> Vec<usize> {
            begin_with(self.this(), self.ctx.inner, || registers)
        }

        /// The title changes the first dword of the range.
        unsafe fn change_dword(&mut self) {
            ptr::write_volatile(self.guest.as_mut_ptr().cast::<[u8; 4]>(), [9; 4]);
        }

        /// A draw that exports `byte` everywhere.
        unsafe fn draw(&mut self, byte: u8) {
            self.gpu.out = [byte; 8];
            finish(self.this(), self.ctx.inner, vec![0], [0; 4]);
        }

        unsafe fn eop(&mut self, val: u32) {
            let dst = ptr::addr_of_mut!(*self.value) as usize;
            write_eop(self.this(), dst, val as u64, false);
        }

        /// What the title sees: the first exported byte and the value.
        unsafe fn title(&self) -> (u8, u32) {
            (ptr::read_volatile(self.guest.as_ptr()), ptr::read_volatile(&*self.value))
        }

        /// Makes the buffer of the byte view count as one that has been bound.
        unsafe fn follow_view(&mut self) -> *mut c_void {
            let buf = self.state().lock().unwrap().byte.buf.as_ptr();
            VIEWS[0].store(buf as usize, Ordering::Release);
            buf
        }

        unsafe fn copies(&mut self) -> usize {
            state_arc(self.this(), false).unwrap().lock().unwrap().ranges[0].copies.len()
        }
    }

    #[test]
    fn end_of_pipe_value_follows_the_exports_without_a_wait() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            rig.eop(7);
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((0, 0), &b"CS"[..]));
            // The fence says that the GPU is not ready, so nobody asks `Map`.
            flushed(rig.this());
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((0, 0), &b"CS"[..]));
            rig.gpu.done = 1;
            flushed(rig.this());
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((5, 7), &b"CSM"[..]));
            assert_eq!(rig.gpu.seen, [0]); // the value was not there before the bytes
            // Nothing is dirty now, so the next value goes straight to memory.
            rig.eop(8);
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((5, 8), &b"CSM"[..]));
            detach(rig.this());
        }
    }

    #[test]
    fn helper_delivers_the_value_after_the_render_thread_has_gone() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let round = |now: u64| std::thread::spawn(move || unsafe { land_idle(now) }).join().unwrap();
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            rig.eop(7);
            // Not yet: the render thread was here a moment ago.
            assert!(round(0));
            assert_eq!(&rig.gpu.ops[..], b"CS");
            // The title never flushes, so the helper has to. Once is enough.
            assert!(round(u64::MAX) && round(u64::MAX));
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((0, 0), &b"CSF"[..]));
            rig.gpu.done = 1;
            assert!(!round(u64::MAX));
            assert_eq!(rig.title(), (5, 7));
            assert!(!round(u64::MAX));
            detach(rig.this());
        }
    }

    #[test]
    fn queued_values_keep_their_order_and_wait_only_for_earlier_draws() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut wide = 0u64;
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            rig.eop(1);
            rig.draw(2);
            rig.eop(2); // the same address again
            write_eop(rig.this(), ptr::addr_of_mut!(wide) as usize, 3 << 32, true);
            rig.draw(3); // no value waits for this draw
            assert_eq!(&rig.gpu.ops[..], b"CSCS");
            rig.gpu.done = 1;
            assert!(land_idle(u64::MAX));
            assert_eq!((rig.title(), ptr::read_volatile(&wide)), ((1, 1), 0));
            rig.gpu.done = 2;
            assert!(!land_idle(u64::MAX));
            assert_eq!((rig.title(), ptr::read_volatile(&wide)), ((2, 2), 3 << 32));
            assert_eq!(rig.gpu.seen, [0, 1]);
            before_cpu_read_all();
            assert_eq!(rig.title(), (3, 2));
            detach(rig.this());
        }
    }

    #[test]
    fn new_draws_do_not_starve_the_oldest_value() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            for n in 1..=6 {
                rig.draw(n as u8);
                rig.eop(n);
            }
            assert_eq!(rig.copies(), MAX_COPIES);
            rig.gpu.done = 1;
            assert!(land_idle(u64::MAX));
            assert_eq!(rig.title(), (1, 1));
            rig.gpu.done = 6;
            assert!(!land_idle(u64::MAX));
            assert_eq!(rig.title(), (6, 6));
            detach(rig.this());
        }
    }

    #[test]
    fn map_tells_when_a_copy_is_ready_without_a_fence() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(false);
            rig.gpu.busy = true;
            rig.draw(5);
            rig.eop(7);
            assert!(land_idle(u64::MAX));
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((0, 0), &b"CBF"[..]));
            rig.gpu.busy = false;
            assert!(!land_idle(u64::MAX));
            assert_eq!(rig.title(), (5, 7));
            detach(rig.this());
        }
    }

    #[test]
    fn a_fence_is_pending_until_the_exports_before_it_have_landed() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            note_fence(rig.this(), 10);
            note_fence(rig.this(), 11); // no draw in between
            rig.draw(2);
            note_fence(rig.this(), 12);
            assert_eq!(&rig.gpu.ops[..], b"CSCS");
            // The title only asks from here on, so the first answer submits the copies.
            assert_eq!([9, 10, 11, 12, 10].map(flush_for_fence), [0, 1, 1, 1, 1]);
            assert_eq!((rig.title().0, &rig.gpu.ops[..]), (0, &b"CSCSF"[..]));
            rig.gpu.done = 1;
            assert_eq!([12, 11, 10].map(flush_for_fence), [1, 0, 0]);
            assert_eq!((rig.title().0, &rig.gpu.ops[..]), (1, &b"CSCSFM"[..]));
            // A later draw holds back only the fences after it.
            rig.draw(3);
            rig.gpu.done = 2;
            assert_eq!([12, 13].map(flush_for_fence), [0, 0]);
            assert_eq!(rig.title().0, 2);
            note_fence(rig.this(), 14);
            assert_eq!([12, 14].map(flush_for_fence), [0, 1]);
            rig.gpu.done = 3;
            assert_eq!(flush_for_fence(14), 0);
            assert_eq!(rig.title().0, 3);
            detach(rig.this());
        }
    }

    #[test]
    fn a_present_of_another_thread_does_not_cost_an_open_draw_its_result() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            flushed(rig.this());
            rig.gpu.done = 1;
            // The next draw is between `begin` and `finish` when another thread presents.
            let epochs = [overwritten_epoch(false), overwritten_epoch(true)];
            {
                let state = rig.state();
                let mut g = state.lock().unwrap();
                g.drawing = Some(epochs);
                g.owner_tid = cur_tid().wrapping_add(1);
            }
            rig.change_dword();
            flushed(rig.this());
            assert!(rig.state().lock().unwrap().drawing.is_some());
            rig.draw(2);
            note_fence(rig.this(), 10);
            rig.gpu.done = u64::MAX;
            assert_eq!(flush_for_fence(10), 0);
            assert_eq!(rig.guest[4..], [2; 4]);
            detach(rig.this());
        }
    }

    #[test]
    fn a_poll_of_another_thread_leaves_the_context_to_the_helper() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            note_fence(rig.this(), 10);
            let poll = || std::thread::spawn(|| flush_for_fence(10)).join().unwrap();
            let used = rig.state().lock().unwrap().used_us;
            assert!(land_idle(used)); // the context is in use
            assert_eq!((poll(), &rig.gpu.ops[..]), (1, &b"CS"[..]));
            // After the question it doesn't have to be idle.
            assert!(land_idle(used));
            assert_eq!(&rig.gpu.ops[..], b"CSF");
            rig.gpu.done = 1;
            assert_eq!((poll(), rig.title().0), (1, 0));
            assert!(!land_idle(used));
            assert_eq!((poll(), rig.title().0, &rig.gpu.ops[..]), (0, 1, &b"CSFM"[..]));
            detach(rig.this());
        }
    }

    #[test]
    fn a_fence_that_no_started_copy_covers_flushes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            // Fences of the copy engine start no copies.
            note_fence_all(20);
            assert_eq!(flush_for_fence(20), 0);
            assert_eq!((rig.title().0, &rig.gpu.ops[..]), (5, &b"CM"[..]));
            detach(rig.this());
        }
    }

    #[test]
    fn fences_that_nobody_asks_for_do_not_pile_up() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            for n in 1..=100 {
                rig.draw(n as u8);
                note_fence(rig.this(), n);
                rig.gpu.done = n - 1;
                flushed(rig.this());
            }
            assert!(rig.state().lock().unwrap().fences.len() <= MAX_COPIES);
            // The GPU never gets further here.
            for n in 101..=100 + 2 * MAX_QUEUED as u64 {
                rig.draw(n as u8);
                note_fence(rig.this(), n);
                assert!(rig.state().lock().unwrap().fences.len() <= MAX_QUEUED);
            }
            detach(rig.this());
        }
    }

    #[test]
    fn every_flush_lands_the_queued_values_too() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let flushes: [fn(&mut Rig); 7] = [
            |r| unsafe { flush_all(r.this()) },
            |_| before_cpu_read_all(),
            |r| before_cpu_read(r.guest.as_ptr() as usize, 1),
            // Only the value itself is in this range.
            |r| before_cpu_read(ptr::addr_of!(*r.value) as usize, 4),
            |r| unsafe {
                note_fence(r.this(), 10);
                r.gpu.done = u64::MAX;
                assert_eq!(flush_for_fence(10), 0);
            },
            |_| overwritten_all(),
            |r| unsafe { detach(r.this()) },
        ];
        for (i, flush) in flushes.into_iter().enumerate() {
            unsafe {
                let mut rig = Rig::new(true);
                rig.draw(4);
                rig.eop(6);
                rig.draw(5);
                rig.eop(7);
                assert_eq!(rig.title(), (0, 0), "flush {i}");
                flush(&mut rig);
                assert_eq!(rig.title(), (5, 7), "flush {i}");
                assert!(!land_idle(u64::MAX), "flush {i}");
                detach(rig.this());
            }
        }
    }

    #[test]
    fn unprotected_context_and_lost_device_do_not_keep_the_value() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe extern "system" fn removed(
            _: *mut c_void, _: *mut c_void, _: u32, _: u32, _: u32, _: *mut D3D11MappedSubresourceRaw,
        ) -> HRESULT { 0x887A_0005_u32 as i32 }
        unsafe {
            // The helper must not use such a context, so the write waits as before.
            let mut rig = Rig::new(true);
            set_multithread_protected(false);
            rig.draw(5);
            rig.eop(7);
            set_multithread_protected(true);
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((5, 7), &b"CM"[..]));
            detach(rig.this());

            let mut rig = Rig::new(true);
            rig.draw(5);
            rig.eop(7);
            rig.draw(6);
            let mut lost = *gpu_vtbl();
            lost[14] = removed as usize;
            rig.gpu.vtbl = lost.as_ptr();
            rig.gpu.done = u64::MAX;
            assert!(!land_idle(u64::MAX));
            assert_eq!(rig.title(), (0, 7));
            detach(rig.this());
        }
    }

    #[test]
    fn a_dword_the_title_changed_does_not_cost_later_results() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            rig.eop(1);
            rig.draw(2);
            rig.eop(2);
            ptr::write_volatile(rig.guest.as_mut_ptr().cast::<[u8; 4]>(), [9; 4]);
            rig.gpu.done = 1;
            assert!(!land_idle(u64::MAX));
            assert_eq!(ptr::read_volatile(&*rig.guest), [9, 9, 9, 9, 2, 2, 2, 2]);
            assert_eq!(rig.title(), (9, 2));
            detach(rig.this());
        }
    }

    /// The stream constant of a shader that exports the first `n` bytes of the byte view.
    fn first_bytes(n: u32) -> Option<Vec<[u32; 4]>> {
        Some(vec![[0x4000_0000, 0x4b00_0000, 2 << 8, 0x4b00_0000 | n]])
    }

    #[test]
    fn helper_leaves_the_context_alone_during_a_draw() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            rig.eop(1);
            let before = now_us();
            let exports = rig.begin(first_bytes(8));
            rig.gpu.done = 1;
            assert_eq!(exports, [0]);
            assert!(rig.state().lock().unwrap().drawing.is_some());
            rig.change_dword();
            // However late it is, the helper only looks again.
            assert!(land_idle(u64::MAX));
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((9, 0), &b"CS"[..]));
            rig.gpu.out = [2; 8];
            finish(rig.this(), rig.ctx.inner, exports, [0; 4]);
            assert_eq!(rig.state().lock().unwrap().drawing, None);
            // The draw counts as a use of the context.
            assert!(land_idle(before + RENDER_IDLE_US - 1));
            assert_eq!(rig.title(), (9, 0));
            assert!(!land_idle(u64::MAX));
            assert_eq!(ptr::read_volatile(&*rig.guest), [9, 9, 9, 9, 2, 2, 2, 2]);
            assert_eq!(rig.title(), (9, 1));
            detach(rig.this());
        }
    }

    #[test]
    fn begin_leaves_no_draw_open_when_it_returns_no_exports() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        type Case = (&'static str, fn(&mut Rig), Option<Vec<[u32; 4]>>);
        let cases: [Case; 6] = [
            ("detached", |r| unsafe { r.state().lock().unwrap().detached = true }, first_bytes(8)),
            ("other shader", |r| unsafe { r.state().lock().unwrap().shader = false }, first_bytes(8)),
            ("no registers", |_| {}, None),
            ("no stream", |_| {}, Some(vec![[0; 4]])),
            ("outside of the view", |_| {}, first_bytes(16)),
            // The range is a new one, and there is no device to make its staging buffer.
            ("no staging buffer", |r| r.ctx.dev_wrapper = ptr::null_mut(), first_bytes(4)),
        ];
        unsafe {
            for (name, prepare, registers) in cases {
                let mut rig = Rig::new(true);
                prepare(&mut rig);
                // Left over from a draw without `finish`.
                rig.state().lock().unwrap().drawing = Some([0; 2]);
                assert!(rig.begin(registers).is_empty(), "{name}");
                assert_eq!(rig.state().lock().unwrap().drawing, None, "{name}");
                detach(rig.this());
            }
            // Without `finish`, the next end-of-pipe write closes the draw.
            let mut rig = Rig::new(true);
            rig.draw(5);
            assert_eq!(rig.begin(first_bytes(8)), [0]);
            rig.eop(7);
            rig.gpu.done = 1;
            assert!(!land_idle(u64::MAX));
            assert_eq!(rig.title(), (5, 7));
            detach(rig.this());
        }
    }

    #[test]
    fn a_flush_during_a_draw_does_not_cost_its_result() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(1);
            let exports = rig.begin(first_bytes(8));
            rig.change_dword();
            before_cpu_read_all();
            assert_eq!(ptr::read_volatile(&*rig.guest), [9, 9, 9, 9, 1, 1, 1, 1]);
            assert_eq!(rig.state().lock().unwrap().ranges[0].host, None);
            rig.gpu.out = [2; 8];
            finish(rig.this(), rig.ctx.inner, exports, [0; 4]);
            rig.eop(1);
            assert_eq!(rig.title(), (9, 0));
            rig.gpu.done = 1;
            assert!(!land_idle(u64::MAX));
            assert_eq!(ptr::read_volatile(&*rig.guest), [9, 9, 9, 9, 2, 2, 2, 2]);
            assert_eq!(rig.title(), (9, 1));

            // Something else has written the host view, so its content is not the result.
            let exports = rig.begin(first_bytes(8));
            overwritten_all();
            finish(rig.this(), rig.ctx.inner, exports, [0; 4]);
            let host = rig.state().lock().unwrap().ranges[0].host;
            assert_ne!(host, Some(overwritten_epoch(false)));
            detach(rig.this());
        }
    }

    #[test]
    fn helper_waits_for_the_context_without_blocking_other_threads() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            rig.eop(7);
            rig.gpu.done = 1;
            let state = rig.state();
            rig.gpu.lock.state = Arc::as_ptr(&state);
            assert!(land_idle(u64::MAX));
            assert!(rig.gpu.lock.state_was_free && !rig.gpu.lock.held);
            // The render thread was faster and draws, so nothing has landed.
            assert_eq!((rig.title(), &rig.gpu.ops[..]), ((0, 0), &b"CS"[..]));
            rig.gpu.lock.state = ptr::null();
            state.lock().unwrap().drawing = None;
            assert!(!land_idle(u64::MAX));
            assert_eq!((rig.title(), rig.gpu.lock.held), ((5, 7), false));
            detach(rig.this());
        }
    }

    #[test]
    fn a_value_inside_an_exported_range_lands_on_top_of_it() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            let va = rig.guest.as_mut_ptr() as usize;
            assert!(find_gpu_span(rig.this(), va, 8, false).is_some());
            write_eop(rig.this(), va + 4, 7, false);
            // The host buffer has the exports but not the value.
            assert!(find_gpu_span(rig.this(), va, 4, false).is_some());
            assert!(find_gpu_span(rig.this(), va, 8, false).is_none());
            before_cpu_read(va + 4, 4);
            assert_eq!(ptr::read_volatile(&*rig.guest), [5, 5, 5, 5, 7, 0, 0, 0]);
            detach(rig.this());
        }
    }

    #[test]
    fn a_wait_ends_on_the_newest_value_that_its_context_has_queued() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut wide = 0u64;
        unsafe {
            let mut rig = Rig::new(true);
            let ctx = rig.this();
            let word = ptr::addr_of!(*rig.value);
            let half = ptr::addr_of_mut!(wide).cast::<u32>();
            rig.draw(5);
            rig.eop(6);
            rig.eop(7);
            write_eop(ctx, half as usize, 9 << 32 | 3, true);
            let holds = |at: *const u32, value: u32| {
                [4, 7].map(|comparison| wait_on_address(ctx, at, 0, comparison, value, !0)) == [S_OK; 2]
            };
            assert!(holds(word, 7) && holds(half, 3) && holds(half.add(1), 9));
            assert_eq!(wait_on_address(ctx, word, 0, 4, 1, 1), S_OK);
            // A newer value for the upper half only.
            write_eop(ctx, half.add(1) as usize, 8, false);
            assert!(holds(half, 3) && holds(half.add(1), 8));
            // Nobody has waited for the GPU, and nothing has landed.
            assert_eq!((rig.title(), ptr::read_volatile(&wide), &rig.gpu.ops[..]), ((0, 0), 0, &b"CS"[..]));
            before_cpu_read_all();
            assert_eq!((rig.title(), ptr::read_volatile(&wide)), ((5, 7), 8 << 32 | 3));
            detach(ctx);
        }
    }

    #[test]
    fn a_wait_that_no_queued_value_of_its_context_ends_flushes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let elsewhere = 0u32;
        for case in 0..3 {
            unsafe {
                let (mut rig, mut other) = (Rig::new(true), Rig::new(true));
                rig.draw(5);
                rig.eop(7);
                other.draw(1);
                other.eop(9);
                let word = ptr::addr_of!(*rig.value);
                let (ctx, at, comparison, reference, result) = match case {
                    0 => (rig.this(), word, 7, 8, WAIT_TIMEOUT_HR),
                    1 => (rig.this(), ptr::addr_of!(elsewhere), 4, 0, S_OK),
                    _ => (other.this(), word, 7, 7, S_OK),
                };
                assert_eq!(wait_on_address(ctx, at, 0, comparison, reference, !0), result, "case {case}");
                assert_eq!((rig.title(), &rig.gpu.ops[..]), ((5, 7), &b"CSM"[..]), "case {case}");
                detach(rig.this());
                detach(other.this());
            }
        }
    }

    #[test]
    fn a_timestamp_lands_after_the_exports_in_the_order_of_the_values() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut stamps = [0u64; 2];
        unsafe {
            let mut rig = Rig::new(true);
            let ctx = rig.this();
            let first = stamps.as_mut_ptr();
            let second = first.add(1);
            rig.gpu.watched = first.cast::<u32>();
            rig.draw(5);
            write_eop(ctx, first as usize, 1, true);
            assert_eq!(write_timestamp(ctx, first), S_OK);
            rig.draw(6);
            assert_eq!(write_timestamp(ctx, second), S_OK);
            write_eop(ctx, second as usize, 1, true);
            assert_eq!(&rig.gpu.ops[..], b"CSCS");
            assert_eq!((rig.title().0, first.read_volatile(), second.read_volatile()), (0, 0, 0));
            rig.gpu.done = 1;
            assert!(land_idle(u64::MAX));
            assert_eq!((rig.title().0, second.read_volatile()), (5, 0));
            assert!(first.read_volatile() > 1);
            assert_eq!(rig.gpu.seen, [0]); // the timestamp was not there before the bytes
            rig.gpu.done = 2;
            assert!(!land_idle(u64::MAX));
            assert_eq!((rig.title().0, second.read_volatile()), (6, 1));

            // The timestamp of the device is not queued. An older value must not replace it.
            rig.draw(7);
            write_eop(ctx, first as usize, 1, true);
            assert_eq!(device_timestamp(rig.ctx.dev_wrapper, first, ptr::null_mut()), S_OK);
            before_cpu_read_all();
            assert!(first.read_volatile() > 1);
            detach(ctx);
        }
    }

    #[test]
    fn dispatch_waits_only_if_it_can_write_an_exported_buffer() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            let mut other = MockObj { vtbl: mock_vtbl().as_ptr(), id: 0 };
            rig.gpu.view_of = ptr::addr_of_mut!(other).cast();
            rig.draw(5);
            rig.eop(7);
            before_dispatch(rig.this(), rig.ctx.inner);
            assert_eq!(rig.title(), (0, 0));
            let exported = state_arc(rig.this(), false).unwrap().lock().unwrap().ranges[0].buf.as_ptr();
            rig.gpu.view_of = exported;
            before_dispatch(rig.this(), rig.ctx.inner);
            assert_eq!(rig.title(), (5, 7));
            detach(rig.this());
        }
    }

    #[test]
    fn exports_land_before_something_unfollowed_writes_their_buffer() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        type Write = fn(&mut Rig);
        unsafe fn play(rig: &mut Rig, cmd: RecCmd) { replay_recorded_cmds(rig.this(), &[cmd], 0, false); }
        let writes: [Write; 4] = [
            |r| unsafe { play(r, RecCmd::Draw { count: 3, start: 0 }) },
            |r| unsafe { play(r, RecCmd::Dispatch { x: 1, y: 1, z: 1 }) },
            |r| unsafe {
                let uav = RetainedPc(r.ctx.inner);
                play(r, RecCmd::ClearUavUint { uav, vals: [0; 4] })
            },
            // An export draw whose constants aren't known
            |r| unsafe { assert!(r.begin(None).is_empty()) },
        ];
        let mut other = MockObj { vtbl: mock_vtbl().as_ptr(), id: 0 };
        for (i, write) in writes.into_iter().enumerate() {
            unsafe {
                let mut rig = Rig::new(true);
                let exported = rig.follow_view();
                rig.draw(5);
                let epoch = overwritten_epoch(false);
                if i < 3 {
                    rig.gpu.view_of = ptr::addr_of_mut!(other).cast();
                    write(&mut rig);
                    assert_eq!((rig.title().0, overwritten_epoch(false)), (0, epoch), "write {i}");
                }
                rig.gpu.view_of = exported;
                write(&mut rig);
                assert_eq!((rig.title().0, overwritten_epoch(false)), (5, epoch + 1), "write {i}");
                detach(rig.this());
                VIEWS[0].store(0, Ordering::Release);
            }
        }
    }

    #[test]
    fn a_draw_ends_the_results_in_the_views_that_its_shaders_write_unseen() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The only view that is bound
        let slot = 1u64 << BYTE_SLOT;
        for (views, ends) in
            [(0, false), (slot >> 1 | slot << 1, false), (slot, true), (slot >> 9 | slot, true), (slot | slot << 7, true)]
        {
            unsafe {
                let mut rig = Rig::new(true);
                let exported = rig.follow_view();
                rig.gpu.view_of = exported;
                rig.draw(5);
                rig.state().lock().unwrap().shader = false;
                let epoch = overwritten_epoch(false);
                export_skip::shader_replayed(rig.this(), 9, views);
                assert!(rig.begin(None).is_empty());
                let want = if ends { (5, epoch + 1) } else { (0, epoch) };
                assert_eq!((rig.title().0, overwritten_epoch(false)), want, "{views:#x}");
                detach(rig.this());
                VIEWS[0].store(0, Ordering::Release);
            }
        }
    }

    #[test]
    fn a_stream_that_is_not_followed_costs_only_the_results_before_the_draw() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let cases: [(&str, fn(&mut Rig)); 2] = [
            ("longer than the view", |_| {}),
            ("no staging buffer", |r| unsafe {
                r.state().lock().unwrap().byte.len = 16;
                r.ctx.dev_wrapper = ptr::null_mut();
            }),
        ];
        for (name, prepare) in cases {
            unsafe {
                let mut rig = Rig::new(true);
                rig.follow_view();
                rig.draw(5);
                prepare(&mut rig);
                let epoch = overwritten_epoch(false);
                assert!(rig.begin(first_bytes(16)).is_empty());
                assert_eq!((rig.title().0, overwritten_epoch(false)), (5, epoch + 1), "{name}");

                let streams = [8, 16].into_iter().flat_map(|n| first_bytes(n).unwrap()).collect();
                let exports = rig.begin(Some(streams));
                assert_eq!((&exports[..], overwritten_epoch(false)), (&[0][..], epoch + 2), "{name}");
                rig.gpu.out = [6; 8];
                finish(rig.this(), rig.ctx.inner, exports, [0; 4]);
                flush_all(rig.this());
                assert_eq!(rig.title().0, 6, "{name}");
                detach(rig.this());
                VIEWS[0].store(0, Ordering::Release);
            }
        }
    }

    #[test]
    fn flushed_exports_land_before_the_context_goes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            rig.draw(5);
            flushed(rig.this());
            assert_eq!(ptr::read_volatile(&*rig.guest), [0; 8]);
            detach(rig.this());
            assert_eq!(ptr::read_volatile(&*rig.guest), [5; 8]);
        }
    }

    /// A whole draw that exports `byte` everywhere, and what it leaves.
    unsafe fn leaves(rig: &mut Rig, byte: u8) -> Vec<(usize, u64)> {
        rig.gpu.out = [byte; 8];
        finish(rig.this(), rig.ctx.inner, vec![0], [0; 4])
    }

    unsafe fn same(rig: &mut Rig, left: &[(usize, u64)]) -> bool { unchanged(rig.this(), &mut left.to_vec()) }

    #[test]
    fn only_a_complete_copy_of_its_own_shows_what_a_draw_leaves() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            let a = leaves(&mut rig, 5);
            assert!(!same(&mut rig, &a));
            flush_all(rig.this());
            rig.state().lock().unwrap().used_us = 0;
            assert!(same(&mut rig, &a));
            // The helper must know that the render thread is still there.
            assert!(rig.state().lock().unwrap().used_us != 0);
            // One copy for two draws tells nothing about the first, and the data stays.
            let (b, c) = (leaves(&mut rig, 5), leaves(&mut rig, 5));
            flush_all(rig.this());
            assert!(same(&mut rig, &a) && !same(&mut rig, &b) && same(&mut rig, &c));
            // A copy between `begin` and `finish`
            let d = leaves(&mut rig, 5);
            rig.state().lock().unwrap().ranges[0].open = true;
            flush_all(rig.this());
            assert!(!same(&mut rig, &c));
            rig.state().lock().unwrap().ranges[0].open = false;
            assert!(same(&mut rig, &c) && !same(&mut rig, &d));
            // The title was faster in one dword.
            leaves(&mut rig, 6);
            rig.change_dword();
            flush_all(rig.this());
            assert!(rig.state().lock().unwrap().ranges[0].seen.is_empty());
            detach(rig.this());
        }
    }

    #[test]
    fn a_draw_with_an_unfollowed_stream_leaves_nothing_known() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            for (streams, known) in [(vec![8], 1), (vec![8, 16], 0)] {
                let registers = streams.into_iter().flat_map(|n| first_bytes(n).unwrap()).collect();
                let exports = rig.begin(Some(registers));
                assert_eq!(exports, [0]);
                assert_eq!(finish(rig.this(), rig.ctx.inner, exports, [0; 4]).len(), known);
            }
            detach(rig.this());
        }
    }

    #[test]
    fn a_known_result_has_to_be_in_guest_memory_and_in_the_host_view() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            let a = leaves(&mut rig, 5);
            flush_all(rig.this());
            rig.change_dword();
            assert!(!same(&mut rig, &a));
            ptr::write_volatile(rig.guest.as_mut_ptr().cast::<[u8; 4]>(), [5; 4]);
            assert!(same(&mut rig, &a));
            // After a rebind the same data goes up again.
            rig.state().lock().unwrap().ranges[0].host = None;
            assert!(!same(&mut rig, &a));
            assert_eq!(rig.begin(first_bytes(8)), [0]);
            rig.state().lock().unwrap().ranges[0].open = false;
            assert!(same(&mut rig, &a));

            let buf = rig.follow_view();
            let writes = other_writes();
            overwritten(buf);
            assert!(!same(&mut rig, &a) && other_writes() > writes);
            // The buffer of the notes has no ranges, but its writes count too.
            VIEWS[2].store(0x1230, Ordering::Release);
            let writes = other_writes();
            overwritten(0x1230 as *mut c_void);
            assert!(other_writes() > writes);
            VIEWS[2].store(0, Ordering::Release);

            // Other data goes up.
            rig.change_dword();
            assert_eq!(rig.begin(first_bytes(8)), [0]);
            assert!(rig.state().lock().unwrap().ranges[0].seen.is_empty());
            detach(rig.this());
            VIEWS[0].store(0, Ordering::Release);
        }
    }

    #[test]
    fn what_is_on_its_way_into_a_range_makes_a_repeat_run() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut elsewhere = Box::new([0u8; 8]);
        unsafe {
            let mut rig = Rig::new(true);
            let a = leaves(&mut rig, 5);
            flush_all(rig.this());
            let mut r = mock_range([elsewhere.as_mut_ptr() as usize, 0], 8, 1, Some(overwritten_epoch(false)));
            (r.lo, r.idle) = (64, vec![RetainedPc(mock_staging())]);
            rig.state().lock().unwrap().ranges.push(r);
            finish(rig.this(), rig.ctx.inner, vec![1], [0; 4]);
            assert!(same(&mut rig, &a));
            // A value of the title waits for the other range.
            let va = rig.guest.as_mut_ptr() as usize;
            write_eop(rig.this(), va + 4, 0x0505_0505, false);
            assert!(!same(&mut rig, &a));
            flush_all(rig.this());
            assert!(same(&mut rig, &a));
            // The result of a draw into a part of the range
            rig.state().lock().unwrap().ranges[1].lo = 4;
            finish(rig.this(), rig.ctx.inner, vec![1], [0; 4]);
            assert!(!same(&mut rig, &a));
            detach(rig.this());
        }
    }

    #[test]
    fn draws_that_share_a_range_get_copies_of_their_own() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            for copy in [false, true] {
                let mut a = leaves(&mut rig, 5);
                let mut old = [(0, u64::MAX)];
                assert!(!observe(rig.this(), &mut old, &a, copy));
                assert_eq!(rig.copies(), usize::from(copy));
                let b = leaves(&mut rig, 5);
                rig.eop(7);
                rig.gpu.done = 99;
                flushed(rig.this());
                assert_eq!((same(&mut rig, &a), same(&mut rig, &b)), (copy, true));
                if copy {
                    // It ran again for some other reason. The first proof is as good as a new one.
                    let again = leaves(&mut rig, 5);
                    assert!(observe(rig.this(), &mut a, &again, true) && rig.copies() == 0);
                }
            }
            detach(rig.this());
        }
    }

    #[test]
    fn follows_only_views_with_the_buffers_of_the_exports() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            let buf = rig.state().lock().unwrap().byte.buf.as_ptr();
            let b = buf as usize;
            assert!(!views_followed(rig.this(), &[b, 0, 0]));
            rig.follow_view();
            assert!(views_followed(rig.this(), &[b, 0, 0]));
            for bufs in [[0; 3], [b, b, 0], [b, 0, b]] { assert!(!views_followed(rig.this(), &bufs), "{bufs:x?}"); }
            // An export could reset the note.
            rig.state().lock().unwrap().note = RetainedPc(buf);
            VIEWS[2].store(b, Ordering::Release);
            assert!(!views_followed(rig.this(), &[b, 0, b]));
            detach(rig.this());
            for v in &VIEWS { v.store(0, Ordering::Release); }
        }
    }

    #[test]
    fn joined_flushes_skip_within_window_and_submit_after_window_export_or_signal() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            ctx_flush(rig.this());
            ctx_flush(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"F");
            assert!(rig.state().lock().unwrap().left_out);

            rig.state().lock().unwrap().flushed_us = now_us().saturating_sub(FLUSH_JOIN_US + 1);
            ctx_flush(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"FF");
            assert!(!rig.state().lock().unwrap().left_out);

            rig.gpu.ops.clear();
            rig.draw(5);
            ctx_flush(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"CSF");

            rig.gpu.ops.clear();
            rig.state().lock().unwrap().signal();
            ctx_flush(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"SF");
            detach(rig.this());
        }
    }

    #[test]
    fn nonblocking_polls_and_detach_submit_left_out_flush() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            let staging = mock_staging();
            let mut mapped = D3D11MappedSubresourceRaw { p_data: ptr::null_mut(), row_pitch: 0, depth_pitch: 0 };
            let mptr = ptr::addr_of_mut!(mapped).cast();

            let leave_out = |r: &mut Rig| unsafe {
                r.state().lock().unwrap().submitted = true;
                r.state().lock().unwrap().flushed_us = now_us();
                r.gpu.ops.clear();
                ctx_flush(r.this());
                assert!(r.gpu.ops.is_empty() && r.state().lock().unwrap().left_out);
            };

            leave_out(&mut rig);
            assert_eq!(ctx_map(rig.this(), staging, 0, 1, D3D11_MAP_FLAG_DO_NOT_WAIT, mptr), S_OK);
            assert_eq!(&rig.gpu.ops[..], b"FM");
            assert!(!rig.state().lock().unwrap().left_out);
            rig.gpu.ops.clear();
            assert_eq!(ctx_map(rig.this(), staging, 0, 1, D3D11_MAP_FLAG_DO_NOT_WAIT, mptr), S_OK);
            assert_eq!(&rig.gpu.ops[..], b"M");

            leave_out(&mut rig);
            assert_eq!(ctx_map(rig.this(), staging, 0, 1, 0, mptr), S_OK);
            assert_eq!(&rig.gpu.ops[..], b"M");

            leave_out(&mut rig);
            assert_eq!(ctx_get_data(rig.this(), ptr::null_mut(), ptr::null_mut(), 0, 1), S_OK);
            assert_eq!(&rig.gpu.ops[..], b"FG");
            assert!(!rig.state().lock().unwrap().left_out);

            leave_out(&mut rig);
            assert_eq!(ctx_get_data(rig.this(), ptr::null_mut(), ptr::null_mut(), 0, 0), S_OK);
            assert_eq!(&rig.gpu.ops[..], b"G");

            leave_out(&mut rig);
            detach(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"F");
        }
    }

    #[test]
    fn unprotected_stateless_and_land_idle_flush_join_rules() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut rig = Rig::new(true);
            set_multithread_protected(false);
            ctx_flush(rig.this());
            ctx_flush(rig.this());
            submit(rig.this(), false);
            set_multithread_protected(true);
            assert_eq!(&rig.gpu.ops[..], b"FF");

            let mut gpu = Box::new(MockGpu {
                vtbl: gpu_vtbl().as_ptr(), out: [0; 8], ops: Vec::new(), fenced: true, busy: false, done: 0,
                view_of: ptr::null_mut(),
                lock: MockLock { vtbl: lock_vtbl().as_ptr(), held: false, state: ptr::null(), state_was_free: false },
                watched: ptr::null_mut(), seen: Vec::new(),
            });
            let mut stateless = Box::new(D3D11ContextXV2Obj::test_context());
            stateless.abi_v2 = 1;
            stateless.inner = ptr::addr_of_mut!(*gpu).cast();
            let sp = ptr::addr_of_mut!(*stateless).cast();
            ctx_flush(sp);
            ctx_flush(sp);
            submit(sp, false);
            assert_eq!(&gpu.ops[..], b"FF");

            rig.gpu.ops.clear();
            ctx_flush(rig.this());
            ctx_flush(rig.this());
            assert!(rig.state().lock().unwrap().left_out);
            rig.draw(5);
            rig.eop(7);
            rig.gpu.ops.clear();
            assert!(land_idle(u64::MAX));
            assert_eq!(&rig.gpu.ops[..], b"F");
            assert!(!rig.state().lock().unwrap().left_out);
            assert!(rig.state().lock().unwrap().flushed_us > 0);
            submit(rig.this(), false);
            ctx_flush(rig.this());
            assert_eq!(&rig.gpu.ops[..], b"F");
            assert!(rig.state().lock().unwrap().left_out);
            detach(rig.this());
        }
    }

    #[test]
    fn dirty_spans_skip_gap_within_one_context_and_hit_each_alias() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let arc = Arc::new(Mutex::new(Inner::new(0xC000, ptr::null_mut())));
        let view_va = 0x2000_0000usize;
        let own_va = 0x3000_0000usize;
        let alias1 = 0x4000_0000usize;
        let alias2 = 0x5000_0000usize;
        let mut r_view = mock_range([view_va, 0], 0x100, 0, Some(overwritten_epoch(false)));
        r_view.dirty = true;
        let mut r_own = mock_range([own_va, 0], 0x200, 1, Some(0));
        r_own.own = Some(Own::test(vec![alias1, alias2]));
        r_own.dirty = true;
        assert!(r_own.overlaps_va(alias1 + 0x10, 4));
        assert!(r_own.overlaps_va(alias2 + 0x1f0, 0x20));
        assert!(!r_own.overlaps_va(own_va + 0x200, 0x100));
        let meta = {
            let mut g = arc.lock().unwrap();
            g.ranges.push(r_view);
            g.ranges.push(r_own);
            g.dirty = 2;
            entry_meta(&mut g)
        };
        sync_dirty_entry(&arc, meta);
        assert!(overlaps_dirty(view_va, 0x10));
        assert!(overlaps_dirty(own_va + 0x100, 0x10));
        assert!(overlaps_dirty(alias1, 0x10));
        assert!(overlaps_dirty(alias2 + 0x1f0, 0x10));
        assert!(!overlaps_dirty(view_va + 0x100, 0x1000));
        assert!(!overlaps_dirty(own_va + 0x200, 0x1000));
        assert!(!overlaps_dirty(alias1 + 0x200, 0x1000));
        assert!(!overlaps_dirty(view_va - 0x100, 0x100));
        assert!(!overlaps_dirty(alias2 + 0x200, 0x100));
        unregister_arc(&arc);
        assert!(!overlaps_dirty(view_va, 0x10));
        assert!(!overlaps_dirty(alias1, 0x10));
        assert!(!overlaps_dirty(alias2, 0x10));
    }

    #[test]
    fn own_range_epoch_clashes_and_views_only_flush() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut guest_view = [0u8; 4];
        let mut guest_own = [0u8; 4];
        let view_va = guest_view.as_mut_ptr() as usize;
        let own_va = guest_own.as_mut_ptr() as usize;
        let own_alias = 0x5100_0000usize;
        let mut mock = mock_ctx(&[0x11, 0x22, 0x33, 0x44], &[0x55, 0x66, 0x77, 0x88]);
        unsafe {
            set_multithread_protected(true);
            let mut ctx = make_ctx(&mut mock);
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            let arc = state_arc(this, true).unwrap();
            let view_epoch = overwritten_epoch(false);
            let mut r_view = mock_range([view_va, 0], 4, 0, Some(view_epoch));
            r_view.dirty = true;
            let mut r_own = mock_range([own_va, 0], 4, 1, Some(0));
            r_own.own = Some(Own::test(vec![own_alias]));
            r_own.dirty = true;
            assert_eq!(r_view.epoch(), view_epoch);
            assert_eq!(r_own.epoch(), 0);
            assert!(r_view.clashes(0, 4, &[0x9000_0000, 0]));
            assert!(!r_view.clashes(4, 4, &[view_va, 0]));
            assert!(!r_own.clashes(0, 4, &[view_va, 0]));
            assert!(r_own.clashes(64, 4, &[own_va, 0]));
            assert!(r_own.clashes(64, 4, &[0, own_alias]));
            let gen_alias_before = generation(own_alias, 4);
            {
                let mut g = arc.lock().unwrap();
                g.ranges.push(r_view);
                g.ranges.push(r_own);
                g.dirty = 2;
                g.dirty_draws = 5;
                flush_dirty_inner(&mut g, None, None, false, true);
                assert_eq!(g.dirty, 1);
                assert_eq!(g.dirty_draws, 0);
                assert!(g.ranges[1].dirty);
                assert!(g.ranges[1].copies.is_empty());
            }
            assert_eq!(guest_view, [0x11, 0x22, 0x33, 0x44]);
            assert_eq!(guest_own, [0; 4]);
            assert!(!mock.ops.iter().any(|&(_, id)| id == 1));
            {
                let mut g = arc.lock().unwrap();
                flush_dirty_inner(&mut g, None, None, false, false);
                assert_eq!(g.dirty, 0);
            }
            assert_eq!(guest_own, [0x55, 0x66, 0x77, 0x88]);
            assert_ne!(generation(own_alias, 4), gen_alias_before);
            detach(this);
        }
    }

    thread_local! { static OWN_TEST_PLAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

    pub(super) fn own_test_aliases(va: usize, len: usize) -> Option<Vec<((usize, usize), Vec<usize>)>> {
        if !OWN_TEST_PLAIN.with(|c| c.get()) { return None; }
        let end = va.checked_add(len)?;
        Some((va & !0xfff..end.next_multiple_of(0x1000)).step_by(0x1000).map(|p| ((920, p), vec![p])).collect())
    }

    struct PlainOwnAliases(bool);
    impl PlainOwnAliases {
        fn on() -> Self { let prev = OWN_TEST_PLAIN.with(|c| c.replace(true)); Self(prev) }
    }
    impl Drop for PlainOwnAliases {
        fn drop(&mut self) { OWN_TEST_PLAIN.with(|c| c.set(self.0)); }
    }

    #[repr(C)]
    struct OwnObj { vtbl: *const usize, refs: AtomicU32, resource: *mut c_void, bytes: Vec<u8> }
    #[repr(C)]
    struct OwnFence { vtbl: *const usize, done: u64 }
    #[repr(C)]
    struct OwnDev { vtbl: *const usize, stg_fail: bool, fence: *mut OwnFence, created: Vec<*mut OwnObj> }
    #[repr(C)]
    struct OwnCtx {
        vtbl: *const usize, gpu: Vec<u8>, view_bytes: [u8; 4], ops: Vec<u8>, uploads: usize, busy: bool,
        watched: *const u32, seen_val: Vec<u32>, lock: MockLock, cs_uavs: [*mut c_void; 8],
    }

    const OWN_LEN: usize = 1 << 20;

    fn own_obj_vtbl() -> &'static [usize; 12] {
        unsafe extern "system" fn add(p: *mut c_void) -> u32 { (*(p as *mut OwnObj)).refs.fetch_add(1, Ordering::Relaxed) + 1 }
        unsafe extern "system" fn rel(p: *mut c_void) -> u32 { (*(p as *mut OwnObj)).refs.fetch_sub(1, Ordering::Relaxed) - 1 }
        unsafe extern "system" fn get_res(p: *mut c_void, out: *mut *mut c_void) {
            let r = (*(p as *mut OwnObj)).resource;
            if !r.is_null() { add(r); }
            *out = r;
        }
        static V: OnceLock<[usize; 12]> = OnceLock::new();
        V.get_or_init(|| { let mut v = [0; 12]; v[1] = add as usize; v[2] = rel as usize; v[7] = get_res as usize; v })
    }

    fn own_fence_vtbl() -> &'static [usize; 10] {
        unsafe extern "system" fn one(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn done(p: *mut c_void) -> u64 { (*(p as *mut OwnFence)).done }
        static V: OnceLock<[usize; 10]> = OnceLock::new();
        V.get_or_init(|| { let mut v = [0; 10]; v[1] = one as usize; v[2] = one as usize; v[8] = done as usize; v })
    }

    fn own_dev_vtbl() -> &'static [usize; 72] {
        unsafe extern "system" fn qi(p: *mut c_void, iid: *const c_void, out: *mut *mut c_void) -> HRESULT {
            if *iid.cast::<windows_core::GUID>() == ID3D11Device5::IID { *out = p; return S_OK; }
            E_NOINTERFACE
        }
        unsafe extern "system" fn one(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn mk_buf(p: *mut c_void, d: *const D3D11_BUFFER_DESC, _: *const c_void, out: *mut *mut c_void) -> HRESULT {
            let dev = &mut *(p as *mut OwnDev);
            if (*d).Usage == D3D11_USAGE_STAGING && dev.stg_fail { dev.stg_fail = false; return 0x8007_000Eu32 as i32; }
            let o = Box::into_raw(Box::new(OwnObj {
                vtbl: own_obj_vtbl().as_ptr(), refs: AtomicU32::new(1),
                resource: ptr::null_mut(), bytes: vec![0; (*d).ByteWidth as usize],
            }));
            dev.created.push(o); *out = o.cast(); S_OK
        }
        unsafe extern "system" fn mk_uav(p: *mut c_void, res: *mut c_void, _: *const c_void, out: *mut *mut c_void) -> HRESULT {
            let dev = &mut *(p as *mut OwnDev);
            let o = Box::into_raw(Box::new(OwnObj { vtbl: own_obj_vtbl().as_ptr(), refs: AtomicU32::new(1), resource: res, bytes: Vec::new() }));
            dev.created.push(o); *out = o.cast(); S_OK
        }
        unsafe extern "system" fn mk_fence(p: *mut c_void, _: u64, _: i32, _: *const c_void, out: *mut *mut c_void) -> HRESULT {
            *out = (*(p as *mut OwnDev)).fence.cast(); S_OK
        }
        static V: OnceLock<[usize; 72]> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = [0; 72];
            v[0] = qi as usize; v[1] = one as usize; v[2] = one as usize;
            v[3] = mk_buf as usize; v[8] = mk_uav as usize; v[68] = mk_fence as usize; v
        })
    }

    fn own_ctx_vtbl() -> &'static [usize; 160] {
        unsafe extern "system" fn qi(p: *mut c_void, iid: *const c_void, out: *mut *mut c_void) -> HRESULT {
            let g = *iid.cast::<windows_core::GUID>();
            if g == ID3D11Multithread::IID { *out = ptr::addr_of_mut!((*(p as *mut OwnCtx)).lock).cast(); return S_OK; }
            if g == ID3D11DeviceContext4::IID { *out = p; return S_OK; }
            E_NOINTERFACE
        }
        unsafe extern "system" fn one(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn map(p: *mut c_void, stg: *mut c_void, _: u32, _: u32, flags: u32, out: *mut D3D11MappedSubresourceRaw) -> HRESULT {
            let c = &mut *(p as *mut OwnCtx);
            if c.busy && flags & D3D11_MAP_FLAG_DO_NOT_WAIT != 0 { c.ops.push(b'B'); return DXGI_ERROR_WAS_STILL_DRAWING; }
            c.ops.push(b'M');
            (*out).p_data = (*(stg as *mut OwnObj)).bytes.as_mut_ptr();
            S_OK
        }
        unsafe extern "system" fn unmap(p: *mut c_void, _: *mut c_void, _: u32) {
            let c = &mut *(p as *mut OwnCtx);
            if !c.watched.is_null() { c.seen_val.push(ptr::read_volatile(c.watched)); }
        }
        unsafe extern "system" fn copy(p: *mut c_void, stg: *mut c_void, _: u32, _: u32, _: u32, _: u32, _: *mut c_void, _: u32, _: *const D3D11BoxRaw) {
            let c = &mut *(p as *mut OwnCtx);
            let dst = &mut (*(stg as *mut OwnObj)).bytes;
            if dst.len() == 4 { dst.copy_from_slice(&c.view_bytes); }
            else { let n = dst.len().min(c.gpu.len()); dst[..n].copy_from_slice(&c.gpu[..n]); }
            c.ops.push(b'C');
        }
        unsafe extern "system" fn update(p: *mut c_void, _: *mut c_void, _: u32, area: *const D3D11BoxRaw, src: *const c_void, _: u32, _: u32) {
            let c = &mut *(p as *mut OwnCtx);
            let (lo, hi) = if area.is_null() { (0, c.gpu.len()) } else { ((*area).left as usize, (*area).right as usize) };
            let n = (hi - lo).min(c.gpu.len().saturating_sub(lo));
            ptr::copy_nonoverlapping(src.cast::<u8>(), c.gpu.as_mut_ptr().add(lo), n);
            c.uploads += 1; c.ops.push(b'W');
        }
        unsafe extern "system" fn set_uavs(p: *mut c_void, start: u32, n: u32, views: *const *mut c_void, _: *const u32) {
            let c = &mut *(p as *mut OwnCtx);
            for i in 0..n as usize { if start as usize + i < 8 { c.cs_uavs[start as usize + i] = *views.add(i); } }
        }
        unsafe extern "system" fn get_uavs(p: *mut c_void, start: u32, n: u32, out: *mut *mut c_void) {
            let c = &*(p as *mut OwnCtx);
            for i in 0..n as usize {
                let v = if start as usize + i < 8 { c.cs_uavs[start as usize + i] } else { ptr::null_mut() };
                if !v.is_null() { let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(v, 1)); f(v); }
                *out.add(i) = v;
            }
        }
        unsafe extern "system" fn no_predicate(_: *mut c_void, out: *mut *mut c_void, _: *mut i32) { *out = ptr::null_mut(); }
        unsafe extern "system" fn flush(p: *mut c_void) { (*(p as *mut OwnCtx)).ops.push(b'F'); }
        unsafe extern "system" fn signal(p: *mut c_void, _: *mut c_void, _: u64) -> HRESULT { (*(p as *mut OwnCtx)).ops.push(b'S'); S_OK }
        static V: OnceLock<[usize; 160]> = OnceLock::new();
        V.get_or_init(|| {
            let mut v = [0; 160];
            v[0] = qi as usize; v[1] = one as usize; v[2] = one as usize;
            v[14] = map as usize; v[15] = unmap as usize; v[46] = copy as usize; v[48] = update as usize;
            v[68] = set_uavs as usize; v[86] = no_predicate as usize; v[106] = get_uavs as usize; v[111] = flush as usize; v[147] = signal as usize; v
        })
    }

    struct OwnRig {
        fence: Box<OwnFence>, dev: Box<OwnDev>, ctx_m: Box<OwnCtx>,
        dw: Box<D3D11DeviceXObj>, ctx: Box<D3D11ContextXV2Obj>, va: usize, val: Box<u32>,
    }

    impl OwnRig {
        unsafe fn new(stg_fail: bool) -> Self {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
            set_multithread_protected(true);
            let va = VirtualAlloc(ptr::null(), OWN_LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(va, 0);
            let mut fence = Box::new(OwnFence { vtbl: own_fence_vtbl().as_ptr(), done: 0 });
            let mut dev = Box::new(OwnDev { vtbl: own_dev_vtbl().as_ptr(), stg_fail, fence: &mut *fence, created: Vec::new() });
            let val = Box::new(0u32);
            let mut ctx_m = Box::new(OwnCtx {
                vtbl: own_ctx_vtbl().as_ptr(), gpu: vec![0; OWN_LEN], view_bytes: [0; 4], ops: Vec::new(), uploads: 0, busy: false,
                watched: &*val, seen_val: Vec::new(),
                lock: MockLock { vtbl: lock_vtbl().as_ptr(), held: false, state: ptr::null(), state_was_free: false },
                cs_uavs: [ptr::null_mut(); 8],
            });
            let mut dw = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(), refs: AtomicU32::new(1), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                inner: (&mut *dev as *mut OwnDev).cast(), ctx_wrapper: ptr::null_mut(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1; ctx.dev_wrapper = (&mut *dw as *mut D3D11DeviceXObj).cast();
            ctx.inner = (&mut *ctx_m as *mut OwnCtx).cast();
            Self { fence, dev, ctx_m, dw, ctx, va, val }
        }
        fn this(&mut self) -> *mut c_void { (&mut *self.ctx as *mut D3D11ContextXV2Obj).cast() }
        unsafe fn word(&self, off: usize) -> u32 { ((self.va + off) as *const u32).read_volatile() }
        unsafe fn set_word(&self, off: usize, v: u32) { ((self.va + off) as *mut u32).write_volatile(v); }
        unsafe fn bind(&mut self) -> bool { bind_ce_inline_uav(self.this(), self.ctx.inner, 0, self.va, 4, (OWN_LEN / 4) as u32) }
        unsafe fn dispatch(&mut self, writes: &[(usize, u32)]) {
            let (t, inner) = (self.this(), self.ctx.inner);
            ctx_prepare_ce_uavs_for_dispatch(t, inner);
            for &(off, v) in writes { self.ctx_m.gpu[off..off + 4].copy_from_slice(&v.to_le_bytes()); }
            ctx_readback_ce_uavs(t, inner);
        }
        unsafe fn release_slots(&mut self) {
            for u in &mut self.ctx.ce_inline_uavs {
                for p in [&mut u.pc_uav, &mut u.staging_buf, &mut u.gpu_buf] {
                    if !p.is_null() { let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(*p, 2)); f(*p); *p = ptr::null_mut(); }
                }
                *u = CeInlineUav::EMPTY;
            }
        }
    }

    impl Drop for OwnRig {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
            unsafe {
                detach(self.this());
                self.release_slots();
                for o in self.dev.created.drain(..) { drop(Box::from_raw(o)); }
                VirtualFree(self.va as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }

    #[test]
    fn own_eop_lands_bytes_before_value() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind() && r.ctx.ce_inline_uavs[0].own && r.ctx.ce_inline_uavs[0].staging_buf.is_null());
            r.dispatch(&[(0, 0x1234_5678)]);
            r.ctx_m.ops.clear(); r.ctx_m.busy = true;
            write_eop(r.this(), ptr::addr_of_mut!(*r.val) as usize, 9, false);
            assert_eq!(&r.ctx_m.ops[..], b"CS");
            assert_eq!((r.word(0), *r.val), (0, 0));
            r.fence.done = 1; r.ctx_m.busy = false;
            assert!(!land_idle(u64::MAX));
            assert_eq!(r.ctx_m.seen_val, [0]);
            assert_eq!((r.word(0), *r.val), (0x1234_5678, 9));
        }
    }

    #[test]
    fn own_poll_and_present_of_another_thread_do_not_wait_during_a_dispatch() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.dispatch(&[(0, 7)]);
            note_fence(r.this(), 10);
            let arc = state_arc(r.this(), false).unwrap();
            let me = cur_tid();
            // The next dispatch is on its way in another thread.
            {
                let mut g = arc.lock().unwrap();
                g.drawing = Some([overwritten_epoch(false), overwritten_epoch(true)]);
                g.owner_tid = me.wrapping_add(1);
                g.ranges[0].open = true;
            }
            r.ctx_m.ops.clear(); r.ctx_m.busy = true;
            assert_eq!(flush_for_fence(10), 1);
            flushed(r.this());
            assert!(!r.ctx_m.ops.contains(&b'M'));
            assert!(arc.lock().unwrap().drawing.is_some());
            {
                let mut g = arc.lock().unwrap();
                g.drawing = None; g.owner_tid = me; g.ranges[0].open = false;
            }
            r.fence.done = u64::MAX; r.ctx_m.busy = false;
            assert_eq!(flush_for_fence(10), 0);
            assert_eq!(r.word(0), 7);
        }
    }

    #[test]
    fn own_output_lands_before_its_memory_becomes_read_only() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.dispatch(&[(0, 7), (OWN_LEN - 4, 8)]);
            assert_eq!(r.word(0), 0);
            let mut old = 0;
            let protect = crate::hle::kernelx::VirtualProtect;
            assert_ne!(protect(r.va as *const c_void, OWN_LEN, 0x02, &mut old), 0);
            assert_eq!((r.word(0), r.word(OWN_LEN - 4)), (7, 8));
            assert_ne!(protect(r.va as *const c_void, OWN_LEN, 0x04, &mut old), 0);
        }
    }

    #[test]
    fn values_that_wait_for_an_output_do_not_mark_the_memory_between_them() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let arc = Arc::new(Mutex::new(Inner::new(0xC100, ptr::null_mut())));
        let (own_va, first, second) = (0x3000_0000usize, 0x2000_0000usize, 0x5000_0000usize);
        let meta = {
            let mut g = arc.lock().unwrap();
            let mut own = mock_range([own_va, 0], 0x200, 1, Some(0));
            own.own = Some(Own::test(Vec::new()));
            own.dirty = true;
            g.ranges.push(own);
            g.dirty = 1;
            for dst in [second, first] { g.queued.push_back(QueuedValue { dst, val: 1, is64: false, before: 1 }); }
            entry_meta(&mut g)
        };
        sync_dirty_entry(&arc, meta);
        for va in [first, second, own_va] { assert!(overlaps_dirty(va, 4)); }
        for va in [first + 0x10_0000, own_va + 0x200, second - 0x10_0000] { assert!(!overlaps_dirty(va, 0x100)); }
        unregister_arc(&arc);
    }

    #[test]
    fn own_two_dispatches_one_upload_and_cpu_change_in_between() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.dispatch(&[(0, 1)]); r.dispatch(&[(4, 2)]);
            assert_eq!(r.ctx_m.uploads, 1);
            r.set_word(8, 3);
            r.dispatch(&[(12, 4)]);
            assert_eq!(r.ctx_m.uploads, 2);
            assert_eq!((r.word(0), r.word(4), r.word(8)), (1, 2, 3));
            flush_all(r.this());
            assert_eq!(r.word(12), 4);
        }
    }

    #[test]
    fn own_bind_to_dispatch_orders_export_eop_and_cpu_write() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.ctx_m.view_bytes = [0xAA, 0, 0, 0];
            let arc = state_arc(r.this(), false).unwrap();
            let mut rv = mock_range([r.va + 16, 0], 4, 0, Some(overwritten_epoch(false)));
            rv.idle = vec![new_staging(&r.ctx, 4).unwrap()];
            rv.dirty = true;
            rv.range_gen = WRITE_GEN.fetch_add(1, Ordering::Relaxed);
            rv.first_gen = rv.range_gen;
            let meta = { let mut g = arc.lock().unwrap(); g.ranges.push(rv); g.dirty = 1; entry_meta(&mut g) };
            sync_dirty_entry(&arc, meta);
            r.ctx_m.busy = true;
            write_eop(r.this(), r.va + 20, 0xBB, false);
            assert_eq!((r.word(16), r.word(20)), (0, 0));
            r.ctx_m.busy = false;
            r.set_word(24, 0xCC);
            r.dispatch(&[(28, 0xDD)]);
            assert_eq!((r.word(16), r.word(20), r.word(24)), (0xAA, 0xBB, 0xCC));
            flush_all(r.this());
            assert_eq!((r.word(16), r.word(20), r.word(24), r.word(28)), (0xAA, 0xBB, 0xCC, 0xDD));
        }
    }

    #[test]
    fn own_cpu_write_after_dispatch_survives_landing() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.dispatch(&[(0, 10), (4, 20)]);
            r.set_word(0, 99);
            flush_all(r.this());
            assert_eq!((r.word(0), r.word(4)), (99, 20));
            assert!(find_gpu_span(r.this(), r.va, 8, true).is_none());
        }
    }

    #[test]
    fn own_detach_lands_dirty_range_without_copy_and_drops_refs() {
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        let base_own = OWN_COUNT.load(Ordering::Acquire);
        unsafe {
            let mut r = OwnRig::new(false);
            assert!(r.bind());
            r.dispatch(&[(0, 0xCAFE)]);
            let arc = state_arc(r.this(), false).unwrap();
            assert!(arc.lock().unwrap().ranges.iter().any(|x| x.own.is_some() && x.dirty && x.copies.is_empty()));
            detach(r.this());
            r.release_slots();
            assert_eq!(r.word(0), 0xCAFE);
            assert_eq!(OWN_COUNT.load(Ordering::Acquire), base_own);
            for &o in &r.dev.created { assert_eq!((*o).refs.load(Ordering::Relaxed), 0); }
        }
    }

    #[test]
    fn own_fallback_when_no_aliases_or_no_staging() {
        let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let mut r0 = OwnRig::new(false);
            assert!(r0.bind() && !r0.ctx.ce_inline_uavs[0].own && !r0.ctx.ce_inline_uavs[0].staging_buf.is_null());
            let _a = PlainOwnAliases::on();
            let mut r1 = OwnRig::new(true);
            assert!(r1.bind() && !r1.ctx.ce_inline_uavs[0].own && !r1.ctx.ce_inline_uavs[0].staging_buf.is_null());
            r1.dispatch(&[(0, 0x777)]);
            assert_eq!(r1.word(0), 0x777);
        }
    }

    #[test]
    fn own_warp_dispatch_1280x720_dxgi88_before_after_land_and_cpu_write() {
        use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0};
        use windows::Win32::Graphics::Direct3D11::{
            D3D11CreateDevice, D3D11_BIND_CONSTANT_BUFFER, D3D11_CREATE_DEVICE_FLAG, D3D11_SDK_VERSION,
            D3D11_USAGE_DEFAULT,
        };
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let (_g, _a) = (TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()), PlainOwnAliases::on());
        let src = "cbuffer C : register(b0) { uint4 p; }\nRWStructuredBuffer<uint> o : register(u0);\n\
            [numthreads(64,1,1)] void main(uint3 id : SV_DispatchThreadID) { if (id.x < p.y) o[id.x] = id.x * 2654435761u + p.x; }";
        let (mut dev, mut imm) = (None, None);
        let cs_bytes = crate::hle::d3d12x::builtin_shaders::compile_fxc_dynamic(src, "cs_5_0");
        unsafe {
            let ok = D3D11CreateDevice(
                None, D3D_DRIVER_TYPE_WARP, Default::default(), D3D11_CREATE_DEVICE_FLAG(0),
                Some(&[D3D_FEATURE_LEVEL_11_0]), D3D11_SDK_VERSION, Some(&mut dev), None, Some(&mut imm),
            ).is_ok() && cs_bytes.is_some();
            if !ok { skip_test("no D3D11 WARP device or no FXC"); return; }
            let (dev, imm): (ID3D11Device, ID3D11DeviceContext) = (dev.unwrap(), imm.unwrap());
            let _ = imm.cast::<ID3D11Multithread>().unwrap().SetMultithreadProtected(true);
            set_multithread_protected(true);
            let mut cs = None;
            dev.CreateComputeShader(&cs_bytes.unwrap(), None, Some(&mut cs)).unwrap();
            let cb_desc = D3D11_BUFFER_DESC { ByteWidth: 16, Usage: D3D11_USAGE_DEFAULT, BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32, ..Default::default() };
            let mut cb = None;
            dev.CreateBuffer(&cb_desc, None, Some(&mut cb)).unwrap();
            let (cs, cb) = (cs.unwrap(), cb.unwrap());
            let (w, h, len) = (1280u32, 720u32, 1280usize * 736 * 4);
            let va = VirtualAlloc(ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(va, 0);
            let mut dw = Box::new(D3D11DeviceXObj {
                vtbl: ptr::null(), refs: AtomicU32::new(1), abi_v2: 1, magic: DEVICE_WRAPPER_MAGIC,
                inner: dev.as_raw(), ctx_wrapper: ptr::null_mut(),
            });
            let mut ctx = Box::new(D3D11ContextXV2Obj::test_context());
            ctx.abi_v2 = 1; ctx.dev_wrapper = (&mut *dw as *mut D3D11DeviceXObj).cast(); ctx.inner = imm.as_raw();
            let this: *mut c_void = (&mut *ctx as *mut D3D11ContextXV2Obj).cast();
            assert!(bind_ce_inline_uav(this, imm.as_raw(), 0, va, 4, (len / 4) as u32) && ctx.ce_inline_uavs[0].own);
            let params: [u32; 4] = [0x1357_9BDF, (len / 4) as u32, 0, 0];
            imm.UpdateSubresource(&cb, 0, None, params.as_ptr().cast(), 0, 0);
            imm.CSSetShader(&cs, None);
            imm.CSSetConstantBuffers(0, Some(&[Some(cb.clone())]));
            ctx_prepare_ce_uavs_for_dispatch(this, imm.as_raw());
            imm.Dispatch((len as u32 / 4).div_ceil(64), 1, 1);
            ctx_readback_ce_uavs(this, imm.as_raw());
            let mut raw = vec![0u8; len];
            for i in 0..len / 4 { raw[i * 4..i * 4 + 4].copy_from_slice(&((i as u32).wrapping_mul(2654435761).wrapping_add(params[0])).to_le_bytes()); }
            let want = detile_legacy_2d_mip0(&raw, w as usize, h as usize, 1280, 2);
            let words = [
                (va >> 8) as u32, ((va >> 40) & 0xff) as u32 | (10 << 20), (w - 1) | ((h - 1) << 14),
                (6 | (5 << 3) | (4 << 6) | (1 << 9)) | (8 << 20) | (9 << 28), (w - 1) << 13, 0, 0, 4 << 17,
            ];
            let read_px = |srv: *mut c_void| -> Vec<u8> {
                let tex: ID3D11Texture2D = ID3D11ShaderResourceView::from_raw_borrowed(&srv).unwrap().GetResource().unwrap().cast().unwrap();
                let mut d = D3D11_TEXTURE2D_DESC::default(); tex.GetDesc(&mut d);
                d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = 0x20000;
                let mut stg = None; dev.CreateTexture2D(&d, None, Some(&mut stg)).unwrap();
                let stg = stg.unwrap(); imm.CopyResource(&stg, &tex);
                let mut m = D3D11_MAPPED_SUBRESOURCE::default(); imm.Map(&stg, 0, D3D11_MAP_READ, 0, Some(&mut m)).unwrap();
                let mut out = vec![0u8; w as usize * h as usize * 4];
                for y in 0..h as usize { ptr::copy_nonoverlapping((m.pData as *const u8).add(y * m.RowPitch as usize), out.as_mut_ptr().add(y * w as usize * 4), w as usize * 4); }
                imm.Unmap(&stg, 0); out
            };
            let srv = get_or_create_raw_gcn_srv(this, imm.as_raw(), words);
            assert!(!srv.is_null() && state_arc(this, false).unwrap().lock().unwrap().dirty == 1);
            assert_eq!(*(va as *const u32), 0);
            assert_eq!(read_px(srv), want);
            let tex: ID3D11Texture2D = ID3D11ShaderResourceView::from_raw_borrowed(&srv).unwrap().GetResource().unwrap().cast().unwrap();
            let mark = 0xDEAD_BEEFu32;
            let bx = windows::Win32::Graphics::Direct3D11::D3D11_BOX { left: 0, top: 0, front: 0, right: 1, bottom: 1, back: 1 };
            imm.UpdateSubresource(&tex, 0, Some(&bx), (&mark as *const u32).cast(), 4, 0);
            assert_eq!(get_or_create_raw_gcn_srv(this, imm.as_raw(), words), srv);
            assert_eq!(&read_px(srv)[..4], &mark.to_le_bytes());
            flush_all(this);
            assert_eq!(state_arc(this, false).unwrap().lock().unwrap().dirty, 0);
            assert_eq!(get_or_create_raw_gcn_srv(this, imm.as_raw(), words), srv);
            assert_eq!(&read_px(srv)[..4], &mark.to_le_bytes());
            (va as *mut u32).write_volatile(0x1122_3344);
            let srv2 = get_or_create_raw_gcn_srv(this, imm.as_raw(), words);
            assert_eq!(&read_px(srv2)[..4], &0x1122_3344u32.to_le_bytes());
            detach(this);
            for u in &mut ctx.ce_inline_uavs {
                for p in [&mut u.pc_uav, &mut u.staging_buf, &mut u.gpu_buf] {
                    if !p.is_null() { let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(pc_slot(*p, 2)); f(*p); *p = ptr::null_mut(); }
                }
            }
            VirtualFree(va as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

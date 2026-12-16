//! The title's last `Release` of a resource, put off until the GPU is past the work in flight.
//!
//! D3D12 on the PC asks that an object outlives the GPU work that uses it. A console title
//! keeps to that by its own count of finished frames – but UCL's submits are not the title's:
//! texture uploads go out with a later submit, tile mappings on a queue of UCL's own. A retail
//! title's final `Release` of a resource then came while a queue still had work on it (debug
//! layer: "CORRUPTION: … is referenced by GPU operations in-flight", id 921).
//!
//! The last reference is held here instead. Each batch of held resources gets a fence value
//! signalled on every queue with work on it; the batch goes once all of them have passed it.
//!
//! What can go is released in the order it was held, by a thread here (`ucl-late-release`): a
//! free can stand in the kernel for long with the driver's lock held, and a title thread that
//! released other objects in its own `Release` stood there with it. A title's `Release` lets go of
//! its own object only, and of that only when it must (`hold`). Another thread closes the batches.
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// a batch is not closed more often than this (a `Signal` a queue each time)
const SEAL_EVERY: Duration = Duration::from_millis(10);
/// how often the thread here looks for batches that can go
const TICK: Duration = Duration::from_millis(4);

/// Retirement phase of an adopted resource that may hold descriptors in the shared view heap.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ResourceStage {
    /// Wait for work submitted before `hold`, then null shared-heap views.
    Initial,
    /// Shared-heap views are now null; wait for a fresh snapshot and marks on all queues before
    /// unpinning tiles and performing the final native `Release` (and dropping any backing).
    AfterNull,
}

/// What is let go when the queues are past it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Dead {
    /// an adopted resource's last reference (its original Release ends it), optionally paired with
    /// an unadopted UCL-owned backing resource (e.g. a materialized deferred texture) so both move
    /// through view nulling and final release as a single retirement item
    Resource {
        res: usize,
        backing: Option<usize>,
        stage: ResourceStage,
    },
    /// a pipeline state UCL owns (`hold_pipeline`)
    Pipeline(usize),
    /// a heap UCL owns (`hold_heap`)
    Heap(usize),
    /// a reference of UCL's own to a superseded target, whose tiles then leave the shared pages
    /// (`hold_unmap`)
    Unmap(usize),
    /// an unadopted resource owned exclusively by UCL (used in unit tests of nested releases)
    #[cfg(test)]
    OwnedResource(usize),
    /// GPU objects of UCL's own in a box (`let_go`): a `Box<Box<dyn Send>>`, and what they are
    Object(usize, &'static str),
}

impl Dead {
    #[cfg(test)]
    fn resource(res: usize) -> Self {
        Self::Resource { res, backing: None, stage: ResourceStage::Initial }
    }

    fn resource_with_backing(res: usize, backing: Option<usize>) -> Self {
        Self::Resource { res, backing, stage: ResourceStage::Initial }
    }

    #[cfg(test)]
    fn matches_resource(self, target: usize) -> bool {
        matches!(self, Self::Resource { res, .. } if res == target)
    }

    fn is_stage2(self) -> bool {
        matches!(self, Self::Resource { stage: ResourceStage::AfterNull, .. })
    }

    fn blocks_newer_heap(self) -> bool {
        matches!(self, Self::Resource { .. } | Self::Unmap(_))
    }

    fn to_stage2(self) -> Option<Self> {
        match self {
            Self::Resource { res, backing, .. } => {
                Some(Self::Resource { res, backing, stage: ResourceStage::AfterNull })
            }
            _ => None,
        }
    }
}

/// One enqueued retirement item with its enqueue-order sequence number. When a resource transitions
/// from Stage 1 (view nulling) to Stage 2 (final release), it keeps its original `seq` so byte
/// accounting stays pinned and heaps enqueued after it cannot overtake it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Entry {
    seq: u64,
    dead: Dead,
}

/// A release under way. It is made with the lock released.
struct Releasing {
    entry: Entry,
    by: ThreadId,
    since: Instant,
    /// it is the one of `Held::finished` (`release_finished`), not a title's own (`release_own`)
    listed: bool,
    /// for the log: Windows' number of the thread, and how large the object is (`what`)
    tid: u32,
    size: Size,
    /// `say_standing` logged it
    said: bool,
}

#[derive(Clone, Copy)]
enum Size {
    Unknown,
    Bytes(u64),
    /// width, height, depth or array size
    Texels(u64, u32, u16),
}

/// The size of `dead`, asked before it goes.
unsafe fn size_of(dead: Dead) -> Size {
    match dead {
        Dead::Resource { res: r, .. } => ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map_or(Size::Unknown, |r| {
            let d = r.GetDesc();
            if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                Size::Bytes(d.Width)
            } else {
                Size::Texels(d.Width, d.Height, d.DepthOrArraySize)
            }
        }),
        #[cfg(test)]
        Dead::OwnedResource(r) => ID3D12Resource::from_raw_borrowed(&(r as *mut c_void)).map_or(Size::Unknown, |r| {
            let d = r.GetDesc();
            if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                Size::Bytes(d.Width)
            } else {
                Size::Texels(d.Width, d.Height, d.DepthOrArraySize)
            }
        }),
        Dead::Heap(h) => ID3D12Heap::from_raw_borrowed(&(h as *mut c_void)).map_or(Size::Unknown, |h| Size::Bytes(h.GetDesc().SizeInBytes)),
        Dead::Pipeline(_) | Dead::Unmap(_) | Dead::Object(..) => Size::Unknown,
    }
}

impl Releasing {
    fn new(entry: Entry, listed: bool) -> Self {
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        Releasing { entry, by: std::thread::current().id(), since: Instant::now(), listed, tid, size: Size::Unknown, said: false }
    }

    fn what(&self) -> String {
        let size = match self.size {
            Size::Unknown => "size not known".to_string(),
            Size::Bytes(b) => format!("{} KiB", b >> 10),
            Size::Texels(w, h, d) => format!("{w}x{h}x{d} texels"),
        };
        format!("{:x?}, {size}, on thread {}", self.entry.dead, self.tid)
    }

    /// For the log, if this one stands: that, and what it means for who found it. The first 8, then
    /// at powers of two. (Logged with `Late::held` unlocked: `say`.)
    fn note(&self, so: &str) -> Option<String> {
        let stood = self.since.elapsed();
        if stood < STANDS {
            return None;
        }
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        (n <= 8 || n.is_power_of_two()).then(|| format!("a release ({}) has not returned from the driver for {} ms: {so} (#{n})", self.what(), stood.as_millis()))
    }
}

fn say(note: Option<String>) {
    if let Some(note) = note {
        crate::xlog_warn!("D3D12.X: {note}");
    }
}

/// How long a retiring queue may stand in `Preparing` before logging the held stage, bytes, and queue.
const STALL_LOG_AFTER: Duration = Duration::from_secs(2);

struct SealStall {
    since: Instant,
    failed: bool,
    queue: Option<super::present::QueueId>,
    logged: bool,
}

fn format_stall_note(stage: &str, bytes: u64, count: usize, queue: Option<super::present::QueueId>, failed: bool, stood: Duration) -> String {
    let q_desc = match queue {
        Some(id) => format!("0x{:x} (gen {})", id.raw(), id.generation()),
        None => "unknown".to_string(),
    };
    if failed {
        format!("late release held ({stage}, {} KiB, {count} items) because retiring queue {q_desc} failed its completion signal", bytes >> 10)
    } else {
        format!("late release held ({stage}, {} KiB, {count} items) waiting on retiring queue {q_desc} in Preparing for {} ms", bytes >> 10, stood.as_millis())
    }
}

struct Batch {
    dead: Vec<Entry>,
    /// (fence, value) a queue: all reached = nothing submitted before the batch closed is left
    marks: Vec<(ID3D12Fence, u64)>,
}

#[derive(Default)]
struct Held {
    /// queue → its fence here and the last value signalled on it
    fences: HashMap<usize, (ID3D12Fence, u64)>,
    next_seq: u64,
    open: Vec<Entry>,
    sealed: VecDeque<Batch>,
    last_seal: Option<Instant>,
    /// a batch is being closed (its signals are made with the lock released)
    sealing: bool,
    /// lowest enqueue `seq` of any resource or unmap inside the detached `TakenBatch`
    sealing_min_blocker_seq: Option<u64>,
    /// whether the detached `TakenBatch` contains any Stage 2 item
    sealing_has_stage2: bool,
    /// number of items inside the detached `TakenBatch`
    sealing_count: usize,
    /// what every queue is past, in the order it was held
    finished: VecDeque<Entry>,
    releasing: Vec<Releasing>,
    /// VRAM bytes currently held here (per retirement item `seq`, covering placeholder + backing,
    /// and summed by device) from enqueue until final release returns.
    item_bytes: HashMap<u64, [(usize, u64); 2]>,
    bytes_by_dev: HashMap<usize, u64>,
    /// Active stall on a retiring queue standing in `Preparing` or `Failed` (never times out into
    /// an unproven release; logged with stage, bytes, and blocking queue).
    stall: Option<SealStall>,
}

// (the interface pointers are only used under the lock)
unsafe impl Send for Held {}

impl Held {
    fn alloc_seq(&mut self) -> u64 {
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.next_seq
    }

    fn push_open(&mut self, dead: Dead) -> u64 {
        let seq = self.alloc_seq();
        self.open.push(Entry { seq, dead });
        seq
    }

    fn push_finished(&mut self, dead: Dead) -> u64 {
        let seq = self.alloc_seq();
        self.finished.push_back(Entry { seq, dead });
        seq
    }

    fn note_entry_bytes(&mut self, seq: u64, charges: [(usize, u64); 2]) {
        if charges.iter().all(|&(dev, bytes)| dev == 0 || bytes == 0) {
            return;
        }
        if let Some(old) = self.item_bytes.insert(seq, charges) {
            for (old_dev, old_bytes) in old {
                if old_dev == 0 || old_bytes == 0 {
                    continue;
                }
                if let Some(v) = self.bytes_by_dev.get_mut(&old_dev) {
                    *v = v.saturating_sub(old_bytes);
                    if *v == 0 {
                        self.bytes_by_dev.remove(&old_dev);
                    }
                }
            }
        }
        for (dev, bytes) in charges {
            if dev == 0 || bytes == 0 {
                continue;
            }
            let slot = self.bytes_by_dev.entry(dev).or_default();
            *slot = slot.saturating_add(bytes);
        }
    }

    fn clear_entry_bytes(&mut self, seq: u64) {
        if let Some(charges) = self.item_bytes.remove(&seq) {
            for (dev, bytes) in charges {
                if dev == 0 || bytes == 0 {
                    continue;
                }
                if let Some(v) = self.bytes_by_dev.get_mut(&dev) {
                    *v = v.saturating_sub(bytes);
                    if *v == 0 {
                        self.bytes_by_dev.remove(&dev);
                    }
                }
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.open.is_empty() && self.sealed.is_empty() && !self.sealing && self.finished.is_empty() && self.releasing.is_empty()
    }

    /// Whether retirement item `seq` waits for queues (or may: a batch being closed is not here to
    /// look into). Covers both Stage 1 and Stage 2.
    fn waits_seq(&self, seq: u64) -> bool {
        self.sealing
            || self.open.iter().any(|e| e.seq == seq)
            || self.sealed.iter().any(|b| b.dead.iter().any(|e| e.seq == seq))
    }

    /// Whether any retirement item (Stage 1 or Stage 2) for resource `res` is still held here.
    #[cfg(test)]
    fn waits_resource(&self, res: usize) -> bool {
        self.sealing
            || self.open.iter().any(|e| e.dead.matches_resource(res))
            || self.sealed.iter().any(|b| b.dead.iter().any(|e| e.dead.matches_resource(res)))
            || self.finished.iter().any(|e| e.dead.matches_resource(res))
            || self.releasing.iter().any(|r| r.entry.dead.matches_resource(res))
    }

    /// The `seq` of the oldest resource (Stage 1 or Stage 2) or unmap that is still unfinished. A
    /// pooled heap may still be mapped by that resource until its final release returns, so a heap
    /// enqueued after it must wait behind it.
    fn oldest_blocker(&self) -> Option<u64> {
        self.open
            .iter()
            .chain(self.sealed.iter().flat_map(|b| b.dead.iter()))
            .chain(self.finished.iter())
            .chain(self.releasing.iter().map(|r| &r.entry))
            .filter(|e| e.dead.blocks_newer_heap())
            .map(|e| e.seq)
            .chain(self.sealing_min_blocker_seq)
            .min()
    }

    /// Pop the oldest finished entry that is allowed to release now (skipping any `Heap` while an
    /// older resource or unmap is still pending in Stage 1 or Stage 2). All that is held is looked
    /// through at most once: title releases need the lock this runs under.
    fn pop_next_finished(&mut self) -> Option<Entry> {
        if !matches!(self.finished.front()?.dead, Dead::Heap(_)) {
            return self.finished.pop_front();
        }
        let oldest = self.oldest_blocker();
        let idx = self.finished.iter().position(|e| !matches!(e.dead, Dead::Heap(_)) || oldest.is_none_or(|s| e.seq < s))?;
        self.finished.remove(idx)
    }

    /// If `finished` has a waiting `Heap` blocked by an in-flight `releasing` entry on another
    /// thread (e.g. a concurrent `release_own`), return that releasing entry so callers can wait.
    fn releasing_blocker_for_finished_heap(&self, me: ThreadId) -> Option<&Releasing> {
        let max_heap_seq = self
            .finished
            .iter()
            .filter_map(|e| matches!(e.dead, Dead::Heap(_)).then_some(e.seq))
            .max()?;
        self.releasing
            .iter()
            .find(|r| r.by != me && r.entry.dead.blocks_newer_heap() && r.entry.seq < max_heap_seq)
    }

    /// Summary of held stages, total tracked bytes, and item count for stall diagnostics.
    fn stall_summary(&self) -> (&'static str, u64, usize) {
        let mut s1 = false;
        let mut s2 = self.sealing_has_stage2;
        let mut count = self.sealing_count;
        for e in self
            .open
            .iter()
            .chain(self.sealed.iter().flat_map(|b| b.dead.iter()))
            .chain(self.finished.iter())
        {
            count += 1;
            if e.dead.is_stage2() {
                s2 = true;
            } else {
                s1 = true;
            }
        }
        for r in &self.releasing {
            count += 1;
            if r.entry.dead.is_stage2() {
                s2 = true;
            } else {
                s1 = true;
            }
        }
        let stage = match (s1, s2) {
            (true, true) => "stage1+stage2",
            (false, true) => "stage2",
            _ => "stage1",
        };
        let bytes = self.bytes_by_dev.values().copied().fold(0u64, u64::saturating_add);
        (stage, bytes, count)
    }

    /// Record a `Pending` (`Preparing`) or `Failed` retiring-queue stall and return a diagnostic
    /// log line when due (immediately on failure, or after `STALL_LOG_AFTER` in `Preparing`).
    fn note_stall(&mut self, failed: bool, queue: Option<super::present::QueueId>, now: Instant) -> Option<String> {
        let reset = self.stall.as_ref().is_none_or(|s| s.failed != failed || s.queue != queue);
        if reset {
            self.stall = Some(SealStall { since: now, failed, queue, logged: false });
        }
        let (stage, bytes, count) = self.stall_summary();
        let stall = self.stall.as_mut().unwrap();
        let stood = now.saturating_duration_since(stall.since);
        if !stall.logged && (failed || stood >= STALL_LOG_AFTER) {
            stall.logged = true;
            return Some(format_stall_note(stage, bytes, count, queue, failed, stood));
        }
        None
    }

    /// The release under way for which a title's pinned release on thread `me` is left to the thread
    /// here: one of `me`'s own (this one comes from inside it, the title does not wait for it), or one
    /// that stands (this one would stand behind it, for the driver's lock).
    fn in_the_way(&self, me: ThreadId) -> Option<&Releasing> {
        self.releasing.iter().find(|r| r.by == me || r.since.elapsed() >= STANDS)
    }

    /// Take the open batch out for sealing (at most every `SEAL_EVERY`, or `seal_now`) and mark a
    /// seal in flight. The queue snapshot and fence reservations happen after releasing `Late::held`
    /// so every queue active when these objects were released is visible in the snapshot, and no
    /// submit-lease wait runs under `Late::held`. One batch is closed at a time because queue submit
    /// leases are not FIFO and concurrent seals could signal a queue out of order.
    fn take_for_seal(&mut self, seal_now: bool) -> TakeForSeal {
        if self.sealing {
            return TakeForSeal::InProgress;
        }
        if self.open.is_empty() {
            return TakeForSeal::NotDue;
        }
        if !seal_due(false, false, seal_now, self.last_seal.map(|t| t.elapsed())) {
            return TakeForSeal::NotDue;
        }
        // (taken now: what is released after this is not behind the signals)
        let dead = std::mem::take(&mut self.open);
        self.sealing_min_blocker_seq = dead.iter().filter(|e| e.dead.blocks_newer_heap()).map(|e| e.seq).min();
        self.sealing_has_stage2 = dead.iter().any(|e| e.dead.is_stage2());
        self.sealing_count = dead.len();
        let taken = TakenBatch { dead, was_sealed: self.last_seal };
        self.last_seal = Some(Instant::now());
        self.sealing = true;
        TakeForSeal::Taken(taken)
    }

    /// Reserve the next fence value for each active queue in `queues` whose fence is already in
    /// `self.fences` (new fences are allocated outside `Held` under the `sealing` token).
    fn reserve_signals(&mut self, queues: &[ID3D12CommandQueue]) -> Option<Vec<(ID3D12Fence, u64)>> {
        let mut marks = Vec::with_capacity(queues.len());
        for q in queues {
            let key = q.as_raw() as usize;
            let (fence, value) = self.fences.get_mut(&key)?;
            // (a value whose signal fails or is skipped on a busy lease is never used: a later one passes it)
            *value += 1;
            marks.push((fence.clone(), *value));
        }
        Some(marks)
    }

    /// Commit a sealed batch whose queue signals succeeded (together with any retiring-queue marks).
    fn commit_seal(&mut self, taken: TakenBatch, marks: Vec<(ID3D12Fence, u64)>) {
        self.sealing = false;
        self.sealing_min_blocker_seq = None;
        self.sealing_has_stage2 = false;
        self.sealing_count = 0;
        self.stall = None;
        self.sealed.push_back(Batch { dead: taken.dead, marks });
    }

    /// Put a taken batch back at the front of `open` when snapshotting, fence creation, lease
    /// acquisition, or signalling did not complete.
    fn abort_seal(&mut self, taken: TakenBatch) {
        self.sealing = false;
        self.sealing_min_blocker_seq = None;
        self.sealing_has_stage2 = false;
        self.sealing_count = 0;
        self.last_seal = taken.was_sealed;
        self.open.splice(0..0, taken.dead);
    }

    /// Take out the batches every queue is past: what to release now.
    unsafe fn take_gone(&mut self) -> Vec<Entry> {
        let mut gone = Vec::new();
        while self.sealed.front().is_some_and(|b| b.marks.iter().all(|(f, v)| super::real::fence_completed(&f) >= *v)) {
            gone.extend(self.sealed.pop_front().unwrap().dead);
        }
        gone
    }

    /// The batches every queue is past are finished.
    unsafe fn finish(&mut self) {
        let gone = self.take_gone();
        self.finished.extend(gone);
    }

    #[cfg(test)]
    unsafe fn begin_seal(&mut self, queues: &[ID3D12CommandQueue], seal_now: bool) -> Option<Seal> {
        let TakeForSeal::Taken(taken) = self.take_for_seal(seal_now) else {
            return None;
        };
        for q in queues {
            let key = q.as_raw() as usize;
            if !self.fences.contains_key(&key) {
                let Some(made) = make_queue_fence(q) else {
                    self.abort_seal(taken);
                    return None;
                };
                self.fences.insert(key, (made, 0));
            }
        }
        let Some(marks) = self.reserve_signals(queues) else {
            self.abort_seal(taken);
            return None;
        };
        let signals = queues.iter().cloned().zip(marks).map(|(q, (f, v))| (q, f, v)).collect();
        Some(Seal { taken, signals })
    }

    #[cfg(test)]
    fn end_seal(&mut self, seal: Seal, ok: bool) {
        if ok {
            let marks = seal.signals.into_iter().map(|(_, f, v)| (f, v)).collect();
            self.commit_seal(seal.taken, marks);
        } else {
            self.abort_seal(seal.taken);
        }
    }

    /// `begin_seal`, the signals, `end_seal` and `take_gone` in one, for a `Held` nobody else uses.
    #[cfg(test)]
    unsafe fn drain(&mut self, queues: &[ID3D12CommandQueue], seal_now: bool) -> Vec<Dead> {
        if let Some(seal) = self.begin_seal(queues, seal_now) {
            let ok = seal.signal();
            self.end_seal(seal, ok);
        }
        self.take_gone().into_iter().map(|e| e.dead).collect()
    }
}

/// Allocate a per-queue fence on the queue's device (called outside `Late::held`).
unsafe fn make_queue_fence(queue: &ID3D12CommandQueue) -> Option<ID3D12Fence> {
    let mut dev: Option<ID3D12Device> = None;
    queue
        .GetDevice(&mut dev)
        .ok()
        .and(dev)
        .and_then(|d| d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok())
}

/// Whether the open batch is closed now: there is one, no other seal is under way, and it is
/// `seal_now` or the last seal is `SEAL_EVERY` back.
fn seal_due(open_is_empty: bool, sealing: bool, seal_now: bool, since_last: Option<Duration>) -> bool {
    !open_is_empty && !sealing && (seal_now || since_last.is_none_or(|t| t >= SEAL_EVERY))
}

/// An open batch detached from `Held` while its queue snapshot and signals run unlocked.
struct TakenBatch {
    dead: Vec<Entry>,
    was_sealed: Option<Instant>,
}

enum TakeForSeal {
    Taken(TakenBatch),
    NotDue,
    InProgress,
}

/// Non-blocking snapshot of queues and retirement marks for sealing a batch.
enum QueueSnapshot {
    Ready {
        active: Vec<ID3D12CommandQueue>,
        retiring: Vec<(ID3D12Fence, u64)>,
    },
    Pending(Option<super::present::QueueId>),
    Failed(Option<super::present::QueueId>),
}

impl From<super::present::QueueCompletionTry> for QueueSnapshot {
    fn from(snap: super::present::QueueCompletionTry) -> Self {
        match snap {
            super::present::QueueCompletionTry::Ready { active, retiring } => Self::Ready { active, retiring },
            super::present::QueueCompletionTry::Pending => {
                Self::Pending(super::present::blocking_retiring_queue().map(|(id, _)| id))
            }
            super::present::QueueCompletionTry::Failed => {
                Self::Failed(super::present::blocking_retiring_queue().map(|(id, _)| id))
            }
        }
    }
}

#[cfg(test)]
impl From<Vec<ID3D12CommandQueue>> for QueueSnapshot {
    fn from(active: Vec<ID3D12CommandQueue>) -> Self {
        Self::Ready { active, retiring: Vec::new() }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SealOutcome {
    Sealed,
    NotDue,
    InProgress,
    Pending,
    Busy,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReleaseStep {
    Done,
    NeedsStage2,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReleaseOutcome {
    Released,
    DeferredStage2,
}

/// A batch being closed in unit tests of `Held`.
#[cfg(test)]
struct Seal {
    taken: TakenBatch,
    signals: Vec<(ID3D12CommandQueue, ID3D12Fence, u64)>,
}

#[cfg(test)]
impl Seal {
    unsafe fn signal(&self) -> bool {
        self.signals.iter().all(|(q, f, v)| super::real::native_queue_signal(q, f, *v).is_ok())
    }
}

/// a release that takes this long stands: nobody waits for it any more, but a caller that is short of
/// memory (`flush_wait`)
const STANDS: Duration = Duration::from_millis(100);

/// Per-window telemetry for `ucl-late-seal`'s non-blocking `try_seal` ticks: tracks consecutive
/// `SealOutcome::Busy` streaks and their elapsed duration so the 2 s status line reveals whether
/// all-or-none lease acquisition (`queue_submit::try_with_all`) ever starves batch sealing.
#[derive(Default)]
struct SealBusyStats {
    busy_ticks: u64,
    sealed_ticks: u64,
    cur_streak_ticks: u64,
    cur_streak_since: Option<Instant>,
    max_streak_ticks: u64,
    max_streak_dur: Duration,
}

impl SealBusyStats {
    fn record(&mut self, outcome: SealOutcome, now: Instant) {
        match outcome {
            SealOutcome::Busy => {
                self.busy_ticks = self.busy_ticks.saturating_add(1);
                self.cur_streak_ticks = self.cur_streak_ticks.saturating_add(1);
                let since = *self.cur_streak_since.get_or_insert(now);
                let dur = now.saturating_duration_since(since);
                if self.cur_streak_ticks > self.max_streak_ticks {
                    self.max_streak_ticks = self.cur_streak_ticks;
                }
                if dur > self.max_streak_dur {
                    self.max_streak_dur = dur;
                }
            }
            other => {
                if self.cur_streak_ticks > self.max_streak_ticks {
                    self.max_streak_ticks = self.cur_streak_ticks;
                }
                if let Some(since) = self.cur_streak_since.take() {
                    let dur = now.saturating_duration_since(since);
                    if dur > self.max_streak_dur {
                        self.max_streak_dur = dur;
                    }
                }
                self.cur_streak_ticks = 0;
                if other == SealOutcome::Sealed {
                    self.sealed_ticks = self.sealed_ticks.saturating_add(1);
                }
            }
        }
    }

    fn take_status_line(&mut self, now: Instant) -> Option<String> {
        let cur_ticks = self.cur_streak_ticks;
        let cur_dur = self.cur_streak_since.map_or(Duration::ZERO, |s| now.saturating_duration_since(s));
        let busy_ticks = self.busy_ticks;
        let sealed_ticks = self.sealed_ticks;
        let max_ticks = self.max_streak_ticks.max(cur_ticks);
        let max_dur = self.max_streak_dur.max(cur_dur);
        self.busy_ticks = 0;
        self.sealed_ticks = 0;
        self.max_streak_ticks = 0;
        self.max_streak_dur = Duration::ZERO;
        if busy_ticks == 0 && sealed_ticks == 0 && cur_ticks == 0 && max_ticks == 0 {
            return None;
        }
        Some(format!(
            "D3D12.X: late-seal (2 s): {busy_ticks} busy ticks, {sealed_ticks} sealed; longest busy streak {max_ticks} ticks ({} ms), current {cur_ticks} ticks ({} ms)",
            max_dur.as_millis(),
            cur_dur.as_millis(),
        ))
    }
}

#[derive(Default)]
struct Late {
    held: Mutex<Held>,
    /// a release returned, or a batch was closed
    ended: Condvar,
    busy: Busy,
    /// Strict leaf lock for `ucl-late-seal` `Busy` streak telemetry (never nested with `held`).
    seal_busy: Mutex<SealBusyStats>,
    #[cfg(test)]
    null_views: Option<Box<dyn Fn(usize) -> usize + Send + Sync>>,
}

static LATE: LazyLock<Late> = LazyLock::new(Late::default);

/// Cap a wait on another thread's in-flight release (`stands = r.since + STANDS`).
/// When `hard_deadline` is `Some(dl)` (e.g. local-only VRAM reclaim's 45 ms cap), the wait never
/// extends past `dl` or `until` even if `stands` is further out. Without a hard deadline (normal
/// drain/OOM paths), wait at least until `stands` so an in-flight release can finish first.
fn release_wait_cap(stands: Instant, until: Option<Instant>, hard_deadline: Option<Instant>) -> Instant {
    match (until, hard_deadline) {
        (Some(u), Some(dl)) => u.min(dl),
        (None, Some(dl)) => stands.min(dl),
        (Some(u), None) => u.max(stands),
        (None, None) => stands,
    }
}

impl Late {
    #[cfg(test)]
    fn with_null_views(f: impl Fn(usize) -> usize + Send + Sync + 'static) -> Self {
        Self { null_views: Some(Box::new(f)), ..Self::default() }
    }

    fn null_resource_views(&self, res: usize) -> usize {
        #[cfg(test)]
        if let Some(f) = &self.null_views {
            return f(res);
        }
        super::real::resource_ending(res)
    }

    fn push(&self, dead: Dead) -> u64 {
        self.held.lock().unwrap().push_open(dead)
    }

    fn push_bytes(&self, dead: Dead, dev: usize, bytes: u64) -> u64 {
        let mut held = self.held.lock().unwrap();
        let seq = held.push_open(dead);
        held.note_entry_bytes(seq, [(dev, bytes), (0, 0)]);
        seq
    }

    /// Close the open batch if it is due, taking the queue snapshot after detaching `open` so
    /// every queue active before these objects were released is covered. Snapshot queue references
    /// are handed to `present::drop_later` rather than dropped under `held` or on the caller.
    unsafe fn seal_inner<S: Into<QueueSnapshot>>(&self, queues: &impl Fn() -> S, seal_now: bool, try_leases: bool) -> SealOutcome {
        self.seal_inner_with(queues, seal_now, try_leases, |q| make_queue_fence(q))
    }

    unsafe fn seal_inner_with<S: Into<QueueSnapshot>>(
        &self,
        queues: &impl Fn() -> S,
        seal_now: bool,
        try_leases: bool,
        mut make_fence: impl FnMut(&ID3D12CommandQueue) -> Option<ID3D12Fence>,
    ) -> SealOutcome {
        let taken = match self.held.lock().unwrap().take_for_seal(seal_now) {
            TakeForSeal::Taken(taken) => taken,
            TakeForSeal::NotDue => return SealOutcome::NotDue,
            TakeForSeal::InProgress => return SealOutcome::InProgress,
        };
        let (active, retiring) = match queues().into() {
            QueueSnapshot::Ready { active, retiring } => (active, retiring),
            QueueSnapshot::Pending(queue) => {
                let note = {
                    let mut held = self.held.lock().unwrap();
                    held.abort_seal(taken);
                    held.note_stall(false, queue, Instant::now())
                };
                self.ended.notify_all();
                say(note);
                return SealOutcome::Pending;
            }
            QueueSnapshot::Failed(queue) => {
                let note = {
                    let mut held = self.held.lock().unwrap();
                    held.abort_seal(taken);
                    held.note_stall(true, queue, Instant::now())
                };
                self.ended.notify_all();
                say(note);
                return SealOutcome::Failed;
            }
        };
        // Allocate fences for newly seen queues with `held` unlocked (serialized by `sealing = true`)
        // so driver `GetDevice`/`CreateFence` calls never hold `held`.
        let missing: Vec<usize> = {
            let held = self.held.lock().unwrap();
            let mut seen = std::collections::HashSet::new();
            active
                .iter()
                .enumerate()
                .filter_map(|(idx, q)| {
                    let key = q.as_raw() as usize;
                    (!held.fences.contains_key(&key) && seen.insert(key)).then_some(idx)
                })
                .collect()
        };
        let mut created: Vec<(usize, ID3D12Fence)> = Vec::with_capacity(missing.len());
        let mut make_ok = true;
        for idx in missing {
            let Some(fence) = make_fence(&active[idx]) else {
                make_ok = false;
                break;
            };
            created.push((active[idx].as_raw() as usize, fence));
        }
        if !make_ok {
            drop(created);
            self.held.lock().unwrap().abort_seal(taken);
            self.ended.notify_all();
            drop(retiring);
            super::present::drop_later(active);
            return SealOutcome::Failed;
        }
        let (active_marks, redundant) = {
            let mut held = self.held.lock().unwrap();
            let mut redundant = Vec::new();
            for (key, fence) in created {
                if let std::collections::hash_map::Entry::Vacant(e) = held.fences.entry(key) {
                    e.insert((fence, 0));
                } else {
                    redundant.push(fence);
                }
            }
            (held.reserve_signals(&active), redundant)
        };
        drop(redundant);
        let Some(active_marks) = active_marks else {
            self.held.lock().unwrap().abort_seal(taken);
            self.ended.notify_all();
            drop(retiring);
            super::present::drop_later(active);
            return SealOutcome::Failed;
        };
        // (the signals are made with `held` unlocked: they take the queues' submit leases)
        let signal_all = || {
            active
                .iter()
                .zip(&active_marks)
                .all(|(q, (f, v))| super::real::native_queue_signal(q, f, *v).is_ok())
        };
        let outcome = if try_leases {
            let keys = active.iter().map(|q| q.as_raw() as usize);
            match super::queue_submit::try_with_all(keys, signal_all) {
                None => SealOutcome::Busy,
                Some(true) => SealOutcome::Sealed,
                Some(false) => SealOutcome::Failed,
            }
        } else if signal_all() {
            SealOutcome::Sealed
        } else {
            SealOutcome::Failed
        };
        if outcome == SealOutcome::Sealed {
            let mut marks = active_marks;
            marks.extend(retiring);
            self.held.lock().unwrap().commit_seal(taken, marks);
        } else {
            self.held.lock().unwrap().abort_seal(taken);
            drop(active_marks);
            drop(retiring);
        }
        self.ended.notify_all();
        super::present::drop_later(active);
        outcome
    }

    /// Close the open batch if it is due (`Held::take_for_seal`), waiting for queue submit leases.
    unsafe fn seal<S: Into<QueueSnapshot>>(&self, queues: &impl Fn() -> S, seal_now: bool) -> SealOutcome {
        self.seal_inner(queues, seal_now, false)
    }

    /// Close the open batch if it is due, acquiring all active queue leases non-blockingly or none.
    unsafe fn try_seal<S: Into<QueueSnapshot>>(&self, queues: &impl Fn() -> S, seal_now: bool) -> SealOutcome {
        self.seal_inner(queues, seal_now, true)
    }

    /// `hold`, with the queues to look at: none if `res` is gone, else it is left to the thread,
    /// after a look at them or (false) without.
    #[cfg(test)]
    unsafe fn hold<S: Into<QueueSnapshot>>(&self, res: usize, pinned: bool, queues: impl Fn() -> S) -> Option<bool> {
        self.hold_entry(res, None, pinned, [(0, 0), (0, 0)], queues)
    }

    unsafe fn hold_entry<S: Into<QueueSnapshot>>(
        &self,
        res: usize,
        backing: Option<usize>,
        pinned: bool,
        charges: [(usize, u64); 2],
        queues: impl Fn() -> S,
    ) -> Option<bool> {
        let dead = Dead::resource_with_backing(res, backing);
        let (seq, in_the_way, note) = {
            let mut held = self.held.lock().unwrap();
            let seq = held.push_open(dead);
            held.note_entry_bytes(seq, charges);
            let r = held.in_the_way(std::thread::current().id()).filter(|_| pinned);
            (seq, r.is_some(), r.and_then(|r| r.note("a title's release is left to the thread")))
        };
        say(note);
        if leaves_to_thread(pinned && !in_the_way, self.busy.is(Instant::now()), in_list_reset()) {
            return Some(false);
        }
        if self.release_own(seq, queues) {
            return None;
        }
        self.busy.found(Instant::now());
        Some(true)
    }

    /// Release everything every queue is past, in the order it was held, until none is left. One at
    /// a time over all threads: a heap does not pass a resource before it that another thread is
    /// still releasing or that entered Stage 2 after view nulling. Returns `true` if at least one
    /// Stage 1 resource transitioned to Stage 2 during this call.
    unsafe fn release_finished(&self, until: Option<Instant>) -> bool {
        self.release_finished_bounded(until, None)
    }

    /// Like [`Self::release_finished`], but when `hard_deadline` is `Some(dl)` never blocks past
    /// `dl` (or `until`) waiting on another thread's `STANDS` release and stops popping once `dl`
    /// is reached.
    unsafe fn release_finished_bounded(&self, until: Option<Instant>, hard_deadline: Option<Instant>) -> bool {
        let me = std::thread::current().id();
        let mut deferred_stage2 = false;
        loop {
            if hard_deadline.is_some_and(|dl| Instant::now() >= dl) {
                return deferred_stage2;
            }
            let mut held = self.held.lock().unwrap();
            while let Some(r) = held.releasing.iter().find(|r| r.listed) {
                // (called from inside a release: the loop around that one goes on after it)
                if r.by == me {
                    return deferred_stage2;
                }
                let stands = r.since + STANDS;
                let now = Instant::now();
                let left = release_wait_cap(stands, until, hard_deadline).saturating_duration_since(now);
                if left.is_zero() {
                    if now >= stands {
                        let note = r.note("what was held after it waits");
                        drop(held);
                        say(note);
                    }
                    return deferred_stage2;
                }
                held = self.ended.wait_timeout(held, left).unwrap().0;
            }
            held.finish();
            let Some(entry) = held.pop_next_finished() else {
                // If a finished Heap is waiting only on an in-flight `release_own` on another
                // thread, wait for that release (bounded by STANDS/until/hard_deadline) before returning.
                if let Some(r) = held.releasing_blocker_for_finished_heap(me) {
                    let stands = r.since + STANDS;
                    let now = Instant::now();
                    let left = release_wait_cap(stands, until, hard_deadline).saturating_duration_since(now);
                    if !left.is_zero() {
                        drop(self.ended.wait_timeout(held, left).unwrap());
                        continue;
                    }
                    if now >= stands {
                        let note = r.note("a heap held after it waits");
                        drop(held);
                        say(note);
                    }
                }
                return deferred_stage2;
            };
            held.releasing.push(Releasing::new(entry, true));
            drop(held);
            if self.release_entry(entry) == ReleaseOutcome::DeferredStage2 {
                deferred_stage2 = true;
            }
        }
    }

    /// The title's last reference of item `seq`, held before this, goes before this returns (after
    /// both Stage 1 view nulling and, if views were nulled, Stage 2 final release), and nothing
    /// else does, if the queues say within `IDLE_WAIT` that they are past it. False: it is left to
    /// the thread. Nor does it wait longer for a queue another thread submits on: that thread may be
    /// waiting for a lock this one holds (UCL's own objects end under its locks too, as a copy's
    /// scratch buffer did under `list_x`'s, and the submit takes that one with the queue's lease).
    unsafe fn release_own<S: Into<QueueSnapshot>>(&self, seq: u64, queues: impl Fn() -> S) -> bool {
        let start = Instant::now();
        'seal: loop {
            loop {
                match self.try_seal(&queues, true) {
                    SealOutcome::Sealed | SealOutcome::NotDue => break,
                    SealOutcome::InProgress => {
                        if !self.held.lock().unwrap().open.iter().any(|e| e.seq == seq) {
                            break;
                        }
                    }
                    SealOutcome::Pending | SealOutcome::Busy => {}
                    SealOutcome::Failed => return false,
                }
                if start.elapsed() >= IDLE_WAIT {
                    return false;
                }
                std::thread::yield_now();
            }
            let mut held = self.held.lock().unwrap();
            loop {
                held.finish();
                if let Some(k) = held.finished.iter().position(|e| e.seq == seq) {
                    // (out of turn, so earlier: no harm, the turns are there so that a placeholder
                    // goes before its backing and a resource before a heap it maps; a heap cannot
                    // overtake this entry while `seq` stays tracked through Stage 1 and Stage 2)
                    let entry = held.finished.remove(k).unwrap();
                    held.releasing.push(Releasing::new(entry, false));
                    drop(held);
                    match self.release_entry(entry) {
                        ReleaseOutcome::Released => return true,
                        ReleaseOutcome::DeferredStage2 => {
                            if start.elapsed() >= IDLE_WAIT {
                                return false;
                            }
                            continue 'seal;
                        }
                    }
                }
                if let Some(r) = held.releasing.iter().find(|r| r.entry.seq == seq) {
                    // the thread has it in hand: until it is gone (or moves to Stage 2), not for ever
                    let stood = r.since.elapsed();
                    if stood >= STANDS {
                        let note = r.note("the title's Release of it returns");
                        drop(held);
                        say(note);
                        return false;
                    }
                    held = self.ended.wait_timeout(held, STANDS - stood).unwrap().0;
                    continue;
                }
                if held.open.iter().any(|e| e.seq == seq) {
                    // Another thread finished Stage 1 and re-queued Stage 2, or a seal aborted.
                    if start.elapsed() >= IDLE_WAIT {
                        return false;
                    }
                    drop(held);
                    continue 'seal;
                }
                if !held.waits_seq(seq) {
                    return true;
                }
                if start.elapsed() >= IDLE_WAIT {
                    return false;
                }
                drop(held);
                std::hint::spin_loop();
                held = self.held.lock().unwrap();
            }
        }
    }

    /// Run one retirement step for `entry`, which is in `releasing` (outside `Late::held`: a
    /// release may end other objects whose releases come back here). If Stage 1 nulled shared-heap
    /// views, re-queues the same retirement item (`seq` and optional backing intact) into `open` as
    /// Stage 2 without clearing tracked bytes.
    unsafe fn release_entry(&self, entry: Entry) -> ReleaseOutcome {
        let me = std::thread::current().id();
        let this = |r: &Releasing| r.entry.seq == entry.seq && r.by == me;
        let size = size_of(entry.dead);
        if let Some(r) = self.held.lock().unwrap().releasing.iter_mut().rfind(|r| this(r)) {
            r.size = size;
        }
        let step = self.dispose_step(entry.dead);
        let mut held = self.held.lock().unwrap();
        let ended = held.releasing.iter().rposition(this).map(|k| held.releasing.remove(k));
        match step {
            ReleaseStep::NeedsStage2 => {
                let stage2 = entry.dead.to_stage2().expect("only resources defer to Stage 2");
                held.open.push(Entry { seq: entry.seq, dead: stage2 });
                drop(held);
                self.ended.notify_all();
                ReleaseOutcome::DeferredStage2
            }
            ReleaseStep::Done => {
                held.clear_entry_bytes(entry.seq);
                drop(held);
                self.ended.notify_all();
                if let Some(r) = ended.filter(|r| r.since.elapsed() >= STANDS) {
                    static N: AtomicU64 = AtomicU64::new(0);
                    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        crate::xlog_warn!("D3D12.X: a release ({}) took {} ms (#{n} over {} ms)", r.what(), r.since.elapsed().as_millis(), STANDS.as_millis());
                    }
                }
                ReleaseOutcome::Released
            }
        }
    }

    /// Execute view-nulling check or final disposal for `dead`.
    unsafe fn dispose_step(&self, dead: Dead) -> ReleaseStep {
        match dead {
            Dead::Resource { res, backing, .. } => {
                // Replace any live shared-heap views with null views. If at least one view was
                // nulled (on the initial pass or on an AfterNull sweep after a delayed copy
                // published a pre-null view), keep the same retirement item and tracked bytes and
                // wait for a fresh snapshot and marks on all queues before final disposal.
                if self.null_resource_views(res) > 0 {
                    return ReleaseStep::NeedsStage2;
                }
                dispose_resource_final(res, backing);
            }
            Dead::Pipeline(p) => release_pipeline_now(p),
            Dead::Heap(h) => drop(ID3D12Heap::from_raw(h as *mut c_void)),
            Dead::Unmap(r) => {
                // (then the reference goes: the title's last one may have gone meanwhile)
                let r = ID3D12Resource::from_raw(r as *mut c_void);
                super::placements::unmap_if_superseded(&r);
            }
            #[cfg(test)]
            Dead::OwnedResource(r) => drop(ID3D12Resource::from_raw(r as *mut c_void)),
            Dead::Object(b, _) => drop(Box::from_raw(b as *mut Box<dyn Send>)),
        }
        ReleaseStep::Done
    }

    /// Release what `queues` are past. (First what is known to be: that may end another object, whose
    /// last Release then comes back through `hold` into the open batch; taking the snapshot inside
    /// `seal` ensures any queue active for that new release is included.) With `seal_now` a batch another
    /// thread is closing is waited for, or what it took out would still be held when this returns; not
    /// for ever (`STANDS`): that thread may wait for a submit lease the caller has.
    unsafe fn drain<S: Into<QueueSnapshot>>(&self, queues: impl Fn() -> S, seal_now: bool) {
        self.drain_with_hook(queues, seal_now, STANDS, || {});
    }

    unsafe fn drain_with_hook<S: Into<QueueSnapshot>>(&self, queues: impl Fn() -> S, seal_now: bool, limit: Duration, mut in_progress: impl FnMut()) {
        self.release_finished(None);
        let until = Instant::now() + limit;
        for _ in 0..2 {
            while self.seal(&queues, seal_now) == SealOutcome::InProgress && seal_now {
                in_progress();
                let held = self.held.lock().unwrap();
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                if held.sealing {
                    drop(self.ended.wait_timeout(held, left).unwrap());
                }
            }
            if !self.release_finished(None) || !seal_now {
                break;
            }
        }
    }

    /// `drain`, and wait for `queues` and for a release on another thread that stands until `until`.
    /// Uses non-blocking lease acquisition bounded by `until` so callers holding locks (such as
    /// upload-slot OOM recovery) never stall past their deadline waiting on another thread's submit.
    unsafe fn flush<S: Into<QueueSnapshot>>(&self, queues: impl Fn() -> S, until: Instant) {
        self.flush_with_hook_and_deadline(queues, until, None, |_| {});
    }

    /// Bounded variant of [`Self::flush`] whose waits (including `release_finished` waiting on
    /// another thread's `STANDS` release) never extend past `hard_deadline`.
    unsafe fn flush_bounded<S: Into<QueueSnapshot>>(
        &self,
        queues: impl Fn() -> S,
        until: Instant,
        hard_deadline: Instant,
    ) {
        self.flush_with_hook_and_deadline(queues, until, Some(hard_deadline), |_| {});
    }

    #[cfg(test)]
    unsafe fn flush_with_hook<S: Into<QueueSnapshot>>(
        &self,
        queues: impl Fn() -> S,
        until: Instant,
        after_try_seal: impl FnMut(SealOutcome),
    ) {
        self.flush_with_hook_and_deadline(queues, until, None, after_try_seal);
    }

    unsafe fn flush_with_hook_and_deadline<S: Into<QueueSnapshot>>(
        &self,
        queues: impl Fn() -> S,
        until: Instant,
        hard_deadline: Option<Instant>,
        mut after_try_seal: impl FnMut(SealOutcome),
    ) {
        let effective_until = hard_deadline.map_or(until, |dl| until.min(dl));
        self.release_finished_bounded(Some(effective_until), hard_deadline);
        loop {
            if hard_deadline.is_some_and(|dl| Instant::now() >= dl) {
                break;
            }
            let mut tries = 0u32;
            let mut failed = false;
            let marks: Vec<(ID3D12Fence, u64)> = loop {
                if hard_deadline.is_some_and(|dl| Instant::now() >= dl) {
                    break Vec::new();
                }
                let outcome = self.try_seal(&queues, true);
                after_try_seal(outcome);
                if outcome == SealOutcome::Failed {
                    failed = true;
                }
                let left = effective_until.saturating_duration_since(Instant::now());
                if matches!(outcome, SealOutcome::Busy | SealOutcome::Pending) && !left.is_zero() {
                    tries = tries.saturating_add(1);
                    if tries <= 16 {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(left.min(Duration::from_millis(1)));
                    }
                    continue;
                }
                let held = self.held.lock().unwrap();
                let left = effective_until.saturating_duration_since(Instant::now());
                if left.is_zero() || failed {
                    break held.sealed.iter().flat_map(|b| b.marks.iter().cloned()).collect();
                }
                if held.sealing {
                    // (another thread is closing a batch: wait up to `effective_until`, then retry)
                    drop(self.ended.wait_timeout(held, left).unwrap());
                    continue;
                }
                // If `try_seal` saw `InProgress` and the other seal finished before we locked `held`,
                // retry so objects still in `open` are not left unsealed.
                if outcome == SealOutcome::InProgress && !held.open.is_empty() {
                    continue;
                }
                break held.sealed.iter().flat_map(|b| b.marks.iter().cloned()).collect();
            };
            while !marks.iter().all(|(f, v)| super::real::fence_completed(f) >= *v) && Instant::now() < effective_until {
                std::thread::sleep(Duration::from_millis(1));
            }
            self.release_finished_bounded(Some(effective_until), hard_deadline);
            if failed || Instant::now() >= effective_until {
                break;
            }
            let held = self.held.lock().unwrap();
            if held.open.is_empty() && held.sealed.is_empty() && !held.sealing {
                break;
            }
        }
    }

    /// One `ucl-late-seal` tick: try to close the open batch without blocking on any busy queue
    /// submit lease (`Busy` retries on the next tick), record consecutive `Busy` streak telemetry,
    /// and always drain recycled resources.
    unsafe fn seal_tick_with<S: Into<QueueSnapshot>>(
        &self,
        queues: &impl Fn() -> S,
        mut drain_recycled: impl FnMut(),
    ) -> SealOutcome {
        let outcome = if !self.held.lock().unwrap().open.is_empty() {
            self.try_seal(queues, false)
        } else {
            SealOutcome::NotDue
        };
        self.seal_busy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .record(outcome, Instant::now());
        drain_recycled();
        outcome
    }

    fn take_seal_busy_status_line(&self, now: Instant) -> Option<String> {
        self.seal_busy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_status_line(now)
    }

    /// The two threads. One releases what the queues are past. The other closes the batches
    /// without blocking on a busy queue submit lease (`try_seal`, retrying on the next tick), so
    /// a queue blocked in the driver never stalls `vram::drain_recycled()` or leaves `sealing`
    /// wedged; and a release standing in the driver never holds back the seal thread.
    fn run<S: Into<QueueSnapshot>>(&'static self, queues: impl Fn() -> S + Send + 'static) {
        self.run_with(queues, || unsafe {
            super::vram::drain_recycled();
            super::depth_uav::sweep_retained();
        });
    }

    fn run_with<S: Into<QueueSnapshot>>(
        &'static self,
        queues: impl Fn() -> S + Send + 'static,
        mut drain_recycled: impl FnMut() + Send + 'static,
    ) {
        let _ = std::thread::Builder::new().name("ucl-late-release".into()).spawn(move || {
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-late-release");
            loop {
                std::thread::sleep(TICK);
                #[cfg(test)]
                if PAUSE_RELEASE_THREAD.load(Ordering::SeqCst) {
                    continue;
                }
                unsafe { self.release_finished(None) };
            }
        });
        let _ = std::thread::Builder::new().name("ucl-late-seal".into()).spawn(move || {
            crate::hle::thread_priority::boost_xcl_frame_thread("ucl-late-seal");
            loop {
                std::thread::sleep(TICK);
                unsafe {
                    let _ = self.seal_tick_with(&queues, &mut drain_recycled);
                }
            }
        });
    }
}

#[cfg(test)]
static PAUSE_RELEASE_THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(super) struct PauseReleaseThreadGuard;

#[cfg(test)]
impl PauseReleaseThreadGuard {
    pub(super) fn enter() -> Self {
        PAUSE_RELEASE_THREAD.store(true, Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for PauseReleaseThreadGuard {
    fn drop(&mut self) {
        PAUSE_RELEASE_THREAD.store(false, Ordering::SeqCst);
    }
}

/// Log each release that has not returned for 2 s, once, while it stands, and any retiring queue
/// standing in `Preparing` for 2 s with the held stage, bytes, and queue. For the watch thread
/// (`watch`): nothing here asks the driver, whose lock such a release can hold.
pub(super) fn say_standing() {
    let stand: Vec<String> = {
        let Ok(mut held) = LATE.held.try_lock() else { return };
        let mut out: Vec<String> = held
            .releasing
            .iter_mut()
            .filter(|r| !r.said && r.since.elapsed() >= STALL_LOG_AFTER)
            .map(|r| {
                r.said = true;
                format!("a release ({}) has not returned for {} ms and still stands in the driver", r.what(), r.since.elapsed().as_millis())
            })
            .collect();
        let stall_due = held
            .stall
            .as_ref()
            .filter(|s| !s.logged && (s.failed || s.since.elapsed() >= STALL_LOG_AFTER))
            .map(|s| (s.failed, s.queue, s.since.elapsed()));
        if let Some((failed, queue, stood)) = stall_due {
            let (stage, bytes, count) = held.stall_summary();
            if let Some(s) = held.stall.as_mut() {
                s.logged = true;
            }
            out.push(format_stall_note(stage, bytes, count, queue, failed, stood));
        }
        out
    };
    // (logged with the lock released: every Release, and the thread that publishes fence values, needs it)
    stand.into_iter().for_each(|s| say(Some(s)));
}

/// Remove cached state for a retired queue before its final owner can be released. Sealed
/// batches own their fence clones, so they remain gated. The removed fence drops unlocked.
pub(super) fn forget_queue(id: super::present::QueueId) {
    let gone = LATE.held.lock().unwrap().fences.remove(&id.raw());
    drop(gone);
}

/// Whether last releases are held (`UCL_LATE_RELEASE=0` turns it off).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("UCL_LATE_RELEASE").is_ok_and(|v| v.trim() == "0"))
}

/// 2-second status line reporting `ucl-late-seal` consecutive `Busy` streaks and duration, or
/// `None` when late release is disabled or no seal / `Busy` tick occurred in this window.
pub fn seal_busy_status_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    LATE.take_seal_busy_status_line(Instant::now())
}

/// how long a last `Release` itself waits for queues with nothing to do to say so
const IDLE_WAIT: Duration = Duration::from_micros(300);
/// how long queues that had work then are taken to have some: the next releases leave theirs to the
/// thread at once (a title that streams releases many at a time, each with a `Signal` on every queue
/// and `IDLE_WAIT` of its own)
const BUSY_FOR: Duration = Duration::from_millis(5);

/// Whether queues that were found busy are still taken to be.
#[derive(Default)]
struct Busy(Mutex<Option<Instant>>);

impl Busy {
    fn is(&self, now: Instant) -> bool {
        self.0.lock().unwrap().is_some_and(|until| now < until)
    }

    fn found(&self, now: Instant) {
        *self.0.lock().unwrap() = Some(now + BUSY_FOR);
    }
}

thread_local! {
    static IN_LIST_RESET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Set while this thread is inside a native command list `Reset`. D3D12Core holds its allocator/list
/// lock there and may release objects (DRED's breadcrumb buffer) into `hold`; a look at the queues
/// would take a queue's submit lease, which a thread waiting on that same lock holds. Releases made
/// there are left to the late-release thread.
pub(super) struct InListReset(bool);

impl InListReset {
    pub(super) fn enter() -> Self {
        Self(IN_LIST_RESET.with(|c| c.replace(true)))
    }
}

impl Drop for InListReset {
    fn drop(&mut self) {
        IN_LIST_RESET.with(|c| c.set(self.0));
    }
}

pub(super) fn in_list_reset() -> bool {
    IN_LIST_RESET.with(|c| c.get())
}

/// Whether `hold` leaves the release to the thread without a look at the queues.
fn leaves_to_thread(pinned: bool, queues_busy: bool, in_list_reset: bool) -> bool {
    !pinned || queues_busy || in_list_reset
}

/// `res` (an adopted resource) holds one reference that is now this module's. With `pinned` (it may
/// be over pages that are freed next) and no work in flight it goes before this returns (the queues
/// pass a fence value at once): a title that frees the memory under a resource right after its last
/// `Release` finds it unpinned, as before. Otherwise the thread here lets it go – the driver takes
/// ~100 us to end a texture, and a title ends thousands of them when it changes places. Nothing but
/// `res` goes on the calling thread (others, finished as well, may take long), and not even that
/// while another release stands in the driver.
pub unsafe fn hold(res: usize, pinned: bool) {
    hold_resource_with_backing(res, pinned, None, None);
}

/// Hold an adopted resource `res` together with its optional unadopted UCL-owned backing resource
/// (e.g. a materialized deferred texture) as a single retirement item. Bytes for both stay counted
/// until final disposal returns after Stage 1 (and Stage 2 when shared-heap views were nulled).
pub unsafe fn hold_resource_with_backing(
    res: usize,
    pinned: bool,
    committed_default: Option<(usize, u64)>,
    backing: Option<(ID3D12Resource, usize, u64)>,
) {
    let (backing_raw, backing_charge) = match backing {
        Some((r, dev, bytes)) => (Some(r.into_raw() as usize), (dev, bytes)),
        None => (None, (0, 0)),
    };
    let charges = [committed_default.unwrap_or((0, 0)), backing_charge];
    if let Some(looked) = LATE.hold_entry(res, backing_raw, pinned, charges, known_queues) {
        static N: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        let n = N[0].fetch_add(1, Ordering::Relaxed) + 1;
        let left = N[1].fetch_add(!looked as u64, Ordering::Relaxed) + !looked as u64;
        if n.is_power_of_two() && n >= 1024 {
            crate::xlog_info!("D3D12.X: {n} last releases left to the thread so far, {left} of them without a look at the queues");
        }
    }
    // (also with `res` gone: others may have been found finished)
    start_thread();
}

/// Threads of their own let the held ones go: the title may release a resource and then wait
/// for its memory without another submit (an imported heap pins the pages under its resources –
/// unmapping them stood still while one was held "until the next submit").
fn start_thread() {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| LATE.run(known_queues));
}

fn release_pipeline_now(p: usize) {
    // Un-adopted UCL-owned pipelines do not go through `pso_release`; clear their DRED label
    // and live-PSO record right before their sole Release. Adopted pipelines (including shared
    // `local-compute.plib` compute passes) clear both only on their final `pso_release`
    // (`forget_pso`), never on a non-final drop while another owner still holds the pointer.
    if !unsafe { super::real::is_adopted(p as *mut c_void) } {
        super::dred::forget_pso(p);
        super::real::forget_live_pso(p);
    }
    super::pso_async::release(p);
}

/// A pipeline state UCL owns (raw pointer, 0 = none) is let go: the compute pass of a two-pass
/// pipeline, the real pipeline behind a title's stand-in. Lists in flight may bind it (the title
/// released its own pipeline, not UCL's, and D3D12 asks that a pipeline outlives the work that
/// runs it), so it is released as a resource's last reference is: once every queue is past a
/// fence value signalled after this. `UCL_LATE_RELEASE=0`: now.
pub fn hold_pipeline(p: usize) {
    if p == 0 {
        return;
    }
    if !enabled() {
        return release_pipeline_now(p);
    }
    LATE.push(Dead::Pipeline(p));
    start_thread();
}

/// A heap UCL owns that reserved resources mapped tiles of (`vram`'s page pools) is let go: a
/// resource the title released maps them until it goes here, and work queued before still reads
/// them – with the heap gone under that work the GPU faults. So it goes as such a resource does,
/// and not before those held earlier: once every queue is past a fence value signalled after this.
/// `UCL_LATE_RELEASE=0`: now.
pub fn hold_heap_with_bytes(heap: ID3D12Heap, dev: usize, bytes: u64) {
    if !enabled() {
        return drop(heap);
    }
    LATE.push_bytes(Dead::Heap(heap.into_raw() as usize), dev, bytes);
    start_thread();
}

/// A target superseded by a newer placement over its pages (`placements`) leaves the shared pages
/// once every queue is past a fence value signalled after this: work submitted before may still
/// draw to it or read it. `UCL_LATE_RELEASE=0`: now.
pub fn hold_unmap(res: ID3D12Resource) {
    if !enabled() {
        unsafe { super::placements::unmap_if_superseded(&res) };
        return drop(res);
    }
    LATE.push(Dead::Unmap(res.into_raw() as usize));
    start_thread();
}

/// Snapshot of the queues UCL knows of: the title's active queues and retiring fence marks
/// (non-blocking, so callers holding locks never block on a preparing retirement), plus the
/// tile-mapping queue and the upload queues.
fn known_queues() -> QueueSnapshot {
    match super::present::try_queue_completion_snapshot() {
        super::present::QueueCompletionTry::Ready { mut active, retiring } => {
            active.extend(super::sparse::queue());
            active.extend(super::title_textures::upload_queues());
            QueueSnapshot::Ready { active, retiring }
        }
        super::present::QueueCompletionTry::Pending => {
            QueueSnapshot::Pending(super::present::blocking_retiring_queue().map(|(id, _)| id))
        }
        super::present::QueueCompletionTry::Failed => {
            QueueSnapshot::Failed(super::present::blocking_retiring_queue().map(|(id, _)| id))
        }
    }
}

/// Maximum video-memory bytes allowed to sit queued in `late_release` (`UCL_LATE_RELEASE_CAP_MB`,
/// default 128 MiB; 0 disables the cap). When exceeded by a GPU-finished `let_go_with_bytes` call,
/// the object is dropped synchronously on the caller instead of piling up unboundedly on the
/// single `ucl-late-release` worker thread.
fn late_release_cap_bytes() -> u64 {
    static CAP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("UCL_LATE_RELEASE_CAP_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(128)
            .saturating_mul(1 << 20)
    })
}

/// Pure cap check for `let_go_with_bytes`: returns `true` when queuing `bytes` would push total
/// `late_release` bytes (`held + let_go`) past `cap` (with `cap > 0`).
pub(super) const fn let_go_exceeds_cap(held_bytes: u64, let_go_bytes: u64, add_bytes: u64, cap: u64) -> bool {
    cap > 0 && held_bytes.saturating_add(let_go_bytes).saturating_add(add_bytes) > cap
}

/// Like `let_go`, but bounded by `UCL_LATE_RELEASE_CAP_MB` (default 128 MiB): because the GPU is
/// already done with `what`, drop it synchronously if `late_release` already holds too much VRAM
/// for `dev` so transient buffer churn cannot accumulate gigabytes on the release thread.
pub(super) fn let_go_with_bytes<T: Send + 'static>(kind: &'static str, what: T, dev: usize, bytes: u64) {
    if !enabled() {
        return drop(what);
    }
    let cap = late_release_cap_bytes();
    if dev != 0 && cap > 0 {
        let held = held_bytes_for(dev);
        let let_go_queued = super::real::committed_default_bytes_for(dev, super::real::CommittedOwner::LetGo);
        if let_go_exceeds_cap(held, let_go_queued, bytes, cap) {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                crate::xlog_info!(
                    "D3D12.X: late_release cap ({} MiB) reached (held {} MiB, let_go {} MiB): dropping {kind} ({} MiB) synchronously (#{n})",
                    cap >> 20,
                    held >> 20,
                    let_go_queued >> 20,
                    bytes >> 20,
                );
            }
            drop(what);
            return;
        }
    }
    let_go(kind, what);
}

/// UCL is done with `what` (`kind`, for the log) and so is the GPU: the thread here drops it, not the
/// caller (a title thread, or the one that publishes the title's fence values).
/// `UCL_LATE_RELEASE=0`: now.
pub(super) fn let_go<T: Send + 'static>(kind: &'static str, what: T) {
    if !enabled() {
        return drop(what);
    }
    let what: Box<Box<dyn Send>> = Box::new(Box::new(what));
    let dead = Dead::Object(Box::into_raw(what) as usize, kind);
    let mut held = LATE.held.lock().unwrap();
    held.push_finished(dead);
    drop(held);
    start_thread();
}

/// Release already-finished items (such as `Dead::Object` wrappers) without sealing pending items.
#[cfg(test)]
pub(super) unsafe fn release_finished_for_test() {
    LATE.release_finished(None);
}

/// Video-memory bytes currently held by `late_release` for `device` (waiting on fences, queued to
/// release, or currently inside driver `Release`).
pub(super) fn held_bytes_for(device: usize) -> u64 {
    if device == 0 {
        return 0;
    }
    LATE.held.lock().unwrap().bytes_by_dev.get(&device).copied().unwrap_or(0)
}

#[cfg(test)]
pub(super) fn held_empty_for_test() -> bool {
    LATE.held.lock().unwrap().is_empty()
}

/// Release everything every queue UCL knows of is past, on this thread, for a caller that needs it
/// gone. One of these that another thread has in hand is gone too when this returns, unless it stands
/// there (`STANDS`); what a title's own Release is ending elsewhere is not waited for.
pub unsafe fn drain_known(seal_now: bool) {
    super::vram::drain_recycled();
    super::depth_uav::sweep_retained();
    if LATE.held.lock().unwrap().is_empty() {
        return;
    }
    LATE.drain(known_queues, seal_now);
    super::vram::drain_recycled();
    super::depth_uav::sweep_retained();
}

/// Unpin tiles, notify resource-tracking tables, release (or recycle) the adopted resource `res`,
/// and then drop any attached unadopted backing resource strictly after `res`.
unsafe fn dispose_resource_final(res: usize, backing: Option<usize>) {
    // A placed buffer's tiles stay pinned until here: the held object maps them, and work
    // queued before its release reads them through it. Unpinned right before the object goes
    // (the queues are past that work), not after: then another thread could have made a
    // buffer at the same address, whose tiles this would unpin. (`forget_buffer` takes no
    // lock of this module's and does not wait for the sparse state's.)
    super::sparse::forget_buffer(res);
    super::vram::forget_committed_texture(res);
    super::vram::forget_retiring_arena_user(res);
    super::placements::gone(res);
    super::small_tex::gone(res);
    super::barrier_groups::forget(res);
    super::real::forget_late_release_uma_buffer(res);
    if !super::vram::recycle_ready(res) {
        let scratch = super::real::dispatch_chain::scratch_gone_before(res);
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::real::orig_fn(res as *mut c_void, 2));
        f(res as *mut c_void);
        if let Some(bytes) = scratch {
            super::real::dispatch_chain::scratch_gone_after(bytes);
        }
    }
    if let Some(b) = backing {
        drop(ID3D12Resource::from_raw(b as *mut c_void));
    }
}

/// Seal any open releases, wait up to `timeout` for all sealed queue fences to finish (and for a
/// release on another thread), and release every completed batch immediately. Used only on OOM
/// recovery paths so freed heaps actually return to the driver before retrying `CreateHeap`.
pub unsafe fn flush_wait(timeout: Duration) {
    super::vram::drain_recycled();
    super::depth_uav::sweep_retained();
    if LATE.held.lock().unwrap().is_empty() {
        return;
    }
    LATE.flush(known_queues, Instant::now() + timeout);
    super::vram::drain_recycled();
    super::depth_uav::sweep_retained();
}

/// Hard-deadline variant of [`flush_wait`] for latency-capped paths such as `local-only` VRAM
/// pressure reclaim: never waits past `hard_deadline` (including on another thread's in-flight
/// `STANDS` release) and returns immediately if `hard_deadline` has already elapsed.
pub unsafe fn flush_wait_bounded(timeout: Duration, hard_deadline: Instant) {
    if Instant::now() >= hard_deadline {
        return;
    }
    super::vram::drain_recycled();
    super::depth_uav::sweep_retained();
    let now = Instant::now();
    if now >= hard_deadline || LATE.held.lock().unwrap().is_empty() {
        return;
    }
    let until = now.checked_add(timeout).map_or(hard_deadline, |t| t.min(hard_deadline));
    LATE.flush_bounded(known_queues, until, hard_deadline);
    if Instant::now() < hard_deadline {
        super::vram::drain_recycled();
        super::depth_uav::sweep_retained();
    }
}

#[cfg(test)]
mod tests;

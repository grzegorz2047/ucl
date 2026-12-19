//! Diagnostic (`UCL_ACTIVITY`, and `pso_async`'s pipeline line): the time the title's threads
//! spend in some of UCL's calls while it loads, summed over the threads.
//!
//! With `UCL_LOOK_STATS=2` also the calls a frame is made of on the thread that makes the title's
//! submits (its submits, presents and waits), and every call counted on that thread apart: what
//! it does in a frame besides submitting, added up.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub enum Call {
    PlacedTexture,
    PlacedBuffer,
    PhysicalPages,
    Memory,
    Pipeline,
    /// a bind's wait for a pipeline still being built (`pso_async::resolve_wait`)
    PipelineWait,
    /// the title's ExecuteCommandLists, whole (`submit_cost::done`; `UCL_LOOK_STATS=2` only, as
    /// the ones below)
    Submit,
    /// PresentX, or a present of the fallback's at a console method
    Present,
    /// a present's wait for the copy of the frame before (this one and the parts below run
    /// inside `Present`, or inside `Submit` when the fallback presents on a submission)
    PresentCopyWait,
    /// a present's wait for the one before it (`PresentX`'s lock and the presenter's)
    PresentLockWait,
    /// a present's copy (or composite) of the frame, recorded and submitted
    PresentRecord,
    /// the swap chain's Present (DXGI holds it while the frames before it are queued)
    PresentSwap,
    /// a present's wait for the copy of a frame dump (`UCL_FRAME_DUMP`, `UCL_DUMP_TARGETS`)
    PresentDumpWait,
    WaitFrameEvent,
    /// the title's blocking waits for a fence (SetEventOnCompletion without an event)
    FenceWait,
    /// copies back landed for the title's look at a fence (`sparse::settle_readbacks_within`)
    FenceSettle,
    /// draw recording on command lists (`DrawInstanced`, `DrawIndexedInstanced`, `DrawIndexedX`,
    /// `DispatchMesh`, non-dispatch `ExecuteIndirect`)
    DrawRecord,
    /// compute dispatch recording (`Dispatch`, `DispatchX`, dispatch `ExecuteIndirect`)
    DispatchRecord,
    /// root signatures/arguments, pipeline state, descriptor heaps, IA buffers, render targets
    BindState,
    /// device view creation and descriptor copies
    ViewDescriptor,
    /// GPU-view tile asks (`gpu_view_demand::want`; sub-timer, may nest inside draw/dispatch/bind/view/copy)
    ViewWant,
    /// resource barriers, UAV barriers, and console cache/pipeline flushes
    ListBarrier,
    /// copies, fills, clears, resolves, and bottom-of-pipe writes
    ListCopy,
    /// command list Close/Reset and command allocator Reset
    ListLifecycle,
}

pub const CALLS: [(Call, &str); 24] = [
    (Call::PlacedTexture, "placed textures"),
    (Call::PlacedBuffer, "placed buffers"),
    (Call::PhysicalPages, "physical page calls"),
    (Call::Memory, "memory calls"),
    (Call::Pipeline, "pipelines"),
    (Call::PipelineWait, "waits for pipelines being built"),
    (Call::Submit, "ExecuteCommandLists"),
    (Call::Present, "presents"),
    (Call::PresentCopyWait, "waits of a present for the last frame's copy"),
    (Call::PresentLockWait, "waits of a present for the one before"),
    (Call::PresentRecord, "copies of a present recorded and submitted"),
    (Call::PresentSwap, "swap chain Presents"),
    (Call::PresentDumpWait, "waits of a present for a frame dump's copy"),
    (Call::WaitFrameEvent, "WaitFrameEventX"),
    (Call::FenceWait, "blocking fence waits"),
    (Call::FenceSettle, "copies back settled at fence looks"),
    (Call::DrawRecord, "draw recording"),
    (Call::DispatchRecord, "dispatch recording"),
    (Call::BindState, "state and root bindings"),
    (Call::ViewDescriptor, "view and descriptor calls"),
    (Call::ViewWant, "GPU-view tile asks"),
    (Call::ListBarrier, "barriers and flushes"),
    (Call::ListCopy, "copies, clears, and memory ops"),
    (Call::ListLifecycle, "list close and reset"),
];

/// Calls that nest inside another timed call and must not be added into the submitting thread's
/// non-overlapping completed-call total.
pub const fn is_sub_call(call: Call) -> bool {
    matches!(
        call,
        Call::PresentCopyWait
            | Call::PresentLockWait
            | Call::PresentRecord
            | Call::PresentSwap
            | Call::PresentDumpWait
            | Call::PipelineWait
            | Call::ViewWant
    )
}

/// Coherent single-writer `(count, ns)` counter pair protected by a seqlock generation
/// (odd while updating, even when quiescent). Safe for `ON_SUBMITTER` because `SUBMITTER`
/// latches at most one thread ID via `compare_exchange(0, tid)` for the process lifetime.
#[repr(align(64))]
struct CounterPair {
    seq: AtomicU64,
    count: AtomicU64,
    ns: AtomicU64,
}

impl CounterPair {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            count: AtomicU64::new(0),
            ns: AtomicU64::new(0),
        }
    }

    fn add_single_writer(&self, ns: u64) {
        let g = self.seq.load(Ordering::Relaxed);
        self.seq.store(g.wrapping_add(1), Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Release);
        self.count.store(self.count.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
        self.ns.store(self.ns.load(Ordering::Relaxed).saturating_add(ns), Ordering::Relaxed);
        self.seq.store(g.wrapping_add(2), Ordering::Release);
    }

    fn load_coherent(&self) -> (u64, u64) {
        loop {
            let g1 = self.seq.load(Ordering::Acquire);
            if g1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let count = self.count.load(Ordering::Relaxed);
            let ns = self.ns.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let g2 = self.seq.load(Ordering::Relaxed);
            if g1 == g2 {
                return (count, ns / 1000);
            }
            std::hint::spin_loop();
        }
    }
}

#[repr(align(64))]
struct PaddedCost([AtomicU64; 2]);

impl PaddedCost {
    const fn new() -> Self {
        Self([AtomicU64::new(0), AtomicU64::new(0)])
    }
}

/// calls, nanoseconds (sub-µs calls accumulate without per-call truncation; exposed as µs).
/// Padded to 64-byte cache lines to eliminate multi-thread false sharing across adjacent slots.
static COST: [PaddedCost; CALLS.len()] = [const { PaddedCost::new() }; CALLS.len()];
/// the same on the submitting thread (`SUBMITTER`), read coherently via `CounterPair`'s seqlock
static ON_SUBMITTER: [CounterPair; CALLS.len()] = [const { CounterPair::new() }; CALLS.len()];
/// the thread that makes the title's submits (0: none seen, or `UCL_LOOK_STATS` is not 2)
static SUBMITTER: AtomicU32 = AtomicU32::new(0);

/// Counts the call it stands in when it goes.
pub struct Timer {
    pub call: Call,
    start: Instant,
}

pub fn time(call: Call) -> Timer {
    Timer { call, start: Instant::now() }
}

/// Times `call` only when `on` is true (zero clock, TLS, or atomic overhead when false).
#[inline]
pub fn time_if(on: bool, call: Call) -> Option<Timer> {
    on.then(|| time(call))
}

impl Drop for Timer {
    fn drop(&mut self) {
        add(self.call, self.start.elapsed());
    }
}

fn this_thread() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// A call that took `d`.
pub fn add(call: Call, d: Duration) {
    let ns = d.as_nanos().min(u64::MAX as u128) as u64;
    let idx = call as usize;
    let c = &COST[idx].0;
    c[0].fetch_add(1, Ordering::Relaxed);
    c[1].fetch_add(ns, Ordering::Relaxed);
    let s = SUBMITTER.load(Ordering::Acquire);
    if s != 0 && s == this_thread() {
        ON_SUBMITTER[idx].add_single_writer(ns);
    }
}

/// The calling thread made one of the title's submits: the first thread to is the submitting
/// thread from then on (a retail title's world made every submit and present on one thread).
/// Called with `UCL_LOOK_STATS=2` only.
pub fn note_submitter() {
    let _ = SUBMITTER.compare_exchange(0, this_thread(), Ordering::AcqRel, Ordering::Acquire);
}

/// (calls, microseconds) so far, in the order of `CALLS`.
pub fn totals() -> [(u64, u64); CALLS.len()] {
    std::array::from_fn(|k| (COST[k].0[0].load(Ordering::Relaxed), COST[k].0[1].load(Ordering::Relaxed) / 1000))
}

/// Coherent `(calls, microseconds)` snapshot of the submitting thread, in the order of `CALLS`.
pub fn submitter_totals() -> [(u64, u64); CALLS.len()] {
    std::array::from_fn(|k| ON_SUBMITTER[k].load_coherent())
}

/// Formats per-category `(calls, ms)` deltas across all threads since `before`, retaining any
/// category with a nonzero count **or** duration delta so multi-writer snapshots never drop
/// completed duration when count and duration are observed on separate ticks.
pub fn all_threads_summary_parts(now: &[(u64, u64)], before: &[(u64, u64)]) -> Vec<String> {
    CALLS
        .iter()
        .zip(now.iter().zip(before))
        .filter_map(|(c, (n, o))| {
            let dc = n.0.saturating_sub(o.0);
            let dus = n.1.saturating_sub(o.1);
            if dc == 0 && dus == 0 {
                return None;
            }
            Some(format!("{dc} {} in {} ms", c.1, dus / 1000))
        })
        .collect()
}

/// Formats durations of submitting-thread calls **completed** since `before` alongside the
/// sample's elapsed `window_ms`. Summing only top-level calls avoids double-counting nested
/// sub-timers (`is_sub_call`). Because a call's full duration is published when it completes, a
/// call that started before the window and finished inside it can make the completed total exceed
/// `window_ms`; accordingly no in-window "untimed" remainder is claimed. Any nonzero duration
/// delta is accounted even if its count delta is zero.
pub fn submitter_summary_line(now: &[(u64, u64)], before: &[(u64, u64)], window_ms: u64) -> Option<String> {
    let mut parts = Vec::new();
    let mut completed_us = 0u64;
    for (c, (n, o)) in CALLS.iter().zip(now.iter().zip(before)) {
        let dc = n.0.saturating_sub(o.0);
        let dus = n.1.saturating_sub(o.1);
        if dc == 0 && dus == 0 {
            continue;
        }
        if !is_sub_call(c.0) {
            completed_us = completed_us.saturating_add(dus);
        }
        parts.push(format!("{dc} {} in {} ms", c.1, dus / 1000));
    }
    if parts.is_empty() {
        return None;
    }
    let completed_ms = completed_us / 1000;
    Some(format!("{}; completed {completed_ms} ms (window {window_ms} ms)", parts.join(", ")))
}

#[cfg(test)]
mod tests;

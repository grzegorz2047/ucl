//! Three-tier priority queue for the background whole-PSO workers (`ucl-pso-whole-fast` and
//! `ucl-pso-whole`).
//!
//! - Tier 0 (`Fast`): cached driver blobs or small programs (`< huge_pso_bytes()`), served FIFO
//!   on the dedicated `ucl-pso-whole-fast` worker so fast loads never wait behind a long cold
//!   compile in flight on `ucl-pso-whole`.
//! - Tier 1 (`Shrunk`): uncached large chains whose `shrunk_hits > 0`, served highest count first
//!   with FIFO tie-breaking on `ucl-pso-whole`. Counts are sampled dynamically on each pop so hits
//!   recorded after enqueue promote a queued chain immediately.
//! - Tier 2 (`Speculative`): uncached large chains with `shrunk_hits == 0`, served FIFO last on
//!   `ucl-pso-whole`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

pub(super) type WholeJob = Box<dyn FnOnce() + Send + 'static>;
pub(super) type FastProbe = Box<dyn FnOnce() -> bool + Send + 'static>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WholeTier {
    /// Tier 0: cached driver blob or small program (`< huge_pso_bytes()`).
    Fast,
    /// Tier 1: uncached large chain with `shrunk_hits > 0` (actively dropping/truncating dispatches).
    Shrunk,
    /// Tier 2: uncached large chain with `shrunk_hits == 0` (speculative background build).
    Speculative,
}

pub(super) struct WholeEntry {
    pub(super) fast: bool,
    pub(super) probe_fast: Option<FastProbe>,
    pub(super) shrunk_hits: Arc<AtomicU32>,
    pub(super) job: WholeJob,
}

struct IncomingEntry {
    seq: u64,
    probe_fast: FastProbe,
    shrunk_hits: Arc<AtomicU32>,
    job: WholeJob,
}

struct FastEntry {
    seq: u64,
    shrunk_hits: Arc<AtomicU32>,
    job: WholeJob,
}

struct SlowEntry {
    seq: u64,
    shrunk_hits: Arc<AtomicU32>,
    job: WholeJob,
}

#[derive(Default)]
struct WholeQueueState {
    next_seq: u64,
    incoming: VecDeque<IncomingEntry>,
    tier0: Vec<FastEntry>,
    slow: Vec<SlowEntry>,
    probing: usize,
    closed: bool,
}

impl WholeQueueState {
    fn pop_tier0(&mut self) -> Option<WholeJob> {
        if self.tier0.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_hits = self.tier0[0].shrunk_hits.load(Ordering::Acquire);
        let mut best_seq = self.tier0[0].seq;
        for (idx, entry) in self.tier0.iter().enumerate().skip(1) {
            let hits = entry.shrunk_hits.load(Ordering::Acquire);
            if hits > best_hits || (hits == best_hits && entry.seq < best_seq) {
                best_idx = idx;
                best_hits = hits;
                best_seq = entry.seq;
            }
        }
        Some(self.tier0.swap_remove(best_idx).job)
    }

    fn pop_slow_only(&mut self) -> Option<(WholeJob, WholeTier)> {
        if self.slow.is_empty() {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_hits = self.slow[0].shrunk_hits.load(Ordering::Acquire);
        let mut best_seq = self.slow[0].seq;
        for (idx, entry) in self.slow.iter().enumerate().skip(1) {
            let hits = entry.shrunk_hits.load(Ordering::Acquire);
            if hits > best_hits || (hits == best_hits && entry.seq < best_seq) {
                best_idx = idx;
                best_hits = hits;
                best_seq = entry.seq;
            }
        }
        let tier = if best_hits > 0 { WholeTier::Shrunk } else { WholeTier::Speculative };
        Some((self.slow.swap_remove(best_idx).job, tier))
    }

    fn pop_classified(&mut self) -> Option<(WholeJob, WholeTier)> {
        if let Some(job) = self.pop_tier0() {
            return Some((job, WholeTier::Fast));
        }
        self.pop_slow_only()
    }
}

pub(super) struct WholeQueue {
    state: Mutex<WholeQueueState>,
    cv: Condvar,
}

impl WholeQueue {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(WholeQueueState::default()),
            cv: Condvar::new(),
        }
    }

    /// Enqueue `entry` without blocking on any cache probe or disk I/O.
    /// Returns `false` if the queue has been closed.
    pub(super) fn push(&self, entry: WholeEntry) -> bool {
        let WholeEntry { fast, probe_fast, shrunk_hits, job } = entry;
        if fast {
            drop(probe_fast);
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                drop(state);
                drop((shrunk_hits, job));
                return false;
            }
            let seq = state.next_seq;
            state.next_seq = state.next_seq.wrapping_add(1);
            state.tier0.push(FastEntry { seq, shrunk_hits, job });
            self.cv.notify_all();
            return true;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            drop(state);
            drop((probe_fast, shrunk_hits, job));
            return false;
        }
        let seq = state.next_seq;
        state.next_seq = state.next_seq.wrapping_add(1);
        match probe_fast {
            Some(probe_fast) => state.incoming.push_back(IncomingEntry {
                seq,
                probe_fast,
                shrunk_hits,
                job,
            }),
            None => state.slow.push(SlowEntry { seq, shrunk_hits, job }),
        }
        self.cv.notify_all();
        true
    }

    fn classify_incoming<'a>(
        &'a self,
        mut state: MutexGuard<'a, WholeQueueState>,
    ) -> MutexGuard<'a, WholeQueueState> {
        let incoming = std::mem::take(&mut state.incoming);
        state.probing += 1;
        drop(state);
        let mut fast = Vec::new();
        let mut slow = Vec::new();
        for IncomingEntry { seq, probe_fast, shrunk_hits, job } in incoming {
            let is_fast = std::panic::catch_unwind(std::panic::AssertUnwindSafe(probe_fast))
                .unwrap_or(false);
            if is_fast {
                fast.push(FastEntry { seq, shrunk_hits, job });
            } else {
                slow.push(SlowEntry { seq, shrunk_hits, job });
            }
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.probing -= 1;
        let pushed_any = !fast.is_empty() || !slow.is_empty();
        state.tier0.extend(fast);
        state.slow.extend(slow);
        if pushed_any || (state.closed && state.probing == 0 && state.incoming.is_empty()) {
            self.cv.notify_all();
        }
        state
    }

    /// Dedicated Tier-0 fast-lane pop (`ucl-pso-whole-fast`): classifies newly arrived entries
    /// outside the queue lock (waking `pop_slow` when any land in Tier 1/2), and pops only Tier-0
    /// (`Fast`) jobs so fast loads can never block behind a long cold compile on `ucl-pso-whole`.
    pub(super) fn pop_fast(&self) -> Option<WholeJob> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if !state.incoming.is_empty() {
                state = self.classify_incoming(state);
                continue;
            }
            if let Some(job) = state.pop_tier0() {
                return Some(job);
            }
            if state.closed && state.probing == 0 {
                return None;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Dedicated Tier-1/Tier-2 pop (`ucl-pso-whole` when `ucl-pso-whole-fast` is active): pops
    /// highest dynamic `shrunk_hits` (Tier 1 `Shrunk`), then speculative FIFO (Tier 2). When no
    /// slow work is queued, helps drain Tier-0 (`Fast`) so cached/small loads finish at 2x speed.
    pub(super) fn pop_slow(&self) -> Option<(WholeJob, WholeTier)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(next) = state.pop_slow_only() {
                return Some(next);
            }
            if let Some(job) = state.pop_tier0() {
                return Some((job, WholeTier::Fast));
            }
            if state.closed && state.incoming.is_empty() && state.probing == 0 {
                return None;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Single-worker pop (fallback if `ucl-pso-whole-fast` fails to spawn, and direct unit tests):
    /// classifies any newly arrived entries outside the queue lock, then returns the
    /// highest-priority job and its tier across all three tiers.
    pub(super) fn pop(&self) -> Option<(WholeJob, WholeTier)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if !state.incoming.is_empty() {
                state = self.classify_incoming(state);
                continue;
            }
            if let Some(next) = state.pop_classified() {
                return Some(next);
            }
            if state.closed && state.probing == 0 {
                return None;
            }
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        self.cv.notify_all();
    }
}

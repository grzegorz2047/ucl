//! Prep worker process working-set and commit telemetry.
//!
//! Tracks active shader/graphics preparation child processes, per-worker peaks, and the
//! simultaneous concurrent-sum peak across all workers alive at the same instant.
//! Default OFF (`ACTIVE == false`) with a single relaxed atomic load at hook sites.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::win32::{self, ProcessMemorySample};

/// Cap on retained finished worker records (aggregate stats remain exact beyond this cap).
const MAX_FINISHED_RECORDS: usize = 256;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Leaf lock protecting `WorkerTracker`. OS process queries ALWAYS run outside this lock.
static TRACKER: Mutex<WorkerTracker> = Mutex::new(WorkerTracker::new());

#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(crate) fn set_active(on: bool) {
    ACTIVE.store(on, Ordering::Release);
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WorkerRecord {
    pub pid: u32,
    pub kind: &'static str,
    pub active: bool,
    pub samples: u64,
    pub peak_working_set_bytes: u64,
    pub peak_private_ws_bytes: Option<u64>,
    pub peak_commit_bytes: u64,
    pub last_working_set_bytes: u64,
    pub last_private_ws_bytes: Option<u64>,
    pub last_commit_bytes: u64,
}

impl WorkerRecord {
    fn new(pid: u32, kind: &'static str) -> Self {
        Self {
            pid,
            kind,
            active: true,
            samples: 0,
            peak_working_set_bytes: 0,
            peak_private_ws_bytes: None,
            peak_commit_bytes: 0,
            last_working_set_bytes: 0,
            last_private_ws_bytes: None,
            last_commit_bytes: 0,
        }
    }

    fn apply_sample(&mut self, s: &ProcessMemorySample) {
        self.samples = self.samples.saturating_add(1);
        self.last_working_set_bytes = s.working_set_bytes;
        self.last_private_ws_bytes = s.private_working_set_bytes;
        self.last_commit_bytes = s.private_commit_bytes;

        let ws_peak = s.working_set_bytes.max(s.peak_working_set_bytes);
        self.peak_working_set_bytes = self.peak_working_set_bytes.max(ws_peak);
        if let Some(pws) = s.private_working_set_bytes {
            self.peak_private_ws_bytes = Some(self.peak_private_ws_bytes.unwrap_or(0).max(pws));
        }
        self.peak_commit_bytes = self.peak_commit_bytes.max(s.private_commit_bytes);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkersSnapshot {
    pub total_spawned: usize,
    pub active_count: usize,
    pub concurrent_peak_count: usize,
    pub max_single_worker_peak_ws_bytes: Option<u64>,
    pub concurrent_peak_working_set_bytes: Option<u64>,
    pub concurrent_peak_private_ws_bytes: Option<u64>,
    pub concurrent_peak_commit_bytes: Option<u64>,
    pub sum_of_worker_peaks_ws_bytes: Option<u64>,
    pub workers: Vec<WorkerRecord>,
}

/// Platform-neutral state machine for prep worker RAM tracking.
#[derive(Debug, Default)]
pub(crate) struct WorkerTracker {
    active: BTreeMap<u32, WorkerRecord>,
    finished: Vec<WorkerRecord>,
    total_spawned: usize,
    concurrent_peak_count: usize,
    max_single_worker_peak_ws_bytes: u64,
    concurrent_peak_working_set_bytes: u64,
    concurrent_peak_private_ws_bytes: Option<u64>,
    concurrent_peak_commit_bytes: u64,
    finished_sum_of_peaks_ws_bytes: u64,
    any_sampled: bool,
}

impl WorkerTracker {
    pub(crate) const fn new() -> Self {
        Self {
            active: BTreeMap::new(),
            finished: Vec::new(),
            total_spawned: 0,
            concurrent_peak_count: 0,
            max_single_worker_peak_ws_bytes: 0,
            concurrent_peak_working_set_bytes: 0,
            concurrent_peak_private_ws_bytes: None,
            concurrent_peak_commit_bytes: 0,
            finished_sum_of_peaks_ws_bytes: 0,
            any_sampled: false,
        }
    }

    pub(crate) fn on_spawn(&mut self, pid: u32, kind: &'static str) {
        if pid == 0 {
            return;
        }
        if !self.active.contains_key(&pid) {
            self.total_spawned = self.total_spawned.saturating_add(1);
        }
        self.active.insert(pid, WorkerRecord::new(pid, kind));
        self.concurrent_peak_count = self.concurrent_peak_count.max(self.active.len());
    }

    /// Apply a batch of live samples for currently active worker PIDs and recompute the
    /// simultaneous concurrent-sum working set / private WS / commit peaks.
    pub(crate) fn record_poll_samples(&mut self, samples: &[(u32, ProcessMemorySample)]) {
        let mut updated = false;
        for &(pid, ref sample) in samples {
            if let Some(rec) = self.active.get_mut(&pid) {
                rec.apply_sample(sample);
                self.max_single_worker_peak_ws_bytes = self
                    .max_single_worker_peak_ws_bytes
                    .max(rec.peak_working_set_bytes);
                self.any_sampled = true;
                updated = true;
            }
        }
        if !updated {
            return;
        }

        let mut conc_ws = 0u64;
        let mut conc_pws = 0u64;
        let mut any_pws = false;
        let mut conc_commit = 0u64;
        for rec in self.active.values() {
            if rec.samples == 0 {
                continue;
            }
            conc_ws = conc_ws.saturating_add(rec.last_working_set_bytes);
            conc_commit = conc_commit.saturating_add(rec.last_commit_bytes);
            if let Some(pws) = rec.last_private_ws_bytes {
                conc_pws = conc_pws.saturating_add(pws);
                any_pws = true;
            }
        }
        self.concurrent_peak_working_set_bytes =
            self.concurrent_peak_working_set_bytes.max(conc_ws);
        self.concurrent_peak_commit_bytes =
            self.concurrent_peak_commit_bytes.max(conc_commit);
        if any_pws {
            self.concurrent_peak_private_ws_bytes = Some(
                self.concurrent_peak_private_ws_bytes
                    .unwrap_or(0)
                    .max(conc_pws),
            );
        }
    }

    pub(crate) fn on_exit(&mut self, pid: u32, final_sample: Option<ProcessMemorySample>) {
        if let Some(sample) = final_sample {
            self.record_poll_samples(&[(pid, sample)]);
        }
        if let Some(mut rec) = self.active.remove(&pid) {
            rec.active = false;
            self.max_single_worker_peak_ws_bytes = self
                .max_single_worker_peak_ws_bytes
                .max(rec.peak_working_set_bytes);
            self.finished_sum_of_peaks_ws_bytes = self
                .finished_sum_of_peaks_ws_bytes
                .saturating_add(rec.peak_working_set_bytes);
            if self.finished.len() < MAX_FINISHED_RECORDS {
                self.finished.push(rec);
            }
        }
    }

    pub(crate) fn snapshot(&self) -> WorkersSnapshot {
        let active_sum_of_peaks: u64 = self
            .active
            .values()
            .fold(0u64, |acc, r| acc.saturating_add(r.peak_working_set_bytes));
        let sum_of_peaks = self
            .finished_sum_of_peaks_ws_bytes
            .saturating_add(active_sum_of_peaks);

        let mut workers = Vec::with_capacity(self.finished.len() + self.active.len());
        workers.extend(self.finished.iter().cloned());
        workers.extend(self.active.values().cloned());

        WorkersSnapshot {
            total_spawned: self.total_spawned,
            active_count: self.active.len(),
            concurrent_peak_count: self.concurrent_peak_count,
            max_single_worker_peak_ws_bytes: self
                .any_sampled
                .then_some(self.max_single_worker_peak_ws_bytes),
            concurrent_peak_working_set_bytes: self
                .any_sampled
                .then_some(self.concurrent_peak_working_set_bytes),
            concurrent_peak_private_ws_bytes: self.concurrent_peak_private_ws_bytes,
            concurrent_peak_commit_bytes: self
                .any_sampled
                .then_some(self.concurrent_peak_commit_bytes),
            sum_of_worker_peaks_ws_bytes: self.any_sampled.then_some(sum_of_peaks),
            workers,
        }
    }
}

/// Record a newly spawned prep worker process (`kind` = `"compute"` or `"graphics"`).
pub(crate) fn on_spawn(pid: u32, kind: &'static str) {
    if !is_active() || pid == 0 {
        return;
    }
    let sample = win32::query_pid_memory(pid);
    let mut g = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    g.on_spawn(pid, kind);
    if let Some(s) = sample {
        g.record_poll_samples(&[(pid, s)]);
    }
}

/// Sample memory counters of all currently active prep workers (OS queries run outside `TRACKER`).
pub(crate) fn poll_active() {
    if !is_active() {
        return;
    }
    let pids: Vec<u32> = {
        let g = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        if g.active.is_empty() {
            return;
        }
        g.active.keys().copied().collect()
    };
    let mut samples = Vec::with_capacity(pids.len());
    for pid in pids {
        if let Some(s) = win32::query_pid_memory(pid) {
            samples.push((pid, s));
        }
    }
    if !samples.is_empty() {
        let mut g = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
        g.record_poll_samples(&samples);
    }
}

/// Record worker exit after a best-effort final counter read.
pub(crate) fn on_exit(pid: u32) {
    if !is_active() || pid == 0 {
        return;
    }
    let final_sample = win32::query_pid_memory(pid);
    let mut g = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    g.on_exit(pid, final_sample);
}

/// Snapshot current worker telemetry for `ram-report.json`.
pub(crate) fn snapshot() -> WorkersSnapshot {
    TRACKER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot()
}

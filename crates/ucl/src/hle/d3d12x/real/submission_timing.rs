//! What ExecuteCommandLists takes on the CPU, and which submits the GPU has finished.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct SubmissionTiming {
    pub(super) submissions: u64,
    pub(super) total_ns: u64,
    pub(super) slowest_ns: u64,
    pub(super) slowest_lists: usize,
    pub(super) histogram: [u64; crate::stall::HISTOGRAM_BUCKETS],
}

impl Default for SubmissionTiming {
    fn default() -> Self {
        Self {
            submissions: 0,
            total_ns: 0,
            slowest_ns: 0,
            slowest_lists: 0,
            histogram: [0; crate::stall::HISTOGRAM_BUCKETS],
        }
    }
}

impl SubmissionTiming {
    fn record(&mut self, ns: u64, lists: usize) {
        self.submissions = self.submissions.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(ns);
        let bucket = submission_histogram_bucket(ns);
        self.histogram[bucket] = self.histogram[bucket].saturating_add(1);
        if ns > self.slowest_ns {
            self.slowest_ns = ns;
            self.slowest_lists = lists;
        }
    }

    pub(super) fn percentile_upper_ns(&self, percentile: u64) -> u64 {
        if self.submissions == 0 { return 0 }
        let target = ((self.submissions as u128 * percentile as u128 + 99) / 100) as u64;
        let mut cumulative = 0u64;
        let bucket = self.histogram.iter().position(|count| {
            cumulative = cumulative.saturating_add(*count);
            cumulative >= target
        }).unwrap_or(self.histogram.len() - 1);
        if bucket + 1 >= u64::BITS as usize { u64::MAX } else { (1u64 << (bucket + 1)) - 1 }
    }
}

const fn submission_histogram_bucket(ns: u64) -> usize {
    if ns == 0 { 0 } else { (u64::BITS - 1 - ns.leading_zeros()) as usize }
}

pub(super) static SUBMISSION_TIMING: Mutex<SubmissionTiming> = Mutex::new(SubmissionTiming {
    submissions: 0,
    total_ns: 0,
    slowest_ns: 0,
    slowest_lists: 0,
    histogram: [0; crate::stall::HISTOGRAM_BUCKETS],
});

#[allow(dead_code)] // sequence metadata is consumed by the GPU timestamp-query stage
pub(super) struct PendingGpuCompletion {
    receipt: super::super::alloc_pool::SubmissionReceipt,
    sequence: u64,
    lists: usize,
    queue: usize,
}

#[derive(Default)]
pub(super) struct GpuCompletionTiming {
    pub(super) tracked: u64,
    pub(super) completed: u64,
    pub(super) device_lost: u64,
    pub(super) capacity_evictions: u64,
    pub(super) pending: VecDeque<PendingGpuCompletion>,
}

impl GpuCompletionTiming {
    const MAX_PENDING: usize = 16 * 1024;

    fn push(
        &mut self,
        receipt: super::super::alloc_pool::SubmissionReceipt,
        lists: usize,
        queue: usize,
    ) {
        self.push_with_limit(receipt, lists, queue, Self::MAX_PENDING);
    }

    fn push_with_limit(
        &mut self,
        receipt: super::super::alloc_pool::SubmissionReceipt,
        lists: usize,
        queue: usize,
        max_pending: usize,
    ) {
        debug_assert!(max_pending > 0);
        self.tracked = self.tracked.saturating_add(1);
        if self.pending.len() == max_pending {
            self.pending.pop_front();
            self.capacity_evictions = self.capacity_evictions.saturating_add(1);
        }
        self.pending.push_back(PendingGpuCompletion { receipt, sequence: self.tracked, lists, queue });
    }

    /// Poll exact queue-generation receipts from report collection, never from title submission.
    /// `GetCompletedValue` does not wait; incomplete samples stay owned for a later report poll.
    pub(super) fn retire_completed(&mut self) {
        let mut pending = VecDeque::with_capacity(self.pending.len());
        for sample in self.pending.drain(..) {
            match sample.receipt.status() {
                super::super::alloc_pool::SubmissionReceiptStatus::Complete => {
                    self.completed = self.completed.saturating_add(1);
                }
                super::super::alloc_pool::SubmissionReceiptStatus::DeviceLost => {
                    self.device_lost = self.device_lost.saturating_add(1);
                }
                super::super::alloc_pool::SubmissionReceiptStatus::Pending => pending.push_back(sample),
            }
        }
        self.pending = pending;
    }
}

pub(super) static GPU_COMPLETION_TIMING: Mutex<GpuCompletionTiming> = Mutex::new(GpuCompletionTiming {
    tracked: 0,
    completed: 0,
    device_lost: 0,
    capacity_evictions: 0,
    pending: VecDeque::new(),
});
pub(super) static GPU_COMPLETION_RECEIPT_FAILURES: AtomicU64 = AtomicU64::new(0);
pub(super) static GPU_COMPLETION_TRACKER_CONTENTIONS: AtomicU64 = AtomicU64::new(0);

fn gpu_timing_on_value(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(in crate::hle::d3d12x) fn gpu_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| gpu_timing_on_value(std::env::var("UCL_GPU_TIMING").ok().as_deref()))
}

pub(in crate::hle::d3d12x) fn note_gpu_completion_receipt(
    receipt: super::super::alloc_pool::SubmissionReceipt,
    lists: usize,
    queue: usize,
) {
    if !gpu_timing_on() {
        return;
    }
    // Instrumentation must never serialize title submitters behind report collection.
    try_note_gpu_completion_receipt(
        &GPU_COMPLETION_TIMING,
        &GPU_COMPLETION_TRACKER_CONTENTIONS,
        receipt,
        lists,
        queue,
    );
}

fn try_note_gpu_completion_receipt(
    timing: &Mutex<GpuCompletionTiming>,
    contentions: &AtomicU64,
    receipt: super::super::alloc_pool::SubmissionReceipt,
    lists: usize,
    queue: usize,
) -> bool {
    if let Ok(mut timing) = timing.try_lock() {
        timing.push(receipt, lists, queue);
        true
    } else {
        contentions.fetch_add(1, Ordering::Relaxed);
        false
    }
}

pub(in crate::hle::d3d12x) fn note_gpu_completion_receipt_failure() {
    GPU_COMPLETION_RECEIPT_FAILURES.fetch_add(1, Ordering::Relaxed);
}

fn slow_submission_us_value(value: Option<&str>) -> u64 {
    value.and_then(|value| value.parse::<u64>().ok()).unwrap_or(50).saturating_mul(1_000)
}

fn slow_submission_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| slow_submission_us_value(std::env::var("UCL_GPU_TIMING_MS").ok().as_deref()))
}

pub(super) fn note_submission_timing(elapsed: std::time::Duration, lists: usize, queue: *mut c_void) {
    let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
    if let Ok(mut timing) = SUBMISSION_TIMING.lock() {
        timing.record(ns, lists);
    }
    let us = ns / 1_000;
    if us >= slow_submission_us() {
        crate::xlog_warn!("ExecuteCommandLists: {us} µs of CPU time for {lists} list(s), queue {queue:p}");
    }
}

#[cfg(test)]
mod submission_timing_tests;

#![cfg(feature = "t-d3d12x-real")]
use super::*;

#[test]
fn submission_timing_keeps_exact_total_histogram_and_slowest_sample() {
    let mut timing = SubmissionTiming::default();
    timing.record(0, 2);
    timing.record(1, 9);
    timing.record(2, 3);
    timing.record(3, 5);
    timing.record(8, 4);
    assert_eq!((timing.submissions, timing.total_ns, timing.slowest_ns, timing.slowest_lists), (5, 14, 8, 4));
    assert_eq!((timing.histogram[0], timing.histogram[1], timing.histogram[3]), (2, 2, 1));
    assert_eq!((timing.percentile_upper_ns(95), timing.percentile_upper_ns(99)), (15, 15));
}

#[test]
fn submission_timing_saturates_totals_and_uses_bounded_last_bucket() {
    let mut timing = SubmissionTiming { submissions: u64::MAX, total_ns: u64::MAX, ..Default::default() };
    timing.record(u64::MAX, 7);
    assert_eq!((timing.submissions, timing.total_ns, timing.slowest_ns), (u64::MAX, u64::MAX, u64::MAX));
    assert_eq!(timing.histogram[crate::stall::HISTOGRAM_BUCKETS - 1], 1);
    assert_eq!(timing.percentile_upper_ns(99), u64::MAX);
}

#[test]
fn gpu_completion_timing_retires_only_the_exact_completed_receipt() {
    let (first, first_completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 3);
    let (second, second_completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 7);
    let second_identity = second.fence_identity();
    let mut timing = GpuCompletionTiming::default();
    // A reused raw queue address cannot conflate the retained fence generations.
    timing.push(first, 2, 0x7000);
    timing.push(second, 5, 0x7000);

    first_completed.store(3, Ordering::Release);
    timing.retire_completed();
    assert_eq!(timing.tracked, 2);
    assert_eq!(timing.completed, 1);
    assert_eq!(timing.pending.len(), 1);
    assert_eq!(timing.pending[0].sequence, 2);
    assert_eq!(timing.pending[0].lists, 5);
    assert_eq!(timing.pending[0].queue, 0x7000);
    assert_eq!(timing.pending[0].receipt.fence_identity(), second_identity);
    assert_eq!(timing.pending[0].receipt.target_value(), 7);

    second_completed.store(7, Ordering::Release);
    timing.retire_completed();
    assert!(timing.pending.is_empty());
    assert_eq!(timing.completed, 2);
}

#[test]
fn gpu_completion_timing_bounds_unobserved_receipts() {
    let (receipt, _) = super::super::super::alloc_pool::submission_receipt_for_test(0, 4);
    let mut timing = GpuCompletionTiming::default();
    timing.push_with_limit(receipt.clone(), 1, 0x8000, 2);
    timing.push_with_limit(receipt.clone(), 2, 0x8000, 2);
    timing.push_with_limit(receipt, 3, 0x8000, 2);

    assert_eq!(timing.tracked, 3);
    assert_eq!(timing.capacity_evictions, 1);
    assert_eq!(timing.pending.len(), 2);
    assert_eq!(timing.pending[0].sequence, 2);
    assert_eq!(timing.pending[1].sequence, 3);
}

#[test]
fn gpu_completion_device_loss_is_not_counted_as_completion() {
    let (receipt, completed) = super::super::super::alloc_pool::submission_receipt_for_test(0, 4);
    let mut timing = GpuCompletionTiming::default();
    timing.push(receipt, 1, 0x8000);
    completed.store(u64::MAX, Ordering::Release);
    timing.retire_completed();
    assert!(timing.pending.is_empty());
    assert_eq!(timing.completed, 0);
    assert_eq!(timing.device_lost, 1);
}

#[test]
fn gpu_completion_timing_counts_receipts_discarded_on_contention() {
    let timing = Mutex::new(GpuCompletionTiming::default());
    let contentions = AtomicU64::new(0);
    let (receipt, _) = super::super::super::alloc_pool::submission_receipt_for_test(0, 4);
    let held = timing.lock().unwrap();

    assert!(!try_note_gpu_completion_receipt(&timing, &contentions, receipt, 1, 0x9000));
    assert_eq!(contentions.load(Ordering::Relaxed), 1);
    assert_eq!(held.tracked, 0);
    assert!(held.pending.is_empty());
}

#[test]
fn submission_warning_threshold_is_bounded_and_defaults() {
    assert!(gpu_timing_on_value(Some("1")));
    for value in [None, Some(""), Some("0"), Some("true"), Some(" 1")] {
        assert!(!gpu_timing_on_value(value));
    }
    assert_eq!(slow_submission_us_value(None), 50_000);
    assert_eq!(slow_submission_us_value(Some("bad")), 50_000);
    assert_eq!(slow_submission_us_value(Some("0")), 0);
    assert_eq!(slow_submission_us_value(Some("17")), 17_000);
    assert_eq!(slow_submission_us_value(Some("18446744073709551615")), u64::MAX);
}

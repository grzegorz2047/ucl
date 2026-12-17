#![cfg(feature = "t-core-host")]
use super::*;
use std::sync::atomic::{AtomicU64, AtomicUsize};

struct TestClock {
    now: AtomicU64,
    calls: AtomicUsize,
}

impl TestClock {
    fn new(now: u64) -> Self {
        Self { now: AtomicU64::new(now), calls: AtomicUsize::new(0) }
    }
}

impl Clock for TestClock {
    fn now_ns(&self) -> u64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.now.load(Ordering::Relaxed)
    }
}

#[test]
fn disabled_span_does_not_read_the_clock_or_record() {
    let recorder = Recorder::new();
    let clock = TestClock::new(10);
    assert!(recorder.start_with(StallKind::DxcCompile, &clock).is_none());
    assert!(recorder.defer_with(&clock).is_none());
    assert_eq!(clock.calls.load(Ordering::Relaxed), 0);
    assert_eq!(recorder.snapshot().aggregates[StallKind::DxcCompile.index()].count, 0);
}

#[test]
fn deferred_spans_split_queue_bands_and_abandoned_work_records_nothing() {
    let recorder = Recorder::new();
    recorder.enable();
    let clock = TestClock::new(10);

    let speculative = recorder.defer_with(&clock).unwrap();
    clock.now.store(30, Ordering::Relaxed);
    let speculative = speculative.stop_with(&clock);
    let demand = recorder.defer_with(&clock).unwrap();
    clock.now.store(75, Ordering::Relaxed);
    speculative.finish_with(&recorder, StallKind::PipelineQueueSpeculative);
    demand.stop_with(&clock).finish_with(&recorder, StallKind::PipelineQueueDemand);
    let abandoned_previous = recorder.defer_with(&clock).unwrap();
    clock.now.store(100, Ordering::Relaxed);
    let abandoned_previous = abandoned_previous.stop_with(&clock);
    let abandoned_active = recorder.defer_with(&clock).unwrap();
    clock.now.store(1_000, Ordering::Relaxed);
    drop((abandoned_previous, abandoned_active));

    let snapshot = recorder.snapshot();
    let speculative = &snapshot.aggregates[StallKind::PipelineQueueSpeculative.index()];
    let demand = &snapshot.aggregates[StallKind::PipelineQueueDemand.index()];
    assert_eq!((speculative.count, speculative.total_ns), (1, 20));
    assert_eq!((demand.count, demand.total_ns), (1, 45));
    assert_eq!(clock.calls.load(Ordering::Relaxed), 7, "abandoning deferred work must not read the clock again");
}

#[test]
fn coarse_tracing_does_not_enable_detail_spans() {
    let recorder = Recorder::new();
    recorder.enable();
    let clock = TestClock::new(10);
    recorder.note_submitter(7);
    assert!(recorder.start_detail_with(StallKind::DetailDraw, &clock, 7).is_none());
    assert_eq!(clock.calls.load(Ordering::Relaxed), 0);

    recorder.enable_detail();
    assert!(recorder.start_detail_with(StallKind::DetailDraw, &clock, 8).is_none());
    let span = recorder.start_detail_with(StallKind::DetailDraw, &clock, 7).unwrap();
    clock.now.store(42, Ordering::Relaxed);
    drop(span);
    let aggregate = &recorder.snapshot().aggregates[StallKind::DetailDraw.index()];
    assert_eq!((aggregate.count, aggregate.total_ns), (1, 32));
}

#[test]
fn descriptor_detail_is_attributed_only_to_the_submitter() {
    let recorder = Recorder::new();
    recorder.enable_detail();
    recorder.note_submitter(7);
    let clock = TestClock::new(100);
    assert!(recorder.start_detail_with(StallKind::DetailViewDescriptor, &clock, 8).is_none());
    let span = recorder.start_detail_with(StallKind::DetailViewDescriptor, &clock, 7).unwrap();
    clock.now.store(145, Ordering::Relaxed);
    drop(span);
    let aggregate = &recorder.snapshot().aggregates[StallKind::DetailViewDescriptor.index()];
    assert_eq!((aggregate.count, aggregate.total_ns), (1, 45));
}

#[test]
fn a_span_updates_its_aggregate_and_log2_bucket() {
    let recorder = Recorder::new();
    recorder.enable();
    let clock = TestClock::new(10);
    let span = recorder.start_with(StallKind::PipelineWait, &clock).unwrap();
    clock.now.store(10 + 1024, Ordering::Relaxed);
    drop(span);

    let aggregate = &recorder.snapshot().aggregates[StallKind::PipelineWait.index()];
    assert_eq!((aggregate.count, aggregate.total_ns, aggregate.max_ns), (1, 1024, 1024));
    assert_eq!(aggregate.histogram[10], 1);
    assert_eq!(aggregate.histogram.iter().sum::<u64>(), 1);
    assert_eq!(clock.calls.load(Ordering::Relaxed), 2);
}

#[test]
fn only_slow_spans_enter_the_bounded_ring() {
    let recorder = Recorder::new();
    recorder.enable();
    let clock = TestClock::new(0);
    for i in 0..SLOW_SPAN_CAPACITY + 3 {
        clock.now.store(i as u64, Ordering::Relaxed);
        let span = recorder.start_with(StallKind::GpuWait, &clock).unwrap();
        clock.now.store(i as u64 + SLOW_SPAN_NS, Ordering::Relaxed);
        drop(span);
    }
    clock.now.store(1_000_000_000, Ordering::Relaxed);
    let fast = recorder.start_with(StallKind::Present, &clock).unwrap();
    clock.now.store(1_000_000_001, Ordering::Relaxed);
    drop(fast);

    let snapshot = recorder.snapshot();
    assert_eq!(snapshot.slow_spans.len(), SLOW_SPAN_CAPACITY);
    assert_eq!(snapshot.slow_spans[0].sequence, 3);
    assert!(snapshot.slow_spans.iter().all(|span| span.kind == StallKind::GpuWait));
    assert_eq!(snapshot.aggregates[StallKind::Present.index()].count, 1);
}

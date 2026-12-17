#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn old_reports_without_a_stall_summary_still_deserialize() {
    let old = serde_json::to_value(Report::default()).unwrap();
    assert!(old.get("stalls").is_none(), "an absent summary is not serialized");
    assert!(old.get("preparation").is_none(), "an absent preparation summary is not serialized");
    let report: Report = serde_json::from_value(old).unwrap();
    assert!(report.stalls.is_none());
    assert!(report.preparation.is_none());
}

#[test]
fn preparation_summary_has_a_versioned_stable_json_shape() {
    let summary = PreparationSummary {
        version: PREPARATION_SUMMARY_VERSION,
        compute_build_coalescing: crate::hle::d3d12x::pso_async::ComputeCoalescingStats {
            keyed_submissions: 12,
            coalescing_hits: 5,
            unique_keyed_builds: 7,
            current_in_flight: 3,
            peak_in_flight: 6,
        },
        ranked_preloads: crate::hle::d3d12x::pso_async::RankedPreloadStats {
            submissions: 19,
            started: 13,
            promoted: 4,
        },
        allocator_submits: crate::hle::d3d12x::AllocatorSubmitStats {
            outer_execute_calls: 11,
            chunks: 14,
            multi_chunk_calls: 2,
            forced_wait_boundaries: 3,
            lists_marked: 37,
            backing_mark_writes: 23,
            signal_attempts: 14,
            signal_failures: 1,
            state_lock_wait_ns: 101,
            state_lock_hold_ns: 202,
        },
    };
    let json = serde_json::to_value(summary).unwrap();
    assert_eq!(json["version"], PREPARATION_SUMMARY_VERSION);
    assert_eq!(json["compute_build_coalescing"]["keyed_submissions"], 12);
    assert_eq!(json["compute_build_coalescing"]["coalescing_hits"], 5);
    assert_eq!(json["compute_build_coalescing"]["unique_keyed_builds"], 7);
    assert_eq!(json["compute_build_coalescing"]["current_in_flight"], 3);
    assert_eq!(json["compute_build_coalescing"]["peak_in_flight"], 6);
    assert_eq!(json["ranked_preloads"]["submissions"], 19);
    assert_eq!(json["ranked_preloads"]["started"], 13);
    assert_eq!(json["ranked_preloads"]["promoted"], 4);
    assert_eq!(json["allocator_submits"]["outer_execute_calls"], 11);
    assert_eq!(json["allocator_submits"]["state_lock_hold_ns"], 202);

    let mut version_two = json;
    version_two["version"] = 2.into();
    version_two.as_object_mut().unwrap().remove("allocator_submits");
    let loaded: PreparationSummary = serde_json::from_value(version_two.clone()).unwrap();
    assert_eq!(loaded.allocator_submits, Default::default());

    let mut version_one = version_two;
    version_one["version"] = 1.into();
    version_one.as_object_mut().unwrap().remove("ranked_preloads");
    let loaded: PreparationSummary = serde_json::from_value(version_one).unwrap();
    assert_eq!(loaded.ranked_preloads, Default::default());
}

#[test]
fn a_stall_snapshot_has_a_versioned_stable_json_shape() {
    let mut histogram = [0; crate::stall::HISTOGRAM_BUCKETS];
    histogram[10] = 2;
    let summary = StallSummary::from(crate::stall::Snapshot {
        aggregates: vec![crate::stall::AggregateSnapshot {
            kind: crate::stall::StallKind::DxcCompile,
            count: 2,
            total_ns: 2500,
            max_ns: 1476,
            histogram,
        }],
        slow_spans: vec![crate::stall::SlowSpan {
            sequence: 7,
            kind: crate::stall::StallKind::GpuWait,
            started_ns: 100,
            duration_ns: 50_000_000,
        }],
    });
    let json = serde_json::to_value(summary).unwrap();

    assert_eq!(json["version"], STALL_SUMMARY_VERSION);
    assert_eq!(json["aggregates"][0]["kind"], "dxc_compile");
    assert_eq!(json["aggregates"][0]["count"], 2);
    assert_eq!(json["aggregates"][0]["histogram_log2_ns"][10], 2);
    assert_eq!(json["aggregates"][0]["histogram_log2_ns"].as_array().unwrap().len(), crate::stall::HISTOGRAM_BUCKETS);
    assert_eq!(json["slow_events"][0]["kind"], "gpu_wait");
    assert_eq!(json["slow_events"][0]["sequence"], 7);
    assert_eq!(json["slow_events"][0]["duration_ns"], 50_000_000);
}

#[test]
fn pipeline_stall_names_are_stable() {
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineQueueAdmission), "pipeline_queue_admission");
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineQueueSpeculative), "pipeline_queue_speculative");
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineQueueDemand), "pipeline_queue_demand");
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineRestoreDemand), "pipeline_restore_demand");
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineRestoreWait), "pipeline_restore_wait");
    assert_eq!(stall_kind_name(crate::stall::StallKind::PipelineRestoreReconcile), "pipeline_restore_reconcile");
}

#[test]
fn missing_fields_in_a_stall_summary_take_safe_defaults() {
    let summary: StallSummary = serde_json::from_str(r#"{"version":1}"#).unwrap();
    assert_eq!(summary, StallSummary { version: 1, aggregates: Vec::new(), slow_events: Vec::new() });
}

#[test]
fn a_stall_summary_keeps_only_the_newest_bounded_events() {
    let slow_spans = (0..crate::stall::SLOW_SPAN_CAPACITY + 2)
        .map(|sequence| crate::stall::SlowSpan {
            sequence: sequence as u64,
            kind: crate::stall::StallKind::GpuWait,
            started_ns: sequence as u64,
            duration_ns: crate::stall::SLOW_SPAN_NS,
        })
        .collect();
    let summary = StallSummary::from(crate::stall::Snapshot { aggregates: Vec::new(), slow_spans });
    assert_eq!(summary.slow_events.len(), crate::stall::SLOW_SPAN_CAPACITY);
    assert_eq!(summary.slow_events[0].sequence, 2);
}

#[test]
fn a_crash_is_kept_while_another_thread_writes_the_report() {
    let (held, wait_held) = std::sync::mpsc::channel();
    let writer = std::thread::spawn(move || {
        let _g = WRITE_LOCK.lock().unwrap();
        held.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(100));
    });
    wait_held.recv().unwrap();
    // no boot record in unit tests: nothing is written to disk
    write_final(Some("boom".into()));
    writer.join().unwrap();
    assert_eq!(CRASH.lock().unwrap().as_deref(), Some("boom"));
    *CRASH.lock().unwrap() = None;
}

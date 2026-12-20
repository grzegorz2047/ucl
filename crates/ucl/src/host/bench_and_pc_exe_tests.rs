#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn bench_summary_discard_post_failure_presents_and_keep_queue_identity() {
    for frames in [0, 4411] {
        let mut s = bench::summarize(&[33.3, 50.1], frames, 162.0);
        s.identity = "Test.Game".into();
        let mut writes = Vec::new();
        assert!(!bench::publish_checked(&mut s, || true, |row| writes.push(row.status.clone())));
        assert_eq!(writes, ["crashed"]);
        assert_eq!(s, bench::Summary {
            identity: "Test.Game".into(), version: 1, status: "crashed".into(), ..Default::default()
        });
    }
}

#[test]
fn bench_summary_no_failure_preserves_fps_or_timeout() {
    for frames in [0, 1, 4411] {
        let make = || bench::summarize(&[33.3, 50.1], frames, 162.0);
        let mut s = make();
        let mut writes = 0;
        assert!(bench::publish_checked(&mut s, || false, |_| writes += 1));
        assert_eq!(writes, 1);
        assert_eq!(s, make());
    }
}

#[test]
fn bench_summary_failure_during_publication_replaces_result_and_returns() {
    let mut s = bench::summarize(&[33.3, 50.1], 4411, 162.0);
    let in_report = std::cell::Cell::new(false);
    let mut writes = Vec::new();
    let can_exit = bench::publish_checked(&mut s, || in_report.get(), |row| {
        writes.push((row.status.clone(), row.frames));
        in_report.set(true);
    });
    assert!(!can_exit);
    assert_eq!(writes, [("ok".into(), 4411), ("crashed".into(), 0)]);
    assert_eq!(s.avg_fps, 0.0);
}

#[test]
fn bench_summary_of_a_steady_run_with_one_stall() {
    // 600 frames at 16.67 ms and one 150 ms hitch, over 10.15 s
    let mut ms = vec![1000.0 / 60.0; 599];
    ms.push(150.0);
    let s = bench::summarize(&ms, 600, 10.15);
    assert_eq!(s.status, "ok");
    assert_eq!(s.avg_fps, 59.11);
    assert_eq!((s.p50_ms, s.p99_ms, s.max_ms), (16.67, 16.67, 150.0));
    assert_eq!(s.stalls_100ms, 1);
    // the slowest 1 %: 6 frames, one of them the hitch
    assert_eq!(s.low1_fps, ((1000.0 / ((150.0 + 5.0 * 1000.0 / 60.0) / 6.0)) * 100.0_f64).round() / 100.0);
}

#[test]
fn bench_summary_without_frames_is_no_frames() {
    let s = bench::summarize(&[], 0, 30.0);
    assert_eq!((s.status.as_str(), s.frames, s.avg_fps, s.p99_ms, s.low1_fps), ("no-frames", 0, 0.0, 0.0, 0.0));
    let s = bench::summarize(&[], 1, 30.0);
    assert_eq!(s.status, "no-frames");
}

#[test]
fn non_console_executables_leave_the_d3d12x_paths_and_keep_other_choices() {
    for d3d12x in ["", "d3d12", "D3D12", "real", "Real"] {
        assert_eq!(non_console_graphics(d3d12x), Some("null"), "{d3d12x:?}");
    }
    for other in ["null", "vulkan", "dxvk", "d3d12-debug"] {
        assert_eq!(non_console_graphics(other), None, "{other:?}");
    }
}

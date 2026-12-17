#![cfg(feature = "t-core-host")]
use super::*;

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

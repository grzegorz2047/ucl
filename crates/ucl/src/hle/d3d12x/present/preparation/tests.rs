#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn clock_advances_during_a_stall_and_remembers_recovery() {
    let mut clock = StallClock::default();
    let s = Duration::from_secs;
    assert_eq!(clock.sample(0, s(1)), (1, None));
    assert_eq!(clock.sample(0, s(5)), (5, None));
    assert_eq!(clock.sample(2, s(6)), (0, Some(0)));
    assert_eq!(clock.sample(2, s(8)), (2, Some(2)));
    assert_eq!(clock.sample(3, s(9)), (0, Some(3)));
    assert_eq!(clock.sample(3, s(15)), (6, Some(9)));
    assert_eq!(clock.sample(4, s(16)), (0, Some(0)));
}

#[test]
fn close_before_the_ready_message_cancels_the_handoff() {
    let progress = Arc::new(LaunchPreparation::default());
    let mut screen = Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), eta: EtaTracker::default(), ready: false };
    progress.cancel.store(true, Ordering::Relaxed);
    assert!(!screen.release());
    assert!(!screen.ready);
}

#[test]
fn corpus_handoff_requires_every_native_completion() {
    let progress = Arc::new(LaunchPreparation::default());
    let mut screen = Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), eta: EtaTracker::default(), ready: false };
    assert!(progress.check_corpus_complete().is_err());
    progress.begin_corpus(0);
    assert!(!screen.release());
    progress.begin_corpus(3);
    progress.complete_corpus(2).unwrap();
    progress.complete_corpus(1).unwrap();
    assert_eq!(progress.done.load(Ordering::Acquire), 2);
    assert!(progress.complete_corpus(4).is_err());
    assert!(!screen.release());
    progress.complete_corpus(3).unwrap();
    assert!(screen.release());
    progress.cancel.store(true, Ordering::Release);
    assert!(!screen.release());
}

#[test]
fn only_a_successful_join_releases_the_last_percent() {
    assert_eq!(percent(0, 0, false), 0);
    assert_eq!(percent(1, 4, false), 25);
    assert_eq!(percent(4, 4, false), 99);
    assert_eq!(percent(4, 4, true), 100);
}

#[test]
fn eta_requires_sufficient_samples_and_formats_seconds_minutes_and_hours() {
    let s = Duration::from_secs;
    // Insufficient samples or elapsed time -> None.
    assert_eq!(format_eta(0, 100, s(10), false), None);
    assert_eq!(format_eta(2, 100, s(10), false), None);
    assert_eq!(format_eta(10, 100, Duration::from_millis(1999), false), None);
    assert_eq!(format_eta(100, 100, s(10), false), None);
    assert_eq!(format_eta(50, 100, s(10), true), None);

    // < 60s
    assert_eq!(format_eta(10, 35, s(10), false).as_deref(), Some("~25s remaining"));
    // >= 60s (Xm Ys)
    assert_eq!(format_eta(20, 100, s(20), false).as_deref(), Some("~1m 20s remaining"));
    // >= 3600s (Xh Ym)
    assert_eq!(format_eta(10, 3700, s(10), false).as_deref(), Some("~1h 1m remaining"));
}

#[test]
fn eta_tracker_resets_elapsed_when_phase_changes() {
    let mut tracker = EtaTracker::default();
    let s = Duration::from_secs;
    // Phase 1: records (false, false)
    assert_eq!(tracker.sample(0, 50, (false, false), s(0), false), None);
    assert_eq!(tracker.sample(25, 50, (false, false), s(10), false).as_deref(), Some("~10s remaining"));
    // Phase 2 begins at t=20s: graphics pipelines (false, true), done resets to 0.
    assert_eq!(tracker.sample(0, 100, (false, true), s(20), false), None);
    assert_eq!(tracker.sample(10, 100, (false, true), s(21), false), None);
    // 2 seconds into Phase 2: 20 done of 100 -> 10/s -> 8s remaining (not skewed by Phase 1's 20s).
    assert_eq!(tracker.sample(20, 100, (false, true), s(22), false).as_deref(), Some("~8s remaining"));
}

#[test]
fn progress_log_and_count_line_default_unchanged_and_split_opt_in() {
    assert_eq!(
        format_progress_log(12, 100, 1, true, false, 5, None),
        "Shader preparation: 12 of 100 graphics pipelines processed by 1 workers after 5 s"
    );
    assert_eq!(
        format_progress_log(12, 100, 1, true, false, 5, Some((3, 9, 88))),
        "Shader preparation: 12 of 100 graphics pipelines processed by 1 workers after 5 s (compiled=3, cached=9, waiting=88)"
    );
    assert_eq!(
        format_count_line(12, 100, 1, true, false, None),
        "12 / 100 graphics pipelines processed by 1 worker processes"
    );
    assert_eq!(
        format_count_line(12, 100, 1, true, false, Some((3, 9, 88))),
        "12 / 100 graphics pipelines processed by 1 worker processes  ·  Compiled 3 · Cached 9 · Waiting 88"
    );
    assert_eq!(
        format_count_line(0, 0, 0, false, false, Some((0, 0, 0))),
        "Reading shader records…"
    );
}

#[test]
fn launch_preparation_phase_counts_reset_and_report_split() {
    let p = LaunchPreparation::default();
    p.compiled.store(7, Ordering::Relaxed);
    p.cached.store(11, Ordering::Relaxed);
    p.waiting.store(20, Ordering::Relaxed);
    assert_eq!(p.phase_counts(), (7, 11, 20));
    p.begin_corpus(50);
    assert_eq!(p.phase_counts(), (0, 0, 50));
    p.reset_phase_counts();
    assert_eq!(p.phase_counts(), (0, 0, 0));
}

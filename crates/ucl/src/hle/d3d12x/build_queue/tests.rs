#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

fn record(out: &Arc<Mutex<Vec<u32>>>, value: u32) -> Work {
    let out = out.clone();
    Box::new(move || out.lock().unwrap().push(value))
}

#[test]
fn queue_latency_bands_match_worker_priorities() {
    assert_eq!(queue_stall_kind(Priority::Speculative), crate::stall::StallKind::PipelineQueueSpeculative);
    assert_eq!(queue_stall_kind(Priority::Preload), crate::stall::StallKind::PipelineQueueSpeculative);
    assert_eq!(queue_stall_kind(Priority::BoundSoon), crate::stall::StallKind::PipelineQueueDemand);
    assert_eq!(queue_stall_kind(Priority::Foreground), crate::stall::StallKind::PipelineQueueDemand);
    assert_eq!(queue_stall_kind(Priority::Blocking), crate::stall::StallKind::PipelineQueueDemand);
}

#[test]
fn highest_priority_runs_first_and_each_priority_is_fifo() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    q.submit(Priority::Speculative, record(&out, 1)).unwrap();
    q.submit(Priority::BoundSoon, record(&out, 2)).unwrap();
    q.submit(Priority::BoundSoon, record(&out, 3)).unwrap();
    q.submit(Priority::Foreground, record(&out, 4)).unwrap();
    q.submit(Priority::Preload, record(&out, 5)).unwrap();
    q.submit(Priority::Blocking, record(&out, 6)).unwrap();
    while q.try_run_one() {}
    assert_eq!(*out.lock().unwrap(), [6, 4, 2, 3, 5, 1]);
}

#[test]
fn a_lowered_job_goes_behind_the_others_of_its_new_band_and_runs_once() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    let first = q.submit(Priority::Blocking, record(&out, 1)).unwrap();
    q.submit(Priority::Foreground, record(&out, 2)).unwrap();
    q.submit(Priority::Blocking, record(&out, 3)).unwrap();
    assert!(first.lower(Priority::Foreground));
    assert!(first.lower(Priority::Blocking), "no promotion, but the job is still there");
    assert!(q.any_ready(Priority::Blocking));
    assert!(q.try_run_one());
    assert!(!q.any_ready(Priority::Blocking), "only the lowered job's old place is left there");
    while q.try_run_one() {}
    assert_eq!(*out.lock().unwrap(), [3, 2, 1]);
    assert!(!first.lower(Priority::BoundSoon), "it has run");
}

/// A worker of the `Blocking` band alone takes nothing else, and never a wake-up meant for
/// the others.
#[test]
fn a_reserved_worker_serves_only_blocking_jobs() {
    use std::sync::mpsc;
    use std::time::Duration;
    let q = BuildQueue::new();
    let reserved = q.worker_between(Priority::Blocking, Priority::Blocking);
    let normal = q.worker_between(Priority::BoundSoon, Priority::Blocking);
    let threads = [
        std::thread::Builder::new().name("reserved".into()).spawn(move || reserved.run()).unwrap(),
        std::thread::Builder::new().name("normal".into()).spawn(move || normal.run()).unwrap(),
    ];
    let name = || std::thread::current().name().unwrap_or_default().to_owned();
    for i in 0..200 {
        let (tx, rx) = mpsc::channel();
        let priority = if i % 2 == 0 { Priority::Foreground } else { Priority::BoundSoon };
        q.submit(priority, Box::new(move || tx.send(name()).unwrap())).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).expect("the normal worker runs it"), "normal");
    }
    // with the normal worker busy, the reserved one takes a job the title stands still for
    let ((busy_tx, busy_rx), (go_tx, go_rx)) = (mpsc::channel(), mpsc::channel::<()>());
    q.submit(Priority::Foreground, Box::new(move || {
        busy_tx.send(()).unwrap();
        let _ = go_rx.recv();
    })).unwrap();
    busy_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    let (tx, rx) = mpsc::channel();
    let later = tx.clone();
    q.submit(Priority::Foreground, Box::new(move || later.send(name()).unwrap())).unwrap();
    q.submit(Priority::Blocking, Box::new(move || tx.send(name()).unwrap())).unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(10)).expect("the reserved worker runs it"), "reserved");
    drop(go_tx);
    assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), "normal");
    q.shutdown();
    threads.into_iter().for_each(|t| t.join().unwrap());
}

#[test]
fn preload_jobs_run_in_earlier_first_use_order() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    q.submit_ranked(Priority::Preload, None, record(&out, 1)).unwrap();
    q.submit_ranked(Priority::Preload, Some(20), record(&out, 2)).unwrap();
    q.submit_ranked(Priority::Preload, Some(3), record(&out, 3)).unwrap();
    while q.try_run_one_between(Priority::Preload, Priority::Preload) {}
    assert_eq!(*out.lock().unwrap(), [3, 2, 1]);
}

#[test]
fn preload_rank_ties_and_unranked_jobs_are_fifo() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    q.submit_ranked(Priority::Preload, None, record(&out, 1)).unwrap();
    q.submit_ranked(Priority::Preload, Some(4), record(&out, 2)).unwrap();
    q.submit_ranked(Priority::Preload, Some(4), record(&out, 3)).unwrap();
    q.submit_ranked(Priority::Preload, None, record(&out, 4)).unwrap();
    while q.try_run_one_between(Priority::Preload, Priority::Preload) {}
    assert_eq!(*out.lock().unwrap(), [2, 3, 1, 4]);
    assert_eq!(
        q.ranked_preload_stats(),
        RankedPreloadSnapshot { submissions: 2, started: 2, promoted: 0 },
    );
}

#[test]
fn only_queued_ranked_preloads_are_reported() {
    let q = BuildQueue::new();
    let unranked = q.submit_ranked(Priority::Preload, None, Box::new(|| {})).unwrap();
    assert!(!q.has_ranked_preloads_queued());

    let promoted = q.submit_ranked(Priority::Preload, Some(1), Box::new(|| {})).unwrap();
    assert!(q.has_ranked_preloads_queued());
    assert!(promoted.promote(Priority::Foreground));
    assert!(!q.has_ranked_preloads_queued(), "a promoted job left the preload band");

    let cancelled = q.submit_ranked(Priority::Preload, Some(2), Box::new(|| {})).unwrap();
    assert!(q.has_ranked_preloads_queued());
    assert!(cancelled.cancel());
    assert!(!q.has_ranked_preloads_queued(), "a cancelled job left the authoritative queue");

    q.submit_ranked(Priority::Preload, Some(3), Box::new(|| {})).unwrap();
    assert!(q.try_run_one_between(Priority::Preload, Priority::Preload));
    assert!(!q.has_ranked_preloads_queued(), "a dequeued job is already running, not queued");
    assert_eq!(unranked.status(), JobStatus::Queued, "the ranked job ran before unranked work");
}

#[test]
fn promoted_and_cancelled_ranked_tickets_go_stale() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    let promoted = q.submit_ranked(Priority::Preload, Some(0), record(&out, 1)).unwrap();
    let cancelled = q.submit_ranked(Priority::Preload, Some(1), record(&out, 2)).unwrap();
    q.submit_ranked(Priority::Preload, Some(2), record(&out, 3)).unwrap();
    assert!(promoted.promote(Priority::Foreground));
    assert!(cancelled.cancel());
    assert!(q.try_run_one_between(Priority::Preload, Priority::Preload));
    assert!(!q.try_run_one_between(Priority::Preload, Priority::Preload));
    assert!(q.try_run_one_between(Priority::Foreground, Priority::Foreground));
    assert_eq!(*out.lock().unwrap(), [3, 1]);
    assert_eq!(
        q.ranked_preload_stats(),
        RankedPreloadSnapshot { submissions: 3, started: 1, promoted: 1 },
    );
}

#[test]
fn promoted_timing_is_abandoned_for_cancel_shutdown_and_refusal() {
    let q = BuildQueue::new();
    let cancelled = q.submit(Priority::Speculative, Box::new(|| panic!("must not run"))).unwrap();
    assert!(cancelled.promote(Priority::Foreground));
    assert_eq!(cancelled.status(), JobStatus::Queued);
    assert!(cancelled.cancel());
    assert_eq!(cancelled.wait(), JobStatus::Cancelled);

    let shutdown = q.submit(Priority::Preload, Box::new(|| panic!("must not run"))).unwrap();
    assert!(shutdown.promote(Priority::BoundSoon));
    assert_eq!(shutdown.status(), JobStatus::Queued);
    q.shutdown();
    assert_eq!(shutdown.wait(), JobStatus::Cancelled);
    assert!(q.submit(Priority::Foreground, Box::new(|| {})).is_none());
}

#[test]
fn promotion_is_monotonic_and_joins_the_new_priority_fifo() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    q.submit(Priority::Foreground, record(&out, 1)).unwrap();
    let promoted = q.submit(Priority::Speculative, record(&out, 2)).unwrap();
    assert!(promoted.promote(Priority::Foreground));
    assert!(promoted.promote(Priority::Preload), "a lower request leaves it promoted");
    while q.try_run_one() {}
    assert_eq!(*out.lock().unwrap(), [1, 2]);
}

#[test]
fn foreground_worker_band_is_not_trapped_by_preload_work() {
    let q = BuildQueue::new();
    let normal = q.worker_between(Priority::BoundSoon, Priority::Foreground);
    let preload = q.worker_between(Priority::Speculative, Priority::Preload);
    let normal_thread = std::thread::Builder::new().name("normal-band".into()).spawn(move || normal.run()).unwrap();
    let preload_thread = std::thread::Builder::new().name("preload-band".into()).spawn(move || preload.run()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    for (priority, label) in [(Priority::Preload, "preload"), (Priority::Foreground, "foreground")] {
        let tx = tx.clone();
        q.submit(priority, Box::new(move || {
            tx.send((label, std::thread::current().name().unwrap().to_string())).unwrap();
        })).unwrap();
    }
    let mut ran = vec![
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
    ];
    ran.sort_unstable();
    assert_eq!(ran, [("foreground", "normal-band".into()), ("preload", "preload-band".into())]);
    q.shutdown();
    normal_thread.join().unwrap();
    preload_thread.join().unwrap();
}

#[test]
fn conditional_foreground_worker_retires_without_stopping_the_queue() {
    let q = BuildQueue::new();
    let keep = Arc::new(AtomicBool::new(true));
    let worker = q.worker_between(Priority::BoundSoon, Priority::Foreground);
    let worker_keep = keep.clone();
    let thread = std::thread::spawn(move || worker.run_while(|| worker_keep.load(Ordering::Acquire)));
    let preload = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    q.submit(Priority::Foreground, Box::new(move || tx.send(()).unwrap())).unwrap();
    rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    assert_eq!(preload.status(), JobStatus::Queued, "the replacement stays in its priority band");
    keep.store(false, Ordering::Release);
    thread.join().unwrap();
    assert!(q.try_run_one_between(Priority::Preload, Priority::Preload), "retirement leaves the queue usable");
}

#[test]
fn promoted_preload_moves_to_the_foreground_worker_band() {
    let q = BuildQueue::new();
    let ran = Arc::new(AtomicBool::new(false));
    let mark = ran.clone();
    let job = q.submit(Priority::Preload, Box::new(move || mark.store(true, Ordering::Release))).unwrap();
    assert!(job.promote(Priority::Foreground));
    assert!(!q.try_run_one_between(Priority::Speculative, Priority::Preload));
    assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert!(ran.load(Ordering::Acquire));
}

#[test]
fn job_ids_are_stable_and_not_reused() {
    let q = BuildQueue::new();
    let a = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
    let b = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
    assert_ne!(a.id(), b.id());
    let id = a.id();
    assert!(a.cancel());
    assert_eq!(a.id(), id);
}

#[test]
fn only_a_queued_job_can_be_cancelled() {
    let q = BuildQueue::new();
    let cancelled = q.submit(Priority::Preload, Box::new(|| panic!("must not run"))).unwrap();
    assert!(cancelled.cancel());
    assert_eq!(cancelled.wait(), JobStatus::Cancelled);

    let running = Arc::new(AtomicBool::new(false));
    let finish = Arc::new((Mutex::new(false), Condvar::new()));
    let (seen, gate) = (running.clone(), finish.clone());
    let handle = q.submit(Priority::Foreground, Box::new(move || {
        seen.store(true, Ordering::Release);
        let mut open = gate.0.lock().unwrap();
        while !*open {
            open = gate.1.wait(open).unwrap();
        }
    })).unwrap();
    let worker = q.worker();
    let thread = std::thread::spawn(move || worker.run());
    while !running.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    assert_eq!(handle.status(), JobStatus::Running);
    assert!(!handle.cancel());
    *finish.0.lock().unwrap() = true;
    finish.1.notify_all();
    assert_eq!(handle.wait(), JobStatus::Complete);
    q.shutdown();
    thread.join().unwrap();
}

#[test]
fn a_panicking_job_completes_and_the_worker_continues() {
    let q = BuildQueue::new();
    let panicked = q.submit(Priority::Foreground, Box::new(|| panic!("expected"))).unwrap();
    let ran = Arc::new(AtomicBool::new(false));
    let mark = ran.clone();
    let after = q.submit(Priority::BoundSoon, Box::new(move || mark.store(true, Ordering::Release))).unwrap();
    assert!(q.try_run_one());
    assert_eq!(panicked.wait(), JobStatus::Panicked);
    assert!(q.try_run_one());
    assert_eq!(after.wait(), JobStatus::Complete);
    assert!(ran.load(Ordering::Acquire));
}

#[test]
fn shutdown_cancels_queued_work_and_wakes_workers() {
    let q = BuildQueue::new();
    let a = q.submit(Priority::Foreground, Box::new(|| panic!("must not run"))).unwrap();
    let b = q.submit(Priority::Speculative, Box::new(|| panic!("must not run"))).unwrap();
    let worker = q.worker();
    q.shutdown();
    let thread = std::thread::spawn(move || worker.run());
    assert_eq!(a.wait(), JobStatus::Cancelled);
    assert_eq!(b.wait(), JobStatus::Cancelled);
    assert!(q.submit(Priority::Foreground, Box::new(|| {})).is_none());
    thread.join().unwrap();
}

#[test]
fn idle_worker_retires_after_timeout_and_wake_callback_tracks_pending_counts() {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    let wakes = Arc::new(Mutex::new(Vec::<(Priority, [usize; Priority::COUNT])>::new()));
    let wakes_cb = wakes.clone();
    let q = BuildQueue::with_wake(move |priority, pending| {
        wakes_cb.lock().unwrap().push((priority, pending));
    });

    // Pending counts track submit, promote, lower, and cancel accurately.
    let a = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
    let b = q.submit(Priority::Blocking, Box::new(|| {})).unwrap();
    assert!(a.promote(Priority::Foreground));
    assert!(b.lower(Priority::BoundSoon));
    assert!(a.cancel());
    assert!(b.cancel());
    let recorded = wakes.lock().unwrap().clone();
    assert_eq!(recorded[0], (Priority::Preload, [0, 1, 0, 0, 0]));
    assert_eq!(recorded[1], (Priority::Blocking, [0, 1, 0, 0, 1]));
    assert_eq!(recorded[2], (Priority::Foreground, [0, 0, 0, 1, 1]));
    assert_eq!(recorded[3], (Priority::BoundSoon, [0, 0, 1, 1, 0]));

    let takes = Arc::new(AtomicUsize::new(0));
    let dones = Arc::new(AtomicUsize::new(0));
    let retired = Arc::new(AtomicUsize::new(0));
    let (t_ref, d_ref, r_ref) = (takes.clone(), dones.clone(), retired.clone());
    let worker = q.worker_between(Priority::BoundSoon, Priority::Blocking);
    let thread = std::thread::spawn(move || {
        worker.run_until_idle(
            Duration::from_millis(25),
            move || { t_ref.fetch_add(1, Ordering::Relaxed); },
            move || { d_ref.fetch_add(1, Ordering::Relaxed); },
            move || {
                r_ref.fetch_add(1, Ordering::Relaxed);
                true
            },
        );
    });

    let j1 = q.submit(Priority::Foreground, Box::new(|| {})).unwrap();
    let j2 = q.submit(Priority::BoundSoon, Box::new(|| {})).unwrap();
    assert_eq!(j1.wait(), JobStatus::Complete);
    assert_eq!(j2.wait(), JobStatus::Complete);

    // Worker must retire cleanly on its own after the 25 ms idle timeout without shutting down `q`.
    thread.join().unwrap();
    assert_eq!(takes.load(Ordering::Relaxed), 2);
    assert_eq!(dones.load(Ordering::Relaxed), 2);
    assert_eq!(retired.load(Ordering::Relaxed), 1);

    // Queue remains usable after worker retirement.
    let j3 = q.submit(Priority::Foreground, Box::new(|| {})).unwrap();
    assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Blocking));
    assert_eq!(j3.wait(), JobStatus::Complete);
}

#[test]
fn idle_poll_defers_retirement_while_paused_and_resumes_without_external_wake() {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    let q = Arc::new(BuildQueue::new());
    let paused = Arc::new(AtomicBool::new(true));
    let resumed_submitted = Arc::new(AtomicBool::new(false));
    let ran = Arc::new(AtomicUsize::new(0));
    let retired = Arc::new(AtomicUsize::new(0));

    let q_poll = q.clone();
    let paused_poll = paused.clone();
    let resumed_poll = resumed_submitted.clone();
    let ran_poll = ran.clone();
    let retired_cb = retired.clone();

    let worker = q.worker_between(Priority::Speculative, Priority::Preload);
    let thread = std::thread::spawn(move || {
        worker.run_until_idle_with_poll(
            Duration::from_millis(30),
            Duration::from_millis(10),
            move || {
                if paused_poll.load(Ordering::Acquire) {
                    return true;
                }
                if !resumed_poll.swap(true, Ordering::AcqRel) {
                    let ran = ran_poll.clone();
                    let _ = q_poll.submit_ranked(
                        Priority::Preload,
                        Some(0),
                        Box::new(move || {
                            ran.fetch_add(1, Ordering::AcqRel);
                        }),
                    );
                    return true;
                }
                false
            },
            || {},
            || {},
            move || {
                retired_cb.fetch_add(1, Ordering::AcqRel);
                true
            },
        );
    });

    // Stay paused well past the 30 ms idle timeout: worker must stay alive instead of retiring.
    std::thread::sleep(Duration::from_millis(90));
    assert_eq!(retired.load(Ordering::Acquire), 0, "paused work must defer worker retirement");
    assert_eq!(ran.load(Ordering::Acquire), 0);

    // Clear pause without calling submit/wake from outside: worker's own poll must resume work
    // and then retire cleanly once drained.
    paused.store(false, Ordering::Release);
    thread.join().unwrap();
    assert_eq!(ran.load(Ordering::Acquire), 1, "resumed job must execute via idle poll");
    assert_eq!(retired.load(Ordering::Acquire), 1, "worker must retire once paused work drains");
}

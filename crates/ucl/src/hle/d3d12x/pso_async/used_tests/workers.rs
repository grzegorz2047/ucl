use super::*;

static WORKER_SATURATION_LOCK: Mutex<()> = Mutex::new(());

/// Normal workers parked at the huge-driver-compile gate leave their priority band live, and
/// the bounded replacement workers retire after the gate opens.
#[test]
fn parked_normal_workers_leave_the_queue_to_bounded_helpers() {
    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::time::{Duration, Instant};

    struct OpenGate(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for OpenGate {
        fn drop(&mut self) {
            *self.0 .0.lock().unwrap() = true;
            self.0 .1.notify_all();
        }
    }

    let outside = parked_for_big_compile();
    assert!(outside.0.is_none(), "a title/test thread must not start a replacement");
    drop(outside);

    start_normal_workers();
    let n = normal_target();
    let (started_tx, started_rx) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let open = OpenGate(gate.clone());
    for _ in 0..n {
        let (tx, gate) = (started_tx.clone(), gate.clone());
        queue().submit(Priority::Foreground, Box::new(move || {
            let _parked = parked_for_big_compile();
            tx.send(()).unwrap();
            let mut open = gate.0.lock().unwrap();
            while !*open {
                open = gate.1.wait(open).unwrap();
            }
        })).unwrap();
    }
    for _ in 0..n {
        started_rx.recv_timeout(Duration::from_secs(10)).expect("every blocker parked");
    }
    assert!(NORMAL.counts().helpers <= n, "replacement count is bounded by the normal pool");
    let (ran_tx, ran_rx) = mpsc::channel();
    queue().submit(Priority::Foreground, Box::new(move || ran_tx.send(()).unwrap())).unwrap();
    ran_rx.recv_timeout(Duration::from_secs(10)).expect("a replacement served the queue");
    drop(open);

    let deadline = Instant::now() + Duration::from_secs(10);
    while *NORMAL.counts() != (PoolCounts { parked: 0, helpers: 0 }) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(*NORMAL.counts(), PoolCounts { parked: 0, helpers: 0 }, "replacement workers retired");
}

/// With every worker busy with what nobody stands still for, and the reserved ones with split
/// programs, a build a thread waits for still finds a worker, which takes nothing else.
#[test]
fn a_busy_reserved_worker_is_replaced_by_one_for_waited_builds_only() {
    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::time::{Duration, Instant};
    const LONG: Duration = Duration::from_secs(10);

    start_normal_workers();
    let name = || std::thread::current().name().unwrap_or_default().to_owned();
    // every normal worker, then every reserved one
    let (held_tx, held_rx) = mpsc::channel();
    let mut gates = Vec::new();
    let mut hold = |priority, parks: bool, count: usize| {
        for _ in 0..count {
            let ((go_tx, go_rx), held) = (mpsc::channel::<()>(), held_tx.clone());
            gates.push(go_tx);
            queue().submit(priority, Box::new(move || {
                let _parked = parks.then(parked_for_pieces);
                held.send(std::thread::current().name().unwrap_or_default().to_owned()).unwrap();
                let _ = go_rx.recv();
            })).unwrap();
        }
        (0..count).map(|_| held_rx.recv_timeout(LONG).expect("a worker takes it")).collect::<Vec<_>>()
    };
    hold(Priority::Foreground, false, normal_target());
    let reserved = hold(Priority::Blocking, true, blocking_workers(crate::util::under_wine()));
    assert!(reserved.iter().all(|n| n.starts_with("ucl-pso-now-")), "{reserved:?}");
    let (tx, rx) = mpsc::channel();
    let later = tx.clone();
    queue().submit(Priority::Foreground, Box::new(move || later.send((1, name())).unwrap())).unwrap();
    queue().submit(Priority::Blocking, Box::new(move || tx.send((2, name())).unwrap())).unwrap();
    let (id, by) = rx.recv_timeout(LONG).expect("a replacement takes it");
    assert!(id == 2 && by.starts_with("ucl-pso-now-"), "{id} by {by}");
    assert!(rx.recv_timeout(Duration::from_millis(600)).is_err(), "nobody is left for the other one");
    drop(gates);
    assert_eq!(rx.recv_timeout(LONG).unwrap().0, 1);
    let deadline = Instant::now() + LONG;
    while *RESERVED.counts() != (PoolCounts { parked: 0, helpers: 0 }) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(*RESERVED.counts(), PoolCounts { parked: 0, helpers: 0 });
}

/// A queued normal worker job whose stand-in was released before a worker starts it is
/// skipped as orphaned instead of entering the compiler.
#[test]
fn a_released_queued_pipeline_is_not_built_by_normal_workers() {
    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let n = normal_target();
    let (started_tx, started_rx) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let mut blockers = Vec::with_capacity(n);
    for k in 0..n {
        let standin = 0x7E57_9720usize + k;
        let started_tx = started_tx.clone();
        let gate = gate.clone();
        submit(standin, false, Box::new(move || {
            let _ = started_tx.send(());
            let mut open = gate.0.lock().unwrap();
            while !*open {
                open = gate.1.wait(open).unwrap();
            }
            0x9720 + k
        }));
        blockers.push(standin);
    }
    for _ in 0..n {
        started_rx.recv_timeout(Duration::from_secs(10)).expect("normal workers saturated");
    }

    let target = 0x7E57_97FFusize;
    let ran = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let ran_job = ran.clone();
    let drop_flag = DropFlag(dropped.clone());
    submit(target, false, Box::new(move || {
        let _keep = &drop_flag;
        ran_job.store(true, Ordering::Release);
        0x9721
    }));
    assert_eq!(released(target), 0);

    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();

    let deadline = Instant::now() + Duration::from_secs(10);
    while !dropped.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(dropped.load(Ordering::Acquire), "queued orphan job was never drained");
    assert!(!ran.load(Ordering::Acquire), "released job reached the compiler");

    for standin in blockers {
        let start = Instant::now();
        while is_pending(standin) && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let _ = released(standin);
    }
}

#[test]
fn released_queued_pipeline_drops_job_immediately_before_workers_drain() {
    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct OpenGate(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for OpenGate {
        fn drop(&mut self) {
            *self.0 .0.lock().unwrap() = true;
            self.0 .1.notify_all();
        }
    }

    // Saturate normal workers and verify released() drops the queued job immediately.
    let n = normal_target();
    let (started_tx, started_rx) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let open_normal = OpenGate(gate.clone());
    let mut blockers = Vec::with_capacity(n);
    for k in 0..n {
        let standin = 0x7E57_A100usize + k;
        let (tx, g) = (started_tx.clone(), gate.clone());
        submit(standin, false, Box::new(move || {
            let _ = tx.send(());
            let mut open = g.0.lock().unwrap();
            while !*open {
                open = g.1.wait(open).unwrap();
            }
            0xA100 + k
        }));
        blockers.push(standin);
    }
    for _ in 0..n {
        started_rx.recv_timeout(Duration::from_secs(10)).expect("normal workers saturated");
    }
    let target_n = 0x7E57_A1FFusize;
    let (ran_n, dropped_n) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (ran_job, flag_n) = (ran_n.clone(), DropFlag(dropped_n.clone()));
    submit(target_n, false, Box::new(move || {
        let _keep = &flag_n;
        ran_job.store(true, Ordering::Release);
        0xA1FF
    }));
    assert_eq!(released(target_n), 0);
    assert!(dropped_n.load(Ordering::Acquire), "normal queued job was not dropped immediately on released()");
    drop(open_normal);
    assert!(!ran_n.load(Ordering::Acquire));
    for standin in blockers {
        let start = Instant::now();
        while is_pending(standin) && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let _ = released(standin);
    }

    // Saturate preload workers and verify released() drops the preloaded job immediately.
    let m = (crate::gpu::recomp::dxc::compile_threads() / 4).clamp(2, 4);
    let (p_tx, p_rx) = mpsc::channel();
    let p_gate = Arc::new((Mutex::new(false), Condvar::new()));
    let open_pre = OpenGate(p_gate.clone());
    let mut p_blockers = Vec::with_capacity(m);
    for k in 0..m {
        let standin = 0x7E57_A200usize + k;
        let key = 0x5EED_A200u64 + k as u64;
        used::earlier_run_used(key);
        let (tx, g) = (p_tx.clone(), p_gate.clone());
        submit_lazy(standin, false, Box::new(move || {
            let _ = tx.send(());
            let mut open = g.0.lock().unwrap();
            while !*open {
                open = g.1.wait(open).unwrap();
            }
            0xA200 + k
        }), key);
        p_blockers.push(standin);
    }
    for _ in 0..m {
        p_rx.recv_timeout(Duration::from_secs(10)).expect("preload workers saturated");
    }
    let target_p = 0x7E57_A2FFusize;
    let key_p = 0x5EED_A2FFu64;
    used::earlier_run_used(key_p);
    let (ran_p, dropped_p) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let (ran_job, flag_p) = (ran_p.clone(), DropFlag(dropped_p.clone()));
    submit_lazy(target_p, false, Box::new(move || {
        let _keep = &flag_p;
        ran_job.store(true, Ordering::Release);
        0xA2FF
    }), key_p);
    assert_eq!(released(target_p), 0);
    assert!(dropped_p.load(Ordering::Acquire), "preload queued job was not dropped immediately on released()");
    drop(open_pre);
    assert!(!ran_p.load(Ordering::Acquire));
    for standin in p_blockers {
        let start = Instant::now();
        while is_pending(standin) && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let _ = released(standin);
    }
}

#[test]
fn worker_idle_secs_parsing_and_band_retirement_respawns_on_demand() {
    use std::time::{Duration, Instant};

    assert_eq!(parse_worker_idle_secs(None), Some(Duration::from_secs(DEFAULT_WORKER_IDLE_SECS)));
    assert_eq!(parse_worker_idle_secs(Some("0")), None);
    assert_eq!(parse_worker_idle_secs(Some(" 45\n")), Some(Duration::from_secs(45)));
    assert_eq!(parse_worker_idle_secs(Some("bad")), Some(Duration::from_secs(DEFAULT_WORKER_IDLE_SECS)));

    let band: &'static WorkerBand = Box::leak(Box::new(WorkerBand::new(
        Priority::BoundSoon,
        Priority::Blocking,
        "ucl-pso-idle-test-",
        None,
        false,
    )));
    let q_cell: &'static OnceLock<BuildQueue> = Box::leak(Box::new(OnceLock::new()));
    let idle = Duration::from_millis(25);
    let q = q_cell.get_or_init(|| {
        BuildQueue::with_wake(move |_priority, pending| {
            let want = pending[Priority::BoundSoon.index()]
                + pending[Priority::Foreground.index()]
                + pending[Priority::Blocking.index()];
            if want > 0 {
                if let Some(q) = q_cell.get() {
                    let _ = band.ensure_with_stack(q, want, 4, Some(idle), None);
                }
            }
        })
    });

    // Burst of 4 blocking jobs scales the band up to 4 concurrent workers.
    let (started_tx, started_rx) = mpsc::channel();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let (tx, g) = (started_tx.clone(), gate.clone());
        handles.push(
            q.submit(Priority::Foreground, Box::new(move || {
                tx.send(std::thread::current().name().unwrap_or_default().to_owned()).unwrap();
                let mut open = g.0.lock().unwrap();
                while !*open {
                    open = g.1.wait(open).unwrap();
                }
            }))
            .unwrap(),
        );
    }
    for _ in 0..4 {
        let name = started_rx.recv_timeout(Duration::from_secs(5)).expect("elastic worker started");
        assert!(name.starts_with("ucl-pso-idle-test-"), "unexpected worker name: {name}");
    }
    assert_eq!(band.live_count(), 4);
    *gate.0.lock().unwrap() = true;
    gate.1.notify_all();
    for h in handles {
        assert_eq!(h.wait(), super::super::super::build_queue::JobStatus::Complete);
    }

    // All 4 workers retire cleanly after the short idle timeout.
    let deadline = Instant::now() + Duration::from_secs(5);
    while band.live_count() != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(band.live_count(), 0, "idle workers did not retire");
    assert_eq!(band.retired_total(), 4);

    // Stress submit-vs-retire boundary: zero lost wakeups across repeated bursts.
    for round in 0..20usize {
        if round % 3 == 0 {
            std::thread::sleep(Duration::from_millis(26));
        } else if round % 3 == 1 {
            std::thread::sleep(Duration::from_millis(12));
        }
        let burst = (round % 3) + 1;
        let ran = Arc::new(AtomicUsize::new(0));
        let mut jobs = Vec::with_capacity(burst);
        for _ in 0..burst {
            let ran = ran.clone();
            jobs.push(
                q.submit(Priority::Foreground, Box::new(move || {
                    ran.fetch_add(1, Ordering::Relaxed);
                }))
                .unwrap(),
            );
        }
        for j in jobs {
            assert_eq!(j.wait(), super::super::super::build_queue::JobStatus::Complete);
        }
        assert_eq!(ran.load(Ordering::Relaxed), burst);
    }

    // After the final burst, all respawned workers retire back to 0.
    let deadline = Instant::now() + Duration::from_secs(5);
    while band.live_count() != 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(band.live_count(), 0, "respawned workers did not retire after stress bursts");
    assert!(band.retired_total() > 4);
    q.shutdown();
}

#[test]
fn pso_worker_target_caps_defaults_and_honors_explicit_override() {
    assert_eq!(default_pso_threads(2), 2);
    assert_eq!(default_pso_threads(4), 2);
    assert_eq!(default_pso_threads(6), 2);
    assert_eq!(default_pso_threads(8), 4);
    assert_eq!(default_pso_threads(10), 6);
    assert_eq!(default_pso_threads(16), 6);
    assert_eq!(default_pso_threads(32), 6);

    assert_eq!(parse_pso_threads(None, 16), 6);
    assert_eq!(parse_pso_threads(Some(""), 16), 6);
    assert_eq!(parse_pso_threads(Some("0"), 16), 6);
    assert_eq!(parse_pso_threads(Some("bad"), 16), 6);
    assert_eq!(parse_pso_threads(Some("1"), 16), 1);
    assert_eq!(parse_pso_threads(Some(" 12 "), 16), 12);
    assert_eq!(parse_pso_threads(Some("999"), 16), 64);
}

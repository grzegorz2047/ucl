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
        used_pipelines::earlier_run_used(key);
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
    used_pipelines::earlier_run_used(key_p);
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

/// A thread can be created and never run (Wine without sockets for its pipes): such a worker must
/// not keep its place, or a wanted build waits for good.
#[test]
fn a_worker_that_never_reports_gives_its_place_to_another() {
    use std::time::Duration;
    let band: &'static WorkerBand = Box::leak(Box::new(WorkerBand::new(Priority::BoundSoon, Priority::Blocking, "ucl-pso-lost-test-", None, false)));
    let q = BuildQueue::new();
    let idle = Some(Duration::from_secs(60));
    let lost = band.pretend_starting();
    let job = q.submit(Priority::Blocking, Box::new(|| ())).unwrap();
    // It may still come: nobody is started in its place yet.
    assert_eq!(band.give_up_lost(Duration::from_secs(60)), 0);
    assert_eq!(band.ensure_with_stack(&q, 1, 1, idle, None), 1);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(job.try_status(), Some(super::super::super::build_queue::JobStatus::Queued));
    // Given up, its place goes to a worker that builds.
    assert_eq!(band.give_up_lost(Duration::from_millis(1)), 1);
    assert_eq!(band.live_count(), 0);
    assert_eq!(band.ensure_with_stack(&q, 1, 1, idle, None), 1);
    assert_eq!(job.wait(), super::super::super::build_queue::JobStatus::Complete);
    assert_eq!(band.give_up_lost(Duration::ZERO), 0, "the one that runs has reported");
    // Late after all: it counts again.
    band.pretend_started(lost);
    assert_eq!(band.live_count(), 2);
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

/// `UCL_PSO_NORMAL_BELOW_NORMAL` defaults OFF (`NORMAL` pool workers remain at
/// `THREAD_PRIORITY_NORMAL`), and when enabled (`1`/`on`/`true`), `NORMAL` pool workers run
/// background builds at `THREAD_PRIORITY_BELOW_NORMAL`, dynamically boost to
/// `THREAD_PRIORITY_NORMAL` when a title thread wants the in-flight build (avoiding priority
/// inversion), demote on `leave()`, and restore `THREAD_PRIORITY_BELOW_NORMAL` in
/// `RunningBuild::drop` even if the build finishes while still wanted.
#[test]
fn normal_workers_run_below_normal_and_boost_when_wanted() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        THREAD_PRIORITY_NORMAL,
    };
    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // 0. Env parser defaults OFF and accepts 1 / on / true.
    assert!(!parse_normal_below_normal(None));
    assert!(!parse_normal_below_normal(Some("")));
    assert!(!parse_normal_below_normal(Some("0")));
    assert!(!parse_normal_below_normal(Some("off")));
    assert!(!parse_normal_below_normal(Some("false")));
    assert!(parse_normal_below_normal(Some("1")));
    assert!(parse_normal_below_normal(Some(" 1\n")));
    assert!(parse_normal_below_normal(Some("on")));
    assert!(parse_normal_below_normal(Some("ON")));
    assert!(parse_normal_below_normal(Some("true")));
    assert!(parse_normal_below_normal(Some("TRUE")));

    // Helper: spawn a fresh isolated `WorkerBand` bound to `&NORMAL` and observe its OS priority
    // without depending on any pre-existing global workers.
    let probe_fresh_normal_band_prio = |prefix: &'static str| -> i32 {
        let band: &'static WorkerBand = Box::leak(Box::new(WorkerBand::new(
            Priority::BoundSoon,
            Priority::Blocking,
            prefix,
            Some(&NORMAL),
            false,
        )));
        let q = BuildQueue::new();
        assert_eq!(band.ensure_with_stack(&q, 1, 1, None, None), 1);
        let (tx, rx) = mpsc::channel();
        let h = q
            .submit(Priority::BoundSoon, Box::new(move || {
                tx.send(unsafe { GetThreadPriority(GetCurrentThread()) }).unwrap();
            }))
            .unwrap();
        let prio = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("fresh band worker ran");
        assert_eq!(h.wait(), super::super::super::build_queue::JobStatus::Complete);
        q.shutdown();
        prio
    };

    struct OpenGate(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for OpenGate {
        fn drop(&mut self) {
            *self.0 .0.lock().unwrap() = true;
            self.0 .1.notify_all();
        }
    }

    let n = normal_target();
    let saturate_normal_pool = || -> Vec<i32> {
        let (all_tx, all_rx) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let open = OpenGate(gate.clone());
        let mut checks = Vec::with_capacity(n);
        for _ in 0..n {
            let (tx, g) = (all_tx.clone(), gate.clone());
            let b = Arc::new(Build::new(
                Box::new(move || {
                    tx.send(unsafe { GetThreadPriority(GetCurrentThread()) }).unwrap();
                    let mut open = g.0.lock().unwrap();
                    while !*open {
                        open = g.1.wait(open).unwrap();
                    }
                    0xCAFE
                }),
                false,
            ));
            schedule(&b, Priority::BoundSoon, false, None);
            checks.push(b);
        }
        let mut observed = Vec::with_capacity(n);
        for _ in 0..n {
            observed.push(
                all_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("all NORMAL workers checked"),
            );
        }
        drop(open);
        for b in checks {
            let mut d = b.done.lock().unwrap();
            while !*d {
                d = b.cv.wait(d).unwrap();
            }
        }
        observed
    };

    // 1. Disabled (default OFF): fresh NORMAL WorkerBand and global NORMAL builds stay NORMAL
    //    both during and after RunningBuild::drop.
    {
        let _off = NormalBelowNormalOverride::set(false);
        assert_eq!(
            probe_fresh_normal_band_prio("ucl-pso-prio-off-"),
            THREAD_PRIORITY_NORMAL,
            "fresh NORMAL WorkerBand must stay THREAD_PRIORITY_NORMAL when UCL_PSO_NORMAL_BELOW_NORMAL is off"
        );
        start_normal_workers();
        let (tx, rx) = mpsc::channel();
        let off_build = Arc::new(Build::new(
            Box::new(move || {
                tx.send(unsafe { GetThreadPriority(GetCurrentThread()) }).unwrap();
                0xABCD
            }),
            false,
        ));
        schedule(&off_build, Priority::BoundSoon, false, None);
        let prio = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("off build ran");
        assert_eq!(prio, THREAD_PRIORITY_NORMAL, "default-OFF NORMAL build must stay THREAD_PRIORITY_NORMAL");
        let mut d = off_build.done.lock().unwrap();
        while !*d {
            d = off_build.cv.wait(d).unwrap();
        }
        drop(d);
        for p in saturate_normal_pool() {
            assert_eq!(p, THREAD_PRIORITY_NORMAL, "default-OFF RunningBuild::drop must not demote NORMAL workers");
        }
    }

    // RAII cleanup: restore global NORMAL pool workers back to THREAD_PRIORITY_NORMAL on exit/unwind.
    struct RestoreGlobalNormal {
        n: usize,
    }
    impl Drop for RestoreGlobalNormal {
        fn drop(&mut self) {
            let _off = NormalBelowNormalOverride::set(false);
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let open = OpenGate(gate.clone());
            let (tx_all, rx_all) = mpsc::channel();
            let mut builds = Vec::with_capacity(self.n);
            for _ in 0..self.n {
                let (tx, g) = (tx_all.clone(), gate.clone());
                let b = Arc::new(Build::new(
                    Box::new(move || {
                        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
                        let _ = tx.send(());
                        let mut open = g.0.lock().unwrap();
                        while !*open {
                            open = g.1.wait(open).unwrap();
                        }
                        0xC0DE
                    }),
                    false,
                ));
                schedule(&b, Priority::BoundSoon, false, None);
                builds.push(b);
            }
            for _ in 0..self.n {
                let _ = rx_all.recv_timeout(std::time::Duration::from_secs(10));
            }
            drop(open);
            for b in builds {
                let mut d = b.done.lock().unwrap();
                while !*d {
                    d = b.cv.wait(d).unwrap();
                }
            }
        }
    }
    let _restore_global = RestoreGlobalNormal { n };

    // 2. Enabled (`UCL_PSO_NORMAL_BELOW_NORMAL=1`): fresh NORMAL WorkerBand starts BELOW_NORMAL,
    //    and in-flight NORMAL builds boost on want(), demote on leave(), and restore on drop.
    let _on = NormalBelowNormalOverride::set(true);
    assert_eq!(
        probe_fresh_normal_band_prio("ucl-pso-prio-on-"),
        THREAD_PRIORITY_BELOW_NORMAL,
        "fresh NORMAL WorkerBand must start at THREAD_PRIORITY_BELOW_NORMAL when enabled"
    );

    // Prime all global NORMAL workers (any worker spawned while OFF drops to BELOW_NORMAL via
    // RunningBuild::drop; freshly spawned workers start at BELOW_NORMAL via WorkerBand).
    let _ = saturate_normal_pool();

    let (phase_tx, phase_rx) = mpsc::channel();
    let (step_tx, step_rx) = mpsc::channel();
    let build = Arc::new(Build::new(
        Box::new(move || {
            let initial = unsafe { GetThreadPriority(GetCurrentThread()) };
            phase_tx.send(initial).unwrap();
            step_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();

            let promoted = unsafe { GetThreadPriority(GetCurrentThread()) };
            phase_tx.send(promoted).unwrap();
            step_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();

            let demoted = unsafe { GetThreadPriority(GetCurrentThread()) };
            phase_tx.send(demoted).unwrap();
            step_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();

            let re_promoted = unsafe { GetThreadPriority(GetCurrentThread()) };
            phase_tx.send(re_promoted).unwrap();
            0xBEEF
        }),
        false,
    ));
    schedule(&build, Priority::BoundSoon, false, None);
    let initial = phase_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("normal worker started build");
    assert_eq!(initial, THREAD_PRIORITY_BELOW_NORMAL, "unwanted NORMAL worker build must run below normal");

    // Promote in-flight via `want()`: worker must immediately boost to THREAD_PRIORITY_NORMAL.
    build.want();
    step_tx.send(()).unwrap();
    let promoted = phase_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("promoted observation");
    assert_eq!(promoted, THREAD_PRIORITY_NORMAL, "wanted build on NORMAL worker must boost to normal priority");

    // Demote in-flight via `leave()`: worker must return to THREAD_PRIORITY_BELOW_NORMAL.
    build.leave();
    step_tx.send(()).unwrap();
    let demoted = phase_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("demoted observation");
    assert_eq!(demoted, THREAD_PRIORITY_BELOW_NORMAL, "leaving want must restore NORMAL worker to below normal");

    // Re-promote and let `run_build` finish while still wanted so `RunningBuild::drop` must restore.
    build.want();
    step_tx.send(()).unwrap();
    let re_promoted = phase_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("re-promoted observation");
    assert_eq!(re_promoted, THREAD_PRIORITY_NORMAL);

    let mut done = build.done.lock().unwrap();
    while !*done {
        done = build.cv.wait(done).unwrap();
    }
    drop(done);
    build.leave();

    // Saturate every `NORMAL` worker simultaneously so the exact worker that ran `build` is checked.
    for prio in saturate_normal_pool() {
        assert_eq!(prio, THREAD_PRIORITY_BELOW_NORMAL, "every NORMAL worker must restore to below-normal after wanted build");
    }
    // Ensure `_on` drops before `_restore_global` runs so restore executes with override OFF.
    drop(_on);
}

#[test]
fn paused_preloads_bounded_weak_set_preserves_rank_order_and_drops_dead_entries() {
    let make_paused = |id: usize, order: &Arc<Mutex<Vec<usize>>>, runs: &Arc<AtomicUsize>| {
        let order = order.clone();
        let runs = runs.clone();
        let b = Arc::new(Build::new(
            Box::new(move || {
                runs.fetch_add(1, Ordering::AcqRel);
                order.lock().unwrap().push(id);
                id + 0x100
            }),
            false,
        ));
        b.paused_preload.store(true, Ordering::Release);
        b
    };

    let order = Arc::new(Mutex::new(Vec::new()));
    let runs_5 = Arc::new(AtomicUsize::new(0));
    let runs_10 = Arc::new(AtomicUsize::new(0));
    let runs_20 = Arc::new(AtomicUsize::new(0));
    let runs_25 = Arc::new(AtomicUsize::new(0));
    let runs_30 = Arc::new(AtomicUsize::new(0));

    let b5 = make_paused(5, &order, &runs_5);
    let b10 = make_paused(10, &order, &runs_10);
    let b20 = make_paused(20, &order, &runs_20);
    let b25 = make_paused(25, &order, &runs_25);
    let b30 = make_paused(30, &order, &runs_30);

    let paused = Mutex::new(PausedPreloads::default());
    {
        let mut p = paused.lock().unwrap();
        p.push_bounded(Some(30), &b30, 3);
        p.push_bounded(Some(10), &b10, 3);
        p.push_bounded(Some(20), &b20, 3);
        // Inserting rank 5 over cap=3 must evict highest-rank 30 and retain 5, 10, 20.
        p.push_bounded(Some(5), &b5, 3);
        assert_eq!(p.len(), 3);

        // Releasing rank 10 drops its `Arc<Build>`; pushing rank 25 reclaims the dead weak entry
        // instead of evicting rank 20.
        drop(b10);
        p.push_bounded(Some(25), &b25, 3);
        assert_eq!(p.len(), 3);
    }

    // Under unhealthy headroom (`headroom_ok == false`), nothing re-enqueues and entries remain intact.
    b20.wanted.store(true, Ordering::Release);
    let q = BuildQueue::new();
    assert_eq!(resume_paused_preloads_on(&q, &paused, 8, false), 0);
    assert_eq!(paused.lock().unwrap().len(), 3);

    // Concurrently demanded build (rank 20) must be skipped by resumption so demand runs once.
    let resumed = resume_paused_preloads_on(&q, &paused, 8, true);
    assert_eq!(resumed, 2, "only live, undemanded ranks 5 and 25 should re-enqueue");
    assert!(paused.lock().unwrap().is_empty());

    // Drain the isolated queue: resumed builds must execute in ascending rank order [5, 25].
    while q.try_run_one_between(Priority::Speculative, Priority::Preload) {}
    assert_eq!(*order.lock().unwrap(), [5, 25]);
    assert_eq!(runs_5.load(Ordering::Acquire), 1);
    assert_eq!(runs_25.load(Ordering::Acquire), 1);
    assert_eq!(runs_10.load(Ordering::Acquire), 0);
    assert_eq!(runs_20.load(Ordering::Acquire), 0);
    assert_eq!(runs_30.load(Ordering::Acquire), 0);

    // Orphaning a paused build lets `prune_paused_preloads_on` clear it cleanly.
    let orphan_runs = Arc::new(AtomicUsize::new(0));
    let b_orphan = make_paused(99, &order, &orphan_runs);
    paused.lock().unwrap().push_bounded(Some(99), &b_orphan, 4);
    assert!(prune_paused_preloads_on(&paused, true));
    b_orphan.orphan.store(true, Ordering::Release);
    assert!(!prune_paused_preloads_on(&paused, true));
    assert!(paused.lock().unwrap().is_empty());
}

#[test]
fn preload_pressure_pauses_drains_and_resumes_independently_while_demand_promotes_once() {
    use std::time::{Duration, Instant};

    let _sat = WORKER_SATURATION_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct ResetPreloadPressure;
    impl Drop for ResetPreloadPressure {
        fn drop(&mut self) {
            used_pipelines::set_force_preload_headroom_off(false);
        }
    }
    let _reset = ResetPreloadPressure;

    let wait_until = |pred: &dyn Fn() -> bool, msg: &str| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !pred() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pred(), "{msg}");
    };
    let make_build = |val: usize, counter: &Arc<AtomicUsize>| {
        let counter = counter.clone();
        Arc::new(Build::new(
            Box::new(move || {
                counter.fetch_add(1, Ordering::AcqRel);
                val
            }),
            false,
        ))
    };

    let c_want = Arc::new(AtomicUsize::new(0));
    let c_bound = Arc::new(AtomicUsize::new(0));
    let c_orphan = Arc::new(AtomicUsize::new(0));
    let c_auto_lo = Arc::new(AtomicUsize::new(0));
    let c_auto_hi = Arc::new(AtomicUsize::new(0));

    let b_want = make_build(0x5101, &c_want);
    let b_bound = make_build(0x5102, &c_bound);
    let b_orphan = make_build(0x5103, &c_orphan);
    let b_auto_lo = make_build(0x5104, &c_auto_lo);
    let b_auto_hi = make_build(0x5105, &c_auto_hi);
    let orphan_weak = Arc::downgrade(&b_orphan);

    // (a) Under memory pressure, preload workers drain all ranked jobs from `queue()` into the
    // bounded weak paused set without building any of them.
    used_pipelines::set_force_preload_headroom_off(true);
    schedule(&b_want, Priority::Preload, true, Some(10));
    schedule(&b_bound, Priority::Preload, true, Some(11));
    schedule(&b_orphan, Priority::Preload, true, Some(12));
    schedule(&b_auto_hi, Priority::Preload, true, Some(30));
    schedule(&b_auto_lo, Priority::Preload, true, Some(20));

    wait_until(
        &|| {
            [&b_want, &b_bound, &b_orphan, &b_auto_lo, &b_auto_hi].iter().all(|b| {
                b.paused_preload.load(Ordering::Acquire)
                    && !b.sent.load(Ordering::Acquire)
                    && b.queued.lock().unwrap().is_none()
            })
        },
        "all ranked preloads must drain out of BuildQueue into paused state under pressure",
    );
    assert!(has_paused_preloads(), "paused preloads must be retained as weak entries");
    assert_eq!(c_want.load(Ordering::Acquire), 0);
    assert_eq!(c_bound.load(Ordering::Acquire), 0);
    assert_eq!(c_orphan.load(Ordering::Acquire), 0);
    assert_eq!(c_auto_lo.load(Ordering::Acquire), 0);
    assert_eq!(c_auto_hi.load(Ordering::Acquire), 0);

    // Dropping a released pipeline while paused frees its `Build` immediately (`Weak` does not pin).
    drop(b_orphan);
    assert!(orphan_weak.upgrade().is_none(), "paused set must not retain strong Arc<Build>");

    // (b) Demand (`Build::want` and `BoundSoon`) bypasses preload pause immediately and runs once.
    b_want.want();
    schedule(&b_bound, Priority::BoundSoon, false, None);
    b_bound.promote(Priority::BoundSoon);
    wait_until(
        &|| b_want.completed.load(Ordering::Acquire) && b_bound.completed.load(Ordering::Acquire),
        "demand builds must bypass preload pause immediately",
    );
    b_want.leave();
    assert_eq!(b_want.real.load(Ordering::Acquire), 0x5101);
    assert_eq!(b_bound.real.load(Ordering::Acquire), 0x5102);
    assert_eq!(c_want.load(Ordering::Acquire), 1, "wanted paused preload must build exactly once");
    assert_eq!(c_bound.load(Ordering::Acquire), 1, "bound paused preload must build exactly once");
    assert_eq!(c_auto_lo.load(Ordering::Acquire), 0, "undemanded preloads remain paused");
    assert_eq!(c_auto_hi.load(Ordering::Acquire), 0, "undemanded preloads remain paused");

    // (c) Restoring healthy headroom resumes remaining paused preloads automatically via the
    // preload worker's periodic poll — with ZERO draws, ZERO demand, and ZERO new submits.
    used_pipelines::set_force_preload_headroom_off(false);
    wait_until(
        &|| b_auto_lo.completed.load(Ordering::Acquire) && b_auto_hi.completed.load(Ordering::Acquire),
        "paused ranked preloads must auto-resume on healthy headroom without any demand arriving",
    );
    assert_eq!(b_auto_lo.real.load(Ordering::Acquire), 0x5104);
    assert_eq!(b_auto_hi.real.load(Ordering::Acquire), 0x5105);
    assert_eq!(c_auto_lo.load(Ordering::Acquire), 1, "resumed preload must build exactly once");
    assert_eq!(c_auto_hi.load(Ordering::Acquire), 1, "resumed preload must build exactly once");
    assert_eq!(c_want.load(Ordering::Acquire), 1, "already-demanded build must not re-run on resume");
    assert_eq!(c_bound.load(Ordering::Acquire), 1, "already-bound build must not re-run on resume");
    assert_eq!(c_orphan.load(Ordering::Acquire), 0, "released build must never run");
    assert!(!b_auto_lo.paused_preload.load(Ordering::Acquire));
    assert!(!b_auto_hi.paused_preload.load(Ordering::Acquire));
}

#[test]
fn preload_pause_dekker_handoff_never_strands_spared_demand() {
    let make_tracked = |val: usize, runs: &Arc<AtomicUsize>| {
        let runs = runs.clone();
        let b = Arc::new(Build::new(
            Box::new(move || {
                runs.fetch_add(1, Ordering::AcqRel);
                val
            }),
            false,
        ));
        b.tracked.store(true, Ordering::Release);
        b.sent.store(true, Ordering::SeqCst);
        b.note_queued();
        b
    };

    // Case A: lock-free spared path observed old `sent == true` (skipping `send_spared`) and
    // published `used = true` before the worker finished clearing `sent`. The Dekker re-check
    // must reclaim `sent = true`, restore `QUEUE_ACTIVE`, skip `PausedPreloads`, and return
    // `BuildNow` so this worker builds it once immediately.
    let paused = Mutex::new(PausedPreloads::default());
    let runs_a = Arc::new(AtomicUsize::new(0));
    let b_a = make_tracked(0x6101, &runs_a);
    let outcome_a = try_pause_preload_with(&b_a, Some(7), &paused, 16, || {
        b_a.used.store(true, Ordering::SeqCst);
    });
    assert_eq!(outcome_a, PauseOutcome::BuildNow);
    assert!(b_a.sent.load(Ordering::Acquire));
    assert!(!b_a.paused_preload.load(Ordering::Acquire));
    assert!(paused.lock().unwrap().is_empty());
    assert_eq!(b_a.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
    assert!(build_queued(&b_a));
    assert_eq!(runs_a.load(Ordering::Acquire), 1);
    assert_eq!(b_a.real.load(Ordering::Acquire), 0x6101);
    assert_eq!(b_a.queue_state.load(Ordering::Acquire), QUEUE_DONE);

    // Case B: lock-free spared path ran after `sent.store(false, SeqCst)` and won `sent = true`.
    // The worker must return `ClaimedByDemand`, leave `paused_preload == false` and
    // `queue_state == QUEUE_IDLE`, and NOT push to `PausedPreloads` or double-build.
    let runs_b = Arc::new(AtomicUsize::new(0));
    let b_b = make_tracked(0x6102, &runs_b);
    let mut claimant_won = false;
    let outcome_b = try_pause_preload_with(&b_b, Some(8), &paused, 16, || {
        b_b.used.store(true, Ordering::SeqCst);
        claimant_won = !b_b.sent.swap(true, Ordering::SeqCst);
    });
    assert!(claimant_won);
    assert_eq!(outcome_b, PauseOutcome::ClaimedByDemand);
    assert!(b_b.sent.load(Ordering::Acquire));
    assert!(!b_b.paused_preload.load(Ordering::Acquire));
    assert!(paused.lock().unwrap().is_empty());
    assert_eq!(b_b.queue_state.load(Ordering::Acquire), QUEUE_IDLE);
    assert!(build_queued(&b_b), "spared claimant runs the build once");
    assert_eq!(runs_b.load(Ordering::Acquire), 1);
    assert_eq!(b_b.real.load(Ordering::Acquire), 0x6102);
    assert_eq!(b_b.queue_state.load(Ordering::Acquire), QUEUE_DONE);

    // Case C: concurrent race between preload pause and lock-free `resolve_spared` sequence.
    // Every build must execute exactly once — never stranded and never double-built.
    for i in 0..32usize {
        let runs = Arc::new(AtomicUsize::new(0));
        let b = make_tracked(0x6200 + i, &runs);
        let local_paused = Arc::new(Mutex::new(PausedPreloads::default()));
        let barrier = Arc::new(std::sync::Barrier::new(2));

        let b_w = b.clone();
        let paused_w = local_paused.clone();
        let bar_w = barrier.clone();
        let worker = std::thread::spawn(move || {
            bar_w.wait();
            if try_pause_preload_with(&b_w, Some(i), &paused_w, 16, || {}) == PauseOutcome::BuildNow {
                let _ = build_queued(&b_w);
            }
        });

        let b_t = b.clone();
        let bar_t = barrier.clone();
        let title = std::thread::spawn(move || {
            bar_t.wait();
            b_t.used.store(true, Ordering::SeqCst);
            if !b_t.sent.swap(true, Ordering::SeqCst) {
                let _ = build_queued(&b_t);
            }
        });

        worker.join().unwrap();
        title.join().unwrap();
        assert_eq!(runs.load(Ordering::Acquire), 1, "iter {i}: spared race must build exactly once");
        assert!(b.completed.load(Ordering::Acquire), "iter {i}: build must never strand");
        assert_eq!(b.real.load(Ordering::Acquire), 0x6200 + i);
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
        assert!(!prune_paused_preloads_on(&local_paused, true), "iter {i}: paused set must not retain completed/used build");
    }
}

#[test]
fn paused_and_evicted_preloads_release_queued_builds_count() {
    let paused = Mutex::new(PausedPreloads::default());
    let q = BuildQueue::new();

    // 1. Exact counter accounting on an isolated counter (`note_queued_in` / `note_paused_queued_in`
    // / `finish_queued_in`, which `QUEUED_BUILDS` delegates to directly): 6 scheduled -> 6 paused
    // (`0` active, including 4 cap-evicted that are never resumed) -> 2 resumed (`2`) -> 2 finished (`0`).
    let isolated_counter = AtomicUsize::new(0);
    let tracked_builds: Vec<Arc<Build>> = (0..6usize)
        .map(|i| {
            let b = Arc::new(Build::new(Box::new(move || 0x7100 + i), false));
            b.tracked.store(true, Ordering::Release);
            b.note_queued_in(&isolated_counter);
            assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
            b
        })
        .collect();
    assert_eq!(isolated_counter.load(Ordering::Acquire), 6);
    for b in &tracked_builds {
        assert!(b.note_paused_queued_in(&isolated_counter));
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_IDLE);
    }
    assert_eq!(isolated_counter.load(Ordering::Acquire), 0, "pausing must release all active counts");
    // Completing/orphaning evicted builds while paused must not double-decrement or underflow.
    for b in &tracked_builds[2..] {
        b.finish_queued_in(&isolated_counter);
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    }
    assert_eq!(isolated_counter.load(Ordering::Acquire), 0);
    // Resuming the 2 retained builds re-increments, and completing them returns cleanly to 0.
    for b in &tracked_builds[..2] {
        b.note_queued_in(&isolated_counter);
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
    }
    assert_eq!(isolated_counter.load(Ordering::Acquire), 2);
    for b in &tracked_builds[..2] {
        b.finish_queued_in(&isolated_counter);
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    }
    assert_eq!(isolated_counter.load(Ordering::Acquire), 0);

    // 2. End-to-end `try_pause_preload_with` -> cap eviction -> `resume_paused_preloads_on` ->
    // `build_queued`: verifies the real pause/resume pipeline drives `QUEUE_ACTIVE -> QUEUE_IDLE`
    // (updating global `QUEUED_BUILDS`) for both retained and evicted builds, re-activates on
    // resume, and transitions to `QUEUE_DONE` on completion.
    let builds: Vec<Arc<Build>> = (0..6usize)
        .map(|i| {
            let b = Arc::new(Build::new(Box::new(move || 0x7000 + i), false));
            b.tracked.store(true, Ordering::Release);
            b.sent.store(true, Ordering::SeqCst);
            b.note_queued();
            assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
            b
        })
        .collect();
    assert!(
        QUEUED_BUILDS.load(Ordering::Acquire) >= builds.len(),
        "scheduled tracked preloads must contribute to QUEUED_BUILDS",
    );

    for (rank, b) in builds.iter().enumerate() {
        assert_eq!(
            try_pause_preload_with(b, Some(rank), &paused, 2, || {}),
            PauseOutcome::Paused,
        );
        assert_eq!(
            b.queue_state.load(Ordering::Acquire),
            QUEUE_IDLE,
            "paused preload rank {rank} must release QUEUE_ACTIVE -> QUEUE_IDLE",
        );
    }
    assert_eq!(paused.lock().unwrap().len(), 2, "cap=2 must keep lowest 2 ranks and evict 4");

    // Dropping/orphaning evicted builds without binding them never underflows or leaks QUEUED_BUILDS.
    let mut retained = builds;
    let evicted = retained.split_off(2);
    for b in evicted {
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_IDLE);
        b.finish_queued();
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    }

    // Resuming the 2 retained paused preloads re-activates `QUEUE_ACTIVE`, and completing them
    // cleanly transitions to `QUEUE_DONE` and decrements back.
    let resumed = resume_paused_preloads_on(&q, &paused, 8, true);
    assert_eq!(resumed, 2);
    for b in &retained {
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
    }
    while q.try_run_one_between(Priority::Speculative, Priority::Preload) {}
    for (i, b) in retained.iter().enumerate() {
        assert!(b.completed.load(Ordering::Acquire));
        assert_eq!(b.real.load(Ordering::Acquire), 0x7000 + i);
        assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    }
}

#[test]
fn speculative_direct_mesh_deferral_returns_build_to_lazy_and_handles_concurrent_demand() {
    // 1a. Recipe-backed build: preload worker defers cleanly back to lazy (`sent=false`,
    // `paused_preload=false`, `completed=false`, `job.is_some()`), then demand builds once.
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut fake = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let fake_raw = &mut fake as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_c = calls.clone();
    let recipe = Recipe::new(move || {
        calls_c.fetch_add(1, Ordering::AcqRel);
        if build_is_ahead() {
            mark_speculative_deferred();
            return 0;
        }
        fake_raw
    });
    let b = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    b.tracked.store(true, Ordering::Release);
    b.sent.store(true, Ordering::SeqCst);
    b.note_queued();

    let b_pre = b.clone();
    let outcome = std::thread::spawn(move || {
        PRELOAD_WORKER.set(true);
        build_queued_outcome(&b_pre)
    })
    .join()
    .unwrap();
    assert_eq!(outcome, BuildQueuedOutcome::Deferred);
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(!b.completed.load(Ordering::Acquire), "deferred build must not complete");
    assert!(!b.sent.load(Ordering::SeqCst), "deferred build must clear sent for demand");
    assert!(!b.paused_preload.load(Ordering::Acquire), "deferred direct-mesh must not enter paused_preload loop");
    assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_IDLE);
    assert!(b.job.lock().unwrap().is_some(), "retry job must be restored");

    // Demand now claims and runs it on a normal worker.
    b.used.store(true, Ordering::SeqCst);
    assert!(!b.sent.swap(true, Ordering::SeqCst));
    b.note_queued();
    assert_eq!(build_queued_outcome(&b), BuildQueuedOutcome::Built);
    assert_eq!(calls.load(Ordering::Acquire), 2);
    assert!(b.completed.load(Ordering::Acquire));
    assert_eq!(b.real.load(Ordering::Acquire), fake_raw);
    assert_eq!(b.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    let raw_owner = b.real.swap(0, Ordering::AcqRel);
    drop(b);
    drop(recipe);
    release(raw_owner);
    assert_eq!(fake.refs.load(Ordering::Relaxed), 0);

    // 1b. One-shot (non-recipe) build using `stash_deferred_job`: defers cleanly and runs on demand.
    let one_shot_calls = Arc::new(AtomicUsize::new(0));
    let os_c = one_shot_calls.clone();
    let b_os = Arc::new(Build::new(
        Box::new(move || {
            os_c.fetch_add(1, Ordering::AcqRel);
            if build_is_ahead() {
                let os_retry = os_c.clone();
                mark_speculative_deferred();
                stash_deferred_job(Box::new(move || {
                    os_retry.fetch_add(1, Ordering::AcqRel);
                    0x7000_1234
                }));
                return 0;
            }
            0x7000_1234
        }),
        false,
    ));
    b_os.tracked.store(true, Ordering::Release);
    b_os.sent.store(true, Ordering::SeqCst);
    b_os.note_queued();
    let b_os_pre = b_os.clone();
    let os_outcome = std::thread::spawn(move || {
        PRELOAD_WORKER.set(true);
        build_queued_outcome(&b_os_pre)
    })
    .join()
    .unwrap();
    assert_eq!(os_outcome, BuildQueuedOutcome::Deferred);
    assert_eq!(one_shot_calls.load(Ordering::Acquire), 1);
    b_os.used.store(true, Ordering::SeqCst);
    assert!(!b_os.sent.swap(true, Ordering::SeqCst));
    b_os.note_queued();
    assert_eq!(build_queued_outcome(&b_os), BuildQueuedOutcome::Built);
    assert_eq!(one_shot_calls.load(Ordering::Acquire), 2);
    assert_eq!(b_os.real.load(Ordering::Acquire), 0x7000_1234);

    // 2. Concurrent demand arriving inside the Dekker window (`after_clear_sent`) without winning
    // `sent` forces the deferring worker to reclaim and retry immediately without stranding.
    let b2 = Arc::new(Build::new(Box::new(|| 0xCAFE_1234), false));
    b2.tracked.store(true, Ordering::Release);
    b2.sent.store(true, Ordering::SeqCst);
    b2.note_queued();
    let retry_job = b2.job.lock().unwrap().take().unwrap();
    let defer = try_defer_speculative_build_with(&b2, retry_job, true, || {
        b2.used.store(true, Ordering::SeqCst);
    });
    match defer {
        DeferOutcome::RetryNow(job) => {
            assert!(b2.sent.load(Ordering::SeqCst));
            assert_eq!(b2.queue_state.load(Ordering::Acquire), QUEUE_ACTIVE);
            assert_eq!(job(), 0xCAFE_1234);
        }
        DeferOutcome::Deferred => panic!("concurrent demand without sent-claimant must retry immediately"),
    }

    // 3. Concurrent demand claiming `sent = true` inside the Dekker window takes ownership cleanly.
    let b3 = Arc::new(Build::new(Box::new(|| 0xCAFE_5678), false));
    b3.tracked.store(true, Ordering::Release);
    b3.sent.store(true, Ordering::SeqCst);
    b3.note_queued();
    let retry_job3 = b3.job.lock().unwrap().take().unwrap();
    let defer3 = try_defer_speculative_build_with(&b3, retry_job3, true, || {
        b3.used.store(true, Ordering::SeqCst);
        assert!(!b3.sent.swap(true, Ordering::SeqCst));
    });
    assert!(matches!(defer3, DeferOutcome::Deferred), "claimant owns execution");
    assert!(b3.sent.load(Ordering::SeqCst));
    assert!(b3.job.lock().unwrap().is_some(), "claimant must find restored job");

    // 4. Orphaned build deferring cleans up its restored job and transitions QUEUE_DONE cleanly.
    let b4 = Arc::new(Build::new(Box::new(|| 0xCAFE_9999), false));
    b4.tracked.store(true, Ordering::Release);
    b4.sent.store(true, Ordering::SeqCst);
    b4.note_queued();
    let retry_job4 = b4.job.lock().unwrap().take().unwrap();
    b4.orphan.store(true, Ordering::Release);
    let defer4 = try_defer_speculative_build_with(&b4, retry_job4, true, || {});
    assert!(matches!(defer4, DeferOutcome::Deferred));
    assert!(b4.job.lock().unwrap().is_none(), "orphaned deferred build must drop unstarted job");
    assert_eq!(b4.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    assert!(b4.completed.load(Ordering::Acquire), "orphaned deferred build must publish completed");
    assert!(*b4.done.lock().unwrap(), "orphaned deferred build must set done=true");

    // 5. Codex #2236 P1 interleaving A: last-owner `released()` runs between marking defer and
    // returning `0` while a concurrent waiter is waiting on `build.done` (`build.cv`).
    // `drop_unstarted_job` inside `released()` sees `job=None`, so `try_defer_speculative_build`
    // MUST publish completion, wake the waiter, balance queue count, avoid a second compile, and
    // never mark this build failed.
    let pso_id5 = 0x7E57_DE50usize;
    let calls5 = Arc::new(AtomicUsize::new(0));
    let calls5_c = calls5.clone();
    let (marked_tx, marked_rx) = mpsc::channel();
    let (release_done_tx, release_done_rx) = mpsc::channel();
    let release_done_rx = Mutex::new(release_done_rx);
    let recipe5 = Recipe::new(move || {
        calls5_c.fetch_add(1, Ordering::AcqRel);
        if build_is_speculative_preload() {
            mark_speculative_deferred();
            let _ = marked_tx.send(());
            let _ = release_done_rx.lock().unwrap().recv();
            return 0;
        }
        0x7000_5555
    });
    let b5 = Arc::new(Build::new_keyed(recipe5.initial_job(), false, None, Some(recipe5.clone())));
    b5.tracked.store(true, Ordering::Release);
    b5.sent.store(true, Ordering::SeqCst);
    b5.note_queued();
    PENDING.insert(pso_id5, structured_pending(b5.clone(), false));
    let b5_waiter = b5.clone();
    let (waiter5_ready_tx, waiter5_ready_rx) = mpsc::channel();
    let (waiter5_done_tx, waiter5_done_rx) = mpsc::channel();
    let waiter5 = std::thread::spawn(move || {
        let mut done = b5_waiter.done.lock().unwrap();
        let _ = waiter5_ready_tx.send(());
        while !*done {
            done = b5_waiter.cv.wait(done).unwrap();
        }
        let _ = waiter5_done_tx.send(());
    });
    waiter5_ready_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    let b5_pre = b5.clone();
    let (pre5_done_tx, pre5_done_rx) = mpsc::channel();
    let pre5 = std::thread::spawn(move || {
        PRELOAD_WORKER.set(true);
        let outcome = build_queued_outcome(&b5_pre);
        PRELOAD_WORKER.set(false);
        let _ = pre5_done_tx.send(outcome);
    });
    marked_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    // Last-owner release while worker holds `job` (`job == None` inside `released()`).
    assert_eq!(released(pso_id5), 0);
    assert!(!b5.completed.load(Ordering::Acquire), "released() saw job=None while worker ran");
    release_done_tx.send(()).unwrap();
    assert_eq!(
        pre5_done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("pre5 worker must complete promptly"),
        BuildQueuedOutcome::Deferred
    );
    pre5.join().unwrap();
    waiter5_done_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("waiter5 must wake promptly on orphan defer");
    waiter5.join().unwrap();
    assert!(b5.completed.load(Ordering::Acquire));
    assert!(*b5.done.lock().unwrap());
    assert_eq!(b5.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    assert_eq!(calls5.load(Ordering::Acquire), 1, "orphaned build must not compile a second time");
    assert!(
        !b5.failed_recorded.load(Ordering::Acquire),
        "orphan cancel must not record build failure"
    );

    // 6. Codex #2236 P1 interleaving B: drive the real `run_build_inner` `RetryNow` orphan branch!
    // Demand arrives in the `after_clear_sent` Dekker window without winning `sent`, so
    // `try_defer_speculative_build` returns `DeferOutcome::RetryNow(next_job)`; then last-owner
    // `released()` runs inside `after_defer_retry_now` while `run_build_inner` owns `next_job`
    // (`job == None` during `released()`), hitting `if build.orphan.load(Ordering::Acquire)` ->
    // `finalize_orphaned_job` MUST publish done, wake waiter, balance queue count, avoid a second
    // compile (`calls6 == 1`), and never record build failure.
    let pso_id6 = 0x7E57_DE60usize;
    let calls6 = Arc::new(AtomicUsize::new(0));
    let calls6_c = calls6.clone();
    let recipe6 = Recipe::new(move || {
        calls6_c.fetch_add(1, Ordering::AcqRel);
        if build_is_speculative_preload() {
            mark_speculative_deferred();
            return 0;
        }
        0x7000_6666
    });
    let b6 = Arc::new(Build::new_keyed(recipe6.initial_job(), false, None, Some(recipe6.clone())));
    b6.tracked.store(true, Ordering::Release);
    b6.sent.store(true, Ordering::SeqCst);
    b6.note_queued();
    PENDING.insert(pso_id6, structured_pending(b6.clone(), false));
    let b6_waiter = b6.clone();
    let (waiter6_ready_tx, waiter6_ready_rx) = mpsc::channel();
    let (waiter6_done_tx, waiter6_done_rx) = mpsc::channel();
    let waiter6 = std::thread::spawn(move || {
        let mut done = b6_waiter.done.lock().unwrap();
        let _ = waiter6_ready_tx.send(());
        while !*done {
            done = b6_waiter.cv.wait(done).unwrap();
        }
        let _ = waiter6_done_tx.send(());
    });
    waiter6_ready_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
    let (retry_now_hit_tx, retry_now_hit_rx) = mpsc::channel();
    let (release6_done_tx, release6_done_rx) = mpsc::channel();
    let (pre6_done_tx, pre6_done_rx) = mpsc::channel();
    let b6_pre = b6.clone();
    let b6_clear = b6.clone();
    let pre6 = std::thread::spawn(move || {
        PRELOAD_WORKER.set(true);
        let _after_clear = set_after_clear_sent_for_test(move || {
            b6_clear.used.store(true, Ordering::SeqCst);
        });
        let _after_retry = set_after_defer_retry_now_for_test(move || {
            let _ = retry_now_hit_tx.send(());
            let _ = release6_done_rx.recv();
        });
        let outcome = build_queued_outcome(&b6_pre);
        PRELOAD_WORKER.set(false);
        let _ = pre6_done_tx.send(outcome);
    });
    retry_now_hit_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("run_build_inner must enter RetryNow branch");
    // Last-owner release AFTER `RetryNow` took `next_job` back (`job == None` inside `released()`).
    assert_eq!(released(pso_id6), 0);
    assert!(b6.orphan.load(Ordering::Acquire));
    assert!(!b6.completed.load(Ordering::Acquire));
    release6_done_tx.send(()).unwrap();
    assert_eq!(
        pre6_done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("pre6 worker must complete promptly"),
        BuildQueuedOutcome::Deferred
    );
    pre6.join().unwrap();
    waiter6_done_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("waiter6 must wake promptly on orphan RetryNow");
    waiter6.join().unwrap();
    assert!(b6.completed.load(Ordering::Acquire));
    assert!(*b6.done.lock().unwrap());
    assert_eq!(b6.queue_state.load(Ordering::Acquire), QUEUE_DONE);
    assert_eq!(
        calls6.load(Ordering::Acquire),
        1,
        "orphaned RetryNow job must not execute a second compile"
    );
    assert!(
        !b6.failed_recorded.load(Ordering::Acquire),
        "orphan RetryNow cancel must not record build failure"
    );
}

/// A worker that could not start is tried again once by whoever waits, and again if that fails too.
#[test]
fn a_worker_that_did_not_start_is_tried_again() {
    use std::sync::atomic::AtomicBool;
    let missing = AtomicBool::new(false);
    retry_missing(&missing, || panic!("none is missing"));
    missing.store(true, Ordering::SeqCst);
    let mut tries = 0;
    retry_missing(&missing, || { tries += 1; missing.store(true, Ordering::SeqCst); });
    retry_missing(&missing, || tries += 1);
    retry_missing(&missing, || panic!("it started"));
    assert_eq!(tries, 2);
}

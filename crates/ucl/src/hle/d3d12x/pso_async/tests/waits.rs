use super::*;

/// A build of `out`'s list, queued on `q`.
fn queued_on(q: &BuildQueue, out: &Arc<Mutex<Vec<u32>>>, id: u32) -> Arc<Build> {
    let out = out.clone();
    let build = Arc::new(Build::new(Box::new(move || {
        out.lock().unwrap().push(id);
        0
    }), true));
    enqueue_on(q, &build, Priority::BoundSoon, false);
    build
}

/// What one of the title's threads stands still for goes before what a submit will wait for,
/// however much of that came first; a wait that gives up leaves its place.
#[test]
fn a_build_a_thread_waits_for_goes_before_those_a_submit_needs() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));
    let put_off: Vec<_> = (1..=3).map(|id| queued_on(&q, &out, id)).collect();
    for b in &put_off {
        // (as `want_ahead`)
        b.add_waiter(&mut b.demand.lock().unwrap());
        b.promote(Priority::Foreground);
    }
    let (given_up, waited_for) = (queued_on(&q, &out, 4), queued_on(&q, &out, 5));
    given_up.want();
    given_up.want();
    waited_for.want();
    given_up.leave();
    assert!(given_up.blocks() && given_up.wanted.load(Ordering::Acquire), "another thread still waits for it");
    given_up.leave();
    assert!(!given_up.blocks() && !given_up.wanted.load(Ordering::Acquire));
    while q.try_run_one() {}
    assert_eq!(*out.lock().unwrap(), [5, 1, 2, 3, 4]);
}

/// A helper of a split program goes on until a build one of the title's threads waits for is
/// queued: that one is next, not behind all pieces. A wait for the program itself brings its
/// helper forward, however much is queued before it; one that gives up puts it back.
#[test]
fn a_helper_gives_way_to_what_a_thread_waits_for() {
    let q: &'static BuildQueue = Box::leak(Box::new(BuildQueue::new()));
    let out = Arc::new(Mutex::new(Vec::new()));
    let parent = Arc::new(Build::new(Box::new(|| 0), true));
    let waited_for = Arc::new(OnceLock::<Arc<Build>>::new());
    let (built, results) = mpsc::channel();
    let job = |id: u32| {
        let (out, parent, waited_for) = (out.clone(), parent.clone(), waited_for.clone());
        Box::new(move || {
            out.lock().unwrap().push(id);
            match id {
                14 => waited_for.get().unwrap().want(),
                12 => parent.leave(),
                _ => {}
            }
            usize::from(BUILDING.with(|b| b.borrow().as_ref().is_some_and(|b| Arc::ptr_eq(b, &parent))))
        }) as Job
    };
    let jobs = (10..15).map(job).enumerate().collect();
    queue_helper(q, Arc::new(Pieces { jobs: Mutex::new(jobs), built, parent: Some(parent.clone()), parent_restoring: None }));
    assert!(waited_for.set(queued_on(q, &out, 1)).is_ok());
    assert!(q.try_run_one() && q.try_run_one());
    assert_eq!(*out.lock().unwrap(), [14, 1]);
    assert!(!q.try_run_one_between(Priority::Foreground, Priority::Blocking));
    for id in [2, 3] {
        queued_on(q, &out, id).promote(Priority::Foreground);
    }
    parent.want();
    parent.leave();
    assert!(!q.any_ready(Priority::Blocking));
    parent.want();
    // as a reserved worker: it goes once nobody waits for the program any more
    POOL.set(Some(&RESERVED));
    assert!(q.try_run_one_between(Priority::Blocking, Priority::Blocking));
    assert!(!q.try_run_one_between(Priority::Blocking, Priority::Blocking));
    POOL.set(None);
    while q.try_run_one() {}
    assert_eq!(*out.lock().unwrap(), [14, 1, 13, 12, 2, 3, 11, 10]);
    assert_eq!(results.iter().collect::<Vec<_>>().len(), 5, "nobody holds the pieces");
    assert!(BUILDING.with(|b| b.borrow().is_none()));
}

#[test]
fn caller_can_steal_a_queued_build_without_running_it_twice() {
    let q = BuildQueue::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let count = runs.clone();
    let build = Arc::new(Build::new(Box::new(move || {
        count.fetch_add(1, Ordering::Relaxed);
        0xB017_D003
    }), true));
    enqueue_on(&q, &build, Priority::BoundSoon, false);

    let job = build.job.lock().unwrap().take().unwrap();
    build.cancel_queued();
    complete(&build, job());
    assert!(!q.try_run_one());
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    assert_eq!(build.real.swap(0, Ordering::AcqRel), 0xB017_D003);
}

/// A PC call that has kept one of the title's threads for long holds the title, a short one
/// does not, and the hold ends with the call.
#[test]
fn a_long_pc_call_holds_the_title() {
    let mut calls = PcCalls::new();
    let began = std::time::Instant::now();
    calls.begin(1, 0, began);
    calls.begin(2, 0, began + 2 * PC_CALL_HOLDS_AFTER);
    assert!(!calls.holds(0, began), "a call that has just begun holds the title");
    let later = began + 2 * PC_CALL_HOLDS_AFTER;
    assert!(calls.holds(0, later), "a PC call has lasted {:?}, but the title is not held", 2 * PC_CALL_HOLDS_AFTER);
    calls.end(1, 0, later);
    calls.end(2, 0, later);
    assert!(!calls.holds(0, later), "the calls are over, the title is still held");
}

/// Short PC calls add up between two frames: none of them is long, but after many in a row
/// the one going on holds the title. The title's own time between them is not held, and a
/// frame shown ends it.
#[test]
fn short_pc_calls_between_two_frames_hold_the_title() {
    let mut calls = PcCalls::new();
    let step = PC_CALL_HOLDS_AFTER / 10;
    let mut now = std::time::Instant::now();
    for id in 0..20 {
        calls.begin(id, 7, now);
        assert!(id >= 9 || !calls.holds(7, now + step), "{id} short calls hold the title already");
        now += step;
        calls.end(id, 7, now);
    }
    assert!(!calls.holds(7, now), "no PC call is going on, the title is held");
    calls.begin(20, 7, now);
    assert!(calls.holds(7, now), "twenty short PC calls since the last frame and one going on, but the title is not held");
    assert!(!calls.holds(8, now), "a frame was shown, the calls before it still hold the title");
    calls.end(20, 8, now);
}

/// While a bind waits for a pipeline still being built, the title is held (`title_held`):
/// `kernelx::Sleep` does not count that time.
#[test]
fn a_bind_waiting_for_a_build_holds_the_title() {
    let standin = 0x7E57_B002usize;
    let (started, building) = mpsc::channel();
    let (go, finish) = mpsc::channel::<()>();
    submit_lazy(standin, true, Box::new(move || {
        let _ = started.send(());
        let _ = finish.recv();
        0x5252
    }), 0);
    let bind = std::thread::spawn(move || resolve_wait_for(standin, None));
    building.recv_timeout(std::time::Duration::from_secs(10)).expect("the pipeline is being built");
    // (built in the bind, or by a worker with the bind about to wait for it)
    let t = std::time::Instant::now();
    while !title_held() && t.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(title_held(), "a bind waits for a build, but the title is not held");
    go.send(()).unwrap();
    assert_eq!(bind.join().unwrap(), 0x5252);
    let _ = released(standin);
}

/// A stand-in that is no driver object (`shared`) never reaches the driver: binds get the
/// driver pipeline shared with other stand-ins until the real one is built, and after a build
/// that failed.
#[test]
fn a_bind_of_a_shared_stand_in_gets_its_driver_pipeline() {
    let (fails, builds, driver) = (0x7E57_B011usize, 0x7E57_B012usize, 0x7E57_B013usize);
    submit_lazy(fails, false, Box::new(|| 0), 0);
    submit_lazy(builds, false, Box::new(|| 0x1234), 0);
    for s in [fails, builds] {
        shared(s, driver);
        assert_eq!(entry(s).unwrap().stand(s), driver);
    }
    assert_eq!(resolve_wait_for(fails, None), driver, "its build failed");
    assert_eq!(resolve(fails), driver);
    assert_eq!(resolve_wait_for(builds, None), 0x1234);
    assert_eq!(resolve_for_bind(builds), 0x1234);
    // (0x1234 is no pipeline: taken, not released)
    assert_eq!((released(fails), released(builds)), (0, 0x1234));
}

/// A bind does not wait for a compute pipeline that writes only images: it gets the stand-in
/// at once, with no budget, the build goes to the workers
/// unwanted, and once built the bind gets the real one. Without `image_only` the same bind
/// waits until the pipeline is built.
#[test]
fn a_bind_does_not_wait_for_a_pipeline_that_writes_only_images() {
    let (spared, waited) = (0x7E57_B0A1usize, 0x7E57_B0A2usize);
    let (go, finish) = mpsc::channel::<()>();
    let (tx, rx) = mpsc::channel();
    submit_lazy(spared, true, Box::new(move || {
        let _ = tx.send(wanted_here()());
        let _ = finish.recv();
        0x5A5A
    }), 0);
    image_only(spared);
    // (on a thread: a bind that waits would wait for `go`, below)
    let (bound_tx, bound) = mpsc::channel();
    std::thread::spawn(move || {
        let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        let _ = bound_tx.send((resolve_wait_for(spared, None), resolve_wait_for(spared, None)));
    });
    let binds = bound.recv_timeout(std::time::Duration::from_secs(5));
    if binds.is_err() {
        let _ = go.send(());
    }
    assert_eq!(binds.expect("the binds waited for the build"), (spared, spared), "still being built: the stand-in");
    assert!(is_pending(spared));
    assert!(!rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker builds it"), "nobody waits: the build is not wanted");
    go.send(()).unwrap();
    let start = std::time::Instant::now();
    while is_pending(spared) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(resolve_wait_for(spared, None), 0x5A5A, "built by a worker");
    // the same build without the mark: the bind waits for it
    submit_lazy(waited, true, Box::new(|| {
        std::thread::sleep(std::time::Duration::from_millis(100));
        0x5B5B
    }), 0);
    assert_eq!(resolve_wait_for(waited, None), 0x5B5B);
    let _ = released(spared);
    let _ = released(waited);
}

#[test]
fn a_pipeline_a_submit_needs_is_built_before_the_queue() {
    let order = Arc::new(Mutex::new(Vec::new()));
    let backlog = 8 * crate::gpu::recomp::dxc::compile_threads();
    let standins: Vec<usize> = (0..=backlog).map(|i| 0x7E57_E000usize + i).collect();
    for &standin in &standins {
        let order = order.clone();
        submit(standin, true, Box::new(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(standin);
            0x6161
        }));
    }
    let last = *standins.last().unwrap();
    need_by_submit(last);
    let start = std::time::Instant::now();
    while standins.iter().any(|&s| is_pending(s)) && start.elapsed() < std::time::Duration::from_secs(30) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let order = order.lock().unwrap();
    assert_eq!(order.len(), standins.len());
    let at = order.iter().position(|&s| s == last).unwrap();
    assert!(at < order.len() / 2, "made last and needed by a submit, it was built {at} of {}", order.len());
    for &standin in &standins {
        let _ = released(standin);
    }
}

#[test]
fn a_build_a_submit_needs_is_wanted_from_record_time() {
    let standin = 0x7E57_B006usize;
    let (started_tx, started) = mpsc::channel();
    submit(standin, true, Box::new(move || {
        started_tx.send(()).unwrap();
        let t = std::time::Instant::now();
        while !build_is_wanted() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if build_is_wanted() { 0x5757 } else { 0 }
    }));
    started.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker did not start the build");
    need_by_submit(standin);
    assert_eq!(resolve_wait_for(standin, None), 0x5757, "record-time demand did not reach the running build");
    assert_eq!(released(standin), 0x5757);
}

#[test]
fn binding_a_completed_compute_pipeline_neither_relooks_it_up_nor_requests_work() {
    let standin = 0x7E57_B00Ausize;
    submit(standin, true, Box::new(|| 0x5455));
    let p = entry(standin).unwrap();
    drop(p.build.cv.wait_while(p.build.done.lock().unwrap(), |done| !*done).unwrap());

    assert_eq!(resolve_for_bind(standin), 0x5455);
    assert_eq!(resolve_wait_for(standin, None), 0x5455);
    assert!(!p.build.wanted.load(Ordering::Acquire));
    assert_eq!(released(standin), 0x5455);
}

/// A bind waits for a pipeline still being built no longer than its budget and goes on with
/// the stand-in; later binds do not wait for it again; once built it is the real one.
#[test]
fn a_bind_waits_for_a_slow_pipeline_no_longer_than_its_budget() {
    let standin = 0x7E57_B001usize;
    submit(standin, true, Box::new(|| {
        std::thread::sleep(std::time::Duration::from_millis(600));
        0x5151
    }));
    let budget = Some(std::time::Duration::from_millis(30));
    let t = std::time::Instant::now();
    assert_eq!(resolve_wait_for(standin, budget), standin, "not built within the budget: the stand-in");
    assert!(t.elapsed() < std::time::Duration::from_millis(400), "waited {:?}", t.elapsed());
    let t = std::time::Instant::now();
    assert_eq!(resolve_wait_for(standin, budget), standin);
    assert!(t.elapsed() < std::time::Duration::from_millis(20), "a late pipeline is not waited for again ({:?})", t.elapsed());
    let start = std::time::Instant::now();
    while is_pending(standin) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(resolve_wait_for(standin, budget), 0x5151, "built by a worker");
    let _ = released(standin);
}

/// DXC admission probes demand while holding its own queue lock: submit demand is published
/// through the atomic wanted signal, so the probe cannot take this build's demand lock.
#[test]
fn submit_demand_wanted_probe_is_lock_free() {
    let build = Arc::new(Build::new(Box::new(|| 0), true));
    let pending = structured_pending(build.clone(), true);
    let before = BUILDING.with(|building| building.replace(Some(build.clone())));
    let _restore = RestoreBuilding(before);
    let wanted = wanted_here();
    need_pending_by_submit(&pending);
    assert!(wanted(), "submit demand reaches DXC and driver admission");

    let demand = build.demand.lock().unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || tx.send(wanted()).unwrap());
    assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).expect("wanted probe took the demand lock"));
    drop(demand);
    thread.join().unwrap();
}

#[test]
fn submit_demand_publishes_after_work_and_repeats_without_build_locks() {
    let build = Arc::new(Build::new(Box::new(|| 0), true));
    let pending = structured_pending(build.clone(), true);
    let queued = build.queued.lock().unwrap();
    let (first_tx, first_rx) = mpsc::channel();
    let first_pending = pending.clone();
    let first = std::thread::spawn(move || {
        need_pending_by_submit(&first_pending);
        first_tx.send(()).unwrap();
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !build.wanted.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(build.wanted.load(Ordering::Acquire), "first demand did not become wanted");
    assert!(!build.by_submit.load(Ordering::Acquire), "demand published before promotion completed");
    assert!(matches!(first_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    drop(queued);
    first_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("first demand did not complete");
    first.join().unwrap();
    assert!(build.by_submit.load(Ordering::Acquire));

    let queued = build.queued.lock().unwrap();
    let demand = build.demand.lock().unwrap();
    let (repeat_tx, repeat_rx) = mpsc::channel();
    let repeat = std::thread::spawn(move || {
        need_pending_by_submit(&pending);
        repeat_tx.send(()).unwrap();
    });
    repeat_rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("published demand took the queued or preload lock");
    drop(demand);
    drop(queued);
    repeat.join().unwrap();
}

#[test]
fn concurrent_first_submit_demand_calls_publish_one_shared_state() {
    let runs = Arc::new(AtomicUsize::new(0));
    let job_runs = runs.clone();
    let build = Arc::new(Build::new(Box::new(move || {
        job_runs.fetch_add(1, Ordering::Relaxed);
        0
    }), false));
    let pending = structured_pending(build.clone(), true);
    let gate = Arc::new(std::sync::Barrier::new(9));
    let callers: Vec<_> = (0..8).map(|_| {
        let (pending, gate) = (pending.clone(), gate.clone());
        std::thread::spawn(move || {
            gate.wait();
            need_pending_by_submit(&pending);
        })
    }).collect();
    gate.wait();
    for caller in callers {
        caller.join().unwrap();
    }
    assert!(build.wanted.load(Ordering::Acquire));
    assert!(build.by_submit.load(Ordering::Acquire));
    assert!(build.sent.load(Ordering::Acquire));
    let (done, timeout) = build.cv.wait_timeout_while(
        build.done.lock().unwrap(),
        std::time::Duration::from_secs(10),
        |done| !*done,
    ).unwrap();
    assert!(!timeout.timed_out() && *done, "concurrent demand did not complete its build");
    assert_eq!(runs.load(Ordering::Relaxed), 1, "concurrent first callers executed more than one job");
}

/// A compile a worker's build starts is wanted once a bind waits for the build – asked from
/// another thread, as the DXC workers do; a thread that builds nothing (no title runs here)
/// wants nothing.
#[test]
fn a_waiting_bind_makes_the_builds_compiles_wanted() {
    let standin = 0x7E57_B005usize;
    let (tx, rx) = mpsc::channel();
    let (seen_tx, seen_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    submit(standin, true, Box::new(move || {
        tx.send(wanted_here()).unwrap();
        let t = std::time::Instant::now();
        while !build_is_wanted() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let _ = seen_tx.send(build_is_wanted());
        let _ = go_rx.recv_timeout(std::time::Duration::from_secs(10));
        0x5454
    }));
    let wanted = rx.recv().unwrap();
    assert!(!wanted(), "nobody waits yet");
    let waiter = std::thread::spawn(move || resolve_wait_for(standin, None));
    assert!(seen_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("worker observed wait"), "worker saw wanted");
    assert!(wanted(), "wanted_here() must observe true while bind waits");
    let _ = go_tx.send(());
    assert_eq!(waiter.join().unwrap(), 0x5454);
    assert!(!wanted(), "demand balances back to false once wait finishes");
    assert!(!wanted_here()());
    let p = entry(standin).unwrap();
    assert_eq!(p.build.blocked.load(Ordering::Acquire), 0);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0);
    let _ = released(standin);
}

/// A worker's build hears that a bind waits for it (and only its own build does).
#[test]
fn a_waiting_bind_makes_the_build_wanted() {
    let standin = 0x7E57_B004usize;
    let (started_tx, started) = mpsc::channel();
    submit(standin, true, Box::new(move || {
        let unwanted_first = !build_is_wanted();
        started_tx.send(()).unwrap();
        let t = std::time::Instant::now();
        while !build_is_wanted() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if unwanted_first && build_is_wanted() { 0x5353 } else { 0 }
    }));
    started.recv().unwrap();
    assert!(!build_is_wanted(), "this thread builds nothing");
    assert_eq!(resolve_wait_for(standin, None), 0x5353, "the bind's wait reached the build");
    let _ = released(standin);
}

#[test]
fn pc_call_crossing_frame_boundary_does_not_charge_prior_frame_time() {
    let mut calls = PcCalls::new();
    let t0 = std::time::Instant::now();
    let ms = std::time::Duration::from_millis;
    calls.begin(1, 7, t0);
    // Frame 8 shown after 290 ms; call 1 ends 10 ms later -> only 10 ms counts on frame 8.
    let t_frame8 = t0 + PC_CALL_HOLDS_AFTER + ms(40);
    assert!(!calls.holds(8, t_frame8), "call from frame 7 must not immediately hold frame 8");
    calls.end(1, 8, t_frame8 + ms(10));
    let t_next = t_frame8 + ms(11);
    calls.begin(2, 8, t_next);
    assert!(!calls.holds(8, t_next), "pre-frame duration leaked into frame 8's budget");
    // A call genuinely stuck >= PC_CALL_HOLDS_AFTER after frame 8 still holds the title.
    assert!(!calls.holds(8, t_next + PC_CALL_HOLDS_AFTER - ms(20)));
    assert!(calls.holds(8, t_next + PC_CALL_HOLDS_AFTER));
    calls.end(2, 8, t_next + PC_CALL_HOLDS_AFTER);

    // Also when frame 9 is first noticed inside end() itself, pre-frame time is clamped to 0.
    let t_f9 = t_next + PC_CALL_HOLDS_AFTER + ms(10);
    calls.begin(3, 8, t_f9);
    let t_f9_end = t_f9 + PC_CALL_HOLDS_AFTER + ms(50);
    calls.end(3, 9, t_f9_end);
    calls.begin(4, 9, t_f9_end + ms(1));
    assert!(!calls.holds(9, t_f9_end + ms(1)), "end() on new frame must not charge prior-frame duration");
    calls.end(4, 9, t_f9_end + ms(1) + PC_CALL_HOLDS_AFTER);

    // A stale lower frame number must never rewind self.frame or wipe frame 9's spent budget.
    let t_stale = t_f9_end + PC_CALL_HOLDS_AFTER + ms(10);
    calls.begin(5, 8, t_stale);
    assert!(calls.holds(9, t_stale), "stale lower frame rewound frame 9 or cleared its spent budget");
    calls.end(5, 9, t_stale);
}

/// The pipeline line's counts: lazy pipelines made (graphics among them), built at their
/// first use or before it, with a huge program; a bind's wait is counted with its time, and
/// one under a second is not logged.
#[test]
fn lazy_pipelines_and_the_waits_for_them_are_counted() {
    let before = stats();
    let (first_use, ahead) = (0x7E57_C001usize, 0x7E57_C002usize);
    submit_lazy(first_use, true, Box::new(|| {
        std::thread::sleep(std::time::Duration::from_millis(5));
        note_huge();
        0x6161
    }), 0);
    let key = 0x5EED_C002u64;
    used_pipelines::earlier_run_used(key);
    submit_lazy(ahead, false, Box::new(|| 0x6262), key);
    let start = std::time::Instant::now();
    while is_pending(ahead) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!is_pending(ahead), "built ahead with no bind");
    assert_eq!(resolve_wait_for(first_use, None), 0x6161);
    assert!(!entry(first_use).unwrap().build.warned.load(Ordering::Relaxed), "a short wait is not logged");
    let after = stats();
    assert!(after.made >= before.made + 2 && after.graphics > before.graphics, "{before:?} → {after:?}");
    assert!(after.built >= before.built + 2 && after.ahead > before.ahead && after.huge > before.huge, "{before:?} → {after:?}");
    assert!(after.waits.0 > before.waits.0 && after.waits.1 >= before.waits.1 + 5000, "{before:?} → {after:?}");
    released(first_use);
    released(ahead);
}

/// The line is written when a count changed, with the waits of its 2 s only.
#[test]
fn the_pipeline_line_comes_when_a_count_changed() {
    let last = Stats { made: 10, graphics: 8, built: 2, ahead: 1, huge: 0, warmed: 4, backlog: 6, waits: (3, 4_000_000) };
    assert_eq!(stats_line(&last, &last, 256), None);
    let now = Stats { built: 3, waits: (5, 6_500_000), ..last };
    let line = stats_line(&now, &last, 256).unwrap();
    assert!(line.contains("10 made (8 graphics), 3 built (1 before their first use, 0 with 256 KB of DXIL or more), 4 translated ahead, 6 in the build-ahead backlog"), "{line}");
    assert!(line.contains("waited 2500 ms for pipelines being built (2 waits in 2 s)"), "{line}");
}

/// A compute pipeline sent to the workers when made (`UCL_LAZY_PSO=0`) carries its console
/// program as a lazy one does: a late one is logged by it (`resolve_within`).
#[test]
fn a_pipeline_sent_to_the_workers_when_made_carries_its_record() {
    let standin = 0x7E57_C026usize;
    let (go, finish) = mpsc::channel::<()>();
    submit_eager_with(standin, true, Box::new(move || {
        let _ = finish.recv();
        0x6A6A
    }), 0, None, 0x5EED_C026);
    assert_eq!(entry(standin).map(|p| p.build.record), Some(0x5EED_C026));
    go.send(()).unwrap();
    assert_eq!(resolve_wait_for(standin, None), 0x6A6A);
    released(standin);
}

/// A lazy graphics pipeline stays pending under default `UCL_PSO_AHEAD=0`, and when
/// `UCL_PSO_AHEAD > 0` (and commit is free) both unused and rank-skipped earlier-used graphics
/// pipelines are translated (`Step::Warm`) then built (`cold` / `used_cold`) with no bind.
#[test]
fn a_lazy_graphics_pipeline_is_translated_then_built_ahead_of_its_first_use() {
    const CHILD: &str = "UCL_TEST_GFX_BUILD_AHEAD_CHILD";
    if std::env::var_os(CHILD).is_none() && std::env::var_os("UCL_PSO_AHEAD").is_none() {
        // Default (`UCL_PSO_AHEAD=0`): unknown graphics pipeline must not be built ahead.
        let standin = 0x7E57_C0F2usize;
        let warmed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let w = warmed.clone();
        submit_lazy_keyed_with(
            standin,
            false,
            Box::new(move || if w.load(Ordering::Acquire) { 0x6363 } else { 1 }),
            0x5EED_C0F2,
            None,
            Some(Box::new(move || warmed.store(true, Ordering::Release))),
            0,
        );
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(is_pending(standin), "default UCL_PSO_AHEAD=0 must not build unknown graphics pipelines ahead");
        released(standin);
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::pso_async::tests::waits::a_lazy_graphics_pipeline_is_translated_then_built_ahead_of_its_first_use",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_PSO_AHEAD", "16")
            .env("UCL_PSO_PRELOAD_CAP", "1")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        if output.status.code() == Some(0) {
            if let Some(reason) = out.lines().find_map(|l| l.strip_prefix("CHILD_SKIP: ")) {
                crate::gpu::recomp::runner::skip_test(reason);
                return;
            }
        }
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "graphics build-ahead child failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
        return;
    }

    let standin = 0x7E57_C010usize;
    let warmed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let w = warmed.clone();
    let room = ahead_room();
    submit_lazy_keyed_with(
        standin,
        false,
        Box::new(move || if w.load(Ordering::Acquire) { 0x6464 } else { 1 }),
        0x5EED_C010,
        None,
        Some(Box::new(move || warmed.store(true, Ordering::Release))),
        0,
    );
    let start = std::time::Instant::now();
    let limit = std::time::Duration::from_secs(if room { 10 } else { 1 });
    while is_pending(standin) && start.elapsed() < limit {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    if room {
        assert!(!is_pending(standin), "built with no bind");
        assert_eq!(resolve(standin), 0x6464, "translated before the driver built it");
    } else {
        assert!(is_pending(standin), "short of commit: not built ahead");
    }
    released(standin);

    // Also exercise the worker's Step::Warm(w, Some(rank)) -> warm_finished(Some(rank)) -> used_cold
    // path for a rank-skipped earlier-used graphics pipeline when UCL_PSO_PRELOAD_CAP=1.
    if std::env::var_os(CHILD).is_some() {
        if !room {
            crate::gpu::recomp::runner::child_skip(
                "short of commit (< 8 GiB free) in UCL_PSO_AHEAD=16 child; ranked graphics warm->used_cold path skipped",
            );
        }
        let q = preload_backlog().expect("backlog enabled in child");
        used_pipelines::earlier_run_used(0x5EED_C0F0); // rank 0: inside cap 1
        used_pipelines::earlier_run_used(0x5EED_C0F1); // rank 1: SkippedRank -> send_ahead_ranked
        let before_skipped = used_pipelines::preload_admission_stats().skipped_rank;
        let before_warmed = WARMED.load(Ordering::Relaxed);
        let ranked_standin = 0x7E57_C0F1usize;
        let ranked_warmed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_ranked_warm_in_flight = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let rw = ranked_warmed.clone();
        let saw = saw_ranked_warm_in_flight.clone();
        submit_lazy_keyed_with(
            ranked_standin,
            false,
            Box::new(move || if rw.load(Ordering::Acquire) { 0x6565 } else { 1 }),
            0x5EED_C0F1,
            None,
            Some(Box::new(move || {
                // Only `Step::Warm(w, Some(rank))` popped from `used_warm` increments
                // `used_warms_in_flight`; an unused `warm` lane leaves it at 0.
                if q.list.lock().unwrap().used_warms_in_flight >= 1 {
                    saw.store(true, Ordering::Release);
                }
                ranked_warmed.store(true, Ordering::Release);
            })),
            0,
        );
        let start = std::time::Instant::now();
        while is_pending(ranked_standin) && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!is_pending(ranked_standin), "rank-skipped graphics pipeline built via used_warm -> used_cold");
        assert_eq!(resolve(ranked_standin), 0x6565, "rank-skipped graphics pipeline warmed before build");
        assert_eq!(
            used_pipelines::preload_admission_stats().skipped_rank,
            before_skipped + 1,
            "must take SkippedRank -> send_ahead_ranked path"
        );
        assert!(
            saw_ranked_warm_in_flight.load(Ordering::Acquire),
            "worker must have popped ranked graphics pipeline from used_warm with used_warms_in_flight >= 1"
        );
        assert!(WARMED.load(Ordering::Relaxed) > before_warmed, "worker ran Step::Warm");
        assert_eq!(q.list.lock().unwrap().used_warms_in_flight, 0, "warm_finished must clear used_warms_in_flight");
        released(ranked_standin);
    }
}

/// A build's warm-up goes when the build is over or will not run (`complete`,
/// `drop_unstarted_job`): what the translation ahead holds is of no use then.
#[test]
fn a_finished_or_dropped_build_lets_its_warm_up_go() {
    let built = Arc::new(Build::new(Box::new(|| 0), false).with_submit(true, 0, Some(Box::new(|| {}) as Warm)));
    assert!(built.lazy && built.warm.lock().unwrap().is_some());
    complete(&built, 0);
    assert!(built.warm.lock().unwrap().is_none(), "complete drops it");
    let dropped = Arc::new(Build::new(Box::new(|| 0), false).with_submit(true, 0x5EED_C027, Some(Box::new(|| {}) as Warm)));
    assert_eq!(dropped.record, 0x5EED_C027);
    drop_unstarted_job(&dropped);
    assert!(dropped.warm.lock().unwrap().is_none(), "an unstarted job's goes with it");
}

/// A dispatch is put off to the submit only where it would wait now: not with a pipeline that
/// writes only images (its dispatches are left out while it is built) nor with one a bind
/// already waited for past its budget. A submit that says it will wait for a pipeline counts
/// once among its waiters however often it says so, and leaves when that wait runs out; a
/// late or spared pipeline it does not count at all.
#[test]
fn a_dispatch_is_put_off_only_where_it_would_wait() {
    let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
    let (plain, spared) = (0x7E57_F001usize, 0x7E57_F002usize);
    let (go, finish) = mpsc::channel::<()>();
    let finish = Arc::new(Mutex::new(finish));
    for standin in [plain, spared] {
        let finish = finish.clone();
        submit_lazy(standin, true, Box::new(move || {
            let _ = finish.lock().unwrap().recv_timeout(std::time::Duration::from_secs(10));
            0x7171
        }), 0);
    }
    image_only(spared);
    assert!(waits_for(plain));
    assert!(!waits_for(spared), "its dispatches are left out while it is built");
    let p = entry(plain).unwrap();
    want(plain);
    want(plain);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 1, "a submit counts once");
    assert!(p.build.wanted.load(Ordering::Acquire));
    assert_eq!(resolve_within(&p, plain, std::time::Duration::from_millis(50)), plain);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0, "the submit's count leaves with the wait that ran out");
    assert!(!p.build.wanted.load(Ordering::Acquire), "nobody waits: not wanted");
    assert!(!waits_for(plain), "late: binds go on without it");
    // a later submit that puts it off does not wait for it: it does not count
    want(plain);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0, "a late build stays unwanted");
    assert_eq!(resolve_within(&p, plain, std::time::Duration::from_millis(50)), plain);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0);
    // a submit counted before another thread's wait made it late leaves at its own
    {
        let mut d = p.build.demand.lock().unwrap();
        d.ahead = true;
        p.build.add_waiter(&mut d);
    }
    assert_eq!(resolve_within(&p, plain, std::time::Duration::from_millis(50)), plain);
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0, "the submit's count leaves with its wait for a late build");
    want(spared);
    assert_eq!(entry(spared).unwrap().build.demand.lock().unwrap().waiters, 0, "nobody waits for a spared build");
    drop(go);
    let start = std::time::Instant::now();
    while (is_pending(plain) || is_pending(spared)) && start.elapsed() < std::time::Duration::from_secs(20) {
        let _ = resolve(spared);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!waits_for(plain) && !waits_for(spared), "built");
    let _ = released(plain);
    let _ = released(spared);
}

#[test]
fn the_put_off_line_says_what_became_of_the_put_off_dispatches() {
    let last = PutOffStats::default();
    assert_eq!(put_off_line(&last, &last), None);
    let idle = PutOffStats { needed: 5, ..last };
    assert_eq!(put_off_line(&idle, &last), None, "nothing put off: no line");
    let now = PutOffStats { calls: [12, 1, 9, 2, 1], needed: 7, waits: (6, 2_500_000), segments: 24 };
    let before = PutOffStats { calls: [4, 0, 4, 0, 0], waits: (2, 500_000), ..Default::default() };
    let line = put_off_line(&now, &before).unwrap();
    assert!(line.contains("12 put off to the submit (8 in 2 s), 1 waited in the call"), "{line}");
    assert!(line.contains("at submits 9 recorded, 2 skipped (build failed or late), 1 dropped"), "{line}");
    assert!(line.contains("7 pipelines needed by a submit;"), "{line}");
    assert!(line.contains("submits waited 2000 ms for them in 2 s (4 waits; 2500 ms so far)"), "{line}");
    assert!(line.contains("at most 24 segments in a recording"), "{line}");
    assert_eq!(put_off_line(&now, &now), None, "nothing changed: no line");
}

/// A wait that passes a second is noted on its pipeline (and logged once for it).
#[test]
fn a_wait_past_a_second_is_noted_on_its_pipeline() {
    let standin = 0x7E57_C003usize;
    submit(standin, false, Box::new(|| {
        std::thread::sleep(std::time::Duration::from_millis(1100));
        0x6363
    }));
    let p = entry(standin).unwrap();
    assert_eq!(resolve_wait_for(standin, None), 0x6363);
    assert!(p.build.warned.load(Ordering::Relaxed));
    released(standin);
}

/// A build that takes 600 ms and gives `real`.
fn slow(real: usize) -> Job {
    Box::new(move || {
        std::thread::sleep(std::time::Duration::from_millis(600));
        real
    })
}

/// The budget for graphics pipelines is a thread's for a second, not one for each pipeline:
/// once it is spent the next pipeline is not waited for at all, it comes back with time
/// (half of it in half a second) and never grows past itself. With a budget for each
/// pipeline a title's thread stood still that long for every one of hundreds of pipelines
/// it used for the first time.
#[test]
fn the_graphics_budget_is_a_threads_for_a_second() {
    use std::time::{Duration, Instant};
    std::thread::spawn(|| {
        let budget = Duration::from_millis(100);
        let t0 = Instant::now();
        assert_eq!(gfx_wait_left(budget, t0), budget, "all of it at first");
        gfx_wait_spent(Duration::from_millis(100));
        assert_eq!(gfx_wait_left(budget, t0), Duration::ZERO, "spent: the next pipeline is not waited for");
        let half = gfx_wait_left(budget, t0 + Duration::from_millis(500));
        assert!((half.as_secs_f64() - 0.050).abs() < 0.001, "half a second later half of it is back: {half:?}");
        assert_eq!(gfx_wait_left(budget, t0 + Duration::from_secs(5)), budget, "never more than the budget");
        gfx_wait_spent(Duration::from_millis(30));
        let left = gfx_wait_left(budget, t0 + Duration::from_secs(5));
        assert!((left.as_secs_f64() - 0.070).abs() < 0.001, "what was waited is taken off: {left:?}");
        gfx_wait_spent(Duration::from_secs(9));
        assert_eq!(gfx_wait_left(budget, t0 + Duration::from_secs(5)), Duration::ZERO, "a long wait leaves nothing, not a debt");
    })
    .join()
    .unwrap();
}

/// With a budget for graphics pipelines a draw waits no longer than it and later draws of
/// that pipeline do not wait; a dispatch waits for its compute pipeline however long it takes.
#[test]
fn only_a_graphics_pipeline_is_left_after_its_budget() {
    use std::time::{Duration, Instant};
    let (gfx, cs) = (0x7E57_C020usize, 0x7E57_C021usize);
    submit(gfx, false, slow(0x6565));
    submit(cs, true, slow(0x6666));
    let budget = Some(Duration::from_millis(30));
    let t = Instant::now();
    assert_eq!(resolve_wait_budgets(gfx, None, budget, None), gfx, "not built within the budget: the stand-in");
    assert!(t.elapsed() < Duration::from_millis(400), "waited {:?}", t.elapsed());
    let t = Instant::now();
    assert_eq!(resolve_wait_budgets(gfx, None, budget, None), gfx);
    assert!(t.elapsed() < Duration::from_millis(20), "a late pipeline is not waited for again ({:?})", t.elapsed());
    assert_eq!(resolve_wait_budgets(cs, None, budget, None), 0x6666, "a compute pipeline is waited for");
    let start = Instant::now();
    while is_pending(gfx) && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(resolve_wait_budgets(gfx, None, budget, None), 0x6565, "built by a worker");
    let all = Some(Duration::from_secs(5));
    assert_eq!(budget_for(true, all, budget, None), all, "UCL_PSO_WAIT_MS still holds for compute");
    assert_eq!(budget_for(false, all, None, None), all);
    assert_eq!(budget_for(false, all, budget, None), budget);
    assert_eq!(budget_of(None), None);
    assert_eq!(budget_of(Some("0")), None, "0: wait until built");
    assert_eq!(budget_of(Some(" 250 ")), Some(Duration::from_millis(250)));
    assert_eq!(budget_of(Some("soon")), None);
    released(gfx);
    released(cs);
}

/// A build a bind gave up waiting for is no longer wanted (it goes back behind the gate of
/// huge driver compiles); it was wanted while the bind waited.
#[test]
fn a_build_is_no_longer_wanted_once_its_wait_ran_out() {
    use std::time::{Duration, Instant};
    let standin = 0x7E57_C022usize;
    let (started_tx, started) = mpsc::channel();
    submit(standin, false, Box::new(move || {
        started_tx.send(()).unwrap();
        let until = |want: bool| {
            let t = Instant::now();
            while build_is_wanted() != want && t.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
            build_is_wanted() == want
        };
        if until(true) && until(false) { 0x6767 } else { 1 }
    }));
    started.recv().unwrap();
    assert_eq!(resolve_wait_budgets(standin, None, Some(Duration::from_millis(300)), None), standin);
    let start = Instant::now();
    while is_pending(standin) && start.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(resolve(standin), 0x6767, "wanted while the bind waited, not after it gave up");
    released(standin);
}

/// With a budget of compute pipelines (`UCL_CS_PSO_WAIT_MS`) a dispatch waits no longer than
/// it and later dispatches of that pipeline do not wait; the bind's thread does not build the
/// pipeline, a worker does – also a lazy one nobody sent to the workers yet. Without it a
/// compute pipeline is waited for as before.
#[test]
fn a_compute_pipeline_is_waited_for_no_longer_than_its_own_budget() {
    use std::time::{Duration, Instant};
    let standin = 0x7E57_C023usize;
    let (built_on, on) = mpsc::channel();
    let (go, finish) = mpsc::channel::<()>();
    submit_lazy(standin, true, Box::new(move || {
        let _ = built_on.send(std::thread::current().id());
        let _ = finish.recv();
        0x6868
    }), 0);
    let cs = Some(Duration::from_millis(30));
    let t = Instant::now();
    assert_eq!(resolve_wait_budgets(standin, None, None, cs), standin, "not built within the budget: the stand-in");
    assert!(t.elapsed() < Duration::from_millis(400), "waited {:?}", t.elapsed());
    let builder = on.recv_timeout(Duration::from_secs(10)).expect("a worker builds it");
    assert_ne!(builder, std::thread::current().id(), "the bind's thread does not build it");
    let t = Instant::now();
    assert_eq!(resolve_wait_budgets(standin, None, None, cs), standin);
    assert!(t.elapsed() < Duration::from_millis(20), "a late pipeline is not waited for again ({:?})", t.elapsed());
    go.send(()).unwrap();
    let start = Instant::now();
    while is_pending(standin) && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(resolve_wait_budgets(standin, None, None, cs), 0x6868, "built by a worker");
    released(standin);
    let (all, gfx) = (Some(Duration::from_secs(5)), Some(Duration::from_millis(100)));
    assert_eq!(budget_for(true, None, None, None), None, "unset: a compute pipeline is waited for until it is built");
    assert_eq!(budget_for(true, None, gfx, None), None, "the graphics budget is not one of compute pipelines");
    assert_eq!(budget_for(true, all, gfx, None), all, "unset: UCL_PSO_WAIT_MS as before");
    assert_eq!(budget_for(true, all, gfx, cs), cs, "its own before UCL_PSO_WAIT_MS");
    assert_eq!(budget_for(true, None, None, cs), cs);
    assert_eq!(budget_for(false, all, None, cs), all, "not one of graphics pipelines");
    assert_eq!(budget_for(false, None, gfx, cs), gfx);
    assert_eq!(budget_for(false, None, None, cs), None);
}

/// A late compute program is logged once, not once for each of its pipelines.
#[test]
fn a_late_compute_program_is_logged_once() {
    assert!(first_late(0x5EED_C024));
    assert!(!first_late(0x5EED_C024), "another pipeline of the same program");
    assert!(first_late(0x5EED_C025));
}

/// `peek` names the real pipeline once built and, unlike `resolve`, neither notes a use nor
/// sends a lazy one to the workers.
#[test]
fn a_peek_changes_nothing() {
    let standin = 0x7E57_C0DEusize;
    let build = Arc::new(Build::new(Box::new(|| 0), false));
    let p = Arc::new(Pending {
        build: build.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0x5EED_C0DE,
        manifest_recipe: AtomicU64::new(0),
        track_used: true,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin, p.clone());
    assert_eq!(peek(standin), standin, "not built");
    assert!(!build.sent.load(Ordering::Acquire) && !build.used.load(Ordering::Relaxed));
    build.real.store(0x6A6B, Ordering::Release);
    assert_eq!(peek(standin), 0x6A6B);
    assert_eq!(peek(0x7E57_C0DF), 0x7E57_C0DF, "not async");
    assert!(Arc::ptr_eq(&PENDING.remove(standin).unwrap(), &p));
}

#[test]
fn gfx_and_cs_wait_budgets_are_phase_aware_by_default() {
    use std::time::Duration;
    for raw in [None, Some(""), Some("   "), Some("invalid"), Some("false"), Some("FALSE")] {
        let gfx_setting = parse_gfx_wait_setting(raw);
        assert_eq!(gfx_setting, GfxWaitSetting::Unbounded, "gfx default must be unbounded: raw={raw:?}");
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert_eq!(effective_gfx_wait_budget(gfx_setting, phase), None);
        }

        let cs_setting = parse_cs_wait_setting(raw);
        assert_eq!(cs_setting, GfxWaitSetting::Unbounded, "cs default must be unbounded: raw={raw:?}");
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert_eq!(effective_cs_wait_budget(cs_setting, phase), None);
        }
    }

    if std::env::var_os("UCL_GFX_PSO_WAIT_MS").is_none() {
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        assert_eq!(gfx_wait_budget(), None, "live gfx_wait_budget() must default to None");
    }
    if std::env::var_os("UCL_CS_PSO_WAIT_MS").is_none() {
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        assert_eq!(cs_wait_budget(), None, "live cs_wait_budget() must default to None");
        assert!(!cs_goes_on(), "live cs_goes_on() must default to false");
    }
    if std::env::var_os("UCL_PSO_IMAGE_SKIP").is_none() {
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        assert!(!image_skip(), "live image_skip() must default to false (AlwaysOff)");
        assert!(!image_skip_active_now(), "live image_skip_active_now() must default to false");
    }

    for raw in [Some("phase"), Some(" PHASE "), Some("auto"), Some("Auto")] {
        let gfx_setting = parse_gfx_wait_setting(raw);
        assert_eq!(gfx_setting, GfxWaitSetting::DefaultPhaseAware, "raw={raw:?}");
        assert_eq!(effective_gfx_wait_budget(gfx_setting, CompilePhase::Idle), None);
        assert_eq!(effective_gfx_wait_budget(gfx_setting, CompilePhase::BulkCompile), None);
        assert_eq!(
            effective_gfx_wait_budget(gfx_setting, CompilePhase::Gameplay),
            Some(Duration::from_millis(DEFAULT_GFX_WAIT_MS))
        );

        let cs_setting = parse_cs_wait_setting(raw);
        assert_eq!(cs_setting, GfxWaitSetting::DefaultPhaseAware, "raw={raw:?}");
        assert_eq!(effective_cs_wait_budget(cs_setting, CompilePhase::Idle), None);
        assert_eq!(effective_cs_wait_budget(cs_setting, CompilePhase::BulkCompile), None);
        assert_eq!(
            effective_cs_wait_budget(cs_setting, CompilePhase::Gameplay),
            Some(Duration::from_millis(DEFAULT_CS_WAIT_MS))
        );
    }

    for raw in [Some("0"), Some(" 0 "), Some("unbounded"), Some("UNBOUNDED"), Some("off"), Some(" Off ")] {
        let gfx_setting = parse_gfx_wait_setting(raw);
        assert_eq!(gfx_setting, GfxWaitSetting::Unbounded, "raw={raw:?}");
        let cs_setting = parse_cs_wait_setting(raw);
        assert_eq!(cs_setting, GfxWaitSetting::Unbounded, "raw={raw:?}");
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert_eq!(effective_gfx_wait_budget(gfx_setting, phase), None);
            assert_eq!(effective_cs_wait_budget(cs_setting, phase), None);
        }
    }

    for (raw, ms) in [(Some("10"), 10u64), (Some(" 250 "), 250u64)] {
        let gfx_setting = parse_gfx_wait_setting(raw);
        assert_eq!(gfx_setting, GfxWaitSetting::Fixed(Duration::from_millis(ms)));
        let cs_setting = parse_cs_wait_setting(raw);
        assert_eq!(cs_setting, GfxWaitSetting::Fixed(Duration::from_millis(ms)));
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert_eq!(effective_gfx_wait_budget(gfx_setting, phase), Some(Duration::from_millis(ms)));
            assert_eq!(effective_cs_wait_budget(cs_setting, phase), Some(Duration::from_millis(ms)));
        }
    }

    assert_eq!(budget_of(None), None);
    assert_eq!(budget_of(Some("0")), None);
    assert_eq!(budget_of(Some("50")), Some(Duration::from_millis(50)));

    let mut keys = std::collections::HashMap::new();
    keys.insert(0xaaaa_0001u64, CsSkipEntry { count: 5, state: "spared", age_s: 12 });
    keys.insert(0xbbbb_0002u64, CsSkipEntry { count: 12, state: "run+w", age_s: 45 });
    keys.insert(0xcccc_0003u64, CsSkipEntry { count: 2, state: "queued", age_s: 3 });
    let line = format_cs_unbuilt_skips_line(19, &keys);
    assert_eq!(
        line,
        "D3D12.X: cs dispatches skipped for unbuilt PSO: 19 (top: 00000000bbbb0002x12[run+w,45s], 00000000aaaa0001x5[spared,12s], 00000000cccc0003x2[queued,3s])"
    );

    // Bounded skip promotion marks an unbuilt skipped compute build `wanted` (capped by
    // `MAX_SKIP_PROMOTED`) and releases the promotion slot on `complete()`.
    let before_slots = SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire);
    let dummy_q = BuildQueue::new();
    let mut standins = Vec::new();
    for i in 0..3usize {
        let st = 0x7E57_C501 + i;
        let b = Arc::new(Build::new_keyed_kind(
            Box::new(|| 0),
            true,
            None,
            None,
            PipelineKind::Compute,
        ));
        // Park a queued handle on a local unserviced `BuildQueue` while keeping `b.job = Some(...)`
        // so the build is genuinely queued (not running) and does not spawn global workers.
        *b.queued.lock().unwrap() = dummy_q.submit(Priority::Preload, Box::new(|| {}));
        let p = Arc::new(Pending {
            build: b.clone(),
            driver: AtomicUsize::new(0),
            compute: true,
            key: 0xF001 + i as u64,
            manifest_recipe: AtomicU64::new(0),
            track_used: false,
            used: Default::default(),
            late: Default::default(),
            spared: AtomicBool::new(true),
            on_use: Default::default(),
        });
        PENDING.insert(st, p);
        standins.push((st, b));
    }
    for &(st, _) in &standins {
        note_cs_unbuilt_skip_pso(st);
    }
    let promoted = standins
        .iter()
        .filter(|(_, b)| b.skip_promoted.load(Ordering::Acquire) == SKIP_PROMO_QUEUED)
        .count();
    assert_eq!(promoted, MAX_SKIP_PROMOTED.min(3));
    assert!(standins[0].1.wanted.load(Ordering::Acquire));
    assert_eq!(SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire), before_slots + promoted);
    // Starting build #0 frees its queued promotion slot while preserving `wanted`, allowing the
    // 3rd queued compute PSO to be promoted immediately.
    standins[0].1.release_skip_promotion_slot();
    assert_eq!(standins[0].1.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_RUNNING);
    assert!(standins[0].1.wanted.load(Ordering::Acquire));
    assert_eq!(SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire), before_slots + promoted - 1);
    note_cs_unbuilt_skip_pso(standins[2].0);
    assert_eq!(standins[2].1.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_QUEUED);
    assert!(standins[2].1.wanted.load(Ordering::Acquire));
    for (st, b) in standins {
        complete(&b, 0);
        assert_eq!(b.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_NONE);
        assert!(!b.wanted.load(Ordering::Acquire));
        PENDING.remove(st);
    }
    assert_eq!(SKIP_PROMOTED_ACTIVE.load(Ordering::Acquire), before_slots);
}

#[test]
fn image_skip_is_phase_aware_by_default_and_logs_unique_records_plus_powers_of_two() {
    for raw in [None, Some(""), Some("   "), Some("0"), Some(" 0 "), Some("false"), Some("OFF"), Some("unknown")] {
        let setting = parse_image_skip_setting(raw);
        assert_eq!(setting, ImageSkipSetting::AlwaysOff, "raw={raw:?}");
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert!(!effective_image_skip(setting, phase));
        }
    }
    for raw in [Some("phase"), Some(" PHASE "), Some("auto"), Some("Auto")] {
        let setting = parse_image_skip_setting(raw);
        assert_eq!(setting, ImageSkipSetting::DefaultPhaseAware, "raw={raw:?}");
        assert!(!effective_image_skip(setting, CompilePhase::Idle));
        assert!(!effective_image_skip(setting, CompilePhase::BulkCompile));
        assert!(effective_image_skip(setting, CompilePhase::Gameplay));
    }
    for raw in [Some("1"), Some(" 1 "), Some("true"), Some("on")] {
        let setting = parse_image_skip_setting(raw);
        assert_eq!(setting, ImageSkipSetting::AlwaysOn, "raw={raw:?}");
        for phase in [CompilePhase::Idle, CompilePhase::BulkCompile, CompilePhase::Gameplay] {
            assert!(effective_image_skip(setting, phase));
        }
    }

    assert!(!first_spared_record(0));
    assert!(first_spared_record(0x5EED_5A01));
    assert!(!first_spared_record(0x5EED_5A01), "same record logged once as first");
    assert!(first_spared_record(0x5EED_5A02));

    assert!(should_log_spared_skip(true, 3));
    assert!(should_log_spared_skip(false, 1));
    assert!(should_log_spared_skip(false, 2));
    assert!(!should_log_spared_skip(false, 3));
    assert!(should_log_spared_skip(false, 4));
    assert!(!should_log_spared_skip(false, 5));
    assert!(should_log_spared_skip(false, 64));
}

#[test]
fn spared_image_only_compute_waits_in_bulk_compile_and_skips_in_gameplay() {
    use std::time::{Duration, Instant};

    // 1. During BulkCompile (with opt-in phase-aware setting), a tagged `image_only` compute
    //    pipeline MUST wait normally (no skip).
    let bulk_standin = 0x7E57_E801usize;
    submit_lazy_keyed_with(
        bulk_standin,
        true,
        Box::new(|| {
            std::thread::sleep(Duration::from_millis(45));
            0x8181
        }),
        0,
        None,
        None,
        0x5EED_E801,
    );
    image_only(bulk_standin);
    {
        let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::BulkCompile);
        assert!(waits_for(bulk_standin), "spared pipeline must wait during BulkCompile");
        let p = entry(bulk_standin).unwrap();
        let resolved = resolve_wait_pending(&p, bulk_standin, None);
        assert_eq!(resolved, 0x8181, "spared pipeline must build and wait during BulkCompile");
    }
    let _ = released(bulk_standin);

    // 2. With default `AlwaysOff`, even during Gameplay a tagged `image_only` pipeline waits
    //    normally; with explicit `DefaultPhaseAware`, it skips immediately during Gameplay and
    //    increments `GAMEPLAY_IMAGE_SKIPS` / `IMAGE_SKIPS` on every skipped bind while building.
    let gp_standin = 0x7E57_E802usize;
    let (go, finish) = mpsc::channel::<()>();
    submit_lazy_keyed_with(
        gp_standin,
        true,
        Box::new(move || {
            let _ = finish.recv_timeout(Duration::from_secs(10));
            0x8282
        }),
        0,
        None,
        None,
        0x5EED_E802,
    );
    image_only(gp_standin);
    {
        let _skip_off = TestImageSkipGuard::set(ImageSkipSetting::AlwaysOff);
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        assert!(waits_for(gp_standin), "default AlwaysOff must NOT skip image-only pipelines in Gameplay");
    }
    let skips_before = IMAGE_SKIPS.load(Ordering::Relaxed);
    let gp_skips_before = GAMEPLAY_IMAGE_SKIPS.load(Ordering::Relaxed);
    {
        let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        assert!(!waits_for(gp_standin), "spared pipeline must skip during Gameplay when opted in");
        let p = entry(gp_standin).unwrap();
        assert_eq!(resolve_wait_pending(&p, gp_standin, None), gp_standin);
        assert_eq!(resolve_wait_pending(&p, gp_standin, None), gp_standin);
        assert!(IMAGE_SKIPS.load(Ordering::Relaxed) >= skips_before + 2);
        assert!(GAMEPLAY_IMAGE_SKIPS.load(Ordering::Relaxed) >= gp_skips_before + 2);
    }
    let _ = go.send(());
    let start = Instant::now();
    while is_pending(gp_standin) && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    {
        let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        let p = entry(gp_standin).unwrap();
        assert_eq!(resolve_wait_pending(&p, gp_standin, None), 0x8282);
    }
    let _ = released(gp_standin);
}

#[test]
fn gfx_standin_fallback_is_phase_aware_counts_draws_and_deduplicates_first_log() {
    use std::time::{Duration, Instant};

    // During BulkCompile (with default unset UCL_GFX_PSO_WAIT_MS), a graphics pipeline waits past 16 ms.
    let bulk_gfx = 0x7E57_E811usize;
    submit_lazy(
        bulk_gfx,
        false,
        Box::new(|| {
            std::thread::sleep(Duration::from_millis(45));
            0x8383
        }),
        0x5EED_E811,
    );
    {
        let _gfx_opt = TestGfxWaitGuard::set(GfxWaitSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::BulkCompile);
        assert_eq!(resolve_wait(bulk_gfx), 0x8383, "graphics bind must wait in BulkCompile");
    }
    let _ = released(bulk_gfx);

    // During Gameplay with explicit phase-aware opt-in, a slow graphics pipeline falls back to its
    // stand-in and counts both the initial timeout and subsequent late binds in `STANDIN_DRAWS`
    // and `GAMEPLAY_STANDIN_DRAWS`.
    let gp_gfx = 0x7E57_E812usize;
    let (go, finish) = mpsc::channel::<()>();
    submit_lazy(
        gp_gfx,
        false,
        Box::new(move || {
            let _ = finish.recv_timeout(Duration::from_secs(10));
            0x8484
        }),
        0x5EED_E812,
    );
    let draws_before = STANDIN_DRAWS.load(Ordering::Relaxed);
    let gp_draws_before = GAMEPLAY_STANDIN_DRAWS.load(Ordering::Relaxed);
    {
        let _gfx_opt = TestGfxWaitGuard::set(GfxWaitSetting::DefaultPhaseAware);
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        let p = entry(gp_gfx).unwrap();
        assert_eq!(gfx_standin_hash(&p), 0x5EED_E812);
        assert_eq!(resolve_wait(gp_gfx), gp_gfx, "slow graphics pipeline must fall back in Gameplay");
        assert_eq!(resolve_wait(gp_gfx), gp_gfx, "subsequent late bind returns stand-in immediately");
        assert!(STANDIN_DRAWS.load(Ordering::Relaxed) >= draws_before + 2);
        assert!(GAMEPLAY_STANDIN_DRAWS.load(Ordering::Relaxed) >= gp_draws_before + 2);
        assert!(!first_gfx_standin(0x5EED_E812), "first stand-in hash must already be marked logged");
    }
    let _ = go.send(());
    let start = Instant::now();
    while is_pending(gp_gfx) && start.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(resolve(gp_gfx), 0x8484);
    let _ = released(gp_gfx);
}

#[test]
fn compile_phase_classification_telemetry_and_watchdog_summary() {
    // Phase classification follows cause (pending compile/translation work), not just low FPS:
    // - > 2 presents in 2 s => Gameplay regardless of compile load;
    // - <= 2 presents + real compile work => BulkCompile;
    // - <= 2 presents without bulk work (slow world or title loading) => Gameplay;
    // - 0 presents and completely quiet => Idle.
    assert_eq!(classify_compile_phase(0, false, false), CompilePhase::Idle);
    assert_eq!(classify_compile_phase(1, false, false), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(2, false, false), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(0, true, false), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(2, true, false), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(0, true, true), CompilePhase::BulkCompile);
    assert_eq!(classify_compile_phase(1, true, true), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(2, true, true), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(3, false, false), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(3, true, true), CompilePhase::Gameplay);
    assert_eq!(classify_compile_phase(120, true, true), CompilePhase::Gameplay);

    assert!(!has_bulk_compile_work(0, 0, 0, 0, 0));
    assert!(!has_bulk_compile_work(0, 0, 0, 2, 5));
    assert!(has_bulk_compile_work(1, 0, 0, 0, 0));
    assert!(has_bulk_compile_work(0, 1, 0, 0, 0));
    assert!(has_bulk_compile_work(0, 0, 1, 0, 0));
    assert!(has_bulk_compile_work(0, 0, 0, 3, 5));

    assert_eq!(CompilePhase::Idle.as_str(), "idle");
    assert_eq!(CompilePhase::BulkCompile.as_str(), "bulk-compile");
    assert_eq!(CompilePhase::Gameplay.as_str(), "gameplay");
    assert_eq!(CompilePhase::from_u8(COMPILE_PHASE_IDLE), CompilePhase::Idle);
    assert_eq!(CompilePhase::from_u8(COMPILE_PHASE_BULK_COMPILE), CompilePhase::BulkCompile);
    assert_eq!(CompilePhase::from_u8(COMPILE_PHASE_GAMEPLAY), CompilePhase::Gameplay);

    let line = compile_telemetry_line(&CompileTelemetry {
        phase: CompilePhase::BulkCompile,
        slow_presents: true,
        queued_blocking: 1,
        queued_bound: 4,
        queued_preload: 12,
        queued_ahead: 50,
        translate_running: 3,
        translate_done: 42,
        driver_running: 2,
        driver_blob_running: 1,
        driver_waiting: 3,
        driver_done: 99,
        longest_wait_ms: 420,
        submits_held: 1,
        gameplay_waits: 5,
        gameplay_wait_ms: 88,
        standin_draws: 12,
        standin_draws_total: 14,
        standin_peak: 7,
        image_skips: 3,
        image_skips_total: 4,
    });
    assert_eq!(
        line,
        "D3D12.X: compile telemetry [phase=bulk-compile]: queued(blocking=1 bound=4 preload=12 ahead=50), translate(running=3 done=42), driver(running=2 blob=1 waiting=3 done=99), longest_wait=420 ms, submits_held=1, gameplay_waits=5 (88 ms), standin_draws=12 (total 14), standin_peak=7/f, image_skips=3 (total 4)"
    );

    let slow_line = compile_telemetry_line(&CompileTelemetry {
        phase: CompilePhase::Gameplay,
        slow_presents: true,
        queued_blocking: 0,
        queued_bound: 2,
        queued_preload: 0,
        queued_ahead: 0,
        translate_running: 0,
        translate_done: 42,
        driver_running: 0,
        driver_blob_running: 2,
        driver_waiting: 0,
        driver_done: 662,
        longest_wait_ms: 0,
        submits_held: 0,
        gameplay_waits: 3,
        gameplay_wait_ms: 2134,
        standin_draws: 0,
        standin_draws_total: 0,
        standin_peak: 0,
        image_skips: 0,
        image_skips_total: 0,
    });
    assert!(slow_line.contains("[phase=gameplay(slow)]:"), "got: {slow_line}");
    assert!(slow_line.contains("driver(running=0 blob=2 waiting=0 done=662)"), "got: {slow_line}");

    // `complete()` bumps monotonic `build_completions()`.
    let before_completions = build_completions();
    let done_build = Arc::new(Build::new(Box::new(|| 0), false));
    complete(&done_build, 0);
    assert!(build_completions() > before_completions);

    // `watchdog_compile_summary()` reports blocked/wanted builds and never deadlocks even if a
    // PENDING shard lock is held by another thread.
    let standin = 0x7E57_D441usize;
    let build = Arc::new(
        Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Compute)
            .with_submit(true, 0xCAFE_BABE_1234_5678, None),
    );
    build.huge.store(true, Ordering::Relaxed);
    build.blocked.store(1, Ordering::Release);
    build.wanted.store(true, Ordering::Release);
    let p = Arc::new(Pending {
        build: build.clone(),
        driver: AtomicUsize::new(0),
        compute: true,
        key: 0x1111,
        manifest_recipe: AtomicU64::new(0),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin, p);
    let summary = watchdog_compile_summary();
    assert!(summary.contains("cs rec=cafebabe12345678 huge blocked=1 unsent"), "{summary}");
    assert!(summary.contains("driver(running="), "{summary}");
    assert!(summary.contains("queued("), "{summary}");

    // Hold a shard lock on this thread and call `watchdog_compile_summary()` — must not deadlock!
    let other_shard = (pending_shard_index(standin) + 1) % PENDING_SHARDS;
    let _held_shard = PENDING.shards[other_shard].lock().unwrap();
    let locked_summary = watchdog_compile_summary();
    assert!(locked_summary.contains("skipped 1 locked shards"), "{locked_summary}");
    drop(_held_shard);
    PENDING.remove(standin);
}

#[test]
fn pinned_and_indirect_resolve_enforce_gameplay_gfx_wait_budget() {
    let _gfx_opt = TestGfxWaitGuard::set(GfxWaitSetting::DefaultPhaseAware);
    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
    let standin = 0x7E57_D552usize;
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_worker = gate.clone();
    // Graphics build that blocks until released by the test so the 16 ms Gameplay gfx budget
    // MUST time out and return the stand-in instead of hanging indefinitely.
    let build = Arc::new(Build::new_keyed_kind(
        Box::new(move || {
            let (m, cv) = &*gate_worker;
            let mut open = m.lock().unwrap();
            while !*open {
                open = cv.wait(open).unwrap();
            }
            0xDEAD_BEEF
        }),
        true,
        None,
        None,
        PipelineKind::Graphics,
    ));
    let p = Arc::new(Pending {
        build: build.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0x2222,
        manifest_recipe: AtomicU64::new(0),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin, p.clone());
    let before_standins = GAMEPLAY_STANDIN_DRAWS.load(Ordering::Relaxed);

    let start = std::time::Instant::now();
    let (resolved, generation) = resolve_and_pin_pending(standin, &p, ResolveMode::Wait);
    let elapsed = start.elapsed();
    assert_eq!(resolved, standin, "Gameplay gfx ResolveMode::Wait must return stand-in after 16 ms budget");
    assert!(generation.is_none());
    assert!(elapsed < std::time::Duration::from_millis(500), "must not hang unboundedly, waited {elapsed:?}");
    assert!(p.late.load(Ordering::Acquire), "timed-out gfx build should be marked late");
    assert!(
        GAMEPLAY_STANDIN_DRAWS.load(Ordering::Relaxed) > before_standins,
        "standin_draws counter must increment when Gameplay gfx budget expires"
    );

    // Retained emission path must also honor the Gameplay gfx budget (now immediately via `late`).
    let choice = resolve_retained_for_emission(standin, &p);
    assert!(matches!(choice, PipelineChoice::Unavailable));

    // ExecuteIndirect retained resolution path must also honor the Gameplay gfx budget.
    let pr = begin_pipeline_resolution(standin).expect("begin_pipeline_resolution");
    assert!(matches!(
        pr.resolve_for_indirect(),
        IndirectPipelineChoice::InitialFallback { raw, bound_unbuilt: true } if raw == standin
    ));

    // Release the worker cleanly and clean up.
    {
        let (m, cv) = &*gate;
        *m.lock().unwrap() = true;
        cv.notify_all();
    }
    PENDING.remove(standin);
}

/// Pausing a ranked preload under memory pressure returns the build to lazy state (`sent=false`).
/// Calling `want()` from another thread either after the pause or racing concurrently with the
/// preload worker must re-schedule the build and complete it rather than stranding a waiter.
#[test]
fn paused_preload_completes_when_wanted_from_another_thread() {
    struct ForceHeadroomOffGuard;
    impl Drop for ForceHeadroomOffGuard {
        fn drop(&mut self) {
            used_pipelines::set_force_preload_headroom_off(false);
        }
    }
    used_pipelines::set_force_preload_headroom_off(true);
    let _guard = ForceHeadroomOffGuard;

    // 1. Deterministic post-pause `want()` from another thread.
    let q = BuildQueue::new();
    let build = Arc::new(Build::new(Box::new(|| 0x4242), true));
    enqueue_on(&q, &build, Priority::Preload, true);
    PRELOAD_WORKER.set(true);
    let ran = q.try_run_one();
    PRELOAD_WORKER.set(false);
    assert!(ran, "preload job should be popped and paused");
    assert!(!build.sent.load(Ordering::Acquire), "paused preload must clear sent");
    assert!(build.paused_preload.load(Ordering::Acquire), "paused preload must mark paused_preload");
    assert!(!build.completed.load(Ordering::Acquire), "paused preload must not have built yet");
    assert!(build.queued.lock().unwrap().is_none(), "paused preload must clear queued handle");

    let b2 = build.clone();
    let waiter = std::thread::spawn(move || {
        b2.want();
        let mut done = b2.done.lock().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !*done {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!rem.is_zero(), "blocking want() stranded on paused preload");
            let (g, _) = b2.cv.wait_timeout(done, rem).unwrap();
            done = g;
        }
        b2.leave();
        b2.real.load(Ordering::Acquire)
    });
    assert_eq!(waiter.join().unwrap(), 0x4242, "wanted build must complete on normal workers");

    // 2. Concurrent race between preload pause and `want()` across multiple builds.
    for i in 0..16usize {
        let q = Arc::new(BuildQueue::new());
        let expected = 0x5000 + i;
        let build = Arc::new(Build::new(Box::new(move || expected), true));
        enqueue_on(&q, &build, Priority::Preload, true);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let q_w = q.clone();
        let bar_w = barrier.clone();
        let worker = std::thread::spawn(move || {
            PRELOAD_WORKER.set(true);
            bar_w.wait();
            let _ = q_w.try_run_one();
            PRELOAD_WORKER.set(false);
        });
        let b_t = build.clone();
        let bar_t = barrier.clone();
        let waiter = std::thread::spawn(move || {
            bar_t.wait();
            b_t.want();
            let mut done = b_t.done.lock().unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !*done {
                let rem = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!rem.is_zero(), "concurrent want() vs preload pause stranded on iter {i}");
                let (g, _) = b_t.cv.wait_timeout(done, rem).unwrap();
                done = g;
            }
            b_t.leave();
            b_t.real.load(Ordering::Acquire)
        });
        worker.join().unwrap();
        assert_eq!(waiter.join().unwrap(), expected);
    }
}

#[test]
fn resolve_pending_keeps_bound_soon_and_leave_separates_gfx_from_cs() {
    let q = BuildQueue::new();
    let out = Arc::new(Mutex::new(Vec::new()));

    let make = |id: u32, kind: PipelineKind, prio: Priority| -> Arc<Build> {
        let out = out.clone();
        let b = Arc::new(Build::new_keyed_kind(
            Box::new(move || {
                out.lock().unwrap().push(id);
                0
            }),
            true,
            None,
            None,
            kind,
        ));
        enqueue_on(&q, &b, prio, prio <= Priority::Preload);
        b
    };

    // 1. Lazy graphics build already in `Preload`, bound via `resolve_pending`:
    // promoted to `BoundSoon` (NOT `Foreground`), so a `Foreground` compute build still beats it.
    let gfx_preload = make(1, PipelineKind::Graphics, Priority::Preload);
    let p_gfx_preload = structured_pending(gfx_preload.clone(), false);
    assert_eq!(resolve_pending(&p_gfx_preload, 0x7E57_F201), 0x7E57_F201);

    // 2. Timed-out graphics build (`want()` -> `leave()`) lowers to `BoundSoon`.
    let gfx_late = make(2, PipelineKind::Graphics, Priority::BoundSoon);
    gfx_late.want();
    gfx_late.leave();

    // 3. Timed-out compute build (`want()` -> `leave()`) lowers to `Foreground` (strictly above `BoundSoon`).
    let cs_late = make(3, PipelineKind::Compute, Priority::BoundSoon);
    cs_late.want();
    cs_late.leave();

    while q.try_run_one() {}
    assert_eq!(
        *out.lock().unwrap(),
        [3, 1, 2],
        "timed-out compute (Foreground) must dequeue ahead of bound/timed-out graphics (BoundSoon)"
    );
}

#[test]
fn cs_skip_promotes_queued_to_blocking_gate_parked_to_wanted_and_caps_rescue_once_per_frame() {
    use std::time::{Duration, Instant};

    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
    assert!(
        CS_RESCUE_WAIT_MAX <= Duration::from_millis(1000),
        "CS_RESCUE_WAIT_MAX must stay <= 1000 ms"
    );

    // Part A: Queued compute build (`!running`) skipped across `CS_RESCUE_SKIP_FRAMES` distinct
    // gameplay frames promotes unconditionally from `Foreground` to `Blocking` without spending
    // `cs_rescue_waited`.
    let q = BuildQueue::new();
    let order = Arc::new(Mutex::new(Vec::new()));
    let order_peer = order.clone();
    let peer = Arc::new(Build::new_keyed_kind(
        Box::new(move || {
            order_peer.lock().unwrap().push("peer_fg");
            0
        }),
        true,
        None,
        None,
        PipelineKind::Compute,
    ));
    enqueue_on(&q, &peer, Priority::Foreground, false);

    let order_target = order.clone();
    let queued_cs = Arc::new(Build::new_keyed_kind(
        Box::new(move || {
            order_target.lock().unwrap().push("promoted_blocking");
            0
        }),
        true,
        None,
        None,
        PipelineKind::Compute,
    ));
    // Mark `wanted = true` (modeling a compute build sitting `queued+w`) so Part A isolates the
    // 30-frame `!running` `Blocking` promotion path without mutating global `SKIP_PROMOTED_ACTIVE`
    // while sibling tests run in parallel.
    queued_cs.wanted.store(true, Ordering::Release);
    enqueue_on(&q, &queued_cs, Priority::Foreground, false);
    let st_queued = 0x7E57_F301usize;
    PENDING.insert(
        st_queued,
        Arc::new(Pending {
            build: queued_cs.clone(),
            driver: AtomicUsize::new(0),
            compute: true,
            key: 0x7E57_F301,
            manifest_recipe: AtomicU64::new(0),
            track_used: false,
            used: Default::default(),
            late: Default::default(),
            spared: Default::default(),
            on_use: Default::default(),
        }),
    );
    for step in 0..CS_RESCUE_SKIP_FRAMES {
        note_cs_unbuilt_skip_pso_at_with_budget(
            st_queued,
            0x7E57_A000 + step as u64,
            Duration::from_millis(20),
        );
    }
    assert!(
        !queued_cs.cs_rescue_waited.load(Ordering::Acquire),
        "queued (!running) build must not spend rescue_wait_once"
    );
    assert_eq!(queued_cs.skip_key_hash.load(Ordering::Acquire), 0x7E57_F301);
    assert!(
        q.try_run_one_between(Priority::Blocking, Priority::Blocking),
        "30-frame queued compute build must be promoted to Priority::Blocking"
    );
    assert_eq!(
        queued_cs.skip_key_hash.load(Ordering::Acquire),
        0,
        "completing the build must clear its skip leaderboard hash"
    );
    while q.try_run_one() {}
    assert_eq!(*order.lock().unwrap(), ["promoted_blocking", "peer_fg"]);
    PENDING.remove(st_queued);

    // Part B: Gate-parked compute build (`running == true`, `!in_driver`) immediately gets
    // `wanted = true` in `SKIP_PROMO_RUNNING` state (never consuming a queued promotion slot) and
    // NEVER triggers `rescue_wait_once` even past 30 frames.
    let gate_cs = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0),
        true,
        None,
        None,
        PipelineKind::Compute,
    ));
    let _taken_job = gate_cs.job.lock().unwrap().take(); // running == true, in_driver == false
    let st_gate = 0x7E57_F302usize;
    PENDING.insert(
        st_gate,
        Arc::new(Pending {
            build: gate_cs.clone(),
            driver: AtomicUsize::new(0),
            compute: true,
            key: 0x7E57_F302,
            manifest_recipe: AtomicU64::new(0),
            track_used: false,
            used: Default::default(),
            late: Default::default(),
            spared: Default::default(),
            on_use: Default::default(),
        }),
    );
    note_cs_unbuilt_skip_pso_at_with_budget(st_gate, 0x7E57_B000, Duration::from_millis(20));
    assert!(gate_cs.wanted.load(Ordering::Acquire), "gate-parked compute build must receive wanted=true");
    assert_eq!(
        gate_cs.skip_promoted.load(Ordering::Acquire),
        SKIP_PROMO_RUNNING,
        "gate-parked wanted promotion must use SKIP_PROMO_RUNNING (not a queued slot)"
    );
    for step in 1..=(CS_RESCUE_SKIP_FRAMES + 2) {
        note_cs_unbuilt_skip_pso_at_with_budget(
            st_gate,
            0x7E57_B000 + step as u64,
            Duration::from_millis(20),
        );
    }
    assert!(
        !gate_cs.cs_rescue_waited.load(Ordering::Acquire),
        "gate-parked (!in_driver) build must never trigger rescue_wait_once"
    );
    complete(&gate_cs, 0);
    assert!(!gate_cs.wanted.load(Ordering::Acquire), "complete() must release gate-parked wanted");
    assert_eq!(gate_cs.skip_promoted.load(Ordering::Acquire), SKIP_PROMO_NONE);
    assert_eq!(gate_cs.skip_key_hash.load(Ordering::Acquire), 0);
    PENDING.remove(st_gate);

    // Part C: Once `in_driver == true`, at most ONE rescue wait fires per gameplay frame; a
    // second eligible PSO on the same frame returns immediately without spending `cs_rescue_waited`
    // and can still rescue on the next frame.
    let make_in_driver = |standin: usize| -> Arc<Build> {
        let b = Arc::new(Build::new_keyed_kind(
            Box::new(|| 0),
            true,
            None,
            None,
            PipelineKind::Compute,
        ));
        let _ = b.job.lock().unwrap().take(); // running == true
        b.in_driver.store(1, Ordering::Release);
        b.cs_skip_frames.store(CS_RESCUE_SKIP_FRAMES - 1, Ordering::Release);
        PENDING.insert(
            standin,
            Arc::new(Pending {
                build: b.clone(),
                driver: AtomicUsize::new(0),
                compute: true,
                key: standin as u64,
                manifest_recipe: AtomicU64::new(0),
                track_used: false,
                used: Default::default(),
                late: Default::default(),
                spared: Default::default(),
                on_use: Default::default(),
            }),
        );
        b
    };
    let (st_a, st_b) = (0x7E57_F303usize, 0x7E57_F304usize);
    let cs_a = make_in_driver(st_a);
    let cs_b = make_in_driver(st_b);
    let frame_1 = 0x7E57_F901u64;
    let frame_2 = 0x7E57_F902u64;

    // Frame 1: PSO A claims the single per-frame rescue wait.
    note_cs_unbuilt_skip_pso_at_with_budget(st_a, frame_1, Duration::from_millis(15));
    assert!(cs_a.cs_rescue_waited.load(Ordering::Acquire), "first in_driver PSO should rescue on frame 1");

    // Frame 1: PSO B MUST NOT stall or burn its one-shot rescue flag on the same frame.
    let t0 = Instant::now();
    note_cs_unbuilt_skip_pso_at_with_budget(st_b, frame_1, Duration::from_millis(200));
    assert!(
        t0.elapsed() < Duration::from_millis(100),
        "second in_driver PSO on same frame must be skipped by per-frame cap (waited {:?})",
        t0.elapsed()
    );
    assert!(
        !cs_b.cs_rescue_waited.load(Ordering::Acquire),
        "second PSO skipped by per-frame cap must keep its one-shot rescue available for a later frame"
    );

    // Frame 2: PSO B can now perform its bounded one-time rescue wait.
    note_cs_unbuilt_skip_pso_at_with_budget(st_b, frame_2, Duration::from_millis(15));
    assert!(cs_b.cs_rescue_waited.load(Ordering::Acquire), "second PSO should rescue on frame 2");

    complete(&cs_a, 0);
    complete(&cs_b, 0);
    PENDING.remove(st_a);
    PENDING.remove(st_b);
}

#[test]
fn late_used_compute_does_not_yield_to_urgent_and_enter_driver_guard_tracks_nesting() {
    let cs = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0),
        true,
        None,
        None,
        PipelineKind::Compute,
    ));
    cs.late.store(true, Ordering::Release);
    cs.used.store(true, Ordering::Release);
    let prev = BUILDING.with(|b| b.replace(Some(cs.clone())));
    let _restore = RestoreBuilding(prev);

    // Actively-used non-spared late compute keeps halved commit headroom (`build_is_late == true`)
    // while NOT yielding compile slots to unwanted graphics (`build_yields_to_urgent == false`).
    assert!(build_is_late());
    assert!(!build_yields_to_urgent());

    // RAII `enter_driver_compile()` supports nested/concurrent split pieces accurately.
    assert!(!cs.is_in_driver());
    {
        let _g1 = enter_driver_compile();
        assert!(cs.is_in_driver());
        {
            let _g2 = enter_driver_compile();
            assert!(cs.is_in_driver());
        }
        assert!(cs.is_in_driver(), "outer guard still active");
    }
    assert!(!cs.is_in_driver(), "cleared once all guards drop");

    // Once marked `spared`, a late compute build DOES yield to urgent builds.
    cs.spared.store(true, Ordering::Release);
    assert!(build_yields_to_urgent());
    cs.spared.store(false, Ordering::Release);

    // An unused speculative late compute build also yields.
    cs.used.store(false, Ordering::Release);
    assert!(build_yields_to_urgent());

    // A timed-out graphics build yields to urgent builds.
    let gfx = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0),
        true,
        None,
        None,
        PipelineKind::Graphics,
    ));
    gfx.late.store(true, Ordering::Release);
    gfx.used.store(true, Ordering::Release);
    BUILDING.with(|b| *b.borrow_mut() = Some(gfx));
    assert!(build_yields_to_urgent());

    // Off-pool `ucl-pso-whole` (`with_late_build`) yields even without a `BUILDING` entry.
    BUILDING.with(|b| *b.borrow_mut() = None);
    assert!(!build_yields_to_urgent());
    assert!(with_late_build(build_yields_to_urgent));
}

#[test]
fn gfx_wait_floor_and_zero_budget_fast_path_avoid_micro_waits() {
    use std::time::{Duration, Instant};

    // 1. Sub-millisecond micro-refills stay clamped to `Duration::ZERO` until they accumulate
    //    to `MIN_GFX_WAIT_MS` (1 ms), and `gfx_wait_spent_at` advances the refill clock to `end`.
    std::thread::spawn(|| {
        let budget = Duration::from_millis(100);
        let t0 = Instant::now();
        assert_eq!(gfx_wait_left(budget, t0), budget);
        let t_end = t0 + Duration::from_millis(100);
        gfx_wait_spent_at(Duration::from_millis(100), t_end);
        assert_eq!(
            gfx_wait_left(budget, t_end),
            Duration::ZERO,
            "time spent waiting must not refill the leaky bucket"
        );
        // 5 ms elapsed at 100 ms/s = 0.5 ms refill (< 1 ms floor -> ZERO, still accumulates).
        assert_eq!(
            gfx_wait_left(budget, t_end + Duration::from_millis(5)),
            Duration::ZERO,
            "sub-ms micro-refill must return Duration::ZERO"
        );
        // Another 6 ms elapsed (+0.6 ms -> 1.1 ms accumulated >= 1 ms floor).
        let ready = gfx_wait_left(budget, t_end + Duration::from_millis(11));
        assert!(
            ready >= Duration::from_millis(1) && ready <= Duration::from_millis(2),
            "accumulated refill above 1 ms floor must be returned: {ready:?}"
        );
    })
    .join()
    .unwrap();

    // 2. Zero-budget fast path in `resolve_within` marks `late` and schedules the build without
    //    blocking or churning `want()` / `leave()`.
    let standin = 0x7E57_F00Dusize;
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let go_rx = Arc::new(Mutex::new(go_rx));
    submit_lazy(
        standin,
        false,
        Box::new(move || {
            let _ = go_rx.lock().unwrap().recv_timeout(Duration::from_secs(10));
            0x7172
        }),
        0,
    );
    let p = entry(standin).unwrap();
    let t = Instant::now();
    assert_eq!(resolve_within(&p, standin, Duration::ZERO), standin);
    assert!(t.elapsed() < Duration::from_millis(50), "zero-budget fast path must not sleep");
    assert!(p.late.load(Ordering::Acquire) && p.build.late.load(Ordering::Acquire));
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0);
    assert!(!p.build.blocks());
    drop(go_tx);
    let deadline = Instant::now() + Duration::from_secs(20);
    while is_pending(standin) && Instant::now() < deadline {
        let _ = resolve(standin);
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = released(standin);
}

#[test]
fn unbounded_gfx_default_waits_past_old_budget_and_binds_real_pso_once() {
    use std::time::{Duration, Instant};

    // 1. Default unbounded graphics wait (with global UCL_PSO_WAIT_MS unset): a slow valid
    //    graphics build (~60 ms, well past the old 16 ms budget) waits cleanly in Gameplay, runs
    //    once, binds the real PSO without stand-in fallback, and balances all demand counters.
    assert_eq!(budget_for(false, None, effective_gfx_wait_budget(GfxWaitSetting::Unbounded, CompilePhase::Gameplay), None), None);
    assert_eq!(
        budget_for(false, Some(Duration::from_millis(25)), effective_gfx_wait_budget(GfxWaitSetting::Unbounded, CompilePhase::Gameplay), None),
        Some(Duration::from_millis(25)),
        "global UCL_PSO_WAIT_MS fallback still applies when UCL_GFX_PSO_WAIT_MS is unbounded"
    );

    let standin = 0x7E57_A201usize;
    let runs = Arc::new(AtomicUsize::new(0));
    let runs_c = runs.clone();
    submit_lazy(
        standin,
        false,
        Box::new(move || {
            runs_c.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(60));
            0xA201
        }),
        0x5EED_A201,
    );
    let p = entry(standin).unwrap();
    let (tx, rx) = mpsc::channel();
    let p_wait = p.clone();
    let waiter = std::thread::spawn(move || {
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        let _gfx = TestGfxWaitGuard::set(GfxWaitSetting::Unbounded);
        let bound = resolve_wait_pending_budgets(&p_wait, standin, None, gfx_wait_budget(), None);
        tx.send(bound).unwrap();
    });
    let bound = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("unbounded valid slow graphics wait timed out");
    waiter.join().unwrap();
    assert_eq!(bound, 0xA201, "must wait past 16 ms and bind real PSO");
    assert_eq!(runs.load(Ordering::Relaxed), 1, "graphics build must run once");
    assert!(!p.late.load(Ordering::Acquire), "unbounded wait must not mark pipeline late");
    assert_eq!(p.build.blocked.load(Ordering::Acquire), 0, "blocked counter must balance to 0");
    assert_eq!(p.build.demand.lock().unwrap().waiters, 0, "demand waiters must balance to 0");
    assert!(!p.build.wanted.load(Ordering::Acquire), "wanted must balance to false");
    let _ = released(standin);

    // 2. Retained pinned & indirect paths also wait past 16 ms under default Unbounded and bind
    //    the real generation once.
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut fake = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let fake_raw = &mut fake as *mut RebuildFakePso as usize;
    let standin2 = 0x7E57_A202usize;
    let runs2 = Arc::new(AtomicUsize::new(0));
    let runs2_c = runs2.clone();
    let build2 = Arc::new(Build::new_keyed_kind(
        Box::new(move || {
            runs2_c.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            fake_raw
        }),
        false,
        None,
        None,
        PipelineKind::Graphics,
    ));
    let p2 = Arc::new(Pending {
        build: build2.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0x5EED_A202,
        manifest_recipe: AtomicU64::new(0xBEEF_A202),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin2, p2.clone());
    let pr = begin_pipeline_resolution(standin2).expect("begin_pipeline_resolution");
    {
        let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
        let _gfx = TestGfxWaitGuard::set(GfxWaitSetting::Unbounded);
        let choice = pr.resolve_for_indirect_with_budgets(None, gfx_wait_budget(), None);
        assert!(
            matches!(choice, IndirectPipelineChoice::Exact { raw, .. } if raw == fake_raw),
            "indirect graphics resolution under default Unbounded must bind real generation"
        );
    }
    assert_eq!(runs2.load(Ordering::Relaxed), 1);
    assert_eq!(build2.blocked.load(Ordering::Acquire), 0);
    assert_eq!(build2.demand.lock().unwrap().waiters, 0);
    drop(pr);
    let rel_raw = released(standin2);
    release(rel_raw);
    assert_eq!(fake.refs.load(Ordering::Acquire), 0);

    // 3. Explicit finite opt-in (`Fixed(15 ms)`) stays bounded and returns stand-in promptly.
    let standin3 = 0x7E57_A203usize;
    let (go_tx, go_rx) = mpsc::channel::<()>();
    submit_lazy(
        standin3,
        false,
        Box::new(move || {
            let _ = go_rx.recv_timeout(Duration::from_secs(5));
            0xA203
        }),
        0x5EED_A203,
    );
    let p3 = entry(standin3).unwrap();
    let t = Instant::now();
    let bound3 = resolve_wait_pending_budgets(
        &p3,
        standin3,
        None,
        effective_gfx_wait_budget(GfxWaitSetting::Fixed(Duration::from_millis(15)), CompilePhase::Gameplay),
        None,
    );
    assert_eq!(bound3, standin3, "explicit finite opt-in must stay bounded");
    assert!(t.elapsed() < Duration::from_millis(400), "explicit finite opt-in waited {:?}", t.elapsed());
    assert_eq!(p3.build.blocked.load(Ordering::Acquire), 0);
    assert_eq!(p3.build.demand.lock().unwrap().waiters, 0);
    let _ = go_tx.send(());
    let deadline = Instant::now() + Duration::from_secs(5);
    while is_pending(standin3) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = released(standin3);
}

#[test]
fn unbounded_gfx_wait_wakes_on_failure_and_panic_and_balances_demand() {
    use std::time::Duration;

    for (case_idx, should_panic) in [(0usize, false), (1usize, true)] {
        let standin = 0x7E57_A210usize + case_idx;
        let runs = Arc::new(AtomicUsize::new(0));
        let runs_c = runs.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let (go_tx, go_rx) = mpsc::channel::<()>();
        submit_lazy(
            standin,
            false,
            Box::new(move || {
                runs_c.fetch_add(1, Ordering::Relaxed);
                let _ = started_tx.send(());
                let _ = go_rx.recv_timeout(Duration::from_secs(5));
                if should_panic {
                    panic!("simulated gfx build panic");
                }
                0
            }),
            0x5EED_A210 + case_idx as u64,
        );
        let p = entry(standin).unwrap();
        let (done_tx, done_rx) = mpsc::channel();
        let waiters: Vec<_> = (0..2)
            .map(|_| {
                let p = p.clone();
                let tx = done_tx.clone();
                std::thread::spawn(move || {
                    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
                    let _gfx = TestGfxWaitGuard::set(GfxWaitSetting::Unbounded);
                    let bound = resolve_wait_pending_budgets(&p, standin, None, gfx_wait_budget(), None);
                    tx.send(bound).unwrap();
                })
            })
            .collect();
        started_rx.recv_timeout(Duration::from_secs(5)).expect("worker started gfx build");
        let _ = go_tx.send(());
        for i in 0..2 {
            let bound = done_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("waiter {i} hung on gfx failure (panic={should_panic})"));
            assert_eq!(bound, standin, "failed/panicking build must return stand-in");
        }
        for w in waiters {
            w.join().unwrap();
        }
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(p.build.completed.load(Ordering::Acquire));
        assert!(p.build.failed_recorded.load(Ordering::Acquire), "failure must be recorded");
        assert_eq!(p.build.blocked.load(Ordering::Acquire), 0, "blocked must balance to 0");
        assert_eq!(p.build.demand.lock().unwrap().waiters, 0, "demand waiters must balance to 0");
        assert!(!p.build.wanted.load(Ordering::Acquire), "wanted must balance to false");
        let _ = released(standin);
    }
}

#[test]
fn evicted_restoration_failure_and_panic_wake_all_waiters_and_balance_demand() {
    use std::time::Duration;

    for (case_idx, should_panic) in [(0usize, false), (1usize, true)] {
        let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
        let mut fake = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
        let initial_raw = &mut fake as *mut RebuildFakePso as usize;
        let phase = Arc::new(AtomicUsize::new(0));
        let phase_c = phase.clone();
        let (started_tx, started_rx) = mpsc::channel();
        let started_tx = Arc::new(Mutex::new(Some(started_tx)));
        let (go_tx, go_rx) = mpsc::channel::<()>();
        let go_rx = Arc::new(Mutex::new(go_rx));
        let recipe = Recipe::new(move || {
            if phase_c.load(Ordering::Acquire) == 0 {
                return initial_raw;
            }
            if let Some(tx) = started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = go_rx.lock().unwrap().recv_timeout(Duration::from_secs(5));
            if should_panic {
                panic!("simulated evicted restoration panic");
            }
            0
        });
        let build = Arc::new(Build::new_keyed_kind(
            recipe.initial_job(),
            false,
            None,
            Some(recipe.clone()),
            PipelineKind::Graphics,
        ));
        let init_job = build.job.lock().unwrap().take().unwrap();
        complete(&build, init_job());
        build.evictable_graphics.store(true, Ordering::Release);
        let pending = Arc::new(Pending {
            build: build.clone(),
            driver: AtomicUsize::new(0),
            compute: false,
            key: 0x5EED_A220 + case_idx as u64,
            manifest_recipe: AtomicU64::new(0xBEEF_A220 + case_idx as u64),
            track_used: false,
            used: Default::default(),
            late: Default::default(),
            spared: Default::default(),
            on_use: Default::default(),
        });

        let coordinator = RestorationCoordinator::<4, 4>::new(220 + case_idx as u64).unwrap();
        let pin = recipe.pin_with_residency(initial_raw).0.unwrap();
        let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
        drop(pin);
        assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
        assert_eq!(fake.refs.load(Ordering::Acquire), 0);

        phase.store(1, Ordering::Release);
        let q = Arc::new(BuildQueue::new());
        let ticket = coordinator
            .request_exact_on(&evicted, RehydratePriority::Foreground, &q)
            .expect("restoration ticket");
        let q_worker = q.clone();
        let worker = std::thread::spawn(move || {
            assert!(q_worker.try_run_one_between(Priority::BoundSoon, Priority::Blocking));
        });

        let (done_tx, done_rx) = mpsc::channel();
        let waiters: Vec<_> = (0..2)
            .map(|_| {
                let ticket = ticket.clone();
                let pending = pending.clone();
                let tx = done_tx.clone();
                std::thread::spawn(move || {
                    let res = ticket.wait_and_take_pin_for(Some(&pending));
                    tx.send(res.err()).unwrap();
                })
            })
            .collect();
        started_rx.recv_timeout(Duration::from_secs(5)).expect("restoration worker started");
        let _ = go_tx.send(());
        for i in 0..2 {
            let err = done_rx
                .recv_timeout(Duration::from_secs(5))
                .unwrap_or_else(|_| panic!("restoration waiter {i} hung (panic={should_panic})"));
            assert_eq!(err, Some(RehydrateCompletion::BuildFailed));
        }
        for w in waiters {
            w.join().unwrap();
        }
        worker.join().unwrap();
        assert_eq!(ticket.waiter_count(), 0, "restoration attempt waiters must balance to 0");
        assert_eq!(build.blocked.load(Ordering::Acquire), 0);
        assert_eq!(build.demand.lock().unwrap().waiters, 0);
        assert!(!build.wanted.load(Ordering::Acquire));
        assert_eq!(coordinator.reconcile(4), 1);
    }
}

#[test]
fn paused_preload_last_owner_release_while_waiter_pinned_wakes_and_balances() {
    use std::time::Duration;

    struct ForceHeadroomOffGuard;
    impl Drop for ForceHeadroomOffGuard {
        fn drop(&mut self) {
            used_pipelines::set_force_preload_headroom_off(false);
        }
    }
    used_pipelines::set_force_preload_headroom_off(true);
    let _guard = ForceHeadroomOffGuard;

    // Case A: Paused preload, waiter pins `Arc<Pending>`, last owner calls `released(standin)`
    // before waiter enters unbounded `resolve_wait_pending` -> returns stand-in cleanly, no hang,
    // all demand counters balance to 0.
    let standin_a = 0x7E57_A231usize;
    let q_a = BuildQueue::new();
    let build_a = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0xA231),
        true,
        None,
        None,
        PipelineKind::Graphics,
    ));
    let pending_a = Arc::new(Pending {
        build: build_a.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0x5EED_A231,
        manifest_recipe: AtomicU64::new(0xBEEF_A231),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin_a, pending_a.clone());
    enqueue_on(&q_a, &build_a, Priority::Preload, true);
    PRELOAD_WORKER.set(true);
    assert!(q_a.try_run_one(), "case A preload must pause");
    PRELOAD_WORKER.set(false);
    assert!(build_a.paused_preload.load(Ordering::Acquire));
    assert!(!build_a.sent.load(Ordering::Acquire));

    // Waiter already pinned `pending_a`; last owner releases `standin_a`.
    assert_eq!(released(standin_a), 0);
    assert!(build_a.orphan.load(Ordering::Acquire));
    assert!(build_a.completed.load(Ordering::Acquire));

    let (tx_a, rx_a) = mpsc::channel();
    let p_a = pending_a.clone();
    let waiter_a = std::thread::spawn(move || {
        let bound = resolve_wait_pending(&p_a, standin_a, None);
        tx_a.send(bound).unwrap();
    });
    assert_eq!(
        rx_a.recv_timeout(Duration::from_secs(5)).expect("case A waiter hung"),
        standin_a
    );
    waiter_a.join().unwrap();
    assert_eq!(build_a.blocked.load(Ordering::Acquire), 0);
    assert_eq!(build_a.demand.lock().unwrap().waiters, 0);
    assert!(!build_a.wanted.load(Ordering::Acquire));

    // Case B: Paused preload re-scheduled by pinned waiter onto normal workers, worker starts
    // running, last owner calls `released(standin)` while waiter is actively blocked -> worker
    // finishes orphaned build, waiter wakes with stand-in, all demand counters balance to 0.
    let standin_b = 0x7E57_A232usize;
    let q_b = BuildQueue::new();
    let (started_tx, started_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel::<()>();
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut fake = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let fake_raw = &mut fake as *mut RebuildFakePso as usize;
    let build_b = Arc::new(Build::new_keyed_kind(
        Box::new(move || {
            let _ = started_tx.send(());
            let _ = go_rx.recv_timeout(Duration::from_secs(5));
            fake_raw
        }),
        true,
        None,
        None,
        PipelineKind::Graphics,
    ));
    let pending_b = Arc::new(Pending {
        build: build_b.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0x5EED_A232,
        manifest_recipe: AtomicU64::new(0xBEEF_A232),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    });
    PENDING.insert(standin_b, pending_b.clone());
    enqueue_on(&q_b, &build_b, Priority::Preload, true);
    PRELOAD_WORKER.set(true);
    assert!(q_b.try_run_one(), "case B preload must pause");
    PRELOAD_WORKER.set(false);
    assert!(build_b.paused_preload.load(Ordering::Acquire));

    let (tx_b, rx_b) = mpsc::channel();
    let p_b = pending_b.clone();
    let waiter_b = std::thread::spawn(move || {
        let bound = resolve_wait_pending(&p_b, standin_b, None);
        tx_b.send(bound).unwrap();
    });
    started_rx.recv_timeout(Duration::from_secs(5)).expect("paused preload did not resume for waiter");
    assert_eq!(released(standin_b), 0, "last owner release while worker running must mark orphan");
    assert!(build_b.orphan.load(Ordering::Acquire));
    let _ = go_tx.send(());
    assert_eq!(
        rx_b.recv_timeout(Duration::from_secs(5)).expect("case B waiter hung after orphan release"),
        standin_b,
        "orphaned build must return stand-in and release built native pipeline"
    );
    waiter_b.join().unwrap();
    assert_eq!(fake.refs.load(Ordering::Acquire), 0, "orphaned build must release native pipeline");
    assert_eq!(build_b.blocked.load(Ordering::Acquire), 0);
    assert_eq!(build_b.demand.lock().unwrap().waiters, 0);
    assert!(!build_b.wanted.load(Ordering::Acquire));
}

#[test]
fn slow_wait_telemetry_joins_key_recipe_and_aggregates_per_generation() {
    let mut tracker = SlowWaitTracker::default();
    let sub_threshold = SlowWaitSample {
        wait_id: 1,
        kind: "graphics",
        cause: "cold",
        stage: "queued",
        generation: 0,
        outcome: "built",
        record: 0,
        key: 0xABCD_0001,
        recipe: 0x1234_5678_9ABC_DEF0,
        phase: CompilePhase::Gameplay,
        at_submit: false,
        waited_ms: SLOW_WAIT_LOG_MS - 1,
    };
    assert!(tracker.record(sub_threshold).is_none());

    let cold_sample = SlowWaitSample { waited_ms: 250, ..sub_threshold };
    let b1 = tracker.record(cold_sample).expect("cold >= 100 ms recorded");
    assert_eq!(b1, SlowWaitBucket { count: 1, total_ms: 250, max_ms: 250 });

    let line = format_slow_wait_line(&cold_sample, b1);
    assert!(line.contains("wait_id=1 cause=cold stage=queued gen=0 outcome=built"), "{line}");
    assert!(line.contains("record=0000000000000000 key=00000000abcd0001 recipe=123456789abcdef0"), "{line}");

    // Same key/recipe restored in generation 1 is tracked independently from generation 0 cold build.
    let restore_sample = SlowWaitSample {
        wait_id: 2,
        cause: "restoration",
        stage: "running",
        generation: 1,
        outcome: "restored",
        waited_ms: 1400,
        ..cold_sample
    };
    let b2 = tracker.record(restore_sample).expect("restoration gen 1 recorded");
    assert_eq!(b2, SlowWaitBucket { count: 1, total_ms: 1400, max_ms: 1400 });
    let b3 = tracker
        .record(SlowWaitSample { wait_id: 3, waited_ms: 300, ..restore_sample })
        .expect("repeat wait on same gen aggregated");
    assert_eq!(b3, SlowWaitBucket { count: 2, total_ms: 1700, max_ms: 1400 });

    let summary_line = format_slow_wait_summary_line(&tracker.summary);
    assert_eq!(
        summary_line,
        "D3D12.X: slow pipeline waits (>=100 ms): total=3 (1950 ms, max=1400 ms) [cold=1(250 ms) restoration=2(1700 ms) backlog=0(0 ms) paused_preload=0(0 ms)]"
    );

    // Pre-sleep cause/stage snapshots reflect paused_preload vs cold vs driver accurately.
    let b = Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, PipelineKind::Graphics));
    let p = Pending {
        build: b.clone(),
        driver: AtomicUsize::new(0),
        compute: false,
        key: 0xABCD_0002,
        manifest_recipe: AtomicU64::new(0x1111_2222),
        track_used: false,
        used: Default::default(),
        late: Default::default(),
        spared: Default::default(),
        on_use: Default::default(),
    };
    assert_eq!(snapshot_wait_cause(&p), "cold");
    assert_eq!(snapshot_worker_stage(&b), "unsent");
    b.paused_preload.store(true, Ordering::Release);
    assert_eq!(snapshot_wait_cause(&p), "paused_preload");
    assert_eq!(snapshot_worker_stage(&b), "paused_preload");
    b.paused_preload.store(false, Ordering::Release);
    b.in_driver.store(1, Ordering::Release);
    assert_eq!(snapshot_worker_stage(&b), "driver");
}

#[test]
fn slow_wait_keys_by_recipe_first_and_tags_fallback_identities() {
    let mut tracker = SlowWaitTracker::default();
    let shared_key = 0xDEAD_BEEF_0001u64;

    // Two distinct graphics PSO recipes sharing the exact same shader `key` MUST stay in separate
    // slow-wait buckets (count=1 each, never merged into count=2).
    let gfx_recipe_a = SlowWaitSample {
        wait_id: 10,
        kind: "graphics",
        cause: "cold",
        stage: "driver",
        generation: 0,
        outcome: "built",
        record: 0,
        key: shared_key,
        recipe: 0x1001,
        phase: CompilePhase::Gameplay,
        at_submit: false,
        waited_ms: 150,
    };
    let gfx_recipe_b = SlowWaitSample {
        wait_id: 11,
        recipe: 0x2002,
        waited_ms: 220,
        ..gfx_recipe_a
    };
    assert_eq!(WaitTargetId::from_sample(&gfx_recipe_a), WaitTargetId::Recipe(0x1001));
    assert_eq!(WaitTargetId::from_sample(&gfx_recipe_b), WaitTargetId::Recipe(0x2002));
    assert_eq!(
        tracker.record(gfx_recipe_a),
        Some(SlowWaitBucket { count: 1, total_ms: 150, max_ms: 150 })
    );
    assert_eq!(
        tracker.record(gfx_recipe_b),
        Some(SlowWaitBucket { count: 1, total_ms: 220, max_ms: 220 })
    );

    // Tagged fallback when `recipe == 0`: falls back to `Key`, then `Record`, then `Unknown`,
    // and tagged enum variants never collide even if their numeric hashes match `0x1001`.
    let key_fallback = SlowWaitSample {
        wait_id: 12,
        recipe: 0,
        key: 0x1001,
        record: 0x9999,
        waited_ms: 130,
        ..gfx_recipe_a
    };
    assert_eq!(WaitTargetId::from_sample(&key_fallback), WaitTargetId::Key(0x1001));
    assert_eq!(
        tracker.record(key_fallback),
        Some(SlowWaitBucket { count: 1, total_ms: 130, max_ms: 130 })
    );

    let record_fallback = SlowWaitSample {
        wait_id: 13,
        recipe: 0,
        key: 0,
        record: 0x1001,
        waited_ms: 140,
        ..gfx_recipe_a
    };
    assert_eq!(WaitTargetId::from_sample(&record_fallback), WaitTargetId::Record(0x1001));
    assert_eq!(
        tracker.record(record_fallback),
        Some(SlowWaitBucket { count: 1, total_ms: 140, max_ms: 140 })
    );

    let unknown_fallback = SlowWaitSample {
        wait_id: 14,
        recipe: 0,
        key: 0,
        record: 0,
        waited_ms: 160,
        ..gfx_recipe_a
    };
    assert_eq!(WaitTargetId::from_sample(&unknown_fallback), WaitTargetId::Unknown);
    assert_eq!(
        tracker.record(unknown_fallback),
        Some(SlowWaitBucket { count: 1, total_ms: 160, max_ms: 160 })
    );

    // Different pipeline `kind` ("compute" vs "graphics") with identical `Key(0x1001)` stays separate.
    let compute_same_key = SlowWaitSample {
        wait_id: 15,
        kind: "compute",
        waited_ms: 180,
        ..key_fallback
    };
    assert_eq!(
        tracker.record(compute_same_key),
        Some(SlowWaitBucket { count: 1, total_ms: 180, max_ms: 180 })
    );
    assert_eq!(tracker.summary.total.count, 6);
}

#[test]
fn all_duration_wait_causes_use_consistent_phase_filter() {
    let mut summary = AllDurationWaitSummary::new();
    summary.record(CompilePhase::Gameplay, "cold", 5_000);
    summary.record(CompilePhase::Gameplay, "restoration", 150_000);
    summary.record(CompilePhase::Gameplay, "backlog_spared", 25_000);
    summary.record(CompilePhase::Gameplay, "paused_preload", 80_000);
    summary.record(CompilePhase::BulkCompile, "cold", 400_000);
    summary.record(CompilePhase::Idle, "restoration", 120_000);

    // Consistent `[gameplay]` filter includes all durations (including < 100 ms) from Gameplay only.
    assert_eq!(summary.gameplay.total, WaitCauseBucket { count: 4, total_us: 260_000, max_us: 150_000 });
    assert_eq!(summary.gameplay.cold, WaitCauseBucket { count: 1, total_us: 5_000, max_us: 5_000 });
    assert_eq!(summary.gameplay.restoration, WaitCauseBucket { count: 1, total_us: 150_000, max_us: 150_000 });
    assert_eq!(summary.gameplay.backlog, WaitCauseBucket { count: 1, total_us: 25_000, max_us: 25_000 });
    assert_eq!(summary.gameplay.paused_preload, WaitCauseBucket { count: 1, total_us: 80_000, max_us: 80_000 });
    assert_eq!(
        summary.gameplay.cold.count
            + summary.gameplay.restoration.count
            + summary.gameplay.backlog.count
            + summary.gameplay.paused_preload.count,
        summary.gameplay.total.count
    );

    // Consistent `[all]` filter includes all durations across every phase.
    assert_eq!(summary.all.total, WaitCauseBucket { count: 6, total_us: 780_000, max_us: 400_000 });
    assert_eq!(summary.all.cold, WaitCauseBucket { count: 2, total_us: 405_000, max_us: 400_000 });
    assert_eq!(summary.all.restoration, WaitCauseBucket { count: 2, total_us: 270_000, max_us: 150_000 });

    let line = format_all_wait_causes_line(&summary);
    assert_eq!(
        line,
        "D3D12.X: pipeline waits by cause (all durations): [gameplay] total=4 (260 ms, max=150 ms) [cold=1(5 ms) restoration=1(150 ms) backlog=1(25 ms) paused_preload=1(80 ms)]; [all] total=6 (780 ms, max=400 ms) [cold=2(405 ms) restoration=2(270 ms) backlog=1(25 ms) paused_preload=1(80 ms)]"
    );

    // SlowWaitTracker's `gameplay_summary` matches the same Gameplay start-phase filter for >= 100 ms waits.
    let mut slow = SlowWaitTracker::default();
    let base = SlowWaitSample {
        wait_id: 20,
        kind: "graphics",
        cause: "cold",
        stage: "driver",
        generation: 0,
        outcome: "built",
        record: 0,
        key: 0xAA,
        recipe: 0xBB,
        phase: CompilePhase::BulkCompile,
        at_submit: false,
        waited_ms: 400,
    };
    let _ = slow.record(base);
    let _ = slow.record(SlowWaitSample { wait_id: 21, cause: "restoration", phase: CompilePhase::Gameplay, waited_ms: 150, ..base });
    assert_eq!(slow.summary.total.count, 2);
    assert_eq!(slow.summary.total.total_ms, 550);
    assert_eq!(slow.gameplay_summary.total.count, 1);
    assert_eq!(slow.gameplay_summary.total.total_ms, 150);
    assert_eq!(slow.gameplay_summary.restoration.count, 1);
    assert_eq!(slow.gameplay_summary.cold.count, 0);
}

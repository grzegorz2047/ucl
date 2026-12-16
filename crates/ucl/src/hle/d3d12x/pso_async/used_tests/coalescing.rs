use super::*;

#[test]
fn a_panicking_pipeline_job_completes_failed_and_wakes_its_waiter() {
    let build = Arc::new(Build::new(Box::new(|| panic!("simulated pipeline panic")), false));
    let waiting = build.clone();
    let (tx, rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let (done, _) = waiting
            .cv
            .wait_timeout_while(waiting.done.lock().unwrap(), std::time::Duration::from_secs(5), |done| !*done)
            .unwrap();
        tx.send((*done, waiting.real.load(Ordering::Acquire))).unwrap();
    });

    let job = build.job.lock().unwrap().take().unwrap();
    run_build(&build, job);
    assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok((true, 0)));
    waiter.join().unwrap();
    assert!(BUILDING.with(|building| building.borrow().is_none()), "panicking build left worker-local demand installed");

    let next = Arc::new(Build::new(Box::new(|| 0x5151), false));
    let job = next.job.lock().unwrap().take().unwrap();
    run_build(&next, job);
    assert_eq!(next.real.load(Ordering::Acquire), 0x5151, "the worker path did not survive a prior panic");

    let refused = Arc::new(Build::new(Box::new(|| 0x6161), false));
    fail_unrunnable_build(&refused);
    assert!(*refused.done.lock().unwrap(), "worker-start/submission failure did not complete the build");
    assert!(refused.job.lock().unwrap().is_none());
    assert_eq!(refused.real.load(Ordering::Acquire), 0);

    assert_eq!(
        build_pieces(vec![Box::new(|| 0x11), Box::new(|| panic!("simulated piece panic")), Box::new(|| 0x33)], 0),
        [0x11, 0, 0x33],
        "one failed split piece stranded or discarded its sibling results"
    );
}

#[test]
fn pending_registry_routes_exact_lifetimes_across_independent_shards() {
    let registry = Arc::new(PendingRegistry::new());
    let keys: Vec<_> = (0..256).map(|i| 0x7E00_0000usize + i * 0x10).collect();
    let used: std::collections::HashSet<_> = keys.iter().map(|&key| pending_shard_index(key)).collect();
    assert!(used.len() >= PENDING_SHARDS / 2, "sequential aligned handles reached only {} shards", used.len());

    std::thread::scope(|scope| {
        for chunk in keys.chunks(32) {
            let registry = registry.clone();
            scope.spawn(move || {
                for &key in chunk {
                    assert_eq!(registry.insert(key, key ^ 0x55AA), None);
                    assert_eq!(registry.get(key), Some(key ^ 0x55AA));
                    assert_eq!(registry.remove(key), Some(key ^ 0x55AA));
                    assert_eq!(registry.get(key), None);
                }
            });
        }
    });

    let reused = 0x7E57_F000usize;
    assert_eq!(registry.insert(reused, 1), None);
    assert_eq!(registry.insert(reused, 2), Some(1), "replacement did not return the exact old address entry");
    assert_eq!(registry.remove(reused), Some(2));
    assert_eq!(registry.remove(reused), None);
}

#[test]
fn a_busy_pending_shard_does_not_hold_an_unrelated_lookup() {
    let registry = Arc::new(PendingRegistry::new());
    let first = 0x7E10_0000usize;
    let second = (first + 0x10..).step_by(0x10).find(|&key| pending_shard_index(key) != pending_shard_index(first)).unwrap();
    registry.insert(second, 7usize);

    let held = registry.shards[pending_shard_index(first)].lock().unwrap();
    let (tx, rx) = mpsc::channel();
    let other = registry.clone();
    let thread = std::thread::spawn(move || tx.send(other.get(second)).unwrap());
    assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(2)), Ok(Some(7)));
    drop(held);
    thread.join().unwrap();
}

#[test]
fn queued_count_state_is_once_only_and_completion_wins_races() {
    let state = AtomicU8::new(QUEUE_IDLE);
    assert!(!mark_queue_idle(&state));
    assert!(mark_queued(&state));
    assert!(!mark_queued(&state));
    // Pausing returns ACTIVE -> IDLE cleanly so resumption can re-activate without leaking.
    assert!(mark_queue_idle(&state));
    assert!(!mark_queue_idle(&state));
    assert!(mark_queued(&state));
    assert!(mark_queue_done(&state));
    assert!(!mark_queue_done(&state));
    assert!(!mark_queue_idle(&state));
    assert!(!mark_queued(&state));

    let completed_first = AtomicU8::new(QUEUE_IDLE);
    assert!(!mark_queue_done(&completed_first));
    assert!(!mark_queue_idle(&completed_first));
    assert!(!mark_queued(&completed_first));

    let counter = AtomicUsize::new(0);
    let build = Build::new(Box::new(|| 0), false);
    build.note_queued_in(&counter);
    assert_eq!(build.queue_state.load(Ordering::Relaxed), QUEUE_IDLE, "auxiliary builds are not reported as title pipelines");
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    build.tracked.store(true, Ordering::Release);
    build.note_queued_in(&counter);
    assert_eq!(build.queue_state.load(Ordering::Relaxed), QUEUE_ACTIVE);
    assert_eq!(counter.load(Ordering::Relaxed), 1);
    assert!(build.note_paused_queued_in(&counter));
    assert_eq!(build.queue_state.load(Ordering::Relaxed), QUEUE_IDLE);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert!(!build.note_paused_queued_in(&counter));
    build.note_queued_in(&counter);
    assert_eq!(build.queue_state.load(Ordering::Relaxed), QUEUE_ACTIVE);
    assert_eq!(counter.load(Ordering::Relaxed), 1);
    build.finish_queued_in(&counter);
    assert_eq!(build.queue_state.load(Ordering::Relaxed), QUEUE_DONE);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert!(!build.note_paused_queued_in(&counter));
    build.note_queued_in(&counter);
    assert_eq!(counter.load(Ordering::Relaxed), 0);
}

#[test]
fn demanded_auxiliary_build_runs_on_a_worker() {
    let caller = std::thread::current().id();
    assert_eq!(build_foreground(Box::new(move || {
        assert_ne!(std::thread::current().id(), caller);
        0x7E57_C0DE
    })), 0x7E57_C0DE);
}

#[test]
fn coalescing_counter_math_tracks_lifetime_current_and_peak() {
    let counters = CoalescingCounters::new();
    counters.unique();
    counters.hit();
    counters.unique();
    counters.finished(1);
    assert_eq!(
        counters.snapshot(),
        ComputeCoalescingStats {
            keyed_submissions: 3,
            coalescing_hits: 1,
            unique_keyed_builds: 2,
            current_in_flight: 1,
            peak_in_flight: 2,
        }
    );
    counters.finished(1);
    assert_eq!(counters.snapshot().current_in_flight, 0);
    assert_eq!(counters.snapshot().peak_in_flight, 2);
}

#[test]
fn retention_age_counts_unique_reals_from_completion_or_last_use() {
    let stats = retention_stats_from(1_000, [
        (1, 0x101, 200, 300),
        (1, 0x101, 200, 300), // another stand-in sharing build 1
        (2, 0x202, 100, 995),
        (3, 0, 0, 0),        // failed or incomplete
        (4, 0x404, 0, 0),
    ]);
    assert_eq!(stats, RetentionStats {
        retained_reals: 3,
        unused_60_frames: 2,
        unused_600_frames: 2,
        oldest_unused_frames: 1_000,
    });
}

fn compute_key(tag: u8) -> super::super::super::real::compute_build_key::ComputeBuildKey {
    super::super::super::real::compute_build_key::ComputeBuildKey::capture(
        1,
        &windows::Win32::Graphics::Direct3D12::D3D12_COMPUTE_PIPELINE_STATE_DESC::default(),
        [tag].into(),
        false,
    )
}

fn compute_key_in_another_shard(key: &ComputeBuildKey) -> ComputeBuildKey {
    (0..=u8::MAX)
        .map(compute_key)
        .find(|candidate| in_flight_shard_index(candidate) != in_flight_shard_index(key))
        .expect("test keys did not cover another in-flight shard")
}

#[test]
fn unrelated_in_flight_shard_does_not_block() {
    let registry = Arc::new(InFlightRegistry::new());
    let first = compute_key(0);
    let second = compute_key_in_another_shard(&first);
    let held = registry.shard(&first).lock().unwrap();
    let (tx, rx) = mpsc::channel();
    let other_registry = registry.clone();
    let thread = std::thread::spawn(move || {
        let _other = other_registry.shard(&second).lock().unwrap();
        tx.send(()).unwrap();
    });

    rx.recv_timeout(std::time::Duration::from_secs(1)).expect("unrelated key waited for the held shard");
    drop(held);
    thread.join().unwrap();
}

#[test]
fn old_in_flight_completion_cannot_remove_replacement() {
    let registry = InFlightRegistry::new();
    let key = Arc::new(compute_key(0x8A));
    let old = Arc::new(Build::new_keyed(Box::new(|| 0), false, Some(key.clone()), None));
    let replacement = Arc::new(Build::new_keyed(Box::new(|| 0), false, Some(key.clone()), None));
    let old_weak = Arc::downgrade(&old);
    let replacement_weak = Arc::downgrade(&replacement);
    let displaced = {
        let mut shard = registry.shard(&key).lock().unwrap();
        let builds = shard.get_or_insert_with(HashMap::new);
        builds.insert(key.clone(), old_weak.clone());
        builds.insert(key.clone(), replacement_weak.clone())
    };
    drop(displaced);

    assert!(!registry.remove_exact(&key, &old_weak, || {}));
    assert!(registry.shard(&key).lock().unwrap().as_ref().unwrap().get(&key).and_then(Weak::upgrade)
        .is_some_and(|registered| Arc::ptr_eq(&registered, &replacement)));
    assert!(registry.remove_exact(&key, &replacement_weak, || {}));
    assert!(!registry.remove_exact(&key, &replacement_weak, || {}), "one registry entry is finished only once");
}

#[test]
fn terminal_retirement_precedes_other_shard_unique_count() {
    let registry = Arc::new(InFlightRegistry::new());
    let counters = Arc::new(CoalescingCounters::new());
    let key = Arc::new(compute_key(0x8B));
    let other_key = Arc::new(compute_key_in_another_shard(&key));
    let old_weak = {
        let old = Arc::new(Build::new_keyed(Box::new(|| 0), false, Some(key.clone()), None));
        Arc::downgrade(&old)
    };
    registry.shard(&key).lock().unwrap().get_or_insert_with(HashMap::new)
        .insert(key.clone(), old_weak.clone());
    counters.unique();

    let replacement = Arc::new(Build::new_keyed(Box::new(|| 0), false, Some(other_key.clone()), None));
    let replacement_weak = Arc::downgrade(&replacement);
    assert!(registry.remove_exact(&key, &old_weak, || {
        counters.finished(1);
        assert_eq!(counters.snapshot().current_in_flight, 0);
        let (replacement_registry, replacement_counters) = (registry.clone(), counters.clone());
        let replacement_thread = std::thread::spawn(move || {
            let displaced = {
                let mut shard = replacement_registry.shard(&other_key).lock().unwrap();
                let displaced = shard.get_or_insert_with(HashMap::new).insert(other_key, replacement_weak);
                replacement_counters.unique();
                displaced
            };
            drop(displaced);
        });
        replacement_thread.join().expect("other-shard replacement was blocked by terminal retirement");
        assert_eq!(counters.snapshot().current_in_flight, 1);
    }));
    assert_eq!(counters.snapshot(), ComputeCoalescingStats {
        keyed_submissions: 2,
        coalescing_hits: 0,
        unique_keyed_builds: 2,
        current_in_flight: 1,
        peak_in_flight: 1,
    });
    drop(replacement);
}

fn submit_compute(standin: usize, tag: u8, job: Job) {
    submit_lazy_keyed(standin, true, job, 0, Some(compute_key(tag)));
}

#[test]
fn coalesced_compute_owners_retain_the_winning_recipe() {
    let standins = [0x7E57_C091usize, 0x7E57_C092];
    let winner = Recipe::new(|| 0xC091);
    let duplicate = Recipe::new(|| panic!("duplicate recipe ran"));
    submit_recipe_keyed(standins[0], true, winner, false, 0, Some(compute_key(0x91)));
    submit_recipe_keyed(standins[1], true, duplicate, false, 0, Some(compute_key(0x91)));

    let (a, b) = (entry(standins[0]).unwrap(), entry(standins[1]).unwrap());
    assert!(Arc::ptr_eq(&a.build, &b.build));
    assert_eq!(a.build.recipe.as_ref().unwrap().run(), 0xC091);
    assert_eq!(released(standins[0]), 0);
    assert_eq!(released(standins[1]), 0);
}

#[test]
fn concurrent_equal_compute_submissions_run_one_job() {
    let standins = [0x7E57_C101usize, 0x7E57_C102];
    let gate = Arc::new(std::sync::Barrier::new(3));
    let runs = Arc::new(AtomicUsize::new(0));
    let threads: Vec<_> = standins.iter().map(|&standin| {
        let (gate, runs) = (gate.clone(), runs.clone());
        std::thread::spawn(move || {
            gate.wait();
            submit_compute(standin, 0xC1, Box::new(move || {
                runs.fetch_add(1, Ordering::Relaxed);
                0xC101
            }));
        })
    }).collect();
    gate.wait();
    for thread in threads { thread.join().unwrap() }

    let (a, b) = (entry(standins[0]).unwrap(), entry(standins[1]).unwrap());
    assert!(Arc::ptr_eq(&a.build, &b.build));
    assert_eq!(resolve_wait_for(standins[0], None), 0xC101);
    assert_eq!(resolve_wait_for(standins[1], None), 0xC101);
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    assert_eq!(released(standins[0]), 0, "the shared COM owner stays with the other stand-in");
    assert_eq!(released(standins[1]), 0xC101, "the last stand-in releases the one owned reference");
}

#[test]
fn bound_state_follows_the_choice_from_a_shared_build() {
    let _phase = TestPhaseGuard::set(CompilePhase::Gameplay);
    let _skip = TestImageSkipGuard::set(ImageSkipSetting::DefaultPhaseAware);
    let standins = [0x7E57_C111usize, 0x7E57_C112];
    let drivers = [0x7E57_D111usize, 0x7E57_D112];
    let (started_tx, started_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel::<()>();
    submit_compute(standins[0], 0xE6, Box::new(move || {
        started_tx.send(()).unwrap();
        finish_rx.recv().unwrap();
        0xC111
    }));
    submit_compute(standins[1], 0xE6, Box::new(|| panic!("duplicate shared build ran")));
    for (&standin, &driver) in standins.iter().zip(&drivers) {
        shared(standin, driver);
        image_only(standin);
    }

    let before = standins.map(|standin| resolve_wait_bound_for(standin, None));
    assert_eq!(before, [(drivers[0], true), (drivers[1], true)]);
    started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker did not start the build");
    finish_tx.send(()).unwrap();
    let start = std::time::Instant::now();
    while is_pending(standins[0]) && start.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!is_pending(standins[0]), "shared build did not finish");
    for ((&standin, &driver), &(bound, _)) in standins.iter().zip(&drivers).zip(&before) {
        let pending = entry(standin).unwrap();
        assert!(pending.bound_unbuilt(standin, bound), "the earlier driver stand-in stays unbuilt");
        assert_eq!(resolve_wait_bound_for(standin, None), (0xC111, false));
        assert_ne!(driver, 0xC111);
    }
    assert_eq!(released(standins[0]), 0);
    assert_eq!(released(standins[1]), 0xC111);
}

#[test]
fn a_failed_builds_permanent_stand_in_is_not_unbuilt() {
    let standin = 0x7E57_C121usize;
    let driver = 0x7E57_D121usize;
    submit_lazy(standin, true, Box::new(|| 0), 0);
    shared(standin, driver);
    assert_eq!(resolve_wait_bound_for(standin, None), (driver, false));
    assert_eq!(resolve_wait_bound_for(0x7E57_C122, None), (0x7E57_C122, false));
    assert_eq!(released(standin), 0);
}

#[test]
fn no_budget_wait_runs_a_shared_build_on_a_wanted_worker() {
    let standins = [0x7E57_C701usize, 0x7E57_C702];
    let (started_tx, started_rx) = mpsc::channel();
    let (finish_tx, finish_rx) = mpsc::channel::<()>();
    submit_compute(standins[0], 0xC7, Box::new(move || {
        started_tx.send((std::thread::current().name().map(str::to_owned), build_is_wanted(), wanted_here()())).unwrap();
        let _ = finish_rx.recv();
        0xC701
    }));
    submit_compute(standins[1], 0xC7, Box::new(|| panic!("duplicate shared build ran")));
    let (a, b) = (entry(standins[0]).unwrap(), entry(standins[1]).unwrap());
    assert!(Arc::ptr_eq(&a.build, &b.build), "equal compute requests share one Build");

    let (result_tx, result_rx) = mpsc::channel();
    let waiters: Vec<_> = standins.iter().map(|&standin| {
        let result_tx = result_tx.clone();
        std::thread::spawn(move || result_tx.send((standin, resolve_wait_for(standin, None))).unwrap())
    }).collect();
    drop(result_tx);
    let (thread, wanted, wanted_probe) = started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker did not start the build");
    assert!(thread.as_deref().is_some_and(|name| name.starts_with("ucl-pso-")), "build ran on caller {thread:?}");
    assert!(wanted && wanted_probe, "the worker did not observe foreground demand");
    assert!(matches!(result_rx.try_recv(), Err(mpsc::TryRecvError::Empty)), "a caller returned before the build finished");

    finish_tx.send(()).unwrap();
    let mut results: Vec<_> = result_rx.iter().collect();
    results.sort_unstable();
    for waiter in waiters { waiter.join().unwrap(); }
    assert_eq!(results, [(standins[0], 0xC701), (standins[1], 0xC701)]);
    assert_eq!(released(standins[0]), 0);
    assert_eq!(released(standins[1]), 0xC701);
}

#[test]
fn unequal_compute_keys_keep_separate_builds() {
    let standins = [0x7E57_C201usize, 0x7E57_C202];
    submit_compute(standins[0], 0xC2, Box::new(|| 0));
    submit_compute(standins[1], 0xC3, Box::new(|| 0));
    assert!(!Arc::ptr_eq(&entry(standins[0]).unwrap().build, &entry(standins[1]).unwrap().build));
    assert_eq!((released(standins[0]), released(standins[1])), (0, 0));
}

#[test]
fn failed_coalesced_build_wakes_every_waiter() {
    let standins = [0x7E57_C301usize, 0x7E57_C302];
    let runs = Arc::new(AtomicUsize::new(0));
    for &standin in &standins {
        let runs = runs.clone();
        submit_compute(standin, 0xC4, Box::new(move || {
            runs.fetch_add(1, Ordering::Relaxed);
            0
        }));
    }
    let threads: Vec<_> = standins.iter().map(|&standin| {
        std::thread::spawn(move || resolve_wait_for(standin, None))
    }).collect();
    for (thread, standin) in threads.into_iter().zip(standins) {
        assert_eq!(thread.join().unwrap(), standin);
    }
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    assert_eq!((released(standins[0]), released(standins[1])), (0, 0));
}

#[test]
fn coalesced_preload_is_promoted_once_for_both_pending_owners() {
    let standins = [0x7E57_C401usize, 0x7E57_C402];
    submit_compute(standins[0], 0xC5, Box::new(|| 0xC401));
    submit_compute(standins[1], 0xC5, Box::new(|| panic!("duplicate job ran")));
    let build = entry(standins[0]).unwrap().build.clone();
    assert!(Arc::ptr_eq(&build, &entry(standins[1]).unwrap().build));
    let q = BuildQueue::new();
    enqueue_on(&q, &build, Priority::Preload, true);
    entry(standins[1]).unwrap().build.promote(Priority::Foreground);
    assert!(!q.try_run_one_between(Priority::Speculative, Priority::Preload));
    assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert_eq!(build.real.load(Ordering::Acquire), 0xC401);
    assert_eq!(released(standins[0]), 0);
    assert_eq!(released(standins[1]), 0xC401);
}

#[test]
fn submit_demand_is_shared_by_coalesced_stand_ins() {
    let standins = [0x7E57_C411usize, 0x7E57_C412];
    let (wanted_tx, wanted_rx) = mpsc::channel();
    let (go_tx, go_rx) = mpsc::channel();
    submit_compute(standins[0], 0xD7, Box::new(move || {
        wanted_tx.send(build_is_wanted()).unwrap();
        go_rx.recv().unwrap();
        0xC411
    }));
    submit_compute(standins[1], 0xD7, Box::new(|| panic!("duplicate job ran")));
    let build = entry(standins[0]).unwrap().build.clone();
    assert!(Arc::ptr_eq(&build, &entry(standins[1]).unwrap().build));

    need_by_submit(standins[1]);
    assert!(build.wanted.load(Ordering::Acquire));
    assert!(build.by_submit.load(Ordering::Acquire), "coalesced owners did not share submit demand");
    assert!(wanted_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("a worker builds it"));
    go_tx.send(()).unwrap();
    assert_eq!(resolve_wait_for(standins[0], None), 0xC411);
    assert_eq!(resolve_wait_for(standins[1], None), 0xC411);
    assert_eq!(released(standins[0]), 0);
    assert_eq!(released(standins[1]), 0xC411);
}

#[test]
fn releasing_one_waiter_does_not_orphan_shared_build() {
    let standins = [0x7E57_C501usize, 0x7E57_C502];
    let runs = Arc::new(AtomicUsize::new(0));
    let count = runs.clone();
    submit_compute(standins[0], 0xC6, Box::new(move || {
        count.fetch_add(1, Ordering::Relaxed);
        0xC501
    }));
    submit_compute(standins[1], 0xC6, Box::new(|| panic!("duplicate job ran")));
    let build = entry(standins[1]).unwrap().build.clone();
    assert_eq!(released(standins[0]), 0);
    assert!(!build.orphan.load(Ordering::Acquire));
    assert!(build.job.lock().unwrap().is_some());
    assert_eq!(resolve_wait_for(standins[1], None), 0xC501);
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    assert_eq!(released(standins[1]), 0xC501);
}

#[test]
fn build_completion_reaches_all_owners() {
    let build = Arc::new(Build::new(Box::new(|| 0), false));
    let waiter_build = build.clone();
    assert!(Arc::ptr_eq(&build, &waiter_build));
    let waiter = std::thread::spawn(move || {
        let mut done = waiter_build.done.lock().unwrap();
        while !*done {
            done = waiter_build.cv.wait(done).unwrap();
        }
        waiter_build.real.load(Ordering::Acquire)
    });

    complete(&build, 0xB017_D001);
    assert_eq!(waiter.join().unwrap(), 0xB017_D001);
    assert_eq!(build.real.swap(0, Ordering::AcqRel), 0xB017_D001);
}

#[test]
fn wanted_preload_moves_to_foreground_and_builds_once() {
    let q = BuildQueue::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let count = runs.clone();
    let build = Arc::new(Build::new(Box::new(move || {
        count.fetch_add(1, Ordering::Relaxed);
        0xB017_D002
    }), true));
    enqueue_on(&q, &build, Priority::Preload, true);

    build.want();
    assert!(!q.try_run_one_between(Priority::Speculative, Priority::Foreground));
    assert!(q.try_run_one_between(Priority::Blocking, Priority::Blocking));
    assert!(!q.try_run_one());
    assert_eq!(runs.load(Ordering::Relaxed), 1);
    assert_eq!(build.real.swap(0, Ordering::AcqRel), 0xB017_D002);
}

use super::*;

fn pressure_config() -> PressureAdmissionConfig {
    PressureAdmissionConfig {
        enabled: true,
        low_basis_points: 7_000,
        high_basis_points: 9_000,
        max_sample_age_turns: 1,
        max_evictions_per_turn: 3,
        rehydrate_backoff_turns: 2,
        max_rehydrate_backoff_turns: 8,
    }
}

fn assert_shadow_blocks_restoration(
    selected: &SelectedEvictionCandidate,
    coordinator: &Arc<RestorationCoordinator<2, 8>>,
    action: impl FnOnce(Arc<RestorationCoordinator<2, 8>>, EvictedBuildToken) + Send + 'static,
) {
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let mut worker = None;
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    assert_eq!(preflight_exact_eviction_on(selected, 1, limits, coordinator, || {
        let token = selected.candidate.build.eviction_token().unwrap();
        let coordinator = coordinator.clone();
        worker = Some(std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            action(coordinator, token);
            done_tx.send(()).unwrap();
        }));
        started_rx.recv().unwrap();
        assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err());
    }), EvictionPreflight::Prepared);
    done_rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    worker.unwrap().join().unwrap();
}

#[test]
fn pressure_admission_rejects_ambiguous_serial_horizons() {
    let mut config = pressure_config();
    config.max_sample_age_turns = PRESSURE_MAX_TURN_HORIZON;
    config.rehydrate_backoff_turns = PRESSURE_MAX_TURN_HORIZON;
    config.max_rehydrate_backoff_turns = PRESSURE_MAX_TURN_HORIZON;
    assert!(PressureAdmission::new(config).is_some(), "the exact serial horizon was rejected");

    let ambiguous = PRESSURE_MAX_TURN_HORIZON + 1;
    let mut sample_age = pressure_config();
    sample_age.max_sample_age_turns = ambiguous;
    assert!(PressureAdmission::new(sample_age).is_none());
    let mut initial_backoff = pressure_config();
    initial_backoff.rehydrate_backoff_turns = ambiguous;
    initial_backoff.max_rehydrate_backoff_turns = ambiguous;
    assert!(PressureAdmission::new(initial_backoff).is_none());
    let mut maximum_backoff = pressure_config();
    maximum_backoff.max_rehydrate_backoff_turns = ambiguous;
    assert!(PressureAdmission::new(maximum_backoff).is_none());
}

#[test]
fn pressure_admission_maximum_cooldown_does_not_appear_expired() {
    let mut config = pressure_config();
    config.max_sample_age_turns = PRESSURE_MAX_TURN_HORIZON;
    config.rehydrate_backoff_turns = PRESSURE_MAX_TURN_HORIZON;
    config.max_rehydrate_backoff_turns = PRESSURE_MAX_TURN_HORIZON;
    let mut state = PressureAdmission::new(config).unwrap();
    assert_eq!(state.decide(0, Some(pressure_sample(0, 95))).max_evictions, 3);
    assert!(state.decide(1, Some(pressure_sample(1, 60))).allow_rehydrate);
    state.note_rehydrate_result(1, false);
    assert!(!state.decide(2, Some(pressure_sample(2, 60))).allow_rehydrate,
        "a maximum unambiguous cooldown appeared immediately expired");
    assert!(!state.decide(PRESSURE_MAX_TURN_HORIZON,
        Some(pressure_sample(PRESSURE_MAX_TURN_HORIZON, 60))).allow_rehydrate);
    let retry = PRESSURE_MAX_TURN_HORIZON + 1;
    assert!(state.decide(retry, Some(pressure_sample(retry, 60))).allow_rehydrate);
}

#[test]
fn pressure_admission_hysteresis_bounds_each_eviction_turn() {
    let mut state = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(state.decide(1, Some(pressure_sample(1, 85))), PressureDecision::default());
    assert_eq!(state.decide(2, Some(pressure_sample(2, 90))).max_evictions, 3);
    assert_eq!(state.decide(3, Some(pressure_sample(3, 85))).max_evictions, 3,
        "falling below the high watermark churned the policy");
    assert!(state.decide(4, Some(pressure_sample(4, 70))).allow_rehydrate);
    assert!(state.decide(5, Some(pressure_sample(5, 85))).allow_rehydrate,
        "rising above the low watermark churned the policy");
    assert_eq!(state.decide(6, Some(pressure_sample(6, 90))).max_evictions, 3);
}

#[test]
fn pressure_admission_charges_only_successful_evictions_within_a_turn() {
    let mut state = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(state.decide(10, Some(pressure_sample(9, 95))).max_evictions, 3);
    state.note_evictions(10, 0);
    assert_eq!(state.evictions_succeeded, 0, "a failed attempt spent the success allowance");
    state.note_evictions(10, 1);
    assert_eq!(state.decide(10, Some(pressure_sample(10, 95))).max_evictions, 2);
    state.note_evictions(10, 2);
    assert_eq!(state.evictions_succeeded, 3,
        "successful evictions did not exhaust the same-turn allowance");
    state.note_evictions(9, 3);
    assert_eq!(state.evictions_succeeded, 3,
        "an out-of-turn result changed the current allowance");
    assert_eq!(state.decide(11, Some(pressure_sample(11, 95))).max_evictions, 3,
        "a new policy turn did not replenish its bounded allowance");
}

#[test]
fn pressure_attempt_telemetry_accounts_shadow_and_eviction_outcomes_separately() {
    let mut shadow = PressureObservation::default();
    shadow.note_preflight(EvictionPreflight::Prepared);
    shadow.note_preflight(EvictionPreflight::Busy);
    assert_eq!((shadow.attempted, shadow.prepared, shadow.evicted), (2, 1, 0));
    assert!(shadow.attempts_accounted());

    let detached = PressureObservation { attempted: 2, evicted: 1, recent: 1, ..Default::default() };
    assert!(detached.attempts_accounted());
    assert!(!PressureObservation { attempted: 2, evicted: 1, ..Default::default() }.attempts_accounted());
}

#[test]
fn pressure_admission_rejects_missing_invalid_and_stale_samples() {
    let mut state = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(state.decide(1, Some(pressure_sample(1, 95))).max_evictions, 3);
    assert_eq!(state.decide(2, None), PressureDecision::default());
    assert_eq!(state.decide(2, Some(pressure_sample(1, 95))), PressureDecision::default());
    assert_eq!(state.decide(4, Some(pressure_sample(2, 50))), PressureDecision::default());
    let invalid = PressureSample {
        observed_turn: 4,
        segment: super::super::super::memory_report::Segment { usage: 95, budget: 0 },
    };
    assert_eq!(state.decide(4, Some(invalid)), PressureDecision::default());
    assert_eq!(state.decide(5, Some(pressure_sample(5, 85))).max_evictions, 3,
        "an unusable sample changed pressure state");

    let mut disabled = PressureAdmission::new(PressureAdmissionConfig::default()).unwrap();
    assert_eq!(disabled.decide(1, Some(pressure_sample(1, 100))), PressureDecision::default());
}

#[test]
fn pressure_admission_freshness_is_conservative_across_turn_wrap() {
    let mut state = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(state.decide(u64::MAX, Some(pressure_sample(0, 95))), PressureDecision::default(),
        "a post-wrap sample was accepted before its turn");
    assert_eq!(state.decide(u64::MAX, Some(pressure_sample(u64::MAX, 95))).max_evictions, 3);
    assert_eq!(state.decide(0, Some(pressure_sample(0, 95))).max_evictions, 3,
        "turn wrap did not advance the sample and eviction budget");
    assert_eq!(state.decide(0, Some(pressure_sample(u64::MAX, 95))), PressureDecision::default(),
        "a pre-wrap sample was accepted twice");
    assert_eq!(state.decide(2, Some(pressure_sample(0, 95))), PressureDecision::default(),
        "a wrapped sample older than the configured age was accepted");

    let mut recovery = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(recovery.decide(u64::MAX - 2, Some(pressure_sample(u64::MAX - 2, 95))).max_evictions, 3);
    assert!(recovery.decide(u64::MAX - 1, Some(pressure_sample(u64::MAX - 1, 60))).allow_rehydrate);
    recovery.note_rehydrate_result(u64::MAX - 1, false);
    assert!(!recovery.decide(u64::MAX, Some(pressure_sample(u64::MAX, 60))).allow_rehydrate);
    assert!(recovery.decide(0, Some(pressure_sample(0, 60))).allow_rehydrate,
        "rehydration backoff did not expire across turn wrap");
}

#[test]
fn pressure_admission_backs_off_failures_and_resets_after_recovery() {
    let mut state = PressureAdmission::new(pressure_config()).unwrap();
    assert_eq!(state.decide(1, Some(pressure_sample(1, 95))).max_evictions, 3);
    assert!(state.decide(2, Some(pressure_sample(2, 60))).allow_rehydrate);
    state.note_rehydrate_result(2, false);
    assert!(!state.decide(3, Some(pressure_sample(3, 60))).allow_rehydrate);
    assert!(state.decide(4, Some(pressure_sample(4, 60))).allow_rehydrate);
    state.note_rehydrate_result(4, false);
    assert!(!state.decide(7, Some(pressure_sample(7, 60))).allow_rehydrate);
    assert!(state.decide(8, Some(pressure_sample(8, 60))).allow_rehydrate);
    state.note_rehydrate_result(8, true);
    assert!(state.decide(9, Some(pressure_sample(9, 60))).allow_rehydrate);
    state.note_rehydrate_result(9, false);
    assert!(!state.decide(10, Some(pressure_sample(10, 60))).allow_rehydrate,
        "a successful recovery did not reset the failure backoff");
    assert!(state.decide(11, Some(pressure_sample(11, 60))).allow_rehydrate);
    state.note_rehydration_complete();
    assert_eq!(state.decide(12, Some(pressure_sample(12, 60))), PressureDecision::default());
}

#[test]
fn pressure_observer_bounds_inspection_and_requeues_every_resident() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = Arc::new(Build::new_keyed_kind(
            recipe.initial_job(), false, None, Some(recipe.clone()), PipelineKind::Compute,
        ));
        let job = build.job.lock().unwrap().take().unwrap();
        complete(&build, job());
        builds.push(build);
        recipes.push(recipe);
    }
    let queue = CandidateQueue::<Build, 4>::new();
    for (build, last_use) in builds.iter().zip([99, 10, 20]) {
        build.completed_frame.store(0, Ordering::Relaxed);
        note_eviction_candidate_on(build, last_use, &queue);
    }

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 1,
        max_evictions_per_turn: 1,
        ..PressureAdmissionConfig::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 3, max_select: 2, min_unused_frames: 10, min_resident_frames: 0,
    };
    let mut observer = PressureObserver::new(config, limits).unwrap();
    let coordinator = RestorationCoordinator::<4, 4>::new(1).unwrap();
    let positions = || (
        queue.enqueue.load(Ordering::Relaxed), queue.dequeue.load(Ordering::Relaxed),
    );

    let before = positions();
    let mut disabled = PressureObserver::new(PressureAdmissionConfig::default(), limits).unwrap();
    assert_eq!(disabled.observe_on(&queue, 7, 100, Some(pressure_sample(7, 100))), PressureObservation::default());
    assert_eq!(positions(), before, "a disabled observer touched the candidate journal");
    assert_eq!(observer.observe_on(&queue, 8, 100, None), PressureObservation::default());
    assert_eq!(positions(), before, "a missing sample touched the candidate journal");
    let stale = PressureSample {
        observed_turn: 7,
        segment: super::super::super::memory_report::Segment { usage: 95, budget: 100 },
    };
    assert_eq!(observer.observe_on(&queue, 9, 100, Some(stale)), PressureObservation::default());
    assert_eq!(positions(), before, "a stale sample touched the candidate journal");

    let high = PressureSample {
        observed_turn: 9,
        segment: super::super::super::memory_report::Segment { usage: 95, budget: 100 },
    };
    let observed = observer.observe_exact_on(&queue, 10, 100, Some(high), &coordinator);
    assert_eq!(positions(), (before.0 + 3, before.1 + 3), "an observed candidate was not requeued exactly once");
    assert_eq!(observed, PressureObservation {
        mode: PressureMode::Evicting,
        scanned: 3,
        eligible: 2,
        deferred: 1,
        discarded: 0,
        requeue_saturated: 0,
        attempted: 2,
        prepared: 2,
        ..Default::default()
    });
    assert!(observed.attempts_accounted());
    assert_eq!((observer.scans_issued, observer.attempts_issued, observer.admission.evictions_succeeded),
        (3, 2, 0), "scan, attempt, and success accounting were not independent");
    assert!(builds.iter().all(|build| build.real.load(Ordering::Acquire) != 0));
    assert!(builds.iter().all(|build| build.candidate_queued.load(Ordering::Acquire)));
    assert!(builds.iter().all(|build| build.eviction_token().is_none()));
    assert!(coordinator.evicted.records(4).is_empty());

    let same_turn = PressureSample {
        observed_turn: 10,
        segment: super::super::super::memory_report::Segment { usage: 95, budget: 100 },
    };
    assert_eq!(observer.observe_on(&queue, 10, 100, Some(same_turn)), PressureObservation {
        mode: PressureMode::Evicting, ..Default::default()
    }, "a second sample replenished the same-turn scan or attempt allowance");

    // Deterministically model producers consuming every freed slot between drain and requeue.
    // The observer must retain exact candidates instead of clearing their queued identity.
    let fillers: Vec<_> = (0..3).map(|_| Arc::new(Build::new(Box::new(|| 0), false))).collect();
    let next = PressureSample {
        observed_turn: 11,
        segment: super::super::super::memory_report::Segment { usage: 95, budget: 100 },
    };
    let saturated = observer.observe_on_after_drain(&queue, 11, 100, Some(next), || {
        for filler in &fillers {
            assert!(queue.push(Arc::downgrade(filler)).is_ok());
        }
    });
    assert_eq!(saturated, PressureObservation {
        mode: PressureMode::Evicting,
        scanned: 3,
        eligible: 2,
        deferred: 1,
        discarded: 0,
        requeue_saturated: 2,
        ..Default::default()
    });
    assert_eq!(observer.held.len(), 2);
    assert!(observer.held.iter().all(|candidate| candidate.build.upgrade()
        .is_some_and(|build| build.candidate_queued.load(Ordering::Acquire))));
    let blocked = observer.observe_on(&queue, 12, 100, None);
    assert_eq!(blocked.requeue_saturated, 2);
    assert_eq!(blocked.scanned, 0, "a saturated conservation backlog allowed another drain");
    let crossing = observer.held[0].build.upgrade().unwrap();
    let crossing_recipe = crossing.recipe.as_ref().unwrap().clone();
    assert!(matches!(crossing_recipe.begin_rebuild(), RebuildTurn::Leader));
    let before_crossing_bind = positions();
    note_eviction_candidate_on(&crossing, 100, &queue);
    assert_eq!(positions(), before_crossing_bind, "a crossing bind duplicated the held identity");

    let mut seen = HashSet::new();
    for _ in 0..2 {
        let build = queue.pop().unwrap().upgrade().unwrap();
        if builds.iter().any(|expected| Arc::ptr_eq(expected, &build)) {
            assert!(seen.insert(Arc::as_ptr(&build) as usize));
        }
    }
    let recovered = observer.observe_on(&queue, 13, 100, None);
    assert_eq!(recovered.requeue_saturated, 0);
    assert!(observer.held.is_empty());
    crossing_recipe.finish_rebuild(RebuildResult::Failed);
    drop(crossing);
    drop(crossing_recipe);
    for _ in 0..4 {
        let build = queue.pop().unwrap().upgrade().unwrap();
        if builds.iter().any(|expected| Arc::ptr_eq(expected, &build)) {
            assert!(seen.insert(Arc::as_ptr(&build) as usize), "observation duplicated a journal record");
        }
    }
    assert_eq!(seen.len(), 3);
    assert!(queue.pop().is_none());
    for build in &builds {
        build.candidate_queued.store(false, Ordering::Release);
    }

    let finals: Vec<_> = builds.iter().map(|build| build.real.swap(0, Ordering::AcqRel)).collect();
    drop(builds);
    drop(recipes);
    for raw in finals {
        release(raw);
    }
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn exact_eviction_preflight_aborts_without_mutating_the_resident_pipeline() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    build.completed_frame.store(1, Ordering::Relaxed);
    build.last_use_frame.store(2, Ordering::Relaxed);
    let selected = selected_candidate(&build);
    let coordinator = RestorationCoordinator::<1, 1>::new(1).unwrap();
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 10, min_resident_frames: 10,
    };

    assert_eq!(preflight_exact_eviction_on(&selected, 100, limits, &coordinator, || {}),
        EvictionPreflight::Prepared);
    assert_eq!(build.real.load(Ordering::Acquire), raw);
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(1).is_empty());
    assert_eq!(recipe.pin_with_residency(raw).1, Residency::Resident);
    assert_eq!(native.refs.load(Ordering::Relaxed), 2);

    let panic_coordinator = RestorationCoordinator::<1, 1>::new(2).unwrap();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = preflight_exact_eviction_on(&selected, 100, limits, &panic_coordinator, || panic!("hook"));
    })).is_err());
    assert!(build.eviction_token().is_none());
    assert!(panic_coordinator.evicted.records(1).is_empty());
    assert_eq!(recipe.pin_with_residency(raw).1, Residency::Resident);

    let pin = recipe.pin_with_residency(raw).0.unwrap();
    let existing = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    assert_eq!(preflight_exact_eviction_on(&selected, 100, limits, &coordinator, || {}),
        EvictionPreflight::Busy);
    assert!(build.eviction_token().is_some_and(|token| token.exact(&existing)));
    assert!(build.clear_eviction_token(&existing));
    assert!(coordinator.evicted.finish(&existing, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&existing));
    drop(pin);

    build.last_use_frame.store(100, Ordering::Relaxed);
    assert_eq!(preflight_exact_eviction_on(&selected, 100, limits, &coordinator, || {}),
        EvictionPreflight::Recent);
    build.last_use_frame.store(2, Ordering::Relaxed);
    assert_eq!(preflight_exact_eviction_on(&selected, 100, limits, &coordinator, || {
        assert!(matches!(recipe.begin_rebuild(), RebuildTurn::Leader));
    }),
        EvictionPreflight::Busy);
    recipe.finish_rebuild(RebuildResult::Failed);
    assert_eq!(preflight_exact_eviction_on(&selected, 100, limits, &coordinator, || {
        build.owners.store(0, Ordering::Release);
    }),
        EvictionPreflight::Released);

    release(build.real.swap(0, Ordering::AcqRel));
    drop(selected); drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn every_restoration_admission_path_waits_for_shadow_cleanup() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    let selected = selected_candidate(&build);
    let coordinator = Arc::new(RestorationCoordinator::<2, 8>::new(1).unwrap());

    assert_shadow_blocks_restoration(&selected, &coordinator,
        |coordinator, token| { let _ = coordinator.refuse_rehydrate(&token); });
    let _ = coordinator.reconcile(8);
    assert_shadow_blocks_restoration(&selected, &coordinator,
        |coordinator, token| { let _ = coordinator.queue_rehydrate(
            &token, RehydratePriority::Background, true); });
    let _ = coordinator.reconcile(8);
    assert_shadow_blocks_restoration(&selected, &coordinator,
        |coordinator, token| { let q = BuildQueue::new(); q.shutdown();
            let _ = coordinator.request_exact_on(&token, RehydratePriority::Foreground, &q); });
    let _ = coordinator.reconcile(8);
    assert_shadow_blocks_restoration(&selected, &coordinator,
        |coordinator, _| { let _ = coordinator.retries(1); });

    release(build.real.swap(0, Ordering::AcqRel));
    drop(selected); drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn exact_eviction_preflight_rejects_generation_change_after_install() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut second = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let second_raw = &mut second as *mut RebuildFakePso as usize;
    let source = Arc::new(AtomicUsize::new(first_raw));
    let recipe = Recipe::new({ let source = source.clone(); move || source.load(Ordering::Acquire) });
    let build = completed_recipe_build(&recipe);
    let selected = selected_candidate(&build);
    build.candidate_queued.store(true, Ordering::Release);
    let coordinator = RestorationCoordinator::<1, 1>::new(1).unwrap();
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };

    let candidate = match detach_exact_eviction_on(selected, 1, limits, &coordinator, || {
        source.store(second_raw, Ordering::Release);
        build.completed_frame.store(1, Ordering::Relaxed);
        assert!(matches!(rebuild_once(&build), Some(RebuildResult::Published { generation: 2 })));
    }, || {}) {
        ExactDetachAttempt::Aborted(EvictionPreflight::Changed, candidate) => candidate,
        _ => panic!("generation crossing did not abort exact detachment"),
    };
    assert_eq!(build.real.load(Ordering::Acquire), second_raw);
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(1).is_empty());
    assert_eq!((first.refs.load(Ordering::Relaxed), second.refs.load(Ordering::Relaxed)), (0, 2));
    let queue = CandidateQueue::<Build, 2>::new();
    assert!(candidate.try_requeue_on(&queue).is_ok());
    assert!(queue.pop().unwrap().upgrade().is_some());
    assert!(queue.pop().is_none(), "aborted candidate was requeued more than once");
    build.candidate_queued.store(false, Ordering::Release);

    release(build.real.swap(0, Ordering::AcqRel));
    drop(build); drop(recipe);
    assert_eq!((first.refs.load(Ordering::Relaxed), second.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn detached_exact_eviction_unwind_retires_owners_outside_every_lock() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_reenter_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    let coordinator = RestorationCoordinator::<1, 1>::new(1).unwrap();
    let probe = EvictionReleaseProbe {
        done: &build.done,
        rebuild: &recipe.0.rebuild,
        generation: &recipe.0.generation,
        admission: &coordinator.admission,
        timestamp_access: &build.eviction_timestamp_access,
        observer: std::ptr::null(),
        pressure_stats: std::ptr::null(),
    };
    EVICTION_RELEASE_PROBE.with(|address| address.set(&probe as *const _ as usize));
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ExactDetachAttempt::Detached(_detached) = detach_exact_eviction_on(
            selected_candidate(&build), 1, limits, &coordinator, || {}, || {},
        ) else { panic!("exact detachment aborted") };
        panic!("drop detached owners during unwind");
    }));
    EVICTION_RELEASE_PROBE.with(|address| address.set(0));
    assert!(panicked.is_err());
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
    let token = build.eviction_token().unwrap();
    assert!(build.clear_eviction_token(&token));
    assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&token));
}

#[test]
fn pressure_lifecycle_distinguishes_detach_retirement_and_final_generation_release() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_reenter_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    let retained = recipe.pin_with_residency(raw).0.unwrap();
    let coordinator = RestorationCoordinator::<1, 1>::new(1).unwrap();
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    let ExactDetachAttempt::Detached(detached) = detach_exact_eviction_on(
        selected_candidate(&build), 1, limits, &coordinator, || {}, || {},
    ) else { panic!("exact detachment aborted") };
    let stats = Arc::new(PipelinePressureCounters::default());
    let probe = EvictionReleaseProbe {
        done: &build.done,
        rebuild: &recipe.0.rebuild,
        generation: &recipe.0.generation,
        admission: &coordinator.admission,
        timestamp_access: &build.eviction_timestamp_access,
        observer: std::ptr::null(),
        pressure_stats: Arc::as_ptr(&stats),
    };
    EVICTION_RELEASE_PROBE.with(|address| address.set(&probe as *const _ as usize));
    detached.retire_pressure(stats.clone());
    assert_eq!(stats.snapshot(), PipelinePressureStats {
        publications_detached: 1,
        policy_owner_retirements: 1,
        ..Default::default()
    });
    let line = pressure_observation_line(PressureObservation {
        policy: PressurePolicyMode::Active,
        mode: PressureMode::Evicting,
        evicted: 1,
        attempted: 1,
        ..Default::default()
    }, stats.snapshot());
    assert!(line.ends_with(
        "cumulative: 1 detached, 1 policy owners retired, 0 generation owners released, 0 restoration attempts (0 succeeded, 0 failed)"
    ), "pressure line did not snapshot lifecycle counters after owner retirement: {line}");
    assert_eq!(native.refs.load(Ordering::Relaxed), 1,
        "policy retirement released a generation still retained by recorded work");
    drop(retained);
    assert_eq!(stats.generation_owners_released.load(Ordering::Relaxed), 1);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
    EVICTION_RELEASE_PROBE.with(|address| address.set(0));

    let token = build.eviction_token().unwrap();
    assert!(build.clear_eviction_token(&token));
    assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&token));
}

#[test]
fn exact_eviction_preflight_reports_full_ledger_and_timestamp_crossing() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    let selected = selected_candidate(&build);
    let coordinator = RestorationCoordinator::<1, 1>::new(1).unwrap();
    let occupied_build = ledger_build();
    let occupied = coordinator.reserve_eviction(&occupied_build, ledger_native(9)).unwrap().arm_detach().unwrap();
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    assert_eq!(preflight_exact_eviction_on(&selected, 10, limits, &coordinator, || {}),
        EvictionPreflight::LedgerFull);
    assert!(coordinator.evicted.finish(&occupied, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&occupied));

    let candidate = match detach_exact_eviction_on(selected, 10, limits, &coordinator, || {
        build.last_use_frame.store(1, Ordering::Relaxed);
    }, || {}) {
        ExactDetachAttempt::Aborted(EvictionPreflight::Recent, candidate) => candidate,
        _ => panic!("timestamp crossing did not abort exact detachment"),
    };
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(1).is_empty());
    drop(candidate);

    release(build.real.swap(0, Ordering::AcqRel));
    drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn saturated_pressure_backlog_does_not_retain_a_released_native_pipeline() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed_kind(
        recipe.initial_job(), false, None, Some(recipe.clone()), PipelineKind::Compute,
    ));
    let job = build.job.lock().unwrap().take().unwrap();
    complete(&build, job());
    let queue = CandidateQueue::<Build, 2>::new();
    note_eviction_candidate_on(&build, 0, &queue);
    let fillers = [Arc::new(Build::new(Box::new(|| 0), false)),
        Arc::new(Build::new(Box::new(|| 0), false))];
    let config = PressureAdmissionConfig {
        enabled: true, max_evictions_per_turn: 1, ..PressureAdmissionConfig::default()
    };
    let mut observer = PressureObserver::new(config, EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();
    let saturated = observer.observe_on_after_drain(&queue, 1, 1, Some(pressure_sample(1, 100)), || {
        for filler in &fillers {
            assert!(queue.push(Arc::downgrade(filler)).is_ok());
        }
    });
    assert_eq!(saturated.requeue_saturated, 1);
    assert_eq!(observer.held.len(), 1);

    build.owners.store(0, Ordering::Release);
    release(build.real.swap(0, Ordering::AcqRel));
    drop(build);
    drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0, "weak backlog retained the native generation");
    assert!(observer.held[0].build.upgrade().is_none());
    let expired = observer.observe_on(&queue, 2, 1, None);
    assert_eq!((expired.requeue_saturated, expired.discarded), (0, 1));
    assert!(observer.held.is_empty(), "an expired weak identity remained backlogged");
}

#[test]
fn pressure_observer_reports_every_popped_invalid_record() {
    let queue = CandidateQueue::<Build, 4>::new();
    let dead = Arc::new(Build::new(Box::new(|| 0), false));
    assert!(queue.push(Arc::downgrade(&dead)).is_ok());
    drop(dead);
    let nonresident = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Compute,
    ));
    nonresident.candidate_queued.store(true, Ordering::Release);
    assert!(queue.push(Arc::downgrade(&nonresident)).is_ok());
    let config = PressureAdmissionConfig {
        enabled: true, max_evictions_per_turn: 2, ..PressureAdmissionConfig::default()
    };
    let mut observer = PressureObserver::new(config, EvictionSelectionLimits {
        max_scan: 2, max_select: 2, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();
    assert_eq!(observer.observe_on(&queue, 1, 1, Some(pressure_sample(1, 100))), PressureObservation {
        mode: PressureMode::Evicting,
        scanned: 2,
        eligible: 0,
        deferred: 1,
        discarded: 1,
        requeue_saturated: 0,
        ..Default::default()
    });
    assert!(queue.pop().unwrap().upgrade().is_some());
}

#[test]
fn pressure_observer_discards_an_injected_ineligible_record_once() {
    let queue = CandidateQueue::<Build, 2>::new();
    let injected = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::ConsoleListCompute,
    ));
    injected.candidate_queued.store(true, Ordering::Release);
    assert!(queue.push(Arc::downgrade(&injected)).is_ok());
    let config = PressureAdmissionConfig {
        enabled: true, max_evictions_per_turn: 1, ..PressureAdmissionConfig::default()
    };
    let mut observer = PressureObserver::new(config, EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();

    assert_eq!(observer.observe_on(&queue, 1, 1, Some(pressure_sample(1, 100))), PressureObservation {
        mode: PressureMode::Evicting,
        scanned: 1,
        discarded: 1,
        ..Default::default()
    });
    assert!(!injected.candidate_queued.load(Ordering::Acquire));
    assert!(queue.pop().is_none());
    assert!(observer.held.is_empty());
    assert_eq!(observer.observe_on(&queue, 2, 1, Some(pressure_sample(2, 100))).scanned, 0,
        "the observer requeued an ineligible identity");
}

#[test]
fn rejected_pressure_turns_do_not_replenish_observer_work() {
    let queue = CandidateQueue::<Build, 2>::new();
    let nonresident = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Compute,
    ));
    nonresident.candidate_queued.store(true, Ordering::Release);
    assert!(queue.push(Arc::downgrade(&nonresident)).is_ok());
    let config = PressureAdmissionConfig {
        enabled: true, max_sample_age_turns: 2, max_evictions_per_turn: 1,
        ..PressureAdmissionConfig::default()
    };
    let mut observer = PressureObserver::new(config, EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();

    assert_eq!(observer.observe_on(&queue, 10, 1, Some(pressure_sample(8, 100))).scanned, 1);
    let positions = (queue.enqueue.load(Ordering::Relaxed), queue.dequeue.load(Ordering::Relaxed));
    assert_eq!(observer.observe_on(&queue, 9, 1, Some(pressure_sample(9, 100))).scanned, 0,
        "a backward policy turn with a forward sample replenished scan work");
    assert_eq!(observer.observe_on(&queue, 11, 1, None).scanned, 0,
        "a missing sample replenished scan work");
    assert_eq!(observer.observe_on(&queue, 10, 1, Some(pressure_sample(10, 100))).scanned, 0,
        "a later valid sample replenished an already-consumed policy turn");
    assert_eq!((queue.enqueue.load(Ordering::Relaxed), queue.dequeue.load(Ordering::Relaxed)), positions);
    assert_eq!((observer.work_budget_turn, observer.scans_issued), (Some(10), 1));

    assert!(queue.pop().unwrap().upgrade().is_some());
    nonresident.candidate_queued.store(false, Ordering::Release);
}

#[test]
fn pressure_observer_work_replenishes_once_across_turn_wrap() {
    let queue = CandidateQueue::<Build, 2>::new();
    let nonresident = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Compute,
    ));
    nonresident.candidate_queued.store(true, Ordering::Release);
    assert!(queue.push(Arc::downgrade(&nonresident)).is_ok());
    let config = PressureAdmissionConfig {
        enabled: true, max_evictions_per_turn: 1, ..PressureAdmissionConfig::default()
    };
    let mut observer = PressureObserver::new(config, EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();

    assert_eq!(observer.observe_on(&queue, u64::MAX, 1,
        Some(pressure_sample(u64::MAX, 100))).scanned, 1);
    assert_eq!(observer.observe_on(&queue, 0, 1, Some(pressure_sample(0, 100))).scanned, 1,
        "the serial turn wrap did not replenish work");
    let positions = (queue.enqueue.load(Ordering::Relaxed), queue.dequeue.load(Ordering::Relaxed));
    assert_eq!(observer.observe_on(&queue, 0, 1, Some(pressure_sample(0, 100))).scanned, 0,
        "the wrapped turn replenished work more than once");
    assert_eq!((queue.enqueue.load(Ordering::Relaxed), queue.dequeue.load(Ordering::Relaxed)), positions);
    assert_eq!((observer.work_budget_turn, observer.scans_issued), (Some(0), 1));

    assert!(queue.pop().unwrap().upgrade().is_some());
    nonresident.candidate_queued.store(false, Ordering::Release);
}

#[test]
fn host_ram_pressure_triggers_batch_eviction_wall_clock_age_and_pin_guard() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for (idx, value) in native.iter_mut().enumerate() {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let kind = if idx == 3 { PipelineKind::Graphics } else { PipelineKind::Compute };
        let build = completed_recipe_build_as(&recipe, kind);
        if idx == 3 {
            build.evictable_graphics.store(true, Ordering::Release);
        }
        build.completed_frame.store(1, Ordering::Relaxed);
        build.completed_secs.store(10, Ordering::Relaxed);
        build.last_use_frame.store(2, Ordering::Relaxed);
        build.last_use_secs.store(10, Ordering::Relaxed);
        note_eviction_candidate_identity_on(&build, &queue);
        builds.push(build);
        recipes.push(recipe);
    }

    // Pin build[0] as if referenced by a recorded/in-flight command list.
    let in_flight_pin = recipes[0]
        .pin_with_residency(builds[0].real.load(Ordering::Acquire))
        .0
        .unwrap();

    // Mark build[1] recently used (within 8-frame floor even though 100 s elapsed).
    builds[1].last_use_frame.store(16, Ordering::Relaxed);

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 4,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: 8,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 0,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 << 20,
        avail_phys_exit_bytes: 3072 << 20,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();

    // Local VRAM is low (50%), but host avail_phys (1024 MB) is below 2048 MB -> Evicting!
    // Only 20 frames elapsed (<< 600), but 100 s elapsed (>= 60 s idle, >= 30 s resident, >= 8 frame floor).
    let low_vram = Some(pressure_sample(1, 50));
    let low_phys = Some(HostRamSample {
        avail_phys: 1024 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });
    let (obs, detached) = observer.evict_exact_batch_on(
        &queue, 1, 20, 110, low_vram, low_phys, &coordinator,
    );
    assert_eq!(obs.mode, PressureMode::Evicting);
    // build[0] skipped as Busy (in-flight pin), build[1] deferred (recent frame floor),
    // build[2] (Compute) and build[3] (translated Graphics) both evicted in one batch!
    assert_eq!(obs.evicted, 2, "expected compute + translated graphics batch eviction: {obs:?}");
    assert_eq!(obs.busy, 1, "expected in-flight pinned PSO to abort as Busy: {obs:?}");
    assert_eq!(detached.len(), 2);
    assert_ne!(builds[0].real.load(Ordering::Acquire), 0, "pinned PSO must not be evicted");
    assert_ne!(builds[1].real.load(Ordering::Acquire), 0, "recently used PSO must not be evicted");
    assert_eq!(builds[2].real.load(Ordering::Acquire), 0, "idle compute PSO must be evicted");
    assert_eq!(builds[3].real.load(Ordering::Acquire), 0, "idle translated graphics PSO must be evicted");
    assert_eq!(builds[2].evicted_at_secs.load(Ordering::Relaxed), 110);
    assert_eq!(builds[3].evicted_at_secs.load(Ordering::Relaxed), 110);

    // Adaptive backoff on quick rehydrate misses doubles idle thresholds up to cap.
    assert!(!observer.note_quick_rehydrate_misses(1));
    assert!(observer.note_quick_rehydrate_misses(2));
    assert_eq!(observer.clock.min_unused_secs, 120);
    assert_eq!(observer.limits.min_unused_frames, 1200);
    assert!(observer.note_quick_rehydrate_misses(4));
    assert_eq!(observer.clock.min_unused_secs, 240);
    assert_eq!(observer.limits.min_unused_frames, 2400);
    assert!(observer.note_quick_rehydrate_misses(6));
    assert_eq!(observer.clock.min_unused_secs, 300);

    // Host RAM recovery with hysteresis: 2500 MB stays Evicting, 3500 MB enters Rehydrating.
    let mid_phys = Some(HostRamSample {
        avail_phys: 2500 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });
    assert_eq!(
        observer.admission.decide_with_host_ram(2, Some(pressure_sample(2, 50)), mid_phys).max_evictions,
        4,
        "hysteresis should hold Evicting between enter and exit thresholds"
    );
    let ok_phys = Some(HostRamSample {
        avail_phys: 3500 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });
    assert!(
        observer.admission.decide_with_host_ram(3, Some(pressure_sample(3, 50)), ok_phys).allow_rehydrate,
        "recovering above host-RAM exit threshold should transition to Rehydrating"
    );

    // Clean up all fake COM owners and tokens.
    for owner in detached {
        owner.retire();
    }
    drop(in_flight_pin);
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn stalled_frame_wall_clock_aging_does_not_evict_recently_used_psos() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        note_eviction_candidate_identity_on(&build, &queue);
        builds.push(build);
        recipes.push(recipe);
    }

    // build[0]: used and completed on stalled frame 100 (0 presents elapsed).
    builds[0].completed_frame.store(100, Ordering::Relaxed);
    builds[0].completed_secs.store(10, Ordering::Relaxed);
    builds[0].last_use_frame.store(100, Ordering::Relaxed);
    builds[0].last_use_secs.store(10, Ordering::Relaxed);

    // build[1]: used 4 frames ago (within 8-frame floor).
    builds[1].completed_frame.store(90, Ordering::Relaxed);
    builds[1].completed_secs.store(10, Ordering::Relaxed);
    builds[1].last_use_frame.store(96, Ordering::Relaxed);
    builds[1].last_use_secs.store(10, Ordering::Relaxed);

    // build[2]: used 20 frames before frame 100 (well under 600-frame limit), then frame 100 stalls.
    builds[2].completed_frame.store(50, Ordering::Relaxed);
    builds[2].completed_secs.store(10, Ordering::Relaxed);
    builds[2].last_use_frame.store(80, Ordering::Relaxed);
    builds[2].last_use_secs.store(10, Ordering::Relaxed);

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 4,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 0,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 << 20,
        avail_phys_exit_bytes: 3072 << 20,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();

    let low_phys = Some(HostRamSample {
        avail_phys: 1024 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });

    // Turn 1 at frame 100, t=20 s (10 s age < 60 s): nothing evicted, records frame 100.
    let (obs1, detached1) = observer.evict_exact_batch_on(
        &queue, 1, 100, 20, Some(pressure_sample(1, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs1.evicted, 0);
    assert!(detached1.is_empty());

    // Turns 2-3 at frame 100, t=80 s and t=140 s (120 s stalled on frame 100, 0 presents elapsed):
    // Normal host-RAM pressure (1024 MiB >= 256 MiB critical) must NOT evict ANY of these PSOs.
    for (turn, t) in [(2, 80), (3, 140)] {
        let (obs_stalled, detached_stalled) = observer.evict_exact_batch_on(
            &queue, turn, 100, t, Some(pressure_sample(turn, 50)), low_phys, &coordinator,
        );
        assert_eq!(obs_stalled.evicted, 0, "stalled frame at t={t} s must not evict PSOs: {obs_stalled:?}");
        assert!(detached_stalled.is_empty());
    }
    assert!(builds.iter().all(|b| b.real.load(Ordering::Acquire) != 0));

    // Even on a fresh observer seeing t=140 s on its first turn at frame 100, PSOs used or
    // completed within the 8-frame floor (build[0] at 0f, build[1] at 4f) are NOT eligible.
    assert!(!candidate_is_old_enough(100, 140, 100, 100, 10, 10, false, limits, clock));
    assert!(!candidate_is_old_enough(100, 140, 96, 90, 10, 10, false, limits, clock));
    // A PSO rehydrated on frame 100 (`resident_frames == 0`) cannot be evicted on frame 100 either,
    // even if its `last_use_frame` were older than 8 frames.
    assert!(!candidate_is_old_enough(100, 140, 50, 100, 10, 10, false, limits, clock));

    // Turn 4 (first advancing present after the 120 s stall: frame 101 at t=142 s):
    // Elapsed stall wall time must NOT purge pre-stall pipelines (even build[2], whose per-pipeline
    // `unused_frames` is 21 >= 8 from before the stall!).
    let (obs4, detached4) = observer.evict_exact_batch_on(
        &queue, 4, 101, 142, Some(pressure_sample(4, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs4.evicted, 0, "first advancing present after stall must not purge PSOs: {obs4:?}");
    assert!(detached4.is_empty());

    // Turn 5 (frame 107 at t=205 s): 63 s elapsed since stall exit, but only 7 advancing presents
    // since the stalled frame (< STALL_RECOVERY_GRACE_FRAMES = 8), so grace still holds eviction.
    let (obs5, detached5) = observer.evict_exact_batch_on(
        &queue, 5, 107, 205, Some(pressure_sample(5, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs5.evicted, 0, "post-stall frame grace (<8 presents) must hold eviction: {obs5:?}");
    assert!(detached5.is_empty());

    // Turn 6 (frame 112 at t=205 s): once advancing presents clear the 8-frame recovery grace AND
    // post-stall wall time clears the 60 s idle threshold (205 - 142 = 63 s >= 60 s), wall-clock
    // eviction resumes normally.
    let (obs6, detached6) = observer.evict_exact_batch_on(
        &queue, 6, 112, 205, Some(pressure_sample(6, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs6.evicted, 3, "clearing recovery grace + idle threshold should resume eviction: {obs6:?}");
    assert_eq!(detached6.len(), 3);

    // Critical host-memory emergency (< 256 MiB available physical RAM or >= 95% commit) still
    // permits wall-clock-only fallback during a stalled frame to prevent OOM.
    assert!(is_critical_host_emergency(Some(HostRamSample {
        avail_phys: CRITICAL_HOST_PHYS_BYTES - 1,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    })));
    assert!(is_critical_host_emergency(Some(HostRamSample {
        avail_phys: 2048 << 20,
        commit_used: 23_000 << 20,
        commit_limit: 24_000 << 20,
    })));
    assert!(!is_critical_host_emergency(low_phys));
    let mut stalled_window = StallExclusionWindow::default();
    stalled_window.record_span(20, 140);
    let emergency_clock = effective_clock_for_turn(clock, true, stalled_window, true);
    assert!(candidate_is_old_enough(100, 140, 100, 100, 10, 10, false, limits, emergency_clock));

    for owner in detached6 {
        owner.retire();
    }
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn stall_recovery_does_not_charge_stall_wall_time_on_first_advancing_burst() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        builds.push(build);
        recipes.push(recipe);
    }

    // builds[0]: used 20 frames before frame 100 right as the stall begins (t=20 s).
    builds[0].completed_frame.store(50, Ordering::Relaxed);
    builds[0].completed_secs.store(20, Ordering::Relaxed);
    builds[0].last_use_frame.store(80, Ordering::Relaxed);
    builds[0].last_use_secs.store(20, Ordering::Relaxed);
    note_eviction_candidate_identity_on(&builds[0], &queue);

    // builds[1]: completed and used AFTER stall recovery (at frame 115, t=170 s).
    builds[1].completed_frame.store(115, Ordering::Relaxed);
    builds[1].completed_secs.store(170, Ordering::Relaxed);
    builds[1].last_use_frame.store(115, Ordering::Relaxed);
    builds[1].last_use_secs.store(170, Ordering::Relaxed);

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 4,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 0,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 << 20,
        avail_phys_exit_bytes: 3072 << 20,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();
    let low_phys = Some(HostRamSample {
        avail_phys: 1024 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });

    // Turn 1 (frame 100, t=20 s) -> Turn 2 (frame 100, t=140 s): 120 s stall.
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 1, 100, 20, Some(pressure_sample(1, 50)), low_phys, &coordinator).0.evicted,
        0
    );
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 2, 100, 140, Some(pressure_sample(2, 50)), low_phys, &coordinator).0.evicted,
        0
    );

    // Turn 3 (first advancing turn after stall, jumping straight to frame 112 at t=150 s):
    // Even though 12 presents occurred in a post-stall burst, the excluded stall span [20, 150]
    // prevents stalled wall time from being charged against builds[0].
    let (obs3, detached3) = observer.evict_exact_batch_on(
        &queue, 3, 112, 150, Some(pressure_sample(3, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs3.evicted, 0, "first advancing burst after stall must not charge stalled wall time: {obs3:?}");
    assert!(detached3.is_empty());

    // Queue post-stall pipeline builds[1] (used at frame 115, t=170 s).
    note_eviction_candidate_identity_on(&builds[1], &queue);

    // Turn 4 (frame 130, t=209 s -> 59 s after recovery at 150 s): still below 60 s idle.
    let (obs4, detached4) = observer.evict_exact_batch_on(
        &queue, 4, 130, 209, Some(pressure_sample(4, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs4.evicted, 0, "59 s post-stall must remain below 60 s idle threshold: {obs4:?}");
    assert!(detached4.is_empty());

    // Turn 5 (frame 140, t=210 s -> 60 s after recovery at 150 s): pre-stall builds[0] evicts,
    // while post-stall builds[1] (only 40 s idle since t=170 s) remains resident.
    let (obs5, detached5) = observer.evict_exact_batch_on(
        &queue, 5, 140, 210, Some(pressure_sample(5, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs5.evicted, 1, "only pre-stall pipeline should evict at 60 s post-recovery: {obs5:?}");
    assert_eq!(detached5.len(), 1);
    assert_eq!(builds[0].real.load(Ordering::Acquire), 0);
    assert_ne!(builds[1].real.load(Ordering::Acquire), 0);

    // Turn 6 (frame 150, t=230 s -> 60 s after builds[1] at t=170 s): builds[1] now evicts too.
    let (obs6, detached6) = observer.evict_exact_batch_on(
        &queue, 6, 150, 230, Some(pressure_sample(6, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs6.evicted, 1, "post-stall pipeline should age on its own timestamp: {obs6:?}");
    assert_eq!(detached6.len(), 1);
    assert_eq!(builds[1].real.load(Ordering::Acquire), 0);

    for owner in detached5.into_iter().chain(detached6) {
        owner.retire();
    }
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn brief_hitch_preserves_pre_stall_idle_age_while_long_stall_protects_recent_psos() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        builds.push(build);
        recipes.push(recipe);
    }

    // builds[0]: used long before a brief 2 s compile hitch (55 s pre-stall idle age by t=65 s).
    builds[0].completed_frame.store(10, Ordering::Relaxed);
    builds[0].completed_secs.store(10, Ordering::Relaxed);
    builds[0].last_use_frame.store(20, Ordering::Relaxed);
    builds[0].last_use_secs.store(10, Ordering::Relaxed);
    note_eviction_candidate_identity_on(&builds[0], &queue);

    // builds[1]: active right before a long 120 s shader-compile stall at frame 110, t=74 s.
    builds[1].completed_frame.store(100, Ordering::Relaxed);
    builds[1].completed_secs.store(74, Ordering::Relaxed);
    builds[1].last_use_frame.store(110, Ordering::Relaxed);
    builds[1].last_use_secs.store(74, Ordering::Relaxed);

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 4,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 0,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 << 20,
        avail_phys_exit_bytes: 3072 << 20,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();
    let low_phys = Some(HostRamSample {
        avail_phys: 1024 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });

    // Turn 1 (frame 100, t=65 s): builds[0] has 55 s active idle age (< 60 s).
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 1, 100, 65, Some(pressure_sample(1, 50)), low_phys, &coordinator).0.evicted,
        0
    );
    // Turn 2 (frame 100, t=67 s): brief 2 s compile hitch -> stalled span [65, 67], suppressed.
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 2, 100, 67, Some(pressure_sample(2, 50)), low_phys, &coordinator).0.evicted,
        0
    );
    // Turn 3 (frame 101, t=69 s): stall exit -> span extends to [65, 69] (4 s excluded); grace holds.
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 3, 101, 69, Some(pressure_sample(3, 50)), low_phys, &coordinator).0.evicted,
        0
    );
    // Turn 4 (frame 108, t=73 s): grace cleared; active age = (73 - 10) - 4 = 59 s (< 60 s).
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 4, 108, 73, Some(pressure_sample(4, 50)), low_phys, &coordinator).0.evicted,
        0,
        "4 s hitch span must still be excluded from wall-clock age"
    );

    // Queue builds[1] (active right at frame 110, t=74 s).
    note_eviction_candidate_identity_on(&builds[1], &queue);

    // Turn 5 (frame 110, t=74 s): builds[0] active age = (74 - 10) - 4 = 60 s -> evicts after
    // only 5 s post-hitch instead of resetting its 55 s of legitimate pre-stall idle age!
    let (obs5, detached5) = observer.evict_exact_batch_on(
        &queue, 5, 110, 74, Some(pressure_sample(5, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs5.evicted, 1, "brief 2 s hitch must preserve 55 s pre-stall idle age: {obs5:?}");
    assert_eq!(builds[0].real.load(Ordering::Acquire), 0);
    assert_ne!(builds[1].real.load(Ordering::Acquire), 0);

    // Turn 6 (frame 110, t=194 s): genuine 120 s shader-compile pause on frame 110 -> span [74, 194].
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 6, 110, 194, Some(pressure_sample(6, 50)), low_phys, &coordinator).0.evicted,
        0
    );
    // Turn 7 (frame 122, t=196 s): stall exit with 12-frame burst -> span [74, 196] (122 s excluded).
    // builds[1] active age = (196 - 74) - 122 = 0 s -> protected!
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 7, 122, 196, Some(pressure_sample(7, 50)), low_phys, &coordinator).0.evicted,
        0,
        "120 s compile pause must not evict recently active pipeline on recovery burst"
    );
    // Turn 8 (frame 140, t=255 s): 59 s active since recovery -> still protected!
    assert_eq!(
        observer.evict_exact_batch_on(&queue, 8, 140, 255, Some(pressure_sample(8, 50)), low_phys, &coordinator).0.evicted,
        0,
        "recently active pipeline must remain protected for full min_unused_secs after long stall"
    );
    // Turn 9 (frame 150, t=256 s): 60 s active since recovery -> evicts cleanly!
    let (obs9, detached9) = observer.evict_exact_batch_on(
        &queue, 9, 150, 256, Some(pressure_sample(9, 50)), low_phys, &coordinator,
    );
    assert_eq!(obs9.evicted, 1, "pipeline should evict once full 60 s active idle elapses: {obs9:?}");
    assert_eq!(builds[1].real.load(Ordering::Acquire), 0);

    // Verify StallExclusionWindow handles multiple hitches, bounded coalescing, and pruning.
    let mut window = StallExclusionWindow::default();
    for i in 0..=(MAX_STALL_SPANS as u64) {
        let s = 10 + i * 10;
        window.record_span(s, s + 2);
    }
    assert!(window.excluded_secs(0, 200) >= (MAX_STALL_SPANS as u64 + 1) * 2);
    window.prune(600, MAX_BACKOFF_UNUSED_SECS);
    assert_eq!(window, StallExclusionWindow::default());

    for owner in detached5.into_iter().chain(detached9) {
        owner.retire();
    }
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn never_used_preload_grace_protects_until_completed_age_and_yields_to_ram_floor() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        build.completed_frame.store(1, Ordering::Relaxed);
        build.completed_secs.store(10, Ordering::Relaxed);
        build.last_use_frame.store(1, Ordering::Relaxed);
        build.last_use_secs.store(10, Ordering::Relaxed);
        note_eviction_candidate_identity_on(&build, &queue);
        builds.push(build);
        recipes.push(recipe);
    }

    // builds[0]: cold already-used PSO (`used == true`).
    builds[0].used.store(true, Ordering::Release);
    // builds[1] & builds[2]: never-used preloads (`used == false`).

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 4,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 300,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 << 20,
        avail_phys_exit_bytes: 3072 << 20,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();

    // Normal pressure above the 1024 MiB hard RAM floor (`1500 MiB`):
    // At frame 20, t=110 s (100 s since completion): cold used builds[0] evicts, while never-used
    // preloads builds[1] and builds[2] stay protected by `min_never_used_secs = 300`.
    let mid_pressure = Some(HostRamSample {
        avail_phys: 1500 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });
    let (obs1, detached1) = observer.evict_exact_batch_on(
        &queue, 1, 20, 110, Some(pressure_sample(1, 50)), mid_pressure, &coordinator,
    );
    assert_eq!(obs1.evicted, 1, "only cold used PSO should evict during never-used grace: {obs1:?}");
    assert_eq!(builds[0].real.load(Ordering::Acquire), 0);
    assert_ne!(builds[1].real.load(Ordering::Acquire), 0);
    assert_ne!(builds[2].real.load(Ordering::Acquire), 0);

    // At frame 200 (< 600), t=350 s (>= 300 s since completed_secs=10): never-used preloads still
    // wait for `resident_frames >= min_unused_frames` (600) while above the hard RAM floor.
    let (obs2, detached2) = observer.evict_exact_batch_on(
        &queue, 2, 200, 350, Some(pressure_sample(2, 50)), mid_pressure, &coordinator,
    );
    assert_eq!(obs2.evicted, 0, "never-used preload must require both 300 s and 600 frames: {obs2:?}");
    assert!(detached2.is_empty());

    // Mark builds[2] as newly completed at frame 190, t=200 s (only 150 s old -> still in grace),
    // then advance to frame 700, t=350 s: builds[1] (340 s, 699 f) evicts, builds[2] stays!
    builds[2].completed_frame.store(190, Ordering::Relaxed);
    builds[2].completed_secs.store(200, Ordering::Relaxed);
    let (obs3, detached3) = observer.evict_exact_batch_on(
        &queue, 3, 700, 350, Some(pressure_sample(3, 50)), mid_pressure, &coordinator,
    );
    assert_eq!(obs3.evicted, 1, "only expired never-used preload should evict: {obs3:?}");
    assert_eq!(builds[1].real.load(Ordering::Acquire), 0);
    assert_ne!(builds[2].real.load(Ordering::Acquire), 0);

    // Drain builds[2] cleanly from the journal before exercising exact prepare -> commit_exact.
    assert!(queue.pop().is_some());
    assert!(queue.pop().is_none());

    // First-use transition during prepare -> commit_exact (`never_used` flips `true -> false`
    // without changing `last_use_frame`) must abort as `EvictionPreflight::Recent`.
    let selected_b2 = selected_candidate(&builds[2]);
    let ram_floor_clock = EvictionClockPolicy { bypass_never_used_grace: true, ..clock };
    let aborted = detach_exact_eviction_with_clock_on(
        selected_b2,
        701,
        350,
        limits,
        ram_floor_clock,
        &coordinator,
        || {
            builds[2].used.store(true, Ordering::Release);
        },
        || {},
    );
    assert!(
        matches!(aborted, ExactDetachAttempt::Aborted(EvictionPreflight::Recent, _)),
        "never_used -> used transition during prepare->commit must abort as Recent"
    );
    drop(aborted);

    // Reset `used` back to false and re-journal builds[2] to test hard RAM floor bypass.
    builds[2].used.store(false, Ordering::Release);
    builds[2].completed_frame.store(650, Ordering::Relaxed);
    builds[2].completed_secs.store(280, Ordering::Relaxed);
    builds[2].last_use_frame.store(650, Ordering::Relaxed);
    builds[2].last_use_secs.store(280, Ordering::Relaxed);
    note_eviction_candidate_identity_on(&builds[2], &queue);

    // Below the 1024 MiB hard RAM floor (`512 MiB`), never-used preload grace yields so builds[2]
    // (only 70 s / 52 f old, well below 300 s / 600 f) evicts immediately under normal age rules.
    let ram_floor = Some(HostRamSample {
        avail_phys: 512 << 20,
        commit_used: 12_000 << 20,
        commit_limit: 24_000 << 20,
    });
    assert!(is_never_used_grace_bypassed(ram_floor));
    assert!(!is_never_used_grace_bypassed(mid_pressure));
    let (obs4, detached4) = observer.evict_exact_batch_on(
        &queue, 4, 702, 350, Some(pressure_sample(4, 50)), ram_floor, &coordinator,
    );
    assert_eq!(obs4.evicted, 1, "RAM hard floor (< 1024 MiB) must bypass never-used grace: {obs4:?}");
    assert_eq!(builds[2].real.load(Ordering::Acquire), 0);

    // Verify pressure observation line includes cumulative restoration driver ms when nonzero.
    let driver_line = pressure_observation_line_with_driver_ms(
        obs4,
        PipelinePressureStats { restoration_attempts: 2, restoration_succeeded: 2, ..Default::default() },
        42,
    );
    assert!(
        driver_line.contains("2 restoration attempts (2 succeeded, 0 failed, 42 ms driver)"),
        "{driver_line}"
    );

    for owner in detached1.into_iter().chain(detached3).chain(detached4) {
        owner.retire();
    }
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn eviction_ranking_evicts_cold_used_before_never_used_without_promoting_hot_used() {
    let make = |used: bool, last_use_f: u64, comp_f: u64, last_use_s: u64, comp_s: u64| {
        let build = Arc::new(Build::new(Box::new(|| 0), false));
        build.used.store(used, Ordering::Release);
        build.last_use_frame.store(last_use_f, Ordering::Relaxed);
        build.completed_frame.store(comp_f, Ordering::Relaxed);
        build.last_use_secs.store(last_use_s, Ordering::Relaxed);
        build.completed_secs.store(comp_s, Ordering::Relaxed);
        build.candidate_queued.store(true, Ordering::Release);
        EvictionCandidate {
            build,
            last_use_frame: last_use_f,
            completed_frame: comp_f,
            clear_queued_on_drop: true,
        }
    };

    let hot_used = make(true, 995, 10, 495, 10);       // only 5 frames / 5 s idle -> ineligible
    let cold_used_newer = make(true, 900, 10, 400, 10); // 100 frames / 100 s idle -> eligible used
    let cold_used_older = make(true, 800, 10, 300, 10); // 200 frames / 200 s idle -> eligible used
    let never_used_very_old = make(false, 1, 1, 1, 1);  // 999 frames / 499 s resident -> eligible never_used

    let hot_ptr = hot_used.build.clone();
    let cold_newer_ptr = cold_used_newer.build.clone();
    let cold_older_ptr = cold_used_older.build.clone();
    let never_ptr = never_used_very_old.build.clone();

    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 4,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: 8,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 300,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };

    let (selected, deferred) = partition_eviction_candidates_with_clock(
        vec![never_used_very_old, hot_used, cold_used_newer, cold_used_older],
        1000,
        500,
        limits,
        clock,
    );
    assert_eq!(deferred.len(), 1, "hot used PSO must stay deferred");
    assert!(Arc::ptr_eq(&deferred[0].build, &hot_ptr));
    assert_eq!(selected.len(), 3);
    assert!(
        Arc::ptr_eq(&selected[0].candidate.build, &cold_older_ptr),
        "oldest cold used PSO must rank first"
    );
    assert!(
        Arc::ptr_eq(&selected[1].candidate.build, &cold_newer_ptr),
        "cold used PSO must rank ahead of even an older never-used preload"
    );
    assert!(
        Arc::ptr_eq(&selected[2].candidate.build, &never_ptr),
        "never-used preload must rank after cold used PSOs"
    );
}

#[test]
fn stall_suppression_preserves_never_used_grace_while_critical_emergency_bypasses_it() {
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let base_clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: 300,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let mut stalled_window = StallExclusionWindow::default();
    stalled_window.record_span(50, 400); // 350 s stall excluded

    // Under stall suppression (`wall_clock_suppressed == true`, not critical):
    // `min_unused_secs` and `min_resident_secs` zero out, while `min_never_used_secs` stays intact.
    let suppressed = effective_clock_for_turn(base_clock, true, stalled_window, false);
    assert_eq!(suppressed.min_unused_secs, 0);
    assert_eq!(suppressed.min_resident_secs, 0);
    assert_eq!(suppressed.min_never_used_secs, 300, "stall suppression must preserve min_never_used_secs");
    assert!(!suppressed.bypass_never_used_grace);
    assert!(!suppressed.allow_stalled_wall_clock_emergency);

    // Never-used preload with 700 frames (>= 600) completed at t=10 s: raw wall time is 390 s,
    // but active non-stall time is only 40 s (< 300 s) -> MUST remain protected during stall suppression!
    assert!(
        !candidate_is_old_enough(701, 400, 1, 1, 10, 10, true, limits, suppressed),
        "stall-suppressed never-used preload must not bypass min_never_used_secs via frame age"
    );

    // Critical host-memory emergency (`critical_emergency == true`): bypasses both stall exclusions
    // and the never-used preload grace to avoid imminent OOM.
    let emergency = effective_clock_for_turn(base_clock, true, stalled_window, true);
    assert!(emergency.allow_stalled_wall_clock_emergency);
    assert!(emergency.bypass_never_used_grace);
    assert!(
        candidate_is_old_enough(701, 400, 1, 1, 10, 10, true, limits, emergency),
        "critical host emergency must bypass never-used grace"
    );
}

#[test]
fn active_eviction_denies_speculative_preload_and_ahead_with_hysteresis_and_shadow_isolation() {
    const MB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;
    let commit_used = 12 * GB;
    let commit_limit = 24 * GB;
    let min_avail = used_pipelines::PRELOAD_MIN_AVAIL_PHYS;

    // Single-owner `UCL_PSO_EVICT_AVAIL_MB` parser clamping and policy-mode gating.
    assert_eq!(parse_evict_avail_enter_mb(None), DEFAULT_EVICT_AVAIL_ENTER_MB);
    assert_eq!(parse_evict_avail_enter_mb(Some("invalid")), DEFAULT_EVICT_AVAIL_ENTER_MB);
    assert_eq!(parse_evict_avail_enter_mb(Some("128")), 256);
    assert_eq!(parse_evict_avail_enter_mb(Some(" 4096 ")), 4096);
    assert_eq!(parse_evict_avail_enter_mb(Some("99999")), 32768);
    assert_eq!(eviction_avail_enter_bytes_for(None, 2048), None);
    assert_eq!(eviction_avail_enter_bytes_for(Some(PressurePolicyMode::Shadow), 2048), None);
    assert_eq!(
        eviction_avail_enter_bytes_for(Some(PressurePolicyMode::Active), 2048),
        Some(2048 * MB)
    );

    let active_enter = eviction_avail_enter_bytes_for(Some(PressurePolicyMode::Active), 2048);
    let shadow_enter = eviction_avail_enter_bytes_for(Some(PressurePolicyMode::Shadow), 2048);

    // Active eviction (`pressure_evicting = true`) denies BOTH preload and build-ahead even with
    // healthy 1.5 GiB or 4 GiB available RAM (local-VRAM-only pressure or hysteresis band) or None.
    for avail in [Some(1536 * MB), Some(4 * GB), None] {
        assert!(
            !used_pipelines::preload_headroom_ok_with_policy(
                false, true, active_enter, avail, commit_used, commit_limit, min_avail,
            ),
            "active eviction must deny preload admission for avail={avail:?}"
        );
        assert!(
            !used_pipelines::ahead_headroom_ok_with_policy(
                false, true, active_enter, avail, commit_used, commit_limit,
            ),
            "active eviction must deny ahead admission for avail={avail:?}"
        );
    }
    // Even with a lower explicit `min_avail_phys`, `pressure_evicting` and `active_enter` apply.
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, true, active_enter, Some(4 * GB), commit_used, commit_limit, 512 * MB,
    ));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, false, active_enter, Some(1536 * MB), commit_used, commit_limit, 1024 * MB,
    ));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, false, active_enter, Some(2047 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, false, active_enter, Some(2048 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(!used_pipelines::ahead_headroom_ok_with_policy(
        false, false, active_enter, Some(1536 * MB), commit_used, commit_limit,
    ));
    assert!(used_pipelines::ahead_headroom_ok_with_policy(
        false, false, active_enter, Some(2048 * MB), commit_used, commit_limit,
    ));
    // Higher explicit `min_avail_phys` above `active_enter` remains honored.
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, false, active_enter, Some(2500 * MB), commit_used, commit_limit, 3072 * MB,
    ));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, false, active_enter, Some(3072 * MB), commit_used, commit_limit, 3072 * MB,
    ));

    // Live admission gates observe `TestPressureEvictingGuard` before the test bypass.
    assert!(!pressure_evicting_active());
    assert!(used_pipelines::preload_memory_headroom_ok());
    assert!(used_pipelines::ahead_phys_headroom_ok());
    {
        let _evicting = TestPressureEvictingGuard::set(true);
        assert!(pressure_evicting_active());
        assert!(!used_pipelines::preload_memory_headroom_ok());
        assert!(!used_pipelines::ahead_phys_headroom_ok());
        {
            let _nested_off = TestPressureEvictingGuard::set(false);
            assert!(!pressure_evicting_active());
            assert!(used_pipelines::preload_memory_headroom_ok());
            assert!(used_pipelines::ahead_phys_headroom_ok());
        }
        assert!(pressure_evicting_active());
        assert!(!used_pipelines::preload_memory_headroom_ok());
        assert!(!used_pipelines::ahead_phys_headroom_ok());
    }
    assert!(!pressure_evicting_active());
    assert!(used_pipelines::preload_memory_headroom_ok());
    assert!(used_pipelines::ahead_phys_headroom_ok());

    // Hysteretic pause & resume driven by `PressureObserver` (host-RAM and local-VRAM-only),
    // alongside Shadow (observation-only) isolation.
    let make_observer = || {
        let config = PressureAdmissionConfig {
            enabled: true,
            low_basis_points: 7_500,
            high_basis_points: 9_000,
            max_sample_age_turns: 0,
            max_evictions_per_turn: 4,
            ..Default::default()
        };
        let limits = EvictionSelectionLimits {
            max_scan: 8,
            max_select: 8,
            min_unused_frames: 600,
            min_resident_frames: 60,
        };
        let host_ram = HostRamPressureConfig {
            enabled: true,
            avail_phys_enter_bytes: 2048 * MB,
            avail_phys_exit_bytes: 3072 * MB,
            sys_commit_enter_bp: 8_500,
            sys_commit_exit_bp: 7_500,
        };
        PressureObserver::new(config, limits).unwrap().with_host_ram(host_ram)
    };
    let mut active_obs = make_observer();
    let mut shadow_obs = make_observer();
    let queue = CandidateQueue::<Build, 4>::new();
    let coordinator = RestorationCoordinator::<4, 4>::new(1).unwrap();
    let active_flag = AtomicBool::new(false);
    let shadow_flag = AtomicBool::new(false);

    let step = |obs: &mut PressureObserver,
                flag: &AtomicBool,
                policy: PressurePolicyMode,
                turn: u64,
                vram_pct: u64,
                avail_mb: u64| {
        let host = Some(HostRamSample {
            avail_phys: avail_mb * MB,
            commit_used,
            commit_limit,
        });
        let result = match policy {
            PressurePolicyMode::Active => {
                obs.evict_exact_batch_on(
                    &queue, turn, turn * 10, turn * 2, Some(pressure_sample(turn, vram_pct)), host, &coordinator,
                ).0
            }
            PressurePolicyMode::Shadow => obs.observe_exact_with_host_ram_on(
                &queue, turn, turn * 10, turn * 2, Some(pressure_sample(turn, vram_pct)), host, &coordinator,
            ),
        };
        update_pressure_evicting_flag(flag, Some(policy), result.mode);
        result.mode
    };

    // Turn 1: host RAM dips to 1536 MiB (< 2048 MiB) -> Active enters Evicting & blocks preloads;
    // Shadow observes Evicting but keeps `shadow_flag == false` and does NOT block preloads.
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 1, 50, 1536), PressureMode::Evicting);
    assert!(active_flag.load(Ordering::Acquire));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(1536 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(!used_pipelines::ahead_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(1536 * MB), commit_used, commit_limit,
    ));
    assert_eq!(step(&mut shadow_obs, &shadow_flag, PressurePolicyMode::Shadow, 1, 50, 1536), PressureMode::Evicting);
    assert!(!shadow_flag.load(Ordering::Acquire), "shadow mode must never set active-eviction flag");
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, shadow_flag.load(Ordering::Acquire), shadow_enter, Some(1536 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(used_pipelines::ahead_headroom_ok_with_policy(
        false, shadow_flag.load(Ordering::Acquire), shadow_enter, Some(1536 * MB), commit_used, commit_limit,
    ));

    // Turn 2: host RAM rebounds to 2500 MiB (inside 2048..3072 MiB hysteresis band) -> stays
    // `Evicting`, so speculative preloads and build-ahead stay denied.
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 2, 50, 2500), PressureMode::Evicting);
    assert!(active_flag.load(Ordering::Acquire));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(2500 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(!used_pipelines::ahead_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(2500 * MB), commit_used, commit_limit,
    ));

    // Turn 3: host RAM recovers above 3072 MiB (3200 MiB) -> exits `Evicting` to `Rehydrating`
    // and resumes both speculative preload and build-ahead admission.
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 3, 50, 3200), PressureMode::Rehydrating);
    assert!(!active_flag.load(Ordering::Acquire));
    assert_eq!(step(&mut shadow_obs, &shadow_flag, PressurePolicyMode::Shadow, 3, 50, 3200), PressureMode::Rehydrating);
    assert!(!shadow_flag.load(Ordering::Acquire));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(3200 * MB), commit_used, commit_limit, min_avail,
    ));
    assert!(used_pipelines::ahead_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(3200 * MB), commit_used, commit_limit,
    ));

    // Turn 4: after rehydration completes (`Idle`), admission stays allowed.
    active_obs.admission.note_rehydration_complete();
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 4, 50, 3200), PressureMode::Idle);
    assert!(!active_flag.load(Ordering::Acquire));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(3200 * MB), commit_used, commit_limit, min_avail,
    ));

    // Turn 5: local-VRAM-only pressure (>= 90%) with healthy 4 GiB host RAM -> enters `Evicting`
    // and denies speculative admission; Shadow still does not block admission.
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 5, 92, 4096), PressureMode::Evicting);
    assert!(active_flag.load(Ordering::Acquire));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(4 * GB), commit_used, commit_limit, min_avail,
    ));
    assert!(!used_pipelines::ahead_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(4 * GB), commit_used, commit_limit,
    ));
    assert_eq!(step(&mut shadow_obs, &shadow_flag, PressurePolicyMode::Shadow, 5, 92, 4096), PressureMode::Evicting);
    assert!(!shadow_flag.load(Ordering::Acquire));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, shadow_flag.load(Ordering::Acquire), shadow_enter, Some(4 * GB), commit_used, commit_limit, min_avail,
    ));

    // Turn 6: local VRAM in hysteresis band (80% between 75% and 90%) stays denied; Turn 7 at 70%
    // exits `Evicting` and resumes admission.
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 6, 80, 4096), PressureMode::Evicting);
    assert!(active_flag.load(Ordering::Acquire));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(4 * GB), commit_used, commit_limit, min_avail,
    ));
    assert_eq!(step(&mut active_obs, &active_flag, PressurePolicyMode::Active, 7, 70, 4096), PressureMode::Rehydrating);
    assert!(!active_flag.load(Ordering::Acquire));
    assert!(used_pipelines::preload_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(4 * GB), commit_used, commit_limit, min_avail,
    ));
    assert!(used_pipelines::ahead_headroom_ok_with_policy(
        false, active_flag.load(Ordering::Acquire), active_enter, Some(4 * GB), commit_used, commit_limit,
    ));
}

#[test]
fn active_eviction_pauses_speculative_preloads_while_demand_promotion_and_restoration_complete() {
    let make_build = |val: usize, runs: &Arc<AtomicUsize>| {
        let runs = runs.clone();
        Arc::new(Build::new(
            Box::new(move || {
                runs.fetch_add(1, Ordering::AcqRel);
                val
            }),
            false,
        ))
    };

    let runs_spec = Arc::new(AtomicUsize::new(0));
    let runs_want = Arc::new(AtomicUsize::new(0));
    let runs_wanted_pre = Arc::new(AtomicUsize::new(0));
    let b_spec = make_build(0xA101, &runs_spec);
    let b_want = make_build(0xA102, &runs_want);
    let b_wanted_pre = make_build(0xA103, &runs_wanted_pre);

    let paused = Mutex::new(PausedPreloads::default());
    b_spec.sent.store(true, Ordering::SeqCst);
    b_want.sent.store(true, Ordering::SeqCst);
    assert_eq!(try_pause_preload_with(&b_spec, Some(20), &paused, 16, || {}), PauseOutcome::Paused);
    assert_eq!(try_pause_preload_with(&b_want, Some(10), &paused, 16, || {}), PauseOutcome::Paused);
    let iso_q = BuildQueue::new();

    {
        let _evicting = TestPressureEvictingGuard::set(true);
        assert!(pressure_evicting_active());
        assert!(!used_pipelines::preload_memory_headroom_ok());
        assert!(!used_pipelines::ahead_phys_headroom_ok());

        // Speculative paused preloads do NOT resume while active eviction is in progress.
        assert_eq!(
            resume_paused_preloads_on(&iso_q, &paused, 8, used_pipelines::preload_memory_headroom_ok()),
            0,
            "speculative paused preloads must stay paused during active eviction"
        );
        assert_eq!(runs_spec.load(Ordering::Acquire), 0);
        assert_eq!(runs_want.load(Ordering::Acquire), 0);

        // 1. Wanted/blocked promotion of a paused preload still runs and completes immediately.
        {
            let _want = b_want.want_guard();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut done = b_want.done.lock().unwrap();
            while !*done {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!remaining.is_zero(), "wanted/blocked paused preload stalled under active eviction");
                let (guard, _) = b_want.cv.wait_timeout(done, remaining).unwrap();
                done = guard;
            }
        }
        assert!(b_want.completed.load(Ordering::Acquire));
        assert_eq!(b_want.real.load(Ordering::Acquire), 0xA102);
        assert_eq!(runs_want.load(Ordering::Acquire), 1);

        // 2. A wanted/blocked job already queued with `preload = true` still executes even on a
        // preload worker thread while `TestPressureEvictingGuard::set(true)` is active.
        b_wanted_pre.wanted.store(true, Ordering::Release);
        b_wanted_pre.blocked.store(1, Ordering::Release);
        b_wanted_pre.sent.store(true, Ordering::SeqCst);
        let ran_on_preload = std::thread::spawn({
            let b = b_wanted_pre.clone();
            move || {
                let _evicting = TestPressureEvictingGuard::set(true);
                PRELOAD_WORKER.set(true);
                assert!(pressure_evicting_active());
                assert!(!used_pipelines::preload_memory_headroom_ok());
                let q = BuildQueue::new();
                enqueue_on(&q, &b, Priority::Preload, true);
                let ran = q.try_run_one_between(Priority::Speculative, Priority::Preload);
                PRELOAD_WORKER.set(false);
                ran
            }
        })
        .join()
        .unwrap();
        assert!(ran_on_preload);
        assert!(b_wanted_pre.completed.load(Ordering::Acquire));
        assert_eq!(b_wanted_pre.real.load(Ordering::Acquire), 0xA103);
        assert_eq!(runs_wanted_pre.load(Ordering::Acquire), 1);

        // Unwanted speculative preload remains paused throughout.
        assert!(b_spec.paused_preload.load(Ordering::Acquire));
        assert_eq!(runs_spec.load(Ordering::Acquire), 0);

        // 3. Foreground restoration of an evicted pipeline still completes while active eviction
        // is denying speculative admission on the very same thread.
        let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
        let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
        let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
        let first_raw = &mut first as *mut RebuildFakePso as usize;
        let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
        let next = Arc::new(AtomicUsize::new(first_raw));
        let rebuild_calls = Arc::new(AtomicUsize::new(0));
        let recipe = Recipe::new({
            let next = next.clone();
            let calls = rebuild_calls.clone();
            move || {
                calls.fetch_add(1, Ordering::AcqRel);
                next.load(Ordering::Acquire)
            }
        });
        let evicted_build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        let coordinator = RestorationCoordinator::<4, 4>::new(1).unwrap();
        let limits = EvictionSelectionLimits {
            max_scan: 1,
            max_select: 1,
            min_unused_frames: 0,
            min_resident_frames: 0,
        };
        let detached = match detach_exact_eviction_on(
            selected_candidate(&evicted_build), 1, limits, &coordinator, || {}, || {},
        ) {
            ExactDetachAttempt::Detached(detached) => detached,
            ExactDetachAttempt::Aborted(reason, _) => panic!("exact eviction aborted: {reason:?}"),
        };
        let evicted_token = detached.token().clone();
        detached.retire();
        assert_eq!(first.refs.load(Ordering::Relaxed), 0);
        assert_eq!(evicted_build.real.load(Ordering::Acquire), 0);

        next.store(replacement_raw, Ordering::Release);
        let restore_q = BuildQueue::new();
        let ticket = coordinator
            .request_exact_on(&evicted_token, RehydratePriority::Foreground, &restore_q)
            .expect("foreground restoration must be admitted under active eviction");
        assert!(restore_q.try_run_one_between(Priority::Speculative, Priority::Blocking));
        let pin = ticket
            .wait_and_take_pin()
            .expect("foreground restoration must succeed under active eviction");
        assert_eq!((pin.raw(), pin.id(), rebuild_calls.load(Ordering::Acquire)), (replacement_raw, 2, 2));
        assert_eq!(evicted_build.real.load(Ordering::Acquire), replacement_raw);
        coordinator.reconcile(4);
        assert!(evicted_build.eviction_token().is_none());
        assert!(coordinator.evicted.state(&evicted_token).is_none());

        drop(pin);
        drop(ticket);
        let raw_owner = evicted_build.real.swap(0, Ordering::AcqRel);
        drop(evicted_build);
        drop(recipe);
        release(raw_owner);
        assert_eq!(first.refs.load(Ordering::Relaxed), 0);
        assert_eq!(replacement.refs.load(Ordering::Relaxed), 0);
    }

    // Once active eviction exits, the remaining paused speculative preload resumes cleanly without
    // double-running the already-promoted build.
    assert!(!pressure_evicting_active());
    assert!(used_pipelines::preload_memory_headroom_ok());
    assert_eq!(
        resume_paused_preloads_on(&iso_q, &paused, 8, used_pipelines::preload_memory_headroom_ok()),
        1
    );
    while iso_q.try_run_one_between(Priority::Speculative, Priority::Preload) {}
    assert!(b_spec.completed.load(Ordering::Acquire));
    assert_eq!(b_spec.real.load(Ordering::Acquire), 0xA101);
    assert_eq!(runs_spec.load(Ordering::Acquire), 1);
    assert_eq!(runs_want.load(Ordering::Acquire), 1);
}

#[test]
fn hard_floor_phys_and_commit_bypass_never_used_grace_while_eviction_pauses_preloads() {
    const MB: u64 = 1 << 20;

    // Exact boundary verification for both `< 1024 MiB` phys and `>= 92%` commit hard floors.
    assert!(!is_never_used_grace_bypassed(None));
    assert!(!is_never_used_grace_bypassed(Some(HostRamSample {
        avail_phys: NEVER_USED_BYPASS_PHYS_BYTES,
        commit_used: u64::from(NEVER_USED_BYPASS_COMMIT_BP - 1),
        commit_limit: 10_000,
    })));
    assert!(is_never_used_grace_bypassed(Some(HostRamSample {
        avail_phys: NEVER_USED_BYPASS_PHYS_BYTES - 1,
        commit_used: 5_000,
        commit_limit: 10_000,
    })));
    assert!(is_never_used_grace_bypassed(Some(HostRamSample {
        avail_phys: 1500 * MB,
        commit_used: u64::from(NEVER_USED_BYPASS_COMMIT_BP),
        commit_limit: 10_000,
    })));

    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let queue = CandidateQueue::<Build, 8>::new();
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    for value in &mut native {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build_as(&recipe, PipelineKind::Compute);
        build.completed_frame.store(1, Ordering::Relaxed);
        build.completed_secs.store(10, Ordering::Relaxed);
        build.last_use_frame.store(1, Ordering::Relaxed);
        build.last_use_secs.store(10, Ordering::Relaxed);
        note_eviction_candidate_identity_on(&build, &queue);
        builds.push(build);
        recipes.push(recipe);
    }

    let config = PressureAdmissionConfig {
        enabled: true,
        max_sample_age_turns: 0,
        max_evictions_per_turn: 1,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 8,
        max_select: 8,
        min_unused_frames: 600,
        min_resident_frames: 60,
    };
    let clock = EvictionClockPolicy {
        min_unused_secs: 60,
        min_unused_floor_frames: DEFAULT_WALL_CLOCK_MIN_IDLE_FRAMES,
        min_resident_secs: 30,
        skip_pinned: true,
        min_never_used_secs: DEFAULT_EVICT_NEVER_USED_SECS,
        bypass_never_used_grace: false,
        allow_stalled_wall_clock_emergency: false,
        stall_exclusions: StallExclusionWindow::default(),
    };
    let host_ram = HostRamPressureConfig {
        enabled: true,
        avail_phys_enter_bytes: 2048 * MB,
        avail_phys_exit_bytes: 3072 * MB,
        sys_commit_enter_bp: 8_500,
        sys_commit_exit_bp: 7_500,
    };
    let mut observer = PressureObserver::new(config, limits)
        .unwrap()
        .with_clock_policy(clock)
        .with_host_ram(host_ram);
    let coordinator = RestorationCoordinator::<8, 8>::new(1).unwrap();
    let evicting_flag = AtomicBool::new(false);
    let active_enter = Some(2048 * MB);

    // Turn 1: `1500 MiB` phys and `91%` commit (above hard floors) enters `Evicting` and pauses
    // speculative preloads, while keeping both never-used preloads inside their 300 s / 600 f grace.
    let above_floor = HostRamSample {
        avail_phys: 1500 * MB,
        commit_used: 9_100 * MB,
        commit_limit: 10_000 * MB,
    };
    let (obs1, detached1) = observer.evict_exact_batch_on(
        &queue, 1, 60, 80, Some(pressure_sample(1, 50)), Some(above_floor), &coordinator,
    );
    update_pressure_evicting_flag(&evicting_flag, Some(PressurePolicyMode::Active), obs1.mode);
    assert_eq!(obs1.mode, PressureMode::Evicting);
    assert_eq!(obs1.evicted, 0, "above hard floors, never-used grace must protect 70 s / 59 f preloads");
    assert!(detached1.is_empty());
    assert!(evicting_flag.load(Ordering::Acquire));
    assert!(!used_pipelines::preload_headroom_ok_with_policy(
        false, true, active_enter, Some(above_floor.avail_phys), above_floor.commit_used, above_floor.commit_limit, used_pipelines::PRELOAD_MIN_AVAIL_PHYS,
    ));

    // Turn 2: `>= 92%` commit hard ceiling (even with `1500 MiB` phys) bypasses never-used grace
    // and evicts one never-used preload while speculative admission remains denied.
    let commit_floor = HostRamSample {
        avail_phys: 1500 * MB,
        commit_used: 9_200 * MB,
        commit_limit: 10_000 * MB,
    };
    let (obs2, detached2) = observer.evict_exact_batch_on(
        &queue, 2, 61, 80, Some(pressure_sample(2, 50)), Some(commit_floor), &coordinator,
    );
    update_pressure_evicting_flag(&evicting_flag, Some(PressurePolicyMode::Active), obs2.mode);
    assert_eq!(obs2.mode, PressureMode::Evicting);
    assert_eq!(obs2.evicted, 1, ">= 92% commit hard ceiling must bypass never-used grace");
    assert_eq!(detached2.len(), 1);
    assert!(evicting_flag.load(Ordering::Acquire));

    // Turn 3: `< 1024 MiB` physical RAM hard floor (with 50% commit) bypasses never-used grace
    // and evicts the remaining never-used preload while speculative admission remains denied.
    let phys_floor = HostRamSample {
        avail_phys: NEVER_USED_BYPASS_PHYS_BYTES - 1,
        commit_used: 5_000 * MB,
        commit_limit: 10_000 * MB,
    };
    let (obs3, detached3) = observer.evict_exact_batch_on(
        &queue, 3, 62, 80, Some(pressure_sample(3, 50)), Some(phys_floor), &coordinator,
    );
    update_pressure_evicting_flag(&evicting_flag, Some(PressurePolicyMode::Active), obs3.mode);
    assert_eq!(obs3.mode, PressureMode::Evicting);
    assert_eq!(obs3.evicted, 1, "< 1024 MiB physical hard floor must bypass never-used grace");
    assert_eq!(detached3.len(), 1);
    assert!(evicting_flag.load(Ordering::Acquire));
    assert!(builds.iter().all(|b| b.real.load(Ordering::Acquire) == 0));

    for owner in detached2.into_iter().chain(detached3) {
        owner.retire();
    }
    for build in &builds {
        if let Some(token) = build.eviction_token() {
            assert!(build.clear_eviction_token(&token));
            assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
            assert!(coordinator.evicted.retire(&token));
        }
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds);
    drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

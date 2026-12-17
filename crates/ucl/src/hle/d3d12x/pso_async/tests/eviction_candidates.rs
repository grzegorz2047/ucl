use super::*;

#[test]
fn rebuild_recipe_gate_requires_exact_one() {
    assert!(recipe_gate_value(Some("1")));
    assert!(recipe_gate_value(Some(" 1\t")));
    assert!(pressure_gate_value(Some(" 1\t")));
    assert_eq!(pressure_policy_mode_values(Some("1"), Some("1")),
        Some(PressurePolicyMode::Active));
    assert_eq!(pressure_policy_mode_values(None, Some(" 1\t")),
        Some(PressurePolicyMode::Shadow));
    for value in [None, Some(""), Some("0"), Some("true"), Some("2")] {
        assert!(!recipe_gate_value(value));
        assert!(!pressure_gate_value(value));
        assert_eq!(pressure_policy_mode_values(value, value), None);
    }
}

#[test]
fn active_pressure_observer_preserves_attempt_and_success_budgets() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_reenter_release as usize];
    let mut native = [
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
        RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) },
    ];
    let mut builds = Vec::new();
    let mut recipes = Vec::new();
    let queue = CandidateQueue::<Build, 4>::new();
    for (last_use, value) in native.iter_mut().enumerate() {
        let raw = value as *mut RebuildFakePso as usize;
        let recipe = Recipe::new(move || raw);
        let build = completed_recipe_build(&recipe);
        build.completed_frame.store(0, Ordering::Relaxed);
        note_eviction_candidate_on(&build, last_use as u64, &queue);
        builds.push(build);
        recipes.push(recipe);
    }
    let config = PressureAdmissionConfig {
        enabled: true, max_sample_age_turns: 0, max_evictions_per_turn: 1,
        ..Default::default()
    };
    let limits = EvictionSelectionLimits {
        max_scan: 3, max_select: 3, min_unused_frames: 0, min_resident_frames: 0,
    };
    let observer = Mutex::new(PressureObserver::new(config, limits).unwrap());
    let coordinator = RestorationCoordinator::<4, 4>::new(1).unwrap();
    let busy_pin = recipes[0].pin_with_residency(
        builds[0].real.load(Ordering::Acquire),
    ).0.unwrap();
    let busy = coordinator.install_eviction(
        &builds[0], busy_pin.ledger_identity(),
    ).unwrap().commit();
    drop(busy_pin);
    let (observed, detached) = observer.lock().unwrap().evict_exact_on(
        &queue, 1, 100, Some(pressure_sample(1, 100)), &coordinator,
    );
    assert_eq!(observed, PressureObservation {
        policy: PressurePolicyMode::Active,
        mode: PressureMode::Evicting,
        scanned: 3,
        eligible: 3,
        attempted: 2,
        evicted: 1,
        busy: 1,
        ..Default::default()
    });
    assert!(observed.attempts_accounted());
    {
        let state = observer.lock().unwrap();
        assert_eq!((state.attempts_issued, state.admission.evictions_succeeded), (2, 1),
            "the failed exact attempt consumed the success allowance");
    }
    let evicted = builds.iter().position(|build| build.real.load(Ordering::Acquire) == 0).unwrap();
    assert_ne!(evicted, 0, "the already-armed candidate unexpectedly detached");
    assert!(builds[evicted].eviction_token().is_some());
    assert!(!builds[evicted].candidate_queued.load(Ordering::Acquire));
    assert!(builds.iter().enumerate().filter(|(i, _)| *i != evicted)
        .all(|(_, build)| build.candidate_queued.load(Ordering::Acquire)));
    assert!(queue.pop().unwrap().upgrade().is_some());
    assert!(queue.pop().unwrap().upgrade().is_some());
    assert!(queue.pop().is_none(), "the successful candidate was requeued");

    let release_probe = EvictionReleaseProbe {
        done: &builds[evicted].done,
        rebuild: &recipes[evicted].0.rebuild,
        generation: &recipes[evicted].0.generation,
        admission: &coordinator.admission,
        timestamp_access: &builds[evicted].eviction_timestamp_access,
        observer: &observer,
        pressure_stats: std::ptr::null(),
    };
    EVICTION_RELEASE_PROBE.with(|address| address.set(&release_probe as *const _ as usize));
    detached.unwrap().retire();
    EVICTION_RELEASE_PROBE.with(|address| address.set(0));
    let token = builds[evicted].eviction_token().unwrap();
    assert!(builds[evicted].clear_eviction_token(&token));
    assert!(coordinator.evicted.finish(&token, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&token));
    assert!(builds[0].clear_eviction_token(&busy));
    assert!(coordinator.evicted.finish(&busy, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&busy));
    for (_, build) in builds.iter().enumerate().filter(|(i, _)| *i != evicted) {
        build.candidate_queued.store(false, Ordering::Release);
        release(build.real.swap(0, Ordering::AcqRel));
    }
    drop(builds); drop(recipes);
    assert!(native.iter().all(|value| value.refs.load(Ordering::Relaxed) == 0));
}

#[test]
fn only_non_console_compute_builds_enter_the_eviction_journal() {
    assert_eq!(PipelineKind::submitted(false, false), PipelineKind::Graphics);
    assert_eq!(PipelineKind::submitted(false, true), PipelineKind::Graphics);
    assert_eq!(PipelineKind::submitted(true, true), PipelineKind::ConsoleListCompute);
    assert_eq!(PipelineKind::submitted(true, false), PipelineKind::Compute);

    let queue = CandidateQueue::<Build, 4>::new();
    for kind in [PipelineKind::Unknown, PipelineKind::Graphics, PipelineKind::ConsoleListCompute] {
        let build = Arc::new(Build::new_keyed_kind(Box::new(|| 0), false, None, None, kind));
        build.last_use_frame.store(0, Ordering::Relaxed);
        note_eviction_candidate_on(&build, 17, &queue);
        assert_eq!(build.last_use_frame.load(Ordering::Relaxed), 17,
            "{kind:?} lost retention-age tracking");
        assert!(!build.candidate_queued.load(Ordering::Acquire), "{kind:?} entered the journal");
    }
    assert!(queue.pop().is_none());

    let compute = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Compute,
    ));
    note_eviction_candidate_on(&compute, 17, &queue);
    assert!(compute.candidate_queued.load(Ordering::Acquire));
    assert!(queue.pop().unwrap().upgrade().is_some());
    compute.candidate_queued.store(false, Ordering::Release);

    let injected = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Graphics,
    ));
    injected.candidate_queued.store(true, Ordering::Release);
    assert!(queue.push(Arc::downgrade(&injected)).is_ok());
    assert!(drain_eviction_candidates_on(&queue, 1).is_empty());
    assert!(!injected.candidate_queued.load(Ordering::Acquire),
        "draining an injected ineligible record left its dedup bit stuck");
}

#[test]
fn retained_ready_use_refreshes_and_journals_its_exact_old_build_once() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build(&recipe);
    let pending = structured_pending(build.clone(), true);
    let resolution = PipelineResolution(
        classify_retained(0x7E57_D02A, &pending), true, UnavailableSet::Omit,
    );
    let replacement = structured_pending(
        Arc::new(Build::new_keyed_kind(
            Box::new(|| 0), false, None, None, PipelineKind::Compute,
        )),
        true,
    );
    let StructuredResolve::Ready { pending: retained, .. } = &resolution.0 else {
        panic!("completed recipe did not retain a Ready identity")
    };
    assert!(Arc::ptr_eq(retained, &pending));
    assert!(!Arc::ptr_eq(retained, &replacement));

    let queue = CandidateQueue::<Build, 2>::new();
    build.last_use_frame.store(1, Ordering::Relaxed);
    replacement.build.last_use_frame.store(3, Ordering::Relaxed);
    retained.note_resident_use_on(17, &queue);
    assert_eq!(build.last_use_frame.load(Ordering::Relaxed), 17);
    assert_eq!(replacement.build.last_use_frame.load(Ordering::Relaxed), 3,
        "retained Ready use was redirected to a replacement identity");
    retained.note_resident_use_on(29, &queue);
    assert_eq!(build.last_use_frame.load(Ordering::Relaxed), 29);
    let queued = queue.pop().unwrap().upgrade().unwrap();
    assert!(Arc::ptr_eq(&queued, &build));
    assert!(queue.pop().is_none(), "repeated exact use duplicated the journal identity");
    build.candidate_queued.store(false, Ordering::Release);

    let PipelineChoice::Available { raw: selected, generation } =
        resolution.resolve_for_emission() else { panic!("retained Ready use was unavailable") };
    assert_eq!(selected, raw);
    assert!(build.candidate_queued.load(Ordering::Acquire),
        "the production Ready emission path did not journal its retained build");

    drop(generation); drop(queued); drop(resolution); drop(replacement); drop(pending);
    release(build.real.swap(0, Ordering::AcqRel));
    drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn injected_console_compute_cannot_prepare_or_commit_exact_eviction() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = completed_recipe_build_as(&recipe, PipelineKind::ConsoleListCompute);
    let candidate = || EvictionCandidate {
        build: build.clone(),
        last_use_frame: build.last_use_frame.load(Ordering::Relaxed),
        completed_frame: build.completed_frame.load(Ordering::Relaxed),
        clear_queued_on_drop: true,
    };
    let selected = SelectedEvictionCandidate {
        candidate: candidate(), unused_frames: 100, resident_frames: 100,
    };
    let coordinator = RestorationCoordinator::<2, 2>::new(1).unwrap();
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    let hook_ran = AtomicBool::new(false);
    assert_eq!(preflight_exact_eviction_on(&selected, 1, limits, &coordinator,
        || hook_ran.store(true, Ordering::Release)), EvictionPreflight::Changed);
    assert!(!hook_ran.load(Ordering::Acquire));
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(2).is_empty());
    assert_eq!((build.real.load(Ordering::Acquire), native.refs.load(Ordering::Relaxed)), (raw, 2));

    // Forge the state after preparation to exercise the final independent kind gate. The
    // installed token must unwind without detaching either native owner.
    let generation = recipe.pin_with_residency(raw).0.unwrap();
    let admission = coordinator.admission.lock().unwrap();
    let installed = coordinator.install_eviction(&build, generation.ledger_identity()).unwrap();
    let prepared = PreparedExactEviction {
        installed,
        _admission: admission,
        first: ExactEvictionSnapshot {
            generation,
            last_use_frame: build.last_use_frame.load(Ordering::Relaxed),
            completed_frame: build.completed_frame.load(Ordering::Relaxed),
            last_use_secs: 0,
            completed_secs: 0,
        },
        frame: 1,
        now_secs: 0,
        limits,
        clock: EvictionClockPolicy::default(),
    };
    assert!(matches!(prepared.commit_exact(|| panic!("ineligible final hook ran")),
        Err(EvictionPreflight::Changed)));
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(2).is_empty());
    assert_eq!((build.real.load(Ordering::Acquire), native.refs.load(Ordering::Relaxed)), (raw, 2));

    drop(selected);
    release(build.real.swap(0, Ordering::AcqRel));
    drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn eviction_candidate_ring_is_bounded_reusable_and_does_not_retain_builds() {
    assert!(std::panic::catch_unwind(CandidateQueue::<usize, 0>::new).is_err());
    assert!(std::panic::catch_unwind(CandidateQueue::<usize, 1>::new).is_err());
    let queue = CandidateQueue::<usize, 2>::new();
    let first = Arc::new(1usize);
    let second = Arc::new(2usize);
    let third = Arc::new(3usize);
    assert!(queue.push(Arc::downgrade(&first)).is_ok());
    assert!(queue.push(Arc::downgrade(&second)).is_ok());
    assert!(queue.push(Arc::downgrade(&third)).is_err(), "a full candidate ring accepted an unbounded record");
    assert_eq!(*queue.pop().unwrap().upgrade().unwrap(), 1);
    assert!(queue.push(Arc::downgrade(&third)).is_ok(), "a drained ring slot was not reusable");
    assert_eq!(*queue.pop().unwrap().upgrade().unwrap(), 2);
    assert_eq!(*queue.pop().unwrap().upgrade().unwrap(), 3);
    assert!(queue.pop().is_none());

    let builds = CandidateQueue::<Build, 2>::new();
    let build = Arc::new(Build::new_keyed_kind(
        Box::new(|| 0), false, None, None, PipelineKind::Compute,
    ));
    let weak = Arc::downgrade(&build);
    note_eviction_candidate_on(&build, 7, &builds);
    drop(build);
    assert!(weak.upgrade().is_none(), "an unconsumed candidate retained a released build");
    assert!(builds.pop().unwrap().upgrade().is_none(), "a released build record changed identity");
}

#[test]
fn eviction_candidate_ring_mpmc_delivers_every_weak_once() {
    const COUNT: usize = 512;
    let queue = CandidateQueue::<usize, 64>::new();
    let values: Vec<_> = (0..COUNT).map(Arc::new).collect();
    let seen: Vec<_> = (0..COUNT).map(|_| AtomicUsize::new(0)).collect();
    let consumed = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for producer in 0..4 {
            let queue = &queue;
            let values = &values;
            scope.spawn(move || {
                for index in (producer..COUNT).step_by(4) {
                    let mut value = Arc::downgrade(&values[index]);
                    loop {
                        match queue.push(value) {
                            Ok(()) => break,
                            Err(returned) => {
                                value = returned;
                                std::thread::yield_now();
                            }
                        }
                    }
                }
            });
        }
        for _ in 0..4 {
            let queue = &queue;
            let seen = &seen;
            let consumed = &consumed;
            scope.spawn(move || loop {
                if consumed.load(Ordering::Acquire) == COUNT {
                    break;
                }
                let Some(value) = queue.pop() else {
                    std::thread::yield_now();
                    continue;
                };
                let index = *value.upgrade().expect("payload died while retained by the test");
                seen[index].fetch_add(1, Ordering::Relaxed);
                consumed.fetch_add(1, Ordering::Release);
            });
        }
    });
    assert_eq!(consumed.load(Ordering::Relaxed), COUNT);
    assert!(seen.iter().all(|count| count.load(Ordering::Relaxed) == 1), "a payload was lost or delivered twice");
    assert!(values.iter().all(|value| Arc::weak_count(value) == 0), "a queued Weak payload was not dropped exactly once");
    assert!(queue.pop().is_none());
}

#[test]
fn eviction_candidates_deduplicate_bound_drain_and_filter_ineligible_builds() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut second = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let second_raw = &mut second as *mut RebuildFakePso as usize;
    let first_recipe = Recipe::new(move || first_raw);
    let second_recipe = Recipe::new(move || second_raw);
    let first_build = Arc::new(Build::new_keyed_kind(
        first_recipe.initial_job(), false, None, Some(first_recipe.clone()), PipelineKind::Compute,
    ));
    let second_build = Arc::new(Build::new_keyed_kind(
        second_recipe.initial_job(), false, None, Some(second_recipe.clone()), PipelineKind::Compute,
    ));
    let first_job = first_build.job.lock().unwrap().take().unwrap();
    let second_job = second_build.job.lock().unwrap().take().unwrap();
    complete(&first_build, first_job());
    complete(&second_build, second_job());
    let queue = CandidateQueue::<Build, 4>::new();

    // Ordinary/default resolution bookkeeping does not touch the opt-in candidate journal.
    let pending = Pending {
        build: first_build.clone(), driver: AtomicUsize::new(0), compute: false, key: 0,
        manifest_recipe: AtomicU64::new(0),
        track_used: true,
        used: AtomicBool::new(false), late: AtomicBool::new(false), spared: AtomicBool::new(false),
        on_use: Mutex::new(None),
    };
    pending.note_use();
    assert!(!first_build.candidate_queued.load(Ordering::Acquire));

    note_eviction_candidate_on(&first_build, 10, &queue);
    note_eviction_candidate_on(&first_build, 30, &queue);
    second_build.used.store(true, Ordering::Release);
    note_eviction_candidate_on(&second_build, 20, &queue);
    let limits = EvictionSelectionLimits {
        max_scan: 2, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    let selected = select_eviction_candidates_on(&queue, 100, limits);
    assert_eq!(selected.len(), 1);
    assert!(Arc::ptr_eq(&selected[0].candidate.build, &second_build));
    assert_eq!(selected[0].unused_frames, 80);
    assert_eq!(drain_eviction_candidates_on(&queue, 0).len(), 0, "a zero budget inspected work");
    drop(selected);
    let selected = select_eviction_candidates_on(&queue, 100, limits);
    assert_eq!(selected.len(), 1);
    assert!(Arc::ptr_eq(&selected[0].candidate.build, &first_build));
    drop(selected);

    let recent_limits = EvictionSelectionLimits {
        max_scan: 2, max_select: 1, min_unused_frames: 10, min_resident_frames: 0,
    };
    note_eviction_candidate_on(&first_build, 95, &queue);
    for _ in 0..3 {
        assert!(select_eviction_candidates_on(&queue, 100, recent_limits).is_empty());
        assert!(first_build.candidate_queued.load(Ordering::Acquire));
    }
    let selected = select_eviction_candidates_on(&queue, 105, recent_limits);
    assert_eq!(selected.len(), 1, "a deferred candidate required another bind to reappear");
    assert!(Arc::ptr_eq(&selected[0].candidate.build, &first_build));
    assert!(queue.pop().is_none(), "repeated deferral duplicated a candidate record");
    drop(selected);

    assert!(matches!(first_recipe.begin_rebuild(), RebuildTurn::Leader));
    note_eviction_candidate_on(&first_build, 40, &queue);
    assert!(select_eviction_candidates_on(&queue, 100, limits).is_empty(), "an active rebuild became evictable");
    first_recipe.finish_rebuild(RebuildResult::Failed);
    first_build.owners.store(0, Ordering::Release);
    note_eviction_candidate_on(&first_build, 50, &queue);
    assert!(select_eviction_candidates_on(&queue, 100, limits).is_empty(), "a released build became evictable");

    drop(pending);
    let first_final = first_build.real.swap(0, Ordering::AcqRel);
    let second_final = second_build.real.swap(0, Ordering::AcqRel);
    drop(first_build);
    drop(second_build);
    drop(first_recipe);
    drop(second_recipe);
    release(first_final);
    release(second_final);
    assert_eq!((first.refs.load(Ordering::Relaxed), second.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn eviction_candidate_policy_uses_latest_age_and_orders_oldest_first() {
    let make = |last_use, completed| {
        let build = Arc::new(Build::new(Box::new(|| 0), false));
        build.last_use_frame.store(last_use, Ordering::Relaxed);
        build.completed_frame.store(completed, Ordering::Relaxed);
        build.candidate_queued.store(true, Ordering::Release);
        EvictionCandidate {
            build, last_use_frame: last_use, completed_frame: completed,
            clear_queued_on_drop: true,
        }
    };
    let oldest = make(10, 5);
    let next = make(20, 1);
    let recent = make(95, 0);
    let young_resident = make(1, 95);
    let wrapped = make(u64::MAX, 0);
    let oldest_build = oldest.build.clone();
    let next_build = next.build.clone();
    let limits = EvictionSelectionLimits {
        max_scan: 4, max_select: 2, min_unused_frames: 10, min_resident_frames: 20,
    };

    let (selected, _) =
        partition_eviction_candidates(vec![recent, next, wrapped, young_resident, oldest], 100, limits);
    assert_eq!(selected.len(), 2);
    assert!(Arc::ptr_eq(&selected[0].candidate.build, &oldest_build));
    assert_eq!((selected[0].unused_frames, selected[0].resident_frames), (90, 95));
    assert!(Arc::ptr_eq(&selected[1].candidate.build, &next_build));

    // A use after background drain is still visible through the Build atomic, even though the
    // candidate's dedup flag prevents a second journal record while this owner exists.
    let used_after_drain = make(30, 1);
    used_after_drain.build.last_use_frame.store(99, Ordering::Relaxed);
    assert!(partition_eviction_candidates(vec![used_after_drain], 100, limits).0.is_empty());
    assert_eq!(conservative_frame_age(3, u64::MAX), 0, "frame wrap assigned a false old age");
}

#[test]
fn eviction_candidate_requeue_full_clears_the_dedup_flag() {
    let queue = CandidateQueue::<Build, 2>::new();
    let retained = [
        Arc::new(Build::new(Box::new(|| 0), false)),
        Arc::new(Build::new(Box::new(|| 0), false)),
    ];
    assert!(queue.push(Arc::downgrade(&retained[0])).is_ok());
    assert!(queue.push(Arc::downgrade(&retained[1])).is_ok());

    let build = Arc::new(Build::new(Box::new(|| 0), false));
    build.candidate_queued.store(true, Ordering::Release);
    let candidate = EvictionCandidate {
        build: build.clone(), last_use_frame: 0, completed_frame: 0,
        clear_queued_on_drop: true,
    };
    assert!(!candidate.requeue_on(&queue));
    assert!(!build.candidate_queued.load(Ordering::Acquire));
}

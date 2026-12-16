use super::*;

/// A bind has its restored pipeline as soon as it is published, a moment before the worker ends the
/// attempt: then nothing could be reconciled yet, and the next emission does it. Makes that one.
/// Always performs the follow-up emission even if an earlier `reconcile` pruned the completed
/// attempt from `attempts` after snapshotting a still-nonterminal receipt.
fn emit_after_the_attempt_ended(resolution: &PipelineResolution, evicted: &EvictedBuildToken) {
    let job = pipeline_restoration_coordinator().attempts.lock().unwrap().iter()
        .find(|attempt| attempt.token.evicted.exact(evicted))
        .and_then(|attempt| attempt.job.lock().unwrap().clone());
    if let Some(job) = job {
        job.wait();
    }
    drop(resolution.resolve_for_emission());
}

#[test]
fn bind_snapshot_defers_evicted_pipeline_without_requesting_restoration() {
    let _global = pipeline_restoration_test_guard();
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        raw
    });
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let pin = recipe.pin_with_residency(raw).0.unwrap();
    let coordinator = pipeline_restoration_coordinator();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    let original = 0x7E57_D012usize;
    let pending = structured_pending(build.clone(), false);
    PENDING.insert(original, pending.clone());

    let resolution = begin_pipeline_resolution(original).expect("registered evicted pipeline");
    assert!(matches!(&resolution.0, StructuredResolve::Deferred { pending: retained, .. }
        if Arc::ptr_eq(retained, &pending)));
    assert!(resolution.submit_demand_pending());
    assert_eq!(calls.load(Ordering::Relaxed), 1, "bind snapshot ran the rebuild recipe");
    assert!(build.queued.lock().unwrap().is_none(), "bind snapshot queued build work");
    assert!(coordinator.receipts.records(1).is_empty(), "bind snapshot reserved a receipt");
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &pending));
    assert!(build.clear_eviction_token(&evicted));
    assert!(coordinator.evicted.finish(&evicted, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&evicted));
    drop(resolution); drop(pending); drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn retained_submit_demand_restores_one_exact_generation_after_address_reuse() {
    let _global = pipeline_restoration_test_guard();
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let calls = Arc::new(AtomicUsize::new(0));
    let build_next = next.clone(); let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        build_next.load(Ordering::Acquire)
    });
    let build = Arc::new(Build::new_keyed_kind(
        recipe.initial_job(), false, None, Some(recipe.clone()), PipelineKind::Compute,
    ));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let coordinator = pipeline_restoration_coordinator();
    build.candidate_queued.store(true, Ordering::Release);
    let limits = EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    };
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let mut crossing = None;
    let detached = match detach_exact_eviction_on(
        selected_candidate(&build), 1, limits, coordinator, || {}, || {
            let crossing_build = build.clone();
            crossing = Some(std::thread::spawn(move || {
                started_tx.send(()).unwrap();
                let _writer = crossing_build.eviction_timestamp_writer();
                crossing_build.last_use_frame.store(2, Ordering::Relaxed);
                done_tx.send(()).unwrap();
            }));
            started_rx.recv().unwrap();
            assert!(done_rx.recv_timeout(std::time::Duration::from_millis(20)).is_err(),
                "crossing timestamp writer entered an exclusive eviction claim");
        },
    ) {
        ExactDetachAttempt::Detached(detached) => detached,
        ExactDetachAttempt::Aborted(result, _) => panic!("exact detach aborted: {result:?}"),
    };
    done_rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    crossing.unwrap().join().unwrap();
    let evicted = detached.token().clone();
    assert_eq!(build.real.load(Ordering::Acquire), 0);
    assert_eq!(recipe.pin_with_residency(first_raw).1, Residency::Evicted);
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
    assert!(build.eviction_token().is_some_and(|token| token.exact(&evicted)));
    assert!(!build.candidate_queued.load(Ordering::Acquire), "successful candidate was requeued");
    assert!(coordinator.attempts.lock().unwrap().is_empty(), "detachment started restoration work");
    assert!(coordinator.admission.try_lock().is_ok());
    assert!(build.done.try_lock().is_ok());
    assert!(recipe.0.rebuild.try_lock().is_ok());
    assert!(recipe.0.generation.try_lock().is_ok());
    assert_eq!(first.refs.load(Ordering::Relaxed), 2, "native owners were destroyed inside commit");
    detached.retire();
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
    next.store(replacement_raw, Ordering::Release);
    let original = 0x7E57_D02Cusize;
    let pending = structured_pending(build.clone(), true);
    PENDING.insert(original, pending.clone());
    let resolution = begin_pipeline_resolution(original).unwrap();
    assert!(resolution.submit_demand_pending());
    assert_eq!(calls.load(Ordering::Relaxed), 1, "classification ran the rebuild recipe");

    let replacement_pending = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), false);
    assert!(Arc::ptr_eq(&PENDING.insert(original, replacement_pending.clone()).unwrap(), &pending));
    let clones = [resolution.clone(), resolution.clone()];
    let demanded = std::thread::scope(|scope| {
        let first = scope.spawn(|| clones[0].need_by_submit());
        let second = scope.spawn(|| clones[1].need_by_submit());
        [first.join().unwrap(), second.join().unwrap()]
    });
    assert_eq!(demanded.into_iter().filter(|demanded| *demanded).count(), 1,
        "concurrent clones did not install exactly one submit demand");
    assert!(!resolution.submit_demand_pending(), "concurrent demand did not publish its ticket");
    let PipelineChoice::Available { raw, generation } = resolution.resolve_for_emission()
        else { panic!("exact restoration was unavailable") };
    assert_eq!((raw, generation.id(), calls.load(Ordering::Relaxed)), (replacement_raw, 2, 2));
    emit_after_the_attempt_ended(&resolution, &evicted);
    assert!(build.eviction_token().is_none(), "terminal restoration was not reconciled");
    assert!(coordinator.evicted.state(&evicted).is_none(), "exact eviction record was not retired");

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement_pending));
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(generation); drop(clones); drop(resolution); drop(replacement_pending);
    drop(pending); drop(build); drop(recipe); release(raw_owner);
    wait_until_released(&[&first, &replacement]);
}

#[test]
fn active_pressure_observer_detach_feeds_retained_demand_restoration() {
    let _global = pipeline_restoration_test_guard();
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let calls = Arc::new(AtomicUsize::new(0));
    let build_next = next.clone(); let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        build_next.load(Ordering::Acquire)
    });
    let build = Arc::new(Build::new_keyed_kind(
        recipe.initial_job(), false, None, Some(recipe.clone()), PipelineKind::Compute,
    ));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    build.completed_frame.store(0, Ordering::Relaxed);
    let candidates = CandidateQueue::<Build, 2>::new();
    note_eviction_candidate_on(&build, 0, &candidates);
    let mut observer = PressureObserver::new(PressureAdmissionConfig {
        enabled: true, max_sample_age_turns: 0, max_evictions_per_turn: 1,
        ..Default::default()
    }, EvictionSelectionLimits {
        max_scan: 1, max_select: 1, min_unused_frames: 0, min_resident_frames: 0,
    }).unwrap();
    let coordinator = pipeline_restoration_coordinator();
    let (observed, detached) = observer.evict_exact_on(
        &candidates, 1, 100, Some(pressure_sample(1, 100)), coordinator,
    );
    assert_eq!(observed, PressureObservation {
        policy: PressurePolicyMode::Active, mode: PressureMode::Evicting,
        scanned: 1, eligible: 1, attempted: 1, evicted: 1,
        ..Default::default()
    });
    let detached = detached.expect("active observer did not detach its exact candidate");
    let evicted = detached.token().clone();
    assert_eq!(build.real.load(Ordering::Acquire), 0);
    assert!(build.eviction_token().is_some_and(|token| token.exact(&evicted)));
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
    assert!(candidates.pop().is_none(), "successful candidate remained in the pressure journal");
    detached.retire();
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);

    next.store(replacement_raw, Ordering::Release);
    let original = 0x7E57_D02Busize;
    let pending = structured_pending(build.clone(), true);
    PENDING.insert(original, pending.clone());
    let resolution = begin_pipeline_resolution(original).expect("registered evicted pipeline");
    assert!(matches!(&resolution.0, StructuredResolve::Deferred { pending: retained, .. }
        if Arc::ptr_eq(retained, &pending)));
    let reused = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), false);
    assert!(Arc::ptr_eq(&PENDING.insert(original, reused.clone()).unwrap(), &pending));
    assert!(resolution.need_by_submit(), "retained demand did not queue exact restoration");
    let PipelineChoice::Available { raw, generation } = resolution.resolve_for_emission()
        else { panic!("observer-detached pipeline was not restored") };
    assert_eq!((raw, generation.id(), calls.load(Ordering::Relaxed)), (replacement_raw, 2, 2));
    emit_after_the_attempt_ended(&resolution, &evicted);
    assert!(build.eviction_token().is_none(), "terminal restoration was not reconciled");
    assert!(coordinator.evicted.state(&evicted).is_none(), "eviction ledger record was not retired");

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &reused));
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(generation); drop(resolution); drop(reused); drop(pending);
    drop(build); drop(recipe); release(raw_owner);
    wait_until_released(&[&replacement]);
}

#[test]
fn retained_failed_demand_observes_another_binds_successful_retry() {
    let _global = pipeline_restoration_test_guard();
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(raw)); let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let pin = recipe.pin_with_residency(raw).0.unwrap();
    let coordinator = pipeline_restoration_coordinator();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin); assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    next.store(0, Ordering::Release);
    let pending = structured_pending(build.clone(), true);
    let resolution = PipelineResolution(classify_retained(0x7E57_D020, &pending), pending.compute, UnavailableSet::Poison);
    assert!(matches!(&resolution.0, StructuredResolve::Deferred { .. }));

    assert!(resolution.need_by_submit());
    assert!(matches!(resolution.resolve_for_indirect(), IndirectPipelineChoice::Unavailable),
        "failed exact restoration escaped through the initial fallback policy");
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted),
        "failed restoration was not returned to retryable eviction state");
    assert!(coordinator.receipts.records(1).is_empty(), "terminal failure receipt was not reconciled");
    assert!(build.eviction_token().is_some_and(|token| token.exact(&evicted)),
        "retryable failure lost its exact eviction identity");

    next.store(replacement_raw, Ordering::Release);
    let retry = PipelineResolution(classify_retained(0x7E57_D021, &pending), pending.compute, UnavailableSet::Poison);
    assert!(retry.need_by_submit());
    let IndirectPipelineChoice::Exact { raw: retry_raw, generation: retry_generation } = retry.resolve_for_indirect()
        else { panic!("second bind did not restore the exact recipe") };
    assert_eq!(retry_raw, replacement_raw);
    let PipelineChoice::Available { raw: first_raw, generation: first_generation } = resolution.resolve_for_emission()
        else { panic!("failed demand did not observe the resident retry") };
    assert_eq!(first_raw, replacement_raw);
    assert!(first_generation.same(&retry_generation));
    emit_after_the_attempt_ended(&retry, &evicted);
    assert!(build.eviction_token().is_none(), "successful retry was not reconciled");
    assert!(coordinator.evicted.state(&evicted).is_none(), "successful retry left the exact eviction record");

    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(first_generation); drop(retry_generation); drop(retry); drop(resolution);
    drop(pending); drop(build); drop(recipe); release(raw_owner);
    wait_until_released(&[&native, &replacement]);
}

#[test]
fn abandoned_terminal_demand_is_swept_before_the_next_exact_request() {
    let _global = pipeline_restoration_test_guard();
    let coordinator = pipeline_restoration_coordinator();
    reconcile_pipeline_restorations();

    let abandoned_build = ledger_build();
    let abandoned_evicted = coordinator.install_eviction(
        &abandoned_build, ledger_native(73),
    ).unwrap().commit();
    assert!(coordinator.refuse_rehydrate(&abandoned_evicted));
    let abandoned_attempt = coordinator.receipts.records(PIPELINE_RESOLUTION_RECEIPTS)
        .into_iter().find(|record| record.token.evicted.exact(&abandoned_evicted))
        .expect("refused exact attempt was not recorded").token;
    let abandoned: RestorationDemand<PIPELINE_RESOLUTION_RECEIPTS> =
        RestorationDemand::new(abandoned_evicted.clone());
    assert!(abandoned.requested.set(DeferredDemand::Failed(
        StructuredResolveFailure::Refused,
    )).is_ok());
    drop(abandoned);
    assert!(coordinator.receipts.records(PIPELINE_RESOLUTION_RECEIPTS)
        .iter().any(|record| record.token.exact(&abandoned_attempt)),
        "demand destruction swept global restoration state");

    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(
        recipe.initial_job(), false, None, Some(recipe.clone()),
    ));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let pin = recipe.pin_with_residency(first_raw).0.unwrap();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    next.store(replacement_raw, Ordering::Release);
    let pending = structured_pending(build.clone(), true);
    let demand: RestorationDemand<PIPELINE_RESOLUTION_RECEIPTS> =
        RestorationDemand::new(evicted.clone());
    // (the worker has published the replacement and stands before the end of its attempt)
    let (published, is_published) = std::sync::mpsc::channel();
    let (go_on, may_go_on) = std::sync::mpsc::channel::<()>();
    *coordinator.captured.lock().unwrap() = Some(Box::new(move || {
        published.send(()).unwrap();
        let _ = may_go_on.recv();
    }));
    let requested = demand.request(&pending);

    assert!(!coordinator.receipts.records(PIPELINE_RESOLUTION_RECEIPTS)
        .iter().any(|record| record.token.exact(&abandoned_attempt)),
        "the next exact request did not sweep the abandoned terminal attempt");
    drop(requested);
    is_published.recv().unwrap();
    let DeferredDemand::Ready(generation) = demand.request(&pending) else {
        panic!("a published replacement is there before its attempt ends");
    };
    reconcile_pipeline_restorations(); // (the attempt is under way: it stays)
    let job = coordinator.attempts.lock().unwrap().iter()
        .find(|attempt| attempt.token.evicted.exact(&evicted))
        .and_then(|attempt| attempt.job.lock().unwrap().clone());
    drop(go_on);

    assert!(abandoned_build.clear_eviction_token(&abandoned_evicted));
    assert!(coordinator.evicted.finish(&abandoned_evicted, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&abandoned_evicted));
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(generation); drop(demand); drop(pending); drop(build); drop(recipe);
    release(raw_owner);
    wait_until_released(&[&first, &replacement]);
    if let Some(job) = job {
        job.wait();
    }
    reconcile_pipeline_restorations();
}

#[test]
fn restoration_coordinator_reuses_its_bounded_eviction_capacity() {
    let coordinator = RestorationCoordinator::<2, PIPELINE_RESOLUTION_RECEIPTS>::new(510).unwrap();
    let first_build = ledger_build();
    let second_build = ledger_build();
    let third_build = ledger_build();
    let first = coordinator.install_eviction(&first_build, ledger_native(70)).unwrap().commit();
    let second = coordinator.install_eviction(&second_build, ledger_native(71)).unwrap().commit();
    assert!(coordinator.install_eviction(&third_build, ledger_native(72)).is_none());

    assert!(first_build.clear_eviction_token(&first));
    assert!(coordinator.evicted.finish(&first, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&first));
    drop(coordinator.install_eviction(&third_build, ledger_native(72))
        .expect("retired bounded slot was not reusable"));

    assert!(second_build.clear_eviction_token(&second));
    assert!(coordinator.evicted.finish(&second, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&second));
    assert!(coordinator.evicted.records(2).is_empty());
}

#[test]
fn dormant_resolution_maps_queue_shutdown_without_inline_driver_work() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        raw
    });
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let pin = recipe.pin_with_residency(raw).0.unwrap();
    let coordinator = RestorationCoordinator::<1, PIPELINE_RESOLUTION_RECEIPTS>::new(511).unwrap();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    let pending = structured_pending(build.clone(), false);
    let q = BuildQueue::new();
    q.shutdown();

    let resolution = begin_pipeline_resolution_on(0x7E57_D011, &pending, &coordinator, &q);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "classification ran driver work inline");
    assert!(matches!(resolution.0.wait_exact(), Err(StructuredResolveFailure::Refused)));
    assert_eq!(coordinator.reconcile(1), 1);

    assert!(build.clear_eviction_token(&evicted));
    assert!(coordinator.evicted.finish(&evicted, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&evicted));
    drop(resolution); drop(pending); drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn structured_resolve_retains_pending_across_title_address_reuse() {
    let original = 0x7E57_D02Dusize;
    let old = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), false);
    let coordinator = RestorationCoordinator::<1, 1>::new(501).unwrap();
    let q = BuildQueue::new();
    let outcome = classify_structured_on(original, &old, &coordinator, &q);
    let replacement = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), true);
    PENDING.insert(original, replacement.clone());

    match outcome {
        StructuredResolve::Initial { original: retained_original, pending, fallback, bound_unbuilt, .. } => {
            assert_eq!((retained_original, fallback, bound_unbuilt), (original, original, true));
            assert!(Arc::ptr_eq(&pending, &old), "address reuse redirected a retained decision");
            assert!(!Arc::ptr_eq(&pending, &replacement));
        }
        _ => panic!("unfinished build was not classified as initial"),
    }
    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement));
}

#[test]
fn structured_resolve_fails_closed_without_exact_eviction_record() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    let pending = structured_pending(build.clone(), false);
    let coordinator = RestorationCoordinator::<1, 1>::new(502).unwrap();
    let outcome = classify_structured_on(0x7E57_D002, &pending, &coordinator, &BuildQueue::new());
    assert!(matches!(outcome, StructuredResolve::Terminal {
        failure: StructuredResolveFailure::MissingEvictionRecord, ..
    }));
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
    drop(pending); drop(build); drop(recipe);
}

#[test]
fn structured_resolve_keeps_exact_pin_during_speculative_rebuild() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    assert!(matches!(recipe.begin_rebuild(), RebuildTurn::Leader));
    let pending = structured_pending(build.clone(), false);
    let coordinator = RestorationCoordinator::<1, 1>::new(504).unwrap();
    let outcome = classify_structured_on(0x7E57_D004, &pending, &coordinator, &BuildQueue::new());
    let (chosen, pin) = match &outcome {
        StructuredResolve::Ready { raw, pin: Some(pin), .. } => (*raw, pin.clone()),
        _ => panic!("a rebuilding replacement hid the current exact generation"),
    };
    drop(outcome);
    assert_eq!((chosen, pin.raw()), (raw, raw));
    recipe.finish_rebuild(RebuildResult::Failed);
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(pin); drop(pending); drop(build); drop(recipe); release(raw_owner);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn structured_resolve_promotes_exact_background_without_inline_driver_work() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let calls = Arc::new(AtomicUsize::new(0));
    let build_next = next.clone(); let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        build_next.load(Ordering::Acquire)
    });
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let pin = recipe.pin_with_residency(first_raw).0.unwrap();
    let coordinator = RestorationCoordinator::<1, 1>::new(503).unwrap();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    next.store(replacement_raw, Ordering::Release);
    let pending = structured_pending(build.clone(), false);
    let q = BuildQueue::new();
    let background = coordinator.request_exact_on(&evicted, RehydratePriority::Background, &q).unwrap();
    let outcome = classify_structured_on(0x7E57_D003, &pending, &coordinator, &q);
    let StructuredResolve::Restoring { ticket, .. } = &outcome else { panic!("eviction did not classify as restoring") };
    assert!(background.token().exact(ticket.token()), "foreground classification did not coalesce exactly");
    assert_eq!(calls.load(Ordering::Relaxed), 1, "classification ran driver work inline");
    assert!(!q.try_run_one_between(Priority::Speculative, Priority::Preload), "attempt was not promoted");
    assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    let resolved = outcome.wait_exact().unwrap().unwrap();
    assert_eq!((resolved.raw, resolved.bound_unbuilt, calls.load(Ordering::Relaxed)),
        (replacement_raw, false, 2));
    assert!(resolved.pin.is_some());

    drop(resolved); drop(outcome); drop(background);
    assert_eq!(coordinator.reconcile(1), 1);
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(pending); drop(build); drop(recipe); release(raw_owner);
    assert_eq!((first.refs.load(Ordering::Relaxed), replacement.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn structured_resolve_prefers_publication_over_stale_cancelled_request() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw)); let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let pin = recipe.pin_with_residency(first_raw).0.unwrap();
    let coordinator = RestorationCoordinator::<1, 2>::new(505).unwrap();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin); assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    next.store(replacement_raw, Ordering::Release);
    let pending = structured_pending(build.clone(), false); let q = BuildQueue::new();
    let background = coordinator.request_exact_on(&evicted, RehydratePriority::Background, &q).unwrap();
    let (seen_tx, seen_rx) = mpsc::channel(); let (continue_tx, continue_rx) = mpsc::channel();
    *coordinator.before_classified_request.lock().unwrap() = Some(Box::new(move || {
        seen_tx.send(()).unwrap(); continue_rx.recv().unwrap();
    }));
    std::thread::scope(|scope| {
        let classifier = scope.spawn(|| classify_structured_on(0x7E57_D005, &pending, &coordinator, &q));
        seen_rx.recv().unwrap();
        assert!(q.try_run_one_between(Priority::Speculative, Priority::Preload));
        drop(background.wait_and_take_pin().unwrap()); drop(background);
        assert_eq!(coordinator.reconcile(1), 1);
        continue_tx.send(()).unwrap();
        let outcome = classifier.join().unwrap();
        assert!(matches!(outcome, StructuredResolve::Ready { raw, pin: Some(_), .. } if raw == replacement_raw),
            "stale cancelled request hid a concurrently published generation");
        drop(outcome);
    });
    assert_eq!(coordinator.reconcile(2), 1, "stale request was not retired");
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(pending); drop(build); drop(recipe); release(raw_owner);
    assert_eq!((first.refs.load(Ordering::Relaxed), replacement.refs.load(Ordering::Relaxed)), (0, 0));
}

/// Regression test (`#2228` / `#2230`): a foreground restoration (and a background restoration
/// promoted to foreground after worker pickup) must expose live `wanted`/`blocked` state to the
/// compile gate via scoped `RESTORING` TLS without mutating the completed `Build`.
/// Under a `(1, 2)` throttled gate:
/// 1. A speculative build holds slot 1; a second speculative build cannot enter.
/// 2. A foreground restoration enters slot 2 before slot 1 releases, and does not mutate `Build`.
/// 3. A background restoration picked up by a worker first parks behind slot 1 as `ahead`; once
///    promoted (foreground request / waiter), it immediately takes slot 2 before slot 1 releases.
/// 4. Unwinding out of a restoration restores `RESTORING` TLS cleanly.
#[test]
fn foreground_and_promoted_restoration_take_wanted_reserve_under_throttled_gate() {
    use crate::hle::d3d12x::real;
    use std::time::Duration;
    static GATE: real::Slots = real::Slots::new(1, 2);

    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement_fg = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut first2 = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement_bg = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let repl_fg_raw = &mut replacement_fg as *mut RebuildFakePso as usize;
    let first2_raw = &mut first2 as *mut RebuildFakePso as usize;
    let repl_bg_raw = &mut replacement_bg as *mut RebuildFakePso as usize;

    // Hold slot 1 with a speculative build.
    let spec1 = real::big_compile_turn_with_priority(
        &GATE, || true, || false, || false, || true, || false,
    );

    // Second speculative build must NOT enter while slot 1 is held.
    let (spec2_entered_tx, spec2_entered_rx) = mpsc::channel();
    let (spec2_go_tx, spec2_go_rx) = mpsc::channel();
    let spec2 = std::thread::spawn(move || {
        let _g = real::big_compile_turn_with_priority(
            &GATE, || true, || false, || false, || true, || false,
        );
        let _ = spec2_entered_tx.send(());
        let _ = spec2_go_rx.recv();
    });
    assert!(
        spec2_entered_rx.recv_timeout(Duration::from_millis(120)).is_err(),
        "second speculative build must stay parked while slot 1 is held"
    );

    // Build 1: foreground restoration must enter slot 2 BEFORE spec1 releases.
    let next1 = Arc::new(AtomicUsize::new(first_raw));
    let next1_c = next1.clone();
    let entered_fg = Arc::new(AtomicBool::new(false));
    let entered_fg_c = entered_fg.clone();
    let saw_wanted_fg = Arc::new(AtomicBool::new(false));
    let saw_wanted_fg_c = saw_wanted_fg.clone();
    let recipe1 = Recipe::new(move || {
        let raw = next1_c.load(Ordering::Acquire);
        if raw == repl_fg_raw {
            let _g = real::big_compile_turn_with_priority(
                &GATE,
                || true,
                build_is_blocked,
                build_is_wanted,
                build_is_ahead,
                build_yields_to_urgent,
            );
            saw_wanted_fg_c.store(build_is_wanted(), Ordering::Release);
            entered_fg_c.store(true, Ordering::Release);
        }
        raw
    });
    let build1 = Arc::new(Build::new_keyed(recipe1.initial_job(), false, None, Some(recipe1.clone())));
    let init1 = build1.job.lock().unwrap().take().unwrap();
    complete(&build1, init1());
    assert!(!build1.wanted.load(Ordering::Acquire));
    assert_eq!(build1.blocked.load(Ordering::Acquire), 0);

    let coord1 = RestorationCoordinator::<2, 4>::new(601).unwrap();
    let pin1 = recipe1.pin_with_residency(first_raw).0.unwrap();
    let evicted1 = coord1.install_eviction(&build1, pin1.ledger_identity()).unwrap().commit();
    drop(pin1);
    assert_eq!(try_evict_current(&build1), EvictResult::Evicted { generation: 1 });
    next1.store(repl_fg_raw, Ordering::Release);

    let q1 = BuildQueue::new();
    let fg_ticket = coord1.request_exact_on(&evicted1, RehydratePriority::Foreground, &q1).unwrap();
    let (fg_done_tx, fg_done_rx) = mpsc::channel();
    let fg_worker = std::thread::spawn(move || {
        assert!(q1.try_run_one_between(Priority::BoundSoon, Priority::Blocking));
        assert!(!build_is_wanted() && !build_is_blocked() && !build_is_ahead(), "TLS cleaned up after restoration");
        fg_done_tx.send(()).unwrap();
    });
    let restored_pin1 = fg_ticket.wait_and_take_pin().expect("foreground restoration took slot 2 before spec1 released");
    fg_done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    fg_worker.join().unwrap();
    assert!(entered_fg.load(Ordering::Acquire));
    assert!(saw_wanted_fg.load(Ordering::Acquire), "foreground restoration must observe build_is_wanted() == true");
    assert!(!build1.wanted.load(Ordering::Acquire), "restoration must not mutate completed Build.wanted");
    assert_eq!(build1.blocked.load(Ordering::Acquire), 0, "restoration must not mutate completed Build.blocked");
    drop(restored_pin1);
    drop(fg_ticket);
    assert_eq!(coord1.reconcile(4), 1);

    // Build 2: background/speculative restoration picked up by worker FIRST (parks at gate behind
    // spec1), then promoted to foreground + blocked waiter AFTER worker pickup -> takes slot 2
    // BEFORE spec1 releases!
    let next2 = Arc::new(AtomicUsize::new(first2_raw));
    let next2_c = next2.clone();
    let (picked_tx, picked_rx) = mpsc::channel();
    let (bg_entered_tx, bg_entered_rx) = mpsc::channel();
    let saw_blocked_promoted = Arc::new(AtomicBool::new(false));
    let saw_blocked_promoted_c = saw_blocked_promoted.clone();
    let recipe2 = Recipe::new(move || {
        let raw = next2_c.load(Ordering::Acquire);
        if raw == repl_bg_raw {
            assert!(build_is_ahead(), "unpromoted background restoration starts as ahead");
            assert!(
                !build_is_speculative_preload(),
                "speculative restoration must not trigger preload-only direct-mesh deferral (#2235)"
            );
            assert!(!build_is_wanted() && !build_is_blocked());
            picked_tx.send(()).unwrap();
            let _g = real::big_compile_turn_with_priority(
                &GATE,
                || true,
                build_is_blocked,
                build_is_wanted,
                build_is_ahead,
                build_yields_to_urgent,
            );
            saw_blocked_promoted_c.store(build_is_blocked(), Ordering::Release);
            bg_entered_tx.send(()).unwrap();
        }
        raw
    });
    let build2 = Arc::new(Build::new_keyed(recipe2.initial_job(), false, None, Some(recipe2.clone())));
    let init2 = build2.job.lock().unwrap().take().unwrap();
    complete(&build2, init2());
    let pin2 = recipe2.pin_with_residency(first2_raw).0.unwrap();
    let evicted2 = coord1.install_eviction(&build2, pin2.ledger_identity()).unwrap().commit();
    drop(pin2);
    assert_eq!(try_evict_current(&build2), EvictResult::Evicted { generation: 1 });
    next2.store(repl_bg_raw, Ordering::Release);

    let q2 = BuildQueue::new();
    let bg_ticket = coord1.request_exact_on(&evicted2, RehydratePriority::Background, &q2).unwrap();
    let bg_worker = std::thread::spawn(move || {
        assert!(q2.try_run_one_between(Priority::Speculative, Priority::Preload));
        assert!(!build_is_wanted() && !build_is_blocked() && !build_is_ahead(), "TLS cleaned up after promoted restoration");
    });
    picked_rx.recv_timeout(Duration::from_secs(2)).expect("worker picked up background restoration");
    assert!(
        bg_entered_rx.recv_timeout(Duration::from_millis(120)).is_err(),
        "unpromoted background restoration must wait behind spec1"
    );
    // Promote after worker pickup and block on the ticket: must enter slot 2 BEFORE spec1 releases.
    let restored_pin2 = bg_ticket.wait_and_take_pin().expect("promoted restoration took slot 2 before spec1 released");
    bg_entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    bg_worker.join().unwrap();
    assert!(saw_blocked_promoted.load(Ordering::Acquire), "waiter-blocked restoration must observe build_is_blocked() == true");
    assert!(!build2.wanted.load(Ordering::Acquire));
    assert_eq!(build2.blocked.load(Ordering::Acquire), 0);

    // Release spec1 -> spec2 can now enter and finish cleanly.
    drop(spec1);
    spec2_entered_rx.recv_timeout(Duration::from_secs(2)).expect("spec2 entered after spec1 released");
    spec2_go_tx.send(()).unwrap();
    spec2.join().unwrap();

    // Unwind safety: a panicking restoration cleans up RESTORING TLS without leaking state.
    let panic_attempt = RestorationAttempt::test_foreground_blocked(bg_ticket.token().clone());
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_restoration_attempt(panic_attempt, || {
            assert!(build_is_wanted() && build_is_blocked());
            panic!("simulated restoration unwind");
        });
    }));
    assert!(panicked.is_err());
    assert!(!build_is_wanted() && !build_is_blocked() && !build_is_ahead(), "unwind must clear RESTORING TLS");

    drop(restored_pin2);
    drop(bg_ticket);
    assert_eq!(coord1.reconcile(4), 1);
    let raw_owner1 = build1.real.swap(0, Ordering::AcqRel);
    let raw_owner2 = build2.real.swap(0, Ordering::AcqRel);
    drop(build1); drop(recipe1); release(raw_owner1);
    drop(build2); drop(recipe2); release(raw_owner2);
    assert_eq!(
        (
            first.refs.load(Ordering::Relaxed),
            replacement_fg.refs.load(Ordering::Relaxed),
            first2.refs.load(Ordering::Relaxed),
            replacement_bg.refs.load(Ordering::Relaxed),
        ),
        (0, 0, 0, 0)
    );
}

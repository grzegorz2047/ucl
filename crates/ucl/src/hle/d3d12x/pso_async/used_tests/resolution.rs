use super::*;

/// Waits until the caller has the last handle of `build`: a worker keeps its own for a moment
/// after it has woken the waiters, and with it a reference on a fake on the test's stack.
fn wait_for_the_worker_to_let_go(build: &Arc<Build>) {
    let start = std::time::Instant::now();
    while Arc::strong_count(build) > 1 {
        assert!(start.elapsed() < std::time::Duration::from_secs(30), "a handle of the build is still held");
        std::thread::yield_now();
    }
}

#[test]
fn dormant_restoration_coordinator_has_one_stable_identity() {
    let first = pipeline_restoration_coordinator() as *const _;
    let second = pipeline_restoration_coordinator() as *const _;
    assert_eq!(first, second);
    assert!(PIPELINE_RESTORATION_EVICTIONS > 0 && PIPELINE_RESOLUTION_RECEIPTS > 0);

    let original = 0x7E57_D010usize;
    let pending = structured_pending(Arc::new(Build::new(Box::new(|| {
        panic!("dormant classification ran initial driver work inline")
    }), false)), false);
    PENDING.insert(original, pending.clone());
    let resolution = begin_pipeline_resolution(original).expect("registered pipeline");
    assert_eq!(resolution.identity_for_test(), (original, Arc::as_ptr(&pending) as usize));
    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &pending));
}

#[test]
fn emission_resolves_the_retained_recipe_after_title_address_reuse() {
    let original = 0x7E57_D013usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let old = structured_pending(build.clone(), false);
    let resolution = PipelineResolution(classify_retained(original, &old), old.compute, unavailable_set(&old));
    let replacement = structured_pending(
        Arc::new(Build::new(Box::new(|| panic!("replacement build ran")), false)), false,
    );
    PENDING.insert(original, replacement.clone());

    let PipelineChoice::Available { raw: selected, generation } =
        resolution.resolve_for_emission() else { panic!("retained recipe was unavailable") };
    assert_eq!((selected, generation.id()), (raw, 1));
    assert!(!*replacement.build.done.lock().unwrap(), "replacement build was consumed");
    assert!(replacement.build.job.lock().unwrap().is_some(), "replacement job was taken");

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement));
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(generation); drop(resolution); drop(old);
    wait_for_the_worker_to_let_go(&build);
    drop(build); drop(recipe); release(raw_owner);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn completed_one_shot_resolution_owns_one_exact_generation_after_address_reuse() {
    let original = 0x7E57_D016usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    submit_lazy(original, false, Box::new(move || raw), 0);
    assert_eq!(resolve_wait(original), raw);
    assert_eq!(native.refs.load(Ordering::Relaxed), 1, "completion or ordinary resolution eagerly created an exact owner");
    let pending = entry(original).unwrap();

    let resolution = begin_pipeline_resolution(original).expect("completed one-shot pipeline");
    assert_eq!(native.refs.load(Ordering::Relaxed), 2, "first exact selection owns one COM reference");
    let PipelineChoice::Available { raw: first_raw, generation: first } = resolution.resolve_for_emission()
        else { panic!("completed one-shot was unavailable") };
    let PipelineChoice::Available { raw: second_raw, generation: second } = resolution.resolve_for_emission()
        else { panic!("repeated one-shot selection was unavailable") };
    assert_eq!((first_raw, second_raw), (raw, raw));
    assert!(first.same(&second), "repeated selection allocated another generation identity");
    assert_eq!(native.refs.load(Ordering::Relaxed), 2, "repeated selection changed the steady COM refcount");

    let raw_owner = released(original);
    assert_eq!(raw_owner, raw);
    assert!(pending.build.one_shot_generation.lock().unwrap().is_none(), "last title owner kept the build cache");
    submit_lazy(original, false, Box::new(|| panic!("replacement address was resolved")), 0);
    let PipelineChoice::Available { raw: retained_raw, generation: retained } = resolution.resolve_for_emission()
        else { panic!("retained one-shot generation was lost") };
    assert_eq!(retained_raw, raw);
    assert!(first.same(&retained));

    assert_eq!(released(original), 0);
    release(raw_owner);
    drop(retained); drop(second); drop(first); drop(resolution); drop(pending);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn initial_resolution_promotes_one_exact_generation_across_release_and_reuse() {
    let original = 0x7E57_D019usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let build = Arc::new(Build::new(Box::new(move || raw), false));
    let pending = structured_pending(build.clone(), false);
    assert!(PENDING.insert(original, pending.clone()).is_none());
    let resolution = begin_pipeline_resolution(original).expect("unfinished pipeline");
    let indirect_clone = resolution.clone();
    assert!(resolution.submit_demand_pending());

    let job = build.job.lock().unwrap().take().unwrap();
    complete(&build, job());
    let IndirectPipelineChoice::Exact { generation: indirect_first, .. } = resolution.resolve_for_indirect()
        else { panic!("completed initial indirect pipeline was unavailable") };
    let IndirectPipelineChoice::Exact { generation: indirect_second, .. } = indirect_clone.resolve_for_indirect()
        else { panic!("cloned indirect resolution lost its promoted winner") };
    assert!(indirect_first.same(&indirect_second));
    let PipelineChoice::Available { generation: first, .. } = resolution.resolve_for_emission()
        else { panic!("completed initial pipeline was unavailable") };
    let PipelineChoice::Available { generation: second, .. } = resolution.resolve_for_emission()
        else { panic!("promoted initial pipeline was unavailable") };
    assert!(first.same(&second));
    assert!(!resolution.submit_demand_pending());
    let (reset_raw, reset) = resolution.ready_for_reset().expect("promoted reset generation");
    assert_eq!(reset_raw, raw);
    assert!(first.same(&reset));
    let nonblocking = resolution.0.nonblocking();
    assert_eq!((nonblocking.raw, nonblocking.bound_unbuilt), (raw, false));
    assert!(first.same(nonblocking.pin.as_ref().unwrap()));
    let exact = resolution.0.wait_exact().unwrap().expect("promoted exact choice");
    assert_eq!((exact.raw, exact.bound_unbuilt), (raw, false));
    assert!(first.same(exact.pin.as_ref().unwrap()));

    let raw_owner = released(original);
    assert_eq!(raw_owner, raw);
    let replacement = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), false);
    assert!(PENDING.insert(original, replacement.clone()).is_none());
    let PipelineChoice::Available { raw: retained_raw, generation: retained } = resolution.resolve_for_emission()
        else { panic!("release lost the promoted exact generation") };
    assert_eq!(retained_raw, raw);
    assert!(first.same(&retained));

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement));
    release(raw_owner);
    drop(exact); drop(nonblocking); drop(retained); drop(reset); drop(second); drop(first);
    drop(indirect_second); drop(indirect_first); drop(indirect_clone); drop(resolution); drop(pending); drop(build);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn retained_native_lazy_choice_ignores_address_reuse_and_shares_promotion() {
    let original = 0x7E57_D030usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let build = Arc::new(Build::new(Box::new(move || raw), false));
    let pending = structured_pending(build.clone(), false);
    assert!(PENDING.insert(original, pending.clone()).is_none());
    let resolution = begin_pipeline_resolution(original).unwrap();
    let clone = resolution.clone();
    let replacement = structured_pending(Arc::new(Build::new(Box::new(|| {
        panic!("replacement address was consulted")
    }), false)), false);
    assert!(Arc::ptr_eq(&PENDING.insert(original, replacement.clone()).unwrap(), &pending));

    let job = build.job.lock().unwrap().take().unwrap();
    build.sent.store(true, Ordering::Release); // the test owns `job`; suppress an empty queue entry
    assert!(matches!(
        resolution.select_for_native_bind(NativePipelineBindMode::Lazy),
        NativePipelineChoice::InitialFallback { raw, bound_unbuilt: true } if raw == original
    ));
    assert!(replacement.build.job.lock().unwrap().is_some());
    complete(&build, job());
    let ready = PipelineResolution(classify_retained(original, &pending), false, UnavailableSet::Poison);
    let NativePipelineChoice::Exact { raw: ready_raw, generation: ready_generation } =
        ready.select_for_native_bind(NativePipelineBindMode::ForBind)
        else { panic!("ready retained native choice was not exact") };
    let NativePipelineChoice::Exact { raw: first_raw, generation: first } =
        clone.select_for_native_bind(NativePipelineBindMode::Lazy)
        else { panic!("completed retained native choice was not exact") };
    let NativePipelineChoice::Exact { raw: second_raw, generation: second } =
        resolution.select_for_native_bind(NativePipelineBindMode::Lazy)
        else { panic!("promoted native winner was lost") };
    assert_eq!((ready_raw, first_raw, second_raw), (raw, raw, raw));
    assert!(ready_generation.same(&first));
    assert!(first.same(&second));
    assert_eq!(native.refs.load(Ordering::Relaxed), 2, "promotion allocated extra native owners");

    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement));
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    release(raw_owner);
    drop(second); drop(first); drop(ready_generation); drop(ready);
    drop(clone); drop(resolution); drop(pending); drop(build);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn retained_native_for_bind_waits_only_for_compute_initial() {
    fn pending_build(compute: bool) -> (Arc<Build>, Arc<Pending>, Arc<AtomicBool>) {
        let finish = Arc::new(AtomicBool::new(false));
        let build_finish = finish.clone();
        let build = Arc::new(Build::new(Box::new(move || {
            while !build_finish.load(Ordering::Acquire) { std::thread::yield_now(); }
            0
        }), false));
        (build.clone(), structured_pending(build, compute), finish)
    }
    let (compute_build, compute_pending, compute_finish) = pending_build(true);
    let compute = PipelineResolution(
        StructuredResolve::initial(0x7E57_D031, compute_pending, 0x7E57_D031, true), true, UnavailableSet::Omit,
    );
    assert!(matches!(
        compute.select_for_native_bind_with_budget(
            NativePipelineBindMode::ForBind, Some(std::time::Duration::ZERO),
        ),
        NativePipelineChoice::InitialFallback { raw: 0x7E57_D031, bound_unbuilt: true }
    ));
    compute_finish.store(true, Ordering::Release);
    let mut done = compute_build.done.lock().unwrap();
    while !*done { done = compute_build.cv.wait(done).unwrap(); }
    drop(done);

    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let (release_build, wait_for_release) = mpsc::channel();
    let exact_build = Arc::new(Build::new(Box::new(move || {
        wait_for_release.recv().unwrap();
        raw
    }), false));
    let exact = PipelineResolution(StructuredResolve::initial(
        0x7E57_D035, structured_pending(exact_build.clone(), true), 0x7E57_D035, true,
    ), true, UnavailableSet::Omit);
    let (result_tx, result_rx) = mpsc::channel();
    let waiter = exact.clone();
    let thread = std::thread::spawn(move || {
        result_tx.send(waiter.select_for_native_bind_with_budget(
            NativePipelineBindMode::ForBind, None,
        )).unwrap();
    });
    assert!(matches!(
        result_rx.recv_timeout(std::time::Duration::from_millis(20)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ), "compute ForBind returned before its retained build completed");
    release_build.send(()).unwrap();
    let NativePipelineChoice::Exact { raw: selected, generation } =
        result_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap()
        else { panic!("compute ForBind did not return its completed exact generation") };
    thread.join().unwrap();
    assert_eq!(selected, raw);
    let raw_owner = exact_build.real.swap(0, Ordering::AcqRel);
    release(raw_owner);
    drop(generation); drop(exact);
    wait_for_the_worker_to_let_go(&exact_build);
    drop(exact_build);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);

    let (graphics_build, graphics_pending, graphics_finish) = pending_build(false);
    let graphics = PipelineResolution(
        StructuredResolve::initial(0x7E57_D032, graphics_pending, 0x7E57_D032, true), false, UnavailableSet::Poison,
    );
    assert!(matches!(
        graphics.select_for_native_bind_with_budget(NativePipelineBindMode::ForBind, None),
        NativePipelineChoice::InitialFallback { raw: 0x7E57_D032, bound_unbuilt: true }
    ), "graphics ForBind waited instead of using lazy policy");
    graphics_finish.store(true, Ordering::Release);
    let mut done = graphics_build.done.lock().unwrap();
    while !*done { done = graphics_build.cv.wait(done).unwrap(); }
}

#[test]
fn retained_native_deferred_is_fail_closed_then_observes_exact_publication() {
    let _global = pipeline_restoration_test_guard();
    let original = 0x7E57_D033usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut restored = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let restored_raw = &mut restored as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || first_raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let pending = structured_pending(build.clone(), true);
    let coordinator = RestorationCoordinator::<4, PIPELINE_RESOLUTION_RECEIPTS>::new(0xD033).unwrap();
    let pin = recipe.pin_with_residency(first_raw).0.unwrap();
    let evicted = coordinator.install_eviction(&build, pin.ledger_identity()).unwrap().commit();
    drop(pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    let restoration = Arc::new(RestorationDemand::new(evicted));
    let resolution = PipelineResolution(StructuredResolve::Deferred {
        original, pending: pending.clone(), fallback: original,
        restoration: restoration.clone(),
    }, true, UnavailableSet::Omit);
    assert!(matches!(
        resolution.select_for_native_bind(NativePipelineBindMode::Lazy),
        NativePipelineChoice::Unavailable
    ));
    assert!(matches!(
        resolution.select_for_native_bind(NativePipelineBindMode::ForBind),
        NativePipelineChoice::Unavailable
    ));
    assert!(!restoration.demanded.load(Ordering::Acquire));
    assert!(restoration.requested.get().is_none(), "native selection requested restoration");

    let (published, replaced) = recipe.publish(restored_raw);
    assert!(replaced.is_none());
    build.real.store(restored_raw, Ordering::Release);
    build.owners.store(0, Ordering::Release);
    assert!(matches!(
        resolution.select_for_native_bind(NativePipelineBindMode::Lazy),
        NativePipelineChoice::Unavailable
    ), "released deferred identity resurrected a resident generation");
    build.owners.store(1, Ordering::Release);
    let NativePipelineChoice::Exact { raw, generation } =
        resolution.select_for_native_bind(NativePipelineBindMode::Lazy)
        else { panic!("published retained restoration was unavailable") };
    assert_eq!(raw, restored_raw);
    assert_eq!(generation.id(), published.id());
    let PipelineChoice::Available { generation: emission, .. } = resolution.resolve_for_emission()
        else { panic!("emission did not converge on resident deferred generation") };
    assert!(generation.same(&emission));
    let terminal = PipelineResolution(StructuredResolve::Terminal {
        original, pending: pending.clone(), fallback: original,
        failure: StructuredResolveFailure::RestorationUnavailable,
    }, true, UnavailableSet::Omit);
    assert!(matches!(
        terminal.select_for_native_bind(NativePipelineBindMode::Lazy),
        NativePipelineChoice::Unavailable
    ));
    assert!(matches!(terminal.resolve_for_emission(), PipelineChoice::Unavailable));

    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(terminal); drop(emission); drop(generation); drop(published); drop(resolution);
    drop(restoration); drop(pending); drop(build); drop(recipe);
    release(raw_owner);
    assert_eq!((first.refs.load(Ordering::Relaxed), restored.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn retained_native_unpromoted_release_is_unavailable() {
    let build = Arc::new(Build::new(Box::new(|| panic!("released build ran")), false));
    let pending = structured_pending(build.clone(), true);
    let resolution = PipelineResolution(
        StructuredResolve::initial(0x7E57_D034, pending, 0x7E57_D034, true), true, UnavailableSet::Omit,
    );
    build.owners.store(0, Ordering::Release);
    for mode in [NativePipelineBindMode::Lazy, NativePipelineBindMode::ForBind] {
        assert!(matches!(resolution.select_for_native_bind(mode), NativePipelineChoice::Unavailable));
    }
}

#[test]
fn initial_pending_probe_does_not_take_the_completion_lock() {
    let build = Arc::new(Build::new(Box::new(|| 0), false));
    let pending = structured_pending(build.clone(), true);
    let resolution = PipelineResolution(StructuredResolve::initial(0x7E57_D01B, pending, 0x7E57_D01B, true), true, UnavailableSet::Omit);
    let done = build.done.lock().unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || tx.send(resolution.submit_demand_pending()).unwrap());
    assert!(rx.recv_timeout(std::time::Duration::from_secs(10)).expect("completion probe took the done lock"));
    drop(done);
    thread.join().unwrap();
}

#[test]
fn indirect_resolution_preserves_compute_kind_and_bounded_initial_fallback() {
    assert!(pipeline_resolution_for_compute_test(0x7E57_D01A, || {}).is_compute());
    let original = 0x7E57_D01Cusize;
    let finish = Arc::new(AtomicBool::new(false));
    let build_finish = finish.clone();
    let build = Arc::new(Build::new(Box::new(move || {
        while !build_finish.load(Ordering::Acquire) { std::thread::yield_now(); }
        0
    }), false));
    let pending = structured_pending(build.clone(), true);
    PENDING.insert(original, pending.clone());
    let resolution = begin_pipeline_resolution(original).unwrap();
    let replacement = structured_pending(
        Arc::new(Build::new(Box::new(|| panic!("replacement build ran")), false)), false,
    );
    PENDING.insert(original, replacement.clone());
    assert!(resolution.is_compute(), "address reuse changed the retained pipeline kind");
    assert!(resolution.clone().is_compute(), "a clone lost the retained pipeline kind");

    assert!(matches!(
        resolution.resolve_for_indirect_with_budget(Some(std::time::Duration::ZERO)),
        IndirectPipelineChoice::InitialFallback { raw, bound_unbuilt: true } if raw == original
    ));
    assert!(!*replacement.build.done.lock().unwrap());
    assert!(replacement.build.job.lock().unwrap().is_some(), "fallback consulted the reused address");

    finish.store(true, Ordering::Release);
    let mut done = build.done.lock().unwrap();
    while !*done { done = build.cv.wait(done).unwrap(); }
    drop(done);
    assert!(matches!(
        resolution.resolve_for_indirect(),
        IndirectPipelineChoice::InitialFallback { raw, bound_unbuilt: false } if raw == original
    ), "a completed initial build failure did not preserve its ordinary stand-in result");
    assert!(Arc::ptr_eq(&PENDING.remove(original).unwrap(), &replacement));
}

#[test]
fn indirect_resolution_rejects_released_and_stale_initial_fallbacks() {
    let released_build = Arc::new(Build::new(Box::new(|| panic!("released build ran")), false));
    let released_pending = structured_pending(released_build.clone(), true);
    let released = PipelineResolution(
        classify_retained(0x7E57_D01D, &released_pending), released_pending.compute, UnavailableSet::Poison,
    );
    released_build.owners.store(0, Ordering::Release);
    assert!(matches!(released.resolve_for_indirect(), IndirectPipelineChoice::Unavailable));
    released_build.owners.store(1, Ordering::Release);
    released_build.orphan.store(true, Ordering::Release);
    assert!(matches!(released.resolve_for_indirect(), IndirectPipelineChoice::Unavailable));

    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let pending = structured_pending(build.clone(), true);
    let stale = PipelineResolution(classify_retained(0x7E57_D01E, &pending), pending.compute, UnavailableSet::Poison);
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let ready = PipelineResolution(classify_retained(0x7E57_D01F, &pending), pending.compute, UnavailableSet::Poison);
    assert!(ready.is_compute() && ready.clone().is_compute(), "a ready snapshot lost compute kind");
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    assert!(matches!(stale.resolve_for_indirect(), IndirectPipelineChoice::Unavailable),
        "an evicted initial generation escaped as its stand-in fallback");
    drop(ready); drop(stale); drop(pending); drop(build); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn indirect_resolution_revalidates_release_after_wait() {
    let original = 0x7E57_D022usize;
    let started = Arc::new(AtomicBool::new(false));
    let finish = Arc::new(AtomicBool::new(false));
    let (build_started, build_finish) = (started.clone(), finish.clone());
    let build = Arc::new(Build::new(Box::new(move || {
        build_started.store(true, Ordering::Release);
        while !build_finish.load(Ordering::Acquire) { std::thread::yield_now(); }
        0
    }), false));
    let pending = structured_pending(build.clone(), true);
    assert!(PENDING.insert(original, pending.clone()).is_none());
    let resolution = begin_pipeline_resolution(original).unwrap();
    let waiter = std::thread::spawn(move || resolution.resolve_for_indirect_with_budget(None));
    while !started.load(Ordering::Acquire) { std::thread::yield_now(); }
    assert_eq!(released(original), 0);
    assert_eq!(build.owners.load(Ordering::Acquire), 0);
    assert!(build.orphan.load(Ordering::Acquire));
    finish.store(true, Ordering::Release);
    assert!(matches!(waiter.join().unwrap(), IndirectPipelineChoice::Unavailable),
        "release during the wait escaped as an unpinned initial fallback");
}

#[test]
fn terminal_paths_release_publish_completion_after_their_result() {
    fn observe_after(build: Arc<Build>, publish: impl FnOnce()) -> usize {
        let gate = Arc::new(std::sync::Barrier::new(2));
        let observer_gate = gate.clone();
        let observer = build.clone();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            observer_gate.wait();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !observer.completed.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            tx.send(observer.completed.load(Ordering::Acquire).then(|| observer.real.load(Ordering::Acquire))).unwrap();
        });
        gate.wait();
        publish();
        let observed = rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("completion observer did not finish")
            .expect("terminal state was not release-published");
        thread.join().unwrap();
        observed
    }

    let success = Arc::new(Build::new(Box::new(|| 0xC011_E7ED), false));
    let success_job = success.job.lock().unwrap().take().unwrap();
    let observed = observe_after(success.clone(), || complete(&success, success_job()));
    assert_eq!(observed, 0xC011_E7ED, "completion became visible before its result");
    success.real.store(0, Ordering::Release);

    let failed = Arc::new(Build::new(Box::new(|| 0), false));
    drop(failed.job.lock().unwrap().take());
    let observed = observe_after(failed.clone(), || complete(&failed, 0));
    assert_eq!(observed, 0, "failed completion published a native result");
    assert!(*failed.done.lock().unwrap());

    let unstarted = Arc::new(Build::new(Box::new(|| 0), false));
    unstarted.owners.store(0, Ordering::Release);
    unstarted.orphan.store(true, Ordering::Release);
    drop_unstarted_job(&unstarted);
    assert!(unstarted.completed.load(Ordering::Acquire));
    assert!(*unstarted.done.lock().unwrap());
    assert!(unstarted.job.lock().unwrap().is_none());

    let running = Arc::new(Build::new(Box::new(|| 0), false));
    let running_job = running.job.lock().unwrap().take().unwrap();
    running.owners.store(0, Ordering::Release);
    running.orphan.store(true, Ordering::Release);
    drop_unstarted_job(&running);
    assert!(!running.completed.load(Ordering::Acquire), "an orphaned running job completed before its worker");
    complete(&running, running_job());
    assert!(running.completed.load(Ordering::Acquire));
}

#[test]
fn unavailable_initial_resolution_remains_retryable_until_exact_publication() {
    let original = 0x7E57_D01Ausize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), true, None, Some(recipe.clone())));
    drop(build.job.lock().unwrap().take());
    complete(&build, 0);
    let pending = structured_pending(build.clone(), false);
    let resolution = PipelineResolution(classify_retained(original, &pending), pending.compute, UnavailableSet::Poison);
    assert!(matches!(resolution.resolve_for_emission(), PipelineChoice::Unavailable));

    let (published, replaced) = recipe.publish(raw);
    assert!(replaced.is_none());
    build.real.store(raw, Ordering::Release);
    let PipelineChoice::Available { generation, .. } = resolution.resolve_for_emission()
        else { panic!("later exact publication was hidden by an unavailable attempt") };
    assert_eq!(generation.id(), published.id());
    let PipelineChoice::Available { generation: cached, .. } = resolution.resolve_for_emission()
        else { panic!("published generation was not promoted") };
    assert!(generation.same(&cached));

    drop(cached); drop(generation); drop(published); drop(resolution); drop(pending); drop(build); drop(recipe);
    release(raw);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn concurrent_initial_promotions_return_the_single_cell_winner() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first_native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut second_native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first_native as *mut RebuildFakePso as usize;
    let second_raw = &mut second_native as *mut RebuildFakePso as usize;
    let owner = |raw| unsafe {
        ID3D12PipelineState::from_raw((raw as *mut RebuildFakePso).cast::<std::ffi::c_void>())
    };
    let first = NativeGeneration {
        generation: Arc::new(Generation {
            id: 1, raw: first_raw, _owner: owner(first_raw), pressure_release: Default::default(),
        }),
        recipe: Weak::new(),
    };
    let second = NativeGeneration {
        generation: Arc::new(Generation {
            id: 2, raw: second_raw, _owner: owner(second_raw), pressure_release: Default::default(),
        }),
        recipe: Weak::new(),
    };
    let promoted = Arc::new(OnceLock::new());
    let indirect_promoted = Arc::new(OnceLock::new());
    let start = Arc::new(std::sync::Barrier::new(3));
    let choices = std::thread::scope(|scope| {
        let first_thread = {
            let (promoted, indirect_promoted, start) =
                (promoted.clone(), indirect_promoted.clone(), start.clone());
            scope.spawn(move || {
                start.wait();
                let ordinary = promote_initial_choice(&promoted, PipelineChoice::Available {
                    raw: first_raw, generation: first.clone(),
                });
                (ordinary, promote_indirect_initial_choice(&indirect_promoted, first))
            })
        };
        let second_thread = {
            let (promoted, indirect_promoted, start) =
                (promoted.clone(), indirect_promoted.clone(), start.clone());
            scope.spawn(move || {
                start.wait();
                let ordinary = promote_initial_choice(&promoted, PipelineChoice::Available {
                    raw: second_raw, generation: second.clone(),
                });
                (ordinary, promote_indirect_initial_choice(&indirect_promoted, second))
            })
        };
        start.wait();
        [first_thread.join().unwrap(), second_thread.join().unwrap()]
    });
    let [(PipelineChoice::Available { generation: first, .. }, IndirectPipelineChoice::Exact { generation: indirect_first, .. }),
        (PipelineChoice::Available { generation: second, .. }, IndirectPipelineChoice::Exact { generation: indirect_second, .. })] = choices
        else { panic!("a concurrent available choice became unavailable") };
    assert!(first.same(&second));
    assert!(first.same(promoted.get().unwrap()));
    assert!(indirect_first.same(&indirect_second));
    assert!(indirect_first.same(indirect_promoted.get().unwrap()));
    let pending = structured_pending(Arc::new(Build::new(Box::new(|| 0), false)), true);
    let IndirectPipelineChoice::Exact { generation: after_local_fallback, .. } =
        finish_indirect_initial_choice(
            &indirect_promoted, &pending,
            IndirectPipelineChoice::InitialFallback { raw: 0xBAD, bound_unbuilt: true },
        ) else { panic!("a local fallback hid the concurrently promoted winner") };
    assert!(after_local_fallback.same(indirect_promoted.get().unwrap()));
    let PipelineChoice::Available { generation: after_local_failure, .. } =
        promote_initial_choice(&promoted, PipelineChoice::Unavailable)
        else { panic!("a local failure hid the concurrently promoted winner") };
    assert!(first.same(&after_local_failure));
    drop(after_local_failure); drop(after_local_fallback); drop(pending);
    drop(indirect_second); drop(indirect_first);
    drop(second); drop(first); drop(indirect_promoted); drop(promoted);
    assert_eq!((first_native.refs.load(Ordering::Relaxed), second_native.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn coalesced_one_shot_owners_share_one_generation_until_final_release() {
    let first_address = 0x7E57_D017usize;
    let second_address = 0x7E57_D018usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let build = Arc::new(Build::new(Box::new(move || raw), false));
    build.owners.store(2, Ordering::Release);
    PENDING.insert(first_address, structured_pending(build.clone(), false));
    PENDING.insert(second_address, structured_pending(build.clone(), false));
    assert_eq!(resolve_wait(first_address), raw);

    let first_resolution = begin_pipeline_resolution(first_address).unwrap();
    let second_resolution = begin_pipeline_resolution(second_address).unwrap();
    let PipelineChoice::Available { generation: first, .. } = first_resolution.resolve_for_emission()
        else { panic!("first coalesced owner was unavailable") };
    let PipelineChoice::Available { generation: second, .. } = second_resolution.resolve_for_emission()
        else { panic!("second coalesced owner was unavailable") };
    assert!(first.same(&second));
    assert_eq!(native.refs.load(Ordering::Relaxed), 2, "coalesced bind allocated another COM owner");

    assert_eq!(released(first_address), 0);
    assert!(build.one_shot_generation.lock().unwrap().is_some(), "non-final owner cleared the cache");
    let raw_owner = released(second_address);
    assert_eq!(raw_owner, raw);
    assert!(build.one_shot_generation.lock().unwrap().is_none(), "final owner retained the cache");
    release(raw_owner);
    drop(second); drop(first); drop(second_resolution); drop(first_resolution); drop(build);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn emission_ready_choice_keeps_the_bind_generation_after_rebuild() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut second = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let second_raw = &mut second as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let pending = structured_pending(build.clone(), false);
    let resolution = PipelineResolution(classify_retained(0x7E57_D014, &pending), pending.compute, UnavailableSet::Poison);

    next.store(second_raw, Ordering::Release);
    assert_eq!(rebuild_once(&build), Some(RebuildResult::Published { generation: 2 }));
    let PipelineChoice::Available { raw, generation } = resolution.resolve_for_emission()
        else { panic!("captured generation was unavailable") };
    assert_eq!((raw, generation.id()), (first_raw, 1));
    assert_eq!(first.refs.load(Ordering::Relaxed), 1, "bind pin did not retain generation one");

    drop(generation); drop(resolution);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(pending); drop(build); drop(recipe); release(raw_owner);
    assert_eq!(second.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn released_one_shot_initial_never_exposes_an_unowned_raw() {
    let original = 0x7E57_D015usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    submit_lazy(original, false, Box::new(move || raw), 0);
    let pending = entry(original).unwrap();
    let resolution = begin_pipeline_resolution(original).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    let together = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let releaser = scope.spawn(|| {
            together.wait();
            let released_raw = released(original);
            assert_eq!(released_raw, raw);
            release(released_raw);
            released_raw
        });
        together.wait();
        match resolution.resolve_for_emission() {
            PipelineChoice::Available { raw: selected, generation } => {
                assert_eq!(selected, raw);
                assert!(native.refs.load(Ordering::Relaxed) > 0, "available choice lost its COM owner");
                drop(generation);
            }
            PipelineChoice::Unavailable => {}
        }
        assert_eq!(releaser.join().unwrap(), raw);
    });
    drop(resolution);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0, "an unowned one-shot raw escaped");
}

#[test]
fn capture_preserves_lazy_for_bind_wait_and_identity_choices() {
    let standin = 0x7E57_C130usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let real = &mut native as *mut RebuildFakePso as usize;
    let (go_tx, go_rx) = mpsc::channel();
    let (started_tx, started_rx) = mpsc::channel();
    submit_lazy(standin, true, Box::new(move || {
        started_tx.send(()).unwrap();
        go_rx.recv().unwrap();
        real
    }), 0);

    let (lazy, lazy_pin) = resolve_and_pin_mode(standin, ResolveMode::Lazy);
    assert_eq!(lazy, standin);
    assert!(lazy_pin.is_none());
    let (identity, identity_pin) = resolve_and_pin_if_enabled_identity(standin);
    assert_eq!(identity, standin);
    assert!(identity_pin.is_none());
    started_rx.recv().unwrap();
    let (result_tx, result_rx) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| result_tx.send(resolve_and_pin_mode(standin, ResolveMode::ForBind).0).unwrap());
        assert!(result_rx.recv_timeout(std::time::Duration::from_millis(10)).is_err(), "for-bind compute resolution must still wait");
        go_tx.send(()).unwrap();
    });
    assert_eq!(result_rx.recv().unwrap(), real);
    let (waited, pin) = resolve_and_pin_mode(standin, ResolveMode::Wait);
    assert_eq!(waited, real);
    let pin = pin.expect("completed one-shot wait must own its exact generation");
    assert_eq!(pin.raw(), real);
    assert_eq!(native.refs.load(Ordering::Relaxed), 2);
    let raw_owner = released(standin);
    assert_eq!(raw_owner, real);
    release(raw_owner);
    drop(pin);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn capture_never_resolves_against_a_reused_pending_address() {
    let standin = 0x7E57_C138usize;
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let old_real = &mut native as *mut RebuildFakePso as usize;
    submit_lazy(standin, false, Box::new(move || old_real), 0);
    let old = entry(standin).unwrap();
    let job = old.build.job.lock().unwrap().take().unwrap();
    complete(&old.build, job());
    let removed = PENDING.remove(standin).unwrap();

    submit_lazy(standin, false, Box::new(|| 0x7E57_C13Ausize), 0);
    let (chosen, pin) = resolve_and_pin_pending(standin, &old, ResolveMode::Lazy);
    assert_eq!(chosen, old_real, "selection must use the retained Pending, not its reused map slot");
    let pin = pin.expect("completed one-shot selection must own its exact generation");
    assert_eq!(pin.raw(), old_real);
    assert_eq!(native.refs.load(Ordering::Relaxed), 2);

    assert_eq!(released(standin), 0);
    PENDING.insert(standin, removed.clone());
    let raw_owner = released(standin);
    assert_eq!(raw_owner, old_real);
    release(raw_owner);
    drop(pin);
    drop(removed);
    drop(old);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn bound_wait_capture_pins_the_exact_published_generation() {
    #[repr(C)]
    struct FakePso { vtable: *const usize, refs: AtomicUsize }
    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        (*(this as *mut FakePso)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }
    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        (*(this as *mut FakePso)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }

    let vtable = [0usize, add_ref as usize, release as usize];
    let mut fake = FakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut fake as *mut FakePso as usize;
    let standin = 0x7E57_C140usize;
    let recipe = Recipe::new(move || raw);
    submit_recipe_keyed(standin, true, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let job = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, job());

    let ((chosen, bound_unbuilt), pin) = resolve_wait_bound_and_pin(standin);
    let pin = pin.expect("published recipe generation must be captured");
    assert_eq!((chosen, bound_unbuilt, pin.raw(), pin.id()), (raw, false, raw, 1));
    assert_eq!(fake.refs.load(Ordering::Relaxed), 2, "generation pin shares the recipe's exact COM owner");

    drop(pin);
    assert_eq!(released(standin), raw);
    drop(pending);
    assert_eq!(unsafe { release(raw as *mut std::ffi::c_void) }, 0);
}

#[test]
fn completed_fast_paths_do_not_take_done_lock() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut fake = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut fake as *mut RebuildFakePso as usize;
    let standin = 0x7E57_C310usize;
    let build = Arc::new(Build::new(Box::new(move || raw), false));
    let pending = structured_pending(build.clone(), true);
    PENDING.insert(standin, pending.clone());

    let done_guard = build.done.lock().unwrap();
    let p_thread = pending.clone();
    let (tx, rx) = mpsc::channel();
    let t = std::thread::spawn(move || {
        assert!(is_pending(standin));
        assert!(waits_for(standin));
        assert!(p_thread.bound_unbuilt(standin, standin));
        assert!(matches!(
            classify_retained::<4>(standin, &p_thread),
            StructuredResolve::Initial { bound_unbuilt: true, .. }
        ));
        let (resolved, pinned_gen, cached) = pin_resolved(standin, &p_thread, standin, true);
        assert_eq!((resolved, cached), (standin, false));
        assert!(pinned_gen.is_none());
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("incomplete Build fast paths took Build.done lock");
    drop(done_guard);
    t.join().unwrap();

    // Once completed, `is_pending` and `waits_for` must also observe `completed` lock-free.
    complete(&build, raw);
    let done_guard = build.done.lock().unwrap();
    let (tx2, rx2) = mpsc::channel();
    let t2 = std::thread::spawn(move || {
        assert!(!is_pending(standin));
        assert!(!waits_for(standin));
        tx2.send(()).unwrap();
    });
    rx2.recv_timeout(std::time::Duration::from_secs(10))
        .expect("completed is_pending/waits_for took Build.done lock");
    drop(done_guard);
    t2.join().unwrap();

    drop(pending);
    assert_eq!(released(standin), raw);
    assert_eq!(unsafe { rebuild_fake_release(raw as *mut std::ffi::c_void) }, 0);
}

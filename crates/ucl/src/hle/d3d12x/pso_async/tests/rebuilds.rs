use super::*;

#[test]
fn overlapping_recipe_rebuild_requests_share_one_result() {
    let recipe = Recipe::new(|| 0);
    assert!(matches!(recipe.begin_rebuild(), RebuildTurn::Leader));
    let follower_recipe = recipe.clone();
    let follower = std::thread::spawn(move || follower_recipe.begin_rebuild());
    let started = std::time::Instant::now();
    loop {
        if recipe.0.rebuild.lock().unwrap().waiters == 1 {
            break;
        }
        assert!(started.elapsed() < std::time::Duration::from_secs(2), "follower did not join the active rebuild");
        std::thread::yield_now();
    }
    let result = RebuildResult::Published { generation: 7 };
    recipe.finish_rebuild(result);
    assert!(matches!(follower.join().unwrap(), RebuildTurn::Follower(r) if r == result));
    assert_eq!(recipe.0.rebuild.lock().unwrap().completed, 1);
}

#[test]
fn next_leader_waits_for_prior_followers_to_consume_their_result() {
    let recipe = Recipe::new(|| 0);
    let first = RebuildResult::Published { generation: 11 };
    {
        // Deterministically model a completed attempt whose notified follower has not yet
        // reacquired the mutex. `last` must remain immutable until that waiter drains.
        let mut state = recipe.0.rebuild.lock().unwrap();
        state.completed = 1;
        state.last = Some(first);
        state.waiters = 1;
    }
    let next_recipe = recipe.clone();
    let (leader_tx, leader_rx) = mpsc::channel();
    let next = std::thread::spawn(move || leader_tx.send(next_recipe.begin_rebuild()).unwrap());
    assert!(leader_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(), "a new leader crossed an undrained prior follower");

    let consumed = {
        let mut state = recipe.0.rebuild.lock().unwrap();
        let result = state.last.unwrap();
        state.waiters = 0;
        recipe.0.rebuild_done.notify_all();
        result
    };
    assert_eq!(consumed, first);
    assert!(matches!(leader_rx.recv().unwrap(), RebuildTurn::Leader));
    recipe.finish_rebuild(RebuildResult::Published { generation: 12 });
    next.join().unwrap();
}

#[test]
fn failed_rebuild_keeps_current_generation_and_success_replaces_it() {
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
    assert_eq!((build.real.load(Ordering::Acquire), first.refs.load(Ordering::Relaxed)), (first_raw, 2));

    next.store(0, Ordering::Release);
    assert_eq!(rebuild_once(&build), Some(RebuildResult::Failed));
    assert_eq!(build.real.load(Ordering::Acquire), first_raw);
    assert_eq!(recipe.pin_with_residency(first_raw).0.unwrap().id(), 1);
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Resident);

    next.store(second_raw, Ordering::Release);
    assert_eq!(rebuild_once(&build), Some(RebuildResult::Published { generation: 2 }));
    assert_eq!(build.real.load(Ordering::Acquire), second_raw);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0, "both superseded owners release outside publication locks");
    assert_eq!(second.refs.load(Ordering::Relaxed), 2);

    let final_raw = build.real.swap(0, Ordering::AcqRel);
    drop(build);
    drop(recipe);
    assert_eq!(second.refs.load(Ordering::Relaxed), 1);
    release(final_raw);
    assert_eq!(second.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn eviction_detaches_both_native_owners_but_an_exact_pin_survives() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let pin = recipe.pin_with_residency(raw).0.expect("resident generation");

    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    assert_eq!(build.real.load(Ordering::Acquire), 0);
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Evicted);
    assert!(recipe.pin_with_residency(raw).0.is_none(), "evicted generation remained current");
    assert_eq!(native.refs.load(Ordering::Relaxed), 1, "the exact pin did not retain the native object");
    assert_eq!(try_evict_current(&build), EvictResult::NotResident, "repeated eviction detached another owner");

    drop(pin);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn eviction_between_resolution_and_pinning_falls_back_from_the_stale_raw() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let standin = 0x7E57_C154usize;
    let recipe = Recipe::new(move || raw);
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());

    // Deterministically interleave eviction in the real resolver's gap: it observed `raw`,
    // but has not yet taken Build.done and converted that observation into an exact pin.
    let resolved = resolve_pending(&pending, standin);
    let bound_unbuilt = pending.bound_unbuilt(standin, resolved);
    assert_eq!((resolved, bound_unbuilt), (raw, false));
    assert_eq!(try_evict_current(&pending.build), EvictResult::Evicted { generation: 1 });
    assert_eq!(native.refs.load(Ordering::Relaxed), 0, "eviction did not release both unpinned owners");

    let (chosen, pin, stale_fallback) = pin_resolved(standin, &pending, resolved, bound_unbuilt);
    assert_eq!(chosen, standin, "pin validation returned the freed pre-eviction raw pointer");
    assert!(pin.is_none());
    assert!(stale_fallback, "ExecuteIndirect must treat an eviction fallback as unbuilt");
    assert_eq!(released(standin), 0);
}

#[test]
fn steady_evicted_compute_resolution_remains_fail_closed_as_unbuilt() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let standin = 0x7E57_C155usize;
    let recipe = Recipe::new(move || raw);
    submit_recipe_keyed(standin, true, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    assert_eq!(try_evict_current(&pending.build), EvictResult::Evicted { generation: 1 });

    let ((chosen, bound_unbuilt), pin) = resolve_wait_bound_and_pin(standin);
    assert_eq!((chosen, bound_unbuilt), (standin, true));
    assert!(pin.is_none());
    assert_eq!(released(standin), 0);
    drop(pending);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn eviction_refuses_an_active_rebuild_and_restores_resident_state_on_failure() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());

    assert!(matches!(recipe.begin_rebuild(), RebuildTurn::Leader));
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Rebuilding);
    assert_eq!(try_evict_current(&build), EvictResult::Active);
    assert_eq!(build.real.load(Ordering::Acquire), raw);
    recipe.finish_rebuild(RebuildResult::Failed);
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Resident);

    let final_raw = build.real.swap(0, Ordering::AcqRel);
    drop(build);
    drop(recipe);
    release(final_raw);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn eviction_refuses_a_build_after_its_last_title_owner_releases() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let standin = 0x7E57_C153usize;
    let recipe = Recipe::new(move || raw);
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());

    let final_raw = released(standin);
    assert_eq!(try_evict_current(&pending.build), EvictResult::Abandoned);
    release(final_raw);
    drop(pending);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn failed_initial_recipe_has_no_evictable_residency() {
    let standin = 0x7E57_C156usize;
    let recipe = Recipe::new(|| 0);
    submit_recipe_keyed(standin, true, recipe.clone(), false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());

    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Failed);
    assert_eq!(try_evict_current(&pending.build), EvictResult::NotResident);
    let ((chosen, bound_unbuilt), pin) = resolve_wait_bound_and_pin(standin);
    assert_eq!((chosen, bound_unbuilt), (standin, false), "a real build failure changed to transient-unbuilt");
    assert!(pin.is_none());
    assert_eq!(released(standin), 0);
}

#[test]
fn release_during_rebuild_abandons_and_releases_the_new_raw() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let block = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let build_block = block.clone();
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || {
        let mut state = build_block.0.lock().unwrap();
        if state.0 {
            state.1 = true;
            build_block.1.notify_all();
            while state.0 {
                state = build_block.1.wait(state).unwrap();
            }
        }
        build_next.load(Ordering::Acquire)
    });
    let standin = 0x7E57_C150usize;
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());

    next.store(replacement_raw, Ordering::Release);
    block.0.lock().unwrap().0 = true;
    let rebuilding = pending.build.clone();
    let thread = std::thread::spawn(move || rebuild_once(&rebuilding));
    {
        let mut state = block.0.lock().unwrap();
        while !state.1 {
            state = block.1.wait(state).unwrap();
        }
    }
    let old_raw = released(standin);
    release(old_raw);
    {
        let mut state = block.0.lock().unwrap();
        state.0 = false;
        block.1.notify_all();
    }
    assert_eq!(thread.join().unwrap(), Some(RebuildResult::Abandoned));
    assert_eq!(pending.build.real.load(Ordering::Acquire), 0);
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 0, "an abandoned new raw leaked");
    drop(pending);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn async_rebuild_requests_coalesce_without_running_on_the_requester() {
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        0
    });
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe)));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    let q = BuildQueue::new();

    assert_eq!(request_rebuild_on(build.clone(), &q), RebuildRequest::Queued);
    assert_eq!(request_rebuild_on(build.clone(), &q), RebuildRequest::Coalesced);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "requesting performed driver work");
    assert!(q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(build.recipe.as_ref().unwrap().0.rebuild.lock().unwrap().completed, 1);
}

#[test]
fn async_rebuild_released_before_start_does_not_run_or_resurrect() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        first_raw
    });
    let standin = 0x7E57_C151usize;
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    let q = BuildQueue::new();
    assert_eq!(request_rebuild_on(pending.build.clone(), &q), RebuildRequest::Queued);

    let current = released(standin);
    release(current);
    assert!(q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(calls.load(Ordering::Relaxed), 1, "orphaned queued request ran its recipe");
    assert_eq!(pending.build.real.load(Ordering::Acquire), 0, "queued work resurrected a released build");
    drop(pending);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn async_rebuild_failure_keeps_current_generation() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    next.store(0, Ordering::Release);
    let q = BuildQueue::new();

    assert_eq!(request_rebuild_on(build.clone(), &q), RebuildRequest::Queued);
    assert!(q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(build.real.load(Ordering::Acquire), first_raw);
    assert_eq!(recipe.pin_with_residency(first_raw).0.unwrap().id(), 1);

    let final_raw = build.real.swap(0, Ordering::AcqRel);
    drop(build);
    drop(recipe);
    release(final_raw);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn async_rebuild_released_while_worker_runs_abandons_replacement() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let block = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let build_block = block.clone();
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || {
        if build_next.load(Ordering::Acquire) == replacement_raw {
            let mut state = build_block.0.lock().unwrap();
            state.0 = true;
            build_block.1.notify_all();
            while !state.1 { state = build_block.1.wait(state).unwrap(); }
        }
        build_next.load(Ordering::Acquire)
    });
    let standin = 0x7E57_C152usize;
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    next.store(replacement_raw, Ordering::Release);
    let q = Arc::new(BuildQueue::new());
    assert_eq!(request_rebuild_on(pending.build.clone(), &q), RebuildRequest::Queued);
    let worker_q = q.clone();
    let worker = std::thread::spawn(move || worker_q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    {
        let mut state = block.0.lock().unwrap();
        while !state.0 { state = block.1.wait(state).unwrap(); }
    }
    let old = released(standin);
    release(old);
    block.0.lock().unwrap().1 = true;
    block.1.notify_all();
    assert!(worker.join().unwrap());
    assert_eq!(pending.build.real.load(Ordering::Acquire), 0);
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 0);
    drop(pending);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn async_rehydrate_coalesces_stays_unbuilt_until_worker_publication() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let standin = 0x7E57_C157usize;
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        build_next.load(Ordering::Acquire)
    });
    submit_recipe_keyed(standin, true, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    assert!(!pending.build.sent.swap(true, Ordering::AcqRel));
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    let q = BuildQueue::new();
    assert_eq!(request_rehydrate_on(pending.build.clone(), &q), RehydrateRequest::Resident);
    assert_eq!(try_evict_current(&pending.build), EvictResult::Evicted { generation: 1 });
    next.store(replacement_raw, Ordering::Release);

    assert_eq!(request_rehydrate_on(pending.build.clone(), &q), RehydrateRequest::Queued);
    assert_eq!(request_rehydrate_on(pending.build.clone(), &q), RehydrateRequest::Coalesced);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "requester performed driver work");
    let ((chosen, unbuilt), pin) = resolve_wait_bound_and_pin(standin);
    assert_eq!((chosen, unbuilt), (standin, true));
    assert!(pin.is_none());

    assert!(q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(pending.build.real.load(Ordering::Acquire), replacement_raw);
    assert_eq!(pending.build.recipe.as_ref().unwrap().0.generation.lock().unwrap().residency, Residency::Resident);
    let ((chosen, unbuilt), pin) = resolve_wait_bound_and_pin(standin);
    assert_eq!((chosen, unbuilt), (replacement_raw, false));
    drop(pin);

    let final_raw = released(standin);
    release(final_raw);
    drop(pending);
    assert_eq!((first.refs.load(Ordering::Relaxed), replacement.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn refused_cancelled_and_failed_rehydrate_remain_retryable() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let next = Arc::new(AtomicUsize::new(first_raw));
    let build_next = next.clone();
    let recipe = Recipe::new(move || build_next.load(Ordering::Acquire));
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let initial = build.job.lock().unwrap().take().unwrap();
    complete(&build, initial());
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });

    let refused = BuildQueue::new();
    refused.shutdown();
    assert_eq!(request_rehydrate_on(build.clone(), &refused), RehydrateRequest::Unavailable);
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Evicted);
    let cancelled = BuildQueue::new();
    assert_eq!(request_rehydrate_on(build.clone(), &cancelled), RehydrateRequest::Queued);
    cancelled.shutdown();
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Evicted);

    next.store(0, Ordering::Release);
    let failed = BuildQueue::new();
    assert_eq!(request_rehydrate_on(build.clone(), &failed), RehydrateRequest::Queued);
    assert!(failed.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Failed);
    next.store(replacement_raw, Ordering::Release);
    let retry = BuildQueue::new();
    assert_eq!(request_rehydrate_on(build.clone(), &retry), RehydrateRequest::Queued);
    assert!(retry.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(build.real.load(Ordering::Acquire), replacement_raw);

    let final_raw = build.real.swap(0, Ordering::AcqRel);
    drop(build);
    drop(recipe);
    release(final_raw);
    assert_eq!((first.refs.load(Ordering::Relaxed), replacement.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn completed_rehydrate_guard_cannot_cancel_a_newer_turn() {
    let recipe = Recipe::new(|| 0);
    recipe.mark_failed();
    let first_turn = recipe.reserve_rehydrate().unwrap();
    let old = RehydrateReservation { recipe: recipe.clone(), turn: first_turn };
    recipe.finish_rebuild(RebuildResult::Failed);

    let second_turn = recipe.reserve_rehydrate().unwrap();
    let new = RehydrateReservation { recipe: recipe.clone(), turn: second_turn };
    assert_eq!((first_turn, second_turn), (0, 1));
    drop(old);
    {
        let state = recipe.0.rebuild.lock().unwrap();
        assert!(state.active, "old guard cancelled the newer reservation");
        assert_eq!(state.completed, second_turn);
    }
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Rebuilding);

    drop(new);
    let state = recipe.0.rebuild.lock().unwrap();
    assert!(!state.active);
    assert_eq!(state.completed, second_turn + 1);
    drop(state);
    assert_eq!(recipe.0.generation.lock().unwrap().residency, Residency::Failed);
}

#[test]
fn rehydrate_released_before_worker_does_not_run_or_resurrect() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let standin = 0x7E57_C158usize;
    let recipe = Recipe::new(move || {
        build_calls.fetch_add(1, Ordering::Relaxed);
        first_raw
    });
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    assert_eq!(try_evict_current(&pending.build), EvictResult::Evicted { generation: 1 });
    let q = BuildQueue::new();
    assert_eq!(request_rehydrate_on(pending.build.clone(), &q), RehydrateRequest::Queued);

    assert_eq!(released(standin), 0);
    assert!(q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    assert_eq!(calls.load(Ordering::Relaxed), 1, "released rehydration ran its recipe");
    assert_eq!(pending.build.real.load(Ordering::Acquire), 0);
    drop(pending);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn rehydrate_released_during_worker_abandons_new_raw() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let first_raw = &mut first as *mut RebuildFakePso as usize;
    let replacement_raw = &mut replacement as *mut RebuildFakePso as usize;
    let calls = Arc::new(AtomicUsize::new(0));
    let build_calls = calls.clone();
    let block = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let build_block = block.clone();
    let recipe = Recipe::new(move || {
        if build_calls.fetch_add(1, Ordering::Relaxed) != 0 {
            let mut state = build_block.0.lock().unwrap();
            state.0 = true;
            build_block.1.notify_all();
            while !state.1 { state = build_block.1.wait(state).unwrap(); }
            replacement_raw
        } else {
            first_raw
        }
    });
    let standin = 0x7E57_C159usize;
    submit_recipe_keyed(standin, false, recipe, false, 0, None);
    let pending = entry(standin).unwrap();
    let initial = pending.build.job.lock().unwrap().take().unwrap();
    complete(&pending.build, initial());
    assert_eq!(try_evict_current(&pending.build), EvictResult::Evicted { generation: 1 });
    let q = Arc::new(BuildQueue::new());
    assert_eq!(request_rehydrate_on(pending.build.clone(), &q), RehydrateRequest::Queued);
    let worker_q = q.clone();
    let worker = std::thread::spawn(move || worker_q.try_run_one_between(Priority::Speculative, Priority::Speculative));
    {
        let mut state = block.0.lock().unwrap();
        while !state.0 { state = block.1.wait(state).unwrap(); }
    }
    assert_eq!(released(standin), 0);
    block.0.lock().unwrap().1 = true;
    block.1.notify_all();
    assert!(worker.join().unwrap());
    assert_eq!(pending.build.real.load(Ordering::Acquire), 0);
    assert_eq!(replacement.refs.load(Ordering::Relaxed), 0);
    drop(pending);
    assert_eq!(first.refs.load(Ordering::Relaxed), 0);
}

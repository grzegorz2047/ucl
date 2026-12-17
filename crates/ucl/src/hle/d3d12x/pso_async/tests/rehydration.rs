use super::*;

fn receipt_evicted(build: &Arc<Build>, id: u64) -> EvictedBuildToken {
    EvictedBuildLedger::<1>::new(id + 100).unwrap()
        .reserve(build, ledger_native(id)).unwrap().arm_detach().unwrap()
}

fn coordinated_evicted<const E: usize, const R: usize>(
    coordinator: &RestorationCoordinator<E, R>, build: &Arc<Build>, id: u64,
) -> EvictedBuildToken {
    coordinator.reserve_eviction(build, ledger_native(id)).unwrap().arm_detach().unwrap()
}

#[test]
fn rehydrate_receipts_separate_request_from_completion() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 20);
    let registry = RehydrateReceiptRegistry::<3>::new().unwrap();
    let (request, refused) = registry.reserve(&evicted).unwrap().refused().unwrap();
    assert_eq!(request, RehydrateRequestReceipt::Refused);
    assert_eq!(registry.records(3)[0].state, RehydrateCompletion::Refused); assert!(registry.retire(&refused));
    let (request, queued) = registry.reserve(&evicted).unwrap()
        .accepted(RehydratePriority::Background).unwrap();
    assert_eq!(request, RehydrateRequestReceipt::Queued { priority: RehydratePriority::Background });
    let queued_token = queued.token.clone();
    assert_eq!(registry.records(3)[0].state, RehydrateCompletion::Queued,
        "queue acceptance was treated as successful completion");
    assert!(registry.promote(&queued_token));
    assert_eq!(registry.records(3)[0].priority, RehydratePriority::Foreground);
    drop(queued);
    assert_eq!(registry.records(3)[0].state, RehydrateCompletion::Cancelled);
}

#[test]
fn rehydrate_receipts_large_capacity_stays_off_the_caller_stack() {
    assert!(std::mem::size_of::<RehydrateReceiptRegistry<1024>>() < 4096);
    let registry = RehydrateReceiptRegistry::<1024>::new().unwrap();
    assert_eq!(registry.inner.lock().unwrap().slots.len(), 1024);
}

#[test]
fn rehydrate_receipts_report_panic_failure_and_release() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 21);
    let registry = RehydrateReceiptRegistry::<4>::new().unwrap();
    let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (_, _queued) = registry.reserve(&evicted).unwrap()
            .accepted(RehydratePriority::Foreground).unwrap();
        panic!("queued build panic");
    }));
    assert!(panic_result.is_err()); assert_eq!(registry.records(4)[0].state, RehydrateCompletion::Panicked);
    let (_, failed) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    assert!(failed.complete(RehydrateCompletion::BuildFailed));
    let (_, released) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    assert!(released.complete(RehydrateCompletion::Released));
}

#[test]
fn rehydrate_receipts_reject_duplicate_stale_and_release_races() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 23);
    let registry = RehydrateReceiptRegistry::<1>::new().unwrap();
    let reservation = registry.reserve(&evicted).unwrap();
    assert!(!registry.publish(&reservation.token, RehydrateCompletion::BuildFailed),
        "a completion published before queue acceptance");
    let (_, success) = reservation.accepted(RehydratePriority::Background).unwrap();
    let old = success.token.clone();
    assert!(!registry.publish(&old, RehydrateCompletion::Succeeded { replacement: evicted.native }),
        "the evicted native generation was reported as its own replacement");
    assert!(success.complete(RehydrateCompletion::BuildFailed));
    assert!(!registry.publish(&old, RehydrateCompletion::BuildFailed), "a duplicate completion mutated state");
    assert!(registry.retire(&old));
    let (_, racing) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    let current = racing.token.clone();
    assert_ne!(old.attempt_generation, current.attempt_generation);
    assert!(!registry.publish(&old, RehydrateCompletion::Panicked), "a stale attempt mutated its replacement");
    let replacement_build = ledger_build();
    let mut reused = current.clone();
    reused.evicted.build = Arc::downgrade(&replacement_build);
    assert!(!registry.publish(&reused, RehydrateCompletion::BuildFailed),
        "a different build allocation completed the current attempt");
    assert!(registry.publish(&current, RehydrateCompletion::Released));
    assert!(!racing.complete(RehydrateCompletion::Succeeded { replacement: ledger_native(25) }),
        "success won after release completed the attempt");
    assert_eq!(registry.records(1)[0].state, RehydrateCompletion::Released);
}

#[test]
fn rehydrate_success_requires_exact_current_build_generation_and_liveness() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let job = build.job.lock().unwrap().take().unwrap(); complete(&build, job());
    let replacement = recipe.pin_with_residency(raw).0.unwrap(); let evicted = receipt_evicted(&build, 27);
    let registry = RehydrateReceiptRegistry::<1>::new().unwrap();
    let (_, success) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    assert!(success.replacement(&ledger_build(), &replacement).is_none(), "another build proved replacement");
    assert!(!registry.publish(&success.token, RehydrateCompletion::Succeeded { replacement: ledger_native(99) }),
        "a forged native identity bypassed replacement proof");
    let mut foreign = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) }; let foreign_raw = &mut foreign as *mut RebuildFakePso as usize;
    let foreign_recipe = Recipe::new(move || foreign_raw);
    let foreign_build = Arc::new(Build::new_keyed(foreign_recipe.initial_job(), false, None, Some(foreign_recipe.clone())));
    let foreign_job = foreign_build.job.lock().unwrap().take().unwrap(); complete(&foreign_build, foreign_job());
    let foreign_pin = foreign_recipe.pin_with_residency(foreign_raw).0.unwrap();
    assert!(rehydrate_success::Proof::published(&success.token, &build, &recipe, &foreign_pin).is_none(),
        "same-number generation from another recipe proved success");
    let proof = success.replacement(&build, &replacement).unwrap(); let token = success.token.clone();
    let mut newer_native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let newer_raw = &mut newer_native as *mut RebuildFakePso as usize;
    let (newer, replaced) = recipe.publish(newer_raw); let old_raw = build.real.swap(newer_raw, Ordering::AcqRel);
    release(old_raw); drop(replaced);
    assert!(rehydrate_success::Proof::published(&success.token, &build, &recipe, &replacement).is_none(),
        "an older generation was relabeled as the published replacement");
    assert!(!success.complete_success(proof), "generation A completed after B became current");
    assert_eq!(registry.records(1)[0].state, RehydrateCompletion::Cancelled); assert!(registry.retire(&token));
    let (_, success) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    let proof = success.replacement(&build, &newer).unwrap(); let token = success.token.clone();
    assert!(success.complete_success(proof));
    assert_eq!(registry.records(1)[0].state,
        RehydrateCompletion::Succeeded { replacement: newer.ledger_identity() });
    assert!(registry.retire(&token));
    let (_, expired) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    let proof = expired.replacement(&build, &newer).unwrap();
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(build); release(raw_owner);
    assert!(expired.complete_success(proof));
    assert_eq!(registry.records(1)[0].state, RehydrateCompletion::Released);
    drop(replacement); drop(newer); drop(recipe); assert_eq!(native.refs.load(Ordering::Relaxed), 0);
    assert_eq!(newer_native.refs.load(Ordering::Relaxed), 0);
    let foreign_owner = foreign_build.real.swap(0, Ordering::AcqRel); drop(foreign_pin); drop(foreign_build);
    release(foreign_owner); drop(foreign_recipe);
    assert_eq!(foreign.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn rehydrate_guard_drop_resolves_expired_build_as_released() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 28);
    let registry = RehydrateReceiptRegistry::<1>::new().unwrap();
    let (_, queued) = registry.reserve(&evicted).unwrap().accepted(RehydratePriority::Background).unwrap();
    drop(build);
    drop(queued);
    assert_eq!(registry.records(1)[0].state, RehydrateCompletion::Released);
}

#[test]
fn rehydrate_receipt_capacity_and_counters_fail_before_queue() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 26);
    let registry = RehydrateReceiptRegistry::<1>::new().unwrap();
    let reservation = registry.reserve(&evicted).unwrap();
    assert!(registry.reserve(&evicted).is_none());
    drop(reservation); assert!(registry.records(1).is_empty());
    registry.inner.lock().unwrap().serial = u64::MAX;
    assert!(registry.reserve(&evicted).is_none());
    assert!(registry.inner.lock().unwrap().exhausted);
    let generation = RehydrateReceiptRegistry::<1>::new().unwrap();
    generation.inner.lock().unwrap().slots[0].generation = u64::MAX;
    assert!(generation.reserve(&evicted).is_none());
    assert!(generation.inner.lock().unwrap().exhausted);
}

#[test]
fn restoration_coordinator_refusal_and_full_ledger_retry() {
    let coordinator = RestorationCoordinator::<1, 2>::new(301).unwrap();
    let build = ledger_build();
    let reserved = coordinator.reserve_eviction(&build, ledger_native(40)).unwrap();
    assert!(coordinator.reserve_eviction(&ledger_build(), ledger_native(41)).is_none());
    drop(reserved);
    let evicted = coordinated_evicted(&coordinator, &build, 40);
    assert!(coordinator.refuse_rehydrate(&evicted));
    assert_eq!(coordinator.reconcile(2), 1);
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
    assert!(coordinator.retries(1)[0].token.exact(&evicted));
}

#[test]
fn installed_eviction_is_visible_before_detach_commit() {
    let coordinator = RestorationCoordinator::<1, 1>::new(308).unwrap();
    let build = ledger_build();
    let installed = coordinator.install_eviction(&build, ledger_native(50)).unwrap();
    let visible = build.eviction_token().expect("armed eviction was not installed");
    assert!(visible.exact(installed.token()));
    assert_eq!(coordinator.evicted.state(&visible), Some(EvictedBuildState::Evicted));

    let committed = installed.commit();
    assert!(build.eviction_token().is_some_and(|token| token.exact(&committed)));
    assert!(build.clear_eviction_token(&committed));
    assert!(coordinator.evicted.finish(&committed, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&committed));
}

#[test]
fn failed_eviction_revalidation_clears_and_retires_installation() {
    let coordinator = RestorationCoordinator::<1, 1>::new(309).unwrap();
    let build = ledger_build();
    {
        let installed = coordinator.install_eviction(&build, ledger_native(51)).unwrap();
        assert!(build.eviction_token().is_some_and(|token| token.exact(installed.token())));
        // A future eviction path drops the guard when exact generation revalidation fails.
    }
    assert!(build.eviction_token().is_none());
    assert!(coordinator.evicted.records(1).is_empty());
}

#[test]
fn stale_eviction_token_cannot_clear_reused_installation() {
    let coordinator = RestorationCoordinator::<1, 1>::new(310).unwrap();
    let build = ledger_build();
    let first = coordinator.install_eviction(&build, ledger_native(52)).unwrap().commit();
    assert!(build.clear_eviction_token(&first));
    assert!(coordinator.evicted.finish(&first, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&first));

    let second = coordinator.install_eviction(&build, ledger_native(53)).unwrap().commit();
    assert_eq!(first.slot, second.slot);
    assert_ne!(first.slot_generation, second.slot_generation);
    assert!(!build.clear_eviction_token(&first));
    assert!(build.eviction_token().is_some_and(|token| token.exact(&second)));
    assert!(build.clear_eviction_token(&second));
    assert!(coordinator.evicted.finish(&second, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&second));
}

#[test]
fn rehydrate_registry_atomically_returns_existing_before_readiness() {
    let build = ledger_build(); let evicted = receipt_evicted(&build, 49);
    let registry = RehydrateReceiptRegistry::<2>::new().unwrap();
    let reservation = match registry.reserve_unique(&evicted, true) {
        Ok(Some(reservation)) => reservation, _ => panic!("initial unique reservation failed"),
    };
    let existing = match registry.reserve_unique(&evicted, true) {
        Err(existing) => existing, _ => panic!("duplicate reservation was admitted"),
    };
    assert!(existing.token.evicted.exact(&evicted));
    assert!(matches!(registry.reserve_unique(&evicted, false), Err(existing)
        if existing.token.evicted.exact(&evicted)));
    drop(reservation);
    assert!(matches!(registry.reserve_unique(&evicted, false), Ok(None)));
}

#[test]
fn restoration_coordinator_maps_failures_and_foreground_deduplicates() {
    let coordinator = RestorationCoordinator::<1, 2>::new(302).unwrap();
    let build = ledger_build(); let evicted = coordinated_evicted(&coordinator, &build, 42);
    let queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
        RestorationQueue::Queued(queued) => queued, _ => panic!("first request was not queued"),
    };
    assert!(matches!(coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, false),
        Some(RestorationQueue::Existing)), "backoff hid an already-live attempt");
    assert!(matches!(coordinator.queue_rehydrate(&evicted, RehydratePriority::Foreground, false),
        Some(RestorationQueue::Promoted)));
    assert!(matches!(coordinator.queue_rehydrate(&evicted, RehydratePriority::Foreground, false),
        Some(RestorationQueue::Existing)));
    assert_eq!(coordinator.receipts.records(2).len(), 1);
    assert_eq!(coordinator.receipts.records(2)[0].priority, RehydratePriority::Foreground);
    drop(queued); assert_eq!(coordinator.reconcile(2), 1);
    assert!(coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, false).is_none());
    for completion in [RehydrateCompletion::Panicked, RehydrateCompletion::BuildFailed] {
        let queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
            RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
        };
        assert!(queued.complete(completion)); assert_eq!(coordinator.reconcile(2), 1);
        assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
    }
    let panic_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Foreground, false).unwrap() {
            RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
        };
        panic!("restoration worker panic");
    }));
    assert!(panic_result.is_err()); assert_eq!(coordinator.reconcile(2), 1);
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
}

#[test]
fn restoration_coordinator_atomically_deduplicates_concurrent_queues() {
    let coordinator = RestorationCoordinator::<1, 2>::new(306).unwrap();
    let build = ledger_build(); let evicted = coordinated_evicted(&coordinator, &build, 47);
    let barrier = std::sync::Barrier::new(3);
    let queued = AtomicUsize::new(0);
    let existing = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                barrier.wait();
                match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
                    RestorationQueue::Queued(receipt) => {
                        queued.fetch_add(1, Ordering::Relaxed);
                        assert!(receipt.complete(RehydrateCompletion::BuildFailed));
                    }
                    RestorationQueue::Existing => { existing.fetch_add(1, Ordering::Relaxed); }
                    RestorationQueue::Promoted => panic!("background request promoted"),
                }
            });
        }
        barrier.wait();
    });
    assert_eq!((queued.load(Ordering::Relaxed), existing.load(Ordering::Relaxed)), (1, 1));
    assert_eq!(coordinator.receipts.records(2).len(), 1);
    assert_eq!(coordinator.reconcile(2), 1);
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
}

#[test]
fn restoration_coordinator_atomically_orders_queue_against_refusal() {
    let coordinator = RestorationCoordinator::<1, 2>::new(307).unwrap();
    let build = ledger_build(); let evicted = coordinated_evicted(&coordinator, &build, 48);
    let barrier = std::sync::Barrier::new(3);
    let admitted = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            barrier.wait();
            match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
                RestorationQueue::Queued(receipt) => {
                    admitted.fetch_add(1, Ordering::Relaxed);
                    assert!(receipt.complete(RehydrateCompletion::BuildFailed));
                }
                RestorationQueue::Existing => {}
                RestorationQueue::Promoted => unreachable!(),
            }
        });
        scope.spawn(|| {
            barrier.wait();
            if coordinator.refuse_rehydrate(&evicted) {
                admitted.fetch_add(1, Ordering::Relaxed);
            }
        });
        barrier.wait();
    });
    assert_eq!(admitted.load(Ordering::Relaxed), 1);
    assert_eq!(coordinator.receipts.records(2).len(), 1);
    assert_eq!(coordinator.reconcile(2), 1);
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::Evicted));
}

#[test]
fn restoration_coordinator_release_race_is_terminal_and_idempotent() {
    let coordinator = RestorationCoordinator::<1, 1>::new(303).unwrap();
    let build = ledger_build(); let evicted = coordinated_evicted(&coordinator, &build, 43);
    let queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
        RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
    };
    drop(build); drop(queued);
    assert_eq!(coordinator.reconcile(1), 1);
    assert_eq!(coordinator.evicted.state(&evicted), None);
    assert_eq!(coordinator.reconcile(1), 0);
    assert!(coordinator.retries(1).is_empty());
}

#[test]
fn restoration_coordinator_release_clears_installation_and_reuses_capacity() {
    let coordinator = RestorationCoordinator::<1, 1>::new(303).unwrap();
    let build = ledger_build();
    let evicted = coordinator.install_eviction(&build, ledger_native(43)).unwrap().commit();
    let queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Background, true).unwrap() {
        RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
    };
    assert!(queued.complete(RehydrateCompletion::Released));
    assert_eq!(coordinator.reconcile(1), 1);
    assert!(build.eviction_token().is_none());
    assert_eq!(coordinator.evicted.state(&evicted), None);
    drop(coordinator.install_eviction(&build, ledger_native(44)).expect("terminal slot was not reusable"));
    assert_eq!(coordinator.reconcile(1), 0);
    assert!(coordinator.retries(1).is_empty());
}

#[test]
fn restoration_coordinator_stale_terminal_cannot_clear_reused_installation() {
    let coordinator = RestorationCoordinator::<1, 1>::new(305).unwrap();
    let build = ledger_build();
    let first = coordinator.install_eviction(&build, ledger_native(45)).unwrap().commit();
    let queued = match coordinator.queue_rehydrate(&first, RehydratePriority::Background, true).unwrap() {
        RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
    };
    assert!(queued.complete(RehydrateCompletion::Released));
    assert_eq!(coordinator.reconcile(1), 1);
    let second = coordinator.install_eviction(&build, ledger_native(46)).unwrap().commit();
    assert_eq!(first.slot, second.slot);
    assert_ne!(first.slot_generation, second.slot_generation);
    assert!(coordinator.receipts.reserve(&first).unwrap().refused().is_some());
    assert_eq!(coordinator.reconcile(1), 1);
    assert_eq!(coordinator.evicted.state(&second), Some(EvictedBuildState::Evicted),
        "a stale receipt poisoned a reused eviction slot");
    assert!(build.eviction_token().is_some_and(|token| token.exact(&second)),
        "a stale terminal receipt cleared the replacement installation");
    assert!(build.clear_eviction_token(&second));
    assert!(coordinator.evicted.finish(&second, EvictedBuildState::Poisoned));
    assert!(coordinator.evicted.retire(&second));
    assert_eq!(coordinator.reconcile(1), 0);
}

#[test]
fn restoration_coordinator_exact_success_restores_after_receipt() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let mut native = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let raw = &mut native as *mut RebuildFakePso as usize;
    let recipe = Recipe::new(move || raw);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe.clone())));
    let job = build.job.lock().unwrap().take().unwrap(); complete(&build, job());
    let replacement = recipe.pin_with_residency(raw).0.unwrap();
    let coordinator = RestorationCoordinator::<1, 1>::new(304).unwrap();
    let evicted = coordinator.install_eviction(&build, ledger_native(44)).unwrap().commit();
    let queued = match coordinator.queue_rehydrate(&evicted, RehydratePriority::Foreground, false).unwrap() {
        RestorationQueue::Queued(queued) => queued, _ => unreachable!(),
    };
    let proof = queued.replacement(&build, &replacement).unwrap();
    assert!(queued.complete_success(proof));
    assert_eq!(coordinator.evicted.state(&evicted), Some(EvictedBuildState::RehydrateQueued));
    assert_eq!(coordinator.reconcile(1), 1);
    assert!(build.eviction_token().is_none());
    assert_eq!(coordinator.evicted.state(&evicted), None);
    drop(coordinator.install_eviction(&build, ledger_native(45)).expect("restored slot was not reusable"));
    assert_eq!(coordinator.reconcile(1), 0);
    let raw_owner = build.real.swap(0, Ordering::AcqRel);
    drop(build); release(raw_owner); drop(replacement); drop(recipe);
    assert_eq!(native.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn exact_restoration_promotes_without_inline_work_and_transfers_its_pin() {
    let vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_fake_release as usize];
    let replacement_vtable = [0usize, rebuild_fake_add_ref as usize, rebuild_reenter_release as usize];
    let mut first = RebuildFakePso { vtable: vtable.as_ptr(), refs: AtomicUsize::new(1) };
    let mut replacement = RebuildFakePso { vtable: replacement_vtable.as_ptr(), refs: AtomicUsize::new(1) };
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
    let first_pin = recipe.pin_with_residency(first_raw).0.unwrap();
    let pressure_stats = Arc::new(PipelinePressureCounters::default());
    let coordinator = RestorationCoordinator::<2, 2>::new_with_pressure_stats(
        401, Some(pressure_stats.clone()),
    ).unwrap();
    let evicted = coordinator.reserve_eviction(&build, first_pin.ledger_identity()).unwrap().arm_detach().unwrap();
    drop(first_pin);
    assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 1 });
    next.store(replacement_raw, Ordering::Release);
    let (captured_tx, captured_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    *coordinator.captured.lock().unwrap() = Some(Box::new(move || {
        captured_tx.send(()).unwrap(); continue_rx.recv().unwrap();
    }));

    let q = BuildQueue::new();
    let background = coordinator.request_exact_on(&evicted, RehydratePriority::Background, &q).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 1, "request ran driver work inline");
    let foreground = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &q).unwrap();
    assert!(background.token().exact(foreground.token()), "foreground demand did not coalesce exactly");
    assert!(!q.try_run_one_between(Priority::Speculative, Priority::Preload));
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        captured_rx.recv().unwrap();
        assert_eq!(try_evict_current(&build), EvictResult::Evicted { generation: 2 });
        continue_tx.send(()).unwrap();
        assert!(worker.join().unwrap());
    });
    let pin = foreground.wait_and_take_pin().unwrap();
    assert_eq!((pin.raw(), pin.id(), calls.load(Ordering::Relaxed)), (replacement_raw, 2, 2));
    assert_eq!(pin.raw(), replacement_raw, "a second detach invalidated the handed-off generation");
    drop(background.wait_and_take_pin().unwrap());

    drop(background); drop(foreground); drop(pin);
    RESTORE_REENTER_ATTEMPTS.with(|address| address.set(&coordinator.attempts as *const _ as usize));
    assert_eq!(coordinator.reconcile(2), 1);
    assert_eq!(pressure_stats.snapshot(), PipelinePressureStats {
        restoration_attempts: 1,
        restoration_succeeded: 1,
        ..Default::default()
    }, "foreground promotion counted a duplicate restoration attempt or outcome");
    RESTORE_REENTER_ATTEMPTS.with(|address| address.set(0));
    drop(coordinator); drop(build); drop(recipe);
    assert_eq!((first.refs.load(Ordering::Relaxed), replacement.refs.load(Ordering::Relaxed)), (0, 0));
}

#[test]
fn exact_restoration_tickets_report_every_terminal_and_do_not_reuse_attempts() {
    let recipe = Recipe::new(|| 0);
    let build = Arc::new(Build::new_keyed(recipe.initial_job(), false, None, Some(recipe)));
    let initial = build.job.lock().unwrap().take().unwrap(); complete(&build, initial());
    let pressure_stats = Arc::new(PipelinePressureCounters::default());
    let coordinator = RestorationCoordinator::<1, 1>::new_with_pressure_stats(
        402, Some(pressure_stats.clone()),
    ).unwrap();
    let evicted = coordinated_evicted(&coordinator, &build, 60);

    let refused = BuildQueue::new(); refused.shutdown();
    let refused = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &refused).unwrap();
    assert!(matches!(refused.wait_and_take_pin(), Err(RehydrateCompletion::Refused))); assert_eq!(coordinator.reconcile(1), 1);
    let cancelled = BuildQueue::new();
    let first = coordinator.request_exact_on(&evicted, RehydratePriority::Background, &cancelled).unwrap();
    let first_token = first.token().clone(); cancelled.shutdown();
    assert!(matches!(first.wait_and_take_pin(), Err(RehydrateCompletion::Cancelled))); assert_eq!(coordinator.reconcile(1), 1);
    let failed = BuildQueue::new();
    let second = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &failed).unwrap();
    assert!(!first_token.exact(second.token())); assert!(failed.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert!(matches!(second.wait_and_take_pin(), Err(RehydrateCompletion::BuildFailed))); assert_eq!(coordinator.reconcile(1), 1);
    *coordinator.before_rebuild.lock().unwrap() = Some(Box::new(|| panic!("restoration panic")));
    let panicked = BuildQueue::new();
    let panic_ticket = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &panicked).unwrap();
    assert!(panicked.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert_eq!(coordinator.reconcile(1), 1, "an unwaited panic was not reconciled");
    assert!(matches!(panic_ticket.wait_and_take_pin(), Err(RehydrateCompletion::Panicked)));
    let retry_q = BuildQueue::new();
    let retry = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &retry_q).unwrap();
    assert!(retry_q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert!(matches!(retry.wait_and_take_pin(), Err(RehydrateCompletion::BuildFailed))); assert_eq!(coordinator.reconcile(1), 1);
    let released_q = BuildQueue::new();
    let released = coordinator.request_exact_on(&evicted, RehydratePriority::Foreground, &released_q).unwrap();
    build.owners.store(0, Ordering::Release);
    assert!(released_q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
    assert!(matches!(released.wait_and_take_pin(), Err(RehydrateCompletion::Released))); assert_eq!(coordinator.reconcile(1), 1);
    assert_eq!(pressure_stats.snapshot(), PipelinePressureStats {
        restoration_attempts: 6,
        restoration_failed: 6,
        ..Default::default()
    }, "terminal restoration attempts were missed or counted more than once");
}

use super::*;

#[test]
fn evicted_ledger_reserves_before_detach_and_stays_bounded() {
    let ledger = EvictedBuildLedger::<2>::new(7).unwrap();
    let builds = [ledger_build(), ledger_build(), ledger_build()];
    drop(ledger.reserve(&builds[0], ledger_native(1)).unwrap());
    assert!(ledger.records(2).is_empty(), "a pre-detach reservation drop stayed live");

    let first = ledger.reserve(&builds[0], ledger_native(1)).unwrap().arm_detach().unwrap();
    let second = ledger.reserve(&builds[1], ledger_native(2)).unwrap().arm_detach().unwrap();
    assert!(ledger.reserve(&builds[2], ledger_native(3)).is_none(), "a full ledger admitted a detach");
    assert_eq!(ledger.records(1).len(), 1, "enumeration ignored its bound");
    let failed = first.clone();
    drop(first);
    assert_eq!(ledger.records(2).len(), 2, "dropping an armed token erased detached state");
    assert!(ledger.finish(&failed, EvictedBuildState::Poisoned));
    assert_eq!(ledger.records(2)[0].state, EvictedBuildState::Poisoned);
    assert!(ledger.finish(&second, EvictedBuildState::Released));
}

#[test]
fn evicted_ledger_large_capacity_stays_off_the_caller_stack() {
    assert!(std::mem::size_of::<EvictedBuildLedger<1024>>() < 4096);
    let ledger = EvictedBuildLedger::<1024>::new(8).unwrap();
    assert_eq!(ledger.inner.lock().unwrap().slots.len(), 1024);
}

#[test]
fn evicted_ledger_instance_identity_prevents_cross_ledger_mutation() {
    let first = EvictedBuildLedger::<1>::new(7).unwrap();
    let second = EvictedBuildLedger::<1>::new(7).unwrap();
    let build = ledger_build();
    let native = ledger_native(3);
    let first_token = first.reserve(&build, native).unwrap().arm_detach().unwrap();
    let second_token = second.reserve(&build, native).unwrap().arm_detach().unwrap();
    assert_ne!(first_token.ledger_instance, second_token.ledger_instance);
    assert!(!second.rehydrate_queued(&first_token), "a token crossed identical caller generations");
    assert_eq!(second.records(1)[0].state, EvictedBuildState::Evicted);
    assert!(second.rehydrate_queued(&second_token));
}

#[test]
fn evicted_ledger_rejects_stale_identity_and_out_of_order_terminal() {
    let ledger = EvictedBuildLedger::<1>::new(9).unwrap();
    let first_build = ledger_build();
    let first = ledger.reserve(&first_build, ledger_native(4)).unwrap().arm_detach().unwrap();
    let mut wrong_native = first.clone();
    wrong_native.native = ledger_native(5);
    assert!(!ledger.rehydrate_queued(&wrong_native));
    let mut wrong_ledger = first.clone();
    wrong_ledger.ledger_generation += 1;
    assert!(!ledger.rehydrate_queued(&wrong_ledger));
    assert!(!ledger.finish(&first, EvictedBuildState::Restored),
        "an evicted build was restored before rehydration queued");
    assert!(ledger.rehydrate_queued(&first));
    assert!(ledger.finish(&first, EvictedBuildState::Restored));
    assert!(!ledger.finish(&first, EvictedBuildState::Released), "a terminal state changed out of order");
    assert!(ledger.retire(&first));

    let second_build = ledger_build();
    let second = ledger.reserve(&second_build, ledger_native(5)).unwrap().arm_detach().unwrap();
    assert_eq!(first.slot, second.slot);
    assert_ne!(first.slot_generation, second.slot_generation);
    assert!(!ledger.finish(&first, EvictedBuildState::Poisoned), "a stale token mutated a reused slot");
    assert_eq!(ledger.records(1)[0].state, EvictedBuildState::Evicted);
    assert!(ledger.rehydrate_queued(&second));
    assert!(ledger.finish(&second, EvictedBuildState::Poisoned));
    assert!(ledger.retire(&second));

    let third = ledger.reserve(&second_build, ledger_native(6)).unwrap().arm_detach().unwrap();
    assert!(ledger.rehydrate_queued(&third));
    assert!(ledger.finish(&third, EvictedBuildState::Released));
}

#[test]
fn evicted_ledger_retires_expired_weak_build_identity() {
    let ledger = EvictedBuildLedger::<1>::new(11).unwrap();
    let build = ledger_build();
    let token = ledger.reserve(&build, ledger_native(6)).unwrap().arm_detach().unwrap();
    drop(build);
    assert_eq!(ledger.records(1)[0].state, EvictedBuildState::Released);

    let replacement = ledger_build();
    let mut reused_address = token.clone();
    reused_address.build = Arc::downgrade(&replacement);
    assert!(!ledger.retire(&reused_address), "a different allocation identity retired the entry");
    assert!(ledger.retire(&token));
}

#[test]
fn evicted_ledger_counter_overflow_fails_closed() {
    let build = ledger_build();
    let serial = EvictedBuildLedger::<1>::new(13).unwrap();
    serial.inner.lock().unwrap().serial = u64::MAX;
    assert!(serial.reserve(&build, ledger_native(7)).is_none());
    assert!(serial.inner.lock().unwrap().exhausted);

    let generation = EvictedBuildLedger::<1>::new(14).unwrap();
    generation.inner.lock().unwrap().slots[0].generation = u64::MAX;
    assert!(generation.reserve(&build, ledger_native(8)).is_none());
    assert!(generation.inner.lock().unwrap().exhausted);

    let instance = AtomicU64::new(u64::MAX - 1);
    assert_eq!(allocate_evicted_ledger_instance(&instance), Some(u64::MAX - 1));
    assert_eq!(allocate_evicted_ledger_instance(&instance), None);
}

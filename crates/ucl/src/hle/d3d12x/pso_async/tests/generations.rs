use super::*;

#[test]
fn build_retains_a_reusable_recipe_after_its_initial_job_is_consumed() {
    let calls = Arc::new(AtomicUsize::new(0));
    let recipe_calls = calls.clone();
    let recipe = Recipe::new(move || {
        recipe_calls.fetch_add(1, Ordering::Relaxed) + 0x5100
    });
    let build = Build::new_keyed(recipe.initial_job(), false, None, Some(recipe));

    let initial = build.job.lock().unwrap().take().unwrap();
    assert_eq!(initial(), 0x5100);
    assert!(build.job.lock().unwrap().is_none());
    assert_eq!(build.recipe.as_ref().unwrap().run(), 0x5101);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn native_generation_slot_pins_exact_aba_owner_and_ids_publications() {
    struct Owner(Arc<AtomicUsize>);
    impl Drop for Owner {
        fn drop(&mut self) { self.0.fetch_add(1, Ordering::Relaxed); }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut slot = GenerationSlot::default();
    let (first, replaced) = slot.publish(0x7E57_ABA0, Owner(drops.clone()));
    assert!(replaced.is_none());
    let pinned = slot.pin(0x7E57_ABA0).unwrap();
    assert_eq!(first.id, 1);
    let (second, replaced) = slot.publish(0x7E57_ABA0, Owner(drops.clone()));
    assert_eq!(second.id, 2);
    assert!(!Arc::ptr_eq(&pinned, &second), "a reused raw address aliased its older generation");
    let unique = dedup_generations(
        [first.clone(), first.clone(), second.clone(), second.clone()].into_iter(),
        |generation| Arc::as_ptr(generation) as usize,
    );
    assert_eq!(unique.len(), 2, "a reused raw address collapsed distinct generations");
    drop(unique);
    drop(first);
    drop(replaced);
    assert_eq!(drops.load(Ordering::Relaxed), 0, "the old generation died while a pin held it");
    drop(pinned);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    drop(second);
    drop(slot);
    assert_eq!(drops.load(Ordering::Relaxed), 2);
}

#[derive(Clone)]
struct FakeReceipt {
    fence: Arc<AtomicU64>,
    value: u64,
}

fn fake_receipt_complete(receipt: &FakeReceipt) -> bool {
    receipt.fence.load(Ordering::Relaxed) >= receipt.value
}

fn fake_fence_identity(receipt: &FakeReceipt) -> usize {
    Arc::as_ptr(&receipt.fence) as usize
}

fn fake_completed_value(receipt: &FakeReceipt) -> u64 {
    receipt.fence.load(Ordering::Relaxed)
}

fn fake_complete_observed(receipt: &FakeReceipt, observed: &HashMap<usize, u64>) -> bool {
    observed.get(&fake_fence_identity(receipt)).is_some_and(|&value| value >= receipt.value)
}

fn sweep_fake<G>(state: &Mutex<GenerationRetirements<G, FakeReceipt>>) {
    sweep_retirements(state, fake_fence_identity, fake_completed_value, fake_complete_observed);
}

#[test]
fn generation_retirement_deduplicates_and_uses_the_exact_receipt_owner() {
    let generation = Arc::new(());
    let pins = dedup_generations(
        [generation.clone(), generation.clone()].into_iter(),
        |generation| Arc::as_ptr(generation) as usize,
    );
    assert_eq!(pins.len(), 1);

    let old_fence = Arc::new(AtomicU64::new(0));
    let replacement_fence = Arc::new(AtomicU64::new(99));
    let retiring = Mutex::new(GenerationRetirements::new());
    retiring.lock().unwrap().push(FakeReceipt { fence: old_fence.clone(), value: 7 }, pins);
    sweep_fake(&retiring);
    assert_eq!(retiring.lock().unwrap().pending.len(), 1, "a replacement queue generation retired an old receipt");
    assert_eq!(Arc::strong_count(&generation), 2, "the in-flight batch did not retain its generation");

    old_fence.store(7, Ordering::Relaxed);
    sweep_fake(&retiring);
    assert!(retiring.lock().unwrap().pending.is_empty());
    assert_eq!(Arc::strong_count(&generation), 1);
    assert_eq!(replacement_fence.load(Ordering::Relaxed), 99);

    retiring.lock().unwrap().push(FakeReceipt { fence: old_fence, value: 7 }, vec![generation.clone()]);
    sweep_fake(&retiring);
    assert!(retiring.lock().unwrap().pending.is_empty(), "an already-complete receipt retained a final batch");
}

#[test]
fn generation_retirement_probes_each_exact_fence_once_and_honors_cutoffs() {
    let (a, b) = (Arc::new(AtomicU64::new(5)), Arc::new(AtomicU64::new(0)));
    let state = Mutex::new(GenerationRetirements::new());
    {
        let mut retiring = state.lock().unwrap();
        for value in [2, 5, 8] {
            retiring.push(FakeReceipt { fence: a.clone(), value }, vec![value]);
        }
        retiring.push(FakeReceipt { fence: b.clone(), value: 1 }, vec![1]);
    }
    let (a_probes, b_probes) = (AtomicUsize::new(0), AtomicUsize::new(0));
    sweep_retirements(
        &state,
        fake_fence_identity,
        |receipt| {
            assert!(state.try_lock().is_ok(), "fence observation ran under the retirement mutex");
            if Arc::ptr_eq(&receipt.fence, &a) {
                a_probes.fetch_add(1, Ordering::Relaxed);
            } else if Arc::ptr_eq(&receipt.fence, &b) {
                b_probes.fetch_add(1, Ordering::Relaxed);
            } else {
                panic!("unexpected fence owner");
            }
            fake_completed_value(receipt)
        },
        fake_complete_observed,
    );

    assert_eq!(
        (a_probes.load(Ordering::Relaxed), b_probes.load(Ordering::Relaxed)),
        (1, 1),
        "each exact fence owner must be probed once",
    );
    let retiring = state.lock().unwrap();
    assert_eq!(retiring.pending.len(), 2);
    assert!(retiring.pending.iter().any(|(r, _)| Arc::ptr_eq(&r.fence, &a) && r.value == 8));
    assert!(retiring.pending.iter().any(|(r, _)| Arc::ptr_eq(&r.fence, &b) && r.value == 1));
}

#[test]
fn generation_retirement_applies_a_snapshot_to_only_observed_fences() {
    let (a, b) = (Arc::new(AtomicU64::new(5)), Arc::new(AtomicU64::new(99)));
    let state = Mutex::new(GenerationRetirements::new());
    state.lock().unwrap().push(FakeReceipt { fence: a.clone(), value: 3 }, vec![3]);
    let appended = AtomicBool::new(false);
    sweep_retirements(
        &state,
        fake_fence_identity,
        |receipt| {
            assert!(state.try_lock().is_ok(), "fence observation ran under the retirement mutex");
            if !appended.swap(true, Ordering::Relaxed) {
                let mut retiring = state.lock().unwrap();
                retiring.push(FakeReceipt { fence: a.clone(), value: 4 }, vec![4]);
                retiring.push(FakeReceipt { fence: a.clone(), value: 7 }, vec![7]);
                retiring.push(FakeReceipt { fence: b.clone(), value: 1 }, vec![1]);
            }
            fake_completed_value(receipt)
        },
        fake_complete_observed,
    );

    let retiring = state.lock().unwrap();
    assert_eq!(retiring.pending.len(), 2);
    assert!(retiring.pending.iter().any(|(r, _)| Arc::ptr_eq(&r.fence, &a) && r.value == 7));
    assert!(retiring.pending.iter().any(|(r, _)| Arc::ptr_eq(&r.fence, &b) && r.value == 1));
}

#[test]
fn generation_retirement_drops_completed_pins_without_the_mutex() {
    struct DropPin {
        state: Weak<Mutex<GenerationRetirements<DropPin, FakeReceipt>>>,
        dropped: Arc<AtomicBool>,
        unlocked: Arc<AtomicBool>,
    }
    impl Drop for DropPin {
        fn drop(&mut self) {
            let unlocked = self.state.upgrade().is_some_and(|state| state.try_lock().is_ok());
            self.unlocked.store(unlocked, Ordering::Relaxed);
            self.dropped.store(true, Ordering::Relaxed);
        }
    }

    let state = Arc::new(Mutex::new(GenerationRetirements::new()));
    let (dropped, unlocked) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let pin = DropPin { state: Arc::downgrade(&state), dropped: dropped.clone(), unlocked: unlocked.clone() };
    state.lock().unwrap().push(
        FakeReceipt { fence: Arc::new(AtomicU64::new(1)), value: 1 },
        vec![pin],
    );
    sweep_fake(&state);

    assert!(dropped.load(Ordering::Relaxed));
    assert!(unlocked.load(Ordering::Relaxed), "completed generation dropped under the retirement mutex");
}

#[test]
fn generation_poison_returns_duplicates_for_drop_after_unlock() {
    struct PoisonPin {
        id: usize,
        state: Weak<Mutex<GenerationRetirements<PoisonPin, FakeReceipt>>>,
        dropped: Arc<AtomicBool>,
        unlocked: Arc<AtomicBool>,
    }
    impl Drop for PoisonPin {
        fn drop(&mut self) {
            let unlocked = self.state.upgrade().is_some_and(|state| state.try_lock().is_ok());
            self.unlocked.store(unlocked, Ordering::Relaxed);
            self.dropped.store(true, Ordering::Relaxed);
        }
    }

    let state = Arc::new(Mutex::new(GenerationRetirements::new()));
    let (kept_dropped, kept_unlocked) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let kept = PoisonPin {
        id: 7, state: Arc::downgrade(&state), dropped: kept_dropped.clone(), unlocked: kept_unlocked,
    };
    drop(state.lock().unwrap().poison(vec![kept], |pin| pin.id));
    let (duplicate_dropped, duplicate_unlocked) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
    let duplicate = PoisonPin {
        id: 7, state: Arc::downgrade(&state), dropped: duplicate_dropped.clone(), unlocked: duplicate_unlocked.clone(),
    };
    let duplicates = state.lock().unwrap().poison(vec![duplicate], |pin| pin.id);
    assert!(!duplicate_dropped.load(Ordering::Relaxed), "duplicate poison pin dropped inside the mutex");
    assert!(!kept_dropped.load(Ordering::Relaxed), "the permanently retained generation was released");
    drop(duplicates);
    assert!(duplicate_dropped.load(Ordering::Relaxed));
    assert!(duplicate_unlocked.load(Ordering::Relaxed), "duplicate poison pin dropped under the mutex");
}

#[test]
fn untracked_generation_pins_are_never_swept() {
    let generation = Arc::new(());
    let weak = Arc::downgrade(&generation);
    let pins = dedup_generations(
        [generation.clone(), generation.clone()].into_iter(),
        |generation| Arc::as_ptr(generation) as usize,
    );
    let mut retiring = GenerationRetirements::<Arc<()>, FakeReceipt>::new();
    drop(retiring.poison(pins, |generation| Arc::as_ptr(generation) as usize));
    drop(retiring.poison(vec![generation.clone()], |generation| Arc::as_ptr(generation) as usize));
    assert_eq!(retiring.poisoned.len(), 1, "a later poison duplicated an existing generation");
    drop(generation);

    drop(retiring.sweep(fake_receipt_complete));
    assert!(weak.upgrade().is_some(), "sweeping tracked receipts released an untracked generation");
    assert_eq!(retiring.poisoned.len(), 1);
}

#[test]
fn newly_completed_batch_is_returned_for_drop_after_unlock() {
    struct DropPin(Arc<AtomicUsize>);
    impl Drop for DropPin {
        fn drop(&mut self) { self.0.fetch_add(1, Ordering::Relaxed); }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let fence = Arc::new(AtomicU64::new(1));
    let retiring = Mutex::new(GenerationRetirements::new());
    retiring.lock().unwrap().push(FakeReceipt { fence, value: 1 }, vec![DropPin(drops.clone())]);
    sweep_fake(&retiring);

    assert!(retiring.lock().unwrap().pending.is_empty());
    assert_eq!(drops.load(Ordering::Relaxed), 1);
}

#[test]
fn concurrent_generation_publications_are_monotonic() {
    let slot = Arc::new(Mutex::new(GenerationSlot::default()));
    std::thread::scope(|scope| {
        for thread in 0..4usize {
            let slot = slot.clone();
            scope.spawn(move || {
                for k in 0..100usize {
                    let (_, replaced) = slot.lock().unwrap().publish(thread * 100 + k + 1, ());
                    drop(replaced);
                }
            });
        }
    });
    let slot = slot.lock().unwrap();
    assert_eq!(slot.next, 400);
    assert_eq!(slot.resident.as_ref().unwrap().id, 400);
}

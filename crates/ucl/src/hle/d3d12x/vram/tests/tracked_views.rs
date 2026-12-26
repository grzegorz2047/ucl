use super::*;

#[derive(Clone)]
struct FakeReceipt {
    fence: Arc<std::sync::atomic::AtomicU64>,
    value: u64,
}

fn fake_complete(receipt: &FakeReceipt) -> bool {
    receipt.fence.load(std::sync::atomic::Ordering::Relaxed) >= receipt.value
}

#[test]
fn shared_view_epochs_cancel_retire_and_remain_monotonic() {
    let mut epochs = SharedViewEpochs::new();
    let cancelled = epochs.reserve();
    let retiring = epochs.reserve();
    assert!(cancelled.0 < retiring.0);
    epochs.cancel(cancelled);

    let fence = Arc::new(std::sync::atomic::AtomicU64::new(0));
    epochs.attach(retiring, FakeReceipt { fence: Arc::clone(&fence), value: 3 });
    assert!(!epochs.quiescent(fake_complete));
    fence.store(3, std::sync::atomic::Ordering::Relaxed);
    assert!(epochs.quiescent(fake_complete));
    assert!(epochs.reserve().0 > retiring.0, "retirement never reuses an epoch identity");
}

#[test]
fn reused_queue_address_cannot_retire_an_old_epoch() {
    let mut epochs = SharedViewEpochs::new();
    let old_epoch = epochs.reserve();
    let old_generation_fence = Arc::new(std::sync::atomic::AtomicU64::new(0));
    epochs.attach(old_epoch, FakeReceipt { fence: Arc::clone(&old_generation_fence), value: 7 });

    // A new queue generation at the same numeric address owns another fence. Its progress
    // cannot satisfy the strong fence owner retained by the old epoch's receipt.
    let replacement_generation_fence = Arc::new(std::sync::atomic::AtomicU64::new(99));
    assert_eq!(replacement_generation_fence.load(std::sync::atomic::Ordering::Relaxed), 99);
    assert!(!epochs.quiescent(fake_complete));
    old_generation_fence.store(7, std::sync::atomic::Ordering::Relaxed);
    assert!(epochs.quiescent(fake_complete));
}

#[test]
fn untracked_shared_view_epoch_never_becomes_quiescent() {
    let mut epochs = SharedViewEpochs::<FakeReceipt>::new();
    let epoch = epochs.reserve();
    epochs.poison(epoch);
    assert!(!epochs.quiescent(fake_complete));
}

#[test]
fn disabled_tracking_cannot_authorize_descriptor_mutation() {
    let epochs = Mutex::new(SharedViewEpochs::<FakeReceipt>::new());
    let mut ran = false;
    assert!(with_quiescent_epochs(false, &epochs, fake_complete, || ran = true).is_none());
    assert!(!ran);
}

#[test]
fn quiescent_mutation_excludes_new_reservations() {
    let epochs = Arc::new(Mutex::new(SharedViewEpochs::<FakeReceipt>::new()));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let mutation_epochs = Arc::clone(&epochs);
    let mutation = std::thread::spawn(move || {
        with_quiescent_epochs(true, &mutation_epochs, fake_complete, || {
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
    });
    entered_rx.recv().unwrap();

    let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
    let (reserved_tx, reserved_rx) = std::sync::mpsc::channel();
    let reserve_epochs = Arc::clone(&epochs);
    let reserve = std::thread::spawn(move || {
        attempted_tx.send(()).unwrap();
        let epoch = reserve_epochs.lock().unwrap().reserve();
        reserved_tx.send(epoch).unwrap();
    });
    attempted_rx.recv().unwrap();
    assert!(reserved_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err());
    release_tx.send(()).unwrap();
    assert!(mutation.join().unwrap().is_some());
    assert_eq!(reserved_rx.recv().unwrap(), SharedViewEpoch(1));
    reserve.join().unwrap();
}

fn tracked_entry(resource: usize, pc_srv: u64) -> TrackedSrv {
    let mut words = [0u32; 8];
    words[0] = pc_srv as u32;
    words[1] = resource as u32;
    words[3] = 9 << 28;
    TrackedSrv {
        generation: 0, device: 7, resource, pc_srv, shared_srv: pc_srv + 1,
        index: pc_srv as u32, desc: Some(D3D12_SHADER_RESOURCE_VIEW_DESC::default()), words,
        created_ms: 0, points_at_placeholder: false,
    }
}

fn srv_slot(heap_generation: u64, slot: u32) -> SrvSlot {
    SrvSlot { heap_generation, slot }
}

struct MutationOwner(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for MutationOwner {
    fn drop(&mut self) {
        assert!(TRACKED_SRV_WRITES.try_lock().is_ok(), "strong owner dropped under WRITE");
        assert!(TRACKED_SRVS.try_lock().is_ok(), "strong owner dropped under tracker lock");
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

struct UnwindMutationOwner {
    drops: Arc<std::sync::atomic::AtomicUsize>,
    unlocked: Arc<std::sync::atomic::AtomicUsize>,
}

impl Drop for UnwindMutationOwner {
    fn drop(&mut self) {
        use std::sync::TryLockError;
        let available = |mutex: &'static Mutex<()>| match mutex.try_lock() {
            Ok(guard) => { drop(guard); true }
            Err(TryLockError::Poisoned(error)) => { drop(error.into_inner()); true }
            Err(TryLockError::WouldBlock) => false,
        };
        let write = available(&TRACKED_SRV_WRITES) as usize;
        let tracker = match TRACKED_SRVS.try_lock() {
            Ok(guard) => { drop(guard); true }
            Err(TryLockError::Poisoned(error)) => { drop(error.into_inner()); true }
            Err(TryLockError::WouldBlock) => false,
        } as usize;
        self.unlocked.fetch_or(write | tracker << 1, std::sync::atomic::Ordering::Relaxed);
        self.drops.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn begin_mutation_test(entry: TrackedSrv, slot: SrvSlot) -> (u64, [u32; 8]) {
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot, Some(entry));
    let current = tracked.by_slot[&slot];
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    (current.generation, current.words)
}

fn end_mutation_test() {
    TRACKED_SRVS.lock().unwrap().take();
    *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn exact_srv_mutation_revalidates_then_drops_owners_outside_inner_locks() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let slot = srv_slot(60, 2);
    let (generation, words) = begin_mutation_test(tracked_entry(0x6010, 0xA0), slot);
    let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
    let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let result = with_exact_tracked_srv_mutation_on(
        slot,
        generation,
        |_, _| Some((snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))),
        |_| Some(words),
        |entry, _, _| {
            assert_eq!(entry.resource, 0x6010);
            assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "epoch was not held outermost");
            assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "WRITE was not held for mutation");
            assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed mutation");
            17
        },
    );
    assert_eq!(result, Some(17));
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
    end_mutation_test();
}

#[test]
fn exact_srv_mutation_rejects_a_changed_generation_without_removing_it() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let slot = srv_slot(61, 1);
    let (generation, words) = begin_mutation_test(tracked_entry(0x6110, 0xA4), slot);
    let old = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
    let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let result = with_exact_tracked_srv_mutation_on(
        slot,
        generation,
        |_, _| {
            // Model a hooked overwrite after the owners were acquired but before WRITE.
            TRACKED_SRVS.lock().unwrap().as_mut().unwrap().write(slot, Some(tracked_entry(0x6120, 0xA4)));
            Some((old, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops))))
        },
        |_| Some(words),
        |_, _, _| panic!("stale mutation ran"),
    );
    assert_eq!(result, None);
    let newer = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
    assert_ne!(newer.generation, generation);
    assert_eq!(newer.resource, 0x6120);
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
    end_mutation_test();
}

#[test]
fn exact_srv_mutation_forgets_raw_mismatch_or_missing_heap_backing() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for missing in [false, true] {
        let slot = srv_slot(62 + missing as u64, 0);
        let (generation, words) = begin_mutation_test(tracked_entry(0x6210, 0xA8), slot);
        let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut changed = words;
        changed[5] ^= 1;
        let result = with_exact_tracked_srv_mutation_on(
            slot,
            generation,
            |_, _| Some((snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))),
            |_| (!missing).then_some(changed),
            |_, _, _| panic!("invalid raw descriptor mutation ran"),
        );
        assert_eq!(result, None);
        assert!(!TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
        assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
        end_mutation_test();
    }
}

#[test]
fn exact_srv_mutation_fails_closed_when_resource_or_heap_lease_is_gone() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let slot = srv_slot(64, 0);
    let (generation, _) = begin_mutation_test(tracked_entry(0x6410, 0xAC), slot);
    let result = with_exact_tracked_srv_mutation_on(
        slot,
        generation,
        |_, _| None::<(TrackedSrv, (), ())>,
        |_| panic!("observed words without strong owners"),
        |_, _, _| panic!("mutation ran without strong owners"),
    );
    assert_eq!(result, None);
    assert!(TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
    end_mutation_test();
}

#[test]
fn exact_srv_batch_deduplicates_and_revalidates_mixed_candidates_once() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
    let (a, b, c, d, e) = (
        srv_slot(70, 0), srv_slot(70, 1), srv_slot(70, 2), srv_slot(70, 3), srv_slot(70, 4),
    );
    let mut tracked = TrackedSrvs::default();
    for (slot, resource, pc) in [(a, 0xA010, 0xB0), (b, 0xB010, 0xB4), (c, 0xC010, 0xB8), (d, 0xD010, 0xBC), (e, 0xE010, 0xC0)] {
        tracked.write(slot, Some(tracked_entry(resource, pc)));
    }
    let old_b = tracked.by_slot[&b];
    let snapshots = tracked.by_slot.clone();
    tracked.write(b, Some(tracked_entry(0xB020, 0xB4)));
    let newer_b = tracked.by_slot[&b];
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    let candidates = [
        (a, snapshots[&a].generation),
        (a, snapshots[&a].generation),
        (b, old_b.generation),
        (c, snapshots[&c].generation),
        (d, snapshots[&d].generation),
        (e, snapshots[&e].generation),
    ];
    let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut lease_calls = Vec::new();
    let mut observations = 0;
    let result = with_exact_tracked_srv_mutations_on(
        &candidates,
        |slot, generation| {
            assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "lease escaped the batch epoch");
            assert!(TRACKED_SRV_WRITES.try_lock().is_ok(), "WRITE was taken while leasing owners");
            lease_calls.push((slot, generation));
            (slot != d).then(|| {
                let snapshot = snapshots[&slot];
                (snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))
            })
        },
        |slots| {
            observations += 1;
            assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "raw words were observed outside WRITE");
            assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed raw observation");
            assert_eq!(slots, &[(70, 0), (70, 1), (70, 2), (70, 4)]);
            let mut changed_c = snapshots[&c].words;
            changed_c[6] ^= 1;
            vec![Some(snapshots[&a].words), Some(old_b.words), Some(changed_c), Some(snapshots[&e].words)]
        },
        |valid| {
            assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "batch mutation escaped its epoch");
            assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "batch mutation escaped WRITE");
            assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed batch mutation");
            assert_eq!(valid.iter().map(|entry| entry.entry.resource).collect::<Vec<_>>(), vec![0xA010, 0xE010]);
            // Touch both strong-owner references: the batch exposes only validated owners.
            assert!(valid.iter().all(|entry| Arc::ptr_eq(&entry.resource.0, &entry.heap.0)));
            29
        },
    );
    assert_eq!(result, Some(29));
    assert_eq!(lease_calls, vec![
        (a, snapshots[&a].generation), (b, old_b.generation), (c, snapshots[&c].generation),
        (d, snapshots[&d].generation), (e, snapshots[&e].generation),
    ]);
    assert_eq!(observations, 1, "batch observed raw words more than once");
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 8, "strong owners did not drop after the batch");
    {
        let tracked = TRACKED_SRVS.lock().unwrap();
        let tracked = tracked.as_ref().unwrap();
        assert_eq!(tracked.by_slot[&b].generation, newer_b.generation, "stale generation removed its replacement");
        assert!(!tracked.by_slot.contains_key(&c), "raw mismatch remained tracked");
        assert!(tracked.by_slot.contains_key(&d), "missing lease removed a still-current candidate");
    }
    end_mutation_test();
}

#[test]
fn exact_srv_batch_empty_or_tracking_disabled_does_no_work() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    if !srv_tracking_enabled() {
        let candidate = [(srv_slot(80, 0), 1)];
        assert_eq!(with_exact_tracked_srv_mutations_on(
            &candidate,
            |_, _| panic!("tracking-disabled batch leased an owner"),
            |_| panic!("tracking-disabled batch observed words"),
            |_: &[ExactSrvMutation<'_, (), ()>]| panic!("tracking-disabled batch mutated"),
        ), None);
    }
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(with_exact_tracked_srv_mutations_on(
        &[],
        |_, _| panic!("empty batch leased an owner"),
        |_| panic!("empty batch observed words"),
        |_: &[ExactSrvMutation<'_, (), ()>]| panic!("empty batch mutated"),
    ), None);
    let slot = srv_slot(81, 0);
    let (generation, _) = begin_mutation_test(tracked_entry(0x8110, 0xD0), slot);
    let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
    assert_eq!(with_exact_tracked_srv_mutations_on(
        &[(slot, generation)],
        |_, _| Some((snapshot, (), ())),
        |_| vec![None],
        |_: &[ExactSrvMutation<'_, (), ()>]| panic!("all-stale batch mutated"),
    ), None);
    assert!(!TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
    end_mutation_test();
}

#[test]
fn exact_srv_batch_unwind_drops_guards_before_strong_owners() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let slot = srv_slot(82, 0);
    let (generation, words) = begin_mutation_test(tracked_entry(0x8210, 0xD4), slot);
    let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
    let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let unlocked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_exact_tracked_srv_mutations_on(
            &[(slot, generation)],
            |_, _| Some((
                snapshot,
                UnwindMutationOwner { drops: Arc::clone(&drops), unlocked: Arc::clone(&unlocked) },
                UnwindMutationOwner { drops: Arc::clone(&drops), unlocked: Arc::clone(&unlocked) },
            )),
            |_| vec![Some(words)],
            |_| -> () { panic!("test batch unwind") },
        )
    }));
    assert!(outcome.is_err());
    assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
    assert_eq!(unlocked.load(std::sync::atomic::Ordering::Relaxed), 3,
        "strong owners unwound before WRITE or tracker lock");
    TRACKED_SRV_WRITES.clear_poison();
    SHARED_VIEW_EPOCHS.clear_poison();
    end_mutation_test();
}

#[test]
fn tracked_srv_copy_requires_exact_source_words() {
    let mut tracked = TrackedSrvs::default();
    let (source, copied, raw_changed) = (srv_slot(1, 0), srv_slot(2, 0), srv_slot(2, 1));
    tracked.write(source, Some(tracked_entry(10, 100)));
    let source_words = tracked.by_slot[&source].words;
    let mut copied_words = source_words;
    copied_words[0] = 21;
    tracked.copy_range(8, &[(source, 201, 202, 21, copied, true, source_words, copied_words)]);
    assert_eq!(tracked.by_slot[&copied].resource, 10);

    let mut changed_words = source_words;
    changed_words[1] ^= 1;
    tracked.copy_range(8, &[(source, 301, 302, 31, raw_changed, true, changed_words, copied_words)]);
    assert!(!tracked.by_slot.contains_key(&raw_changed));
    tracked.write(raw_changed, Some(tracked_entry(30, 300)));
    tracked.copy_range(8, &[(source, 301, 302, 31, raw_changed, false, source_words, copied_words)]);
    assert!(!tracked.by_slot.contains_key(&raw_changed), "an untrackable source clears the destination");
}

#[test]
fn tracked_srv_reconciliation_invalidates_same_index_word_change() {
    let mut tracked = TrackedSrvs::default();
    let slot = srv_slot(1, 0);
    tracked.write(slot, Some(tracked_entry(10, 100)));
    let generation = tracked.by_slot[&slot].generation;
    let mut changed = tracked.by_slot[&slot].words;
    changed[1] ^= 1;
    assert_eq!(changed[0], tracked.by_slot[&slot].words[0], "the PC descriptor index is unchanged");
    assert!(tracked.reconcile_observed(&[(slot, generation, Some(changed))]).is_empty());
    assert!(tracked.by_slot.is_empty(), "all eight console words identify the logical descriptor");
}

#[test]
fn tracked_srv_reconciliation_rejects_cross_heap_local_index_collision() {
    let mut tracked = TrackedSrvs::default();
    let (source, destination) = (srv_slot(1, 3), srv_slot(2, 3));
    tracked.write(source, Some(tracked_entry(10, 6)));
    tracked.write(destination, Some(tracked_entry(20, 6)));
    let generation = tracked.by_slot[&destination].generation;
    let copied_words = tracked.by_slot[&source].words;
    assert_eq!(copied_words[0], tracked.by_slot[&destination].words[0], "fallback heaps repeat local index 2*k");
    assert!(tracked.reconcile_observed(&[(destination, generation, Some(copied_words))]).is_empty());
    assert!(!tracked.by_slot.contains_key(&destination));
    assert!(tracked.by_slot.contains_key(&source));
}

#[test]
fn tracked_srv_reconciliation_does_not_remove_a_newer_generation() {
    let mut tracked = TrackedSrvs::default();
    let slot = srv_slot(1, 4);
    tracked.write(slot, Some(tracked_entry(10, 8)));
    let observed_generation = tracked.by_slot[&slot].generation;
    tracked.write(slot, Some(tracked_entry(20, 8)));
    let stale_words = tracked_entry(10, 8).words;
    assert!(tracked.reconcile_observed(&[(slot, observed_generation, Some(stale_words))]).is_empty());
    assert_eq!(tracked.by_slot[&slot].resource, 20);
}

#[test]
fn tracked_srv_global_cleanup_hooks_are_gated_and_exact() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    PLACED_TEXTURES.insert(10, ());
    PLACED_TEXTURES.insert(20, ());
    let (heap_40, heap_41) = (srv_slot(40, 0), srv_slot(41, 0));
    let mut tracked = TrackedSrvs::default();
    tracked.write(heap_40, Some(tracked_entry(10, 100)));
    tracked.write(heap_41, Some(tracked_entry(20, 200)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    forget_srv_heap(40);
    forget(20);
    assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
    PLACED_TEXTURES.remove(10);
    TRACKED_SRVS.lock().unwrap().take();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn tracked_srv_lease_excludes_final_release_and_locked_cleanup() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    let slot = srv_slot(52, 3);
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot, Some(tracked_entry(0x5210, 0x80)));
    let generation = tracked.by_slot[&slot].generation;
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (continue_tx, continue_rx) = std::sync::mpsc::channel();
    let lease = std::thread::spawn(move || {
        lease_tracked_srv_resource_with(slot, generation, |resource| {
            entered_tx.send(()).unwrap();
            continue_rx.recv().unwrap();
            Some(resource)
        })
        .map(|(entry, owner)| (entry.resource, owner))
    });
    entered_rx.recv().unwrap();

    let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
    let (released_tx, released_rx) = std::sync::mpsc::channel();
    let release = std::thread::spawn(move || {
        attempted_tx.send(()).unwrap();
        let _lifetime = lock_tracked_srv_lifetime();
        released_tx.send(()).unwrap();
    });
    attempted_rx.recv().unwrap();
    assert!(released_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
        "final Release crossed a resource lease in progress");
    continue_tx.send(()).unwrap();
    assert_eq!(lease.join().unwrap(), Some((0x5210, 0x5210)));
    released_rx.recv().unwrap();
    release.join().unwrap();

    let lifetime = lock_tracked_srv_lifetime();
    forget_tracked_after_resource_release(0x5210, lifetime.as_ref());
    assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
    drop(lifetime);
    TRACKED_SRVS.lock().unwrap().take();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn descriptor_write_allows_nonfinal_release_before_concurrent_lease() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    let slot = srv_slot(53, 2);
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot, Some(tracked_entry(0x5310, 0x84)));
    let generation = tracked.by_slot[&slot].generation;
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    let (release_entered_tx, release_entered_rx) = std::sync::mpsc::channel();
    let (finish_release_tx, finish_release_rx) = std::sync::mpsc::channel();
    let (drop_write_tx, drop_write_rx) = std::sync::mpsc::channel();
    let hook = std::thread::spawn(move || {
        let _write = lock_tracked_srv_write();
        // Model a driver temporary Release reentering while a descriptor hook holds WRITE.
        // A non-final Release takes only LIFETIME, then returns to the hook.
        let lifetime = lock_tracked_srv_lifetime();
        release_entered_tx.send(()).unwrap();
        finish_release_rx.recv().unwrap();
        drop(lifetime);
        drop_write_rx.recv().unwrap();
    });
    release_entered_rx.recv().unwrap();

    let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
    let (leased_tx, leased_rx) = std::sync::mpsc::channel();
    let lease = std::thread::spawn(move || {
        attempted_tx.send(()).unwrap();
        let leased = lease_tracked_srv_resource_with(slot, generation, Some)
            .map(|(entry, owner)| (entry.resource, owner));
        leased_tx.send(leased).unwrap();
    });
    attempted_rx.recv().unwrap();
    assert!(leased_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
        "a lease crossed the resource Release lifetime gate");
    finish_release_tx.send(()).unwrap();
    assert_eq!(leased_rx.recv().unwrap(), Some((0x5310, 0x5310)),
        "lease acquisition waited for the descriptor-write gate and deadlocked the hook");
    lease.join().unwrap();
    drop_write_tx.send(()).unwrap();
    hook.join().unwrap();

    let lifetime = lock_tracked_srv_lifetime();
    forget_tracked_after_resource_release(0x5310, lifetime.as_ref());
    drop(lifetime);
    TRACKED_SRVS.lock().unwrap().take();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn descriptor_heap_final_cleanup_does_not_invert_reentrant_write_order() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    let slot = srv_slot(55, 0);
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot, Some(tracked_entry(0x5510, 0x90)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (clean_tx, clean_rx) = std::sync::mpsc::channel();
    let (cleaned_tx, cleaned_rx) = std::sync::mpsc::channel();
    let final_release = std::thread::spawn(move || {
        let lifetime = super::super::super::console_heap::lock_lifetime();
        held_tx.send(()).unwrap();
        clean_rx.recv().unwrap();
        forget_srv_heap_after_release(55, lifetime.as_ref());
        cleaned_tx.send(()).unwrap();
        drop(lifetime);
    });
    held_rx.recv().unwrap();
    let (write_tx, write_rx) = std::sync::mpsc::channel();
    let (drop_tx, drop_rx) = std::sync::mpsc::channel();
    let hook = std::thread::spawn(move || {
        let _write = lock_tracked_srv_write();
        write_tx.send(()).unwrap();
        let lifetime = super::super::super::console_heap::lock_lifetime();
        drop(lifetime);
        drop_rx.recv().unwrap();
    });
    write_rx.recv().unwrap();
    clean_tx.send(()).unwrap();
    cleaned_rx.recv_timeout(std::time::Duration::from_secs(1)).expect("final cleanup must not wait for WRITE");
    final_release.join().unwrap();
    drop_tx.send(()).unwrap();
    hook.join().unwrap();
    assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
    TRACKED_SRVS.lock().unwrap().take();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn final_release_cleanup_does_not_wait_for_unrelated_descriptor_write() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    let (slot_a, slot_b) = (srv_slot(54, 0), srv_slot(54, 1));
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot_a, Some(tracked_entry(0x5410, 0x88)));
    tracked.write(slot_b, Some(tracked_entry(0x5420, 0x8c)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    let (lifetime_held_tx, lifetime_held_rx) = std::sync::mpsc::channel();
    let (clean_tx, clean_rx) = std::sync::mpsc::channel();
    let (cleaned_tx, cleaned_rx) = std::sync::mpsc::channel();
    let final_release = std::thread::spawn(move || {
        let lifetime = lock_tracked_srv_lifetime();
        lifetime_held_tx.send(()).unwrap();
        clean_rx.recv().unwrap();
        forget_tracked_after_resource_release(0x5410, lifetime.as_ref());
        cleaned_tx.send(()).unwrap();
        drop(lifetime);
    });
    lifetime_held_rx.recv().unwrap();

    let (write_held_tx, write_held_rx) = std::sync::mpsc::channel();
    let (release_attempted_tx, release_attempted_rx) = std::sync::mpsc::channel();
    let (release_returned_tx, release_returned_rx) = std::sync::mpsc::channel();
    let (drop_write_tx, drop_write_rx) = std::sync::mpsc::channel();
    let unrelated_hook = std::thread::spawn(move || {
        let _write = lock_tracked_srv_write();
        write_held_tx.send(()).unwrap();
        // Model resource B's driver call making a temporary Release while WRITE is held.
        release_attempted_tx.send(()).unwrap();
        let lifetime = lock_tracked_srv_lifetime();
        release_returned_tx.send(()).unwrap();
        drop(lifetime);
        drop_write_rx.recv().unwrap();
    });
    write_held_rx.recv().unwrap();
    release_attempted_rx.recv().unwrap();

    clean_tx.send(()).unwrap();
    cleaned_rx.recv_timeout(std::time::Duration::from_secs(1)).expect(
        "resource A final cleanup waited for WRITE while resource B Release waited for LIFETIME",
    );
    final_release.join().unwrap();
    release_returned_rx.recv().unwrap();
    drop_write_tx.send(()).unwrap();
    unrelated_hook.join().unwrap();

    {
        let tracked = TRACKED_SRVS.lock().unwrap();
        let tracked = tracked.as_ref().unwrap();
        assert!(!tracked.by_slot.contains_key(&slot_a));
        assert_eq!(tracked.by_slot[&slot_b].resource, 0x5420);
    }
    TRACKED_SRVS.lock().unwrap().take();
    SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
}

#[test]
fn title_queue_mapping_wait_reservation_is_monotonic_and_per_queue() {
    let mut waited = HashMap::new();
    assert!(!reserve_page_wait(&mut waited, 1, 0));
    assert!(reserve_page_wait(&mut waited, 1, 4));
    assert!(!reserve_page_wait(&mut waited, 1, 4));
    assert!(!reserve_page_wait(&mut waited, 1, 3));
    assert!(reserve_page_wait(&mut waited, 2, 3));
    assert!(reserve_page_wait(&mut waited, 1, 5));
    assert_eq!(waited, HashMap::from([(1, 5), (2, 3)]));
}

#[test]
fn tracked_srvs_effects_cover_copy_deltas_self_copy_non_shared_pin_heap_forget_and_raw_overwrite() {
    let mut tracked = TrackedSrvs::default();
    let s0 = SrvSlot { heap_generation: 10, slot: 0 };
    let s1 = SrvSlot { heap_generation: 10, slot: 1 };
    let s2 = SrvSlot { heap_generation: 10, slot: 2 };
    let ns = SrvSlot { heap_generation: 11, slot: 0 };
    let w_a = [0x11; 8];
    let w_b = [0x22; 8];
    let mk = |res: usize, idx: u32, words: [u32; 8]| TrackedSrv {
        generation: 0,
        device: 1,
        resource: res,
        pc_srv: 0x100 + idx as u64,
        shared_srv: 0x200 + idx as u64,
        index: idx,
        desc: None,
        words,
        created_ms: 0,
        points_at_placeholder: false,
    };

    // Write A -> s0, B -> s1.
    assert_eq!(tracked.write_with_delta(s0, Some(mk(0xA, 0, w_a))), (None, Some(0xA)));
    assert_eq!(tracked.write_with_delta(s1, Some(mk(0xB, 1, w_b))), (None, Some(0xB)));

    // Self-copy s0 -> s0 produces zero net delta (never drops live_descs to 0 transiently).
    let (deltas, pins) = tracked.copy_range_with_effects(
        1,
        &[(s0, 0x100, 0x200, 0, s0, true, true, w_a, w_a)],
    );
    assert!(deltas.is_empty(), "self-copy must have zero net delta: {deltas:?}");
    assert!(pins.is_empty());

    // Copy duplicating s0 -> s2 (+1 for A) AND overwriting s1 with s0 (+1 for A, -1 for B) in one batch.
    let (deltas, pins) = tracked.copy_range_with_effects(
        1,
        &[
            (s0, 0x102, 0x202, 2, s2, true, true, w_a, w_a),
            (s0, 0x101, 0x201, 1, s1, true, true, w_a, w_a),
        ],
    );
    let delta_map: HashMap<usize, isize> = deltas.into_iter().collect();
    assert_eq!(delta_map.get(&0xA).copied(), Some(2));
    assert_eq!(delta_map.get(&0xB).copied(), Some(-1));
    assert!(pins.is_empty());

    // Copy from tracked shared s0 into non-shared destination ns (dst_shared == false):
    // must pin A with COPY_NON_SHARED and not track ns.
    let (deltas, pins) = tracked.copy_range_with_effects(
        1,
        &[(s0, 0x300, 0, 0, ns, true, false, w_a, w_a)],
    );
    assert!(deltas.is_empty());
    assert_eq!(pins, vec![(0xA, crate::hle::d3d12x::real::ViewAtPinFlags::COPY_NON_SHARED)]);
    assert!(!tracked.by_slot.contains_key(&ns));

    // Copy from tracked shared s0 whose console words were raw-overwritten in place (mismatch):
    // `copy_console_slots` already copied+published the PC descriptor of A into destination
    // without tracking it -> must pin A with RAW_OVERWRITE for both shared and non-shared dst.
    let mut raw_patched = w_a;
    raw_patched[2] ^= 0xDEAD;
    let s3 = SrvSlot { heap_generation: 10, slot: 3 };
    let (deltas, pins) = tracked.copy_range_with_effects(
        1,
        &[
            (s0, 0x103, 0x203, 3, s3, true, true, raw_patched, raw_patched),
            (s0, 0x301, 0, 0, ns, true, false, raw_patched, raw_patched),
        ],
    );
    assert!(deltas.is_empty());
    assert_eq!(
        pins,
        vec![
            (0xA, crate::hle::d3d12x::real::ViewAtPinFlags::RAW_OVERWRITE),
            (0xA, crate::hle::d3d12x::real::ViewAtPinFlags::RAW_OVERWRITE),
        ]
    );
    assert!(!tracked.by_slot.contains_key(&s3));
    assert!(!tracked.by_slot.contains_key(&ns));

    // Raw memory overwrite detected by reconcile_observed_with_effects: drops s2 (-1 for A) and pins A.
    let g2 = tracked.by_slot[&s2].generation;
    let g0 = tracked.by_slot[&s0].generation;
    let (snap, deltas, raw_pins) = tracked.reconcile_observed_with_effects(&[
        (s0, g0, Some(w_a)),
        (s2, g2, Some([0x99; 8])),
    ]);
    assert_eq!(snap.len(), 1);
    assert_eq!(snap[0].0, s0);
    assert_eq!(deltas, vec![(0xA, -1)]);
    assert_eq!(raw_pins, vec![0xA]);

    // Heap release forgets remaining slots (s0 and s1) and returns net delta -2 for A.
    let heap_deltas = tracked.forget_heap_with_deltas(10);
    assert_eq!(heap_deltas, vec![(0xA, -2)]);
    assert!(tracked.by_slot.is_empty());
}

/// Production wiring tests with `view_at::active() == true` (thread-local override under
/// `VRAM_TEST_LOCK`) killing mutants on all `vram.rs` `RAW_OVERWRITE` pin sites and heap/resource
/// forget delta sites (`with_exact_tracked_srv_mutation_on`, `run_exact_tracked_srv_mutations_locked`,
/// `reconciled_tracked_srvs`, `copy_tracked_srvs`, `forget_srv_heap`,
/// `forget_srv_heap_after_release`, `forget_tracked_srvs_locked`).
#[test]
fn view_at_wiring_kills_raw_overwrite_pins_and_forget_deltas() {
    use crate::hle::d3d12x::real::{
        TestViewAtGuard, ViewAtPinFlags, view_at_release_active, view_at_test_entry_snapshot,
        view_at_test_insert_synthetic, view_at_test_remove_synthetic,
    };

    struct SyntheticCleanup(Vec<usize>);
    impl Drop for SyntheticCleanup {
        fn drop(&mut self) {
            for &r in &self.0 {
                view_at_test_remove_synthetic(r);
            }
            TRACKED_SRVS.lock().unwrap().take();
            *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
            SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _va_guard = TestViewAtGuard::enable(5000, false);
    SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
    *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
    assert!(view_at_release_active(), "thread-local view_at guard must activate with SRV_TRACKING_FOR_TEST");

    let (r1, r2, r3, r4, r5, r6, r7, r8) = (
        0x71001usize, 0x71002, 0x71003, 0x71004, 0x71005, 0x71006, 0x71007, 0x71008,
    );
    let _cleanup = SyntheticCleanup(vec![r1, r2, r3, r4, r5, r6, r7, r8]);

    // 1. `with_exact_tracked_srv_mutation_on` raw mismatch -> live_descs 1->0 AND pin RAW_OVERWRITE.
    view_at_test_insert_synthetic(r1, 1);
    let s1 = srv_slot(91, 0);
    let (g1, w1) = begin_mutation_test(tracked_entry(r1, 0x100), s1);
    let snap1 = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&s1];
    let mut bad1 = w1;
    bad1[3] ^= 0x55;
    assert_eq!(
        with_exact_tracked_srv_mutation_on(
            s1,
            g1,
            |_, _| Some((snap1, (), ())),
            |_| Some(bad1),
            |_, _, _| panic!("mismatched single mutation must not run"),
        ),
        None
    );
    let st1 = view_at_test_entry_snapshot(r1).expect("r1 still in MADE");
    assert_eq!(st1.0, 0, "single raw mismatch must decrement live_descs");
    assert!(st1.2.contains(ViewAtPinFlags::RAW_OVERWRITE), "single raw mismatch must pin RAW_OVERWRITE");

    // 2. `run_exact_tracked_srv_mutations_locked`:
    //    - r2 (raw mismatch): drops slot, live_descs 1->0, pins RAW_OVERWRITE.
    //    - r3 (valid, remove_after=true): view-at entry retained in TRACKED_SRVS, live_descs stays 1.
    view_at_test_insert_synthetic(r2, 1);
    view_at_test_insert_synthetic(r3, 1);
    let (s2, s3) = (srv_slot(92, 0), srv_slot(92, 1));
    let mut tracked = TrackedSrvs::default();
    tracked.write(s2, Some(tracked_entry(r2, 0x200)));
    tracked.write(s3, Some(tracked_entry(r3, 0x204)));
    let snap2 = tracked.by_slot[&s2];
    let snap3 = tracked.by_slot[&s3];
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    let mut bad2 = snap2.words;
    bad2[4] ^= 0xAA;
    let batch_res = run_exact_tracked_srv_mutations_locked(
        vec![(s2, snap2.generation), (s3, snap3.generation)],
        |slot, _| {
            let s = if slot == s2 { snap2 } else { snap3 };
            Some((s, (), ()))
        },
        |_| vec![Some(bad2), Some(snap3.words)],
        true,
        |valid| {
            assert_eq!(valid.len(), 1);
            assert_eq!(valid[0].entry.resource, r3);
            42
        },
    );
    assert_eq!(batch_res, Some(42));
    let st2 = view_at_test_entry_snapshot(r2).expect("r2 still in MADE");
    assert_eq!(st2.0, 0, "batch raw mismatch must decrement live_descs");
    assert!(st2.2.contains(ViewAtPinFlags::RAW_OVERWRITE), "batch raw mismatch must pin RAW_OVERWRITE");
    let st3 = view_at_test_entry_snapshot(r3).expect("r3 still in MADE");
    assert_eq!(st3.0, 1, "remove_after must retain live_descs for view-at resource");
    assert!(!st3.2.is_pinned(), "valid view-at resource must remain unpinned");
    assert!(TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&s3));

    // 3. `reconciled_tracked_srvs`: unregistered heap gen -> observed words None != Some(words) ->
    //    drops slot, live_descs 1->0, pins RAW_OVERWRITE.
    view_at_test_insert_synthetic(r4, 1);
    let s4 = srv_slot(94, 0);
    let mut tracked = TrackedSrvs::default();
    tracked.write(s4, Some(tracked_entry(r4, 0x300)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    assert!(reconciled_tracked_srvs().is_empty());
    let st4 = view_at_test_entry_snapshot(r4).expect("r4 still in MADE");
    assert_eq!(st4.0, 0, "reconciled_tracked_srvs mismatch must decrement live_descs");
    assert!(st4.2.contains(ViewAtPinFlags::RAW_OVERWRITE), "reconciled_tracked_srvs mismatch must pin RAW_OVERWRITE");

    // 4. `forget_srv_heap`: 2 slots on heap gen 95 -> live_descs 2->0.
    view_at_test_insert_synthetic(r5, 2);
    let mut tracked = TrackedSrvs::default();
    tracked.write(srv_slot(95, 0), Some(tracked_entry(r5, 0x400)));
    tracked.write(srv_slot(95, 1), Some(tracked_entry(r5, 0x404)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    forget_srv_heap(95);
    assert_eq!(view_at_test_entry_snapshot(r5).unwrap().0, 0, "forget_srv_heap must decrement live_descs");

    // 5. `forget_srv_heap_after_release`: 2 slots on heap gen 96 -> live_descs 2->0.
    view_at_test_insert_synthetic(r6, 2);
    let mut tracked = TrackedSrvs::default();
    tracked.write(srv_slot(96, 0), Some(tracked_entry(r6, 0x500)));
    tracked.write(srv_slot(96, 1), Some(tracked_entry(r6, 0x504)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    let heap_lt = crate::hle::d3d12x::console_heap::lock_lifetime();
    forget_srv_heap_after_release(96, heap_lt.as_ref());
    drop(heap_lt);
    assert_eq!(
        view_at_test_entry_snapshot(r6).unwrap().0,
        0,
        "forget_srv_heap_after_release must decrement live_descs"
    );

    // 6. `forget_tracked_srvs` / `forget_tracked_srvs_locked`: 2 slots for r7 -> live_descs 2->0.
    view_at_test_insert_synthetic(r7, 2);
    let mut tracked = TrackedSrvs::default();
    tracked.write(srv_slot(97, 0), Some(tracked_entry(r7, 0x600)));
    tracked.write(srv_slot(97, 1), Some(tracked_entry(r7, 0x604)));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    forget_tracked_srvs(r7);
    assert_eq!(
        view_at_test_entry_snapshot(r7).unwrap().0,
        0,
        "forget_tracked_srvs_locked must decrement live_descs"
    );

    // 7. `copy_tracked_srvs` from raw-overwritten tracked source -> pins RAW_OVERWRITE in MADE.
    view_at_test_insert_synthetic(r8, 1);
    let s8 = srv_slot(98, 0);
    let mut tracked = TrackedSrvs::default();
    let e8 = tracked_entry(r8, 0x700);
    tracked.write(s8, Some(e8));
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);
    let mk_console_slot = |gen: u64, k: u32, shared_srv: u64| crate::hle::d3d12x::console_heap::Slot {
        generation: gen,
        at: 0x1000 + (k as usize) * 32,
        pc_srv: 0x700 + (k as u64) * 4,
        pc_uav: 0,
        pc_gpu_uav: 0,
        shared_srv,
        index: k * 2,
        k,
        sampler: false,
        remaining: 8,
    };
    let src_slot = mk_console_slot(98, 0, 0x800);
    let dst_slot = mk_console_slot(98, 1, 0x804);
    let mut patched8 = e8.words;
    patched8[1] ^= 0xFF;
    copy_tracked_srvs(7, &[(src_slot, dst_slot, patched8, patched8)]);
    let st8 = view_at_test_entry_snapshot(r8).expect("r8 still in MADE");
    assert!(
        st8.2.contains(ViewAtPinFlags::RAW_OVERWRITE),
        "copy_tracked_srvs from raw-overwritten tracked source must pin RAW_OVERWRITE"
    );
}

#[test]
fn pages_exclusive_and_unique_deduplicates_shared_pages_and_checks_users() {
    let page = PAGE as u64;
    // Page 0x1000: users=1 (exclusive to A); Page 0x2000: users=2 (shared by A and B);
    // Page 0x3000: users=3 (shared by A, B, and an external title texture);
    // Extra page (0x5000, 0): users=1 (exclusive to B).
    let page_users = |a: usize| match a {
        0x1000 => Some(1),
        0x2000 => Some(2),
        0x3000 => Some(3),
        _ => None,
    };
    let extra_users = |k: (usize, usize)| match k {
        (0x5000, 0) => Some(1),
        _ => None,
    };
    let a_used = [0x1000usize, 0x2000, 0x3000];
    let b_used = [0x2000usize, 0x3000];
    let b_extra = [(0x5000usize, 0usize)];

    // Query A alone: 3 unique mapped pages, only 0x1000 has users == 1 -> (1 page, 3 pages).
    assert_eq!(
        count_pages_exclusive_and_unique([(&a_used[..], &[][..])], page_users, extra_users),
        (page, 3 * page)
    );
    // Query B alone: 3 unique mapped pages (0x2000, 0x3000, extra), only extra has users == 1.
    assert_eq!(
        count_pages_exclusive_and_unique([(&b_used[..], &b_extra[..])], page_users, extra_users),
        (page, 3 * page)
    );
    // Query A + B together: 4 distinct mapped pages (NOT 6 double-counted);
    // 0x1000 (1==1), 0x2000 (2==2), extra (1==1) are exclusive to {A, B}; 0x3000 (2 < 3) is still shared.
    assert_eq!(
        count_pages_exclusive_and_unique(
            [(&a_used[..], &[][..]), (&b_used[..], &b_extra[..])],
            page_users,
            extra_users,
        ),
        (3 * page, 4 * page)
    );
}

#[test]
fn tracked_srvs_reverse_index_reclamation_and_invariants() {
    let mut tracked = TrackedSrvs::default();
    let r_single = 0x9001usize;
    let r_multi = 0x9002usize;
    let r_keep = 0x9003usize;

    // Populate a large background of live slots across multiple heaps plus targeted ended views.
    for k in 0..200u32 {
        let heap_gen = 10 + (k % 5) as u64;
        let res = 0xA000 + (k as usize);
        tracked.write(srv_slot(heap_gen, k), Some(tracked_entry(res, 0x1000 + (k as u64) * 4)));
    }
    // Single-slot resource (SlotSet::One) and multi-slot resource (SlotSet::One -> SlotSet::Many).
    tracked.write(srv_slot(50, 0), Some(tracked_entry(r_single, 0x5000)));
    tracked.write(srv_slot(50, 1), Some(tracked_entry(r_multi, 0x5004)));
    tracked.write(srv_slot(51, 2), Some(tracked_entry(r_multi, 0x5008)));
    tracked.write(srv_slot(51, 3), Some(tracked_entry(r_keep, 0x500C)));
    tracked.assert_reverse_indices_consistent();

    // Overwrite one slot of `r_multi` with `r_keep`, then reconcile-evict another slot.
    let (rem, ins) = tracked.write_with_delta(srv_slot(50, 1), Some(tracked_entry(r_keep, 0x5004)));
    assert_eq!((rem, ins), (Some(r_multi), Some(r_keep)));
    tracked.assert_reverse_indices_consistent();

    let s_keep_gen = tracked.by_slot[&srv_slot(51, 3)].generation;
    let (_, rec_deltas, rec_pins) = tracked.reconcile_observed_with_effects(&[(srv_slot(51, 3), s_keep_gen, None)]);
    assert_eq!(rec_deltas, vec![(r_keep, -1)]);
    assert_eq!(rec_pins, vec![r_keep]);
    tracked.assert_reverse_indices_consistent();

    // O(ended) resource retirement removes only `r_single` and `r_multi` while preserving all 200+ others.
    assert_eq!(tracked.forget_resource_with_delta(r_single), -1);
    assert_eq!(tracked.forget_resource_with_delta(r_single), 0);
    assert_eq!(tracked.forget_resource_with_delta(r_multi), -1);
    assert!(!tracked.by_slot.contains_key(&srv_slot(50, 0)));
    assert!(!tracked.by_slot.contains_key(&srv_slot(51, 2)));
    assert!(tracked.by_slot.contains_key(&srv_slot(50, 1)));
    tracked.assert_reverse_indices_consistent();

    // O(ended) heap retirement removes only heap generation 50 (`r_keep` slot) and leaves heap 10..14 intact.
    let heap_deltas = tracked.forget_heap_with_deltas(50);
    assert_eq!(heap_deltas, vec![(r_keep, -1)]);
    assert!(tracked.forget_heap_with_deltas(50).is_empty());
    assert_eq!(tracked.by_slot.len(), 200);
    tracked.assert_reverse_indices_consistent();

    // Retire heap 10 (40 of the 200 background slots) and confirm exact count & index consistency.
    let bg_deltas = tracked.forget_heap_with_deltas(10);
    assert_eq!(bg_deltas.len(), 40);
    assert_eq!(tracked.by_slot.len(), 160);
    tracked.assert_reverse_indices_consistent();
}

#[test]
fn shared_view_epochs_sweep_extracting_drops_receipts_outside_lock() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct DropOrderReceipt {
        done: Arc<AtomicBool>,
        epochs_lock: Arc<Mutex<SharedViewEpochs<DropOrderReceipt>>>,
        dropped: Arc<AtomicUsize>,
        dropped_while_locked: Arc<AtomicBool>,
    }

    impl Drop for DropOrderReceipt {
        fn drop(&mut self) {
            if self.epochs_lock.try_lock().is_err() {
                self.dropped_while_locked.store(true, Ordering::SeqCst);
            }
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    let epochs: Arc<Mutex<SharedViewEpochs<DropOrderReceipt>>> = Arc::new(Mutex::new(SharedViewEpochs::new()));
    let done = Arc::new(AtomicBool::new(true));
    let dropped = Arc::new(AtomicUsize::new(0));
    let dropped_while_locked = Arc::new(AtomicBool::new(false));
    {
        let mut g = epochs.lock().unwrap();
        let e1 = g.reserve();
        let e2 = g.reserve();
        g.attach(
            e1,
            DropOrderReceipt {
                done: Arc::clone(&done),
                epochs_lock: Arc::clone(&epochs),
                dropped: Arc::clone(&dropped),
                dropped_while_locked: Arc::clone(&dropped_while_locked),
            },
        );
        g.attach(
            e2,
            DropOrderReceipt {
                done: Arc::clone(&done),
                epochs_lock: Arc::clone(&epochs),
                dropped: Arc::clone(&dropped),
                dropped_while_locked: Arc::clone(&dropped_while_locked),
            },
        );
    }

    let mut mutated = false;
    let out = with_quiescent_epochs(
        true,
        &epochs,
        |r| r.done.load(Ordering::SeqCst),
        || {
            // While `mutation` runs, `epochs` lock is still held, so extracted receipts must NOT have dropped yet!
            assert_eq!(dropped.load(Ordering::SeqCst), 0);
            mutated = true;
            42u32
        },
    );
    assert_eq!(out, Some(42));
    assert!(mutated);
    assert_eq!(dropped.load(Ordering::SeqCst), 2, "completed receipts must drop after epochs unlocks");
    assert!(
        !dropped_while_locked.load(Ordering::SeqCst),
        "no receipt may drop while SHARED_VIEW_EPOCHS lock is held"
    );
}

#[test]
fn tracked_srvs_by_resource_candidates_match_full_scan() {
    let mut tracked = TrackedSrvs::default();
    let res_single = 0xAA01usize;
    let res_multi = 0xAA02usize;
    let res_absent = 0xAA99usize;

    tracked.write(srv_slot(1, 0), Some(tracked_entry(res_single, 0x10)));
    tracked.write(srv_slot(1, 1), Some(tracked_entry(res_multi, 0x20)));
    tracked.write(srv_slot(1, 2), Some(tracked_entry(res_multi, 0x21)));
    tracked.write(srv_slot(2, 5), Some(tracked_entry(res_multi, 0x22)));
    for i in 0..24u32 {
        tracked.write(srv_slot(3, i), Some(tracked_entry(0xBB00 + i as usize, 0x100 + i as u64)));
    }

    assert!(tracked.has_resource(res_single));
    assert!(tracked.has_resource(res_multi));
    assert!(!tracked.has_resource(res_absent));

    let now = std::time::Instant::now();
    let mut targets = HashMap::new();
    targets.insert(res_single, now);
    targets.insert(res_multi, now);
    targets.insert(res_absent, now);

    let mut done = HashSet::new();
    let mut indexed = tracked.collect_candidates_for_resources(&targets, &done);
    let mut full_scan: Vec<(SrvSlot, u64)> = tracked
        .by_slot
        .iter()
        .filter(|(&slot, entry)| targets.contains_key(&entry.resource) && !done.contains(&(slot, entry.generation)))
        .map(|(&slot, entry)| (slot, entry.generation))
        .collect();
    indexed.sort_by_key(|&(s, g)| (s.heap_generation, s.slot, g));
    full_scan.sort_by_key(|&(s, g)| (s.heap_generation, s.slot, g));
    assert_eq!(indexed, full_scan);
    assert_eq!(indexed.len(), 4);

    tracked.mark_done_pairs_for_resources(&targets, &mut done);
    assert!(tracked.pending_generation_targets(&targets, &done).is_empty());
    // Same resource and slot, newer descriptor. The old write cannot acknowledge it.
    let replaced = srv_slot(1, 0);
    let mut raced = TrackedSrvs::default();
    raced.write(replaced, Some(tracked_entry(res_single, 0x10)));
    let old = raced.collect_candidates_for_resources(&targets, &HashSet::new()).into_iter().collect();
    raced.write(replaced, Some(tracked_entry(res_single, 0x10)));
    assert_eq!(raced.pending_generation_targets(&targets, &old), vec![(res_single, now)]);
    let new = raced.collect_candidates_for_resources(&targets, &old).into_iter().collect();
    assert!(raced.pending_generation_targets(&targets, &new).is_empty());
    raced.write(replaced, Some(tracked_entry(0xBB01, 0x20)));
    assert!(raced.pending_generation_targets(&targets, &old).is_empty());
    assert!(tracked.collect_candidates_for_resources(&targets, &done).is_empty());

    // Rewriting one slot of `res_multi` advances its generation so only that updated slot returns.
    tracked.write(srv_slot(1, 2), Some(tracked_entry(res_multi, 0x29)));
    let next = tracked.collect_candidates_for_resources(&targets, &done);
    assert_eq!(next.len(), 1);
    assert_eq!(next[0].0, srv_slot(1, 2));
}

#[test]
fn quiescent_epochs_wait_condvar_wake_writer_fair_drain_and_abort() {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let epochs: Arc<Mutex<SharedViewEpochs<FakeReceipt>>> = Arc::new(Mutex::new(SharedViewEpochs::new()));
    let cv = Arc::new(std::sync::Condvar::new());

    // 1. Condvar wakes promptly when a `Reserved` epoch is cancelled.
    let ep_res = epochs.lock().unwrap().reserve();
    let epochs_c = Arc::clone(&epochs);
    let cv_c = Arc::clone(&cv);
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(8));
        epochs_c.lock().unwrap().cancel(ep_res);
        cv_c.notify_all();
    });
    let res = with_quiescent_epochs_wait_with(
        true,
        &epochs,
        Some(&cv),
        fake_complete,
        |_, _| true,
        false,
        || false,
        Duration::from_millis(250),
        || 11u32,
    );
    canceller.join().unwrap();
    assert_eq!(res, Ok(11));

    // 2. Writer-fair drain gate breaks continuous multi-thread producer starvation.
    let stop = Arc::new(AtomicBool::new(false));
    let produced = Arc::new(AtomicUsize::new(0));
    let epochs_p = Arc::clone(&epochs);
    let cv_p = Arc::clone(&cv);
    let stop_p = Arc::clone(&stop);
    let produced_p = Arc::clone(&produced);
    let producer = std::thread::spawn(move || {
        while !stop_p.load(Ordering::Acquire) {
            let ep = reserve_shared_view_epoch_on(&epochs_p, &cv_p, fake_complete, || false);
            let fence = Arc::new(AtomicU64::new(0));
            {
                let mut g = epochs_p.lock().unwrap();
                g.attach(ep, FakeReceipt { fence: Arc::clone(&fence), value: 1 });
            }
            cv_p.notify_all();
            produced_p.fetch_add(1, Ordering::Release);
            std::thread::sleep(Duration::from_millis(2));
            fence.store(1, Ordering::Release);
        }
    });

    while produced.load(Ordering::Acquire) < 2 {
        std::thread::yield_now();
    }
    let drained = with_quiescent_epochs_wait_with(
        true,
        &epochs,
        Some(&cv),
        fake_complete,
        |receipts, deadline| {
            while !receipts.iter().all(fake_complete) {
                if Instant::now() >= deadline {
                    return false;
                }
                std::thread::sleep(Duration::from_micros(250));
            }
            true
        },
        true,
        || false,
        Duration::from_millis(500),
        || 77u32,
    );
    assert_eq!(drained, Ok(77), "writer-fair drain gate must stop continuous submissions from starving rewrite");
    assert_eq!(epochs.lock().unwrap().draining, 0, "drain gate must reset to 0 after mutation");

    // Producer must resume immediately after drain finishes.
    let after_drain = produced.load(Ordering::Acquire);
    let t_resume = Instant::now();
    while produced.load(Ordering::Acquire) == after_drain {
        assert!(t_resume.elapsed() < Duration::from_millis(500), "producer did not resume after drain gate released");
        std::thread::yield_now();
    }
    stop.store(true, Ordering::Release);
    producer.join().unwrap();

    // 3. Deadlock-safe bypass (`bypass_drain_gate == true`) and immediate `should_abort`.
    {
        let mut g = epochs.lock().unwrap();
        g.pending.clear();
        g.draining = 1;
    }
    let ep_bypass = reserve_shared_view_epoch_on(&epochs, &cv, fake_complete, || true);
    let stuck_fence = Arc::new(AtomicU64::new(0));
    {
        let mut g = epochs.lock().unwrap();
        g.draining = 0;
        g.attach(ep_bypass, FakeReceipt { fence: Arc::clone(&stuck_fence), value: 1 });
    }
    let t_abort = Instant::now();
    let aborted = with_quiescent_epochs_wait_with(
        true,
        &epochs,
        Some(&cv),
        fake_complete,
        |_, _| true,
        true,
        || true,
        Duration::from_millis(500),
        || 99u32,
    );
    assert_eq!(aborted, Err(QuiesceError::TimedOut));
    assert!(t_abort.elapsed() < Duration::from_millis(100), "should_abort must return immediately");
    assert_eq!(epochs.lock().unwrap().draining, 0);
}

#[test]
fn tracked_srv_rewrite_keeps_temporarily_refused_clamped_slots_until_unclamped() {
    struct Cleanup {
        saved: Option<TrackedSrvs>,
        prev_enabled: bool,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            *TRACKED_SRVS.lock().unwrap() = self.saved.take();
            SRV_TRACKING_FOR_TEST.store(self.prev_enabled, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _cleanup = Cleanup {
        saved: TRACKED_SRVS.lock().unwrap().take(),
        prev_enabled: SRV_TRACKING_FOR_TEST.swap(true, std::sync::atomic::Ordering::Relaxed),
    };

    let res = 0x5555_1000usize;
    let slot_clamped = srv_slot(199, 0);
    let slot_clean = srv_slot(199, 1);
    let mut tracked = TrackedSrvs::default();
    tracked.write(slot_clamped, Some(tracked_entry(res, 0x10)));
    tracked.write(slot_clean, Some(tracked_entry(res + 0x100, 0x20)));
    let snap_clamped = tracked.by_slot[&slot_clamped];
    let snap_clean = tracked.by_slot[&slot_clean];
    *TRACKED_SRVS.lock().unwrap() = Some(tracked);

    // Pass 1 (remove_after = true): slot_clamped receives a temporary refused_min_mip clamp and
    // is added to keep_slots -> MUST remain in TRACKED_SRVS; slot_clean is removed immediately.
    let res1 = run_exact_tracked_srv_mutations_locked_keeping(
        vec![(slot_clamped, snap_clamped.generation), (slot_clean, snap_clean.generation)],
        |slot, _| {
            let s = if slot == slot_clamped { snap_clamped } else { snap_clean };
            Some((s, (), ()))
        },
        |_| vec![Some(snap_clamped.words), Some(snap_clean.words)],
        true,
        |valid, keep| {
            assert_eq!(valid.len(), 2);
            keep.insert((slot_clamped, snap_clamped.generation));
            valid.len()
        },
    );
    assert_eq!(res1, Some(2));
    {
        let g = TRACKED_SRVS.lock().unwrap();
        let t = g.as_ref().unwrap();
        assert!(t.by_slot.contains_key(&slot_clamped), "temporarily refused-clamped slot must remain tracked");
        assert!(!t.by_slot.contains_key(&slot_clean), "unclamped slot must be removed when remove_after=true");
    }

    // Pass 2 (after retry clears refused_min_mip == 0): keep_slots stays empty -> slot_clamped is
    // rewritten back to unclamped ResourceMinLODClamp and cleanly removed from TRACKED_SRVS.
    let res2 = run_exact_tracked_srv_mutations_locked_keeping(
        vec![(slot_clamped, snap_clamped.generation)],
        |_, _| Some((snap_clamped, (), ())),
        |_| vec![Some(snap_clamped.words)],
        true,
        |valid, _keep| valid.len(),
    );
    assert_eq!(res2, Some(1));
    assert!(
        !TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot_clamped),
        "slot must be removed once temporary refused clamp clears"
    );
}

use super::*;

#[test]
fn before_execute_queue_caches_only_a_successful_device_lookup() {
    let state = BeforeExecuteQueue::<u32>::default();
    let calls = std::cell::Cell::new(0);
    for _ in 0..2 {
        let _serial = state.serial.lock().unwrap();
        assert_eq!(state.cached_or_try_device(|| {
            calls.set(calls.get() + 1);
            Some(17)
        }).copied(), Some(17));
    }
    assert_eq!(calls.get(), 1);
}

#[test]
fn before_execute_queue_retries_failed_and_null_device_lookups() {
    let state = BeforeExecuteQueue::<u32>::default();
    let calls = std::cell::Cell::new(0);
    let lookup = || {
        calls.set(calls.get() + 1);
        (calls.get() == 3).then_some(23)
    };
    for expected in [None, None, Some(23), Some(23)] {
        let _serial = state.serial.lock().unwrap();
        assert_eq!(state.cached_or_try_device(lookup).copied(), expected);
    }
    assert_eq!(calls.get(), 3);
}

#[test]
fn removing_before_execute_queue_makes_reused_address_fresh() {
    let gates = Mutex::new(HashMap::<usize, Arc<BeforeExecuteQueue<u32>>>::new());
    let old = Arc::new(BeforeExecuteQueue::default());
    {
        let _serial = old.serial.lock().unwrap();
        assert_eq!(old.cached_or_try_device(|| Some(29)).copied(), Some(29));
    }
    gates.lock().unwrap().insert(5, old);
    drop(remove_wait_gate(&gates, 5));

    let fresh = gates.lock().unwrap().entry(5).or_default().clone();
    assert!(fresh.device.get().is_none());
    let _serial = fresh.serial.lock().unwrap();
    assert_eq!(fresh.cached_or_try_device(|| Some(31)).copied(), Some(31));
}

struct RegistryLockCheckingOwner {
    id: usize,
    gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>>,
    dropped_outside_lock: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for RegistryLockCheckingOwner {
    fn drop(&mut self) {
        self.dropped_outside_lock.store(self.gates.try_lock().is_ok(), std::sync::atomic::Ordering::Relaxed);
    }
}

#[test]
fn removed_before_execute_owner_drops_outside_registry_lock() {
    let gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>> = Arc::new(Mutex::new(HashMap::new()));
    let dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let state = Arc::new(BeforeExecuteQueue::default());
    {
        let _serial = state.serial.lock().unwrap();
        state.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
            id: 37,
            gates: gates.clone(),
            dropped_outside_lock: dropped_outside_lock.clone(),
        }));
    }
    gates.lock().unwrap().insert(7, state);
    drop(remove_wait_gate(&gates, 7));
    assert!(dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn retained_before_execute_queue_survives_concurrent_key_reuse() {
    let gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>> = Arc::new(Mutex::new(HashMap::new()));
    let old_dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let old = Arc::new(BeforeExecuteQueue::default());
    {
        let _serial = old.serial.lock().unwrap();
        old.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
            id: 41,
            gates: gates.clone(),
            dropped_outside_lock: old_dropped_outside_lock.clone(),
        }));
    }
    gates.lock().unwrap().insert(9, old.clone());

    let (retained_tx, retained_rx) = std::sync::mpsc::channel();
    let (reused_tx, reused_rx) = std::sync::mpsc::channel();
    let retained = std::thread::spawn(move || {
        let _serial = old.serial.lock().unwrap();
        let owner = old.cached_or_try_device(|| None).unwrap();
        retained_tx.send(owner.id).unwrap();
        reused_rx.recv().unwrap();
        assert_eq!(owner.id, 41);
    });

    assert_eq!(retained_rx.recv().unwrap(), 41);
    drop(remove_wait_gate(&gates, 9));
    assert!(!old_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));

    let fresh_dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let fresh = Arc::new(BeforeExecuteQueue::default());
    {
        let _serial = fresh.serial.lock().unwrap();
        let owner = fresh.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
            id: 43,
            gates: gates.clone(),
            dropped_outside_lock: fresh_dropped_outside_lock.clone(),
        })).unwrap();
        assert_eq!(owner.id, 43);
    }
    gates.lock().unwrap().insert(9, fresh.clone());
    reused_tx.send(()).unwrap();
    retained.join().unwrap();
    assert!(old_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));

    drop(remove_wait_gate(&gates, 9));
    drop(fresh);
    assert!(fresh_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn before_execute_timing_is_one_thread_local_activity_sample() {
    drop(take_before_execute_timing());
    assert!(!before_execute_timing_active());
    begin_before_execute_timing();
    begin_before_execute_timing();
    record_before_execute_timing(BeforeExecuteTiming {
        gate_wait: std::time::Duration::from_micros(3),
        calls: 1,
        device_cache_hits: 1,
        mapping_waits: 1,
        ..Default::default()
    });
    record_before_execute_timing(BeforeExecuteTiming {
        state: std::time::Duration::from_micros(7),
        calls: 1,
        device_queries: 1,
        reclaim_passes: 1,
        ..Default::default()
    });
    let timing = take_before_execute_timing().unwrap();
    assert_eq!(timing.gate_wait, std::time::Duration::from_micros(3));
    assert_eq!(timing.state, std::time::Duration::from_micros(7));
    assert_eq!((timing.calls, timing.device_cache_hits, timing.device_queries), (2, 1, 1));
    assert_eq!((timing.mapping_waits, timing.reclaim_passes), (1, 1));
    assert!(!before_execute_timing_active());
}

#[test]
fn before_execute_queue_sync_gen_tracks_work_gen_and_resets_on_remove() {
    // An unordered compaction in another test would force both generation reads to zero.
    let _vram = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gates = Mutex::new(HashMap::<usize, Arc<BeforeExecuteQueue<u32>>>::new());
    let gate = gates.lock().unwrap().entry(11).or_default().clone();
    let gen0 = current_submit_work_gen();
    assert_ne!(gen0, 0);
    assert!(!gate.is_synced_to(gen0), "fresh queue must start unsynchronized");
    assert!(!gate.is_synced_to(0), "zero generation never counts as synced");

    gate.mark_synced(gen0);
    assert!(gate.is_synced_to(gen0));

    // Any mapping or physical-remap bump invalidates the cached generation immediately.
    bump_submit_work_gen();
    let gen1 = current_submit_work_gen();
    assert!(gen1 > gen0);
    assert!(!gate.is_synced_to(gen1));

    gate.mark_synced(gen1);
    assert!(gate.is_synced_to(gen1));

    // Removing the queue gate (as `forget_queue` does on destruction) forces a reused address
    // to start fresh and unsynchronized.
    drop(remove_wait_gate(&gates, 11));
    let reused = gates.lock().unwrap().entry(11).or_default().clone();
    assert!(!reused.is_synced_to(gen1));
}

#[test]
fn mapped_dirty_and_held_unmap_insertions_invalidate_upload_sync_gen() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gate = BeforeExecuteQueue::<u32>::default();

    // Sync queue to current generation before any dirty/held insertion.
    let gen0 = current_submit_work_gen();
    gate.mark_synced(gen0);
    assert!(gate.is_synced_to(gen0));

    // Inserting into `MappedDirtySet` (e.g. failed rebind after cancelling a `phys_dirty`
    // `HeldUnmap`) must bump `SUBMIT_WORK_GEN` immediately, invalidating the fast path.
    let mut dirty = MappedDirtySet::new();
    assert!(dirty.insert(0x1000));
    let gen1 = current_submit_work_gen();
    assert!(gen1 > gen0, "MappedDirtySet::insert must bump SUBMIT_WORK_GEN");
    assert!(!gate.is_synced_to(gen1));

    // Re-inserting an existing key also bumps `SUBMIT_WORK_GEN`.
    gate.mark_synced(gen1);
    assert!(!dirty.insert(0x1000));
    let gen2 = current_submit_work_gen();
    assert!(gen2 > gen1, "re-inserting a mapped_dirty key must still bump SUBMIT_WORK_GEN");
    assert!(!gate.is_synced_to(gen2));
    assert!(dirty.remove(&0x1000));
    assert!(dirty.is_empty());

    // Queueing a `HeldUnmap` must bump both `HELD_UNMAPS_COUNT` and `SUBMIT_WORK_GEN`,
    // invalidating any queue that previously synced while `held_unmaps` was empty.
    {
        let _pages_guard = PAGES.lock().unwrap_or_else(|e| e.into_inner());
        gate.mark_synced(gen2);
        let held_before = held_unmaps_count_for_test();
        let mut held: HeldUnmapList<u32> = HeldUnmapList::new();
        held.push(42);
        let gen3 = current_submit_work_gen();
        assert!(gen3 > gen2, "HeldUnmapList::push must bump SUBMIT_WORK_GEN");
        assert_eq!(held_unmaps_count_for_test(), held_before + 1);
        assert!(!gate.is_synced_to(gen3));
        assert_eq!(held.swap_remove(0), 42);
        assert_eq!(held_unmaps_count_for_test(), held_before);
    }

    // `can_mark_submit_synced` must refuse to cache `synced_work_gen` whenever `mapped_dirty`,
    // `held_unmaps`, or an undrained physical remap remains pending.
    assert!(can_mark_submit_synced(true, true, true, 7, 7));
    assert!(can_mark_submit_synced(true, true, false, 9, 7));
    assert!(!can_mark_submit_synced(false, true, true, 7, 7));
    assert!(!can_mark_submit_synced(true, false, true, 7, 7));
    assert!(!can_mark_submit_synced(true, false, false, 7, 7));
    assert!(!can_mark_submit_synced(true, true, true, 8, 7));
}

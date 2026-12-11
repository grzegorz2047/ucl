use super::*;

#[test]
fn aligned_list_addresses_reach_many_bind_shards() {
    let shards = (0..256).map(|index| state_shard_index(0x7100_0000 + index * 16)).collect::<HashSet<_>>();
    assert!(shards.len() >= STATE_SHARDS / 2, "aligned list addresses reached only {} shards", shards.len());
}

#[test]
fn busy_bind_shard_does_not_block_an_unrelated_shard() {
    let first = 0x7E57_BA00usize;
    let second = (1..STATE_SHARDS)
        .map(|index| first + index * 16)
        .find(|&key| state_shard_index(key) != state_shard_index(first))
        .expect("shard mixer did not distribute aligned keys");
    let shard = STATES.shards[state_shard_index(first)].lock().unwrap();
    let (sent, received) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        drop(STATES.get_or_insert(second));
        sent.send(()).unwrap();
    });
    received.recv_timeout(Duration::from_secs(1)).expect("unrelated bind shard blocked");
    worker.join().unwrap();
    drop(shard);
    drop(STATES.remove(second));
}

#[test]
fn busy_list_state_does_not_block_another_list_in_the_same_shard() {
    let keys = (0..256).map(|index| Box::new(index as u8)).collect::<Vec<_>>();
    let mut seen = HashMap::new();
    let (first, second) = keys
        .iter()
        .map(|key| (&**key as *const u8) as usize)
        .find_map(|key| seen.insert(state_shard_index(key), key).map(|first| (first, key)))
        .expect("allocator did not provide two keys in one shard");
    let first_entry = STATES.get_or_insert(first);
    drop(STATES.get_or_insert(second));
    let state = first_entry.state.lock().unwrap();
    let (sent, received) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        with(second as *mut c_void, |state| state.pso = 0x7E57_D201);
        sent.send(()).unwrap();
    });
    received.recv_timeout(Duration::from_secs(1)).expect("unrelated list state blocked");
    worker.join().unwrap();
    drop(state);
    drop(STATES.remove(first));
    drop(STATES.remove(second));
}

#[test]
fn forget_then_same_address_create_uses_a_fresh_entry() {
    let key = Box::new(0u8);
    let list = (&*key as *const u8) as *mut c_void;
    reset(list, 0, 0x7E57_D211);
    let old = STATES.get(list as usize).unwrap();
    forget(list);
    reset(list, 0, 0x7E57_D212);
    let new = STATES.get(list as usize).unwrap();
    assert!(!Arc::ptr_eq(&old, &new));
    old.state.lock().unwrap().pso = 0x7E57_D213;
    assert_eq!(tracked_pso(list), 0x7E57_D212, "orphaned state changed the replacement");
    forget(list);
}

#[test]
fn warm_bind_cache_does_not_take_the_registry_shard() {
    let key = Box::new(0u8);
    let list = (&*key as *const u8) as usize;
    reset(list as *mut c_void, 0, 0x7E57_D221);
    let (ready_tx, ready_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        assert_eq!(with(list as *mut c_void, |state| state.pso), 0x7E57_D221);
        ready_tx.send(()).unwrap();
        continue_rx.recv().unwrap();
        done_tx.send(with(list as *mut c_void, |state| state.pso)).unwrap();
    });
    ready_rx.recv_timeout(Duration::from_secs(1)).expect("cache worker did not warm its entry");
    let shard = STATES.shards[state_shard_index(list)].lock().unwrap();
    continue_tx.send(()).unwrap();
    assert_eq!(done_rx.recv_timeout(Duration::from_secs(1)).expect("warm cache took its registry shard"), 0x7E57_D221);
    drop(shard);
    worker.join().unwrap();
    forget(list as *mut c_void);
}

#[test]
fn tls_cache_keeps_four_entries() {
    let mut cache = BindStateCache { entries: [const { None }; STATE_CACHE_ENTRIES], next: 0 };
    let entries = (0..=STATE_CACHE_ENTRIES).map(|_| Arc::new(BindEntry::default())).collect::<Vec<_>>();
    for (key, entry) in entries.iter().take(STATE_CACHE_ENTRIES).enumerate() {
        cache.insert(key, entry);
    }
    for key in 0..STATE_CACHE_ENTRIES {
        assert!(Arc::ptr_eq(&cache.get(key).unwrap(), &entries[key]));
    }
    cache.insert(STATE_CACHE_ENTRIES, &entries[STATE_CACHE_ENTRIES]);
    assert!(cache.get(0).is_none(), "FIFO cache did not evict its oldest entry");
    for key in 1..=STATE_CACHE_ENTRIES {
        assert!(Arc::ptr_eq(&cache.get(key).unwrap(), &entries[key]));
    }
}

#[test]
fn cross_thread_cache_rejects_a_reused_address() {
    let key = Box::new(0u8);
    let list = (&*key as *const u8) as usize;
    reset(list as *mut c_void, 0, 0x7E57_D231);
    let old = STATES.get(list).unwrap();
    let (ready_tx, ready_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        assert_eq!(with(list as *mut c_void, |state| state.pso), 0x7E57_D231);
        ready_tx.send(()).unwrap();
        continue_rx.recv().unwrap();
        with(list as *mut c_void, |state| state.pso)
    });
    ready_rx.recv_timeout(Duration::from_secs(1)).expect("cache worker did not warm its entry");
    forget(list as *mut c_void);
    reset(list as *mut c_void, 0, 0x7E57_D232);
    continue_tx.send(()).unwrap();
    assert_eq!(worker.join().unwrap(), 0x7E57_D232, "worker reused its orphaned cache entry");
    assert!(!old.live.load(Ordering::Acquire));
    forget(list as *mut c_void);
}

#[test]
fn cross_thread_cache_observes_reset_on_the_live_entry() {
    let key = Box::new(0u8);
    let list = (&*key as *const u8) as usize;
    reset(list as *mut c_void, 0, 0x7E57_D241);
    let (ready_tx, ready_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        assert_eq!(with(list as *mut c_void, |state| state.pso), 0x7E57_D241);
        ready_tx.send(()).unwrap();
        continue_rx.recv().unwrap();
        with(list as *mut c_void, |state| state.pso)
    });
    ready_rx.recv_timeout(Duration::from_secs(1)).expect("cache worker did not warm its entry");
    reset(list as *mut c_void, 0, 0x7E57_D242);
    continue_tx.send(()).unwrap();
    assert_eq!(worker.join().unwrap(), 0x7E57_D242);
    forget(list as *mut c_void);
}

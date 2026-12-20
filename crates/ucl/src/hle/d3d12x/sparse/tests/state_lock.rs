use super::*;

#[test]
fn mirror_backing_counts_only_private_tiles_and_unions_cpu_pages() {
    let mut mapped = FxHashMap::default();
    let mut mirrors = FxHashMap::default();
    let mut pinned = FxHashMap::default();
    let mut aliases = FxHashMap::default();
    let a = 0x100 * TILE;
    let b = 0x200 * TILE;
    mirrors.insert(a, vec![1, 2, 3, 4, 5, 6, 7]);
    mirrors.insert(b, vec![8, 9]);
    for (w, src, tile, holes) in [
        (1, a, (0, 0), 0xFFFE), (2, a, (0, 1), 0xFFFC), // two private L1 copies, two CPU pages
        (3, a, (1, 0), 0xFFFE),                         // L0 over the same source
        (4, a, LAZY, 0), (5, b, (0, 3), 0), (6, 0, (0, 4), 0), // lazy, stale, own; 7 unmapped
        (8, b, (0, 2), 0xFFFE), (9, b, (0, 2), 0xFFFE), // shared pool tile
    ] {
        mapped.insert(w, TileEntry { src, ..TileEntry::with_holes(tile, holes) });
    }
    pinned.insert((0, 0), 1);
    aliases.insert((0, 2), [8, 9].into_iter().collect());
    let b = mirror_backing(&mirrors, &mapped, &pinned, &aliases, |h| h == 1);
    assert_eq!(b, MirrorBacking {
        private_l1: 2, private_l0: 1, alias_refs: 2, pinned_l1: 1,
        unpinned_partial_l1: 1, source_pages: 3,
    });
}

#[test]
fn memory_counts_committed_pages_and_separates_devices_and_retired_pools() {
    let holes = [0xFFFE, 0xFFF0].into_iter(); // one committed page, then four
    let (pools, occupied, retired, committed) = memory_byte_counts(7, 7, 1, 60, 1, holes);
    assert_eq!(pools, POOL_TILES as usize * TILE);
    assert_eq!(occupied, 4 * TILE, "occupied video tiles are independent of CPU page commitment");
    assert_eq!(retired, POOL_TILES as usize * TILE, "the retired pool is not also active");
    assert_eq!(committed, 5 * PAGE, "holes in a 64 KiB tile do not consume CPU commit");
    assert_eq!(memory_byte_counts(8, 7, 1, 60, 1, [0].into_iter()), (0, 0, 0, 0));
}

/// `queue()` answers while the state's lock is held: a resource's last `Release` asks for
/// it (`late_release::drain_known`) from inside a D3D12 call that the lock's holder can be
/// waiting for (a list's `Reset` against an upload's allocator `Reset`, with `UCL_DRED=1`).
#[test]
fn the_queue_is_answered_while_the_state_is_locked() {
    let held = STATE.lock().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let asked = std::thread::spawn(move || {
        let _ = queue();
        let _ = tx.send(());
    });
    let answered = rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok();
    drop(held);
    asked.join().unwrap();
    assert!(answered, "queue() waited for the sparse state's lock");
}

/// A submit gets the lock soon although another thread takes it again and again for 0.2 ms each.
#[test]
fn a_submit_is_let_in_before_the_commits() {
    use std::sync::atomic::AtomicUsize;
    let (m, waiting, stop) = (Mutex::new(0u64), AtomicUsize::new(0), AtomicBool::new(false));
    std::thread::scope(|s| {
        s.spawn(|| {
            while !stop.load(Ordering::Acquire) {
                let mut g = lock_in_turn(&m, &waiting);
                *g += 1;
                let t = std::time::Instant::now();
                while t.elapsed().as_micros() < 200 {
                    std::hint::spin_loop();
                }
            }
        });
        while *m.lock().unwrap() == 0 {
            std::thread::yield_now();
        }
        let mut turns: Vec<u64> = Vec::new();
        for _ in 0..20 {
            let before = *lock_first(&m, &waiting);
            std::thread::sleep(std::time::Duration::from_millis(2));
            let after = *lock_first(&m, &waiting);
            // (the turns the other thread had while this one slept and waited)
            turns.push(after - before);
        }
        stop.store(true, Ordering::Release);
        turns.sort_unstable();
        // 2 ms of sleep are 10 turns; without the rule a waiting thread stood behind hundreds
        assert!(turns[10] < 60, "the other thread's turns before a submit had the lock: {turns:?}");
    });
    assert_eq!(waiting.load(Ordering::Acquire), 0);
}

/// A thread that only tries the lock (a fence look settling copies back) does not take it while
/// a submit waits for it, when it gives way; without that it takes it at once. Its time giving
/// way does not count against its budget, but it does not give way for ever.
#[test]
fn a_thread_that_tries_the_lock_gives_way_to_a_waiting_submit() {
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;
    let (m, waiting) = (Mutex::new(()), AtomicUsize::new(0));
    // nobody waits: had at once either way
    assert!(try_lock_giving_way(&m, &waiting, Duration::from_millis(5), true).is_some());
    assert!(try_lock_giving_way(&m, &waiting, Duration::from_millis(5), false).is_some());
    // a submit waits for 8 ms: the lock, free all along, is not taken in the first 5 ms
    waiting.store(1, Ordering::Release);
    let t0 = std::time::Instant::now();
    let got = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(8));
            waiting.store(0, Ordering::Release);
        });
        try_lock_giving_way(&m, &waiting, Duration::from_millis(5), true).is_some()
    });
    let took = t0.elapsed();
    assert!(got, "the lock was free once the submit was done");
    assert!(took >= Duration::from_millis(5), "taken after {took:?}, while the submit waited");
    // a submit that never stops waiting: it is given way to for the budget, then tried
    waiting.store(1, Ordering::Release);
    let t0 = std::time::Instant::now();
    assert!(try_lock_giving_way(&m, &waiting, Duration::from_millis(3), true).is_some());
    assert!(t0.elapsed() >= Duration::from_millis(3));
    assert!(try_lock_giving_way(&m, &waiting, Duration::from_millis(3), false).is_some());
    // held by another thread: given up after the budget (and the time given way)
    let held = m.lock().unwrap();
    let t0 = std::time::Instant::now();
    let got = std::thread::scope(|s| s.spawn(|| try_lock_giving_way(&m, &waiting, Duration::from_millis(3), true).is_some()).join().unwrap());
    assert!(!got);
    assert!(t0.elapsed() >= Duration::from_millis(6), "gave up after {:?}", t0.elapsed());
    drop(held);
}

/// A mapping put off does not wait for the title's next submit: a CPU signal sends it, and
/// without one it goes a few milliseconds after the commit (work the title submitted before
/// may reach the memory once a value the CPU writes lets it run).
#[test]
fn a_mapping_put_off_is_sent_without_a_submit() {
    if super::super::super::backend() != super::super::super::Backend::Real {
        return;
    }
    // `send_pending()` uses a 2 ms `STATE.try_lock()` budget so a CPU fence signal under `STATE`
    // cannot deadlock; isolate in a child process so no parallel test holding global `STATE`
    // (such as `the_queue_is_answered_while_the_state_is_locked` or GPU-work tests in other
    // modules) can make `send_pending()` return early before flushing `s.pending`.
    const CHILD: &str = "UCL_TEST_SPARSE_SEND_PENDING_CHILD";
    if std::env::var(CHILD).is_err() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::sparse::tests::state_lock::a_mapping_put_off_is_sent_without_a_submit",
            CHILD,
            "deferred sparse tile mappings sent without a submit",
        );
        return;
    }
    unsafe {
        let _ = super::super::super::real::device_raw();
        // (a device without sparse windows: commits wait for one, nothing is put off)
        if STATE.lock().unwrap().is_none() {
            crate::gpu::recomp::runner::child_skip("no GPU");
        }
        let Some((at, len)) = alloc(64 * TILE, TILE) else { return };
        let put_off = || STATE.lock().unwrap().as_ref().is_some_and(|s| s.pending.iter().any(|t| (at..at + len).contains(t)));
        let mapped = || STATE.lock().unwrap().as_ref().is_some_and(|s| (at..at + len).step_by(TILE).all(|t| s.mapped.contains_key(&t)));
        send_pending();
        assert!(mapped() && !put_off(), "a CPU signal sends what is put off");
        decommitted(at, len);
        VirtualFree(at as *mut c_void, len, MEM_DECOMMIT);
        // (as a submit does: the tiles unmapped, so the next commit needs mappings again)
        if let Some(s) = STATE.lock().unwrap().as_mut() {
            s.flush_parked();
        }
        assert!(!VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE).is_null());
        committed(at, len);
        let t0 = std::time::Instant::now();
        while put_off() {
            assert!(t0.elapsed().as_secs() < 5, "nothing sent the mappings");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(mapped());
        assert!(free(at));
    }
}

#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn busy_pool_does_not_delay_an_independent_caller() {
    if pool().is_none() {
        return;
    }
    let lease = ONE.lock().unwrap_or_else(|err| err.into_inner());
    let (sent, received) = std::sync::mpsc::channel();
    let caller = std::thread::spawn(move || {
        let expected_thread = std::thread::current().id();
        let hits = AtomicUsize::new(0);
        let shares = run(10, &|_| {
            if std::thread::current().id() == expected_thread {
                hits.fetch_add(1, Ordering::Relaxed);
            }
        });
        sent.send((hits.into_inner(), shares.by_caller)).unwrap();
    });
    let result = received.recv_timeout(Duration::from_secs(2));
    drop(lease);
    caller.join().unwrap();
    assert_eq!(result.unwrap(), (10, 10));
}

#[test]
fn every_item_runs_once() {
    for items in [0usize, 1, 2, 7, 64, 1000] {
        let hits: Vec<AtomicUsize> = (0..items).map(|_| AtomicUsize::new(0)).collect();
        run(items, &|i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "{items} items");
    }
    // many runs one after the other, with the same workers
    for _ in 0..200 {
        let n = AtomicUsize::new(0);
        run(20, &|_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 20);
    }
}

/// An item that panics, on the caller or on a worker, panics `run` (its work was not done), and
/// the workers are back first; the pool works on after it.
#[test]
fn a_panicking_item_panics_the_run() {
    for items in [2usize, 7, 64, 1000] {
        for bad in [0, items - 1] {
            let r = std::panic::catch_unwind(|| {
                run(items, &|i| {
                    if i == bad {
                        panic!("item {i} of {items}");
                    }
                })
            });
            assert!(r.is_err(), "item {bad} of {items}");
        }
    }
    let n = AtomicUsize::new(0);
    run(20, &|_| {
        n.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(n.load(Ordering::Relaxed), 20);
}

#[test]
fn the_caller_and_the_workers_did_every_item() {
    for items in [0usize, 1, 2, 7, 64, 1000] {
        for _ in 0..20 {
            let s = run(items, &|_| std::hint::black_box(()));
            assert_eq!(s.by_caller + s.by_workers, items, "{s:?}");
            // (a worker's first item is when it is counted as begun)
            assert_eq!(s.first.is_some(), s.by_workers > 0, "{s:?}");
        }
    }
    // items that take a while: the workers have time to take some
    let s = run(64, &|_| std::thread::sleep(std::time::Duration::from_micros(200)));
    assert_eq!(s.by_caller + s.by_workers, 64, "{s:?}");
}

#[test]
fn default_copy_threads_scales_safely_with_core_count() {
    assert_eq!(default_copy_threads_for(true, 16), 2);
    assert_eq!(default_copy_threads_for(false, 2), 1);
    assert_eq!(default_copy_threads_for(false, 4), 3);
    assert_eq!(default_copy_threads_for(false, 6), 4);
    assert_eq!(default_copy_threads_for(false, 8), 4);
    assert_eq!(default_copy_threads_for(false, 12), 6);
    assert_eq!(default_copy_threads_for(false, 16), 6);
    assert_eq!(default_copy_threads_for(false, 32), 6);
}

#[test]
fn parse_copy_pool_spin_us_defaults_zero_and_clamps() {
    assert_eq!(parse_copy_pool_spin_us(None), 0);
    assert_eq!(parse_copy_pool_spin_us(Some("")), 0);
    assert_eq!(parse_copy_pool_spin_us(Some("0")), 0);
    assert_eq!(parse_copy_pool_spin_us(Some("bad")), 0);
    assert_eq!(parse_copy_pool_spin_us(Some("250")), 250);
    assert_eq!(parse_copy_pool_spin_us(Some("99999")), MAX_COPY_POOL_SPIN_US);
}

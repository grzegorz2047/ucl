#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn module_offset_survives_a_base_above_the_address() {
    // What Wine answered for a stack word while reporting a crash of the retail title:
    // the handle lay above the address (the subtraction panicked and the report was lost).
    assert_eq!(
        module_offset("kernelbase.dll", 0x7fff_0000_0000, 0x6f93_bbb0_e7dc),
        "0x6f93bbb0e7dc"
    );
    assert_eq!(module_offset("game.exe", 0x140000000, 0x140001234), "game.exe+0x1234");
    assert_eq!(module_offset("game.exe", 0x140000000, 0x140000000), "game.exe+0x0");
}

#[test]
fn describe_address_takes_arbitrary_stack_words() {
    for addr in [0usize, 1, 0x1000_0000_4, 0x7fff_ffff_ffff, usize::MAX] {
        let _ = describe_address(addr);
    }
}

fn fake_module(name: &str, base: usize, size: usize) -> Arc<MappedModule> {
    Arc::new(MappedModule {
        name: name.to_string(),
        path: PathBuf::from(name),
        base,
        size,
        entry_rva: 0,
        is_dll: true,
        exports: OwnedExports::default(),
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true),
        stack_reserve: 0,
    })
}

#[test]
fn contains_and_range_table_handle_overflow_and_envelope_boundaries() {
    let hi_base = usize::MAX - 0xFFF;
    let m = fake_module("high.dll", hi_base, 0x2000);
    assert!(m.contains(usize::MAX) && m.contains(hi_base) && !m.contains(hi_base - 1));

    let t = RangeTable::new();
    assert_eq!(t.lookup(0x1_4000_0000), None);
    assert!(!t.insert(0, 0x1000) && !t.insert(0x1_4000_0000, 0));
    assert_eq!((t.count.load(Ordering::Relaxed), t.min_addr.load(Ordering::Relaxed)), (0, usize::MAX));

    assert!(!t.insert(0x1_4000_0000, 0x1000));
    assert!(!t.insert(0x1_5000_0000, 0x2000));
    assert_eq!(t.lookup(0x1_3FFF_FFFF), None);
    assert_eq!(t.lookup(0x1_4000_0000), Some(0x1_4000_0000));
    assert_eq!(t.lookup(0x1_4000_0FFF), Some(0x1_4000_0000));
    assert_eq!(t.lookup(0x1_4000_1000), None);
    assert_eq!(t.lookup(0x1_5000_1FFF), Some(0x1_5000_0000));
    assert_eq!(t.lookup(0x1_5000_2000), None);

    t.remove(0);
    t.remove(0x1_4000_0000);
    assert_eq!((t.lookup(0x1_4000_0100), t.lookup(0x1_5000_0100)), (None, Some(0x1_5000_0000)));

    assert!(!t.insert(hi_base, 0x2000));
    assert_eq!((t.lookup(usize::MAX), t.lookup(hi_base), t.lookup(hi_base - 1)), (Some(hi_base), Some(hi_base), None));

    let full = RangeTable::new();
    for k in 0..MAX_RANGES { assert!(!full.insert(0x2_0000_0000 + k * 0x10000, 0x1000)); }
    assert!(full.insert(0x3_0000_0000, 0x1000));
    assert!(!full.insert(0x3_0001_0000, 0x1000));
    assert_eq!(full.count.load(Ordering::Relaxed), MAX_RANGES);
}

#[test]
fn concurrent_register_and_unregister_leave_no_zombie_ranges() {
    struct UnregGuard(Vec<usize>);
    impl Drop for UnregGuard {
        fn drop(&mut self) { for &b in &self.0 { unregister_mapped(b); } }
    }
    let origin = 0x0000_6ABC_0000_0000usize;
    let bases: Vec<usize> = (0..13).map(|k| origin + k * 0x10_0000).collect();
    let _guard = UnregGuard(bases.clone());
    register_mapped(fake_module("sib.dll", bases[0], 0x4000));

    let stop = Arc::new(AtomicBool::new(false));
    let readers: Vec<_> = (0..2).map(|_| {
        let (stop, b0, probes) = (Arc::clone(&stop), bases[0], bases.clone());
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                assert_eq!(image_base_for_addr(b0 + 0x100), Some(b0));
                for &b in &probes[1..] { let _ = image_base_for_addr(b + 0x100); }
                assert_eq!(image_base_for_addr(0x0000_7FFF_DEAD_0000), None);
            }
        })
    }).collect();
    let writers: Vec<_> = [1..=6, 7..=12].into_iter().map(|range| {
        let bases = bases.clone();
        std::thread::spawn(move || {
            for k in range {
                register_mapped(fake_module(&format!("tmp{k}.dll"), bases[k], 0x2000));
                assert_eq!(image_base_for_addr(bases[k] + 0x40), Some(bases[k]));
                unregister_mapped(bases[k]);
            }
        })
    }).collect();
    for w in writers { w.join().unwrap(); }
    stop.store(true, Ordering::Relaxed);
    for r in readers { r.join().unwrap(); }
    assert_eq!(image_base_for_addr(bases[0] + 0x100), Some(bases[0]));
    for &b in &bases[1..] {
        assert_eq!(image_base_for_addr(b + 0x100), None);
        assert!(find_mapped_by_base(b).is_none());
    }

    if !cfg!(debug_assertions) {
        let (t, old_b, old_s) = (RangeTable::new(), [const { AtomicUsize::new(0) }; 32], [const { AtomicUsize::new(0) }; 32]);
        for k in 0..32usize {
            let b = 0x1_4000_0000 + k * 0x100_0000;
            t.insert(b, 0x80_0000);
            old_b[k].store(b, Ordering::Relaxed);
            old_s[k].store(0x80_0000, Ordering::Relaxed);
        }
        let probe = std::hint::black_box(0x7FF9_1234_5678usize);
        let n_iters = 200_000u32;
        let t0 = std::time::Instant::now();
        let mut old_hits = 0u32;
        for _ in 0..n_iters {
            let mut hit = false;
            for i in 0..32 {
                let (b, s) = (old_b[i].load(Ordering::Acquire), old_s[i].load(Ordering::Acquire));
                if b != 0 && probe >= b && probe < b.wrapping_add(s) { hit = true; break; }
            }
            old_hits += u32::from(std::hint::black_box(hit));
        }
        let old_ns = t0.elapsed().as_nanos() as f64 / n_iters as f64;
        let t1 = std::time::Instant::now();
        let mut new_hits = 0u32;
        for _ in 0..n_iters { new_hits += u32::from(std::hint::black_box(t.lookup(probe).is_some())); }
        let new_ns = t1.elapsed().as_nanos() as f64 / n_iters as f64;
        assert_eq!((old_hits, new_hits), (0, 0));
        println!("MODULES_BENCH_NS out_of_envelope_32: before={old_ns:.2} after={new_ns:.2}");
    }
}

#[test]
fn same_base_unregister_waits_for_registration_publication() {
    use std::sync::mpsc;
    use std::time::Duration;

    let base = 0x0000_6ABD_0000_0000usize;
    unregister_mapped(base);
    let (published_tx, published_rx) = mpsc::channel();
    let (continue_tx, continue_rx) = mpsc::channel();
    let register = std::thread::spawn(move || {
        register_mapped_with(fake_module("same-base.dll", base, 0x4000), || {
            published_tx.send(()).unwrap();
            continue_rx.recv().unwrap();
        });
    });
    published_rx.recv().unwrap();

    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let unregister = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        unregister_mapped(base);
        done_tx.send(()).unwrap();
    });
    started_rx.recv().unwrap();
    assert!(done_rx.recv_timeout(Duration::from_millis(50)).is_err(), "unregister passed the in-flight registration's write lock");
    continue_tx.send(()).unwrap();
    register.join().unwrap();
    unregister.join().unwrap();

    assert!(find_mapped_by_base(base).is_none());
    assert_eq!(image_base_for_addr(base + 0x100), None);
}

#[test]
fn range_table_primary_and_recent_fast_paths_invalidate_on_unload_and_reregister() {
    let t = RangeTable::new();
    assert_eq!(t.primary_idx.load(Ordering::Relaxed), usize::MAX);
    assert_eq!(t.recent_idx.load(Ordering::Relaxed), usize::MAX);

    let b0 = 0x1_4000_0000usize;
    let b1 = 0x1_5000_0000usize;
    let b2 = 0x1_6000_0000usize;
    assert!(!t.insert(b0, 0x10_0000));
    assert!(!t.insert(b1, 0x20_0000));
    assert!(!t.insert(b2, 0x30_0000));
    assert_eq!(t.primary_idx.load(Ordering::Relaxed), 0);
    assert_eq!(t.recent_idx.load(Ordering::Relaxed), 2);

    // Primary hit and explicit `set_primary` switching to b2.
    assert_eq!(t.lookup(b0 + 0x1234), Some(b0));
    t.set_primary(b2);
    assert_eq!(t.primary_idx.load(Ordering::Relaxed), 2);
    assert_eq!(t.lookup(b2 + 0x2F_FFFF), Some(b2));
    assert_eq!(t.lookup(b2 + 0x30_0000), None);

    // Secondary lookup caches b1 in `recent_idx`.
    assert_eq!(t.lookup(b1 + 0x400), Some(b1));
    assert_eq!(t.recent_idx.load(Ordering::Relaxed), 1);

    // Unloading primary (`b2`) invalidates primary_idx to a live entry and returns None for `b2`.
    t.remove(b2);
    assert_eq!(t.lookup(b2 + 0x100), None);
    assert_eq!(t.primary_idx.load(Ordering::Relaxed), 0);

    // Unloading cached recent (`b1`) clears recent_idx and returns None for `b1`.
    t.remove(b1);
    assert_eq!(t.lookup(b1 + 0x400), None);
    assert_eq!(t.recent_idx.load(Ordering::Relaxed), usize::MAX);

    // Re-registering `b2` at the same base with a smaller size reflects ONLY the new bounds.
    assert!(!t.insert(b2, 0x4000));
    assert_eq!(t.lookup(b2 + 0x3FFF), Some(b2));
    assert_eq!(t.lookup(b2 + 0x4000), None);

    // Removing all entries resets both fast-path indices to `usize::MAX`.
    t.remove(b0);
    t.remove(b2);
    assert_eq!(t.primary_idx.load(Ordering::Relaxed), usize::MAX);
    assert_eq!(t.recent_idx.load(Ordering::Relaxed), usize::MAX);
    assert_eq!(t.lookup(b0 + 0x10), None);
    assert_eq!(t.lookup(b2 + 0x10), None);
}

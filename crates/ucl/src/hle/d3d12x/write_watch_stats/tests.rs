#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn pages_found_again_and_their_runs() {
    let p = |v: &[usize]| v.iter().map(|k| k * 0x1000).collect::<Vec<_>>();
    let a = p(&[1, 2, 3, 7, 9, 10]);
    assert_eq!(runs_of(&a), 3);
    assert_eq!(runs_of(&[]), 0);
    assert_eq!(runs_of(&p(&[1])), 1);
    assert_eq!(in_all(&a, &[p(&[2, 3, 4, 10])]), 3);
    assert_eq!(in_all(&a, &[p(&[2, 3, 4, 10]), p(&[3, 7, 10]), p(&[1, 3])]), 1);
    assert_eq!(in_all(&a, &[p(&[])]), 0);
}

#[test]
fn a_looks_calls_add_up_to_what_was_put_in() {
    // (ns, bytes, pages) of the calls of one look
    let calls = [(4_000u64, 64u64 << 20, 0u64), (9_000, 2 << 20, 37), (1_500, 4 << 20, 0), (700, 1 << 20, 1)];
    let mut acc = [0u64; 8];
    for &(ns, bytes, pages) in &calls {
        add_call(&mut acc, ns, bytes, pages);
    }
    let sum = |f: fn(&(u64, u64, u64)) -> u64| calls.iter().map(f).sum::<u64>();
    assert_eq!(acc[0] + acc[4], sum(|c| c.0));
    assert_eq!(acc[1] + acc[5], sum(|c| c.1));
    assert_eq!(acc[2] + acc[6], sum(|c| c.2));
    assert_eq!(acc[3] + acc[7], calls.len() as u64);
    // the calls that found nothing on one side, the others on the other
    assert_eq!(acc[..4], [5_500, 68 << 20, 0, 2]);
    assert_eq!(acc[4..], [9_700, 3 << 20, 38, 2]);
    // a thread's calls go to its own look
    watch_call(Duration::from_micros(3), 8192, 2);
    std::thread::spawn(|| watch_call(Duration::from_micros(5), 4096, 0)).join().unwrap();
    assert_eq!(CALLS.with(|c| c.replace([0; 8])), [0, 0, 0, 0, 3_000, 8192, 2, 1]);
}

#[test]
fn sums_from_threads_are_taken_once() {
    static S: Sums<3> = Sums::new();
    std::thread::scope(|t| {
        for k in 0..4u64 {
            t.spawn(move || {
                for _ in 0..1000 {
                    assert!(S.add(0, 1) >= 1);
                    S.add(2, k);
                }
            });
        }
    });
    assert_eq!(S.take(), [4000, 0, 6000]);
    assert_eq!(S.take(), [0, 0, 0]);
}

#[test]
fn staleness_and_own_writes_are_summed() {
    // (only `deep` runs add to these, and no test is: this one has them alone)
    for stale in [true, false, true] {
        walk_stale(stale);
    }
    walk_pass(Duration::from_millis(3));
    walk_pass(Duration::from_millis(7));
    assert_eq!(STALE.take(), [3, 2, 2, 10_000_000, 7_000_000]);
    own_writes(40, 30, 28, 25);
    own_writes(2, 0, 0, 0);
    assert_eq!(OWN.take(), [2, 42, 30, 28, 25]);
}

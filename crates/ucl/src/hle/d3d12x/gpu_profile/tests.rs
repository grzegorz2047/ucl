#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn a_pair_counts_once_both_stamps_are_written_and_in_order() {
    assert_eq!(stamps(0, 0), Stamps::Pending);
    // (the resolve's copy can be seen half done)
    assert_eq!(stamps(1_000, 0), Stamps::Pending);
    assert_eq!(stamps(0, 1_000), Stamps::Pending);
    assert_eq!(stamps(2_000, 1_000), Stamps::Bad);
    assert_eq!(stamps(1_000, 1_000), Stamps::Span(0));
    assert_eq!(stamps(1_000, 4_500), Stamps::Span(3_500));
}

#[test]
fn programs_are_ranked_by_their_total_and_keep_their_longest_call() {
    let mut t = HashMap::new();
    let (a, b, c) = ((Kind::Dispatch, 0xA, 0), (Kind::IndirectDispatch, 0xB, 0), (Kind::Draw, 0xC, 0xD));
    add(&mut t, a, 10, [1, 1, 1]);
    add(&mut t, a, 30, [8, 4, 1]);
    add(&mut t, a, 20, [2, 1, 1]);
    add(&mut t, b, 100, [1, 0, 0]);
    add(&mut t, c, 5, [3, 1, 0]);
    let r = top(&t, 2);
    assert_eq!(r.len(), 2);
    assert_eq!(r[0], (b, Total { calls: 1, ticks: 100, max: 100, size: [1, 0, 0] }));
    assert_eq!(r[1], (a, Total { calls: 3, ticks: 60, max: 30, size: [8, 4, 1] }));
    // the same op with the same program under two kinds stays two programs
    add(&mut t, (Kind::IndirectDispatch, 0xA, 0), 1, [1, 0, 0]);
    assert_eq!(top(&t, 10).len(), 4);
}

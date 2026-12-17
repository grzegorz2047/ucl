#![cfg(feature = "t-core-host")]
use super::*;

/// Ranges of calls join, one inside another takes back its own only, and an address in one
/// gets no answer without `AWAY`. (Addresses no memory has: other tests map pages meanwhile.)
#[test]
fn a_page_being_changed_gives_no_answer_without_away() {
    const P: usize = PHYS_PAGE;
    let a = 0x9000_0000_0000usize;
    // (as a page call does: the ranges are of the one who holds it)
    let away = crate::hle::kernelx::AWAY.lock().unwrap();
    let mut t = TitlePages::default();
    t.insert(a + 2 * P, 32);
    t.insert(a + 5 * P, 48);
    assert_eq!(pages_at(a, 6, false), Some(vec![(2, 32), (5, 48)]));
    {
        let _outer = t.changing([(a + 4 * P, a + 5 * P), (a + P, a + 2 * P), (a + 2 * P, a + 3 * P), (a, a)]);
        assert!((0..6).map(|i| is_changing(a + i * P)).eq([false, true, true, false, true, false]));
        assert_eq!(pages_at(a, 1, false), Some(vec![]));
        assert_eq!(pages_at(a, 2, false), None);
        assert_eq!(pages_at(a + 3 * P, 1, false), Some(vec![]));
        assert_eq!(pages_at(a + 5 * P, 1, false), Some(vec![(0, 48)]));
        assert_eq!(pages_at(a, 6, true), Some(vec![(2, 32), (5, 48)]), "the holder of AWAY gets an answer");
        drop(t.changing([(a + 5 * P, a + 6 * P)]));
        assert!(!is_changing(a + 5 * P) && is_changing(a + P));
    }
    assert!((0..6).all(|i| !is_changing(a + i * P)));
    // ranges that start inside a page hold the pages that begin in them
    assert_eq!(t.mapped_in(a + 2 * P + 1, a + 5 * P), Vec::<usize>::new());
    // (in no order: the answer may come from the table's entries)
    let mut part = t.mapped_in(a + 2 * P, a + 5 * P + 1);
    part.sort_unstable();
    assert_eq!(part, vec![a + 2 * P, a + 5 * P]);
    let mut all = t.mapped_in(a, a + 0x1_0000 * P);
    all.sort_unstable();
    assert_eq!(all, vec![a + 2 * P, a + 5 * P]);
    t.remove_all(&all);
    assert_eq!(pages_at(a, 6, false), Some(vec![]));
    drop(away);
}

#[test]
fn insert_contiguous_matches_individual_inserts() {
    const P: usize = PHYS_PAGE;
    let a = 0x9100_0000_0000usize;
    let away = crate::hle::kernelx::AWAY.lock().unwrap();
    let mut t = TitlePages::default();
    let pages = [16usize, 32, 48, 64];
    t.insert_contiguous(a, &pages);
    assert_eq!(pages_at(a, 4, false), Some(vec![(0, 16), (1, 32), (2, 48), (3, 64)]));
    let keys: Vec<usize> = (0..4).map(|i| a + i * P).collect();
    t.remove_all(&keys);
    assert_eq!(pages_at(a, 4, false), Some(vec![]));
    drop(away);
}

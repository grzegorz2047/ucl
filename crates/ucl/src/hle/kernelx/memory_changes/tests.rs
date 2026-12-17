#![cfg(feature = "t-core-host")]
use super::*;

/// Changes after a moment, as far as they are kept, cut to what is asked for. (Addresses no
/// memory has: other tests change memory meanwhile.)
#[test]
fn changes_are_told_once_they_are_done() {
    let a = 0xA000_0000_0000usize;
    let then = now();
    assert_eq!(after(then, a, a + 100), Some(vec![]));
    note([(a + 10, a + 20), (a + 15, a + 30), (a + 5, a + 5), (a + 90, a + 200)]);
    let later = now();
    assert!(later >= then + 3);
    note([(a + 40, a + 50)]);
    assert_eq!(after(then, a, a + 100), Some(vec![(a + 10, a + 30), (a + 40, a + 50), (a + 90, a + 100)]));
    assert_eq!(after(later, a, a + 100), Some(vec![(a + 40, a + 50)]));
    assert_eq!(after(then, a + 30, a + 40), Some(vec![]), "their ends are not in them");
    note((0..KEPT).map(|k| (a + 1000 + k, a + 1001 + k)));
    assert_eq!(after(then, a, a + 100), None, "dropped: not known");
}

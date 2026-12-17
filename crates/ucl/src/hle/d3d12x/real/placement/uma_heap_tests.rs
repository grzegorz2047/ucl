#![cfg(feature = "t-d3d12x-real")]
use super::*;

/// A console buffer whose first fit crosses two segments of a mixed window goes to the next
/// fit, and the crossing block is given back (it stayed charged to the window).
#[test]
fn a_block_across_two_segments_is_given_back_and_the_next_fit_used() {
    let u = crate::gpu::uma::Uma::with_windows(1, 4 << 20).expect("one UMA window");
    let (w0, _) = u.window(0);
    let first = u.alloc(960 << 10, 0x1_0000).expect("first block") as usize;
    assert_eq!(first, w0);
    let used = u.used();
    let boundary = w0 + (1 << 20);
    let heap_of = |p: usize| (p + (128 << 10) <= boundary || p >= boundary).then_some(());
    let (p, ()) = alloc_in_one_heap(&u, 128 << 10, heap_of).expect("a block in one segment");
    assert_eq!(p, w0 + (1088 << 10));
    assert_eq!(u.used(), used + (128 << 10));
    assert_eq!(u.alloc(64 << 10, 0x1_0000).map(|a| a as usize), Some(w0 + (960 << 10)));
    assert!(alloc_in_one_heap(&u, 64 << 10, |_| None::<()>).is_none());
    assert_eq!(u.used(), used + (192 << 10));
}

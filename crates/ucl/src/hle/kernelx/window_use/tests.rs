#![cfg(feature = "t-core-host")]
use super::*;

const MB: usize = 1 << 20;
const W: usize = 0x13_0000_0000;

#[test]
fn zeros_are_split_by_what_was_named_there() {
    let m = [Marks::new(W, 16 * MB), Marks::new(W + 64 * MB, 8 * MB)];
    // 12 MB of zeros from 1 MB on: the whole pieces are those at 2, 4, 6, 8 and 10 MB
    let zeros = [(W + MB, 12 * MB)];
    let all = Size { bytes: 12 << 20, pieces: 10 << 20 };
    let u = split_by(&m, &zeros, &[]);
    assert_eq!(u, ZeroUse { zero: all, no_buffer_now: all, never_named: all, never_written: all, no_write_named: all });

    // a buffer nothing may write over 4..6 MB (gone by now), one that may be written over a byte
    // at 8 MB (there still), and a GPU write of 64 KiB + 1 at 11 MB: two pages of the last piece
    mark(&m, W + 4 * MB, 2 * MB, BUFFER);
    mark(&m, W + 8 * MB, 1, BUFFER | WRITABLE);
    mark(&m, W + 11 * MB, PAGE + 1, WRITTEN);
    let u = split_by(&m, &zeros, &[(W + 8 * MB, 1)]);
    let page = PAGE as u64;
    let size = |bytes: u64, pieces: u64| Size { bytes, pieces: pieces << 20 };
    assert_eq!(u.zero, all);
    assert_eq!(u.no_buffer_now, size((12 << 20) - 1, 8));
    assert_eq!(u.no_write_named, size((12 << 20) - 2 * page, 8));
    assert_eq!(u.never_written, size((12 << 20) - 3 * page, 6));
    assert_eq!(u.never_named, size((10 << 20) - 3 * page, 4));

    // zeros smaller than a page of marks, and over the edge of two of which one is marked
    let u = split_by(&m, &[(W + MB + 0x1000, 0x3000), (W + 11 * MB + 2 * PAGE - 0x1000, 0x3000)], &[]);
    assert_eq!(u.zero, size(0x6000, 0));
    assert_eq!(u.never_named, size(0x5000, 0));
}

#[test]
fn marks_keep_to_their_window() {
    let m = [Marks::new(W, 4 * MB), Marks::new(W + 64 * MB, 4 * MB)];
    // before, between, past the windows, and running out of one
    mark(&m, W - 2 * MB, MB, WRITTEN);
    mark(&m, W + 8 * MB, MB, WRITTEN);
    mark(&m, W + 80 * MB, usize::MAX, WRITTEN);
    mark(&m, W + 64 * MB, 0, WRITTEN);
    assert!(m.iter().all(|m| m.pages.iter().all(|p| p.load(Ordering::Relaxed) == 0)));
    mark(&m, W + 3 * MB, 2 * MB, WRITTEN);
    mark(&m, W + 63 * MB, 2 * MB, BUFFER);
    let set = |k: usize| m[k].pages.iter().map(|p| p.load(Ordering::Relaxed)).collect::<Vec<_>>();
    assert!(set(0)[..48].iter().all(|&b| b == 0) && set(0)[48..].iter().all(|&b| b == WRITTEN));
    assert!(set(1)[..16].iter().all(|&b| b == BUFFER) && set(1)[16..].iter().all(|&b| b == 0));
    // a root view at an address with no buffer, with one, and outside the windows
    assert!(loose(&m, W + 3 * MB) && !loose(&m, W + 64 * MB + 5) && !loose(&m, W + 20 * MB));
}

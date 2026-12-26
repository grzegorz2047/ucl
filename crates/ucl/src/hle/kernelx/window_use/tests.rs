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

thread_local! {
    pub(super) static MEASURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[test]
fn memory_nothing_is_known_to_have_written() {
    let m = [Marks::new(W, 16 * MB)];
    let title = [(W, 12 * MB)];
    // zeros but for the last 4 MB
    let zeros = [(W, 8 * MB)];
    let size = |bytes: usize, pieces: usize| Size { bytes: bytes as u64, pieces: pieces as u64 };
    let f = find(&m, &title, &zeros);
    assert_eq!((f.spare, f.unknown), (size(8 * MB, 8 * MB), vec![(W + 8 * MB, 4 * MB)]));
    mark(&m, W, 2 * MB, BUFFER);
    mark(&m, W + 2 * MB, 2 * MB, BUFFER | WRITABLE);
    mark(&m, W + 4 * MB, 1, CPU);
    mark(&m, W + 8 * MB, MB, CPU);
    mark(&m, W + 9 * MB, MB, WRITTEN);
    mark(&m, W + 10 * MB, MB, BUFFER | WRITABLE);
    mark(&m, W + 11 * MB, PAGE, BUFFER);
    let f = find(&m, &title, &zeros);
    assert_eq!(f.spare, size(6 * MB - PAGE, 4 * MB));
    assert_eq!((f.spare_buffer, f.zero_writable, f.by_view), (size(2 * MB, 2 * MB), size(2 * MB, 2 * MB), size(MB, 0)));
    assert_eq!(f.unknown, vec![(W + 11 * MB, MB)], "a buffer for reading does not explain what is there");
}

/// A new block that is zero already is not taken for one the CPU wrote, and what the CPU does write
/// is seen before and after a look takes it from the write watch.
#[test]
fn the_write_watch_tells_a_new_block_from_a_written_one() {
    use crate::hle::d3d12x::title_textures::{note_known_write, written_still};
    let Some(u) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
    MEASURING.with(|m| m.set(true));
    unsafe {
        let p = u.alloc(4 * PAGE, PAGE).expect("block");
        let at = p as usize;
        note_known_write(at, 4 * PAGE);
        std::ptr::write_bytes(p, 0, 4 * PAGE);
        note_known_write(at, 4 * PAGE);
        if written_still(at, 4 * PAGE).is_none_or(|w| !w.is_empty()) {
            MEASURING.with(|m| m.set(false));
            u.free(at);
            return crate::gpu::recomp::runner::skip_test("no write watch, or looks run meanwhile");
        }
        zero(p, 4 * PAGE);
        assert_eq!(written_still(at, 4 * PAGE), Some(vec![]), "zero already: not written");
        *p.add(PAGE + 5) = 1;
        assert_eq!(written_still(at, 4 * PAGE), Some(vec![at + PAGE]));
        zero(p, 4 * PAGE);
        assert!(std::slice::from_raw_parts(p, 4 * PAGE).iter().all(|&b| b == 0));
        MEASURING.with(|m| m.set(false));
        assert!(u.free(at));
    }
}

#[test]
fn the_map_has_marks_and_content() {
    let m = [Marks::new(W, 4 * PAGE)];
    mark(&m, W + PAGE, 1, WRITTEN | ROOT);
    let dir = std::env::temp_dir().join(format!("ucl-zero-map-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::env::set_var("UCL_ZERO_MAP", &dir);
    save_map(&m, &[(W, 3 * PAGE)], &[(W, PAGE)], &[(W - PAGE, 2 * PAGE)]);
    std::env::remove_var("UCL_ZERO_MAP");
    let got = std::fs::read(dir.join(format!("{W:x}-0.bin"))).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(got, [0xc0, 0x74, 0x60, 0]);
}

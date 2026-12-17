#![cfg(feature = "t-d3d12x-misc")]
use super::*;

/// The line names only the paths used since the totals before, with their new bytes.
#[test]
fn the_line_names_the_paths_used_since() {
    let mut before = [(0u64, 0u64); PATHS];
    let mut now = before;
    assert_eq!(line(&now, &before), None, "nothing asked for: no line");
    now[Path::ViewAt as usize] = (3, 3 << 20);
    now[Path::RootView as usize] = (1, 65536);
    assert_eq!(line(&now, &before).as_deref(), Some("3 views by address (3072 KB new), 1 root views (64 KB new)"));
    before = now;
    now[Path::RootView as usize] = (2, 65536);
    assert_eq!(line(&now, &before).as_deref(), Some("1 root views (0 KB new)"), "a range asked for again adds a call, no bytes");
    assert_eq!(NAMES[Path::Bvh as usize], "acceleration-structure views");
}

/// An address outside a view window (every address without the 16-window layout, and null)
/// asks for nothing and is not counted.
#[test]
fn an_address_outside_the_views_asks_for_nothing() {
    let before = totals();
    assert!(!want(Path::Cbv, 0, 256));
    assert!(!want(Path::Cbv, 0x1000, 0));
    assert_eq!(totals(), before);
}

/// A thread that asks for the same range again (a vertex buffer bound for every draw), or
/// for another range in tiles it asked for (a root view at the next offset of a constant
/// allocator), does not walk its tiles again; a range reaching a tile it did not ask for, a
/// span pushed out by `LATELY` later ones, and GPU views that changed since make it ask again.
#[test]
fn a_range_asked_for_lately_is_not_asked_for_again() {
    std::thread::spawn(|| {
        const A: u64 = 0x14_0000_1000;
        assert!(!asked_lately(A, 0x2000, (7, 0)), "the first time");
        assert!(asked_lately(A, 0x2000, (7, 0)), "again: remembered");
        assert!(asked_lately(0x14_0000_8000, 0x4000, (7, 0)), "another range in the same tile");
        assert!(asked_lately(0x14_0000_0000, 0x1_0000, (7, 0)), "the whole tile");
        assert!(!asked_lately(0x14_0000_8000, 0x1_0000, (7, 0)), "a range reaching the next tile");
        assert!(asked_lately(0x14_0001_0000, 0x100, (7, 0)), "the next tile was asked for with it");
        assert!(asked_lately(0x14_0000_0000, 0x2_0000, (7, 0)), "both tiles");
        assert!(!asked_lately(0x14_0000_0000, 0x2_0001, (7, 0)), "and one byte of a third");
        assert!(!asked_lately(A, 0x2000, (8, 0)), "the views changed: asked again");
        for k in 0..LATELY as u64 - 1 {
            assert!(!asked_lately(0x15_0000_0000 + (k << 16), 0x1000, (8, 0)));
        }
        assert!(asked_lately(A, 0x2000, (8, 0)), "{LATELY} spans are remembered");
        assert!(!asked_lately(0x16_0000_0000, 0x1000, (8, 0)));
        assert!(!asked_lately(A, 0x2000, (8, 0)), "pushed out by {LATELY} later spans");
        assert!(asked_lately(A, 0x2000, (8, 0)));
        // a tile given back since (its source decommitted) may be asked for again: every
        // remembered ask goes, also the ones whose tiles stayed
        assert!(!asked_lately(A, 0x2000, (8, 1)), "an ask was forgotten: asked again");
        assert!(asked_lately(A, 0x2000, (8, 1)));
        assert!(!asked_lately(A, 0x2000, (8, 2)));
    })
    .join()
    .unwrap();
}

/// A range of a GPU view is its CPU view's range while the view's pages show the CPU view at
/// the same offset; a range running past the view's end is not one piece.
#[test]
fn a_range_in_a_gpu_view_is_one_piece_only_while_its_pages_are() {
    use crate::hle::kernelx::mirrors;
    const SIZE: usize = 157 << 16;
    // (addresses far above anything Windows hands out: only the pairing is used)
    let (c, g) = (0x72C0_0000_0000u64, 0x72C8_0000_0000u64);
    mirrors::reserved(c as usize, SIZE, 0x2040_2000, 0x04);
    assert!(mirrors::reserved(g as usize, SIZE, 0x2040_2000, 0x801));
    assert_eq!(cpu_run(g + 0x1_2340, 0x100), Some(c + 0x1_2340), "inside one page");
    assert_eq!(cpu_run(g + 0x1_fff0, 0x5_0000), Some(c + 0x1_fff0), "across five page boundaries");
    assert_eq!(cpu_run(g, SIZE as u64), Some(c), "the whole view");
    assert_eq!(cpu_run(g + 0x40, 0), Some(c + 0x40));
    assert_eq!(cpu_run(g + SIZE as u64 - 0x100, 0x100), Some(c + SIZE as u64 - 0x100));
    assert_eq!(cpu_run(g + SIZE as u64 - 0x100, 0x101), None, "past the view's end");
    assert_eq!(cpu_run(g - 0x10, 0x20), None, "from before the view into it");
    assert_eq!(cpu_run(u64::MAX - 0x10, 0x20), None, "past the end of the address space");
    mirrors::released(c as usize);
    assert_eq!(cpu_run(g + 0x1_fff0, 0x20), Some(g + 0x1_fff0), "unpaired: the address itself");
}

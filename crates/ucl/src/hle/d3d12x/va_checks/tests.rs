#![cfg(feature = "t-d3d12x-misc")]
use std::cell::Cell;

use super::*;

#[test]
fn classify_window_covers_zero_bounds_missing_and_out_of_range() {
    const BASE: u64 = 0x4_0000_0000;
    const WIN3_SIZE: u64 = 3 * (1 << 30) + 512 * (1 << 20); // 3.5 GiB
    const DESC_SIZE: u64 = 64 * 1024;
    let sizes = |k: usize| match k {
        0..=2 => 1u64 << 32,
        3 => WIN3_SIZE,
        _ => 0,
    };
    let vas = |k: usize| match k {
        0 | 1 | 3 => Some(0x8000_0000 + (k as u64) * 0x1_0000_0000),
        _ => None, // window 2 missing
    };

    assert_eq!(classify_window(0, 1, BASE, 4, sizes, vas), Some(Reason::Zero));
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE - 4096, 1, BASE, 4, sizes, vas),
        None,
        "root view 4 KiB before window 3 end gives no past_end",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE - 1, 1, BASE, 4, sizes, vas),
        None,
        "root view on last byte of window 3 fits",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE, 1, BASE, 4, sizes, vas),
        Some(Reason::PastEnd),
        "root view at window 3 end gives past_end",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE + 64, 1, BASE, 4, sizes, vas),
        Some(Reason::PastEnd),
        "root view beyond window 3 end gives past_end",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE - DESC_SIZE + 1, DESC_SIZE, BASE, 4, sizes, vas),
        Some(Reason::PastEnd),
        "sized descriptor off + 64 KiB past 3.5 GiB window 3",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE - DESC_SIZE, DESC_SIZE, BASE, 4, sizes, vas),
        None,
        "exact end fit in window 3",
    );
    assert_eq!(
        classify_window(BASE + (3u64 << 32) + WIN3_SIZE, 4, BASE, 4, sizes, vas),
        Some(Reason::PastEnd),
        "off >= size",
    );
    assert_eq!(
        classify_window(BASE + (2u64 << 32) + 0x1000, DESC_SIZE, BASE, 4, sizes, vas),
        Some(Reason::WindowMissing),
        "window_va None",
    );
    assert_eq!(
        classify_window(BASE + 0x2000, DESC_SIZE, BASE, 4, sizes, vas),
        None,
        "valid window 0 range",
    );
    assert_eq!(
        classify_window(BASE + (4u64 << 32) + 0x100, DESC_SIZE, BASE, 4, sizes, vas),
        None,
        "k >= shader_windows hits switch default arm (safe 0)",
    );
    assert_eq!(
        classify_window(BASE - 0x1000, DESC_SIZE, BASE, 4, sizes, vas),
        None,
        "below UMA base hits switch default arm",
    );
}

#[test]
fn counters_log_first_hit_once_and_summarize_only_on_change() {
    let c = Counters::new();
    let calls = Cell::new(0u32);
    let make_detail = || {
        calls.set(calls.get() + 1);
        Detail {
            console: 0x4_0000_1000,
            pc: 0xABCD_1000,
            bytes: 64,
            cover: Cover::Window { k: 0, buf: 0x1_0000_0000, room: 0x100 },
            list: 0,
            label: 0x1234,
            cause: None,
        }
    };

    assert_eq!(c.summary_line("empty"), None);

    let first = c.note(Site::PcRootCbv, Reason::Zero, make_detail);
    assert!(first.is_some());
    assert!(first.unwrap().contains("D3D12.X: va-check pc_root_cbv zero:"));
    assert_eq!(calls.get(), 1);
    assert_eq!(c.count(Site::PcRootCbv, Reason::Zero), 1);

    // Later hits on the same (site, reason) never invoke the detail closure.
    assert_eq!(c.note(Site::PcRootCbv, Reason::Zero, make_detail), None);
    assert_eq!(c.note(Site::PcRootCbv, Reason::Zero, make_detail), None);
    assert_eq!(calls.get(), 1);
    assert_eq!(c.count(Site::PcRootCbv, Reason::Zero), 3);

    // Distinct (site, reason) pairs are tracked independently.
    assert!(c.note(Site::PcRootCbv, Reason::Unbacked, make_detail).is_some());
    assert!(c.note(Site::AbiGfx, Reason::WindowMissing, make_detail).is_some());
    assert_eq!(calls.get(), 3);

    let s1 = c.summary_line("frame300").expect("changed after hits");
    assert!(s1.contains("pc_root_cbv/zero=3"));
    assert!(s1.contains("pc_root_cbv/unbacked=1"));
    assert!(s1.contains("abi_gfx/window_missing=1"));
    assert_eq!(c.summary_line("unchanged"), None, "no summary when counts did not change");

    assert_eq!(c.note(Site::AbiGfx, Reason::WindowMissing, make_detail), None);
    let s2 = c.summary_line("removal").expect("changed after new hit");
    assert!(s2.contains("abi_gfx/window_missing=2"));
    assert!(s2.contains("pc_root_cbv/zero=3"));
}

#[test]
fn args_past_width_detects_end_and_overflow() {
    assert!(!args_past_width(0, 12, 12));
    assert!(!args_past_width(100, 12, 112));
    assert!(args_past_width(101, 12, 112));
    assert!(args_past_width(u64::MAX - 4, 12, u64::MAX));
}

#[test]
fn slicer_console_va_distinguishes_past_end_from_unbacked_and_raw_records_flag_tracks_va_args() {
    // 4 KiB mock window at [0x1_0000, 0x1_1000) with buffer size 0x1000.
    let window_bounds = |p: usize| (0x1_0000..0x1_1000).contains(&p).then_some((0x1_0000, 0x1000));

    assert_eq!(
        super::super::bind::classify_slicer_console_va(0x1_0FF4, window_bounds, Some(0x8000_0FF4)),
        None,
        "12-byte record fitting inside backed window must report no anomaly",
    );
    assert_eq!(
        super::super::bind::classify_slicer_console_va(0x1_0FF8, window_bounds, Some(0x8000_0FF8)),
        Some(Reason::PastEnd),
        "12-byte record crossing window buffer end must report PastEnd even when start resolved",
    );
    assert_eq!(
        super::super::bind::classify_slicer_console_va(0x1_0100, window_bounds, None),
        Some(Reason::Unbacked),
        "12-byte record fitting inside window whose backing is absent must report Unbacked, not PastEnd",
    );
    assert_eq!(
        super::super::bind::classify_slicer_console_va(0x2_0000, window_bounds, None),
        Some(Reason::Unbacked),
        "address outside UMA windows must report Unbacked",
    );

    let plain = super::super::bind::IndirectSignatureInfo::new(true, false, Some(12));
    assert!(!plain.with_raw_records(false).raw_records());
    assert!(plain.with_raw_records(true).raw_records());
}

/// Each view window has a buffer cap of its own (`UCL_VIEW_WINDOW_MB=3072,2048`): a range that
/// ends at the cap fits, one that crosses it does not, and the next window's cap does not apply.
#[test]
fn ranges_are_checked_against_the_cap_of_their_own_window() {
    const BASE: u64 = 0x20_0000_0000;
    const K64: u64 = 0x1_0000;
    let cap = |k: usize| match k {
        4 => 3072u64 << 20,
        5 => 2048 << 20,
        _ => 1 << 32,
    };
    let check = |k: u64, off: u64, bytes: u64| classify_window(BASE + (k << 32) + off, bytes, BASE, 16, cap, |_| Some(0x1000));
    for k in [4u64, 5] {
        let end = cap(k as usize);
        assert_eq!(check(k, end - K64, K64), None, "window {k}: up to the cap");
        assert_eq!(check(k, end - K64, 2 * K64), Some(Reason::PastEnd), "window {k}: across the cap");
        assert_eq!(check(k, end, K64), Some(Reason::PastEnd), "window {k}: from the cap on");
    }
    assert_eq!(check(4, cap(5), K64), None, "window 5's cap says nothing about window 4");
    assert_eq!(check(6, cap(4), K64), None, "a window without a cap is whole");
}

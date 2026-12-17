#![cfg(feature = "t-d3d12x-misc")]
use super::*;

fn rec(fence: u64) -> Record {
    Record { at: fence as f64 / 8.0, thread: 7, kind: Kind::Dirty as u8, slot: 3, fence, copies: 2, bytes: 100, ..Default::default() }
}

#[test]
fn ring_keeps_the_last_len_oldest_first() {
    let ring = Box::new(Ring::new());
    assert!(ring.records().is_empty());
    for f in 0..(LEN as u64 + 37) {
        assert_eq!(ring.push(&rec(f)), f);
    }
    assert_eq!(ring.count(), LEN as u64 + 37);
    let got = ring.records();
    assert_eq!(got.len(), LEN);
    for (i, r) in got.iter().enumerate() {
        let f = 37 + i as u64;
        assert_eq!(r.serial, f);
        assert_eq!(*r, Record { serial: f, ..rec(f) });
    }
}

#[test]
fn ring_before_it_wraps() {
    let ring = Box::new(Ring::new());
    for f in 0..5 {
        ring.push(&rec(f));
    }
    let got: Vec<u64> = ring.records().iter().map(|r| r.fence).collect();
    assert_eq!(got, vec![0, 1, 2, 3, 4]);
}

#[test]
fn every_field_goes_through_the_ring() {
    let r = Record {
        serial: 0,
        at: 12.5,
        thread: 0xDEAD_BEEF,
        kind: Kind::Zeros as u8,
        slot: 0xFFFF,
        fence: u64::MAX - 1,
        copies: u32::MAX,
        dispatches: 9,
        bytes: 1 << 40,
        sum: Summary { windows: 5, bases: [1, 2, 3, 4], lo: 0x1000, hi: 0x2000, tiles: 6, changed: 2 },
        remapped: 77,
        unfinished: UNKNOWN,
    };
    let ring = Box::new(Ring::new());
    ring.push(&r);
    assert_eq!(ring.records(), vec![r]);
}

#[test]
fn a_record_as_one_line() {
    let r = Record {
        serial: 41,
        at: 3.25,
        thread: 1234,
        kind: Kind::Zeros as u8,
        slot: 2,
        fence: 99,
        copies: 3,
        dispatches: 1,
        bytes: 196_608,
        sum: Summary { windows: 2, bases: [0x1_0000_0000, 0x2_0000_0000, 0, 0], lo: 0x1_0000_0000, hi: 0x2_0003_0000, tiles: 4, changed: 1 },
        remapped: 10,
        unfinished: 6,
    };
    assert_eq!(
        line(&r),
        "#41 3.250 s thread 1234 zeros slot 2 fence 99: 3 copies, 1 dispatches, 196608 bytes; 2 windows [0x100000000 0x200000000]; [0x100000000, 0x200030000): 4 tiles, 1 with a mapping not known done (10 tiles remapped since the last submit), 6 mapped tiles not known done in all"
    );
    let r = Record { kind: Kind::Other as u8, slot: NO_SLOT, unfinished: UNKNOWN, sum: Summary { windows: 6, bases: [1, 2, 3, 4], ..Default::default() }, ..r };
    let l = line(&r);
    assert!(l.contains(" other slot - fence 99:"), "{l}");
    assert!(line(&Record { kind: Kind::Readback as u8, ..r }).contains(" readback slot - "));
    assert!(l.contains("6 windows [0x1 0x2 0x3 0x4 ...]"), "{l}");
    assert!(l.ends_with("? mapped tiles not known done in all"), "{l}");
}

#[test]
fn the_report_has_a_header_then_the_records() {
    let ring = Box::new(Ring::new());
    for f in 0..3 {
        ring.push(&rec(f));
    }
    let lines = report(&ring, "the test");
    assert_eq!(lines.len(), 4);
    assert!(lines[0].starts_with("UCL_DRIVER_REMOVAL_DUMP: sparse queue submits (uploads, readbacks) at the test: the last 3 of 3 (oldest first"), "{}", lines[0]);
    assert!(lines[1].starts_with("#0 "), "{}", lines[1]);
    assert!(lines[3].starts_with("#2 "), "{}", lines[3]);
    assert!(lines[2].contains(" dirty slot 3 fence 1:"), "{}", lines[2]);
}

#[test]
fn nothing_is_kept_with_the_switch_off() {
    // (the switch is read in `driver_exceptions::start`, which no unit test calls)
    assert!(!on());
    let before = RING.count();
    record(&rec(1));
    assert_eq!(RING.count(), before);
    log_report("the test");
}

#[test]
fn the_tally_joins_ranges_that_follow() {
    let mut t = Tally::default();
    t.copy(0x1000_0000, 0x1000_0000, 0x100);
    t.copy(0x1000_0000, 0x1000_0100, 0x100);
    t.copy(0x1000_0000, 0x1000_8000, 0x10);
    t.dispatch();
    t.write(0x2000_0000, 0x2000_0000, 0x40);
    t.copy_elsewhere(0x1_0000);
    t.copy(0x1000_0000, 0x1000_9000, 0);
    assert_eq!((t.copies, t.dispatches, t.bytes), (5, 1, 0x210 + 0x40 + 0x1_0000));
    assert_eq!(
        t.dst,
        vec![
            Dst { window: 0x1000_0000, start: 0x1000_0000, end: 0x1000_0200 },
            Dst { window: 0x1000_0000, start: 0x1000_8000, end: 0x1000_8010 },
            Dst { window: 0x2000_0000, start: 0x2000_0000, end: 0x2000_0040 },
        ]
    );
    t.clear();
    assert_eq!((t.copies, t.dispatches, t.bytes, t.dst.len()), (0, 0, 0, 0));
}

#[test]
fn summarize_counts_distinct_tiles_and_the_changed_ones() {
    const W0: usize = 0x1_0000_0000;
    const W1: usize = 0x2_0000_0000;
    let t = |n: usize| n * TILE;
    // out of order; two copies in one tile; one across three tiles; one inside another's tiles
    let mut dst = vec![
        Dst { window: W1, start: W1 + t(5), end: W1 + t(5) + 8 },
        Dst { window: W0, start: W0 + t(1) + 0x100, end: W0 + t(4) - 0x100 },
        Dst { window: W0, start: W0, end: W0 + 0x40 },
        Dst { window: W0, start: W0 + 0x8000, end: W0 + 0x8040 },
        Dst { window: W0, start: W0 + t(2), end: W0 + t(2) + 4 },
        // (after the one inside: tile 3 is counted already)
        Dst { window: W0, start: W0 + t(3) + 8, end: W0 + t(3) + 16 },
    ];
    let changed = [W0 + t(2), W0 + t(3), W1 + t(5), W1 + t(6)];
    let s = summarize(&mut dst, |a| changed.contains(&a));
    // tiles W0+0, W0+1, W0+2, W0+3, W1+5
    assert_eq!(s.tiles, 5);
    assert_eq!(s.changed, 3);
    assert_eq!(s.windows, 2);
    assert_eq!(s.bases, [W0 as u64, W1 as u64, 0, 0]);
    assert_eq!((s.lo, s.hi), (W0 as u64, (W1 + t(5) + 8) as u64));
}

#[test]
fn summarize_keeps_the_highest_end_when_the_last_range_ends_lower() {
    const W: usize = 0x1_0000_0000;
    let mut dst = vec![Dst { window: W, start: W + TILE, end: W + TILE + 8 }, Dst { window: W, start: W, end: W + 3 * TILE }];
    let s = summarize(&mut dst, |_| false);
    assert_eq!((s.lo, s.hi, s.tiles, s.windows), (W as u64, (W + 3 * TILE) as u64, 3, 1));
}

#[test]
fn summarize_of_nothing_and_of_many_windows() {
    assert_eq!(summarize(&mut [], |_| true), Summary::default());
    let mut dst: Vec<Dst> = (0..6).map(|i| Dst { window: (i + 1) << 32, start: (i + 1) << 32, end: ((i + 1) << 32) + TILE + 1 }).collect();
    let s = summarize(&mut dst, |_| true);
    assert_eq!(s.windows, 6);
    assert_eq!(s.bases, [1 << 32, 2 << 32, 3 << 32, 4 << 32]);
    assert_eq!((s.tiles, s.changed), (12, 12));
}

#[test]
fn remaps_count_what_the_fence_does_not_cover() {
    let mut m = Remaps::default();
    m.note([0x1_0000_0000usize, 0x1_0001_0123].into_iter(), 5);
    m.note([0x1_0002_0000usize].into_iter(), 5);
    m.note_count(100, 6);
    m.note(std::iter::empty(), 7);
    // (a tile mapped again: the later update counts)
    m.note([0x1_0002_0040usize].into_iter(), 8);
    assert_eq!(m.changed.get(&0x1_0001_0000), Some(&5));
    assert_eq!(m.changed.get(&0x1_0002_0000), Some(&8));
    assert_eq!(m.changed.len(), 3);
    assert_eq!(m.all, 104);
    assert_eq!(m.unfinished(4), 104);
    assert_eq!(m.changed.len(), 3);
    m.restart();
    assert_eq!(m.all, 0);
    // (updates not yet done stay across submits, in the count and the tiles: a dirty list right
    // after the zeros list that sent its mappings still sees them)
    assert_eq!(m.changed.len(), 3);
    assert_eq!(m.unfinished(5), 101);
    assert_eq!(m.changed.keys().copied().collect::<Vec<_>>(), vec![0x1_0002_0000]);
    assert_eq!(m.unfinished(6), 1);
    assert_eq!(m.unfinished(8), 0);
    assert!(m.changed.is_empty());
}

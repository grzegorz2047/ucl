#![cfg(feature = "t-core-host")]
use super::super::{buffer_at, gone_at, mark, written_at};
use super::*;

const MB: usize = 1 << 20;
const W: usize = 0x13_0000_0000;
const ALL: [(usize, usize); 1] = [(W, 64 * MB)];

fn window() -> Vec<Marks> {
    vec![Marks::new(W, 64 * MB)]
}

/// a scan of a window that is one block of the title's
fn scan(t: &mut Track, m: &[Marks], zeros: &[(usize, usize)], textures: &[(usize, usize)]) -> Scan {
    t.scan(m, &Seen { title: &ALL, zeros, textures }, &|_| Some(ALL[0]))
}

fn why(s: &Scan) -> Vec<(usize, Why, bool)> {
    s.losses.iter().map(|l| ((l.piece - W) / PIECE, l.why, l.later)).collect()
}

#[test]
fn a_piece_is_held_only_when_all_of_it_can_go() {
    let (m, mut t) = (window(), Track::default());
    mark(&m, W, 1, BUFFER);
    mark(&m, W + 3 * PIECE - 1, 1, CPU);
    written_at(&m, W + 40 * MB + 5, 1);
    // textures that leave out one byte
    let textures = [(W, 8 * MB), (W + 8 * MB + 1, 56 * MB - 1)];
    let zeros = [(W, 12 * MB), (W + 12 * MB + PAGE, 52 * MB - PAGE)];
    let s = scan(&mut t, &m, &zeros, &textures);
    let held: Vec<usize> = s.held.iter().map(|p| (p - W) / PIECE).collect();
    // not: 0 a buffer, 2 the CPU, 4 a byte without a texture, 6 not zero, 20 a root view, 21..=28 in its reach
    assert_eq!(held, [1, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 29, 30, 31]);
    assert_eq!((s.but_buffer, s.but_reach, s.but_texture), (1, 8, 1));

    // no whole piece in one block: none
    let mut t = Track::default();
    let halves = |p: usize| Some(((p - W + MB) / PIECE * PIECE + W - MB, PIECE));
    let s = t.scan(&window(), &Seen { title: &ALL, zeros: &ALL, textures: &ALL }, &halves);
    assert!(s.held.is_empty());
}

#[test]
fn a_loss_is_noted_as_it_happens_and_a_write_after_it_once() {
    let (m, mut t) = (window(), Track::default());
    assert_eq!(scan(&mut t, &m, &ALL, &ALL).new, 32);
    buffer_at(&m, W + PIECE + 7, 1, false);
    buffer_at(&m, W + 2 * PIECE, PIECE, true);
    // a copy over an edge; whether the bytes stay zero does not matter
    written_at(&m, W + 5 * PIECE - 4, 8);
    mark(&m, W + 7 * PIECE, 1, CPU);
    // the reads after a buffer are none; a write into it, twice, counts once
    written_at(&m, W + PIECE, 4);
    written_at(&m, W + PIECE, 4);
    // a root view at the end of 22: that one is named, eight more and one byte are in its reach
    written_at(&m, W + 23 * PIECE - 1, 1);
    let s = scan(&mut t, &m, &ALL, &ALL);
    use Why::*;
    let mut want = vec![(1, ReadBuffer, false), (2, Buffer, false), (4, Gpu, false), (5, Gpu, false), (7, Cpu, false), (1, Gpu, true), (22, Gpu, false)];
    want.extend((23..31).map(|k| (k, Reach, false)));
    assert_eq!(why(&s), want);
    assert_eq!((s.held.len(), s.new), (32 - 14, 0));
    // the marks stay: nothing of it is taken again
    assert_eq!((scan(&mut t, &m, &ALL, &ALL).new, t.later, t.given, t.peak), (0, 1, 32, 32));
}

#[test]
fn a_scan_gives_up_what_changed_without_a_mark() {
    let (m, mut t) = (window(), Track::default());
    scan(&mut t, &m, &ALL, &ALL);
    // the texture over the first piece goes, and the third is not zero (once: it may be marked late)
    let textures = [(W + 1, 64 * MB - 1)];
    let zeros = [(W, 2 * PIECE), (W + 3 * PIECE, 64 * MB - 3 * PIECE)];
    let s = scan(&mut t, &m, &zeros, &textures);
    assert_eq!((why(&s), s.held.len()), (vec![(0, Why::Texture, false)], 31));
    let s = scan(&mut t, &m, &zeros, &ALL);
    assert_eq!((why(&s), s.new, s.held.len()), (vec![(2, Why::Unknown, false)], 1, 31));
    assert_eq!(t.again, 1);
    // another block at the same address: found by the scan, and as the old one goes
    let other = |_: usize| Some((W, 65 * MB));
    let s = t.scan(&m, &Seen { title: &ALL, zeros: &ALL, textures: &ALL }, &other);
    assert_eq!((s.losses.len(), s.held.len()), (31, 1));
    gone_at(&m, W, 64 * MB);
    let s = scan(&mut t, &m, &ALL, &ALL);
    assert_eq!((why(&s), s.held.len()), (vec![(2, Why::Block, false)], 32));
}

/// Marks and scans at the same time: a piece with a mark is never left held.
#[test]
fn a_mark_during_a_scan_is_not_missed() {
    for _ in 0..200 {
        let (m, mut t) = (window(), Track::default());
        std::thread::scope(|s| {
            let m = &m;
            s.spawn(move || (0..32).rev().for_each(|k| written_at(m, W + k * PIECE, 4)));
            scan(&mut t, m, &ALL, &ALL);
        });
        assert!(m[0].pieces.state.iter().all(|s| s.load(Ordering::SeqCst) != HELD));
    }
}

#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn runs_are_cut_by_window_by_span_and_by_size() {
    const W: usize = 4 << 30;
    let window = |a: usize| (a >= W && a < 4 * W).then(|| (a / W - 1, a / W * W));
    let runs = [
        (W, 64),
        (W + 4096, 192),
        // the last bytes of the first GiB, then the next one
        (W + (1 << 30) - 64, 64),
        (W + (1 << 30), 64),
        // in no window
        (5 * W, 64),
        // another window
        (2 * W + 128, 640),
        (2 * W + 4096, 64),
    ];
    let p = pieces(&runs, 1000, window);
    assert_eq!(
        p,
        vec![
            Piece { window: 0, base: W, runs: 0..3, chunks: 1 + 3 + 1 },
            Piece { window: 0, base: W + (1 << 30), runs: 3..4, chunks: 1 },
            Piece { window: 1, base: 2 * W, runs: 5..7, chunks: 10 + 1 },
        ]
    );
    // a run never falls in two pieces, and a piece holds `most` chunks at most
    let p = pieces(&runs[..3], 4, window);
    assert_eq!(p.iter().map(|p| (p.runs.clone(), p.chunks)).collect::<Vec<_>>(), vec![(0..2, 4), (2..3, 1)]);
    assert_eq!(pieces(&runs[..1], 4, |_| None), vec![]);
    assert_eq!((Scatter::data_at(1), Scatter::data_at(16), Scatter::data_at(17)), (64, 64, 128));
    assert_eq!(Scatter::bytes(17), 128 + 17 * 64);
}

#![cfg(feature = "t-d3d12x-sparse")]
use super::*;

fn ms(n: u64) {
    std::thread::sleep(Duration::from_millis(n));
}

#[test]
fn every_part_has_its_own_name() {
    assert!(PARTS.iter().enumerate().all(|(k, p)| p.0 as usize == k));
}

/// A part's time is not also that of the part around it: the parts add up to the whole.
#[test]
fn parts_inside_a_part_are_counted_once() {
    let before = MINE.get()[Whole::Place as usize];
    let t0 = Instant::now();
    {
        let _w = whole(Whole::Place);
        ms(5);
        {
            let _d = part(Part::Deferred);
            ms(5);
            within(Part::Reclaim, || ms(20));
            assert_eq!(IN.get().unwrap().1, Part::Deferred, "the part around goes on");
            ms(5);
        }
        assert_eq!(IN.get().unwrap().1, Part::Rest);
    }
    let took = t0.elapsed();
    assert!(IN.get().is_none());
    let now = MINE.get()[Whole::Place as usize];
    let d = |p: Part, k: usize| now[p as usize][k] - before[p as usize][k];
    assert!(d(Part::Reclaim, 0) == 1 && d(Part::Reclaim, 1) >= 20_000_000);
    assert!(d(Part::Deferred, 0) == 1 && d(Part::Deferred, 1) >= 10_000_000);
    assert!(d(Part::Rest, 0) == 1 && d(Part::Rest, 1) >= 5_000_000);
    // (the 20 ms counted twice would be more than passed)
    let all = Duration::from_nanos(d(Part::Reclaim, 1) + d(Part::Deferred, 1) + d(Part::Rest, 1));
    assert!(all <= took, "{all:?} of {took:?}");
}

/// Outside the two wholes nothing is counted, and a whole inside another one begins none.
#[test]
fn a_part_counts_only_inside_a_whole() {
    std::thread::spawn(|| {
        within(Part::Homes, || assert!(IN.get().is_none()));
        assert_eq!(MINE.get(), [[[0; 2]; PARTS.len()]; 2]);
        let _w = whole(Whole::Submit);
        {
            let _inner = whole(Whole::Place);
            assert_eq!(IN.get().unwrap().0, Whole::Submit);
        }
        assert_eq!(IN.get().unwrap().0, Whole::Submit, "the inner one does not end the outer one");
        assert_eq!(MINE.get()[Whole::Place as usize], [[0; 2]; PARTS.len()]);
    })
    .join()
    .unwrap();
}

#[test]
fn the_line_has_the_dearest_part_first_and_leaves_out_what_did_not_happen() {
    let before: Sums = [[7, 1_000_000]; PARTS.len()];
    assert_eq!(parts_line(&before, &before), None);
    let mut now = before;
    now[Part::Rest as usize] = [7 + 3, 1_000_000 + 2_500_000];
    now[Part::Zeros as usize] = [7 + 40, 1_000_000 + 8_000_000];
    now[Part::Tiles as usize] = [7 + 1, 1_000_000];
    let (times, ms, line) = parts_line(&now, &before).unwrap();
    assert_eq!((times, ms), (3, 10.5));
    assert_eq!(line, "zero scan 8.0 (40), rest 2.5 (3), tile mappings 0.0 (1)");
}

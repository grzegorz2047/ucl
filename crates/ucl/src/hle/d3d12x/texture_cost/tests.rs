#![cfg(feature = "t-d3d12x-sparse")]
use super::*;

#[test]
fn driver_categories_preserve_whole_count_and_time_without_changing_send() {
    let before = [[3, 10]; PARTS.len()];
    let mut now = before;
    now[Part::Rest as usize] = [4, 500_010];
    now[Part::Driver as usize] = [4, 100_010];
    now[Part::DriverReserved as usize] = [5, 800_010];
    now[Part::DriverCommitted as usize] = [6, 600_010];
    now[Part::DriverTiling as usize] = [7, 400_010];
    now[Part::DriverAllocation as usize] = [8, 200_010];
    now[Part::SendRecord as usize] = [9, 300_010];
    let line = driver_line(&now, &before);
    assert_eq!(line, "calls=15 ns=2100000 other=1/100000 reserved=2/800000 committed=3/600000 tiling=4/400000 allocation=5/200000");
    let (n, ms, parts) = parts_line(&now, &before).unwrap();
    assert_eq!(n, 1);
    assert!((ms - 2.9).abs() < 1e-8);
    assert_eq!(parts, "driver objects 2.1 (15), rest 0.5 (1), copies sent 0.3 (0)");
    assert_eq!(send_ns(&now, &before), 300_000);
    assert_eq!(driver_delta(&before, &now, 0), 0);
    assert_eq!(driver_delta(&before, &now, 1), 0);
}

#[test]
fn driver_categories_restore_the_parent_and_keep_placement_separate() {
    let before = MINE.get();
    for w in [Whole::Place, Whole::Submit] {
        let _whole = whole(w);
        let _driver = part(Part::DriverReserved);
        within(Part::DriverTiling, || {
            assert_eq!(IN.get().unwrap().1, Part::DriverTiling);
        });
        assert_eq!(IN.get().unwrap().1, Part::DriverReserved);
    }
    let now = MINE.get();
    for w in [Whole::Place, Whole::Submit] {
        let (a, b) = (&now[w as usize], &before[w as usize]);
        assert_eq!(driver_delta(a, b, 0), 2);
        assert_eq!(send_ns(a, b), 0);
    }
}

#[test]
fn texture_page_cost_folds_exclusive_children_into_pages_only_once() {
    let zero = [[0; 2]; PARTS.len()];
    let mut now = zero;
    now[Part::Rest as usize] = [1, 1_000_000];
    now[Part::Pages as usize] = [3, 2_000_000];
    now[Part::PageMirror as usize] = [3, 4_000_000];
    now[Part::PagePhysical as usize] = [2, 8_000_000];
    now[Part::PageRegion as usize] = [2, 16_000_000];
    now[Part::PageTouched as usize] = [1, 32_000_000];
    assert_eq!(page_line(&now, &zero), "calls=3 ns=62000000 other=2000000 mirror=3/4000000 physical=2/8000000 region=2/16000000 touched=1/32000000");
    let (n, ms, line) = parts_line(&now, &zero).unwrap();
    assert_eq!((n, ms), (1, 63.0));
    assert_eq!(line, "pages looked up 62.0 (3), rest 1.0 (1)");
    assert_eq!(page_ns(&zero, &now), 0);
}

#[test]
fn texture_page_cost_distinguishes_workers_nested_disabled_and_unrelated_lookups() {
    use crate::hle::d3d12x::barrier_stats::page_gap::Op;
    let run = |w: Whole| {
        let before = MINE.get();
        {
            let _w = whole(w);
            drop(page_if(Op::Physical, true));
            let _p = part(Part::Pages);
            drop(page_if(Op::Region, false));
            {
                let _m = page_if(Op::Mirror, true);
                drop(page_if(Op::Touched, true));
            }
            drop(page_if(Op::Touched, true));
        }
        let now = MINE.get();
        for kind in [Whole::Place, Whole::Submit] {
            let count = |p: Part| now[kind as usize][p as usize][0] - before[kind as usize][p as usize][0];
            let expected = u64::from(kind == w);
            assert_eq!([count(Part::Pages), count(Part::PageMirror), count(Part::PageTouched)], [expected; 3]);
            assert_eq!([count(Part::PagePhysical), count(Part::PageRegion)], [0; 2]);
        }
    };
    let worker = std::thread::spawn(move || run(Whole::Place));
    run(Whole::Submit);
    worker.join().unwrap();
}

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

#[test]
fn send_scopes_restore_the_parent_on_abort_and_exclude_other_parts() {
    fn abort() -> Result<(), ()> {
        let _turn = send_if(Part::SendTurn, true);
        let _validate = send_if(Part::SendValidate, true);
        Err(())
    }
    let before = MINE.get()[Whole::Submit as usize];
    let begin = Instant::now();
    {
        let _whole = whole(Whole::Submit);
        let _send = part(Part::Send);
        assert!(abort().is_err());
        assert_eq!(IN.get().unwrap().1, Part::Send);
        {
            let _fill = send_if(Part::SendFill, true);
            ms(1);
            within(Part::Pages, || {
                let _unrelated = send_if(Part::SendPlan, true);
                assert_eq!(IN.get().unwrap().1, Part::Pages);
                ms(2);
            });
            assert_eq!(IN.get().unwrap().1, Part::SendFill);
        }
        assert_eq!(IN.get().unwrap().1, Part::Send);
    }
    let elapsed = begin.elapsed();
    let now = MINE.get()[Whole::Submit as usize];
    let n = |p: Part| now[p as usize][0] - before[p as usize][0];
    assert_eq!((n(Part::Send), n(Part::SendFill)), (1, 1));
    assert_eq!((n(Part::SendTurn), n(Part::SendValidate)), (1, 1));
    assert_eq!((n(Part::SendExecute), n(Part::SendPlan)), (0, 0));
    let pages = now[Part::Pages as usize][1] - before[Part::Pages as usize][1];
    let send = send_ns(&now, &before);
    assert!(pages >= 2_000_000 && send >= 1_000_000);
    assert!(Duration::from_nanos(pages + send) <= elapsed);
}

#[test]
fn send_requires_opt_in_and_the_submit_send_scope() {
    assert!(send_if(Part::SendTake, true).around.is_none());
    {
        let _whole = whole(Whole::Place);
        let _send = part(Part::Send);
        assert!(send_if(Part::SendTake, true).around.is_none());
    }
    let _whole = whole(Whole::Submit);
    assert!(send_if(Part::SendTake, true).around.is_none());
    let _send = part(Part::Send);
    assert!(send_if(Part::SendTake, false).around.is_none());
    assert!(send_if(Part::SendTake, true).around.is_some());
    assert_eq!(IN.get().unwrap().1, Part::Send);
}

#[test]
fn send_fold_preserves_the_original_count_time_and_order() {
    let a: Sums = [[2, 4_000]; PARTS.len()];
    let mut b = a;
    b[Part::Rest as usize][0] += 3;
    b[Part::Send as usize][0] += 2;
    b[Part::Send as usize][1] += 50_000;
    b[Part::SendFill as usize][0] += 3;
    b[Part::SendFill as usize][1] += 500_000;
    b[Part::SendCap as usize][0] += 1;
    b[Part::SendCap as usize][1] += 450_000;
    b[Part::Pages as usize][0] += 2;
    b[Part::Pages as usize][1] += 750_000;
    let mut legacy = b;
    legacy[Part::Send as usize][1] += 950_000;
    legacy[Part::SendFill as usize] = a[Part::SendFill as usize];
    legacy[Part::SendCap as usize] = a[Part::SendCap as usize];
    assert_eq!(parts_line(&b, &a), parts_line(&legacy, &a));
    let (n, duration, display) = parts_line(&b, &a).unwrap();
    assert_eq!((n, duration), (3, 1.75));
    assert!(display.starts_with("copies sent 1.0 (2), pages looked up"));
    let old = Last([a, a], [20; COUNT_NAMES.len()]);
    let mut new = Last([b, a], old.1);
    new.1[SendCount::IssuedBytes as usize] += 9_876;
    let line = send_line(&new, &old);
    assert!(line.starts_with("calls=2 ns=1000000 other=50000 "));
    assert!(line.contains(" fill=3/500000 "));
    assert!(line.contains(" cap=1/450000 "));
    assert!(line.contains(" issuedbytes=9876 "));
    // A snapshot can split a batch. Preserve its time even when it did not begin here.
    b[Part::Send as usize][0] = a[Part::Send as usize][0];
    assert!(parts_line(&b, &a)
        .unwrap()
        .2
        .starts_with("copies sent 1.0 (0)"));
}

#[test]
fn send_pool_counts_a_zero_delay_separately_from_missing_worker_data() {
    fn row(caller: usize, workers: usize, first: Option<Duration>) -> [u64; 6] {
        let pairs = pool_counts(6, caller, workers, first);
        assert_eq!(
            pairs.map(|(c, _)| COUNT_NAMES[c as usize]),
            [
                "pooltasks",
                "callertasks",
                "workertasks",
                "workerbatches",
                "timedbatches",
                "firstns"
            ]
        );
        pairs.map(|(_, n)| n)
    }
    assert_eq!(row(6, 0, None), [6, 6, 0, 0, 0, 0]);
    assert_eq!(row(0, 6, Some(Duration::ZERO)), [6, 0, 6, 1, 1, 0]);
    assert_eq!(
        row(1, 5, Some(Duration::from_nanos(700))),
        [6, 1, 5, 1, 1, 700]
    );
}

#[test]
fn levels_cost_buckets_fold_into_original_without_affecting_send() {
    let a: Sums = [[4, 3_000]; PARTS.len()];
    let mut b = a;
    b[Part::Rest as usize][0] += 3;
    b[Part::Levels as usize][0] += 2;
    b[Part::Levels as usize][1] += 300_000;
    b[Part::Send as usize][0] += 4;
    b[Part::SendFill as usize][1] += 500_000;
    let mut old = b;
    for (i, p) in [
        Part::LevelAlias,
        Part::LevelPool,
        Part::LevelBudget,
        Part::LevelSignal,
        Part::LevelPriority,
        Part::LevelWait,
    ]
    .into_iter()
    .enumerate()
    {
        let n = (i + 1) as u64;
        b[p as usize][0] += n;
        b[p as usize][1] += n * 100_000;
        old[Part::Levels as usize][1] += n * 100_000;
    }
    assert_eq!(parts_line(&b, &a), parts_line(&old, &a));
    assert_eq!(level_line(&b,&a), "calls=2 ns=2400000 other=300000 alias=1/100000 pool=2/200000 budget=3/300000 signal=4/400000 priority=5/500000 wait=6/600000");
    assert_eq!(send_ns(&b, &a), 500_000);
    // A snapshot may split a region. A zero count cannot discard duration.
    b[Part::Levels as usize][0] = a[Part::Levels as usize][0];
    assert!(level_line(&b, &a).starts_with("calls=0 ns=2400000 "));
}

#[test]
fn levels_cost_filters_restore_parent_and_separate_nested_buckets() {
    let _absent = level_if(Part::LevelPool, true);
    assert!(IN.get().is_none());
    {
        let _w = whole(Whole::Place);
        let _levels = part(Part::Levels);
        let _off = level_if(Part::LevelPool, true);
        assert_eq!(IN.get().unwrap().1, Part::Levels);
    }
    let _w = whole(Whole::Submit);
    let _unrelated = level_if(Part::LevelWait, true);
    assert_eq!(IN.get().unwrap().1, Part::Rest);
    let _levels = part(Part::Levels);
    let _disabled = level_if(Part::LevelAlias, false);
    assert_eq!(IN.get().unwrap().1, Part::Levels);
    {
        let _pool = level_if(Part::LevelPool, true);
        {
            let _budget = level_if(Part::LevelBudget, true);
            assert_eq!(IN.get().unwrap().1, Part::LevelBudget);
            let _driver = part(Part::Driver);
            let _off = level_if(Part::LevelWait, true);
            assert_eq!(IN.get().unwrap().1, Part::Driver);
        }
        assert_eq!(IN.get().unwrap().1, Part::LevelPool);
    }
    assert_eq!(IN.get().unwrap().1, Part::Levels);
}

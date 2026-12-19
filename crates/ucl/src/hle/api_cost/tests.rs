#![cfg(feature = "t-core-host")]
use super::*;

#[test]
fn a_call_is_counted_with_its_time() {
    // (in the order of the enum: a name stands for its own count)
    assert!(CALLS.iter().enumerate().all(|(k, c)| c.0 as usize == k));
    let before = totals()[Call::Memory as usize];
    {
        let mut t = time(Call::Pipeline);
        t.call = Call::Memory;
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let after = totals()[Call::Memory as usize];
    assert!(after.0 > before.0 && after.1 >= before.1 + 2000);
}

#[test]
fn the_submitting_thread_has_its_own_count() {
    // (no other test makes a submitter: this thread is it)
    note_submitter();
    let me = this_thread();
    assert_eq!(SUBMITTER.load(Ordering::Relaxed), me);
    std::thread::spawn(note_submitter).join().unwrap();
    assert_eq!(SUBMITTER.load(Ordering::Relaxed), me, "the first thread stays the submitting one");
    let k = Call::FenceSettle as usize;
    let (all, mine) = (totals()[k], submitter_totals()[k]);
    add(Call::FenceSettle, Duration::from_micros(300));
    std::thread::spawn(|| add(Call::FenceSettle, Duration::from_micros(50))).join().unwrap();
    let (all2, mine2) = (totals()[k], submitter_totals()[k]);
    assert_eq!((all2.0 - all.0, all2.1 - all.1), (2, 350));
    assert_eq!((mine2.0 - mine.0, mine2.1 - mine.1), (1, 300));
}

#[test]
fn sub_microsecond_calls_accumulate_without_truncation() {
    let k = Call::ListBarrier as usize;
    let before = totals()[k];
    for _ in 0..1000 {
        add(Call::ListBarrier, Duration::from_nanos(500));
    }
    let after = totals()[k];
    assert_eq!(after.0 - before.0, 1000);
    assert_eq!(after.1 - before.1, 500);
}

#[test]
fn time_if_disabled_adds_zero_counts_and_zero_time() {
    let k = Call::ListLifecycle as usize;
    let before_all = totals()[k];
    let before_sub = submitter_totals()[k];
    {
        let guard = time_if(false, Call::ListLifecycle);
        assert!(guard.is_none());
    }
    assert_eq!(totals()[k], before_all);
    assert_eq!(submitter_totals()[k], before_sub);
}

#[test]
fn submitter_summary_excludes_sub_calls_and_reports_completed_window() {
    let before = [(0u64, 0u64); CALLS.len()];
    assert_eq!(submitter_summary_line(&before, &before, 2000), None);

    let mut now = before;
    // Top-level calls: 100 + 250 + 50 = 400 ms completed
    now[Call::Submit as usize] = (10, 100_000);
    now[Call::DrawRecord as usize] = (500, 250_000);
    now[Call::BindState as usize] = (2000, 50_000);
    // Nested sub-calls: displayed, but excluded from `completed`
    now[Call::PipelineWait as usize] = (3, 40_000);
    now[Call::PresentCopyWait as usize] = (2, 30_000);
    now[Call::ViewWant as usize] = (400, 90_000);

    let line = submitter_summary_line(&now, &before, 2000).unwrap();
    assert!(line.contains("10 ExecuteCommandLists in 100 ms"), "{line}");
    assert!(line.contains("500 draw recording in 250 ms"), "{line}");
    assert!(line.contains("2000 state and root bindings in 50 ms"), "{line}");
    assert!(line.contains("3 waits for pipelines being built in 40 ms"), "{line}");
    assert!(line.contains("2 waits of a present for the last frame's copy in 30 ms"), "{line}");
    assert!(line.contains("400 GPU-view tile asks in 90 ms"), "{line}");
    assert!(line.ends_with("; completed 400 ms (window 2000 ms)"), "{line}");
    assert!(!line.contains("untimed"), "{line}");
    assert!(is_sub_call(Call::PresentCopyWait) && is_sub_call(Call::PipelineWait) && is_sub_call(Call::ViewWant));
    assert!(!is_sub_call(Call::Submit) && !is_sub_call(Call::DrawRecord) && !is_sub_call(Call::FenceWait));
}

#[test]
fn the_parts_of_a_present_are_not_counted_twice() {
    // (they run inside `Present`, or inside `Submit` on the fallback's presents)
    let before = [(0u64, 0u64); CALLS.len()];
    let mut now = before;
    now[Call::Present as usize] = (60, 50_000);
    now[Call::PresentLockWait as usize] = (120, 1_000);
    now[Call::PresentRecord as usize] = (60, 20_000);
    now[Call::PresentSwap as usize] = (60, 25_000);
    now[Call::PresentDumpWait as usize] = (1, 2_000);
    let line = submitter_summary_line(&now, &before, 2000).unwrap();
    assert!(line.contains("60 copies of a present recorded and submitted in 20 ms"), "{line}");
    assert!(line.contains("60 swap chain Presents in 25 ms"), "{line}");
    assert!(line.ends_with("; completed 50 ms (window 2000 ms)"), "{line}");
}

#[test]
fn summary_retains_nonzero_duration_delta_when_count_delta_is_zero() {
    // Deterministic torn-snapshot sequence `(0,0) -> (1,0) -> (1,400_000)` on a top-level
    // call and `(0,0) -> (1,0) -> (1,50_000)` on a nested sub-call: the second tick must
    // retain the 400 ms duration in both `all_threads_summary_parts` and `submitter_summary_line`,
    // without double-counting the nested sub-call into `completed`.
    let snap0 = [(0u64, 0u64); CALLS.len()];
    let mut snap1 = snap0;
    snap1[Call::FenceWait as usize] = (1, 0);
    snap1[Call::ViewWant as usize] = (1, 0);
    let mut snap2 = snap1;
    snap2[Call::FenceWait as usize] = (1, 400_000);
    snap2[Call::ViewWant as usize] = (1, 50_000);

    let sub1 = submitter_summary_line(&snap1, &snap0, 2000).unwrap();
    assert!(sub1.contains("1 blocking fence waits in 0 ms"), "{sub1}");
    assert!(sub1.contains("1 GPU-view tile asks in 0 ms"), "{sub1}");
    assert!(sub1.ends_with("; completed 0 ms (window 2000 ms)"), "{sub1}");

    let sub2 = submitter_summary_line(&snap2, &snap1, 2000).unwrap();
    assert!(sub2.contains("0 blocking fence waits in 400 ms"), "{sub2}");
    assert!(sub2.contains("0 GPU-view tile asks in 50 ms"), "{sub2}");
    assert!(sub2.ends_with("; completed 400 ms (window 2000 ms)"), "{sub2}");

    let all2 = all_threads_summary_parts(&snap2, &snap1);
    assert!(all2.iter().any(|s| s == "0 blocking fence waits in 400 ms"), "{all2:?}");
    assert!(all2.iter().any(|s| s == "0 GPU-view tile asks in 50 ms"), "{all2:?}");
}

#[test]
fn submitter_counter_pair_snapshots_are_coherent_under_concurrent_writes() {
    use std::sync::Arc;
    const N: u64 = 50_000;
    const STEP_NS: u64 = 10_000_000; // 10_000 us per call
    let pair = Arc::new(CounterPair::new());
    let writer_pair = Arc::clone(&pair);
    let writer = std::thread::spawn(move || {
        for _ in 0..N {
            writer_pair.add_single_writer(STEP_NS);
        }
    });
    let mut samples = 0u64;
    loop {
        let (count, us) = pair.load_coherent();
        assert_eq!(us, count * (STEP_NS / 1000), "torn snapshot observed: count={count}, us={us}");
        samples += 1;
        if count == N {
            break;
        }
    }
    writer.join().unwrap();
    assert!(samples >= 1);
    assert_eq!(pair.load_coherent(), (N, N * (STEP_NS / 1000)));
}

#[test]
fn submitter_summary_describes_straddling_completed_call_without_untimed_claim() {
    // Synthetic 2.5 s blocking fence wait starting at t=0.0 s and completing at t=2.5 s
    // across two 2.0 s activity ticks: tick 1 sees no completed calls; tick 2 reports the
    // completed 2500 ms call alongside the 2000 ms window without claiming "0 ms untimed".
    let snap0 = [(0u64, 0u64); CALLS.len()];
    let tick1_snap = snap0;
    assert_eq!(submitter_summary_line(&tick1_snap, &snap0, 2000), None);

    let mut tick2_snap = tick1_snap;
    tick2_snap[Call::FenceWait as usize] = (1, 2_500_000);
    let tick2 = submitter_summary_line(&tick2_snap, &tick1_snap, 2000).unwrap();
    assert_eq!(tick2, "1 blocking fence waits in 2500 ms; completed 2500 ms (window 2000 ms)");
    assert!(!tick2.contains("untimed"), "{tick2}");
}

#[test]
fn cost_and_counter_pair_are_cache_line_aligned() {
    assert!(std::mem::align_of::<PaddedCost>() >= 64);
    assert!(std::mem::size_of::<PaddedCost>() >= 64);
    assert!(std::mem::align_of::<CounterPair>() >= 64);
    assert!(std::mem::size_of::<CounterPair>() >= 64);
}

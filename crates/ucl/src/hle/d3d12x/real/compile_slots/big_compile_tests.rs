#![cfg(feature = "t-d3d12x-real")]
use super::*;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

#[test]
fn a_late_build_waits_for_half_the_headroom() {
    let bytes = huge_pso_bytes();
    assert_eq!(headroom_for(bytes, false), big_compile_headroom(bytes));
    assert_eq!(headroom_for(bytes, true), big_compile_headroom(bytes) / 2);
    // (the class's floor: 3 GB, 1.5 GB for a late one - what one such compile takes)
    assert_eq!(headroom_for(1 << 20, false), 3 << 30);
    assert_eq!(headroom_for(1 << 20, true), 3 << 29);
    // a giant program keeps a headroom that grows with it
    assert_eq!(headroom_for(32 << 20, true), (32u64 << 20) * 256);
    // under Wine, synthetic swap must not mask tight physical memory
    assert_eq!(big_compile_avail_for(1 << 30, 20 << 30, false), 20 << 30);
    assert_eq!(big_compile_avail_for(1 << 30, 20 << 30, true), 1 << 30);
    assert_eq!(driver_blob_ram_limit(COMPUTE_BLOBS_MAX, false), COMPUTE_BLOBS_MAX);
    assert_eq!(driver_blob_ram_limit(COMPUTE_BLOBS_MAX, true), DRIVER_BLOBS_WINE_CAP);
    assert_eq!(driver_blob_ram_limit(1024, true), 1024);
}

#[test]
fn wanted_builds_bypass_commit_and_unwanted_slot_but_respect_hard_cap() {
    static S: Slots = Slots::new(1, 2);
    let held = big_compile_turn(&S, || true, || false, || false);
    assert_eq!(*S.n.lock().unwrap(), 1);
    // Unwanted slot is full, but a wanted build immediately takes the 2nd (wanted) slot and
    // bypasses the commit-free check.
    let held_wanted = big_compile_turn(&S, || false, || true, || false);
    assert_eq!(*S.n.lock().unwrap(), 2);
    // A 3rd wanted build MUST wait while both slots are occupied (hard cap = 2).
    let t = std::thread::spawn(|| {
        let _g = big_compile_turn(&S, || false, || true, || false);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!t.is_finished(), "3rd concurrent wanted huge compile must wait for hard cap");
    drop(held_wanted);
    t.join().unwrap();
    drop(held);
    assert_eq!(*S.n.lock().unwrap(), 0);
    // Without commit free: an unwanted build waits without holding a slot until it becomes
    // wanted, then acquires a slot and proceeds.
    static WANTED2: AtomicBool = AtomicBool::new(false);
    let t0 = Instant::now();
    let t = std::thread::spawn(|| {
        let _g = big_compile_turn(&S, || false, || WANTED2.load(Ordering::Acquire), || false);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!t.is_finished(), "no commit free: unwanted build waits");
    assert_eq!(*S.n.lock().unwrap(), 0, "unwanted commit-blocked build must not hold a slot");
    WANTED2.store(true, Ordering::Release);
    t.join().unwrap();
    assert!(t0.elapsed() < Duration::from_secs(5));
    assert_eq!(*S.n.lock().unwrap(), 0, "the slot went back");
}

#[test]
fn unwanted_commit_waiter_does_not_starve_wanted_compile() {
    // Mirrors GIANT_COMPILES (`most == 1, wanted_most == 1`) under low commit (< 3 GiB):
    // an unwanted compile waiting on commit headroom must never hold the slot and deadlock a
    // wanted compile.
    static S: Slots = Slots::new(1, 1);
    static FREE: AtomicBool = AtomicBool::new(false);
    let bg = std::thread::spawn(|| {
        let _g = big_compile_turn(&S, || FREE.load(Ordering::Acquire), || false, || false);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!bg.is_finished(), "unwanted compile waits for commit");
    assert_eq!(*S.n.lock().unwrap(), 0, "unwanted compile must not hold slot while commit-blocked");
    let t0 = Instant::now();
    let wanted = big_compile_turn(&S, || false, || true, || false);
    assert!(t0.elapsed() < Duration::from_secs(1), "wanted compile must acquire slot immediately");
    assert_eq!(*S.n.lock().unwrap(), 1);
    drop(wanted);
    FREE.store(true, Ordering::Release);
    bg.join().unwrap();
    assert_eq!(*S.n.lock().unwrap(), 0);
}

#[test]
fn wanted_burst_is_hard_capped_to_wanted_most() {
    use std::sync::atomic::AtomicUsize;
    static S: Slots = Slots::new(1, 2);
    static IN: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    let t: Vec<_> = (0..12)
        .map(|_| {
            std::thread::spawn(|| {
                let _g = big_compile_turn(&S, || false, || true, || false);
                let now = IN.fetch_add(1, Ordering::SeqCst) + 1;
                PEAK.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(15));
                IN.fetch_sub(1, Ordering::SeqCst);
            })
        })
        .collect();
    t.into_iter().for_each(|h| h.join().unwrap());
    assert_eq!(PEAK.load(Ordering::SeqCst), 2, "12 concurrent wanted huge compiles must cap at 2");
    assert_eq!(*S.n.lock().unwrap(), 0);
}

#[test]
fn env_counts_parse() {
    assert_eq!(env_count(None, 2, 1, 64), 2);
    assert_eq!(env_count(Some(" 4 "), 2, 1, 64), 4);
    assert_eq!(env_count(Some("0"), 2, 1, 64), 1, "at least one slot: no deadlock");
    assert_eq!(env_count(Some("lots"), 2, 1, 64), 2);
    assert_eq!(env_count(Some("1000"), 2, 1, 64), 64, "an accidental value cannot defeat the cap");
    assert_eq!(env_count(Some("524288"), 256 << 10, 1, usize::MAX), 512 << 10);
}

#[test]
fn only_huge_compiles_get_a_gate_note() {
    let ms = Duration::from_millis(5);
    assert_eq!(gate_note(false, false, ms), "", "a small compile (UCL_PSO_TRACE) is not called huge");
    assert_eq!(gate_note(true, true, ms), ", gated (waited 5 ms)");
    assert!(gate_note(true, false, ms).contains("ungated here"));
}

/// A build ahead of its pipeline's first use takes a free slot when nobody else waits for
/// one, and gives its turn to a build that is not ahead (one a bind gave up waiting for).
#[test]
fn a_build_ahead_gives_its_turn_to_any_other() {
    static S: Slots = Slots::new(1, 1);
    static ORDER: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    // a free slot and nobody waiting: at once
    drop(big_compile_turn(&S, || true, || false, || true));
    let held = big_compile_turn(&S, || true, || false, || false);
    let other = std::thread::spawn(|| {
        let g = big_compile_turn(&S, || true, || false, || false);
        ORDER.lock().unwrap().push("other");
        std::thread::sleep(Duration::from_millis(50));
        drop(g);
    });
    std::thread::sleep(Duration::from_millis(120));
    let ahead = std::thread::spawn(|| {
        let g = big_compile_turn(&S, || true, || false, || true);
        ORDER.lock().unwrap().push("ahead");
        drop(g);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!other.is_finished() && !ahead.is_finished(), "the slot is taken: both wait");
    drop(held);
    other.join().unwrap();
    ahead.join().unwrap();
    assert_eq!(*ORDER.lock().unwrap(), ["other", "ahead"]);
    assert_eq!((*S.n.lock().unwrap(), S.urgent.load(Ordering::Acquire)), (0, 0));
}

/// In the lane of giant compiles (`most == 1, wanted_most == 1`) a build ahead of its
/// pipeline's first use takes no slot, not even a free one, so a wanted giant build goes at
/// once instead of waiting for its whole compile; once its pipeline is used it takes its turn.
#[test]
fn a_build_ahead_takes_no_giant_slot_until_its_pipeline_is_used() {
    assert!(!GIANT_COMPILES.ahead && BIG_COMPILES.ahead, "only the giant lane is closed to builds ahead");
    static S: Slots = Slots::closed_to_ahead(1, 1);
    static USED: AtomicBool = AtomicBool::new(false);
    let ahead = std::thread::spawn(|| {
        let _g = big_compile_turn(&S, || true, || false, || !USED.load(Ordering::Acquire));
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!ahead.is_finished(), "a build ahead waits although the slot is free");
    assert_eq!(*S.n.lock().unwrap(), 0, "a build ahead must not hold the giant slot");
    let t0 = Instant::now();
    let wanted = big_compile_turn(&S, || false, || true, || false);
    assert!(t0.elapsed() < Duration::from_secs(1), "a wanted giant build must take the slot at once");
    USED.store(true, Ordering::Release);
    std::thread::sleep(Duration::from_millis(120));
    assert!(!ahead.is_finished(), "used now, it waits for the slot the wanted build holds");
    drop(wanted);
    ahead.join().unwrap();
    assert_eq!((*S.n.lock().unwrap(), S.urgent.load(Ordering::Acquire)), (0, 0));
}

#[test]
fn a_graphics_compile_log_says_where_the_time_went_before_it() {
    let s = Duration::from_secs;
    assert_eq!(stage_note(Some(s(10)), s(4), s(3), s(1)), "; 10000 ms since its build started: VS 4000 ms, PS 3000 ms, gate 1000 ms, other 2000 ms");
    assert_eq!(stage_note(None, s(4), s(3), s(0)), "; VS 4000 ms, PS 3000 ms, gate 0 ms");
}

#[test]
fn driver_builds_count_while_running_and_once_done() {
    let b = DriverBuilds::new();
    {
        let _one = b.building();
        let _two = b.building();
        let _wait = b.waiting();
        assert_eq!(b.counts(), (2, 1, 0));
    }
    assert_eq!(b.counts(), (0, 0, 2), "a wait is not a build");
}

unsafe extern "system" fn counting_driver(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
    // the global counter: other tests' builds can run too, so at least this one
    if DRIVER_BUILDS.counts().0 >= 1 { S_OK } else { S_FALSE }
}

unsafe extern "system" fn blob_driver(_: *mut c_void, _: *const c_void, _: *const GUID, _: *mut *mut c_void) -> HRESULT {
    if BLOB_SUPPLIED.with(|b| b.get()) { S_OK } else { S_FALSE }
}

#[test]
fn every_driver_call_is_counted_and_a_blob_load_is_not() {
    let done = DRIVER_BUILDS.counts().2;
    let call = |f: PsoFn| unsafe { driver_pso(f, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), std::ptr::null_mut()) };
    assert_eq!(call(counting_driver), S_OK, "counted while in the driver");
    assert!(DRIVER_BUILDS.counts().2 > done);
    // a compile given a driver blob reaches the driver as a load; a cold one does not
    assert_eq!(driver_compile_identified("test", 1, false, Some(1), true, || call(blob_driver)).0, S_OK);
    assert_eq!(driver_compile_identified("test", 1, false, Some(1), false, || call(blob_driver)).0, S_FALSE);
    assert_eq!(driver_compile_identified("two-pass test", 1, false, None, true, || call(blob_driver)).0, S_OK,
        "a cache hit without a console record is still a driver-blob load");
    let _ = std::panic::catch_unwind(|| driver_compile_identified("panic test", 1, false, None, true, || panic!("driver panic")));
    assert!(!BLOB_SUPPLIED.with(|b| b.get()), "reset after the call");
}

#[test]
fn giant_driver_compiles_have_their_own_lane() {
    assert!(std::ptr::eq(compile_slots(GIANT_DRIVER_COMPILE - 1), &BIG_COMPILES));
    assert!(std::ptr::eq(compile_slots(GIANT_DRIVER_COMPILE), &GIANT_COMPILES));
}

#[test]
fn medium_compute_class_is_amd_only_and_respects_the_huge_override() {
    let amd = 0x1002;
    let nvidia = 0x10de;
    assert!(!medium_compute_compile("compute", AMD_MEDIUM_COMPUTE - 1, 256 << 10, amd));
    assert!(medium_compute_compile("compute", AMD_MEDIUM_COMPUTE, 256 << 10, amd));
    assert!(medium_compute_compile("compute retry", 217 << 10, 256 << 10, amd));
    assert!(!medium_compute_compile("compute", MEDIUM_COMPUTE_END, 256 << 10, amd));
    assert!(!medium_compute_compile("graphics", 180 << 10, 256 << 10, amd));
    assert!(!medium_compute_compile("compute", 180 << 10, 256 << 10, nvidia));
    assert!(!medium_compute_compile("compute", 180 << 10, 128 << 10, amd),
        "a lower UCL_HUGE_PSO_BYTES routes this size through the existing huge lane");
    assert!(!std::ptr::eq(&*MEDIUM_COMPILES, &BIG_COMPILES),
        "medium compute must not occupy the existing huge slot");
}

#[test]
fn medium_compute_concurrency_scales_down_below_32_gib() {
    assert_eq!(medium_pso_defaults(Some(16u64 << 30)), (2, 3));
    assert_eq!(medium_pso_defaults(Some((32u64 << 30) - 1)), (2, 3));
    assert_eq!(medium_pso_defaults(Some(32u64 << 30)), (3, 4));
    assert_eq!(medium_pso_defaults(Some(64u64 << 30)), (3, 4));
    assert_eq!(medium_pso_defaults(None), (3, 4));
}

#[test]
fn only_a_cold_compute_compile_takes_a_slot() {
    assert!(!gate_compute_driver_compile(true), "the cached-blob attempt bypasses the gate");
    assert!(gate_compute_driver_compile(false), "a cold attempt, including a retry, is gated");
}

#[test]
fn the_concurrency_limit_holds_and_all_finish() {
    use std::sync::atomic::AtomicUsize;
    static S: Slots = Slots::new(2, 2);
    static IN: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    // the two holders of the slots meet here: both are inside at once, deterministically
    static BOTH: std::sync::Barrier = std::sync::Barrier::new(2);
    let t: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                let _g = big_compile_turn(&S, || true, || false, || false);
                let now = IN.fetch_add(1, Ordering::SeqCst) + 1;
                PEAK.fetch_max(now, Ordering::SeqCst);
                BOTH.wait();
                IN.fetch_sub(1, Ordering::SeqCst);
                BOTH.wait();
            })
        })
        .collect();
    let t0 = Instant::now();
    t.into_iter().for_each(|t| t.join().unwrap());
    assert!(t0.elapsed() < Duration::from_secs(10), "no deadlock");
    assert_eq!(PEAK.load(Ordering::SeqCst), 2);
    assert_eq!(*S.n.lock().unwrap(), 0);
}

#[test]
fn small_and_title_thread_compiles_bypass_the_gate() {
    // every slot taken: a small compile on a worker, and a huge one on an unnamed (title)
    // thread, both go on at once
    // (both lanes: a huge compile of any size would block on a gate it should bypass)
    let mut held: Vec<_> = (0..huge_pso_concurrency()).map(|_| big_compile_turn(&BIG_COMPILES, || true, || false, || false)).collect();
    held.push(big_compile_turn(&GIANT_COMPILES, || true, || false, || false));
    let small = std::thread::Builder::new()
        .name("ucl-pso-test".into())
        .spawn(|| driver_compile("test", huge_pso_bytes() - 1, true, || 7))
        .unwrap();
    let t0 = Instant::now();
    assert_eq!(small.join().unwrap(), 7);
    let big = huge_pso_bytes().max(GIANT_DRIVER_COMPILE - 1);
    assert_eq!(std::thread::spawn(move || driver_compile("test", big, true, || 8)).join().unwrap(), 8);
    assert_eq!(std::thread::spawn(|| driver_compile("test", usize::MAX / 2, true, || 8)).join().unwrap(), 8);
    assert!(t0.elapsed() < Duration::from_secs(2));
    drop(held);
}

#[test]
fn headroom_is_the_3_gb_floor_until_512_times_the_dxil_exceeds_it() {
    // the class from huge_pso_bytes() up to 6 MiB of DXIL: the floor, unchanged
    assert_eq!(big_compile_headroom(huge_pso_bytes()), 3 << 30);
    assert_eq!(big_compile_headroom(6 << 20), 3 << 30);
    // above it the wait scales with the program: the 29.8 MB one that grew past 14 GB of
    // free commit (#1269) waits for 15 GB
    assert_eq!(big_compile_headroom(8 << 20), 4 << 30);
    assert_eq!(big_compile_headroom(29_800_000), 29_800_000u64 * 512);
}

#[test]
fn unwanted_builds_go_one_at_a_time_when_the_commit_is_there() {
    static S: Slots = Slots::new(1, 2);
    let first = big_compile_turn(&S, || true, || false, || false);
    let t = std::thread::spawn(|| {
        let _g = big_compile_turn(&S, || true, || false, || false);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!t.is_finished(), "one at a time");
    drop(first);
    t.join().unwrap();
    assert_eq!(*S.n.lock().unwrap(), 0);
}

#[test]
fn wanted_compile_strictly_preempts_non_wanted_and_late_waiters() {
    // Part 1: Deterministic wake-inversion proof — even while the slot is FREE (`*n == 0`), a
    // non-wanted (normal or late) build MUST NOT acquire the slot while `wanted_waiting > 0`
    // (the exact window after a holder releases the slot before the waiting wanted thread wakes).
    static S_INV: Slots = Slots::new(1, 1);
    S_INV.wanted_waiting.store(1, Ordering::Release);
    let bg_inv = std::thread::spawn(|| {
        let _g = big_compile_turn_with_late(&S_INV, || true, || false, || false, || false);
    });
    let late_inv = std::thread::spawn(|| {
        let _g = big_compile_turn_with_late(&S_INV, || true, || false, || false, || true);
    });
    std::thread::sleep(Duration::from_millis(120));
    assert!(!bg_inv.is_finished(), "non-wanted build stole free slot while wanted_waiting > 0");
    assert!(!late_inv.is_finished(), "late build stole free slot while wanted_waiting > 0");
    assert_eq!(*S_INV.n.lock().unwrap(), 0, "no non-wanted build may hold the slot while wanted_waiting > 0");
    // A real wanted build acquires immediately despite `wanted_waiting > 0`.
    let wanted_inv = big_compile_turn_with_late(&S_INV, || false, || true, || false, || false);
    assert_eq!(*S_INV.n.lock().unwrap(), 1);
    S_INV.wanted_waiting.store(0, Ordering::Release);
    drop(wanted_inv);
    bg_inv.join().unwrap();
    late_inv.join().unwrap();
    assert_eq!((*S_INV.n.lock().unwrap(), S_INV.urgent.load(Ordering::Acquire), S_INV.wanted_waiting.load(Ordering::Acquire)), (0, 0, 0));

    // Part 2: End-to-end multithreaded gate contention (wanted > urgent bg > late whole-PSO).
    static S: Slots = Slots::new(1, 1);
    static ORDER: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    ORDER.lock().unwrap().clear();

    // Hold the single slot so all contenders queue at the gate.
    let held = big_compile_turn_with_late(&S, || true, || false, || false, || false);

    // Spawn 4 non-wanted contenders (2 normal background + 2 late/whole-replacement) BEFORE the
    // wanted contender so OS wake ordering alone would strongly favor them without `wanted_waiting`.
    let mut non_wanted = Vec::new();
    for i in 0..4 {
        let is_late = i >= 2;
        non_wanted.push(std::thread::spawn(move || {
            let g = big_compile_turn_with_late(&S, || true, || false, || false, || is_late);
            ORDER.lock().unwrap().push(if is_late { "late" } else { "bg" });
            std::thread::sleep(Duration::from_millis(15));
            drop(g);
        }));
    }
    // Wait until the 2 normal non-wanted contenders have registered in `urgent`.
    let deadline = Instant::now() + Duration::from_secs(5);
    while S.urgent.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(S.urgent.load(Ordering::Acquire), 2, "only non-late builds increment urgent");

    // Now queue a wanted compile: it increments `wanted_waiting` and MUST take the slot first!
    let wanted = std::thread::spawn(|| {
        let g = big_compile_turn_with_late(&S, || false, || true, || false, || false);
        ORDER.lock().unwrap().push("wanted");
        std::thread::sleep(Duration::from_millis(25));
        drop(g);
    });
    while S.wanted_waiting.load(Ordering::Acquire) < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(S.wanted_waiting.load(Ordering::Acquire), 1);

    drop(held);
    wanted.join().unwrap();
    for h in non_wanted {
        h.join().unwrap();
    }

    let order = ORDER.lock().unwrap().clone();
    assert_eq!(order.len(), 5, "{order:?}");
    assert_eq!(order[0], "wanted", "wanted compile must beat all non-wanted/late waiters: {order:?}");
    // After wanted completes, normal non-wanted (`urgent`) compiles must beat `late` (`ucl-pso-whole`) compiles.
    assert_eq!(&order[1..3], ["bg", "bg"], "urgent non-late compiles must beat late compiles: {order:?}");
    assert_eq!(&order[3..5], ["late", "late"], "late compiles run last: {order:?}");
    assert_eq!((*S.n.lock().unwrap(), S.urgent.load(Ordering::Acquire), S.wanted_waiting.load(Ordering::Acquire)), (0, 0, 0));
}

#[test]
fn late_whole_replacement_yields_to_urgent_but_is_allowed_in_giant_lane_when_idle() {
    static S: Slots = Slots::closed_to_ahead(1, 1);
    static ORDER: Mutex<Vec<&str>> = Mutex::new(Vec::new());

    // When idle, a late build (`ucl-pso-whole`) CAN acquire a giant slot (unlike `ahead`).
    let idle_late = big_compile_turn_with_late(&S, || true, || false, || false, || true);
    assert_eq!(*S.n.lock().unwrap(), 1);
    drop(idle_late);

    // When contested by an urgent build, `late` yields until the urgent build finishes.
    let held = big_compile_turn_with_late(&S, || true, || false, || false, || false);
    let late_t = std::thread::spawn(|| {
        let g = big_compile_turn_with_late(&S, || true, || false, || false, || true);
        ORDER.lock().unwrap().push("late");
        drop(g);
    });
    std::thread::sleep(Duration::from_millis(60));
    let urgent_t = std::thread::spawn(|| {
        let g = big_compile_turn_with_late(&S, || true, || false, || false, || false);
        ORDER.lock().unwrap().push("urgent");
        std::thread::sleep(Duration::from_millis(30));
        drop(g);
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while S.urgent.load(Ordering::Acquire) < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(S.urgent.load(Ordering::Acquire), 1);

    drop(held);
    urgent_t.join().unwrap();
    late_t.join().unwrap();
    assert_eq!(*ORDER.lock().unwrap(), ["urgent", "late"]);
    assert_eq!((*S.n.lock().unwrap(), S.urgent.load(Ordering::Acquire), S.wanted_waiting.load(Ordering::Acquire)), (0, 0, 0));
}

#[test]
fn driver_compile_finish_advances_build_completions() {
    let before = crate::hle::d3d12x::pso_async::build_completions();
    let (res, _) = driver_compile_identified("compute", 1024, false, Some(0x1234), false, || 42usize);
    assert_eq!(res, 42);
    assert!(
        crate::hle::d3d12x::pso_async::build_completions() > before,
        "driver_compile_identified must bump build_completions on completion"
    );
}

#[test]
fn advance_cpu_progress_requires_min_step_and_rejects_flat_cpu() {
    let mut last = 1_000_000u64;
    // Flat or sub-threshold (< 10 ms) CPU time does not advance progress (catches wedged threads).
    assert!(!advance_cpu_progress(&mut last, 1_000_000, CPU_PROGRESS_STEP_100NS));
    assert!(!advance_cpu_progress(&mut last, 1_099_999, CPU_PROGRESS_STEP_100NS));
    assert_eq!(last, 1_000_000);
    // >= 10 ms advances baseline and returns true.
    assert!(advance_cpu_progress(&mut last, 1_100_000, CPU_PROGRESS_STEP_100NS));
    assert_eq!(last, 1_100_000);
    // Subsequent flat poll returns false.
    assert!(!advance_cpu_progress(&mut last, 1_100_000, CPU_PROGRESS_STEP_100NS));
}

#[test]
fn active_driver_compile_guard_tracks_live_cpu_progress_and_summary() {
    let started = Instant::now();
    let guard = ActiveDriverCompileGuard::enter(started, Some(0x062468c09af883b9), 945_064, false);
    let before = sample_active_driver_cpu_progress();
    let cpu_before = {
        let list = ACTIVE_DRIVER_COMPILES.lock().unwrap();
        list.iter().find(|e| e.id == guard.id).unwrap().last_cpu_100ns
    };

    // A busy machine can give this thread less than 10 ms of CPU in 60 ms of wall time.
    // Another compile can advance the shared token, so check our own entry as well.
    let burn_start = Instant::now();
    let mut acc = 0u64;
    let (summary, longest) = loop {
        for i in 0..50_000u64 {
            acc = acc.wrapping_mul(6364136223846793005).wrapping_add(i);
        }
        std::hint::black_box(acc);
        if burn_start.elapsed() < Duration::from_millis(60) {
            continue;
        }
        sample_active_driver_cpu_progress();
        let progressed = ACTIVE_DRIVER_COMPILES.try_lock().is_ok_and(|list| {
            list.iter().any(|e| e.id == guard.id && e.last_cpu_100ns >= cpu_before + CPU_PROGRESS_STEP_100NS)
        });
        if progressed {
            let summary = active_driver_compiles_summary();
            let longest = longest_active_driver_compile_ms();
            // Both diagnostics use try_lock and can report contention.
            if summary != "(locked)" && longest != 0 {
                break (summary, longest);
            }
        }
        assert!(burn_start.elapsed() < Duration::from_secs(5), "driver CPU sample timed out (progressed={progressed})");
    };
    assert!(summary.contains("rec=062468c09af883b9"), "summary missing record: {summary}");
    assert!(summary.contains("945064B"), "summary missing DXIL size: {summary}");
    let after = sample_active_driver_cpu_progress();
    assert!(after > before, "burning CPU inside ActiveDriverCompileGuard must advance progress token");
    assert!(longest >= 40);
    drop(guard);
}

#[test]
fn blocked_compile_preempts_wanted_and_gets_emergency_slot_when_wanted_most_at_least_two() {
    // 1. Strict priority on single-slot lane (`most=1, wanted_most=1`, e.g. GIANT_COMPILES):
    // blocked does NOT exceed 1 concurrent giant compile, but strictly beats merely wanted waiters.
    static G: Slots = Slots::new(1, 1);
    static ORDER: Mutex<Vec<&str>> = Mutex::new(Vec::new());
    let held_g = big_compile_turn_with_priority(&G, || false, || false, || true, || false, || false);
    let wanted_g = std::thread::spawn(|| {
        let g = big_compile_turn_with_priority(&G, || false, || false, || true, || false, || false);
        ORDER.lock().unwrap().push("wanted");
        drop(g);
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while G.wanted_waiting.load(Ordering::Acquire) < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    let blocked_g = std::thread::spawn(|| {
        let g = big_compile_turn_with_priority(&G, || false, || true, || true, || false, || false);
        ORDER.lock().unwrap().push("blocked");
        std::thread::sleep(Duration::from_millis(20));
        drop(g);
    });
    while G.blocked_waiting.load(Ordering::Acquire) < 1 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(*G.n.lock().unwrap(), 1, "giant lane (wanted_most=1) must stay strictly 1 even for blocked");
    drop(held_g);
    blocked_g.join().unwrap();
    wanted_g.join().unwrap();
    assert_eq!(*ORDER.lock().unwrap(), ["blocked", "wanted"]);
    assert_eq!((*G.n.lock().unwrap(), G.blocked_waiting.load(Ordering::Acquire)), (0, 0));

    // 2. Multi-slot lane (`most=1, wanted_most=2`): when 2 non-blocked wanted builds occupy both
    // slots, a blocked build gets +1 emergency slot immediately without waiting.
    static S: Slots = Slots::new(1, 2);
    let w1 = big_compile_turn_with_priority(&S, || false, || false, || true, || false, || false);
    let w2 = big_compile_turn_with_priority(&S, || false, || false, || true, || false, || false);
    assert_eq!(*S.n.lock().unwrap(), 2);
    let (tx, rx) = std::sync::mpsc::channel();
    let b1_t = std::thread::spawn(move || {
        let g = big_compile_turn_with_priority(&S, || false, || true, || true, || false, || false);
        let n = *S.n.lock().unwrap();
        let _ = tx.send(n);
        drop(g);
    });
    let acquired = rx.recv_timeout(Duration::from_millis(300));
    drop(w2);
    drop(w1);
    b1_t.join().unwrap();
    assert_eq!(acquired.ok(), Some(3), "blocked build must claim +1 emergency slot immediately");
    assert_eq!(*S.n.lock().unwrap(), 0);
}

#[test]
fn cached_pso_concurrency_parsing_and_decoupled_lane() {
    assert_eq!(cached_pso_concurrency(None), (2, 3));
    assert_eq!(cached_pso_concurrency(Some("")), (2, 3));
    assert_eq!(cached_pso_concurrency(Some("0")), (0, 0));
    assert_eq!(cached_pso_concurrency(Some("1")), (1, 2));
    assert_eq!(cached_pso_concurrency(Some("4")), (4, 5));
    assert_eq!(cached_pso_concurrency(Some("999")), (64, 64));
    assert!(!std::ptr::eq(&*CACHED_BLOB_COMPILES, &BIG_COMPILES));
    assert!(!std::ptr::eq(&*CACHED_BLOB_COMPILES, &*MEDIUM_COMPILES));
}

#[test]
fn active_fresh_driver_compile_count_excludes_only_stale_small_entries() {
    let huge = huge_pso_bytes();
    let max_age = Duration::from_secs(15);
    // Pure predicate checks (deterministic across parallel tests):
    assert!(is_fresh_driver_compile(64 << 10, Duration::from_secs(1), max_age, huge, false));
    assert!(!is_fresh_driver_compile(64 << 10, Duration::from_secs(30), max_age, huge, false));
    assert!(is_fresh_driver_compile(huge, Duration::from_secs(30), max_age, huge, false));
    assert!(is_fresh_driver_compile(huge * 4, Duration::from_secs(600), max_age, huge, false));
    // Cached-blob loads are ALWAYS excluded from cold bulk-compile freshness counts regardless of size/age.
    assert!(!is_fresh_driver_compile(64 << 10, Duration::from_millis(10), max_age, huge, true));
    assert!(!is_fresh_driver_compile(huge * 4, Duration::from_millis(10), max_age, huge, true));

    // Live table check with retry if a sibling test briefly holds ACTIVE_DRIVER_COMPILES.
    let read_fresh = |age: Duration| -> usize {
        for _ in 0..200 {
            if let Some(n) = active_fresh_driver_compile_count(age, huge) {
                return n;
            }
            std::thread::yield_now();
        }
        panic!("ACTIVE_DRIVER_COMPILES stayed contended");
    };
    let now = Instant::now();
    let stale_started = now.checked_sub(Duration::from_secs(30)).unwrap_or(now);
    let g_fresh_small = ActiveDriverCompileGuard::enter(now, Some(0x1111), 128 << 10, false);
    let g_stale_small = ActiveDriverCompileGuard::enter(stale_started, Some(0x2222), 64 << 10, false);
    let g_stale_big = ActiveDriverCompileGuard::enter(stale_started, Some(0x3333), huge, false);
    let fresh_before_blob = read_fresh(max_age);
    let g_cached_huge = ActiveDriverCompileGuard::enter(now, Some(0x4444), huge * 2, true);
    let fresh = read_fresh(max_age);
    let total_all = read_fresh(Duration::from_secs(3600));
    assert_eq!(fresh, fresh_before_blob, "cached-blob entry must not increment active_fresh_driver_compile_count");
    assert!(
        active_driver_compiles_summary().contains("rec=0000000000004444"),
        "cached-blob entry must remain visible to watchdog CPU/summary tracking"
    );
    assert!(fresh >= 2, "fresh small and stale huge entries must both count (fresh={fresh})");
    assert!(total_all >= fresh + 1, "stale small 30s entry must be excluded by 15s window (fresh={fresh}, all={total_all})");
    drop(g_cached_huge);
    drop(g_stale_big);
    drop(g_stale_small);
    drop(g_fresh_small);
}

#[test]
fn cached_blob_gate_never_spawns_helpers_and_disables_blocked_overflow_when_throttled() {
    use std::sync::atomic::AtomicUsize;

    struct ResetThrottle(Option<bool>);
    impl Drop for ResetThrottle {
        fn drop(&mut self) {
            TEST_CACHED_BLOB_THROTTLED.with(|c| c.set(self.0));
        }
    }

    // 1. Under throttled `SlotsMode::CachedBlob`, caps tighten to `(1, 2)` and a 3rd `blocked`
    // waiter does NOT overflow to 3, and parking at the gate never calls `parked_for_big_compile()`.
    static S: Slots = Slots::new_cached_blob();
    let _reset = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(true))));
    let w1 = big_compile_turn_with_priority(&S, || true, || false, || true, || false, || false);
    let w2 = big_compile_turn_with_priority(&S, || true, || false, || true, || false, || false);
    assert_eq!(*S.n.lock().unwrap(), 2);

    let polls = Arc::new(AtomicUsize::new(0));
    let pool_intact = Arc::new(AtomicBool::new(true));
    let polls_t = polls.clone();
    let pool_intact_t = pool_intact.clone();
    let blocked_t = std::thread::spawn(move || {
        let _reset_t = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(true))));
        crate::hle::d3d12x::pso_async::with_normal_pool_tag_for_test(|| {
            let _g = big_compile_turn_with_priority(
                &S,
                || true,
                || {
                    polls_t.fetch_add(1, Ordering::AcqRel);
                    if !crate::hle::d3d12x::pso_async::has_pool_tag_for_test() {
                        pool_intact_t.store(false, Ordering::Release);
                    }
                    true
                },
                || true,
                || false,
                || false,
            );
        });
    });

    // Wait until the blocked contender has polled at least twice (past its first `wait_timeout`).
    let deadline = Instant::now() + Duration::from_secs(5);
    while polls.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(polls.load(Ordering::Acquire) >= 2, "blocked contender did not park at CachedBlob gate");
    assert!(!blocked_t.is_finished(), "throttled CachedBlob gate must cap blocked waiters at 2 (no +1 overflow)");
    assert_eq!(*S.n.lock().unwrap(), 2);
    assert!(
        pool_intact.load(Ordering::Acquire),
        "parking on SlotsMode::CachedBlob must never call parked_for_big_compile()"
    );
    drop(w2);
    drop(w1);
    blocked_t.join().unwrap();
    assert_eq!(*S.n.lock().unwrap(), 0);

    // 2. Fixed cached-blob lane (`UCL_CACHED_PSO_CONCURRENCY=N`) also never calls `parked_for_big_compile()`.
    static SF: Slots = Slots::new_cached_blob_fixed(1, 1);
    let held_f = big_compile_turn_with_priority(&SF, || true, || false, || true, || false, || false);
    let polls_f = Arc::new(AtomicUsize::new(0));
    let intact_f = Arc::new(AtomicBool::new(true));
    let polls_ft = polls_f.clone();
    let intact_ft = intact_f.clone();
    let waiter_f = std::thread::spawn(move || {
        crate::hle::d3d12x::pso_async::with_normal_pool_tag_for_test(|| {
            let _g = big_compile_turn_with_priority(
                &SF,
                || true,
                || false,
                || {
                    polls_ft.fetch_add(1, Ordering::AcqRel);
                    if !crate::hle::d3d12x::pso_async::has_pool_tag_for_test() {
                        intact_ft.store(false, Ordering::Release);
                    }
                    true
                },
                || false,
                || false,
            );
        });
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while polls_f.load(Ordering::Acquire) < 2 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(polls_f.load(Ordering::Acquire) >= 2);
    assert!(
        intact_f.load(Ordering::Acquire),
        "parking on SlotsMode::CachedBlobFixed must never call parked_for_big_compile()"
    );
    drop(held_f);
    waiter_f.join().unwrap();
    assert_eq!(*SF.n.lock().unwrap(), 0);
}

#[test]
fn cached_blob_gate_waiter_does_not_increment_cold_driver_waiting_count() {
    if !cached_pso_gate_enabled() {
        return;
    }
    struct ResetThrottle(Option<bool>);
    impl Drop for ResetThrottle {
        fn drop(&mut self) {
            TEST_CACHED_BLOB_THROTTLED.with(|c| c.set(self.0));
        }
    }

    // Hold enough unwanted slots on `CACHED_BLOB_COMPILES` that an unwanted cached-blob load on an
    // `ucl-pso-*` worker (throttled to `(1, 2)` when adaptive) parks at `CACHED_BLOB_COMPILES`
    // without bumping `DRIVER_BUILDS.waiting()` (which tracks cold compiles only).
    let hold_n = if CACHED_BLOB_COMPILES.mode == SlotsMode::CachedBlob {
        1
    } else {
        CACHED_BLOB_COMPILES.most
    };
    let held: Vec<_> = (0..hold_n)
        .map(|_| {
            big_compile_turn_with_priority(
                &CACHED_BLOB_COMPILES,
                || true,
                || false,
                || false,
                || false,
                || false,
            )
        })
        .collect();
    let waiting_before = DRIVER_BUILDS.counts().1;
    let entered = Arc::new(AtomicBool::new(false));
    let entered_t = entered.clone();
    let worker = std::thread::Builder::new()
        .name("ucl-pso-cached-wait-test".into())
        .spawn(move || {
            let _reset = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(true))));
            driver_compile_identified("compute", 64 << 10, false, Some(0x9999), true, move || {
                entered_t.store(true, Ordering::Release);
                7usize
            })
            .0
        })
        .unwrap();
    std::thread::sleep(Duration::from_millis(90));
    assert!(!entered.load(Ordering::Acquire), "worker should be parked at throttled CACHED_BLOB_COMPILES");
    assert_eq!(
        DRIVER_BUILDS.counts().1,
        waiting_before,
        "cached-blob gate waiter must not increment cold DRIVER_BUILDS.waiting()"
    );
    drop(held);
    assert_eq!(worker.join().unwrap(), 7);
}

#[test]
fn adaptive_cached_blob_caps_speculative_ahead_to_one_unthrottled_and_zero_throttled() {
    struct ResetThrottle(Option<bool>);
    impl Drop for ResetThrottle {
        fn drop(&mut self) {
            TEST_CACHED_BLOB_THROTTLED.with(|c| c.set(self.0));
        }
    }
    static ADAPTIVE: Slots = Slots::new_cached_blob();

    // Unthrottled: first speculative `ahead` enters, second speculative `ahead` MUST wait even
    // when total slots > 1 (`ahead_cap == 1`), while a foreground `wanted` enters immediately.
    let _reset = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(false))));
    let ahead1 = big_compile_turn_with_priority(
        &ADAPTIVE, || true, || false, || false, || true, || false,
    );
    assert_eq!(ahead1.admission().class, GateClass::Ahead);
    assert_eq!(ahead1.admission().ahead_active, 1);

    let (a2_tx, a2_rx) = std::sync::mpsc::channel();
    let a2 = std::thread::spawn(move || {
        let _r = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(false))));
        let g = big_compile_turn_with_priority(
            &ADAPTIVE, || true, || false, || false, || true, || false,
        );
        let _ = a2_tx.send(g.admission().ahead_active);
    });
    assert!(
        a2_rx.recv_timeout(Duration::from_millis(120)).is_err(),
        "second speculative ahead build must not enter adaptive cached-blob gate concurrently"
    );

    // Even if throttling engages now `(1, 2)`, foreground `wanted` still gets slot 2 immediately.
    TEST_CACHED_BLOB_THROTTLED.with(|c| c.set(Some(true)));
    let wanted = big_compile_turn_with_priority(
        &ADAPTIVE, || true, || false, || true, || false, || false,
    );
    assert_eq!(wanted.admission().class, GateClass::Wanted);
    assert_eq!(wanted.admission().occupied, 2);
    drop(wanted);

    // Releasing ahead1 unblocks a2 (which runs on unthrottled thread-local override).
    drop(ahead1);
    assert_eq!(a2_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 1);
    a2.join().unwrap();
    assert_eq!(*ADAPTIVE.n.lock().unwrap(), 0);
    assert_eq!(ADAPTIVE.ahead_active.load(Ordering::Acquire), 0);

    // While throttled (`ahead_cap == 0`), even an empty adaptive cached-blob gate rejects new
    // speculative `ahead` builds until promoted or unthrottled.
    let promoted = Arc::new(AtomicBool::new(false));
    let promoted_t = promoted.clone();
    let (p_tx, p_rx) = std::sync::mpsc::channel();
    let throttled_ahead = std::thread::spawn(move || {
        let _r = ResetThrottle(TEST_CACHED_BLOB_THROTTLED.with(|c| c.replace(Some(true))));
        let g = big_compile_turn_with_priority(
            &ADAPTIVE,
            || true,
            || false,
            || promoted_t.load(Ordering::Acquire),
            // `wanted` takes precedence over `ahead` inside `big_compile_turn_with_priority`;
            // keeping `ahead = || true` avoids a TOCTOU window where `promoted` flips between
            // the two predicate evaluations and classifies the waiter as `Normal`.
            || true,
            || false,
        );
        let _ = p_tx.send(g.admission().class);
    });
    assert!(
        p_rx.recv_timeout(Duration::from_millis(120)).is_err(),
        "throttled adaptive cached-blob gate must hold speculative ahead builds at ahead_cap=0"
    );
    promoted.store(true, Ordering::Release);
    ADAPTIVE.cv.notify_all();
    assert_eq!(p_rx.recv_timeout(Duration::from_secs(2)).unwrap(), GateClass::Wanted);
    throttled_ahead.join().unwrap();
    assert_eq!(*ADAPTIVE.n.lock().unwrap(), 0);
}

#[test]
fn pc_cold_only_handles_ungated_compute_on_a_running_pc_title() {
    for name in ["compute", "compute retry"] {
        assert!(pc_cold_candidate(name, true, true, false, false));
        assert!(!pc_cold_candidate(name, false, true, false, false));
        assert!(!pc_cold_candidate(name, true, false, false, false));
        assert!(!pc_cold_candidate(name, true, true, true, false));
        assert!(!pc_cold_candidate(name, true, true, false, true));
    }
    for name in ["direct mesh", "graphics", "compute pass", "compute pass retry"] {
        assert!(!pc_cold_candidate(name, true, true, false, false));
    }
    assert!(pc_cold_runtime(true, false, true, false));
    assert!(!pc_cold_runtime(false, false, true, false));
    assert!(!pc_cold_runtime(true, true, true, false));
    assert!(!pc_cold_runtime(true, false, false, false));
    assert!(!pc_cold_runtime(true, false, true, true));
}

#[test]
fn pc_cold_pressure_recovers_in_steps_and_missing_samples_fail_open() {
    let mut limit = usize::MAX;
    let trace = [900, 767, 512, 499, 332, 239, 640, 768, 854, 1023, 1049];
    let actual = trace.map(|free| {
        limit = pc_cold_limit(limit, Some(free << 20));
        limit
    });
    assert_eq!(actual, [usize::MAX, 2, 2, 1, 1, 1, 1, 2, 2, 2, usize::MAX]);
    assert_eq!(pc_cold_limit(1, None), usize::MAX);
}

#[test]
fn pc_cold_rechecks_after_waking_and_does_not_stack_slots() {
    static LANE: Slots = Slots::pc_cold();
    static FREE: AtomicU64 = AtomicU64::new(2048);
    fn sample() -> Option<(u64, u64, u64)> {
        assert!(LANE.n.try_lock().is_ok(), "sample outside the admission lock");
        Some((16 << 30, FREE.load(Ordering::Acquire) << 20, 20 << 30))
    }
    fn enter(blocked: bool, bail: impl Fn() -> bool) -> Option<SlotGuard> {
        try_compile_turn_inner(&LANE, || true, || blocked, || false, || false, || false, bail, Some(sample))
    }
    let first = enter(false, || false).unwrap();
    FREE.store(240, Ordering::Release);
    let urgent = enter(true, || false).unwrap();
    let grant = urgent.admission();
    assert_eq!((grant.most, grant.cap, grant.occupied, grant.reason), (1, 2, 2, "cold-low"));
    let mut_bail = std::cell::Cell::new(false);
    assert!(enter(true, || mut_bail.replace(true)).is_none());
    assert_eq!(LANE.blocked_waiting.load(Ordering::Relaxed), 0);
    assert_eq!(LANE.urgent.load(Ordering::Relaxed), 0);
    assert_eq!(LANE.wanted_waiting.load(Ordering::Relaxed), 0);
    assert_eq!(LANE.mesh_active.load(Ordering::Relaxed), 0);
    drop(urgent);
    let next = enter(false, || {
        FREE.store(1100, Ordering::Release);
        false
    }).unwrap();
    assert_eq!(next.admission().occupied, 2);
    assert_eq!(next.admission().most, usize::MAX);
    drop((next, first));
    assert_eq!(*LANE.n.lock().unwrap(), 0);
}

#[test]
fn pc_cold_releases_on_unwind_and_preserves_ahead_accounting() {
    static LANE: Slots = Slots::pc_cold();
    let entered = AtomicBool::new(false);
    let panic = std::panic::catch_unwind(|| {
        let _grant = try_compile_turn_inner(
            &LANE, || true, || false, || false, || true, || false, || false,
            Some(|| Some((16 << 30, 480 << 20, 9 << 30))),
        ).unwrap();
        entered.store(LANE.ahead_active.load(Ordering::Acquire) == 1, Ordering::Release);
        panic!("leaving the driver call");
    });
    assert!(panic.is_err());
    assert!(entered.load(Ordering::Acquire));
    assert_eq!(*LANE.n.lock().unwrap(), 0);
    assert_eq!(LANE.ahead_active.load(Ordering::Acquire), 0);
}

#[test]
fn pc_cold_promoted_prefetch_can_enter_while_the_first_compile_runs() {
    static LANE: Slots = Slots::pc_cold();
    static BLOCKED: AtomicBool = AtomicBool::new(false);
    fn low() -> Option<(u64, u64, u64)> { Some((16 << 30, 238 << 20, 12 << 30)) }
    let first = try_compile_turn_inner(
        &LANE, || true, || false, || false, || false, || false, || false, Some(low),
    ).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let sent = AtomicBool::new(false);
        let guard = try_compile_turn_inner(
            &LANE, || true, || BLOCKED.load(Ordering::Acquire), || false,
            || {
                if !sent.swap(true, Ordering::Relaxed) { tx.send(()).unwrap(); }
                true
            }, || false, || false, Some(low),
        ).unwrap();
        guard.admission()
    });
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    {
        let n = LANE.n.lock().unwrap();
        assert_eq!(*n, 1);
        BLOCKED.store(true, Ordering::Release);
        LANE.cv.notify_all();
    }
    let grant = worker.join().unwrap();
    assert!(grant.blocked && !grant.ahead);
    assert_eq!(grant.occupied, 2);
    drop(first);
    assert_eq!(*LANE.n.lock().unwrap(), 0);
}

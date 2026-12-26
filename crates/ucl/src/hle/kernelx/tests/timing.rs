use super::*;

fn real_sleep(ms: u32) {
    std::thread::sleep(std::time::Duration::from_millis(ms as u64));
}

/// A title's Sleep does not count the time the title is held (a bind waiting for a pipeline
/// still being built): it returns once that is over and its own time has gone by after it.
#[test]
fn a_sleep_does_not_count_the_time_the_title_is_held() {
    use std::sync::atomic::AtomicBool;
    let held = AtomicBool::new(true);
    let start = std::time::Instant::now();
    std::thread::scope(|s| {
        s.spawn(|| {
            real_sleep(300);
            held.store(false, Ordering::Release);
        });
        title_sleep(60, 60, real_sleep, || held.load(Ordering::Acquire));
    });
    let took = start.elapsed();
    assert!(took >= std::time::Duration::from_millis(355), "back after {took:?}: the 300 ms held were counted");
}

/// Time held from the middle of a sleep on is not counted either (but for the step under way).
#[test]
fn a_sleep_stops_counting_when_the_title_gets_held() {
    use std::time::{Duration, Instant};
    const HELD_FROM: Duration = Duration::from_millis(50);
    const HELD_FOR: Duration = Duration::from_millis(300);
    let start = Instant::now();
    let step_from = std::cell::Cell::new(Duration::ZERO);
    // how much of the held time went by before the sleep looked: in the step under way, which
    // a busy PC makes long
    let in_step = std::cell::Cell::new(None);
    let held = || {
        let at = start.elapsed();
        if at >= HELD_FROM && in_step.get().is_none() {
            in_step.set(Some(at - HELD_FROM));
        }
        at >= HELD_FROM && at < HELD_FROM + HELD_FOR
    };
    let sleep = |ms: u32| {
        assert!(ms <= SLEEP_STEP_MS, "a step of {ms} ms");
        step_from.set(start.elapsed());
        real_sleep(ms);
    };
    title_sleep(200, SLEEP_HOLD_MIN_MS, sleep, held);
    let took = start.elapsed();
    // (None: it did not look again, right only when that step, begun before the hold, took all that was left)
    let in_step = in_step.get().unwrap_or(if step_from.get() < HELD_FROM { HELD_FOR } else { Duration::ZERO }).min(HELD_FOR);
    // 200 ms of its own, less what the step counted while held, and the 300 ms held
    assert!(took >= Duration::from_millis(200) + HELD_FOR - in_step, "back after {took:?}, {in_step:?} of it held in a step");
}

/// With the title not held a sleep takes its time, in steps; a yield and an endless sleep
/// are passed on as they are.
#[test]
fn a_sleep_of_a_title_not_held_takes_its_time() {
    let calls = std::cell::RefCell::new(Vec::new());
    let sleep = |ms: u32| {
        calls.borrow_mut().push(ms);
        if ms != 0 && ms != thr::INFINITE {
            real_sleep(ms);
        }
    };
    title_sleep(0, 1, sleep, || false);
    title_sleep(thr::INFINITE, 1, sleep, || false);
    assert_eq!(*calls.borrow(), [0, thr::INFINITE]);
    calls.borrow_mut().clear();
    let t = std::time::Instant::now();
    title_sleep(50, 1, sleep, || false);
    let took = t.elapsed();
    assert!(took >= std::time::Duration::from_millis(50) && took < std::time::Duration::from_millis(400), "took {took:?}");
    assert!(calls.borrow().iter().all(|&ms| (1..=SLEEP_STEP_MS).contains(&ms)), "{:?}", calls.borrow());
    // a sleep shorter than a step is one sleep, as before
    calls.borrow_mut().clear();
    title_sleep(1, 1, sleep, || false);
    assert_eq!(*calls.borrow(), [1]);
}

/// A sleep shorter than the shortest one held is a poll: it is passed on as it is, also
/// while the title is held. `UCL_SLEEP_HOLD` sets that length, `0` takes no sleep.
#[test]
fn a_short_sleep_is_passed_on_while_the_title_is_held() {
    let calls = std::cell::RefCell::new(Vec::new());
    let sleep = |ms: u32| calls.borrow_mut().push(ms);
    title_sleep(SLEEP_HOLD_MIN_MS - 1, SLEEP_HOLD_MIN_MS, sleep, || true);
    assert_eq!(*calls.borrow(), [SLEEP_HOLD_MIN_MS - 1]);
    assert_eq!(sleep_hold_min(None), Some(SLEEP_HOLD_MIN_MS));
    assert_eq!(sleep_hold_min(Some("0")), None);
    assert_eq!(sleep_hold_min(Some(" 250 ")), Some(250));
    assert_eq!(sleep_hold_min(Some("on")), Some(SLEEP_HOLD_MIN_MS));
}

#[test]
fn fine_timer_makes_short_sleeps_short() {
    // Windows' Sleep (std::thread::sleep has its own high-resolution timer)
    fine_timer();
    let t = std::time::Instant::now();
    for _ in 0..20 {
        unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
    }
    let per = t.elapsed() / 20;
    assert!(per < std::time::Duration::from_millis(5), "Sleep(1) took {per:?}: the 15.6 ms tick");
}

#[test]
fn affinity_masks_outside_the_process_are_fitted() {
    // a mask from the PC's processors is the title's choice
    assert_eq!(fit_affinity_mask(0x3F, 0xFF), 0x3F);
    assert_eq!(fit_affinity_mask(0, 0xF), 0);
    // the console's 7 cores on a 4-processor PC: the ones there are
    assert_eq!(fit_affinity_mask(0x7F, 0xF), 0xF);
    // only processors the PC lacks: dealt onto the PC's by index
    assert_eq!(fit_affinity_mask(1 << 6, 0xF), 1 << 2);
    assert_eq!(fit_affinity_mask(0x3000, 0xF), 0x3);
    assert_eq!(fit_affinity_mask(1 << 20, 0b1010_1010), 0b10);
}

#[test]
fn busy_console_cores_get_the_fast_processors() {
    let classes = |s: &str| s.bytes().map(|b| (b != b'-').then(|| b - b'0')).collect::<Vec<_>>();
    let busy = [5, 4, 0, 2];
    // four fast, four slow: the drawing thread's core and the guest's trade with waiting ones
    let order = core_order::order_for(&classes("11110000")).unwrap();
    assert_eq!(order, [0, 5, 2, 4, 3, 1, 6, 7]);
    // fast processors last, or in between
    assert!(core_order::order_for(&classes("00001111")).is_some_and(|o| busy.iter().all(|&n| o[n] >= 4)));
    assert!(core_order::order_for(&classes("1100001100")).is_some_and(|o| {
        busy.iter().all(|&n| [0, 1, 6, 7].contains(&o[n]))
    }));
    // fewer fast ones than busy cores: the drawing thread comes first
    assert!(core_order::order_for(&classes("00000010")).is_some_and(|o| o[5] == 6));
    // nothing to win: all alike, or the first seven fast
    assert_eq!(core_order::order_for(&classes("00000000")), None);
    assert_eq!(core_order::order_for(&classes("1111111100000000")), None);
    // a console core without a processor: the mask was fitted, so its cores are shared
    assert_eq!(core_order::order_for(&classes("1100")), None);
    assert_eq!(core_order::order_for(&classes("1-110000")), None);
    assert_eq!(core_order::order_for(&[]), None);

    // no two cores become one, and the way back gives the title its own mask
    for mask in 0..0x200usize {
        let moved = core_order::reorder(mask, &order, false);
        assert_eq!(moved.count_ones(), mask.count_ones());
        assert_eq!(core_order::reorder(moved, &order, true), mask);
    }
    assert_eq!(core_order::reorder(0x5F, &order, false), 0x7D);
}

/// Windows refuses a mask none of whose processors the process has (ERROR_INVALID_PARAMETER);
/// the title's call gets the processors there are. (Only UCL's answer is checked: Wine's own
/// may differ.)
#[test]
fn set_thread_affinity_mask_takes_console_masks() {
    let allowed = process_affinity();
    if allowed == 0 || allowed == usize::MAX {
        println!("SKIPPED set_thread_affinity_mask_takes_console_masks: every processor bit is taken");
        return;
    }
    let missing = !allowed & allowed.wrapping_add(1);
    let first = allowed & allowed.wrapping_neg();
    std::thread::spawn(move || unsafe {
        let me = thr::GetCurrentThread();
        assert_ne!(SetThreadAffinityMask(me, missing), 0, "{missing:#x} in a {allowed:#x} process");
        assert_eq!(thr::SetThreadAffinityMask(me, allowed), fit_affinity_mask(missing, allowed));
        let mut a: GROUP_AFFINITY = std::mem::zeroed();
        a.Mask = missing | first;
        assert_eq!(SetThreadGroupAffinity(me, &a, std::ptr::null_mut()), 1);
    })
    .join()
    .unwrap();
}

/// Tracing keeps the last error of the call it traces: a lookup of an unset environment
/// variable (what trace_mem's first call does) sets 203, which reached the title instead of
/// the call's own error (xmem_and_physical_page_overflows_fail_cleanly, when it ran first).
#[test]
fn tracing_keeps_the_last_error() {
    unsafe {
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        keep_last_error(|| assert!(std::env::var_os("UCL_TEST_UNSET_8C1F").is_none()));
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);
        fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
        trace_mem("test", 0, 0x1_0000, 0, 0, 0);
        assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);
    }
}

#[test]
fn set_thread_priority_clamps_time_critical_when_enabled() {
    std::thread::spawn(|| unsafe {
        let me = thr::GetCurrentThread();

        // Enabled: TIME_CRITICAL (15) clamps to ABOVE_NORMAL (1); other levels are unchanged.
        {
            let _g = crate::hle::thread_priority::TestClampPriorityGuard::enter(true);
            assert_ne!(SetThreadPriority(me, thr::THREAD_PRIORITY_TIME_CRITICAL), 0);
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_ABOVE_NORMAL);

            assert_ne!(SetThreadPriority(me, thr::THREAD_PRIORITY_HIGHEST), 0);
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_HIGHEST);

            assert_ne!(SetThreadPriority(me, thr::THREAD_PRIORITY_BELOW_NORMAL), 0);
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_BELOW_NORMAL);

            assert_ne!(SetThreadPriority(me, thr::THREAD_PRIORITY_NORMAL), 0);
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_NORMAL);
        }

        // Disabled (default): transparent passthrough and LastError is preserved on success.
        {
            let _g = crate::hle::thread_priority::TestClampPriorityGuard::enter(false);
            fnd::SetLastError(fnd::ERROR_NOT_ENOUGH_MEMORY);
            assert_ne!(SetThreadPriority(me, thr::THREAD_PRIORITY_ABOVE_NORMAL), 0);
            assert_eq!(fnd::GetLastError(), fnd::ERROR_NOT_ENOUGH_MEMORY);
            assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_ABOVE_NORMAL);

            if SetThreadPriority(me, thr::THREAD_PRIORITY_TIME_CRITICAL) != 0 {
                assert_eq!(thr::GetThreadPriority(me), thr::THREAD_PRIORITY_TIME_CRITICAL);
            }
            let _ = SetThreadPriority(me, thr::THREAD_PRIORITY_NORMAL);
        }
    })
    .join()
    .unwrap();
}

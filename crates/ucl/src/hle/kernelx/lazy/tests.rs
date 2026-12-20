#![cfg(feature = "t-core-host")]
use super::*;
use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE, MEM_RESERVE};

unsafe fn committed(p: usize) -> bool {
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0 && m.State == MEM_COMMIT
}

/// A lazy page reads as zeros on first touch, keeps what is written; `ensure` commits it
/// without a fault.
#[test]
fn a_lazy_page_is_committed_on_first_use() {
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        mark(r);
        mark(r + PAGE);
        assert_eq!(std::ptr::read_volatile((r + 8) as *const u32), 0);
        std::ptr::write_volatile((r + 8) as *mut u32, 7);
        assert_eq!(std::ptr::read_volatile((r + 8) as *const u32), 7);
        assert!(!unmark(r), "used: no longer lazy");
        ensure(r + PAGE + 4, 4);
        assert!(!is_marked(r + PAGE));
        assert!(crate::gpu::shader::readable(r + PAGE, 4));
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Physical and sparse lazy pages are uncommitted until used, at any address inside them.
#[test]
fn a_lazy_page_of_either_kind_is_uncommitted_until_used() {
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        mark(r);
        mark_sparse(r + PAGE, PAGE);
        assert!(uncommitted(r) && uncommitted(r + PAGE - 1) && uncommitted(r + PAGE + 0x1234));
        assert!(!uncommitted(r + 2 * PAGE), "reserved but never marked");
        std::ptr::write_volatile((r + 8) as *mut u32, 7);
        ensure(r + PAGE, 4);
        assert!(!uncommitted(r) && !uncommitted(r + PAGE));
        assert!(committed(r) && committed(r + PAGE));
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn threads_first_touching_one_lazy_page_together_all_go_on() {
    const THREADS: usize = 8;
    const PAGES: usize = 256;
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        for i in 0..PAGES {
            mark(r + i * PAGE);
        }
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
        let handles: Vec<_> = (0..THREADS)
            .map(|t| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    for i in 0..PAGES {
                        barrier.wait();
                        std::ptr::write_volatile((r + i * PAGE + t * 64) as *mut u64, (i * THREADS + t) as u64);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        for i in 0..PAGES {
            for t in 0..THREADS {
                assert_eq!(std::ptr::read_volatile((r + i * PAGE + t * 64) as *const u64), (i * THREADS + t) as u64);
            }
        }
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn ensure_coalesces_contiguous_lazy_pages_and_handles_split_reservations() {
    assert_eq!(
        coalesce_page_runs(&[PAGE, 2 * PAGE, 3 * PAGE, 6 * PAGE, 7 * PAGE]),
        vec![(PAGE, 3 * PAGE), (6 * PAGE, 2 * PAGE)]
    );
    assert!(coalesce_page_runs(&[]).is_empty());
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        for i in 0..4 {
            mark(r + i * PAGE);
        }
        ensure(r + 0x100, 4 * PAGE - 0x200);
        for i in 0..4 {
            assert!(!is_marked(r + i * PAGE));
            std::ptr::write_volatile((r + i * PAGE) as *mut u32, (i + 1) as u32);
            assert_eq!(std::ptr::read_volatile((r + i * PAGE) as *const u32), (i + 1) as u32);
        }
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Sparse pages are a set of their own: the physical-page queries do not see them, first use
/// and `ensure` commit them, and only pages wholly inside an unmarked range go.
#[test]
fn sparse_pages_are_kept_apart_from_physical_ones() {
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        mark_sparse(r, 4 * PAGE);
        assert!(!is_marked(r), "not a physical page");
        assert!(sparse_is_marked(r + 5) && sparse_all(r, 4 * PAGE) && sparse_any(r + PAGE, 1));
        let (first_use, ensured) = sparse_committed();
        // first use: page 0 committed, zeros, keeps the write
        assert_eq!(std::ptr::read_volatile((r + 16) as *const u64), 0);
        std::ptr::write_volatile((r + 16) as *mut u64, 9);
        assert!(!sparse_is_marked(r) && committed(r) && !sparse_all(r, 2 * PAGE) && sparse_any(r, 2 * PAGE));
        // `ensure` across the page boundary commits page 1 too
        ensure(r + PAGE - 8, 16);
        assert!(!sparse_is_marked(r + PAGE) && committed(r + PAGE));
        assert!(sparse_committed().0 > first_use && sparse_committed().1 > ensured);
        // a range covering page 2 only in part leaves it marked; page 3 wholly inside goes
        unmark_sparse(r + 2 * PAGE + 0x1000, 2 * PAGE - 0x1000);
        assert!(sparse_is_marked(r + 2 * PAGE) && !sparse_is_marked(r + 3 * PAGE));
        assert!(!committed(r + 3 * PAGE), "unmarking commits nothing");
        unmark_sparse(r, 4 * PAGE);
        assert!(!sparse_any(r, 4 * PAGE));
        assert_eq!(std::ptr::read_volatile((r + 16) as *const u64), 9);
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn sparse_phys_keeps_away_isolation_while_visible_to_sparse_gates() {
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        mark_sparse(r, PAGE);
        mark_sparse_phys(r + PAGE);
        mark_sparse_phys(r + 2 * PAGE);

        // `sparse_phys` is visible to BOTH `AWAY` (`is_marked`/`phys_any`) and sparse gates.
        assert!(!is_marked(r));
        assert!(is_marked(r + PAGE) && is_marked(r + 2 * PAGE));
        assert!(phys_any(r + PAGE, PAGE) && !phys_any(r, PAGE));
        assert!(sparse_all(r, 3 * PAGE));
        assert_eq!(sparse_run_end(r, r + 3 * PAGE), r + 3 * PAGE);

        // Backing decommit (`unmark_sparse_if_all` / `unmark_sparse`) NEVER strips `sparse_phys`!
        assert!(!unmark_sparse_if_all(r, 3 * PAGE));
        unmark_sparse(r, 3 * PAGE);
        assert!(!sparse_is_marked(r));
        assert!(is_marked(r + PAGE) && sparse_is_marked(r + PAGE));
        assert!(is_marked(r + 2 * PAGE) && sparse_is_marked(r + 2 * PAGE));

        // `detach_sparse_phys` transfers ownership from `AWAY` to `sparse`.
        detach_sparse_phys(r + PAGE);
        assert!(!is_marked(r + PAGE) && sparse_is_marked(r + PAGE));
        assert!(unmark_sparse_if_all(r + PAGE, PAGE));
        assert!(!sparse_is_marked(r + PAGE));

        // `ensure_sparse` commits `sparse_phys` and removes it from `AWAY` lazy set too.
        ensure_sparse(r + 2 * PAGE, 8);
        assert!(!is_marked(r + 2 * PAGE) && !sparse_is_marked(r + 2 * PAGE) && committed(r + 2 * PAGE));

        // `unmark_sparse_all` (on MEM_RELEASE) clears both sets.
        mark_sparse_phys(r);
        unmark_sparse_all(r, 3 * PAGE);
        assert!(!is_marked(r) && !sparse_any(r, 3 * PAGE));

        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn try_commit_keeps_mark_and_releases_lazy_on_failure() {
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        mark(r);
        mark_sparse(r + PAGE, PAGE);
        mark_sparse_phys(r + 2 * PAGE);

        for &(page, kind) in &[(r, "phys"), (r + PAGE, "sparse"), (r + 2 * PAGE, "sparse_phys")] {
            FAIL_COMMITS.set(1);
            let err = try_commit(page + 0x123).expect_err("expected injected failure");
            assert_eq!(err, ERROR_NOT_ENOUGH_MEMORY);
            // `LAZY` must already be released on failure and the exact mark preserved.
            {
                let _w = write();
            }
            assert_eq!(mark_kind(page), kind, "{kind}: mark changed after failed try_commit");
            assert!(!committed(page), "{kind}: page committed despite failure");

            assert_eq!(try_commit(page + 0x123), Ok(true));
            assert_eq!(mark_kind(page), "none");
            assert!(committed(page));
            assert_eq!(try_commit(page + 0x123), Ok(false));
        }
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn lazy_commit_releases_lock_during_recovery_and_retries_multiple_drops() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        mpsc, Arc,
    };
    unsafe {
        // Part A: thread A holds `STATE` and asks `sparse_is_marked`; thread B faults on a lazy
        // page whose commit fails until 2 drops, where the reclaim hook needs `STATE`. Both proceed.
        let r1 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r1, 0);
        mark_sparse(r1, PAGE);

        let (state_locked_tx, state_locked_rx) = mpsc::channel();
        let (in_reclaim_tx, in_reclaim_rx) = mpsc::channel();
        let drops = Arc::new(AtomicUsize::new(0));
        let drops_b = Arc::clone(&drops);

        let thread_a = std::thread::spawn(move || {
            let hold = crate::hle::d3d12x::sparse::hold_state_for_test();
            state_locked_tx.send(()).unwrap();
            // Wait until thread B has failed its commit, released `LAZY`, and entered reclaim.
            in_reclaim_rx.recv_timeout(Duration::from_secs(5)).expect("thread B did not reach reclaim");
            // Must NOT deadlock on `LAZY.read()`, and `r1` must still be marked.
            assert!(sparse_is_marked(r1), "mark was cleared before commit succeeded");
            assert!(!committed(r1));
            drop(hold);
        });

        state_locked_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let thread_b = std::thread::spawn(move || {
            let d_fail = Arc::clone(&drops_b);
            let _fail = set_commit_fail_hook(move |start, len| {
                start <= r1 && r1 < start + len && d_fail.load(AOrd::Acquire) < 2
            });
            let d_rec = Arc::clone(&drops_b);
            let mut sent_once = false;
            let _rec = set_reclaim_views_hook(move || {
                if !sent_once {
                    sent_once = true;
                    let _ = in_reclaim_tx.send(());
                }
                // Acquiring `STATE` here would deadlock if thread B still held `LAZY.write()`.
                let _hold = crate::hle::d3d12x::sparse::hold_state_for_test();
                d_rec.fetch_add(1, AOrd::AcqRel);
                true
            });
            std::ptr::write_volatile((r1 + 16) as *mut u32, 0x1122_3344);
        });

        thread_a.join().unwrap();
        thread_b.join().unwrap();
        assert_eq!(drops.load(AOrd::Acquire), 2, "commit loop should retry across multiple drops");
        assert!(!sparse_is_marked(r1) && committed(r1));
        assert_eq!(std::ptr::read_volatile((r1 + 16) as *const u32), 0x1122_3344);
        VirtualFree(r1 as *mut c_void, 0, MEM_RELEASE);

        // Part B: While thread B is in recovery on `r2`, thread C writes to the same page.
        // Because thread B kept the mark and released `LAZY`, thread C commits it without
        // crashing and both writes survive.
        let r2 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r2, 0);
        mark(r2);

        let thread_b2 = std::thread::spawn(move || {
            let fail_once = Arc::new(AtomicBool::new(true));
            let f_cb = Arc::clone(&fail_once);
            let _fail = set_commit_fail_hook(move |start, len| {
                start <= r2 && r2 < start + len && f_cb.swap(false, AOrd::AcqRel)
            });
            let _rec = set_reclaim_views_hook(move || {
                assert!(is_marked(r2), "mark disappeared before commit worked");
                let thread_c = std::thread::spawn(move || {
                    std::ptr::write_volatile((r2 + 64) as *mut u32, 0xCAFE_1234);
                });
                thread_c.join().unwrap();
                assert!(!is_marked(r2) && committed(r2));
                true
            });
            std::ptr::write_volatile((r2 + 128) as *mut u32, 0xBEEF_5678);
        });
        thread_b2.join().unwrap();
        assert_eq!(std::ptr::read_volatile((r2 + 64) as *const u32), 0xCAFE_1234);
        assert_eq!(std::ptr::read_volatile((r2 + 128) as *const u32), 0xBEEF_5678);
        assert!(!is_marked(r2) && committed(r2));
        VirtualFree(r2 as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn ensure_releases_lazy_on_failure_and_keeps_uncommitted_marks_in_page_fallback() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        // Reserve two adjacent separate 64 KiB reservations so `VirtualAlloc(r0, 2 * PAGE, ...)`
        // fails across the boundary and enters the page-by-page fallback.
        let pair = (0..16).find_map(|_| {
            let probe = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            if probe == 0 {
                return None;
            }
            assert_ne!(VirtualFree(probe as *mut c_void, 0, MEM_RELEASE), 0);
            let a = VirtualAlloc(probe as *const c_void, PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            if a != probe {
                if a != 0 {
                    let _ = VirtualFree(a as *mut c_void, 0, MEM_RELEASE);
                }
                return None;
            }
            let b = VirtualAlloc((probe + PAGE) as *const c_void, PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            if b == probe + PAGE {
                return Some((a, b));
            }
            let _ = VirtualFree(a as *mut c_void, 0, MEM_RELEASE);
            if b != 0 {
                let _ = VirtualFree(b as *mut c_void, 0, MEM_RELEASE);
            }
            None
        });
        let Some((r0, r1)) = pair else {
            return crate::gpu::recomp::runner::skip_test("could not reserve adjacent pair");
        };

        mark_sparse(r0, PAGE);
        mark_sparse_phys(r1);
        let before_ensured = sparse_committed().1;

        let drops = Arc::new(AtomicUsize::new(0));
        let d_fail = Arc::clone(&drops);
        let _fail = set_commit_fail_hook(move |start, len| {
            // Only fail the per-page fallback commit of `r1` (never `r0` or the 2-page run,
            // which Windows itself refuses across separate reservations).
            start == r1 && len == PAGE && d_fail.load(AOrd::Acquire) == 0
        });
        let d_rec = Arc::clone(&drops);
        let _rec = set_reclaim_views_hook(move || {
            // `LAZY` must be unlocked during recovery; `r0` succeeded and lost its mark, while
            // `r1` failed and kept its `sparse_phys` mark.
            assert!(!sparse_is_marked(r0) && committed(r0), "r0 should already be committed & unmarked");
            assert_eq!(mark_kind(r1), "sparse_phys", "r1 lost its mark after failing in fallback");
            assert!(!committed(r1));
            d_rec.fetch_add(1, AOrd::AcqRel);
            true
        });

        ensure_sparse(r0, 2 * PAGE);
        assert_eq!(drops.load(AOrd::Acquire), 1);
        assert!(!sparse_is_marked(r0) && committed(r0));
        assert!(!sparse_is_marked(r1) && !is_marked(r1) && committed(r1));
        assert!(sparse_committed().1 >= before_ensured + 2);
        VirtualFree(r0 as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(r1 as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn lazy_commit_under_state_skips_reclaim_and_uses_ballast() {
    for mode in ["fault", "ensure", "spent"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::kernelx::lazy::tests::lazy_commit_under_state_skips_reclaim_and_uses_ballast_child",
                "--nocapture",
            ])
            .env("UCL_TEST_LAZY_UNDER_STATE", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "lazy ballast test ({mode}) failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn lazy_commit_under_state_skips_reclaim_and_uses_ballast_child() {
    let Ok(mode) = std::env::var("UCL_TEST_LAZY_UNDER_STATE") else {
        return;
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        assert!(crate::alloc_guard::set_ballast(PAGE), "child process must get fresh ballast");
        match mode.as_str() {
            "fault" => {
                let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(r, 0);
                mark_sparse(r, PAGE);

                let hold = crate::hle::d3d12x::sparse::hold_state_for_test();
                assert!(crate::hle::d3d12x::sparse::state_held_by_current_thread());
                let other_sees = std::thread::spawn(|| crate::hle::d3d12x::sparse::state_held_by_current_thread())
                    .join()
                    .unwrap();
                assert!(!other_sees, "another thread must not see itself as STATE owner");

                let reclaim_calls = Arc::new(AtomicUsize::new(0));
                let rc_cb = Arc::clone(&reclaim_calls);
                let _rec = set_reclaim_views_hook(move || {
                    rc_cb.fetch_add(1, AOrd::AcqRel);
                    panic!("reclaim_views_for_commit must return false immediately when calling thread owns STATE");
                });
                let _fail = set_commit_fail_hook(move |start, len| {
                    start <= r && r < start + len && crate::alloc_guard::ballast_held()
                });

                // Faulting on `r` while owning `STATE` must NOT call reclaim (nor deadlock on
                // `STATE`), must spend ballast, retry, and succeed without ending the process.
                std::ptr::write_volatile((r + 32) as *mut u32, 0x5566_7788);

                assert_eq!(reclaim_calls.load(AOrd::Acquire), 0);
                assert!(!crate::alloc_guard::ballast_held(), "ballast should have been spent");
                assert!(crate::alloc_guard::recovered().0 >= 1);
                assert!(!sparse_is_marked(r) && committed(r));
                assert_eq!(std::ptr::read_volatile((r + 32) as *const u32), 0x5566_7788);

                drop(hold);
                assert!(!crate::hle::d3d12x::sparse::state_held_by_current_thread());
                VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
            }
            "ensure" => {
                // 1) A commit that succeeds must keep the ballast intact.
                let r_ok = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(r_ok, 0);
                mark(r_ok);
                ensure(r_ok, PAGE);
                assert!(crate::alloc_guard::ballast_held(), "a commit that works must keep the ballast");
                assert!(!is_marked(r_ok) && committed(r_ok));
                VirtualFree(r_ok as *mut c_void, 0, MEM_RELEASE);

                // 2) `ensure(r, 2 * PAGE)` failing while ballast is held asks reclaim once,
                //    then spends the ballast under `LAZY.write()`, commits and unmarks both
                //    pages, and records one recovery of `2 * PAGE` bytes.
                let r = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(r, 0);
                mark(r);
                mark(r + PAGE);
                let reclaim_calls = Arc::new(AtomicUsize::new(0));
                let rc_cb = Arc::clone(&reclaim_calls);
                let _rec = set_reclaim_views_hook(move || {
                    rc_cb.fetch_add(1, AOrd::AcqRel);
                    false
                });
                let _fail = set_commit_fail_hook(move |start, len| {
                    start < r + 2 * PAGE && start.saturating_add(len) > r && crate::alloc_guard::ballast_held()
                });
                let (rec_n0, rec_b0) = crate::alloc_guard::recovered();
                ensure(r, 2 * PAGE);
                assert_eq!(reclaim_calls.load(AOrd::Acquire), 1, "reclaim must run once before ballast");
                assert!(!crate::alloc_guard::ballast_held(), "ballast should have been spent");
                assert!(!is_marked(r) && committed(r));
                assert!(!is_marked(r + PAGE) && committed(r + PAGE));
                assert_eq!(
                    crate::alloc_guard::recovered(),
                    (rec_n0 + 1, rec_b0 + (2 * PAGE) as u64),
                    "ensure recovery must record one entry of 2 * PAGE bytes"
                );
                VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
            }
            "spent" => {
                // Ballast already released before the final pass: `release_ballast()` returns
                // `false`, yet the final pass still commits once more and leaves `recovered()`
                // unchanged.
                assert!(crate::alloc_guard::release_ballast());
                let rec0 = crate::alloc_guard::recovered();

                let r1 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(r1, 0);
                mark_sparse(r1, PAGE);
                FAIL_COMMITS.set(2);
                std::ptr::write_volatile((r1 + 16) as *mut u32, 0x3344_5566);
                assert_eq!(FAIL_COMMITS.get(), 0, "fault path must hit loop try and last pass first try");
                assert!(!sparse_is_marked(r1) && committed(r1));
                assert_eq!(std::ptr::read_volatile((r1 + 16) as *const u32), 0x3344_5566);
                assert_eq!(crate::alloc_guard::recovered(), rec0);
                VirtualFree(r1 as *mut c_void, 0, MEM_RELEASE);

                let r2 = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(r2, 0);
                mark(r2);
                mark(r2 + PAGE);
                FAIL_COMMITS.set(2);
                ensure(r2, 2 * PAGE);
                assert_eq!(FAIL_COMMITS.get(), 0, "ensure path must hit loop try and last pass first try");
                assert!(!is_marked(r2) && committed(r2));
                assert!(!is_marked(r2 + PAGE) && committed(r2 + PAGE));
                assert_eq!(crate::alloc_guard::recovered(), rec0);
                VirtualFree(r2 as *mut c_void, 0, MEM_RELEASE);
            }
            other => panic!("unexpected mode {other}"),
        }
    }
}

/// Two threads failing lazy commits at the same time and meeting at a barrier inside their
/// reclaim hooks (outside `LAZY`, then returning `false`) must both survive using the single
/// ballast — both when touching two distinct lazy pages and when touching the same page.
#[test]
fn lazy_commit_barrier_competition_for_single_ballast() {
    for mode in ["two_pages", "same_page"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::kernelx::lazy::tests::lazy_commit_barrier_competition_for_single_ballast_child",
                "--nocapture",
            ])
            .env("UCL_TEST_LAZY_BALLAST_BARRIER", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "barrier ballast race ({mode}) failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn lazy_commit_barrier_competition_for_single_ballast_child() {
    let Ok(mode) = std::env::var("UCL_TEST_LAZY_BALLAST_BARRIER") else {
        return;
    };
    use std::sync::{Arc, Barrier};
    unsafe {
        assert!(crate::alloc_guard::set_ballast(PAGE), "child process must get fresh ballast");
        let r = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        mark_sparse(r, 2 * PAGE);

        let barrier = Arc::new(Barrier::new(2));
        let (addr_a, addr_b) = match mode.as_str() {
            "two_pages" => (r + 16, r + PAGE + 16),
            "same_page" => (r + 64, r + 128),
            other => panic!("unexpected mode {other}"),
        };

        let spawn_toucher = |addr: usize, val: u32, bar: Arc<Barrier>| {
            std::thread::spawn(move || {
                let _fail = set_commit_fail_hook(move |start, len| {
                    start < r + 2 * PAGE && start.saturating_add(len) > r && crate::alloc_guard::ballast_held()
                });
                let _rec = set_reclaim_views_hook(move || {
                    bar.wait();
                    false
                });
                std::ptr::write_volatile(addr as *mut u32, val);
            })
        };

        let ta = spawn_toucher(addr_a, 0x1111_AAAA, Arc::clone(&barrier));
        let tb = spawn_toucher(addr_b, 0x2222_BBBB, barrier);
        ta.join().unwrap();
        tb.join().unwrap();

        assert!(!crate::alloc_guard::ballast_held());
        assert_eq!(std::ptr::read_volatile(addr_a as *const u32), 0x1111_AAAA);
        assert_eq!(std::ptr::read_volatile(addr_b as *const u32), 0x2222_BBBB);
        assert!(!sparse_is_marked(addr_a) && committed(addr_a));
        assert!(!sparse_is_marked(addr_b) && committed(addr_b));
        unmark_sparse_all(r, 2 * PAGE);
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Regression test: if thread A fails a lazy commit (`commit` or `ensure`) and drops `LAZY`,
/// and thread B spends the ballast and commits the same page before A's reclaim returns
/// `false`, thread A must recheck `LAZY` instead of calling `commit_failed`.
#[test]
fn lazy_commit_and_ensure_recheck_after_concurrent_ballast_commit() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "hle::kernelx::lazy::tests::lazy_commit_and_ensure_recheck_after_concurrent_ballast_commit_child",
            "--nocapture",
        ])
        .env("UCL_TEST_LAZY_CONCURRENT_BALLAST", "1")
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.code() == Some(0) && out.contains("1 passed"),
        "concurrent ballast recheck failed (status={:?}): {out}\n{err}",
        output.status.code()
    );
}

#[test]
fn lazy_commit_and_ensure_recheck_after_concurrent_ballast_commit_child() {
    if std::env::var_os("UCL_TEST_LAZY_CONCURRENT_BALLAST").is_none() {
        return;
    }
    unsafe {
        assert!(crate::alloc_guard::set_ballast(PAGE), "child process must get fresh ballast");

        // 1) Same-page VEH `lazy::commit`: thread A fails while ballast is held; inside A's
        //    reclaim hook, thread B touches the same page, spends ballast, and commits it;
        //    A's reclaim hook then returns `false`. A must recheck `LAZY` and proceed.
        let r1 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r1, 0);
        mark_sparse(r1, PAGE);

        // Thread A fails every commit covering `r1` unconditionally so A can succeed only by
        // rechecking the lazy mark after thread B committed `r1`.
        let _fail_a1 = set_commit_fail_hook(move |start, len| {
            start <= r1 && r1 < start + len
        });
        let _rec_a1 = set_reclaim_views_hook(move || {
            let b = std::thread::spawn(move || {
                let _fail_b = set_commit_fail_hook(move |start, len| {
                    start <= r1 && r1 < start + len && crate::alloc_guard::ballast_held()
                });
                std::ptr::write_volatile((r1 + 64) as *mut u32, 0xBBBB_1111);
            });
            b.join().unwrap();
            assert!(!crate::alloc_guard::ballast_held(), "thread B must have spent ballast");
            assert!(!sparse_is_marked(r1) && committed(r1), "thread B must have committed r1");
            false
        });
        std::ptr::write_volatile((r1 + 128) as *mut u32, 0xAAAA_2222);
        drop(_rec_a1);
        drop(_fail_a1);
        assert_eq!(std::ptr::read_volatile((r1 + 64) as *const u32), 0xBBBB_1111);
        assert_eq!(std::ptr::read_volatile((r1 + 128) as *const u32), 0xAAAA_2222);
        VirtualFree(r1 as *mut c_void, 0, MEM_RELEASE);

        // 2) Same-page `lazy::ensure_in`: ballast is already spent; thread A fails every commit
        //    covering `r2`; inside A's reclaim hook, thread B commits `r2` via `ensure` and A's
        //    hook returns `false`. A succeeds only because `commit_range_locked` rechecks marks.
        let r2 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r2, 0);
        mark(r2);
        let _fail_a2 = set_commit_fail_hook(move |start, len| {
            start <= r2 && r2 < start + len
        });
        let _rec_a2 = set_reclaim_views_hook(move || {
            let b = std::thread::spawn(move || ensure(r2, PAGE));
            b.join().unwrap();
            assert!(!is_marked(r2) && committed(r2));
            false
        });
        ensure(r2, PAGE);
        drop(_rec_a2);
        drop(_fail_a2);
        assert!(!is_marked(r2) && committed(r2));
        VirtualFree(r2 as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn ensure_recovers_phys_page_after_reclaim() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        mark(r);

        let drops = Arc::new(AtomicUsize::new(0));
        let d_fail = Arc::clone(&drops);
        let _fail = set_commit_fail_hook(move |start, len| {
            start <= r && r < start + len && d_fail.load(AOrd::Acquire) == 0
        });
        let d_rec = Arc::clone(&drops);
        let _rec = set_reclaim_views_hook(move || {
            // `LAZY` must be unlocked during reclaim, and the `phys` mark must still be set.
            {
                let _w = write();
            }
            assert_eq!(mark_kind(r), "phys");
            assert!(!committed(r));
            d_rec.fetch_add(1, AOrd::AcqRel);
            true
        });

        ensure(r + 4, 4);
        assert_eq!(drops.load(AOrd::Acquire), 1);
        assert_eq!(mark_kind(r), "none");
        // Check via VirtualQuery BEFORE any touch so a fault handler cannot hide a missing commit.
        assert!(committed(r), "ensure did not commit phys page after reclaim");
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn commit_or_reclaim_then_ballast_loops_multiple_drops() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "hle::kernelx::lazy::tests::commit_or_reclaim_then_ballast_loops_multiple_drops_child",
            "--nocapture",
        ])
        .env("UCL_TEST_RESOLVE_RECLAIM_LOOP", "1")
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.code() == Some(0) && out.contains("1 passed"),
        "commit_or_reclaim_then_ballast child failed (status={:?}): {out}\n{err}",
        output.status.code()
    );
}

#[test]
fn commit_or_reclaim_then_ballast_loops_multiple_drops_child() {
    if std::env::var_os("UCL_TEST_RESOLVE_RECLAIM_LOOP").is_none() {
        return;
    }
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        // No ballast configured in this child so ballast cannot rescue the commit.
        assert!(!crate::alloc_guard::ballast_held());
        assert!(!crate::alloc_guard::ballast_was_released());

        // 0) Unconditional final retry after reclaim returns `false`: if memory became
        //    available right before reclaim gave up, commit still succeeds without ballast.
        let r0 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r0, 0);
        let fail_flag = Arc::new(AtomicBool::new(true));
        let ff_fail = Arc::clone(&fail_flag);
        let ff_rec = Arc::clone(&fail_flag);
        let _fail0 = set_commit_fail_hook(move |start, len| {
            start <= r0 && r0 < start + len && ff_fail.load(AOrd::Acquire)
        });
        let _rec0 = set_reclaim_views_hook(move || {
            ff_rec.store(false, AOrd::Release);
            false
        });
        assert_eq!(commit_or_reclaim_then_ballast(r0, PAGE), None);
        assert!(committed(r0));
        drop(_rec0);
        drop(_fail0);
        VirtualFree(r0 as *mut c_void, 0, MEM_RELEASE);

        let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);

        let drops = Arc::new(AtomicUsize::new(0));
        let d_fail = Arc::clone(&drops);
        let _fail = set_commit_fail_hook(move |start, len| {
            start <= r && r < start + len && d_fail.load(AOrd::Acquire) < 2
        });
        let d_rec = Arc::clone(&drops);
        let _rec = set_reclaim_views_hook(move || {
            d_rec.fetch_add(1, AOrd::AcqRel);
            true
        });

        assert_eq!(commit_or_reclaim_then_ballast(r, PAGE), None);
        assert_eq!(drops.load(AOrd::Acquire), 2, "must loop across 2 drops");
        assert!(committed(r));
        drop(_rec);
        drop(_fail);
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);

        // Second check: ballast was already released by another thread (`release_ballast()`
        // returns `false`, `ballast_was_released()` is `true`). One injected failure still
        // retries and succeeds with `recovered()` unchanged.
        assert!(crate::alloc_guard::set_ballast(PAGE));
        assert!(crate::alloc_guard::release_ballast());
        let rec0 = crate::alloc_guard::recovered();
        let r2 = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r2, 0);
        FAIL_COMMITS.set(1);
        assert_eq!(commit_or_reclaim_then_ballast(r2, PAGE), None);
        assert_eq!(FAIL_COMMITS.get(), 0);
        assert!(committed(r2));
        assert_eq!(crate::alloc_guard::recovered(), rec0);
        VirtualFree(r2 as *mut c_void, 0, MEM_RELEASE);
    }
}

#[test]
fn reclaim_time_limits_stop_lazy_and_resolve_loops() {
    for mode in ["resolve", "commit", "ensure"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::kernelx::lazy::tests::reclaim_time_limits_stop_lazy_and_resolve_loops_child",
                "--nocapture",
            ])
            .env("UCL_TEST_RECLAIM_LIMIT_MODE", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "reclaim limit test ({mode}) failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn reclaim_time_limits_stop_lazy_and_resolve_loops_child() {
    let Ok(mode) = std::env::var("UCL_TEST_RECLAIM_LIMIT_MODE") else {
        return;
    };
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    unsafe {
        let r = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(r, 0);
        let calls = Arc::new(AtomicUsize::new(0));
        let safety_tripped = Arc::new(AtomicBool::new(false));
        let t0 = Instant::now();
        let c_cb = Arc::clone(&calls);
        let s_cb = Arc::clone(&safety_tripped);
        let _rec = set_reclaim_views_hook(move || {
            c_cb.fetch_add(1, AOrd::AcqRel);
            if t0.elapsed() >= Duration::from_secs(10) {
                s_cb.store(true, AOrd::Release);
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
            true
        });

        match mode.as_str() {
            "resolve" => {
                let _fail = set_commit_fail_hook(move |start, len| start <= r && r < start + len);
                assert_eq!(commit_or_reclaim_then_ballast(r, PAGE), Some(r));
                assert!(!safety_tripped.load(AOrd::Acquire), "10 s safety stop tripped: limit missing");
                assert!(calls.load(AOrd::Acquire) > 1, "expected multiple reclaim iterations before limit");
                assert!(!committed(r));
            }
            "commit" => {
                assert!(crate::alloc_guard::set_ballast(PAGE));
                let _lim = set_reclaim_fatal_limit_for_test(Duration::from_millis(80));
                mark_sparse(r, PAGE);
                let _fail = set_commit_fail_hook(move |start, len| {
                    start <= r && r < start + len && crate::alloc_guard::ballast_held()
                });
                std::ptr::write_volatile((r + 32) as *mut u32, 0xABCD_1234);
                assert!(!safety_tripped.load(AOrd::Acquire), "10 s safety stop tripped: limit missing");
                assert!(calls.load(AOrd::Acquire) > 1, "expected multiple reclaim iterations before limit");
                assert!(!crate::alloc_guard::ballast_held(), "ballast must be spent after limit expires");
                assert!(!sparse_is_marked(r) && committed(r));
                assert_eq!(std::ptr::read_volatile((r + 32) as *const u32), 0xABCD_1234);
            }
            "ensure" => {
                assert!(crate::alloc_guard::set_ballast(PAGE));
                let _lim = set_reclaim_fatal_limit_for_test(Duration::from_millis(80));
                mark(r);
                let _fail = set_commit_fail_hook(move |start, len| {
                    start <= r && r < start + len && crate::alloc_guard::ballast_held()
                });
                ensure(r, PAGE);
                assert!(!safety_tripped.load(AOrd::Acquire), "10 s safety stop tripped: limit missing");
                assert!(calls.load(AOrd::Acquire) > 1, "expected multiple reclaim iterations before limit");
                assert!(!crate::alloc_guard::ballast_held(), "ballast must be spent after limit expires");
                assert!(!is_marked(r) && committed(r));
            }
            other => panic!("unexpected mode {other}"),
        }
        VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
    }
}

/// `ErrorReclaimLoop` enforces its 400 ms total wall-clock cap even when large pre-`STATE`
/// waits are credited into `work_deadline`.
#[test]
fn error_reclaim_loop_enforces_wall_cap_after_large_state_wait_credit() {
    let mut loop_lim = ErrorReclaimLoop::start(Duration::from_millis(100));
    loop_lim.credit_state_wait(Duration::from_secs(10));
    let (work_rem, wall_rem) = loop_lim.remaining().expect("remaining immediately after start");
    assert!(work_rem <= Duration::from_millis(400), "work_rem exceeded 400 ms wall cap: {work_rem:?}");
    assert!(wall_rem <= Duration::from_millis(400), "wall_rem exceeded 400 ms wall cap: {wall_rem:?}");
    std::thread::sleep(Duration::from_millis(450));
    assert!(loop_lim.remaining().is_none(), "loop must expire once 400 ms wall cap elapses");
}

#[test]
fn large_lazy_sample_is_bounded_and_checks_switch_only_after_threshold() {
    let count = AtomicU64::new(0);
    assert_eq!(LARGE_PAGES, 128);
    assert!(!take_large_sample(&count, LARGE_PAGES - 1, || panic!("consulted switch")));
    assert!(!take_large_sample(&count, LARGE_PAGES, || false));
    assert_eq!(count.load(Ordering::Relaxed), 0);
    for _ in 0..LARGE_LOG_LIMIT {
        assert!(take_large_sample(&count, LARGE_PAGES, || true));
    }
    assert!(!take_large_sample(&count, 4136, || true));
    assert_eq!(count.load(Ordering::Relaxed), LARGE_LOG_LIMIT);
}

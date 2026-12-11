use super::*;

struct ReclaimUnderStateHookGuard;
impl Drop for ReclaimUnderStateHookGuard {
    fn drop(&mut self) {
        RECLAIM_UNDER_STATE_HOOK.with(|h| *h.borrow_mut() = None);
    }
}

fn set_reclaim_under_state_hook(f: impl FnMut() -> bool + 'static) -> ReclaimUnderStateHookGuard {
    RECLAIM_UNDER_STATE_HOOK.with(|h| *h.borrow_mut() = Some(Box::new(f)));
    ReclaimUnderStateHookGuard
}

#[test]
fn state_owner_tracks_holding_and_isolated_state_does_not_clobber_it() {
    assert!(!state_held_by_current_thread());
    {
        let hold = hold_state_for_test();
        assert!(state_held_by_current_thread());
        let other = std::thread::spawn(state_held_by_current_thread).join().unwrap();
        assert!(!other);
        drop(hold);
    }
    assert!(!state_held_by_current_thread());

    // Build test device, queue, and isolated `Some(State)` before acquiring global `STATE`.
    unsafe {
        let dev = test_device();
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("test queue");
        let q_raw = queue.as_raw() as usize;
        let iso_none: Mutex<Option<State>> = Mutex::new(None);
        let iso_forgotten: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let desc = buffer_desc(TILE as u64);

        // Part 1: Hold `UPLOAD_GATE` BEFORE global `STATE` (respecting lock order), then run
        // isolated `forget_buffer_in`, `place_buffer_in` (first lock site), and
        // `before_execute_locked` (isolated `None`). A missing `is_global` guard would reset
        // global `STATE_OWNER` to 0 when its `Holding` drops.
        {
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let hold = hold_state_for_test();
            assert!(state_held_by_current_thread());

            forget_buffer_in(&iso_none, &iso_forgotten, 0x1234);
            assert!(state_held_by_current_thread(), "isolated forget_buffer_in clobbered STATE_OWNER");

            let _ = place_buffer_in(&iso_none, &iso_forgotten, 0x1000_0000, &desc, 0, |_| None, |_| {});
            assert!(state_held_by_current_thread(), "isolated place_buffer_in (1st lock) clobbered STATE_OWNER");

            let mut look = None;
            let outcome = before_execute_locked(
                &iso_none,
                &queue,
                &[],
                PAGE,
                q_raw,
                std::time::Instant::now(),
                None,
                &mut look,
                &mut uploads,
                &mut timing,
            );
            assert_eq!(outcome, PreparationOutcome::Ready);
            assert!(state_held_by_current_thread(), "isolated before_execute_locked clobbered STATE_OWNER");

            drop(hold);
            let _ = timing.finish();
            drop(uploads.take());
        }
        assert!(!state_held_by_current_thread());

        // Part 2: Isolated `Some(State)` with a reserved window so `place_buffer_in` reaches
        // its SECOND lock site and publishes the resource while global `STATE` is held.
        let mut win_buf: Option<ID3D12Resource> = None;
        if dev
            .CreateReservedResource(&buffer_desc((2 * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut win_buf)
            .is_ok()
        {
            if let Some(win_buf) = win_buf {
                let win_base = 0x7340_0000_0000usize;
                let iso_some: Mutex<Option<State>> = Mutex::new(Some(new_state(&dev, vec![(win_base, win_buf)]).expect("iso state")));
                let mut created_raw: *mut c_void = std::ptr::null_mut();
                {
                    let hold = hold_state_for_test();
                    assert!(state_held_by_current_thread());
                    let placed = place_buffer_in(
                        &iso_some,
                        &iso_forgotten,
                        win_base,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON.0 as u32,
                        |d| {
                            let mut res: Option<ID3D12Resource> = None;
                            let hr = dev
                                .CreateReservedResource(d, D3D12_RESOURCE_STATE_COMMON, None, &mut res)
                                .map(|_| 0)
                                .unwrap_or(-1);
                            let raw = res?.into_raw();
                            created_raw = raw;
                            Some((hr, raw))
                        },
                        |raw| {
                            if !raw.is_null() {
                                drop(ID3D12Resource::from_raw(raw));
                            }
                        },
                    );
                    assert!(placed.is_some() && !created_raw.is_null(), "expected isolated place_buffer_in to reach 2nd lock");
                    assert!(state_held_by_current_thread(), "isolated place_buffer_in (2nd lock) clobbered STATE_OWNER");
                    drop(hold);
                }
                assert!(!state_held_by_current_thread());
                if let Some(s) = iso_some.lock().unwrap().as_mut() {
                    s.wait_for(s.value);
                }
                if !created_raw.is_null() {
                    forget_buffer_in(&iso_some, &iso_forgotten, created_raw as usize);
                    drop(ID3D12Resource::from_raw(created_raw));
                }
                drop(iso_some);
            }
        }
        super::super::super::queue_submit::release(q_raw, || 0);
    }
}

/// `copy_back` and `store_imm` must commit lazy target pages via `lazy::try_commit` before
/// writing while `STATE` is held, keep zeros onto lazy pages uncommitted, recover via in-place
/// `reclaim_views_under_state` without invoking cross-thread `reclaim_views`, and handle both
/// `sparse` and `phys` lazy marks.
#[test]
fn copy_back_and_store_imm_commit_lazy_pages_via_try_commit_with_state_held() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering as AOrd},
        Arc,
    };
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE, MEM_RESERVE};

    unsafe fn is_committed(p: usize) -> bool {
        let mut m: windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        windows_sys::Win32::System::Memory::VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0
            && m.State == MEM_COMMIT
    }

    unsafe {
        let dev = test_device();
        let mut s = new_state(&dev, Vec::new()).expect("standalone state");
        // Hold global `STATE` so any accidental cross-thread reclaim attempt is immediately caught.
        let _hold = hold_state_for_test();
        let _no_cross_reclaim = crate::hle::kernelx::lazy::set_reclaim_views_hook(|| {
            panic!("copy_back/store_imm must not call cross-thread reclaim_views under STATE");
        });

        let base = VirtualAlloc(std::ptr::null(), 6 * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let p_cb_zero = base;
        let p_cb_data = base + TILE;
        let p_imm_zero = base + 2 * TILE;
        let p_imm_sparse = base + 3 * TILE;
        let p_imm_phys = base + 4 * TILE;
        let p_cb_multi = base + 5 * TILE;

        crate::hle::kernelx::lazy::mark_sparse(p_cb_zero, 4 * TILE);
        crate::hle::kernelx::lazy::mark(p_imm_phys);
        crate::hle::kernelx::lazy::mark_sparse(p_cb_multi, TILE);

        for (idx, &addr) in [p_cb_zero, p_cb_data, p_imm_zero, p_imm_sparse, p_cb_multi].iter().enumerate() {
            let mut entry = TileEntry::with_holes((0, idx as u32), 0);
            entry.gen = 1;
            s.mapped.insert(addr, entry);
        }
        // Mirror tile pointing at a `phys`-marked plain CPU page.
        let mirror_w = 0x7330_0000_0000usize;
        let mut mirror_entry = TileEntry::with_holes((0, 99), 0);
        mirror_entry.src = p_imm_phys;
        mirror_entry.gen = 1;
        s.mapped.insert(mirror_w, mirror_entry);

        let under_drops = Arc::new(AtomicUsize::new(0));
        let need_drops = Arc::new(AtomicUsize::new(0));
        let u_cb = Arc::clone(&under_drops);
        let _under = set_reclaim_under_state_hook(move || {
            u_cb.fetch_add(1, AOrd::AcqRel);
            true
        });
        let u_fail = Arc::clone(&under_drops);
        let n_fail = Arc::clone(&need_drops);
        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start >= base && start + len <= base + 6 * TILE && u_fail.load(AOrd::Acquire) < n_fail.load(AOrd::Acquire)
        });

        // 1) `copy_back` of zeros onto a lazy sparse page leaves it uncommitted and marked.
        let mut zeros = vec![0u8; 256];
        s.copy_back(zeros.as_mut_ptr(), p_cb_zero, 0, zeros.len(), 1, true);
        assert!(crate::hle::kernelx::lazy::sparse_is_marked(p_cb_zero));
        assert!(!is_committed(p_cb_zero));
        assert_eq!(under_drops.load(AOrd::Acquire), 0);

        // 2) `copy_back` of non-zero bytes onto a lazy page retries across 2 under-state drops.
        let mut data = vec![0x5Au8; 128];
        need_drops.store(2, AOrd::Release);
        s.copy_back(data.as_mut_ptr(), p_cb_data + 64, 0, data.len(), 1, true);
        assert_eq!(under_drops.load(AOrd::Acquire), 2);
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(p_cb_data) && is_committed(p_cb_data));
        assert_eq!(std::slice::from_raw_parts((p_cb_data + 64) as *const u8, 128), &data[..]);

        // 3) `store_imm` of zero onto a lazy sparse page leaves it uncommitted and marked.
        s.store_imm(p_imm_zero + 8, 0, 8, 1, 0, true, 0);
        assert!(crate::hle::kernelx::lazy::sparse_is_marked(p_imm_zero));
        assert!(!is_committed(p_imm_zero));
        assert_eq!(under_drops.load(AOrd::Acquire), 2);

        // 4) `store_imm` of non-zero 4-byte value onto a lazy sparse page recovers after 1 drop.
        need_drops.store(3, AOrd::Release);
        s.store_imm(p_imm_sparse + 16, 0xDEAD_BEEF, 4, 1, 0, true, 0);
        assert_eq!(under_drops.load(AOrd::Acquire), 3);
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(p_imm_sparse) && is_committed(p_imm_sparse));
        assert_eq!(std::ptr::read_volatile((p_imm_sparse + 16) as *const u32), 0xDEAD_BEEF);

        // 5) `store_imm` of non-zero 8-byte value onto a `phys`-marked mirror page recovers after 1 drop.
        need_drops.store(4, AOrd::Release);
        s.store_imm(mirror_w + 32, 0x0123_4567_89AB_CDEF, 8, 1, 0, true, 0);
        assert_eq!(under_drops.load(AOrd::Acquire), 4);
        assert!(!crate::hle::kernelx::lazy::uncommitted(p_imm_phys) && is_committed(p_imm_phys));
        assert_eq!(std::ptr::read_volatile((p_imm_phys + 32) as *const u64), 0x0123_4567_89AB_CDEF);

        // 6) `copy_back` of three 4 KiB pages (zeros, data, data) onto a fresh lazy tile must
        //    not cache the zero page as ensured, and must call `ensure_lazy_for_write` once.
        let mut multi = vec![0u8; 3 * PAGE];
        multi[PAGE..2 * PAGE].fill(0x7A);
        multi[2 * PAGE..3 * PAGE].fill(0x8B);
        need_drops.store(5, AOrd::Release);
        s.copy_back(multi.as_mut_ptr(), p_cb_multi, 0, multi.len(), 1, true);
        assert_eq!(under_drops.load(AOrd::Acquire), 5, "3-page copy_back must ensure tile exactly once");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(p_cb_multi) && is_committed(p_cb_multi));
        assert_eq!(std::slice::from_raw_parts(p_cb_multi as *const u8, PAGE), &multi[..PAGE]);
        assert_eq!(std::slice::from_raw_parts((p_cb_multi + PAGE) as *const u8, PAGE), &multi[PAGE..2 * PAGE]);
        assert_eq!(std::slice::from_raw_parts((p_cb_multi + 2 * PAGE) as *const u8, PAGE), &multi[2 * PAGE..3 * PAGE]);

        crate::hle::kernelx::lazy::unmark_sparse_all(base, 6 * TILE);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Production fallback (no under-state view hook yet): both `copy_back` and `store_imm` fall
/// back to UCL's ballast on `lazy::try_commit` failure and succeed without ending the process.
#[test]
fn copy_back_and_store_imm_recover_via_ballast_under_state() {
    for mode in ["copy_back", "store_imm", "spent"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::commit_recovery::copy_back_and_store_imm_recover_via_ballast_under_state_child",
                "--nocapture",
            ])
            .env("UCL_TEST_UNDER_STATE_BALLAST", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "{mode} ballast recovery under STATE failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn copy_back_and_store_imm_recover_via_ballast_under_state_child() {
    let Ok(mode) = std::env::var("UCL_TEST_UNDER_STATE_BALLAST") else {
        return;
    };
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE, MEM_RESERVE};

    unsafe {
        assert!(crate::alloc_guard::set_ballast(TILE), "child process must get fresh ballast");
        let dev = test_device();
        let mut s = new_state(&dev, Vec::new()).expect("standalone state");
        let _hold = hold_state_for_test();
        let _no_cross_reclaim = crate::hle::kernelx::lazy::set_reclaim_views_hook(|| {
            panic!("must not invoke cross-thread reclaim_views while holding STATE");
        });

        if mode == "spent" {
            assert!(crate::alloc_guard::release_ballast());
            let rec0 = crate::alloc_guard::recovered();
            let pages = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(pages, 0);
            crate::hle::kernelx::lazy::mark_sparse(pages, 2 * TILE);
            for i in 0..2usize {
                let mut entry = TileEntry::with_holes((0, i as u32), 0);
                entry.gen = 1;
                s.mapped.insert(pages + i * TILE, entry);
            }
            // `copy_back` with ballast already spent: loop attempt + final-pass first attempt
            // both fail; final-pass retry after `release_ballast() == false` succeeds without
            // incrementing `recovered()`.
            crate::hle::kernelx::lazy::FAIL_COMMITS.set(2);
            let mut buf = [0x6Bu8; 64];
            s.copy_back(buf.as_mut_ptr(), pages + 16, 0, buf.len(), 1, true);
            assert_eq!(crate::hle::kernelx::lazy::FAIL_COMMITS.get(), 0);
            assert!(!crate::hle::kernelx::lazy::sparse_is_marked(pages));
            assert_eq!(std::slice::from_raw_parts((pages + 16) as *const u8, 64), &buf[..]);
            assert_eq!(crate::alloc_guard::recovered(), rec0);

            // `store_imm` with ballast already spent.
            crate::hle::kernelx::lazy::FAIL_COMMITS.set(2);
            s.store_imm(pages + TILE + 24, 0xCAFE_BABE_1122_3344, 8, 1, 0, true, 0);
            assert_eq!(crate::hle::kernelx::lazy::FAIL_COMMITS.get(), 0);
            assert!(!crate::hle::kernelx::lazy::sparse_is_marked(pages + TILE));
            assert_eq!(std::ptr::read_volatile((pages + TILE + 24) as *const u64), 0xCAFE_BABE_1122_3344);
            assert_eq!(crate::alloc_guard::recovered(), rec0);

            VirtualFree(pages as *mut c_void, 0, MEM_RELEASE);
            return;
        }

        let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(page, 0);
        crate::hle::kernelx::lazy::mark_sparse(page, TILE);
        let mut entry = TileEntry::with_holes((0, 0), 0);
        entry.gen = 1;
        s.mapped.insert(page, entry);

        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start <= page && page < start + len && crate::alloc_guard::ballast_held()
        });

        match mode.as_str() {
            "copy_back" => {
                let mut buf = [0xA5u8; 64];
                s.copy_back(buf.as_mut_ptr(), page + 16, 0, buf.len(), 1, true);
                assert_eq!(std::slice::from_raw_parts((page + 16) as *const u8, 64), &buf[..]);
            }
            "store_imm" => {
                s.store_imm(page + 24, 0xFEED_FACE_1234_5678, 8, 1, 0, true, 0);
                assert_eq!(std::ptr::read_volatile((page + 24) as *const u64), 0xFEED_FACE_1234_5678);
            }
            other => panic!("unexpected mode {other}"),
        }

        assert!(!crate::alloc_guard::ballast_held(), "{mode}: ballast should be spent");
        assert!(crate::alloc_guard::recovered().0 >= 1, "{mode}: recovery not recorded");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(page));
        VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Regression test: if `copy_back` or `store_imm` fails `lazy::try_commit` and releases `LAZY`,
/// and a concurrent VEH first touch spends the ballast and commits the same page before
/// `ensure_lazy_for_write` reaches `release_ballast()`, `ensure_lazy_for_write` must recheck
/// via `try_commit` instead of calling `commit_failed`.
#[test]
fn ensure_lazy_for_write_rechecks_when_veh_commits_page_with_ballast() {
    for mode in ["copy_back", "store_imm"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::commit_recovery::ensure_lazy_for_write_rechecks_when_veh_commits_page_with_ballast_child",
                "--nocapture",
            ])
            .env("UCL_TEST_UNDER_STATE_CONCURRENT_BALLAST", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "{mode} concurrent VEH ballast recheck failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn ensure_lazy_for_write_rechecks_when_veh_commits_page_with_ballast_child() {
    let Ok(mode) = std::env::var("UCL_TEST_UNDER_STATE_CONCURRENT_BALLAST") else {
        return;
    };
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE, MEM_RESERVE};

    unsafe {
        assert!(crate::alloc_guard::set_ballast(TILE), "child process must get fresh ballast");
        let dev = test_device();
        let mut s = new_state(&dev, Vec::new()).expect("standalone state");
        let _hold = hold_state_for_test();

        let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(page, 0);
        crate::hle::kernelx::lazy::mark_sparse(page, TILE);
        let mut entry = TileEntry::with_holes((0, 0), 0);
        entry.gen = 1;
        s.mapped.insert(page, entry);

        // Fail every commit on thread A unconditionally so A succeeds only by rechecking the
        // lazy mark after the concurrent VEH thread committed `page`.
        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start <= page && page < start + len
        });
        // While `ensure_lazy_for_write` has released `LAZY`, another thread faults on `page`,
        // spends the ballast, commits `page`, and writes at `+256`. Hook returns `false`, so
        // `ensure_lazy_for_write` sees both reclaim=false and release_ballast()=false.
        let _under = set_reclaim_under_state_hook(move || {
            let veh_thread = std::thread::spawn(move || {
                let _fail_b = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                    start <= page && page < start + len && crate::alloc_guard::ballast_held()
                });
                std::ptr::write_volatile((page + 256) as *mut u32, 0x7777_8888);
            });
            veh_thread.join().unwrap();
            assert!(!crate::alloc_guard::ballast_held());
            assert!(!crate::hle::kernelx::lazy::sparse_is_marked(page));
            false
        });

        match mode.as_str() {
            "copy_back" => {
                let mut buf = [0x3Cu8; 64];
                s.copy_back(buf.as_mut_ptr(), page + 16, 0, buf.len(), 1, true);
                assert_eq!(std::slice::from_raw_parts((page + 16) as *const u8, 64), &buf[..]);
            }
            "store_imm" => {
                s.store_imm(page + 24, 0x1122_3344_5566_7788, 8, 1, 0, true, 0);
                assert_eq!(std::ptr::read_volatile((page + 24) as *const u64), 0x1122_3344_5566_7788);
            }
            other => panic!("unexpected mode {other}"),
        }
        assert_eq!(std::ptr::read_volatile((page + 256) as *const u32), 0x7777_8888);
        VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Real under-STATE view reclamation (no `set_reclaim_under_state_hook` override): `copy_back`
/// and `store_imm` onto lazy pages whose commits fail until a real view drops recover via
/// `State::reclaim_views_under_state`.
#[test]
fn copy_back_and_store_imm_recover_via_real_view_reclaim_under_state() {
    use std::sync::atomic::Ordering as AOrd;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let ctrl = v.attach_fake();
        let (w0, c0) = (v.w, v.c);
        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });

        let base = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(base, 0);
        let p_cb = base;
        let p_imm = base + TILE;
        crate::hle::kernelx::lazy::mark_sparse(p_cb, 2 * TILE);
        for (idx, &addr) in [p_cb, p_imm].iter().enumerate() {
            let mut e = TileEntry::with_holes((0, idx as u32), 0);
            e.gen = 1;
            v.s.mapped.insert(addr, e);
        }

        // Prepare 1 retired view in `leaving` for `copy_back`.
        let _ = v.insert_live_view(w0, c0);
        v.s.source_decommitted_in(c0, TILE);
        let need = Arc::new(std::sync::atomic::AtomicUsize::new(1));
        let n_fail = Arc::clone(&need);
        let c_fail = ctrl.clone();
        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start >= base && start + len <= base + 2 * TILE && c_fail.drop_requests_total() < n_fail.load(AOrd::Acquire)
        });

        let mut data = [0x6Eu8; 128];
        v.s.copy_back(data.as_mut_ptr(), p_cb + 32, 0, data.len(), 1, true);
        assert_eq!(ctrl.drop_requests_total(), 1, "copy_back must drop a real view under STATE");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(p_cb));
        assert_eq!(std::slice::from_raw_parts((p_cb + 32) as *const u8, 128), &data[..]);

        // Prepare 1 retired view in `leaving` for `store_imm`.
        let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
        v.s.source_decommitted_in(c0 + TILE, TILE);
        need.store(2, AOrd::Release);
        v.s.store_imm(p_imm + 16, 0xA1B2_C3D4_E5F6_0718, 8, 1, 0, true, 0);
        assert_eq!(ctrl.drop_requests_total(), 2, "store_imm must drop a real view under STATE");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(p_imm));
        assert_eq!(std::ptr::read_volatile((p_imm + 16) as *const u64), 0xA1B2_C3D4_E5F6_0718);

        drop(_fail);
        crate::hle::kernelx::lazy::unmark_sparse_all(base, 2 * TILE);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Under-STATE reclaim time limit stops `ensure_lazy_for_write` (`copy_back` and `store_imm`)
/// when reclaim keeps reporting progress without freeing enough memory, falling through to the
/// ballast pass.
#[test]
fn ensure_lazy_for_write_expires_reclaim_limit_and_spends_ballast() {
    for mode in ["copy_back", "store_imm"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::commit_recovery::ensure_lazy_for_write_expires_reclaim_limit_and_spends_ballast_child",
                "--nocapture",
            ])
            .env("UCL_TEST_UNDER_STATE_LIMIT_MODE", mode)
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.code() == Some(0) && out.contains("1 passed"),
            "under-STATE reclaim limit test ({mode}) failed (status={:?}): {out}\n{err}",
            output.status.code()
        );
    }
}

#[test]
fn ensure_lazy_for_write_expires_reclaim_limit_and_spends_ballast_child() {
    let Ok(mode) = std::env::var("UCL_TEST_UNDER_STATE_LIMIT_MODE") else {
        return;
    };
    use std::sync::atomic::Ordering as AOrd;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        assert!(crate::alloc_guard::set_ballast(TILE), "child process must get fresh ballast");
        let _limit = crate::hle::kernelx::lazy::set_reclaim_fatal_limit_for_test(Duration::from_millis(80));
        let dev = test_device();
        let mut s = new_state(&dev, Vec::new()).expect("standalone state");
        let _hold = hold_state_for_test();

        let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(page, 0);
        crate::hle::kernelx::lazy::mark_sparse(page, TILE);
        let mut entry = TileEntry::with_holes((0, 0), 0);
        entry.gen = 1;
        s.mapped.insert(page, entry);

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let safety_stopped = Arc::new(AtomicBool::new(false));
        let t_start = Instant::now();
        let c_cb = Arc::clone(&calls);
        let ss_cb = Arc::clone(&safety_stopped);
        let _under = set_reclaim_under_state_hook(move || {
            c_cb.fetch_add(1, AOrd::AcqRel);
            if t_start.elapsed() >= Duration::from_secs(10) {
                ss_cb.store(true, AOrd::Release);
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
            true
        });
        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start <= page && page < start + len && crate::alloc_guard::ballast_held()
        });

        match mode.as_str() {
            "copy_back" => {
                let mut buf = [0x9Au8; 64];
                s.copy_back(buf.as_mut_ptr(), page + 16, 0, buf.len(), 1, true);
                assert_eq!(std::slice::from_raw_parts((page + 16) as *const u8, 64), &buf[..]);
            }
            "store_imm" => {
                s.store_imm(page + 24, 0x1357_2468_9ACE_BDF0, 8, 1, 0, true, 0);
                assert_eq!(std::ptr::read_volatile((page + 24) as *const u64), 0x1357_2468_9ACE_BDF0);
            }
            other => panic!("unexpected mode {other}"),
        }

        assert!(!safety_stopped.load(AOrd::Acquire), "{mode}: safety stop tripped instead of reclaim time limit");
        assert!(calls.load(AOrd::Acquire) > 1, "{mode}: expected multiple reclaim rounds before expiry");
        assert!(!crate::alloc_guard::ballast_held(), "{mode}: ballast must be spent after limit expiry");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(page));
        VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
    }
}

/// With `STATE` held for 200 ms and 600 finished views in `gone` (requiring 3 passes of
/// `MAX_BATCH = 256`), both `commit_cpu_copy` (`commit_cpu_alloc`) and `MapTitlePhysicalPages`
/// (`commit_cpu_with_away`) keep their 100 ms error limit counted from worker `STATE`
/// acquisition and succeed across all 3 passes within the 400 ms wall cap.
#[test]
fn error_limit_commit_sites_survive_200ms_state_hold_across_multiple_drop_batches() {
    use std::sync::mpsc;
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        // 1) `commit_cpu_copy` (`commit_cpu_alloc`) with 200 ms STATE hold and 600 finished views.
        {
            let Some(mut v) = Views::new(604) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            for i in 0..600usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, 600 * TILE);
            assert_eq!(v.s.flush_views(), 600);
            assert!(v.s.wait_for(v.s.value));

            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker_opts(snap, true, 25);

            let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);

            let st_hold = Arc::clone(&worker.state);
            let (locked_tx, locked_rx) = mpsc::channel();
            let holder = std::thread::spawn(move || {
                let _g = st_hold.lock().unwrap();
                locked_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_secs(1));
            });
            locked_rx.recv().unwrap();

            let _err_lim = crate::hle::kernelx::lazy::set_reclaim_error_limit_for_test(Duration::from_millis(500));
            let _wall_cap = crate::hle::kernelx::lazy::set_reclaim_wall_cap_for_test(Duration::from_secs(5));
            let c_fail = ctrl.clone();
            let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                start <= page && page < start + len && c_fail.drop_requests_total() < 600
            });
            let st_ov = Arc::clone(&worker.state);
            let co_ov = Arc::clone(&worker.coord);
            let _ov = set_reclaim_views_timed_override(move |limit, max_wall| {
                reclaim_views_in_capped(&st_ov, &co_ov, limit, max_wall)
            });
            let ok = crate::hle::kernelx::commit_cpu_copy(page, TILE);
            drop(_ov);
            drop(_fail);
            drop(_wall_cap);
            drop(_err_lim);
            holder.join().unwrap();
            VirtualFree(page as *mut c_void, 0, MEM_RELEASE);

            assert!(ok, "commit_cpu_copy must survive 2x-limit STATE hold and finish 600 drops across 3 passes");
            assert_eq!(ctrl.drop_requests_total(), 600);
        }

        // 2) `MapTitlePhysicalPages` (`commit_cpu_with_away`, scaled error limit) with 2x-limit
        //    STATE hold and 600 finished views.
        if let Some((mut pages, h)) = home_pages(2) {
            let Some(mut v) = Views::new(604) else {
                let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            for i in 0..600usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, 600 * TILE);
            assert_eq!(v.s.flush_views(), 600);
            assert!(v.s.wait_for(v.s.value));

            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker_opts(snap, true, 25);

            // Reserve a 2-page target outside home so `MapTitlePhysicalPages` commits via
            // `commit_cpu_with_away` with the error limit.
            let dst = VirtualAlloc(std::ptr::null(), 2 * TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(dst, 0);
            // Commit and write a distinct byte at `h` first so mapping `pages[0..2]` at `dst`
            // moves away and commits `dst` through `commit_cpu_with_away`.
            assert!(!VirtualAlloc(h as *const c_void, 2 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_volatile(h as *mut u32, 0x1357_9BDF);

            let st_hold = Arc::clone(&worker.state);
            let (locked_tx, locked_rx) = mpsc::channel();
            let holder = std::thread::spawn(move || {
                let _g = st_hold.lock().unwrap();
                locked_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_secs(1));
            });
            locked_rx.recv().unwrap();

            let _err_lim = crate::hle::kernelx::lazy::set_reclaim_error_limit_for_test(Duration::from_millis(500));
            let _wall_cap = crate::hle::kernelx::lazy::set_reclaim_wall_cap_for_test(Duration::from_secs(5));
            let c_fail = ctrl.clone();
            let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                start < dst + 2 * TILE && start + len > dst && c_fail.drop_requests_total() < 600
            });
            let st_ov = Arc::clone(&worker.state);
            let co_ov = Arc::clone(&worker.coord);
            let _ov = set_reclaim_views_timed_override(move |limit, max_wall| {
                reclaim_views_in_capped(&st_ov, &co_ov, limit, max_wall)
            });
            let mapped = crate::hle::kernelx::MapTitlePhysicalPages(
                dst as *mut c_void,
                2,
                0,
                PAGE_READWRITE,
                pages.as_mut_ptr(),
            );
            drop(_ov);
            drop(_fail);
            drop(_wall_cap);
            drop(_err_lim);
            holder.join().unwrap();

            assert_eq!(
                mapped as usize, dst,
                "MapTitlePhysicalPages (commit_cpu_with_away) must survive 2x-limit STATE hold across 600 drops"
            );
            assert_eq!(ctrl.drop_requests_total(), 600);
            assert_eq!(std::ptr::read_volatile(dst as *const u32), 0x1357_9BDF);

            let _ = crate::hle::kernelx::MapTitlePhysicalPages(
                dst as *mut c_void,
                2,
                0,
                PAGE_READWRITE,
                std::ptr::null_mut(),
            );
            let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
            VirtualFree(dst as *mut c_void, 0, MEM_RELEASE);
        } else {
            crate::gpu::recomp::runner::skip_test("no sparse homes");
        }
    }
}

/// First touch on a `lazy::mark_sparse` page whose commit fails until one view drops goes
/// through `lazy::reclaim_views_for_commit` -> `sparse::reclaim_views_timed` (no lazy hook;
/// redirected via `set_reclaim_views_override` to an isolated `TestViewWorker`) and commits.
#[test]
fn lazy_first_touch_reclaims_views_through_sparse_override() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let ctrl = v.attach_fake();
        let (w0, c0) = (v.w, v.c);
        let _ = v.insert_live_view(w0, c0);
        v.s.source_decommitted_in(c0, TILE);
        let snap = ready_snapshot_for(Vec::new());
        let worker = v.into_worker_opts(snap, true, 25);

        let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert_ne!(page, 0);
        crate::hle::kernelx::lazy::mark_sparse(page, TILE);

        let c_fail = ctrl.clone();
        let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
            start <= page && page < start + len && c_fail.drop_requests_total() == 0
        });
        let st_ov = Arc::clone(&worker.state);
        let co_ov = Arc::clone(&worker.coord);
        let _ov = set_reclaim_views_override(move |limit| reclaim_views_in(&st_ov, &co_ov, limit));

        std::ptr::write_volatile((page + 0x20) as *mut u32, 0x55AA_33CC);
        drop(_ov);
        drop(_fail);

        assert_eq!(ctrl.drop_requests_total(), 1, "lazy first touch must reclaim through sparse::reclaim_views");
        assert!(!crate::hle::kernelx::lazy::sparse_is_marked(page));
        assert_eq!(std::ptr::read_volatile((page + 0x20) as *const u32), 0x55AA_33CC);

        crate::hle::kernelx::lazy::unmark_sparse_all(page, TILE);
        VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
    }
}

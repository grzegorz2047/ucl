use super::*;

/// Pure worker wait policy and `PageViews::has_active_gone()` behavior when `stopped` is set.
#[test]
fn view_worker_wait_policy_matches_all_states() {
    assert_eq!(view_worker_wait(false, false, false, false, false), ViewWorkerWait::None);
    assert_eq!(view_worker_wait(false, false, false, false, true), ViewWorkerWait::Millis(100));
    assert_eq!(view_worker_wait(false, false, true, false, false), ViewWorkerWait::Millis(5));
    assert_eq!(view_worker_wait(false, false, false, true, false), ViewWorkerWait::Millis(5));
    assert_eq!(view_worker_wait(false, false, true, false, true), ViewWorkerWait::Millis(5));
    assert_eq!(view_worker_wait(false, true, false, false, false), ViewWorkerWait::Millis(1));
    assert_eq!(view_worker_wait(true, false, false, false, false), ViewWorkerWait::Millis(1));
    assert_eq!(view_worker_wait(true, false, true, true, true), ViewWorkerWait::Millis(1));

    unsafe {
        let dev = test_device();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let (maker, _ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
        let mut pv = PageViews::new(Box::new(maker));
        pv.stopped = true;
        // Unasked batch while `stopped == true`: `has_active_gone()` treats `gone` as empty.
        pv.gone.push_back(ViewBatch::new(
            vec![(0x10000, View { c: 0x20000, at: 0x30000, shown: super::super::super::page_view::ViewRef { offset: 0x10000, id: 1 }, refusals: 0, epoch: 1 })],
            1,
            0,
            Behind::new((fence.clone(), 1), None),
            std::time::Instant::now(),
        ));
        assert!(!pv.has_active_gone(), "stopped state with only unasked batches must treat gone as empty");
        assert_eq!(
            view_worker_wait(false, false, false, pv.has_active_gone(), false),
            ViewWorkerWait::None
        );
        // Already-asked batch while `stopped == true`: still active so it can finish dropping.
        pv.gone[0].behind.asked = true;
        assert!(pv.has_active_gone());
        pv.gone[0].behind.failed = true;
        assert!(!pv.has_active_gone());
    }
}

/// Background drop worker, two-stage reclaim, `vram::reclaim_under_pressure_for`, idle/timeout
/// bounds, and `AWAY`-held safety without submits.
#[test]
fn views_decommits_reclaims_two_stages_vram_pressure_and_away_safety() {
    use std::sync::atomic::Ordering as AOrd;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        // 1) 256 whole decommits with 0 submits -> worker drops all 256.
        {
            let Some(mut v) = Views::new(260) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            for i in 0..256usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, 256 * TILE);
            assert_eq!(v.s.page_views.as_ref().unwrap().leaving.len(), 256);
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker(snap);
            worker.wake();
            worker.wait_until(
                |s| {
                    let pv = s.page_views.as_ref().unwrap();
                    pv.live.is_empty() && pv.leaving.is_empty() && pv.gone.is_empty()
                },
                "256 decommitted views should all drop with 0 submits",
            );
            assert_eq!(ctrl.drop_requests_total(), 256);
            assert_eq!(ctrl.info().held_bytes, 0);
        }

        // 2) 64 moved views + 64 decommitted views, 0 submits, commit hook wanting drops ->
        //    stage 1 unmaps and drops ONLY the 64 decommitted views; moved views stay untouched.
        {
            let Some(mut v) = Views::new(192) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            for i in 0..128usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            for i in 0..64usize {
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (128 + i) * TILE, true);
            }
            v.s.source_decommitted_in(c0 + 64 * TILE, 64 * TILE);
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            // Hold off normal background rounds and raise the stage-2 delay so this test does
            // not race with background drops or slow GPU marks.
            let worker = v.into_worker_opts(snap, true, 5000);

            let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);
            let _err_lim = crate::hle::kernelx::lazy::set_reclaim_error_limit_for_test(Duration::from_secs(5));
            let c_fail = ctrl.clone();
            let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                start <= page && page < start + len && c_fail.drop_requests_total() == 0
            });
            let saw_limit_us = Arc::new(AtomicU64::new(0));
            let sl_cb = Arc::clone(&saw_limit_us);
            let st_rec = Arc::clone(&worker.state);
            let co_rec = Arc::clone(&worker.coord);
            let _ov = set_reclaim_views_override(move |limit| {
                sl_cb.store(limit.as_micros() as u64, AOrd::Release);
                reclaim_views_in(&st_rec, &co_rec, limit)
            });
            assert_eq!(crate::hle::kernelx::lazy::commit_or_reclaim_then_ballast(page, TILE), None);
            drop(_ov);
            drop(_fail);
            drop(_err_lim);
            VirtualFree(page as *mut c_void, 0, MEM_RELEASE);

            let seen_us = saw_limit_us.load(AOrd::Acquire);
            assert!(
                seen_us > 0 && seen_us <= 5_000_000,
                "reclaim_views_for_commit must pass 0 < limit <= configured error limit to sparse::reclaim_views (saw {seen_us} us)"
            );
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert!(pv.gone.is_empty(), "stage-1 decommitted batch should finish dropping");
            assert_eq!(pv.counts.unmap_tiles, 64, "only the 64 decommitted tiles may be unmapped");
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0, "stage 2 must not run");
            assert_eq!(pv.leaving.len(), 64, "moved views must remain in leaving");
            assert_eq!(pv.again.len(), 64, "moved views must remain in again");
            assert!(pv.emptied.is_empty());
            assert_eq!(ctrl.drop_requests_total(), 64);
        }

        // 3) 1000 moved views, 0 submits, commit hook wanting all 1000 drops -> stage 2
        //    unmaps into `emptied` and drops across multiple MAX_BATCH passes until commit
        //    works, then the worker re-shows all 1000 moved views with 0 submits.
        {
            let Some(mut v) = Views::new(1004) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let c_alt = VirtualAlloc(std::ptr::null(), 1000 * TILE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(c_alt, 0);
            for i in 0..1000usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c_alt + i * TILE, true);
            }
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker(snap);

            let page = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(page, 0);
            let _err_lim = crate::hle::kernelx::lazy::set_reclaim_error_limit_for_test(Duration::from_secs(2));
            let c_fail = ctrl.clone();
            let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                start <= page && page < start + len && c_fail.drop_requests_total() < 1000
            });
            let saw_limit_us = Arc::new(AtomicU64::new(0));
            let sl_cb = Arc::clone(&saw_limit_us);
            let st_rec = Arc::clone(&worker.state);
            let co_rec = Arc::clone(&worker.coord);
            let _ov = set_reclaim_views_override(move |limit| {
                sl_cb.store(limit.as_micros() as u64, AOrd::Release);
                reclaim_views_in(&st_rec, &co_rec, Duration::from_millis(500))
            });
            assert_eq!(crate::hle::kernelx::lazy::commit_or_reclaim_then_ballast(page, TILE), None);
            drop(_ov);
            drop(_fail);
            drop(_err_lim);
            VirtualFree(page as *mut c_void, 0, MEM_RELEASE);

            let seen_us = saw_limit_us.load(AOrd::Acquire);
            assert!(
                seen_us > 0 && seen_us <= 2_000_000,
                "reclaim_views_for_commit must pass 0 < limit <= configured error limit to sparse::reclaim_views (saw {seen_us} us)"
            );
            assert_eq!(ctrl.drop_requests_total(), 1000);
            worker.wait_until(
                |s| {
                    let pv = s.page_views.as_ref().unwrap();
                    pv.live.len() == 1000 && pv.emptied.is_empty() && pv.again.is_empty() && pv.gone.is_empty()
                },
                "worker must re-show all 1000 moved views into live with 0 submits",
            );
            {
                let g = worker.state.lock().unwrap();
                let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 1000);
                assert_eq!(pv.counts.reshown_by_worker, 1000);
                assert!(pv.leaving.is_empty() && pv.gone.is_empty() && pv.emptied.is_empty() && pv.again.is_empty());
                assert_eq!(pv.live.len(), 1000);
                for i in 0..1000usize {
                    assert_eq!(pv.live[&(w0 + i * TILE)].c, c_alt + i * TILE);
                }
            }
            assert_eq!(ctrl.info().held_bytes, (1000 * TILE) as u64);
            drop(worker);
            VirtualFree(c_alt as *mut c_void, 0, MEM_RELEASE);
        }

        // 4) 64 moved views, 0 submits, `vram::reclaim_under_pressure_for` -> stage 2 unmaps
        //    into `emptied`, drops all 64 old pages, and the worker re-shows all 64 once
        //    settled with 0 submits.
        {
            let Some(mut v) = Views::new(132) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(64, 64);
            let (w0, c0) = (v.w, v.c);
            for i in 0..64usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (64 + i) * TILE, true);
            }
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker(snap);

            let saw_limit = Arc::new(AtomicU64::new(0));
            let sl_cb = Arc::clone(&saw_limit);
            let st_ov = Arc::clone(&worker.state);
            let co_ov = Arc::clone(&worker.coord);
            let _ov = set_reclaim_views_override(move |limit| {
                sl_cb.store(limit.as_millis() as u64, AOrd::Release);
                reclaim_views_in(&st_ov, &co_ov, limit)
            });
            super::super::super::vram::reclaim_under_pressure_for(worker.dev.as_raw());
            drop(_ov);

            assert_eq!(saw_limit.load(AOrd::Acquire), 100, "vram reclaim must request 100 ms");
            worker.wait_until(
                |s| {
                    let pv = s.page_views.as_ref().unwrap();
                    pv.gone.is_empty() && pv.live.len() == 64 && pv.emptied.is_empty() && pv.again.is_empty()
                },
                "vram pressure reclaim must drop all 64 old views and worker must re-show all 64 with 0 submits",
            );
            assert_eq!(ctrl.drop_requests_total(), 64);
            assert_eq!(ctrl.info().held_bytes, (64 * TILE) as u64);
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 64);
            assert_eq!(pv.counts.reshown_by_worker, 64);
            assert!(pv.emptied.is_empty() && pv.again.is_empty());
        }

        // 5) `reclaim_views_in`: nothing to give back returns at once; never-finishing queue
        //    returns false at limit (< 400 ms hard cap); `AWAY` held + finished batch returns
        //    true; holding `STATE` past 400 ms triggers the hard cap.
        {
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker_opts(snap, true, 25);

            let t0 = Instant::now();
            assert!(!worker.reclaim(Duration::from_secs(2)));
            assert!(t0.elapsed() < Duration::from_secs(1), "empty reclaim waited {:?}", t0.elapsed());

            // Gate title queue so batch cannot complete within 100 ms.
            let gate: ID3D12Fence = worker.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            worker.title.Wait(&gate, 1).expect("gate title");
            {
                let mut g = worker.state.lock().unwrap();
                let s = g.as_mut().unwrap();
                let at = worker.buf.GetGPUVirtualAddress();
                let mut offs = Vec::new();
                s.page_views
                    .as_mut()
                    .unwrap()
                    .maker
                    .map(&[super::super::super::page_view::MapReq { cpu: c0, at, bytes: TILE }], &mut offs)
                    .unwrap();
                s.link_mirror(w0, c0);
                let ep0 = s.mirror_link_epoch.get(&w0).copied().unwrap_or(0);
                s.page_views.as_mut().unwrap().live.insert(w0, View { c: c0, at, shown: offs[0], refusals: 0, epoch: ep0 });
                s.source_decommitted_in(c0, TILE);
                assert_eq!(s.flush_views(), 1);
            }
            let t1 = Instant::now();
            assert!(!worker.reclaim(Duration::from_millis(100)));
            let elapsed = t1.elapsed();
            assert!(
                elapsed >= Duration::from_millis(75) && elapsed < Duration::from_millis(300),
                "never-finishing queue reclaim should stop near 100 ms (clearly under 400 ms cap), took {elapsed:?}"
            );
            assert_eq!(ctrl.drop_requests_total(), 0);

            // Signal gate inside `with_away_held` (with `only_on_request` holding off normal
            // rounds) so reclaim runs while AWAY is held and cannot race a background poll.
            let ok = crate::hle::kernelx::with_away_held(|| {
                gate.Signal(1).expect("signal gate");
                worker.reclaim(Duration::from_millis(500))
            });
            assert!(ok, "reclaim_views_in must succeed while AWAY is held (worker never takes AWAY)");
            assert_eq!(ctrl.drop_requests_total(), 1);

            // Hard cap (400 ms): helper holds STATE until reclaim returns (safety cap 5 s).
            let (locked_tx, locked_rx) = std::sync::mpsc::channel();
            let (rel_tx, rel_rx) = std::sync::mpsc::channel();
            let st_hold = Arc::clone(&worker.state);
            let holder = std::thread::spawn(move || {
                let _g = st_hold.lock().unwrap();
                let _ = locked_tx.send(());
                let _ = rel_rx.recv_timeout(Duration::from_secs(5));
            });
            locked_rx.recv().unwrap();
            let t_cap = Instant::now();
            let cap_ok = worker.reclaim(Duration::from_millis(100));
            let cap_elapsed = t_cap.elapsed();
            let _ = rel_tx.send(());
            holder.join().unwrap();
            assert!(!cap_ok, "reclaim with STATE held past hard cap must return false");
            assert!(
                cap_elapsed >= Duration::from_millis(350) && cap_elapsed < Duration::from_secs(2),
                "400 ms hard cap should expire around 400 ms (well under 5 s safety), took {cap_elapsed:?}"
            );
        }
    }
}

/// Direct `view_drop_worker_round` regression: once a round drops views, open waiter counts
/// are cleared immediately so a subsequent round before the waking caller runs does not enter
/// stage 2 and blank good moved views in `again`.
#[test]
fn view_drop_worker_round_clears_served_waiters_so_next_round_skips_stage2() {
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

        // w0: finished decommitted batch ready to drop on the first round.
        let _ = v.insert_live_view(w0, c0);
        v.s.source_decommitted_in(c0, TILE);
        assert_eq!(v.s.flush_views(), 1);
        assert!(v.s.wait_for(v.s.value));

        // w1: moved view sitting in `leaving` + `again`.
        let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
        v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

        let md = std::mem::ManuallyDrop::new(v);
        let (s, dev, buf, title, w_base, c_base) = (
            std::ptr::read(&md.s),
            std::ptr::read(&md.dev),
            std::ptr::read(&md.buf),
            std::ptr::read(&md.title),
            md.w,
            md.c,
        );
        struct Cleanup(ID3D12Device, ID3D12Resource, ID3D12CommandQueue, usize, usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                use windows_sys::Win32::System::Memory::MEM_RELEASE;
                let _ = (&self.0, &self.1);
                unsafe {
                    super::super::super::queue_submit::release(self.2.as_raw() as usize, || 0);
                    crate::hle::kernelx::mirrors::released(self.4);
                    crate::hle::kernelx::mirrors::released(self.3);
                    VirtualFree(self.4 as *mut c_void, 0, MEM_RELEASE);
                    VirtualFree(self.3 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup(dev, buf, title, w_base, c_base);
        let state_lock = Mutex::new(Some(s));
        let coord = ViewDropCoord::new();
        {
            let mut st = coord.mu.lock().unwrap();
            st.waiters = 1;
            st.allow_stage2_waiters = 1;
        }

        let mut stage1_started = None;
        let mut rounds = 0usize;
        while ctrl.drop_requests_total() == 0 {
            let _ = view_drop_worker_round(&state_lock, &coord, &mut stage1_started);
            rounds += 1;
            assert!(rounds < 10, "expected drop within a few worker rounds");
        }
        {
            let st = coord.mu.lock().unwrap();
            assert_eq!(st.waiters, 0, "served request must clear waiters under coord.mu");
            assert_eq!(st.allow_stage2_waiters, 0, "served request must clear allow_stage2_waiters");
        }

        // Call one more round without any caller having awakened or run: stage 2 must NOT run.
        let _ = view_drop_worker_round(&state_lock, &coord, &mut stage1_started);
        {
            let mut g = state_lock.lock().unwrap();
            let s = g.as_mut().unwrap();
            let pv = s.page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&(w0 + TILE)), "moved view must stay in leaving");
            assert!(pv.again.contains(&(w0 + TILE)), "moved view must stay in again");
            assert!(pv.emptied.is_empty(), "served request must not blank good views into emptied");
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
            s.wait_for(s.value);
        }
        drop(state_lock.lock().unwrap().take());
    }
}

/// Direct tests of real `State::reclaim_views_under_state` (no hook): time limit on a marked
/// batch, delayed mark recovery, immediate stage 2 on `again`, lease suppression of stage 2,
/// short blocked grace on a busy foreign lease and on a `Pending` snapshot (no 2 s stall,
/// `again` untouched), re-entrant caller-held lease with a fresh unmap, and `stopped`.
#[test]
fn reclaim_views_under_state_waits_for_marks_handles_leases_blocked_grace_and_stage2() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};

    unsafe {
        // (a) Marked batch behind closed gate (safety timer 5 s), limit 80 ms -> false near limit.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            let g_safety = gate.clone();
            let (cancel_tx, cancel_rx) = mpsc::channel();
            let safety = std::thread::spawn(move || {
                if cancel_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                    let _ = g_safety.Signal(1);
                }
            });

            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            {
                let b = v.s.page_views.as_mut().unwrap().gone.back_mut().unwrap();
                b.behind.asked = true;
                b.behind.marks.push((gate.clone(), 1));
            }

            let t0 = Instant::now();
            let ok = v.s.reclaim_views_under_state(Duration::from_millis(80));
            let elapsed = t0.elapsed();
            let _ = cancel_tx.send(());
            let _ = gate.Signal(1);
            safety.join().unwrap();

            assert!(!ok, "closed gate must time out at limit");
            assert!(
                elapsed >= Duration::from_millis(70) && elapsed < Duration::from_secs(2),
                "expected ~80 ms timeout, took {elapsed:?}"
            );
            assert_eq!(ctrl.drop_requests_total(), 0);
            assert_eq!(v.s.page_views.as_ref().unwrap().gone.len(), 1);
        }

        // (b) Marked batch whose fence completes after ~50 ms -> still returns true.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            {
                let b = v.s.page_views.as_mut().unwrap().gone.back_mut().unwrap();
                b.behind.asked = true;
                b.behind.marks.push((gate.clone(), 1));
            }
            let g_sig = gate.clone();
            let opener = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                let _ = g_sig.Signal(1);
            });
            assert!(v.s.reclaim_views_under_state(Duration::from_secs(2)));
            opener.join().unwrap();
            assert_eq!(ctrl.drop_requests_total(), 1);
        }

        // (c) Only a moved view (`leaving` + `again`), no lease -> stage 2 runs immediately.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c0 + TILE, true);
            assert!(v.s.reclaim_views_under_state(Duration::from_secs(2)));
            assert_eq!(ctrl.drop_requests_total(), 1);
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.again.contains(&w0));
            assert!(pv.emptied.contains(&w0));
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 1);
        }

        // (d) Only a moved view inside `queue_submit::with` -> returns false at once, `again` untouched.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let title_raw = v.title.as_raw() as usize;
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c0 + TILE, true);

            let (ok, elapsed) = super::super::super::queue_submit::with(title_raw, || {
                let t0 = Instant::now();
                let ok = v.s.reclaim_views_under_state(Duration::from_secs(2));
                (ok, t0.elapsed())
            });
            assert!(!ok, "held lease must suppress stage 2");
            assert!(elapsed < Duration::from_secs(1), "waited {elapsed:?}");
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&w0));
            assert!(pv.again.contains(&w0));
            assert!(pv.emptied.is_empty());
            assert_eq!(pv.counts.unmap_calls, 0);
            super::super::super::queue_submit::release(title_raw, || 0);
        }

        // (e) Another thread holds title queue lease across the call, finished unmap + moved
        //     view, 2 s limit -> returns false after short blocked grace, `again` untouched.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let title = v.title.clone();
            let title_raw = title.as_raw() as usize;
            let _snap = set_test_completion_snapshot({
                let tq = title.clone();
                move || super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                }
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            let (held_tx, held_rx) = mpsc::channel();
            let (rel_tx, rel_rx) = mpsc::channel();
            let holder = std::thread::spawn(move || {
                super::super::super::queue_submit::with(title_raw, || {
                    held_tx.send(()).unwrap();
                    let _ = rel_rx.recv_timeout(Duration::from_secs(5));
                });
            });
            held_rx.recv().unwrap();

            let t0 = Instant::now();
            let ok = v.s.reclaim_views_under_state(Duration::from_secs(2));
            let elapsed = t0.elapsed();
            let _ = rel_tx.send(());
            holder.join().unwrap();

            assert!(!ok, "busy foreign lease must not drop");
            assert!(elapsed < Duration::from_secs(1), "busy foreign lease stalled for {elapsed:?}");
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&(w0 + TILE)), "stage 2 must not fire because of a blocked batch");
            assert!(pv.emptied.is_empty());
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
            super::super::super::queue_submit::release(title_raw, || 0);
        }

        // (f) Snapshot always `Pending`, finished unmap + moved view, 2 s limit -> returns
        //     false well before 2 s and leaves `again` untouched.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Pending);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            let t0 = Instant::now();
            let ok = v.s.reclaim_views_under_state(Duration::from_secs(2));
            let elapsed = t0.elapsed();
            assert!(!ok);
            assert!(elapsed < Duration::from_secs(1), "Pending snapshot stalled for {elapsed:?}");
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&(w0 + TILE)));
            assert!(pv.emptied.is_empty());
        }

        // (g) Caller holds the lease of the only active title queue while calling `copy_back`
        //     with a retired view in `leaving` and the sparse queue briefly held (~15 ms):
        //     in-place reclaim waits for the sparse fence, marks its own queue re-entrantly,
        //     and drops the view without spending ballast.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let title = v.title.clone();
            let title_raw = title.as_raw() as usize;
            let _snap = set_test_completion_snapshot({
                let tq = title.clone();
                move || super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                }
            });

            let sparse_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("sparse gate");
            let _unblock = SignalOnDrop(sparse_gate.clone(), 1);
            v.s.queue.Wait(&sparse_gate, 1).expect("gate sparse");
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);

            let base = VirtualAlloc(std::ptr::null(), TILE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            crate::hle::kernelx::lazy::mark_sparse(base, TILE);
            let mut e = TileEntry::with_holes((0, 0), 0);
            e.gen = 1;
            v.s.mapped.insert(base, e);

            let c_fail = ctrl.clone();
            let _fail = crate::hle::kernelx::lazy::set_commit_fail_hook(move |start, len| {
                start <= base && base < start + len && c_fail.drop_requests_total() == 0
            });
            let g_sig = sparse_gate.clone();
            let opener = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(15));
                let _ = g_sig.Signal(1);
            });

            let mut data = [0x4Au8; 64];
            super::super::super::queue_submit::with(title_raw, || {
                v.s.copy_back(data.as_mut_ptr(), base + 16, 0, data.len(), 1, true);
            });
            opener.join().unwrap();
            drop(_fail);
            assert_eq!(ctrl.drop_requests_total(), 1, "re-entrant lease holder must wait for unmap and drop");
            assert_eq!(std::slice::from_raw_parts((base + 16) as *const u8, 64), &data[..]);

            crate::hle::kernelx::lazy::unmark_sparse_all(base, TILE);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
            super::super::super::queue_submit::release(title_raw, || 0);
        }

        // (h) `stopped == true` with only an unmarked batch -> returns false at once.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            v.s.page_views.as_mut().unwrap().stopped = true;
            let t0 = Instant::now();
            assert!(!v.s.reclaim_views_under_state(Duration::from_secs(2)));
            assert!(t0.elapsed() < Duration::from_secs(1));
        }

        // (i) Blocked grace recovery: snapshot answers `Pending` on call 1 and `Ready` from
        //     call 2 on, with one finished unmap -> returns true and drops the view instead of
        //     giving up immediately as a zero grace would.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let snap_n = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let sn = Arc::clone(&snap_n);
            let _snap = set_test_completion_snapshot(move || {
                if sn.fetch_add(1, Ordering::AcqRel) == 0 {
                    super::super::super::present::QueueCompletionTry::Pending
                } else {
                    super::super::super::present::QueueCompletionTry::Ready {
                        active: Vec::new(),
                        retiring: Vec::new(),
                    }
                }
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            assert!(
                v.s.reclaim_views_under_state(Duration::from_secs(2)),
                "brief Pending snapshot must recover within blocked grace"
            );
            assert_eq!(ctrl.drop_requests_total(), 1);
            assert!(snap_n.load(Ordering::Acquire) >= 2);
        }

        // (j) Delayed stage 2: a marked batch stuck behind a closed gate plus a moved view in
        //     `leaving` + `again`, 2 s limit -> waits past the 25 ms stage-2 delay, then runs
        //     stage 2 and drops the moved view (`good_views_unmapped_by_reclaim == 1`).
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("stage2 gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            let g_safety = gate.clone();
            let (cancel_tx, cancel_rx) = mpsc::channel();
            let safety = std::thread::spawn(move || {
                if cancel_rx.recv_timeout(Duration::from_secs(5)).is_err() {
                    let _ = g_safety.Signal(1);
                }
            });

            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            {
                let b = v.s.page_views.as_mut().unwrap().gone.back_mut().unwrap();
                b.behind.asked = true;
                b.behind.marks.push((gate.clone(), 1));
            }
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            let ok = v.s.reclaim_views_under_state(Duration::from_secs(2));
            let _ = cancel_tx.send(());
            let _ = gate.Signal(1);
            safety.join().unwrap();

            assert!(ok, "marked batch stuck behind closed gate must trigger stage 2 after delay");
            assert_eq!(ctrl.drop_requests_total(), 1);
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 1);
            assert!(pv.emptied.contains(&(w0 + TILE)));
        }
    }
}

/// Reclaim robustness checks:
/// 1. Transient DROP error pause still counts as work that can progress (worker & under-STATE),
///    preserving `again` views.
/// 2. Maker-wide `drop_retry_at` prevents a multi-batch backlog (8 x 256 views) from hitting
///    the 8-failure stop limit across rapid passes during a short error.
/// 3. Worker re-reads `waiters` / `allow_stage2_waiters` after acquiring `STATE`, so a caller
///    that gave up while `STATE` was held does not trigger stage 2.
/// 4. Under-`STATE` reclaim returns false immediately without stage 2 when the sparse fence
///    reports device loss (`u64::MAX`).
/// 5. `unmap_views` retries a single failed `signal()` once, and a later good signal settles a
///    double-failed unmap whose batch recorded `self.value` rather than `u64::MAX`.
#[test]
fn reclaim_drop_backoff_worker_reread_and_lost_device_or_signal_retry() {
    use std::time::{Duration, Instant};

    struct ResetSignalFail;
    impl Drop for ResetSignalFail {
        fn drop(&mut self) {
            FAIL_NEXT_SIGNALS.with(|c| c.set(0));
        }
    }

    unsafe {
        // 1) Transient DROP error (10 ms pause) with a 2 s request and an `again` view:
        //    both worker reclaim and under-STATE reclaim wait out the pause, drop the finished
        //    batch, return true, and leave the `again` view untouched.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            ctrl.set_fail_next_drops(1, -1073741823);
            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker_opts(snap, true, 5000);
            assert!(
                reclaim_views_in(&worker.state, &worker.coord, Duration::from_secs(2)),
                "worker reclaim must wait out the short DROP pause and succeed"
            );
            assert_eq!(ctrl.drop_calls(), 2, "one failed DROP call + one succeeded DROP call");
            assert_eq!(ctrl.drop_requests_total(), 1, "one succeeded DROP request");
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert!(pv.gone.is_empty());
            assert!(pv.leaving.contains_key(&(w0 + TILE)));
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
        }
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            ctrl.set_fail_next_drops(1, -1073741823);
            assert!(
                v.s.reclaim_views_under_state(Duration::from_secs(2)),
                "under-STATE reclaim must wait out the short DROP pause and succeed"
            );
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.gone.is_empty());
            assert!(pv.leaving.contains_key(&(w0 + TILE)));
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
        }

        // 1b) A view that Wine refused and that is asked again only after the limit: under-STATE
        //     reclaim does not wait for it, still drops a ready one, and leaves it its id.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let (_, off0) = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            ctrl.set_force_refuse_next_drops(1);
            assert_eq!(v.s.views_pass(), 0);
            v.s.page_views.as_mut().unwrap().gone[0].retry_at = Some(Instant::now() + Duration::from_secs(60));
            let calls = ctrl.drop_calls();
            let t0 = Instant::now();
            assert!(!v.s.reclaim_views_under_state(Duration::from_secs(5)));
            assert!(t0.elapsed() < Duration::from_secs(2), "must not wait for a retry past the limit");
            assert_eq!(ctrl.drop_calls(), calls);

            let (_, off1) = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.source_decommitted_in(c0 + TILE, TILE);
            assert!(v.s.reclaim_views_under_state(Duration::from_secs(5)));
            assert_eq!((ctrl.count_of(off0), ctrl.count_of(off1)), (1, 0));

            v.s.page_views.as_mut().unwrap().gone[0].retry_at = None;
            assert_eq!(v.s.views_pass(), 1);
            assert_eq!(ctrl.count_of(off0), 0);
        }

        // 2) Single batch of 8 * MAX_BATCH (2048) views with 3 transient DROP failures:
        //    maker-wide `drop_retry_at` holds back subsequent passes during the pause so
        //    `stopped` stays false and all 2048 views drop once the errors clear.
        {
            const N: usize = 8 * super::super::super::page_view::MAX_BATCH;
            let Some(mut v) = Views::new(N + 4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            for i in 0..N {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, N * TILE);
            assert_eq!(v.s.flush_views(), N);
            assert!(v.s.wait_for(v.s.value));

            ctrl.set_fail_next_drops(3, -1073741823);
            for err_n in 1..=3u32 {
                assert_eq!(v.s.views_pass(), 0);
                let calls_now = ctrl.drop_calls();
                {
                    let pv = v.s.page_views.as_mut().unwrap();
                    assert!(!pv.stopped, "maker-wide pause must not trip stopped on failure {err_n}");
                    assert_eq!(pv.drop_err_streak, err_n);
                    assert!(pv.drop_retry_at.is_some());
                    pv.drop_retry_at = Some(Instant::now() + Duration::from_secs(60));
                }
                // Repeated passes during the pause must NOT call DROP on the remaining 7 chunks.
                for _ in 0..10 {
                    assert_eq!(v.s.views_pass(), 0);
                }
                assert_eq!(ctrl.drop_calls(), calls_now, "no DROP call allowed while drop_retry_at is active");
                assert!(!v.s.page_views.as_ref().unwrap().stopped);
                v.s.page_views.as_mut().unwrap().drop_retry_at = None;
            }
            let mut total_dropped = 0usize;
            while total_dropped < N {
                let d = v.s.views_pass();
                assert!(d > 0, "expected drop progress after errors cleared");
                total_dropped += d;
            }
            assert_eq!(total_dropped, N);
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(!pv.stopped);
            assert!(pv.gone.is_empty());
            assert_eq!(pv.drop_err_streak, 0);
            assert!(pv.drop_retry_at.is_none());
            assert_eq!(ctrl.info().held_bytes, 0);
        }

        // 3) Worker reads open request counts again after acquiring `STATE`: hold `STATE` while
        //    a short-cap request posts and times out (waiters back to 0), then release `STATE`.
        //    `again` view must remain untouched and `good_views_unmapped_by_reclaim == 0`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c0 + TILE, true);

            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker_opts(snap, true, 0);

            let st_guard = worker.state.lock().unwrap();
            let acq0 = worker.coord.mu.lock().unwrap().state_acquired_seq;
            let req0 = worker.coord.request_read_seq.load(Ordering::Acquire);
            let t_req = Instant::now();
            loop {
                let (helped, _) = reclaim_views_in_capped(
                    &worker.state,
                    &worker.coord,
                    Duration::from_millis(20),
                    Duration::from_millis(25),
                );
                assert!(!helped, "request must time out while STATE is held");
                assert_eq!(worker.coord.mu.lock().unwrap().waiters, 0);
                if worker.coord.request_read_seq.load(Ordering::Acquire) > req0 {
                    break;
                }
                assert!(
                    t_req.elapsed() < Duration::from_secs(5),
                    "worker round did not observe has_request while STATE was held"
                );
            }
            drop(st_guard);

            // Wait for the blocked worker round to acquire `STATE` and finish.
            let t0 = Instant::now();
            while worker.coord.mu.lock().unwrap().state_acquired_seq == acq0 {
                assert!(t0.elapsed() < Duration::from_secs(5), "worker round did not acquire STATE");
                std::thread::sleep(Duration::from_millis(1));
            }
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&w0), "cancelled request must not trigger stage 2");
            assert!(pv.again.contains(&w0));
            assert!(pv.emptied.is_empty());
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
        }

        // 4) Device loss (`sparse_done == u64::MAX`) inside `reclaim_views_under_state`: returns
        //    false immediately (< 1 s) and does not run stage 2 on `again` views.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            let lost: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("lost fence");
            lost.Signal(u64::MAX).expect("signal MAX");
            v.s.fence = lost;
            let t0 = Instant::now();
            let ok = v.s.reclaim_views_under_state(Duration::from_secs(2));
            let elapsed = t0.elapsed();
            assert!(!ok, "device loss must return false immediately");
            assert!(elapsed < Duration::from_secs(1), "device loss stalled for {elapsed:?}");
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.leaving.contains_key(&(w0 + TILE)), "device loss must not trigger stage 2");
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
        }

        // 5) Failed `signal()` in `unmap_views`:
        //    (a) Single failure -> `unmap_views` retries `signal()` once, batch reaches fence & drops.
        //    (b) Two failures -> batch still records `self.value` (not `u64::MAX`), and a later
        //        successful `signal()` reaches it so the batch is marked and dropped.
        {
            let _reset = ResetSignalFail;
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });

            // (a) Fail once -> `unmap_views` retries once and succeeds.
            let (_, off0) = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            let val_before = v.s.value;
            FAIL_NEXT_SIGNALS.with(|c| c.set(1));
            assert_eq!(v.s.flush_views(), 1);
            assert_eq!(v.s.value, val_before + 2, "unmap_views must retry signal() once on failure");
            assert!(v.s.wait_for(v.s.value));
            assert_eq!(v.s.views_pass(), 1, "retried signal must let batch drop");
            assert_eq!(ctrl.count_of(off0), 0);

            // (b) Fail twice -> both signals inside `unmap_views` fail, batch records `self.value`
            //     (never `u64::MAX`), stays unreached until a later good `signal()` settles it.
            let (_, off1) = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.source_decommitted_in(c0 + TILE, TILE);
            FAIL_NEXT_SIGNALS.with(|c| c.set(2));
            assert_eq!(v.s.flush_views(), 1);
            let recorded = v.s.page_views.as_ref().unwrap().gone.back().unwrap().unmapped;
            assert_eq!(recorded, v.s.value);
            assert_ne!(recorded, u64::MAX);
            assert_eq!(v.s.views_pass(), 0, "unreached failed signal must wait for a later signal");
            assert!(v.s.signal(), "later good signal must succeed");
            assert!(v.s.wait_for(v.s.value));
            assert_eq!(v.s.views_pass(), 1, "later good signal must settle and drop the batch");
            assert_eq!(ctrl.count_of(off1), 0);
        }
    }
}

/// Showing the first live view on global `STATE` wakes a parked `ucl-view-drops` worker so its
/// periodic queue-retirement check observes `QueueCompletionTry::Failed` and sets `stopped`
/// without any retire or reclaim.
#[test]
fn first_live_view_wakes_parked_global_worker_for_failed_registry() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    const CHILD: &str = "UCL_TEST_FIRST_LIVE_WAKE_CHILD";
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;

    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::page_view_reclaim::first_live_view_wakes_parked_global_worker_for_failed_registry",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_HEAP_WINDOWS", "1")
            .env("UCL_UMA_WINDOWS", "16")
            .env("UCL_COHERENT_MB", "512")
            .env("UCL_SPARSE_LAZY_WINDOWS", "0")
            .output()
            .expect("spawn first live wake child");
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        for line in out.lines().chain(err.lines()).filter(|l| l.starts_with("SKIPPED ")) {
            eprintln!("{line}");
        }
        assert!(
            output.status.success() && out.contains("1 passed"),
            "first live wake child failed (status={:?}):\n{out}\n{err}",
            output.status.code()
        );
        return;
    }

    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no UMA");
        };
        if !(0..u.shader_windows()).any(|k| u.is_view_window(k)) {
            return crate::gpu::recomp::runner::skip_test("no view windows");
        }
        let dev = test_device();
        if software(&dev) {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        let (maker, _ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
        *TEST_INIT_VIEW_MAKER.lock().unwrap() = Some(Box::new(maker));
        let bufs = init(&dev);
        assert!(!bufs.is_empty());
        assert!(GLOBAL_HAS_PAGE_VIEWS.load(Ordering::Acquire));

        // Wait until the global `ucl-view-drops` worker has parked on `ViewWorkerWait::None`.
        let coord = global_view_coord();
        let t_park = Instant::now();
        while coord.parked_seq.load(Ordering::Acquire) == 0 {
            assert!(t_park.elapsed() < Duration::from_secs(5), "global worker did not park on None");
            std::thread::sleep(Duration::from_millis(2));
        }

        let tq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        let sz = 39 * TILE;
        let cpu = crate::hle::kernelx::VirtualAlloc(std::ptr::null(), sz, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
        let gpu = crate::hle::kernelx::VirtualAlloc(
            std::ptr::null(),
            sz,
            MEM_RESERVE | MEM_64K_PAGES,
            PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS,
        ) as usize;
        assert!(cpu != 0 && gpu != 0 && u.is_view(gpu));
        assert!(!VirtualAlloc(cpu as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes(cpu as *mut u8, 0x42, TILE);

        // Switch snapshot to Failed and show one live view (NO retire, NO reclaim).
        GLOBAL_TEST_COMPLETION_SNAPSHOT_FAILED.store(true, Ordering::Release);
        map_mirror(gpu, TILE);
        assert_eq!(before_execute(&tq, &[], PAGE, None), PreparationOutcome::Ready);

        let t_stop = Instant::now();
        loop {
            let (stopped, failed) = {
                let g = STATE.lock().unwrap();
                let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                (pv.stopped, pv.counts.registry_failed)
            };
            if stopped {
                assert!(failed >= 1);
                break;
            }
            assert!(
                t_stop.elapsed() < Duration::from_secs(2),
                "first live view did not wake parked global worker to observe failed registry"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        GLOBAL_TEST_COMPLETION_SNAPSHOT_FAILED.store(false, Ordering::Release);

        let _ = crate::hle::kernelx::VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
        let _ = crate::hle::kernelx::VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        for (_, raw, _) in bufs {
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
    }
}

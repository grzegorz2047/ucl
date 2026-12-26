use super::*;

/// `views_pass` and `reclaim_views_in` under busy queue leases, caller-held lease, `Pending` /
/// `Failed` queue registry snapshots, a second D3D12 device in the snapshot, `STATE` held for
/// 200 ms, an in-flight title-queue list, and `u64::MAX` fence values.
#[test]
fn views_pass_leases_registry_pending_failed_other_device_state_delay_and_max_fence() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        // 1) Busy title queue lease on another thread -> `views_pass` returns at once; finishes
        //    once lease is released. Also checks in-flight list gate and `u64::MAX` fence.
        {
            let Some(mut v) = Views::new(8) else {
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

            let (_, off0) = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));

            // Gate title queue AFTER unmap has finished and BEFORE the first pass so marks
            // must cover work executed after the unmap, and register with the fake maker.
            let list_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("list gate");
            let _unblock_list = SignalOnDrop(list_gate.clone(), 1);
            title.Wait(&list_gate, 1).expect("gate title list");
            ctrl.note_drop_fence(off0, list_gate.clone(), 1);

            // Hold `title`'s lease on a helper thread.
            let (held_tx, held_rx) = mpsc::channel();
            let (rel_tx, rel_rx) = mpsc::channel();
            let holder = std::thread::spawn(move || {
                super::super::super::queue_submit::with(title_raw, || {
                    held_tx.send(()).unwrap();
                    rel_rx.recv().unwrap();
                });
            });
            held_rx.recv().unwrap();

            let t0 = Instant::now();
            assert_eq!(v.s.views_pass(), 0);
            assert!(t0.elapsed() < Duration::from_secs(1), "views_pass blocked on busy lease");
            assert_eq!(v.s.page_views.as_ref().unwrap().gone[0].behind.todo.len(), 1);

            rel_tx.send(()).unwrap();
            holder.join().unwrap();

            // Lease released: `views_pass` marks title queue, but DROP still waits for list_gate.
            assert_eq!(v.s.views_pass(), 0);
            assert!(v.s.page_views.as_ref().unwrap().gone[0].behind.todo.is_empty());
            assert_eq!(ctrl.drop_requests_total(), 0, "DROP must wait for in-flight title queue list");

            // Signal list_gate and wait for the title queue mark to complete.
            list_gate.Signal(1).expect("signal list gate");
            let t1 = Instant::now();
            while v.s.views_pass() == 0 {
                assert!(t1.elapsed() < Duration::from_secs(5), "DROP did not run after list gate signaled");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(ctrl.drop_requests_total(), 1);

            // `u64::MAX` target mark AND a fence whose completed value reads `u64::MAX` (device
            // loss) must never trigger DROP.
            let (_, off_max) = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retire_view(w0 + TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            {
                let pv = v.s.page_views.as_mut().unwrap();
                let b = pv.gone.back_mut().unwrap();
                b.behind.asked = true;
                b.behind.marks.push((v.s.fence.clone(), u64::MAX));
            }
            assert_eq!(v.s.views_pass(), 0, "u64::MAX target mark must never be treated as reached");
            assert_eq!(ctrl.count_of(off_max), 1);

            let lost: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("lost fence");
            lost.Signal(u64::MAX).expect("signal lost fence to MAX");
            assert_eq!(
                super::super::super::real::fence_completed(&lost),
                u64::MAX,
                "dedicated fence must read u64::MAX"
            );
            {
                let pv = v.s.page_views.as_mut().unwrap();
                let b = pv.gone.back_mut().unwrap();
                b.behind.marks.pop();
                b.behind.marks.push((lost, 1));
            }
            assert_eq!(v.s.views_pass(), 0, "fence reading u64::MAX must never trigger DROP");
            assert_eq!(ctrl.count_of(off_max), 1);
            {
                let pv = v.s.page_views.as_mut().unwrap();
                pv.gone.back_mut().unwrap().behind.marks.pop();
            }
            assert_eq!(v.s.views_pass(), 1, "removing the MAX fence mark must let the batch drop");
            assert_eq!(ctrl.count_of(off_max), 0);
            super::super::super::queue_submit::release(title_raw, || 0);
        }

        // 2) Calling thread holds a queue lease continuously across spawn, (a), batch push,
        //    and (b), with `only_on_request` holding off normal background rounds:
        //    (a) one unmarked batch + `again` leaving view -> `reclaim(2 s)` returns false fast,
        //        stage 2 NOT run.
        //    (b) add a second already-marked batch -> `reclaim(2 s)` returns true, stage 2 still
        //        NOT run.
        {
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let title_raw = v.title.as_raw() as usize;

            // w0: unmarked batch in `gone` (title queue needs signaling, which caller's lease blocks).
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));

            // w1: moved view in `leaving` + `again` (must NOT be unmapped by stage 2 under a lease).
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            let snap = ready_snapshot_for(vec![v.title.clone()]);
            super::super::super::queue_submit::with(title_raw, || {
                let worker = v.into_worker_opts(snap, true, 25);

                let t0 = Instant::now();
                let res_a = worker.reclaim(Duration::from_secs(2));
                let elapsed_a = t0.elapsed();
                assert!(!res_a, "lease holder with only unmarked batch must get false");
                assert!(elapsed_a < Duration::from_secs(1), "lease holder waited {elapsed_a:?}");
                {
                    let g = worker.state.lock().unwrap();
                    let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                    assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
                    assert!(pv.emptied.is_empty());
                }

                // Push a second ALREADY-marked batch while still holding the title lease.
                let done_fence: ID3D12Fence = worker.dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("done fence");
                {
                    let mut g = worker.state.lock().unwrap();
                    let s = g.as_mut().unwrap();
                    let w2 = w0 + 2 * TILE;
                    let c3 = c0 + 3 * TILE;
                    let at2 = worker.buf.GetGPUVirtualAddress() + (2 * TILE) as u64;
                    let mut offs = Vec::new();
                    s.page_views
                        .as_mut()
                        .unwrap()
                        .maker
                        .map(&[super::super::super::page_view::MapReq { cpu: c3, at: at2, bytes: TILE }], &mut offs)
                        .unwrap();
                    s.link_mirror(w2, c3);
                    let ep2 = s.mirror_link_epoch.get(&w2).copied().unwrap_or(0);
                    s.page_views.as_mut().unwrap().live.insert(w2, View { c: c3, at: at2, shown: offs[0], refusals: 0, epoch: ep2 });
                    s.source_decommitted_in(c3, TILE);
                    assert_eq!(s.flush_views(), 1);
                    assert!(s.wait_for(s.value));
                    let b = s.page_views.as_mut().unwrap().gone.back_mut().unwrap();
                    b.behind.asked = true;
                    b.behind.marks.push((done_fence, 1));
                }
                let res_b = worker.reclaim(Duration::from_secs(2));
                assert!(res_b, "lease holder with an already-marked finished batch must get true");
                assert_eq!(ctrl.drop_requests_total(), 1);
                {
                    let g = worker.state.lock().unwrap();
                    let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                    assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0, "stage 2 must still not run under lease");
                    assert!(pv.emptied.is_empty());
                }
            });
        }

        // 3) Snapshot `Pending` -> returns in time (~100 ms, clearly under 400 ms cap), batch
        //    stays; then `Ready` -> drops. Snapshot `Failed` -> sets `stopped`, returns false
        //    immediately without waiting.
        {
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));

            // Mode: 0 = Pending, 1 = Ready, 2 = Failed.
            let mode = Arc::new(AtomicU32::new(0));
            let m_cb = Arc::clone(&mode);
            let tq = v.title.clone();
            let snap: TestSnapshotFn = Arc::new(Mutex::new(Box::new(move || match m_cb.load(Ordering::Acquire) {
                0 => super::super::super::present::QueueCompletionTry::Pending,
                1 => super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                },
                _ => super::super::super::present::QueueCompletionTry::Failed,
            })));
            let worker = v.into_worker_opts(snap, true, 25);

            let t0 = Instant::now();
            assert!(!worker.reclaim(Duration::from_millis(100)));
            let elapsed = t0.elapsed();
            assert!(
                elapsed >= Duration::from_millis(75) && elapsed < Duration::from_millis(300),
                "Pending reclaim should stop near 100 ms (under 400 ms cap), took {elapsed:?}"
            );
            {
                let g = worker.state.lock().unwrap();
                let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                assert_eq!(pv.gone.len(), 1, "batch must stay in gone on Pending");
                assert!(pv.counts.registry_pending > 0);
                assert!(!pv.stopped);
            }

            // Switch to Ready: batch drops cleanly.
            mode.store(1, Ordering::Release);
            assert!(worker.reclaim(Duration::from_millis(500)));
            assert_eq!(ctrl.drop_requests_total(), 1);

            // Push another batch and switch snapshot to Failed while still holding STATE.
            {
                let mut g = worker.state.lock().unwrap();
                let s = g.as_mut().unwrap();
                let w1 = w0 + TILE;
                let c1 = c0 + TILE;
                let at1 = worker.buf.GetGPUVirtualAddress() + TILE as u64;
                let mut offs = Vec::new();
                s.page_views
                    .as_mut()
                    .unwrap()
                    .maker
                    .map(&[super::super::super::page_view::MapReq { cpu: c1, at: at1, bytes: TILE }], &mut offs)
                    .unwrap();
                s.link_mirror(w1, c1);
                let ep1 = s.mirror_link_epoch.get(&w1).copied().unwrap_or(0);
                s.page_views.as_mut().unwrap().live.insert(w1, View { c: c1, at: at1, shown: offs[0], refusals: 0, epoch: ep1 });
                s.source_decommitted_in(c1, TILE);
                assert_eq!(s.flush_views(), 1);
                assert!(s.wait_for(s.value));
                mode.store(2, Ordering::Release);
            }
            let t1 = Instant::now();
            assert!(!worker.reclaim(Duration::from_secs(2)));
            assert!(t1.elapsed() < Duration::from_secs(1), "Failed snapshot reclaim waited {:?}", t1.elapsed());
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert!(pv.stopped);
            assert_eq!(pv.counts.registry_failed, 1);
        }

        // 4) Queue of a second D3D12 device in snapshot -> retired view still drops.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            let mut other_dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(&warp, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0, &mut other_dev)
                .expect("second device");
            let other_dev = other_dev.expect("second device");
            if other_dev.as_raw() != v.dev.as_raw() {
                let other_q: ID3D12CommandQueue = other_dev
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("other_q");
                let _ = v.insert_live_view(w0, c0);
                v.s.source_decommitted_in(c0, TILE);
                assert_eq!(v.s.flush_views(), 1);
                assert!(v.s.wait_for(v.s.value));
                let snap = ready_snapshot_for(vec![other_q, v.title.clone()]);
                let worker = v.into_worker_opts(snap, true, 25);
                assert!(worker.reclaim(Duration::from_millis(500)));
                assert_eq!(ctrl.drop_requests_total(), 1);
            }
        }

        // 5) `STATE` held for 200 ms by another thread, finished batch in `gone`, 100 ms
        //    reclaim limit -> succeeds (100 ms counts from worker acquiring `STATE`).
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let at0 = v.gpu_va(w0);

            // Spawn worker with an empty state first so it parks instead of racing ahead and
            // dropping the batch before the holder thread locks `STATE`.
            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker(snap);
            let st_hold = Arc::clone(&worker.state);
            let (locked_tx, locked_rx) = mpsc::channel();
            let holder = std::thread::spawn(move || {
                let mut g = st_hold.lock().unwrap();
                let s = g.as_mut().unwrap();
                let mut offs = Vec::new();
                s.page_views
                    .as_mut()
                    .unwrap()
                    .maker
                    .map(&[super::super::super::page_view::MapReq { cpu: c0, at: at0, bytes: TILE }], &mut offs)
                    .unwrap();
                s.link_mirror(w0, c0);
                let ep0 = s.mirror_link_epoch.get(&w0).copied().unwrap_or(0);
                s.page_views.as_mut().unwrap().live.insert(w0, View { c: c0, at: at0, shown: offs[0], refusals: 0, epoch: ep0 });
                s.source_decommitted_in(c0, TILE);
                assert_eq!(s.flush_views(), 1);
                assert!(s.wait_for(s.value));
                locked_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(200));
            });
            locked_rx.recv().unwrap();

            let ok = worker.reclaim(Duration::from_millis(100));
            holder.join().unwrap();
            assert!(ok, "100 ms reclaim must count from worker acquiring STATE, not the 200 ms lock wait");
            assert_eq!(ctrl.drop_requests_total(), 1);
        }
    }
}

/// `views_pass` guard-address overlap / unsettled rules and multi-reference orphan counting.
#[test]
fn views_pass_drop_guard_address_and_refcount_rules() {
    use std::time::{Duration, Instant};

    unsafe {
        // 1) `w -> c`, retire + submit (batch 1, title queue held), `w -> c` again, retire
        //    (no submit -> in `leaving`), release title queue, pass -> batch 1 drops with
        //    the younger view still at the tile, count 1; then submit + pass -> batch 2 drops,
        //    count 0. Each drop names the tile's address.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c) = (v.w, v.c);
            let tq = v.title.clone();
            let _snap = set_test_completion_snapshot({
                let tq = tq.clone();
                move || super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                }
            });

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            tq.Wait(&gate, 1).expect("gate title");

            let (at, off) = v.insert_live_view(w, c);
            v.s.drop_mirror(w);
            v.submit(&[]);
            assert!(v.s.wait_for(v.s.value));
            assert_eq!(v.s.views_pass(), 0);

            // Show `c` at `w` again (same offset, refcount = 2), then retire with NO submit.
            let (at2, off2) = v.insert_live_view(w, c);
            assert_eq!((at2, off2), (at, off));
            assert_eq!(ctrl.count_of(off), 2);
            v.s.retire_view(w);

            // Release title queue -> batch 1 drops, count becomes 1.
            gate.Signal(1).expect("signal gate");
            let t0 = Instant::now();
            while v.s.views_pass() == 0 {
                assert!(t0.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let drops1 = ctrl.take_drops();
            assert_eq!(drops1.len(), 1);
            assert_eq!(drops1[0].0.guard_at, at, "every drop must name the tile's address");
            assert!(!drops1[0].1, "DROP must not be refused");
            assert_eq!(ctrl.count_of(off), 1);

            // Now submit (`flush_views`) and pass -> batch 2 drops, count 0.
            v.submit(&[]);
            assert!(v.s.wait_for(v.s.value));
            let t1 = Instant::now();
            while v.s.views_pass() == 0 {
                assert!(t1.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let drops2 = ctrl.take_drops();
            assert_eq!(drops2.len(), 1);
            assert_eq!(drops2[0].0.guard_at, at, "settled final view must pass guard_at == view.at");
            assert!(!drops2[0].1);
            assert_eq!(ctrl.count_of(off), 0);
            super::super::super::queue_submit::release(tq.as_raw() as usize, || 0);
        }

        // 2) Same as (1), except the 2nd unmap is sent with the sparse queue held: batch 1
        //    keeps the view at `w` (because `called[w]` is unsettled) but drops the ones at the
        //    settled tiles on both sides of it; once sparse queue is released, both views at `w` drop.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 3);
            let (w, c) = (v.w + TILE, v.c + TILE);
            let tq = v.title.clone();
            let _snap = set_test_completion_snapshot({
                let tq = tq.clone();
                move || super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                }
            });

            let title_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("title gate");
            let _unblock_t = SignalOnDrop(title_gate.clone(), 1);
            tq.Wait(&title_gate, 1).expect("gate title");

            let (at, off) = v.insert_live_view(w, c);
            let next = v.insert_live_view(w + TILE, c + TILE);
            let previous = v.insert_live_view(w - TILE, c - TILE);
            for tile in [w - TILE, w, w + TILE] {
                v.s.drop_mirror(tile);
            }
            v.submit(&[]);
            assert!(v.s.wait_for(v.s.value));
            assert_eq!(v.s.views_pass(), 0);

            // Show `w -> c` again, then gate the sparse queue and send the 2nd unmap.
            let (_, off2) = v.insert_live_view(w, c);
            assert_eq!(off2, off);
            let sparse_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("sparse gate");
            let _unblock_s = SignalOnDrop(sparse_gate.clone(), 1);
            v.s.queue.Wait(&sparse_gate, 1).expect("gate sparse");
            v.s.retire_view(w);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.page_views.as_ref().unwrap().live.is_empty());
            assert!(v.s.page_views.as_ref().unwrap().leaving.is_empty());

            // Release title queue while sparse_gate is still held -> only the settled tiles' views
            // drop, in one pass, and the one at `w` is not even asked for.
            title_gate.Signal(1).expect("signal title gate");
            let t0 = Instant::now();
            while v.s.views_pass() == 0 {
                assert!(t0.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let drops1 = ctrl.take_drops();
            let mut dropped: Vec<_> = drops1.iter().map(|(r, _)| (r.guard_at, r.view.offset)).collect();
            dropped.sort_unstable();
            assert_eq!(dropped, [previous, next]);
            assert!(drops1.iter().all(|(_, refused)| !refused));
            let calls = ctrl.drop_calls();
            assert_eq!(v.s.views_pass(), 0);
            assert_eq!((ctrl.drop_calls(), ctrl.count_of(off)), (calls, 2), "an unsettled tile must wait");

            // Release sparse_gate -> both views at `w` drop, each by its own id.
            sparse_gate.Signal(1).expect("signal sparse gate");
            assert!(v.s.wait_for(v.s.value));
            let t1 = Instant::now();
            while ctrl.count_of(off) != 0 {
                v.s.views_pass();
                assert!(t1.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let drops2 = ctrl.take_drops();
            assert_eq!(drops2.len(), 2);
            assert!(drops2.iter().all(|(r, refused)| r.guard_at == at && r.view.offset == off && !refused));
            assert_ne!(drops2[0].0.view.id, drops2[1].0.view.id);
            super::super::super::queue_submit::release(tq.as_raw() as usize, || 0);
        }

        // 3) `w -> c1`, retire, unmap (finished), `w -> c2` live (non-overlapping offset), pass ->
        //    maker receives `guard_at == at`, NOT 0.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c1, c2) = (v.w, v.c, v.c + TILE);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });

            let (at, off1) = v.insert_live_view(w, c1);
            v.s.drop_mirror(w);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            let (_, off2) = v.insert_live_view(w, c2);
            assert_ne!(off1, off2);

            assert_eq!(v.s.views_pass(), 1);
            let drops = ctrl.take_drops();
            assert_eq!(drops.len(), 1);
            assert_eq!(drops[0].0.view.offset, off1);
            assert_eq!(drops[0].0.guard_at, at, "non-overlapping live view must keep guard_at == view.at");
            assert!(!drops[0].1);
        }

        // 4) Same page shown and retired 3 times at `w` behind 3 sequential title-queue gates;
        //    `decommit_cpu` before the 3rd drop -> `held_bytes` and `orphaned_bytes` drop to 0
        //    on the exact 3rd drop.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            let tq = v.title.clone();
            let _snap = set_test_completion_snapshot({
                let tq = tq.clone();
                move || super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![tq.clone()],
                    retiring: Vec::new(),
                }
            });

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("seq gate");
            let _unblock = SignalOnDrop(gate.clone(), 3);

            let mut off = 0i64;
            for step in 1u64..=3 {
                tq.Wait(&gate, step).expect("gate step");
                let (_, o) = v.insert_live_view(w, c);
                off = o;
                v.s.drop_mirror(w);
                assert_eq!(v.s.flush_views(), 1);
                assert!(v.s.wait_for(v.s.value));
                assert_eq!(v.s.views_pass(), 0);
            }
            assert_eq!(v.s.page_views.as_ref().unwrap().gone.len(), 3);
            assert_eq!(ctrl.count_of(off), 3);

            // Decommit CPU page before any drop finishes: page becomes orphaned.
            ctrl.decommit_cpu(c);
            assert_eq!(ctrl.info().held_bytes, TILE as u64);
            assert_eq!(ctrl.info().orphaned_bytes, TILE as u64);

            // Release step 1 -> 1st drop accepted, still 2 remaining (still held & orphaned).
            gate.Signal(1).expect("signal 1");
            let t1 = Instant::now();
            while ctrl.drop_requests_total() < 1 {
                let _ = v.s.views_pass();
                assert!(t1.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(ctrl.count_of(off), 2);
            assert_eq!(ctrl.info().held_bytes, TILE as u64);
            assert_eq!(ctrl.info().orphaned_bytes, TILE as u64);

            // Release step 2 -> 2nd drop accepted, still 1 remaining (still held & orphaned).
            gate.Signal(2).expect("signal 2");
            let t2 = Instant::now();
            while ctrl.drop_requests_total() < 2 {
                let _ = v.s.views_pass();
                assert!(t2.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(ctrl.count_of(off), 1);
            assert_eq!(ctrl.info().held_bytes, TILE as u64);
            assert_eq!(ctrl.info().orphaned_bytes, TILE as u64);

            // Release step 3 -> exact 3rd drop frees held & orphaned bytes to 0.
            gate.Signal(3).expect("signal 3");
            let t3 = Instant::now();
            while ctrl.drop_requests_total() < 3 {
                let _ = v.s.views_pass();
                assert!(t3.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(ctrl.count_of(off), 0);
            assert_eq!(ctrl.info().held_bytes, 0);
            assert_eq!(ctrl.info().orphaned_bytes, 0);
            super::super::super::queue_submit::release(tq.as_raw() as usize, || 0);
        }
    }
}

/// Pure unit check for `fence_reached` and `PageViews::is_settled` with `u64::MAX` on either
/// side (device loss returns `u64::MAX` from `GetCompletedValue`).
#[test]
fn fence_reached_rejects_u64_max_on_either_side() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(u64::MAX, 5));
    assert!(!fence_reached(u64::MAX, u64::MAX));
    assert!(!fence_reached(5, u64::MAX));
    assert!(!fence_reached(4, 5));
    assert!(fence_reached(5, 5));
    assert!(fence_reached(6, 5));

    let (maker, _ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
    let mut pv = PageViews::new(Box::new(maker));
    pv.called.insert(0x10000, 5);
    assert!(!pv.is_settled(0x10000, u64::MAX));
    assert!(!pv.is_settled(0x10000, 4));
    assert!(pv.is_settled(0x10000, 5));
}

/// Title queues are marked ONLY after each batch's unmap finishes on the sparse queue
/// (tested both with a held batch alone and alongside a finished batch, plus `note_drop_fence`
/// on the fake), and an adopted queue's first submit paused right before `note_execute` holds
/// back DROP of a view retired meanwhile until its GPU work finishes.
#[test]
fn views_pass_marks_title_queues_only_after_unmap_and_waits_for_paused_first_submit() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    unsafe {
        // Part A: B alone behind sparse_gate -> snapshot hook NOT called at all; then A
        // (unmap finished) + B (still behind sparse_gate) -> snapshot hook called once,
        // A asked, B still unasked; late list queued AFTER unmap holds B until signaled.
        {
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let tq = v.title.clone();
            let snap_calls = Arc::new(AtomicUsize::new(0));
            let sc = Arc::clone(&snap_calls);
            let _snap = set_test_completion_snapshot({
                let tq = tq.clone();
                move || {
                    sc.fetch_add(1, Ordering::AcqRel);
                    super::super::super::present::QueueCompletionTry::Ready {
                        active: vec![tq.clone()],
                        retiring: Vec::new(),
                    }
                }
            });

            // 1) B alone while sparse queue is held behind `sparse_gate`: snapshot hook not called.
            let sparse_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("sparse gate");
            let _unblock_s = SignalOnDrop(sparse_gate.clone(), 1);
            v.s.queue.Wait(&sparse_gate, 1).expect("gate sparse");
            let (_, off_solo) = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert_eq!(v.s.views_pass(), 0);
            assert_eq!(snap_calls.load(Ordering::Acquire), 0, "unfinished unmap alone must not take snapshot");
            assert!(!v.s.page_views.as_ref().unwrap().gone[0].behind.asked);
            sparse_gate.Signal(1).expect("release solo sparse gate");
            assert!(v.s.wait_for(v.s.value));
            let t_solo = Instant::now();
            while ctrl.count_of(off_solo) > 0 {
                let _ = v.s.views_pass();
                assert!(t_solo.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }

            // 2) Two batches: A unmap finished (no pass yet), then gate sparse queue and flush B.
            let snap_before = snap_calls.load(Ordering::Acquire);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));

            let sparse_gate2: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("sparse gate 2");
            let _unblock_s2 = SignalOnDrop(sparse_gate2.clone(), 1);
            v.s.queue.Wait(&sparse_gate2, 1).expect("gate sparse 2");
            let (_, off_b) = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.source_decommitted_in(c0 + TILE, TILE);
            assert_eq!(v.s.flush_views(), 1);

            // One pass: snapshot taken once, A asked, B stays unasked with only its sparse mark.
            let _ = v.s.views_pass();
            assert_eq!(snap_calls.load(Ordering::Acquire), snap_before + 1);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                let batch_b = pv.gone.back().expect("batch B in gone");
                assert!(!batch_b.behind.asked, "held batch B must stay unasked while its unmap is behind sparse_gate");
                assert_eq!(batch_b.behind.marks.len(), 1, "unasked batch B must have only its sparse fence mark");
                if pv.gone.len() == 2 {
                    assert!(pv.gone[0].behind.asked, "finished batch A must be asked");
                }
            }

            // Queue a late list on `title` AFTER B's unmap was queued, and register its gate on fake.
            let late_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("late gate");
            let _unblock_l = SignalOnDrop(late_gate.clone(), 1);
            tq.Wait(&late_gate, 1).expect("queue late list");
            ctrl.note_drop_fence(off_b, late_gate.clone(), 1);

            // Release sparse_gate2 and wait for B's unmap: passes mark `title`, must NOT drop B.
            sparse_gate2.Signal(1).expect("release sparse gate 2");
            assert!(v.s.wait_for(v.s.value));
            let _ = v.s.views_pass();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                let batch_b = pv.gone.back().expect("batch B still waiting on late_gate");
                assert!(batch_b.behind.asked);
                assert!(batch_b.behind.todo.is_empty());
            }
            assert_eq!(ctrl.count_of(off_b), 1, "B must wait for late_gate");

            // Signal late_gate -> B drops cleanly.
            late_gate.Signal(1).expect("signal late gate");
            let t_b = Instant::now();
            while ctrl.count_of(off_b) > 0 {
                let _ = v.s.views_pass();
                assert!(t_b.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            super::super::super::queue_submit::release(tq.as_raw() as usize, || 0);
        }

        // Part B: Adopted queue's first submit paused right before `note_execute` must already
        // appear in `present::try_queue_completion_snapshot` and hold back DROP of a view
        // retired meanwhile until its gated GPU work finishes.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let fresh_q: ID3D12CommandQueue = v
                .dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
                .expect("fresh queue");
            super::super::super::real::adopt(fresh_q.as_raw(), super::super::super::real::Kind::CommandQueue);
            let alloc: ID3D12CommandAllocator = v.dev.CreateCommandAllocator(ty).expect("alloc");
            let list: ID3D12GraphicsCommandList =
                v.dev.CreateCommandList(0, ty, &alloc, None).expect("list");
            list.Close().expect("close");

            // Gate the fresh queue's GPU work so its first submit stays in-flight on the GPU.
            let gpu_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gpu gate");
            let _unblock_gpu = SignalOnDrop(gpu_gate.clone(), 1);
            fresh_q.Wait(&gpu_gate, 1).expect("gate fresh queue");

            let q_addr = fresh_q.as_raw() as usize;
            let l_addr = list.as_raw() as usize;
            let (entered_tx, entered_rx) = mpsc::channel();
            let (resume_tx, resume_rx) = mpsc::channel();
            super::super::super::real::queue_tests::set_pause_before_note_execute(q_addr, entered_tx, resume_rx);

            // Filter the REAL registry snapshot to keep only `fresh_q`, dropping foreign
            // active queues (via `drop_later`) and foreign retiring marks so parallel tests
            // cannot satisfy `marks.len() >= 2` or delay the batch. If a foreign test left the
            // process registry in `Failed`, read active queues from `queue_completion_snapshot`.
            let _snap = set_test_completion_snapshot(move || {
                let active = match super::super::super::present::try_queue_completion_snapshot() {
                    super::super::super::present::QueueCompletionTry::Ready { active, .. } => active,
                    super::super::super::present::QueueCompletionTry::Pending => {
                        return super::super::super::present::QueueCompletionTry::Pending;
                    }
                    super::super::super::present::QueueCompletionTry::Failed => {
                        super::super::super::present::queue_completion_snapshot().active
                    }
                };
                let mut kept = Vec::new();
                let mut others = Vec::new();
                for q in active {
                    if q.as_raw() as usize == q_addr {
                        kept.push(q);
                    } else {
                        others.push(q);
                    }
                }
                super::super::super::present::drop_later(others);
                super::super::super::present::QueueCompletionTry::Ready { active: kept, retiring: Vec::new() }
            });

            let submitter = std::thread::spawn(move || {
                let lists = [l_addr as *mut c_void];
                super::super::super::real::queue_tests::test_execute_command_lists(
                    q_addr as *mut c_void,
                    1,
                    lists.as_ptr(),
                );
            });

            let entered = entered_rx.recv_timeout(Duration::from_secs(30)).is_ok();
            let mut flush_n = 0usize;
            let mut wait_ok = false;
            let mut dropped_while_paused = 0usize;
            let mut count_while_paused = 0usize;
            let mut asked_while_paused = false;
            let mut marks_while_paused = 0usize;
            let mut dropped_after_resume = 0usize;
            let mut count_after_resume = 0usize;
            let mut off = 0i64;
            let mut dropped_after_signal = false;

            if entered {
                let (_, o) = v.insert_live_view(w0, c0);
                off = o;
                ctrl.note_drop_fence(off, gpu_gate.clone(), 1);
                v.s.source_decommitted_in(c0, TILE);
                flush_n = v.s.flush_views();
                wait_ok = v.s.wait_for(v.s.value);

                // Repeat `views_pass` up to 5 s in case a parallel test's queue is briefly in
                // `Preparing` (`Pending` snapshot) until `fresh_q` is observed and marked.
                let t_ask = Instant::now();
                while t_ask.elapsed() < Duration::from_secs(5) {
                    dropped_while_paused += v.s.views_pass();
                    if let Some(b) = v.s.page_views.as_ref().unwrap().gone.back() {
                        // A parallel test's last Release can hold this queue's lease for a moment:
                        // the queue then stays in `todo` and a later pass signals it.
                        asked_while_paused |= b.behind.asked;
                        marks_while_paused = b.behind.marks.len();
                        if b.behind.asked && b.behind.todo.is_empty() {
                            break;
                        }
                    } else {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                count_while_paused = ctrl.count_of(off);
            }

            // Always clear pause, resume, and join the submitter before asserting so a failed
            // check never drops `list` or `fresh_q` while the submitter uses their raw pointers.
            super::super::super::real::queue_tests::clear_pause_before_note_execute(q_addr);
            let _ = resume_tx.send(());
            drop(resume_tx);
            let submitter_ok = submitter.join().is_ok();

            if entered && submitter_ok {
                dropped_after_resume = v.s.views_pass();
                count_after_resume = ctrl.count_of(off);
            }

            // Signal GPU gate and drain `fresh_q` unconditionally before asserting.
            let _ = gpu_gate.Signal(1);
            if entered && submitter_ok {
                let t_done = Instant::now();
                while ctrl.count_of(off) > 0 && t_done.elapsed() < Duration::from_secs(5) {
                    let _ = v.s.views_pass();
                    std::thread::sleep(Duration::from_millis(1));
                }
                dropped_after_signal = ctrl.count_of(off) == 0;
            }
            let fence: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("drain fence");
            let _ = super::super::super::real::native_queue_signal(&fresh_q, &fence, 1);
            let _ = crate::gpu::fence::wait(&fence, 1, &v.dev, None, 5000);
            super::super::super::queue_submit::release(q_addr, || 0);
            drop(list);
            drop(fresh_q);

            assert!(entered, "first submit did not reach pause before note_execute");
            assert!(submitter_ok, "submitter panicked");
            assert_eq!(flush_n, 1);
            assert!(wait_ok);
            assert_eq!(dropped_while_paused, 0, "view must not drop while first submit is still on GPU");
            assert_eq!(count_while_paused, 1);
            assert!(asked_while_paused, "fresh queue must be observed in real registry before note_execute");
            assert!(marks_while_paused >= 2, "fresh queue must receive a completion mark (got {marks_while_paused})");
            assert_eq!(dropped_after_resume, 0, "view must not drop while gated after note_execute");
            assert_eq!(count_after_resume, 1);
            assert!(dropped_after_signal, "view did not drop after GPU gate signaled");
        }
    }
}

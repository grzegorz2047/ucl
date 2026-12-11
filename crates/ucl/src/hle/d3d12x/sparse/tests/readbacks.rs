use super::*;

/// `settle_readbacks_with` spins on a title-done / copy-pending fence completely outside
/// `STATE`: another thread acquires `STATE` immediately throughout the GPU copy spin.
#[test]
fn settle_readbacks_waits_for_copy_fence_without_holding_state() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title_f: ID3D12Fence = iso.dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("title fence");
        let done_f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("done fence");
        let _unblock = SignalOnDrop(done_f.clone(), 1);
        let mut job = iso.make_job(0xAB, 256, title_f, done_f.clone(), 1, 1);
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.job_seq += 1;
            job.seq = rq.job_seq;
            rq.rb_jobs.push_back(job);
        }
        RB_PENDING.fetch_add(1, Ordering::Release);

        let state_c = Arc::clone(&iso.state);
        let rb_c = Arc::clone(&iso.rb);
        let settled = std::thread::spawn(move || settle_readbacks_with(&state_c, &rb_c, Drain::TitleDone, 200_000, None));

        // Give the settler a moment to enter the fence spin loop.
        std::thread::sleep(std::time::Duration::from_millis(5));
        for _ in 0..10 {
            let g = iso.state.try_lock();
            assert!(g.is_ok(), "STATE was held during GPU copy fence spin");
            drop(g);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        done_f.Signal(1).expect("signal copy done");
        assert!(settled.join().unwrap());
        assert_eq!(*(iso.base as *const u8), 0xAB, "copy landed after done_f signalled");
        assert!(iso.rb.lock().unwrap().rb_jobs.is_empty());
    }
}

/// When pending jobs have not finished on the GPU yet, `settle_readbacks_with` returns
/// promptly without acquiring `STATE` even while another thread holds `STATE`.
#[test]
fn settle_readbacks_skips_state_lock_when_no_job_finished() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title_f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("title fence");
        let done_f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("done fence");
        let imm_f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("imm fence");
        let mut job = iso.make_job(0xCD, 256, title_f, done_f, 1, 1);
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.job_seq += 1;
            job.seq = rq.job_seq;
            rq.rb_jobs.push_back(job);
            rq.job_seq += 1;
            let seq = rq.job_seq;
            rq.imm_jobs.push_back(ImmJob { seq, fence: imm_f, value: 1, writes: vec![(iso.base + 0x100, 0x99, 8, iso.gen, 0, true, 0)], notes: Vec::new(), ran_behind: 0, ran_link_epoch: 0, write_tiles: Vec::new() });
        }
        RB_PENDING.fetch_add(2, Ordering::Release);

        let held = iso.state.lock().unwrap();
        let state_c = Arc::clone(&iso.state);
        let rb_c = Arc::clone(&iso.rb);
        let (tx, rx) = std::sync::mpsc::channel();
        let t0 = std::time::Instant::now();
        let worker = std::thread::spawn(move || {
            let ok = settle_readbacks_with(&state_c, &rb_c, Drain::TitleDone, 300, Some(5000));
            let _ = tx.send(ok);
        });
        let outcome = rx.recv_timeout(std::time::Duration::from_millis(500));
        let took = t0.elapsed();
        drop(held);
        worker.join().unwrap();

        let ok = outcome.expect("settle blocked on held STATE despite no finished jobs");
        assert!(ok, "unfinished jobs should return true without blocking on STATE");
        assert!(took < std::time::Duration::from_millis(500), "settle waited {took:?} on held STATE despite no finished jobs");
        assert_eq!(iso.rb.lock().unwrap().rb_jobs.len(), 1);
        assert_eq!(iso.rb.lock().unwrap().imm_jobs.len(), 1);
    }
}

/// Concurrent settlers racing on overlapping finished `imm_jobs` and `rb_jobs` land every job
/// in strict ascending `seq` order and never overwrite a newer `seq` with an older one.
#[test]
fn concurrent_settle_lands_jobs_in_strict_seq_order() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let done: ID3D12Fence = iso.dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("done fence");
        for round in 0..16u64 {
            *(iso.base as *mut u64) = 0;
            let v1 = 0x1111_0000_0000_0000 | round;
            let v3 = 0x3333_0000_0000_0000 | round;
            let v5 = 0x5555_0000_0000_0000 | round;
            let mut j2 = iso.make_job(0x22, 8, done.clone(), done.clone(), 1, 1);
            let mut j4 = iso.make_job(0x44, 8, done.clone(), done.clone(), 1, 1);
            {
                let mut rq = iso.rb.lock().unwrap();
                rq.job_seq += 1;
                let s1 = rq.job_seq;
                rq.imm_jobs.push_back(ImmJob { seq: s1, fence: done.clone(), value: 1, writes: vec![(iso.base, v1, 8, iso.gen, 0, true, 0)], notes: Vec::new(), ran_behind: 0, ran_link_epoch: 0, write_tiles: Vec::new() });
                rq.job_seq += 1;
                j2.seq = rq.job_seq;
                rq.rb_jobs.push_back(j2);
                rq.job_seq += 1;
                let s3 = rq.job_seq;
                rq.imm_jobs.push_back(ImmJob { seq: s3, fence: done.clone(), value: 1, writes: vec![(iso.base, v3, 8, iso.gen, 0, true, 0)], notes: Vec::new(), ran_behind: 0, ran_link_epoch: 0, write_tiles: Vec::new() });
                rq.job_seq += 1;
                j4.seq = rq.job_seq;
                rq.rb_jobs.push_back(j4);
                rq.job_seq += 1;
                let s5 = rq.job_seq;
                rq.imm_jobs.push_back(ImmJob { seq: s5, fence: done.clone(), value: 1, writes: vec![(iso.base, v5, 8, iso.gen, 0, true, 0)], notes: Vec::new(), ran_behind: 0, ran_link_epoch: 0, write_tiles: Vec::new() });
            }
            RB_PENDING.fetch_add(5, Ordering::Release);

            let bar = Arc::new(std::sync::Barrier::new(4));
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let s = Arc::clone(&iso.state);
                    let r = Arc::clone(&iso.rb);
                    let b = Arc::clone(&bar);
                    std::thread::spawn(move || {
                        b.wait();
                        assert!(settle_readbacks_with(&s, &r, Drain::TitleDone, 300, None));
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(*(iso.base as *const u64), v5, "round {round}: final seq must win");
            let rq = iso.rb.lock().unwrap();
            assert!(rq.rb_jobs.is_empty() && rq.imm_jobs.is_empty() && rq.landing == 0);
        }

        // In-flight landing visibility check: `landing > 0` forces `wait_and_check_ready` to
        // synchronize on `STATE` even after the queues are empty, while the background thread
        // check `has_unpopped_finished_jobs` stays false.
        iso.rb.lock().unwrap().landing = 1;
        assert!(wait_and_check_ready(&iso.rb, Drain::Finished, 0, None) == ReadyCheck::LandNow);
        assert!(!has_unpopped_finished_jobs(&iso.rb));
        iso.rb.lock().unwrap().landing = 0;
    }
}

/// `readback_after_execute_with` releases `STATE` before acquiring `RB_SUBMIT` and recording
/// D3D12 copy commands, and `land_finished_readbacks` returns excess `RbJob`s beyond the 32-job
/// pool cap so callers drop them outside all locks.
#[test]
fn readback_after_execute_records_outside_state_lock_and_drops_excess_outside_locks() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title: ID3D12CommandQueue = iso.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(256);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        iso.dev
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up)
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        for i in 0..64u32 {
            *(p as *mut u32).add(i as usize) = 0xC0DE_0000 | i;
        }
        let win_res = iso.state.lock().unwrap().as_ref().unwrap().windows[0].1.clone();
        let alloc: ID3D12CommandAllocator = iso.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = iso.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&win_res, 0, &up, 0, 256);
        list.Close().expect("close");
        {
            let g = iso.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            title.Wait(&s.fence, s.value).expect("wait mapping");
            record_ran_behind(title.as_raw() as usize, s.generation, s.value, s.link_epoch);
        }
        struct ClearRanBehind(usize);
        impl Drop for ClearRanBehind {
            fn drop(&mut self) {
                RAN_BEHIND.lock().unwrap().remove(&self.0);
            }
        }
        let _clear_ran_behind = ClearRanBehind(title.as_raw() as usize);
        title.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);

        // Hold `rb_submit` before spawning `readback_after_execute_with`: the worker must finish
        // its `STATE` snapshot (which takes the submitting token, `SubmittingGuard`), release
        // `STATE`, and park on `rb_submit` while the main thread acquires `STATE` cleanly.
        let sub_held = iso.rb_submit.lock().unwrap();
        let state_c = Arc::clone(&iso.state);
        let q_send = SendQueue(title.clone());
        let base = iso.base;
        let worker = std::thread::spawn(move || {
            readback_after_execute_with(&state_c, &q_send.0, &[(base, 256)], &[(base + 0x800, 0xCAFE_BABE_1234_5678, 8)]);
        });
        let t0 = std::time::Instant::now();
        loop {
            // (in the code's order: `STATE`, then the readback queue)
            let state = iso.state.lock().unwrap();
            let snapshot_taken = iso.rb.lock().unwrap().submitting > 0;
            drop(state);
            if snapshot_taken {
                break;
            }
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "readback_after_execute_with did not release STATE while rb_submit was held");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(sub_held);
        worker.join().unwrap();

        // Settle until the submitted copy back and immediate both land.
        let t1 = std::time::Instant::now();
        loop {
            if std::ptr::read_volatile(base as *const u32) == 0xC0DE_0000 && std::ptr::read_volatile((base + 0x800) as *const u64) == 0xCAFE_BABE_1234_5678 {
                break;
            }
            assert!(settle_readbacks_with(&iso.state, &iso.rb, Drain::TitleDone, 2000, None));
            assert!(t1.elapsed() < std::time::Duration::from_secs(5), "async readback did not land");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(*((base + 0x800) as *const u64), 0xCAFE_BABE_1234_5678);

        // Part B: excess RbJobs above pool cap (32) are returned to be dropped outside all locks.
        let done: ID3D12Fence = iso.dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("done");
        let mut extra_pool = std::mem::take(&mut iso.rb.lock().unwrap().rb_pool);
        while extra_pool.len() < 32 {
            extra_pool.push(take_or_alloc_rb_job(&iso.dev, &iso.rb, 64 << 10, D3D12_COMMAND_LIST_TYPE_DIRECT).expect("pool job"));
        }
        let mut f1 = iso.make_job(0x77, 64, done.clone(), done.clone(), 1, 1);
        let mut f2 = iso.make_job(0x88, 64, done.clone(), done.clone(), 1, 1);
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.rb_pool.extend(extra_pool);
            assert_eq!(rq.rb_pool.len(), 32);
            rq.job_seq += 1;
            f1.seq = rq.job_seq;
            rq.rb_jobs.push_back(f1);
            rq.job_seq += 1;
            f2.seq = rq.job_seq;
            rq.rb_jobs.push_back(f2);
        }
        RB_PENDING.fetch_add(2, Ordering::Release);

        let excess = {
            let mut g = iso.state.lock().unwrap();
            g.as_mut().unwrap().land_finished_readbacks()
        };
        assert_eq!(iso.rb.lock().unwrap().rb_pool.len(), 32);
        assert_eq!(excess.len(), 2, "excess RbJobs must be returned for drop outside STATE and READBACKS");
        drop(excess);
    }
}

/// Contention micro-bench: repeated `STATE` acquisitions stay unblocked while another thread
/// continuously spins in `settle_readbacks_with` on a title-done / copy-pending fence.
#[test]
fn state_lock_latency_stays_unblocked_under_readback_spin_contention() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title_f: ID3D12Fence = iso.dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).expect("title fence");
        let done_f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("done fence");
        let _unblock = SignalOnDrop(done_f.clone(), 1);
        let mut job = iso.make_job(0x5A, 256, title_f, done_f.clone(), 1, 1);
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.job_seq += 1;
            job.seq = rq.job_seq;
            rq.rb_jobs.push_back(job);
        }
        RB_PENDING.fetch_add(1, Ordering::Release);

        let stop = Arc::new(AtomicBool::new(false));
        let state_c = Arc::clone(&iso.state);
        let rb_c = Arc::clone(&iso.rb);
        let stop_c = Arc::clone(&stop);
        let spins = Arc::new(AtomicU64::new(0));
        let spins_c = Arc::clone(&spins);
        let spinner = std::thread::spawn(move || {
            while !stop_c.load(Ordering::Acquire) {
                assert!(settle_readbacks_with(&state_c, &rb_c, Drain::TitleDone, 2000, None));
                spins_c.fetch_add(1, Ordering::Release);
            }
        });

        std::thread::sleep(std::time::Duration::from_millis(5));
        let mut waits_us = Vec::with_capacity(50);
        // (on a busy PC the spinner gives its turn away and needs longer than 50 looks)
        let begun = std::time::Instant::now();
        while waits_us.len() < 50 || (spins.load(Ordering::Acquire) < 5 && begun.elapsed().as_secs() < 10) {
            let t0 = std::time::Instant::now();
            let g = iso.state.lock().unwrap();
            waits_us.push(t0.elapsed().as_micros() as u64);
            drop(g);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        stop.store(true, Ordering::Release);
        done_f.Signal(1).expect("signal done");
        spinner.join().unwrap();
        let spins = spins.load(Ordering::Acquire);
        assert!(settle_readbacks_with(&iso.state, &iso.rb, Drain::TitleDone, 2000, None));

        waits_us.sort_unstable();
        let p50 = waits_us[waits_us.len() / 2];
        let p99 = waits_us[(waits_us.len() * 99) / 100];
        let max = *waits_us.last().unwrap();
        eprintln!("sparse lock-split contention bench ({spins} spin calls): STATE lock wait p50={p50} us, p99={p99} us, max={max} us");
        assert!(spins >= 5, "spinner ran too few iterations ({spins})");
        assert!(p99 < 1000, "STATE lock p99={p99} us exceeded 1000 us under readback spin contention");
    }
}

/// An async readback plan prepared under `STATE` remains visible to concurrent settling
/// callers via `ReadbackQueue::submitting` until `submit_async_readback` publishes or cancels
/// it: even when an unrelated unfinished readback is already queued, a fence observer waits
/// within its budget instead of returning early with a stale CPU value, returns `false` if its
/// budget expires before publication, and wakes immediately on plan cancellation.
#[test]
fn settle_waits_for_in_flight_plan_publication_and_handles_cancellation() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title_q: ID3D12CommandQueue = iso.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let dst = iso.base + 0x800;
        std::ptr::write_volatile(dst as *mut u64, 0x1111_2222_3333_4444);

        // Push an unrelated GPU-unfinished job first so `RB_PENDING > 0` already holds.
        let unfin_title: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("unfin title");
        let unfin_done: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("unfin done");
        let mut unfin_job = iso.make_job(0xEE, 64, unfin_title, unfin_done, 1, 1);
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.job_seq += 1;
            unfin_job.seq = rq.job_seq;
            rq.rb_jobs.push_back(unfin_job);
        }
        RB_PENDING.fetch_add(1, Ordering::Release);

        // Submitter prepares an immediate write under `STATE`, drops `STATE`, signals the
        // title fence, waits until that GPU fence completes, then pauses right before
        // publishing into `ReadbackQueue`.
        let (paused_tx, paused_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let state_c = Arc::clone(&iso.state);
        let q_send = SendQueue(title_q.clone());
        let submitter = std::thread::spawn(move || {
            let (plan, excess) = {
                let mut g = state_c.lock().unwrap();
                let s = g.as_mut().unwrap();
                s.note_queue(&q_send.0);
                let (v, ep) = (s.value, s.link_epoch);
                s.prepare_after_execute(&q_send.0, &[], &[(dst, 0xDEAD_BEEF_CAFE_BABE, 8)], v, ep)
            };
            drop(excess);
            let plan = plan.expect("immediate write must produce an async readback plan");
            let hook = move |title_f: &ID3D12Fence, v: u64| {
                let t0 = std::time::Instant::now();
                while crate::hle::d3d12x::real::fence_completed(title_f) < v {
                    assert!(t0.elapsed() < std::time::Duration::from_secs(5), "title fence did not complete");
                    std::thread::yield_now();
                }
                let _ = paused_tx.send(());
                let _ = release_rx.recv();
            };
            submit_async_readback_inner(&q_send.0, plan, Some(&hook));
        });

        paused_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("submitter did not reach publication pause");
        assert_eq!(iso.rb.lock().unwrap().submitting, 1);
        assert!(iso.state.try_lock().is_ok(), "STATE must already be released during publication pause");

        // Bounded settle that expires while publication is still paused returns `false`
        // instead of claiming success before the immediate is published.
        assert!(!settle_readbacks_with(&iso.state, &iso.rb, Drain::TitleDone, 300, Some(20)));
        assert_eq!(std::ptr::read_volatile(dst as *const u64), 0x1111_2222_3333_4444);

        // A fence observer with sufficient budget waits for publication, then lands the
        // completed immediate before reporting success.
        let (obs_tx, obs_rx) = std::sync::mpsc::channel();
        let obs_state = Arc::clone(&iso.state);
        let obs_rb = Arc::clone(&iso.rb);
        let observer = std::thread::spawn(move || {
            let ok = settle_readbacks_with(&obs_state, &obs_rb, Drain::TitleDone, 300, Some(2000));
            let _ = obs_tx.send(ok);
        });
        assert!(
            obs_rx.recv_timeout(std::time::Duration::from_millis(25)).is_err(),
            "observer returned early before paused plan published"
        );
        release_tx.send(()).expect("release publication");
        let ok = obs_rx.recv_timeout(std::time::Duration::from_secs(2)).expect("observer did not wake after publication");
        assert!(ok, "observer should settle and return true once plan publishes");
        assert_eq!(
            std::ptr::read_volatile(dst as *const u64),
            0xDEAD_BEEF_CAFE_BABE,
            "CPU destination must hold the immediate value when observer returns"
        );
        observer.join().unwrap();
        submitter.join().unwrap();
        assert_eq!(iso.rb.lock().unwrap().submitting, 0);

        // Plan cancellation (e.g. bail on fence allocation failure): dropping `AsyncReadbackPlan`
        // decrements `submitting`, balances `RB_PENDING`, and wakes waiting observers cleanly.
        let (cancelled_plan, excess) = {
            let mut g = iso.state.lock().unwrap();
            let s = g.as_mut().unwrap();
            let (v, ep) = (s.value, s.link_epoch);
            s.prepare_after_execute(&title_q, &[], &[(dst, 0x5555, 8)], v, ep)
        };
        drop(excess);
        let cancelled_plan = cancelled_plan.expect("plan for cancellation test");
        assert_eq!(iso.rb.lock().unwrap().submitting, 1);
        let (w_tx, w_rx) = std::sync::mpsc::channel();
        let rb_c = Arc::clone(&iso.rb);
        let waiter = std::thread::spawn(move || {
            let r = wait_and_check_ready(&rb_c, Drain::TitleDone, 0, Some(std::time::Instant::now() + std::time::Duration::from_secs(2)));
            let _ = w_tx.send(r);
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        drop(cancelled_plan);
        let ready = w_rx.recv_timeout(std::time::Duration::from_secs(1)).expect("waiter did not wake on plan drop");
        waiter.join().unwrap();
        assert!(ready == ReadyCheck::NothingReady);
        assert_eq!(iso.rb.lock().unwrap().submitting, 0);
    }
}

/// Draining idle recycled readback jobs (`drain_rb_pool_in`) must drop every idle job in
/// `rb_pool` without acquiring `STATE` and without disturbing in-flight `rb_jobs`.
#[test]
fn drain_rb_pool_drops_idle_jobs_without_locking_state() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let f: ID3D12Fence = iso.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let idle_a = iso.make_job(0x11, 128 << 10, f.clone(), f.clone(), 1, 1);
        let idle_b = iso.make_job(0x22, 256 << 10, f.clone(), f.clone(), 2, 2);
        let in_flight = iso.make_job(0x33, 64 << 10, f.clone(), f, 3, 3);
        let expected_freed = idle_a.cap + idle_b.cap;
        assert!(expected_freed >= (384 << 10));
        {
            let mut rq = iso.rb.lock().unwrap();
            rq.rb_pool.push(idle_a);
            rq.rb_pool.push(idle_b);
            rq.rb_jobs.push_back(in_flight);
        }

        // Hold `iso.state` on this thread while a worker thread drains `rb_pool`: proves
        // `drain_rb_pool_in` never acquires `STATE`.
        let held = iso.state.lock().unwrap();
        let rb_c = Arc::clone(&iso.rb);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let freed = drain_rb_pool_in(&rb_c);
            let _ = tx.send(freed);
        });
        let freed = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("drain_rb_pool_in blocked while STATE was held");
        drop(held);
        worker.join().unwrap();

        assert_eq!(freed, expected_freed);
        // Draining again when empty is a no-op returning 0.
        assert_eq!(drain_rb_pool_in(&iso.rb), 0);
        // Pop the synthetic in-flight job before `iso` drops so `ReadbackQueue::drop` does not
        // subtract from global `RB_PENDING` for a job we never incremented it for.
        let leftover = {
            let mut rq = iso.rb.lock().unwrap();
            assert!(rq.rb_pool.is_empty());
            assert_eq!(rq.rb_jobs.len(), 1);
            rq.rb_jobs.pop_front()
        };
        drop(leftover);
    }
}

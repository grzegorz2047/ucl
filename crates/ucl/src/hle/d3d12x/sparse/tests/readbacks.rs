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
            super::super::super::real::native_queue_wait(&title, &s.fence, s.value).expect("wait mapping");
            record_ran_behind(title.as_raw() as usize, s.generation, s.value, s.link_epoch);
        }
        struct ClearRanBehind(usize);
        impl Drop for ClearRanBehind {
            fn drop(&mut self) {
                RAN_BEHIND.lock().unwrap().remove(&self.0);
            }
        }
        let _clear_ran_behind = ClearRanBehind(title.as_raw() as usize);
        // Avoid re-entering the global sparse submit hook on an adopted queue.
        // The worker needs the isolated generation we just recorded.
        pc_execute(&title, &list);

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

/// `readback_now_locked_on` releases BOTH `STATE` and `UPLOAD_GATE` across its GPU fence wait,
/// lands unmodified tiles directly from the pooled `RbJob`, detects a concurrent `sent_rev`
/// upload conflict on another tile without clobbering newer CPU bytes, and recycles the `RbJob`.
#[test]
fn readback_now_releases_state_and_upload_gate_and_handles_sent_rev_conflict() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        assert!(!VirtualAlloc(base as *const c_void, 2 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        s.commit_range(base, 2 * TILE);
        s.flush_pending();
        let initial_zeros = zero_runs(std::mem::take(&mut s.to_zero));
        if !initial_zeros.is_empty() {
            assert!(matches!(s.upload_zeros(&initial_zeros), UploadStep::Done(PreparationOutcome::Ready)));
        }
        std::ptr::write_bytes(base as *mut u8, 0, 2 * TILE);
        assert!(s.wait_for(s.value));

        // Seed VRAM directly (bypassing CPU memory / `sent`) with 0xAA in tile 0 and 0xBB in tile 1.
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc((2 * TILE) as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        s.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        std::ptr::write_bytes(p as *mut u8, 0xAA, TILE);
        std::ptr::write_bytes((p as *mut u8).add(TILE), 0xBB, TILE);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let win_res = s.windows[0].1.clone();
        list.CopyBufferRegion(&win_res, 0, &up, 0, (2 * TILE) as u64);
        list.Close().expect("close");
        s.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        assert!(s.signal());
        assert!(s.wait_for(s.value));

        let state = Arc::new(Mutex::new(Some(s)));
        struct Cleanup {
            state: Arc<Mutex<Option<State>>>,
            base: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut old = self.state.lock().unwrap().take();
                if let Some(s) = old.as_mut() {
                    unsafe {
                        let _ = s.wait_for(s.value);
                    }
                }
                drop(old);
                unsafe {
                    let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { state: Arc::clone(&state), base };

        let (mut uploads, mut timing) = UploadGateTiming::acquire(true);
        let hook_ran = AtomicBool::new(false);
        let state_ref = &state;
        let hook = |_batch: usize| {
            hook_ran.store(true, Ordering::Release);
            // Prove `UPLOAD_GATE` is genuinely released during the GPU fence wait.
            let t0 = std::time::Instant::now();
            let mut got_gate = false;
            while t0.elapsed() < std::time::Duration::from_millis(500) {
                if let Ok(gate_guard) = UPLOAD_GATE.try_lock() {
                    got_gate = true;
                    drop(gate_guard);
                    break;
                }
                std::thread::yield_now();
            }
            assert!(got_gate, "UPLOAD_GATE remained held during readback_now GPU wait");

            // Prove `STATE` is genuinely released, then simulate a concurrent upload to tile 1
            // that bumps `sent_rev` and updates the first 64-byte chunk to 0x77.
            let mut g = state_ref
                .try_lock()
                .expect("STATE remained held during readback_now GPU wait");
            let s = g.as_mut().unwrap();
            let rev0 = s.mapped[&base].sent_rev;
            let rev1 = s.mapped[&(base + TILE)].sent_rev;
            std::ptr::write_bytes((base + TILE) as *mut u8, 0x77, CHUNK);
            let step = s.upload_dirty(&[(base + TILE, CHUNK)]);
            assert!(matches!(step, UploadStep::Done(PreparationOutcome::Ready)));
            assert!(s.wait_for(s.value));
            assert_eq!(s.mapped[&base].sent_rev, rev0, "untouched tile 0 must keep its sent_rev");
            assert_ne!(s.mapped[&(base + TILE)].sent_rev, rev1, "uploaded tile 1 must bump sent_rev");
        };

        let (excess, pending_prio) = readback_now_locked_on(
            &state,
            base,
            2 * TILE,
            READBACK_STAGING,
            5000,
            &mut uploads,
            &mut timing,
            Some(&hook),
        );
        let _times = timing.finish();
        drop(uploads.take());
        drop(excess);
        apply_pending_priorities(pending_prio);

        assert!(hook_ran.load(Ordering::Acquire), "before_wait hook must run inside released wait");
        let tile0 = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(tile0.iter().all(|&b| b == 0xAA), "tile 0 must land GPU bytes directly from pooled RbJob");

        let tile1_chunk0 = std::slice::from_raw_parts((base + TILE) as *const u8, CHUNK);
        assert!(
            tile1_chunk0.iter().all(|&b| b == 0x77),
            "tile 1 newer concurrent upload must never be clobbered by older readback bytes"
        );
        let tile1_rest = std::slice::from_raw_parts((base + TILE + CHUNK) as *const u8, 192);
        assert!(
            tile1_rest.iter().all(|&b| b == 0xBB),
            "tile 1 untouched chunks must still land via bounded sent_rev conflict fallback (got first 8: {:02x?})",
            &tile1_rest[..8]
        );

        let rb_pool_len = state.lock().unwrap().as_ref().unwrap().readbacks.lock().unwrap().rb_pool.len();
        assert!(rb_pool_len >= 1, "pooled RbJob must be recycled back to rb_pool");
    }
}

/// `push_non_zero_pending_subranges` excludes only pages currently queued in `to_zero` so a
/// bounded `sent_rev` conflict fallback never reads back stale pre-clear VRAM over a pending clear.
#[test]
fn push_non_zero_pending_subranges_skips_only_pending_clear_pages() {
    let tile = 0x4000_0000usize;
    let mut to_zero: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();

    // Empty `to_zero`: fast path keeps the whole range intact.
    let mut out = Vec::new();
    push_non_zero_pending_subranges(&to_zero, tile + 0x100, 3 * PAGE, &mut out);
    assert_eq!(out, vec![(tile + 0x100, 3 * PAGE)]);

    // Pending clear on page 1 splits `[tile, tile + 3 * PAGE)` into pages 0 and 2.
    to_zero.insert((tile + PAGE, PAGE));
    out.clear();
    push_non_zero_pending_subranges(&to_zero, tile, 3 * PAGE, &mut out);
    assert_eq!(out, vec![(tile, PAGE), (tile + 2 * PAGE, PAGE)]);

    // Whole-tile pending clear omits the entire tile.
    to_zero.clear();
    to_zero.insert((tile, TILE));
    out.clear();
    push_non_zero_pending_subranges(&to_zero, tile, TILE, &mut out);
    assert!(out.is_empty());
}

/// Multi-batch `readback_now_locked_on` drains newly queued `to_zero` clears between Batch 0 and
/// Batch 1 so a reused/recommitted tile in Batch 1 never reads back stale pre-clear VRAM bytes.
#[test]
fn readback_now_multibatch_drains_to_zero_before_later_batch() {
    use std::sync::atomic::AtomicUsize;
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        assert!(!VirtualAlloc(base as *const c_void, 2 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        s.commit_range(base, 2 * TILE);
        s.flush_pending();
        let initial_zeros = zero_runs(std::mem::take(&mut s.to_zero));
        if !initial_zeros.is_empty() {
            assert!(matches!(s.upload_zeros(&initial_zeros), UploadStep::Done(PreparationOutcome::Ready)));
        }
        std::ptr::write_bytes(base as *mut u8, 0, 2 * TILE);
        assert!(s.wait_for(s.value));

        // Seed VRAM with 0xAA in tile 0 and 0xBB in tile 1 while CPU memory stays zero.
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc((2 * TILE) as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        s.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        std::ptr::write_bytes(p as *mut u8, 0xAA, TILE);
        std::ptr::write_bytes((p as *mut u8).add(TILE), 0xBB, TILE);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let win_res = s.windows[0].1.clone();
        list.CopyBufferRegion(&win_res, 0, &up, 0, (2 * TILE) as u64);
        list.Close().expect("close");
        s.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        assert!(s.signal());
        assert!(s.wait_for(s.value));

        let state = Arc::new(Mutex::new(Some(s)));
        struct Cleanup {
            state: Arc<Mutex<Option<State>>>,
            base: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut old = self.state.lock().unwrap().take();
                if let Some(s) = old.as_mut() {
                    unsafe {
                        let _ = s.wait_for(s.value);
                    }
                }
                drop(old);
                unsafe {
                    let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { state: Arc::clone(&state), base };

        let (mut uploads, mut timing) = UploadGateTiming::acquire(true);
        let batches_seen = AtomicUsize::new(0);
        let state_ref = &state;
        let hook = |batch: usize| {
            batches_seen.fetch_add(1, Ordering::AcqRel);
            if batch == 0 {
                // Simulate a concurrent decommit+recommit queueing `to_zero` on tile 1 while
                // Batch 0 holds neither `STATE` nor `UPLOAD_GATE`.
                let mut g = state_ref.try_lock().expect("STATE must be released during Batch 0 wait");
                g.as_mut().unwrap().to_zero.insert((base + TILE, TILE));
            }
        };

        // Force 2 batches (`batch_cap = TILE`) across the `2 * TILE` range.
        let (excess, pending_prio) =
            readback_now_locked_on(&state, base, 2 * TILE, TILE, 5000, &mut uploads, &mut timing, Some(&hook));
        let _times = timing.finish();
        drop(uploads.take());
        drop(excess);
        apply_pending_priorities(pending_prio);

        assert_eq!(batches_seen.load(Ordering::Acquire), 2, "must execute two released-lock batches");
        let tile0 = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(tile0.iter().all(|&b| b == 0xAA), "Batch 0 must land tile 0 GPU bytes");
        let tile1 = std::slice::from_raw_parts((base + TILE) as *const u8, 256);
        assert!(
            tile1.iter().all(|&b| b == 0x00),
            "Batch 1 must drain to_zero before reading tile 1 so stale 0xBB VRAM never lands"
        );
    }
}

/// Re-aliasing a parked tile onto the same pool via `alias_physical_tile` (`already_mapped_same`,
/// `not_before == 0`, `gen == 0`) gets a strictly newer monotonic `sent_rev` so an in-flight
/// released `readback_now_locked_on` cannot suffer ABA and overwrite newer bytes. Also verifies
/// zero-only `publish_hash_updates` bumps `sent_rev` without allocating `sent[idx]`.
#[test]
fn readback_now_alias_physical_tile_invalidates_stale_snapshot() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        assert!(!VirtualAlloc(base as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        s.commit_range(base, TILE);
        s.flush_pending();
        std::ptr::write_bytes(base as *mut u8, 0, TILE);
        assert!(s.wait_for(s.value));

        // Zero-only `publish_hash_updates` must bump `sent_rev` while keeping `sent[0]` unallocated.
        let rev_before_zero = s.mapped[&base].sent_rev;
        publish_hash_updates(&mut s.mapped, &[HashUpdate { at: base, hash: ZERO_HASH }]);
        assert!(s.mapped[&base].sent[0].is_none(), "zero-only publish must keep sent slot unallocated");
        assert_ne!(s.mapped[&base].sent_rev, rev_before_zero, "zero-only publish must still bump sent_rev");

        // Seed VRAM with 0xAA while CPU memory stays 0x00.
        let mut up_aa: Option<ID3D12Resource> = None;
        let mut up_55: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(TILE as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        s.dev
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up_aa)
            .expect("upload aa");
        s.dev
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up_55)
            .expect("upload 55");
        let up_aa = up_aa.expect("upload aa");
        let up_55 = up_55.expect("upload 55");
        let mut p: *mut c_void = std::ptr::null_mut();
        up_aa.Map(0, None, Some(&mut p)).expect("Map aa");
        std::ptr::write_bytes(p as *mut u8, 0xAA, TILE);
        up_aa.Unmap(0, None);
        up_55.Map(0, None, Some(&mut p)).expect("Map 55");
        std::ptr::write_bytes(p as *mut u8, 0x55, TILE);
        up_55.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let win_res = s.windows[0].1.clone();
        list.CopyBufferRegion(&win_res, 0, &up_aa, 0, TILE as u64);
        list.Close().expect("close");
        s.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        assert!(s.signal());
        assert!(s.wait_for(s.value));

        let pool = s.mapped[&base].pool;
        let home = 0x5555_0000usize;
        s.pinned.insert(pool, 1);
        s.phys_home_tile.insert(home, (pool, base));

        let state = Arc::new(Mutex::new(Some(s)));
        struct Cleanup {
            state: Arc<Mutex<Option<State>>>,
            base: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut old = self.state.lock().unwrap().take();
                if let Some(s) = old.as_mut() {
                    unsafe {
                        let _ = s.wait_for(s.value);
                    }
                }
                drop(old);
                unsafe {
                    let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { state: Arc::clone(&state), base };

        let (mut uploads, mut timing) = UploadGateTiming::acquire(true);
        let state_ref = &state;
        let hook = |_batch: usize| {
            let mut g = state_ref.try_lock().expect("STATE must be released during wait");
            let s = g.as_mut().unwrap();
            let old_rev = s.mapped[&base].sent_rev;

            // Remove & park `base` on the same pool `P`, then re-alias it via `alias_physical_tile`
            // (`already_mapped_same == true`, so `pool == P`, `gen == 0`, `not_before == 0`).
            s.mapped.remove(&base);
            s.parked.insert(base, pool);
            assert!(s.alias_physical_tile(None, home, base));
            let aliased = &s.mapped[&base];
            assert_eq!(aliased.pool, pool);
            assert_eq!(aliased.gen, 0);
            assert_eq!(aliased.not_before, 0);
            assert_ne!(aliased.sent_rev, old_rev, "alias_physical_tile must issue a fresh monotonic sent_rev");

            // Update VRAM and CPU + `sent` to 0x55 WITHOUT bumping `sent_rev` again, so only
            // `alias_physical_tile`'s fresh `sent_rev` prevents stale `job.ptr` (0xAA) from landing.
            let alloc2: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc2");
            let list2: ID3D12GraphicsCommandList =
                s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).expect("list2");
            list2.CopyBufferRegion(&win_res, 0, &up_55, 0, TILE as u64);
            list2.Close().expect("close2");
            s.queue.ExecuteCommandLists(&[Some(list2.cast::<ID3D12CommandList>().unwrap())]);
            assert!(s.signal());
            assert!(s.wait_for(s.value));

            std::ptr::write_bytes(base as *mut u8, 0x55, PAGE);
            let h55 = chunk_hash(&[0x55u8; CHUNK]);
            s.mapped.get_mut(&base).unwrap().sent[0] = Some(Box::new([h55; CHUNKS]));
        };

        let (excess, pending_prio) = readback_now_locked_on(
            &state,
            base,
            TILE,
            READBACK_STAGING,
            5000,
            &mut uploads,
            &mut timing,
            Some(&hook),
        );
        let _times = timing.finish();
        drop(uploads.take());
        drop(excess);
        apply_pending_priorities(pending_prio);

        let page0 = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(
            page0.iter().all(|&b| b == 0x55),
            "alias_physical_tile monotonic sent_rev must invalidate stale 0xAA snapshot and preserve 0x55"
        );
    }
}

/// When `readback_now_locked_on` times out after `Signal(v_copy)` succeeded (`done < v_copy`),
/// the in-flight `RbJob` is parked in `retired_rb_jobs` (never leaked or reused early), reaped
/// cleanly once `fence >= v_copy` without ever landing stale bytes into CPU memory, and bounded
/// by `RETIRED_RB_CAP_BYTES` with synchronous fallback when at capacity.
#[test]
fn readback_now_timeout_retires_job_and_reaps_after_late_completion() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(1);
        assert!(!VirtualAlloc(base as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        s.commit_range(base, TILE);
        s.flush_pending();
        std::ptr::write_bytes(base as *mut u8, 0, TILE);
        assert!(s.wait_for(s.value));

        // Seed VRAM with 0xAA while CPU memory stays 0x00.
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(TILE as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        s.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        std::ptr::write_bytes(p as *mut u8, 0xAA, TILE);
        up.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = s.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            s.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let win_res = s.windows[0].1.clone();
        list.CopyBufferRegion(&win_res, 0, &up, 0, TILE as u64);
        list.Close().expect("close");
        s.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        assert!(s.signal());
        assert!(s.wait_for(s.value));

        // Hold `s.queue` behind `gate_fence` so `readback_now_locked_on`'s GPU copy + Signal
        // stay pending past its 25 ms test wait timeout. Declare `_cleanup` before `_unblock` so
        // an early panic signals `gate_fence` before `_cleanup` waits on `s.queue`.
        let gate_fence: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate fence");
        s.queue.Wait(&gate_fence, 1).expect("gate wait");

        let rb = Arc::clone(&s.readbacks);
        let state = Arc::new(Mutex::new(Some(s)));
        struct Cleanup {
            state: Arc<Mutex<Option<State>>>,
            base: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut old = self.state.lock().unwrap().take();
                if let Some(s) = old.as_mut() {
                    unsafe {
                        let _ = s.wait_for(s.value);
                    }
                }
                drop(old);
                unsafe {
                    let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { state: Arc::clone(&state), base };
        let _unblock = SignalOnDrop(gate_fence.clone(), 1);

        let (mut uploads, mut timing) = UploadGateTiming::acquire(true);
        let (excess, pending_prio) = readback_now_locked_on(
            &state,
            base,
            TILE,
            READBACK_STAGING,
            25,
            &mut uploads,
            &mut timing,
            None,
        );
        let _times = timing.finish();
        drop(uploads.take());
        drop(excess);
        apply_pending_priorities(pending_prio);

        // Timed-out job is parked in `retired_rb_jobs` (not reused early), and CPU stays 0x00.
        let retired_val = {
            let rq = rb.lock().unwrap();
            assert_eq!(rq.retired_rb_jobs.len(), 1, "timed-out job must be parked in retired_rb_jobs");
            assert!(rq.retired_rb_jobs[0]._pending_event.is_some(), "late completion still owns a registered event");
            assert!(rq.retired_rb_bytes >= TILE, "retired_rb_bytes must track parked job capacity");
            assert!(rq.rb_pool.is_empty(), "in-flight retired job must not enter rb_pool early");
            rq.retired_rb_jobs[0].fence_val
        };
        let early_excess = state.lock().unwrap().as_mut().unwrap().reap_retired_rb_jobs();
        drop(early_excess);
        {
            let rq = rb.lock().unwrap();
            assert_eq!(rq.retired_rb_jobs.len(), 1, "reap before fence completion must keep job parked");
            assert!(rq.retired_rb_bytes >= TILE);
        }
        let page0 = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(page0.iter().all(|&b| b == 0x00), "timed-out readback must not land partial bytes");

        // Unblock the GPU queue; once `fence >= retired_val`, `reap_retired_rb_jobs` reclaims it
        // cleanly into `rb_pool` without copying stale bytes back to CPU memory.
        gate_fence.Signal(1).expect("signal gate");
        assert!(state.lock().unwrap().as_mut().unwrap().wait_for(retired_val));
        let late_excess = state.lock().unwrap().as_mut().unwrap().reap_retired_rb_jobs();
        drop(late_excess);
        {
            let rq = rb.lock().unwrap();
            assert!(rq.retired_rb_jobs.is_empty(), "completed retired job must be reclaimed");
            assert_eq!(rq.retired_rb_bytes, 0, "retired_rb_bytes must return to 0 after reap");
            assert_eq!(rq.rb_pool.len(), 1, "reclaimed retired job must return to rb_pool");
        }
        let page0_after = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(
            page0_after.iter().all(|&b| b == 0x00),
            "reaping a retired job must never copy stale bytes into CPU memory"
        );

        // Verify `RETIRED_RB_CAP_BYTES` forces synchronous fallback instead of unbounded allocation.
        rb.lock().unwrap().retired_rb_bytes = RETIRED_RB_CAP_BYTES;
        let released_hook_ran = AtomicBool::new(false);
        let cap_hook = |_batch: usize| {
            released_hook_ran.store(true, Ordering::Release);
        };
        let (mut uploads2, mut timing2) = UploadGateTiming::acquire(true);
        let (excess2, pending_prio2) = readback_now_locked_on(
            &state,
            base,
            TILE,
            READBACK_STAGING,
            5000,
            &mut uploads2,
            &mut timing2,
            Some(&cap_hook),
        );
        let _times2 = timing2.finish();
        drop(uploads2.take());
        drop(excess2);
        apply_pending_priorities(pending_prio2);
        rb.lock().unwrap().retired_rb_bytes = 0;

        assert!(
            !released_hook_ran.load(Ordering::Acquire),
            "retired_rb_bytes >= RETIRED_RB_CAP_BYTES must fall back to synchronous readback_ranges"
        );
        let page0_sync = std::slice::from_raw_parts(base as *const u8, 256);
        assert!(page0_sync.iter().all(|&b| b == 0xAA), "synchronous cap fallback must still land VRAM bytes");
    }
}

/// Regression test for run-29 optimizations:
/// 1. `take_overlapping_zeros` extracts and merges only clears overlapping `[lo, hi)`, leaving
///    unrelated tile clears intact in `to_zero`.
/// 2. Uploading two dirty 64-byte chunks (chunks 0 and 2) NEVER bridges or clobbers an unchanged
///    GPU-written 64-byte gap (chunk 1) between them.
/// 3. A subsequent `readback_now_locked_on` on already-synchronized identical bytes skips writing
///    CPU memory (`sent_rev` stays unchanged, `MEM_WRITE_WATCH` is not dirtied) and reuses the TLS
///    wait event cleanly across consecutive waits.
#[test]
fn readback_now_preserves_gpu_written_clean_gap_and_skips_unchanged_rewrites() {
    use windows_sys::Win32::System::Memory::{GetWriteWatch, MEM_RELEASE, MEM_RESERVE};
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;

    // Part 1: scoped `take_overlapping_zeros` unit check.
    let mut to_zero: std::collections::BTreeSet<(usize, usize)> = std::collections::BTreeSet::new();
    to_zero.insert((0x10_0000, TILE));
    to_zero.insert((0x11_0000, PAGE));
    to_zero.insert((0x11_1000, PAGE));
    to_zero.insert((0x20_0000, TILE));
    let taken = take_overlapping_zeros(&mut to_zero, 0x11_0000, 0x11_2000);
    assert_eq!(taken, vec![(0x11_0000, 2 * PAGE)], "adjacent overlapping clears must merge");
    assert!(to_zero.contains(&(0x10_0000, TILE)), "unrelated lower tile clear must stay queued");
    assert!(to_zero.contains(&(0x20_0000, TILE)), "unrelated upper tile clear must stay queued");
    assert_eq!(to_zero.len(), 2);

    // Part 2 & 3: end-to-end GPU test with real MEM_WRITE_WATCH pages.
    unsafe {
        let dev = test_device();
        let base = VirtualAlloc(
            std::ptr::null(),
            2 * TILE,
            MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
            PAGE_READWRITE,
        ) as usize;
        assert!(base != 0 && base % TILE == 0);
        let mut reserved: Option<ID3D12Resource> = None;
        dev.CreateReservedResource(&buffer_desc((2 * TILE) as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
            .expect("CreateReservedResource");
        let win_res = reserved.expect("reserved buffer");
        let mut s = new_state(&dev, vec![(base, win_res.clone())]).expect("state");
        s.commit_range(base, 2 * TILE);
        s.flush_pending();
        let init_z = zero_runs(std::mem::take(&mut s.to_zero));
        if !init_z.is_empty() {
            assert!(matches!(s.upload_zeros(&init_z), UploadStep::Done(PreparationOutcome::Ready)));
        }
        assert!(s.wait_for(s.value));

        // GPU writes 0x55 into chunk 1 (`base + CHUNK..base + 2 * CHUNK`) while CPU still has zeros.
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(CHUNK as u64);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &d,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .expect("upload buf");
        let up = up.expect("upload buf");
        let mut up_ptr: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut up_ptr)).expect("Map");
        std::ptr::write_bytes(up_ptr as *mut u8, 0x55, CHUNK);
        up.Unmap(0, None);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&win_res, CHUNK as u64, &up, 0, CHUNK as u64);
        list.Close().expect("close");
        s.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        assert!(s.signal());
        assert!(s.wait_for(s.value));

        // CPU now writes chunks 0 (`0x11`) and 2 (`0x33`) of page 0, leaving chunk 1 untouched.
        std::ptr::write_bytes(base as *mut u8, 0x11, CHUNK);
        std::ptr::write_bytes((base + 2 * CHUNK) as *mut u8, 0x33, CHUNK);
        let title_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let _ = s.before_execute_on(&title_q, &[base], PAGE);
        assert!(s.wait_for(s.value));

        // Queue an unrelated clear on tile 1 to prove readback_now of tile 0 leaves tile 1's clear intact.
        s.to_zero.insert((base + TILE, TILE));
        let state = Arc::new(Mutex::new(Some(s)));
        struct Cleanup {
            state: Arc<Mutex<Option<State>>>,
            base: usize,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut old = self.state.lock().unwrap().take();
                if let Some(s) = old.as_mut() {
                    unsafe {
                        let _ = s.wait_for(s.value);
                    }
                }
                drop(old);
                unsafe {
                    let _ = VirtualFree(self.base as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _cleanup = Cleanup { state: Arc::clone(&state), base };

        // First readback of `[base, base + 3 * CHUNK)`: must land GPU-written chunk 1 (`0x55`)
        // intact between CPU-written chunks 0 (`0x11`) and 2 (`0x33`), and keep tile 1's clear.
        let (mut uploads, mut timing) = UploadGateTiming::acquire(true);
        let (ex1, prio1) =
            readback_now_locked_on(&state, base, 3 * CHUNK, READBACK_STAGING, 5000, &mut uploads, &mut timing, None);
        drop(ex1);
        apply_pending_priorities(prio1);
        assert!(std::slice::from_raw_parts(base as *const u8, CHUNK).iter().all(|&b| b == 0x11));
        assert!(
            std::slice::from_raw_parts((base + CHUNK) as *const u8, CHUNK).iter().all(|&b| b == 0x55),
            "GPU-written clean gap chunk 1 must NEVER be clobbered by uploading adjacent chunks 0 and 2"
        );
        assert!(std::slice::from_raw_parts((base + 2 * CHUNK) as *const u8, CHUNK).iter().all(|&b| b == 0x33));
        assert!(
            state.lock().unwrap().as_ref().unwrap().to_zero.contains(&(base + TILE, TILE)),
            "readback_now on tile 0 must not flush unrelated tile 1 pending clear"
        );

        // Reset MEM_WRITE_WATCH on page 0 and capture `sent_rev`. A second readback of the same
        // unchanged bytes must NOT write to `base` (zero MEM_WRITE_WATCH dirty pages, same `sent_rev`)!
        let mut addrs = [std::ptr::null_mut::<c_void>(); 4];
        let mut count = addrs.len();
        let mut gran = 0u32;
        assert_eq!(GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as *const c_void, PAGE, addrs.as_mut_ptr(), &mut count, &mut gran), 0);
        let rev_before = state.lock().unwrap().as_ref().unwrap().mapped[&base].sent_rev;

        let (ex2, prio2) =
            readback_now_locked_on(&state, base, 3 * CHUNK, READBACK_STAGING, 5000, &mut uploads, &mut timing, None);
        let _ = timing.finish();
        drop(uploads.take());
        drop(ex2);
        apply_pending_priorities(prio2);

        let rev_after = state.lock().unwrap().as_ref().unwrap().mapped[&base].sent_rev;
        assert_eq!(rev_after, rev_before, "unchanged readback must not rewrite CPU memory or bump sent_rev");
        let mut count2 = addrs.len();
        assert_eq!(GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as *const c_void, PAGE, addrs.as_mut_ptr(), &mut count2, &mut gran), 0);
        assert_eq!(count2, 0, "unchanged readback must NOT dirty MEM_WRITE_WATCH page");
    }
}

#[test]
fn rb_pool_trim_responds_to_non_local_and_dmem_pressure() {
    use crate::hle::d3d12x::governor::Level;
    use crate::hle::d3d12x::sparse::readbacks::should_trim_rb_pool;
    assert!(!should_trim_rb_pool(false, false, false, Level::Green));
    assert!(should_trim_rb_pool(true, false, false, Level::Green));
    assert!(should_trim_rb_pool(false, true, false, Level::Green));
    assert!(should_trim_rb_pool(false, false, true, Level::Green));
    assert!(should_trim_rb_pool(false, false, false, Level::Soft));
    assert!(should_trim_rb_pool(false, false, false, Level::Hard));
    assert!(should_trim_rb_pool(false, false, false, Level::Critical));
}

#[test]
fn sync_readback_reclaim_requires_buffer_pressure_and_completed_fence() {
    assert!(!can_reclaim_sync_readback(false, true, 10, 5));
    assert!(!can_reclaim_sync_readback(true, false, 10, 5));
    assert!(!can_reclaim_sync_readback(true, true, 4, 5));
    assert!(can_reclaim_sync_readback(true, true, 5, 5));
    assert!(can_reclaim_sync_readback(true, true, 10, 5));
    assert!(can_reclaim_sync_readback(true, true, 0, 0));
}

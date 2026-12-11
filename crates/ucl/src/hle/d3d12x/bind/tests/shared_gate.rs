use super::*;

#[test]
fn shared_two_pass_gate_orders_foreign_queue_and_disables_sharing() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, rb1, sh1) = record_shared_copy_list(&dev, 0x1111_1111, 0);
        let (a2, l2, _u2, rb2, sh2) = record_shared_copy_list(&dev, 0x2222_2222, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2));
        note_two_pass_queue_use(dev_key, q1.as_raw() as usize);

        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let raw1 = l1.as_raw();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[raw1],
                std::time::Duration::from_secs(5),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });

        // Helper thread submits L2 on Q2 while Q1 is held by hold_f.
        let q2_executed = Arc::new(AtomicBool::new(false));
        let q2_seen_hold = Arc::new(AtomicU64::new(0));
        let q2_marks_locked = Arc::new(AtomicBool::new(false));
        let exec_t = Arc::clone(&q2_executed);
        let seen_hold_t = Arc::clone(&q2_seen_hold);
        let marks_locked_t = Arc::clone(&q2_marks_locked);
        let hold_f_t = hold_f.clone();
        let sh2_t = Arc::clone(&sh2);
        let budget_t = Arc::clone(&budget);
        let timeouts_t = Arc::clone(&timeouts);
        let q2_t = q2.clone();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        let raw2_addr = l2.as_raw() as usize;
        let worker = std::thread::spawn(move || {
            let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();
            let raw2 = raw2_addr as *mut c_void;
            super::super::super::queue_submit::with(q2_t.as_raw() as usize, || {
                assert!(gate2.submit_with_shared_wait(
                    q2_t.as_raw(),
                    &[raw2],
                    std::time::Duration::from_secs(5),
                    &budget_t,
                    &timeouts_t,
                    || {},
                    || {
                        seen_hold_t.store(hold_f_t.GetCompletedValue(), Ordering::Release);
                        marks_locked_t.store(sh2_t.marks.try_lock().is_err(), Ordering::Release);
                        exec_t.store(true, Ordering::Release);
                        q2_t.ExecuteCommandLists(&[Some(cl2.clone())]);
                    },
                ));
            });
        });

        let wait_start = std::time::Instant::now();
        while !sh1.off.load(Ordering::Acquire) && !q2_executed.load(Ordering::Acquire) {
            assert!(wait_start.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!q2_executed.load(Ordering::Acquire), "Q2 Execute must wait until Q1's mark completes");
        assert!(sh1.off.load(Ordering::Acquire), "conflict must set off immediately");

        // A new recording must fall back to a per-list buffer while/after conflict.
        let a3: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l3: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a3, None).unwrap();
        let raw3 = l3.as_raw();
        super::super::super::list_x::on_create(raw3, a3.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw3, a3.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw3, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_none(),
            "new recording after foreign-queue conflict must take a per-list buffer"
        );

        // Release Q1 -> Q1 finishes, then Q2 executes and finishes, both with intact GPU results.
        hold_f.Signal(1).unwrap();
        worker.join().unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);

        assert!(q2_executed.load(Ordering::Acquire));
        assert_eq!(q2_seen_hold.load(Ordering::Acquire), 1, "Q2 Execute must run only after hold_f was signalled");
        assert!(q2_marks_locked.load(Ordering::Acquire), "marks lock must remain held across Execute");
        assert_eq!(timeouts.load(Ordering::Relaxed), 0);
        assert_eq!(read_buf_u32(&rb1), 0x1111_1111);
        assert_eq!(read_buf_u32(&rb2), 0x2222_2222);

        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        cleanup_test_list(&l3, &a3);
        drop((sh1, sh2));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_keeps_per_queue_marks_across_timeout() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let f_q2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f_hold: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, rb1, sh1) = record_shared_copy_list(&dev, 0xAAAA_0001, 0);
        let (a2a, l2a, _u2a, _rb2a, sh2a) = record_shared_copy_list(&dev, 0xBBBB_0002, 0);
        let (a2b, l2b, _u2b, rb2b, sh2b) = record_shared_copy_list(&dev, 0xCCCC_0003, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2a));
        assert!(Arc::ptr_eq(&sh1, &sh2b));

        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&f_q2, 1).unwrap();
            q1.Wait(&f_hold, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_secs(5),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });

        // Q2's first draw hits the short timeout, proceeds without hanging, then signals f_q2.
        let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl2a: ID3D12CommandList = l2a.cast().unwrap();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2a.as_raw()],
                std::time::Duration::from_millis(30),
                &budget,
                &timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2a.clone())]),
            ));
            q2.Signal(&f_q2, 1).unwrap();
        });
        assert_eq!(timeouts.load(Ordering::Relaxed), 1);

        // Q2's second draw MUST still see Q1's mark in `marks` (fails if a single "last" mark
        // was overwritten by Q2's first draw).
        let polls_before = SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire);
        let q2b_exec = Arc::new(AtomicBool::new(false));
        let q2b_seen_hold = Arc::new(AtomicU64::new(0));
        let q2b_exec_t = Arc::clone(&q2b_exec);
        let q2b_seen_hold_t = Arc::clone(&q2b_seen_hold);
        let f_hold_t = f_hold.clone();
        let budget_t = Arc::clone(&budget);
        let timeouts_t = Arc::clone(&timeouts);
        let q2_t = q2.clone();
        let cl2b: ID3D12CommandList = l2b.cast().unwrap();
        let raw2b_addr = l2b.as_raw() as usize;
        let worker = std::thread::spawn(move || {
            let raw2b = raw2b_addr as *mut c_void;
            super::super::super::queue_submit::with(q2_t.as_raw() as usize, || {
                assert!(gate2.submit_with_shared_wait(
                    q2_t.as_raw(),
                    &[raw2b],
                    std::time::Duration::from_secs(5),
                    &budget_t,
                    &timeouts_t,
                    || {},
                    || {
                        q2b_seen_hold_t.store(f_hold_t.GetCompletedValue(), Ordering::Release);
                        q2b_exec_t.store(true, Ordering::Release);
                        q2_t.ExecuteCommandLists(&[Some(cl2b.clone())]);
                    },
                ));
            });
        });

        let wait_start = std::time::Instant::now();
        while SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire) == polls_before
            && !q2b_exec.load(Ordering::Acquire)
        {
            assert!(wait_start.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!q2b_exec.load(Ordering::Acquire), "Q2's second draw must still wait for Q1's earlier mark");

        f_hold.Signal(1).unwrap();
        worker.join().unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);

        assert!(q2b_exec.load(Ordering::Acquire));
        assert_eq!(q2b_seen_hold.load(Ordering::Acquire), 1, "Q2's second draw must execute only after f_hold was signalled");
        assert_eq!(timeouts.load(Ordering::Relaxed), 1, "Q2's second draw should finish once Q1 completes without timing out");
        assert_eq!(read_buf_u32(&rb1), 0xAAAA_0001);
        assert_eq!(read_buf_u32(&rb2b), 0xCCCC_0003);

        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2a, &a2a);
        cleanup_test_list(&l2b, &a2b);
        drop((sh1, sh2a, sh2b));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_three_queue_chain_does_not_hang() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let q3 = TestQueue::new(&dev);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let g: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 1, 0);
        let (a2, l2, _u2, _rb2, sh2) = record_shared_copy_list(&dev, 2, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2));

        let budget = AtomicU64::new(5_000_000);
        let timeouts = AtomicU64::new(0);
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();

        // Q1 waits F and submits L1; Q3 waits G and signals F; Q2 submits L2 (bounded wait) then signals G.
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&f, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(40),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });
        q3.Wait(&g, 1).unwrap();
        q3.Signal(&f, 1).unwrap();

        let cl2: ID3D12CommandList = l2.cast().unwrap();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2.as_raw()],
                std::time::Duration::from_millis(40),
                &budget,
                &timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2.clone())]),
            ));
            q2.Signal(&g, 1).unwrap();
        });

        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        drain_queue(&dev, &q3);
        assert_eq!(timeouts.load(Ordering::Relaxed), 1);

        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        drop((sh1, sh2));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_timeout_counts_lists_and_caps_total_budget() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let q3 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hold_f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 0x10, 0);
        let (a1b, l1b, _u1b, _rb1b, sh1b) = record_shared_copy_list(&dev, 0x11, 0);
        let (a2a, l2a, _u2a, _rb2a, sh2a) = record_shared_copy_list(&dev, 0x20, 0);
        let (a2b, l2b, _u2b, _rb2b, sh2b) = record_shared_copy_list(&dev, 0x21, 0);
        assert!(Arc::ptr_eq(&sh1, &sh1b));
        assert!(Arc::ptr_eq(&sh1, &sh2a));
        assert!(Arc::ptr_eq(&sh1, &sh2b));

        let budget = AtomicU64::new(60_000); // 60 ms total process budget
        let timeouts = AtomicU64::new(0);
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();

        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(60),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });

        // Pre-recorded shared list on Q2 times out after 60 ms; Q3 signals hold_f while Q2 is in flight.
        let cl2a: ID3D12CommandList = l2a.cast().unwrap();
        let t0 = std::time::Instant::now();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2a.as_raw()],
                std::time::Duration::from_millis(60),
                &budget,
                &timeouts,
                || {},
                || {
                    q2.ExecuteCommandLists(&[Some(cl2a.clone())]);
                    q3.Signal(&hold_f, 1).unwrap();
                },
            ));
        });
        let elapsed1 = t0.elapsed();
        assert!(elapsed1 >= std::time::Duration::from_millis(50), "wait must last its limit, took {elapsed1:?}");
        assert!(sh1.off.load(Ordering::Acquire));
        assert_eq!(timeouts.load(Ordering::Relaxed), 1, "warning must count the 1 timed-out list");

        // Next recordings must take private buffers.
        let a_next: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l_next: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_next, None).unwrap();
        let raw_next = l_next.as_raw();
        super::super::super::list_x::on_create(raw_next, a_next.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw_next, a_next.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw_next, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_none()
        );

        // Once the total budget is exhausted, a further pre-recorded shared list goes immediately
        // without waiting and increments the warning count.
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        drain_queue(&dev, &q3);
        let cl1b: ID3D12CommandList = l1b.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f2, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1b.as_raw()],
                std::time::Duration::from_secs(5),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1b.clone())]),
            ));
        });
        assert_eq!(budget.load(Ordering::Acquire), 0, "total wait budget should be exhausted");
        let cl2b: ID3D12CommandList = l2b.cast().unwrap();
        let t1 = std::time::Instant::now();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2b.as_raw()],
                std::time::Duration::from_secs(5),
                &budget,
                &timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2b.clone())]),
            ));
        });
        let elapsed2 = t1.elapsed();
        assert!(elapsed2 < std::time::Duration::from_secs(2), "exhausted total budget must skip waiting, took {elapsed2:?}");
        assert_eq!(timeouts.load(Ordering::Relaxed), 2);

        hold_f2.Signal(1).unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l1b, &a1b);
        cleanup_test_list(&l2a, &a2a);
        cleanup_test_list(&l2b, &a2b);
        cleanup_test_list(&l_next, &a_next);
        drop((sh1, sh1b, sh2a, sh2b));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_unknown_mark_waits_until_later_mark_completes() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 0x31, 0);
        let (a2a, l2a, _u2a, _rb2a, sh2a) = record_shared_copy_list(&dev, 0x32, 0);
        let (a2b, l2b, _u2b, _rb2b, sh2b) = record_shared_copy_list(&dev, 0x33, 0);
        let (a2c, l2c, _u2c, _rb2c, sh2c) = record_shared_copy_list(&dev, 0x34, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2a));
        assert!(Arc::ptr_eq(&sh1, &sh2b));
        assert!(Arc::ptr_eq(&sh1, &sh2c));

        // Plain non-shared list to later establish a good mark on Q1.
        let a_plain: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l_plain: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_plain, None).unwrap();
        super::super::super::list_x::on_create(l_plain.as_raw(), a_plain.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(l_plain.as_raw(), a_plain.as_raw() as usize, 0);
        l_plain.Close().unwrap();

        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();

        // Inject a signal failure on Q1 after Execute: records Unknown, sets off, gate stays usable.
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            super::super::super::alloc_pool::fail_next_signal_for_test();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(60),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });
        assert!(!gate1.failed(), "failed mark must leave SubmissionGate usable");
        assert!(sh1.off.load(Ordering::Acquire));

        // Even after Q1's actual GPU work finishes, Q1's mark is Unknown, so Q2's shared list waits.
        drain_queue(&dev, &q1);
        let cl2a: ID3D12CommandList = l2a.cast().unwrap();
        let t0 = std::time::Instant::now();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2a.as_raw()],
                std::time::Duration::from_millis(60),
                &budget,
                &timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2a.clone())]),
            ));
        });
        let elapsed_unknown = t0.elapsed();
        assert!(
            elapsed_unknown >= std::time::Duration::from_millis(50),
            "Q2 must wait while Q1 has an Unknown mark, took {elapsed_unknown:?}"
        );
        assert_eq!(timeouts.load(Ordering::Relaxed), 1);

        // Hold Q1 before a later plain list whose Signal succeeds: Unknown is replaced by a
        // pending Done mark (not deleted), and Q2 must wait until that Done mark completes.
        let hold_plain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let q1_key = q1.as_raw() as usize;
        let cl_plain: ID3D12CommandList = l_plain.cast().unwrap();
        super::super::super::queue_submit::with(q1_key, || {
            q1.Wait(&hold_plain, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l_plain.as_raw()],
                std::time::Duration::from_millis(60),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl_plain.clone())]),
            ));
        });
        {
            let marks = sh1.marks.lock().unwrap();
            assert!(
                marks.iter().any(|(q, m)| *q == q1_key
                    && matches!(m, SharedMark::Done(f, v) if fence_state(f, *v) == FenceState::Pending)),
                "later good mark on Q1 must replace Unknown with a pending Done mark"
            );
        }

        let polls_before = SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire);
        let q2c_exec = Arc::new(AtomicBool::new(false));
        let q2c_seen_hold = Arc::new(AtomicU64::new(0));
        let q2c_exec_t = Arc::clone(&q2c_exec);
        let q2c_seen_hold_t = Arc::clone(&q2c_seen_hold);
        let hold_plain_t = hold_plain.clone();
        let budget_t = Arc::clone(&budget);
        let timeouts_t = Arc::clone(&timeouts);
        let q2_t = q2.clone();
        let cl2c: ID3D12CommandList = l2c.cast().unwrap();
        let raw2c_addr = l2c.as_raw() as usize;
        let worker = std::thread::spawn(move || {
            let mut gate_c = super::super::super::alloc_pool::SubmissionGate::default();
            let raw2c = raw2c_addr as *mut c_void;
            super::super::super::queue_submit::with(q2_t.as_raw() as usize, || {
                assert!(gate_c.submit_with_shared_wait(
                    q2_t.as_raw(),
                    &[raw2c],
                    std::time::Duration::from_secs(5),
                    &budget_t,
                    &timeouts_t,
                    || {},
                    || {
                        q2c_seen_hold_t.store(hold_plain_t.GetCompletedValue(), Ordering::Release);
                        q2c_exec_t.store(true, Ordering::Release);
                        q2_t.ExecuteCommandLists(&[Some(cl2c.clone())]);
                    },
                ));
            });
        });
        let spin = std::time::Instant::now();
        while SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire) == polls_before
            && !q2c_exec.load(Ordering::Acquire)
        {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!q2c_exec.load(Ordering::Acquire), "Q2 must wait for Q1's replacement pending Done mark");
        hold_plain.Signal(1).unwrap();
        worker.join().unwrap();
        assert_eq!(q2c_seen_hold.load(Ordering::Acquire), 1, "Q2 must execute only after hold_plain signalled");
        assert_eq!(timeouts.load(Ordering::Relaxed), 1, "waiting for completed replacement Done mark must not time out");
        drain_queue(&dev, &q1);

        // Once Q1's replacement Done mark has completed, Q2's next shared list does not wait
        // and leaves the wait budget untouched.
        let budget_before = budget.load(Ordering::Acquire);
        let cl2b: ID3D12CommandList = l2b.cast().unwrap();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2b.as_raw()],
                std::time::Duration::from_secs(5),
                &budget,
                &timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2b.clone())]),
            ));
        });
        assert_eq!(
            budget.load(Ordering::Acquire),
            budget_before,
            "Q2 must not spend wait budget after Q1's replacement mark completed"
        );
        assert_eq!(timeouts.load(Ordering::Relaxed), 1);

        drain_queue(&dev, &q2);
        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2a, &a2a);
        cleanup_test_list(&l2b, &a2b);
        cleanup_test_list(&l2c, &a2c);
        cleanup_test_list(&l_plain, &a_plain);
        drop((sh1, sh2a, sh2b, sh2c));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_concurrent_foreign_submits_share_total_budget() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let q3 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hold_f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 0x41, 0);
        let (a1b, l1b, _u1b, _rb1b, sh1b) = record_shared_copy_list(&dev, 0x42, 0);
        let (a2, l2, _u2, _rb2, sh2) = record_shared_copy_list(&dev, 0x43, 0);
        let (a2b, l2b, _u2b, _rb2b, sh2b) = record_shared_copy_list(&dev, 0x44, 0);
        let (a3, l3, _u3, _rb3, sh3) = record_shared_copy_list(&dev, 0x45, 0);
        assert!(Arc::ptr_eq(&sh1, &sh1b));
        assert!(Arc::ptr_eq(&sh1, &sh2));
        assert!(Arc::ptr_eq(&sh1, &sh2b));
        assert!(Arc::ptr_eq(&sh1, &sh3));

        let budget = Arc::new(AtomicU64::new(80_000)); // 80 ms total, less than one 200 ms submit limit
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(200),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });

        // Two foreign queues submit concurrently against 80 ms remaining budget with 200 ms
        // per-submit limits: only one waiter may reserve the 80 ms; the other must not overspend.
        let start_barrier = Arc::new(std::sync::Barrier::new(2));
        let run_foreign = |q: ID3D12CommandQueue, list_raw: usize, cl: ID3D12CommandList| {
            let b = Arc::clone(&start_barrier);
            let budget_t = Arc::clone(&budget);
            let timeouts_t = Arc::clone(&timeouts);
            std::thread::spawn(move || {
                let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
                b.wait();
                let t0 = std::time::Instant::now();
                super::super::super::queue_submit::with(q.as_raw() as usize, || {
                    assert!(gate.submit_with_shared_wait(
                        q.as_raw(),
                        &[list_raw as *mut c_void],
                        std::time::Duration::from_millis(200),
                        &budget_t,
                        &timeouts_t,
                        || {},
                        || q.ExecuteCommandLists(&[Some(cl.clone())]),
                    ));
                });
                t0.elapsed()
            })
        };
        let t_q2 = run_foreign(q2.clone(), l2.as_raw() as usize, l2.cast().unwrap());
        let t_q3 = run_foreign(q3.clone(), l3.as_raw() as usize, l3.cast().unwrap());
        let d2 = t_q2.join().unwrap();
        let d3 = t_q3.join().unwrap();
        let longer = d2.max(d3);
        let shorter = d2.min(d3);
        assert!(longer >= std::time::Duration::from_millis(65), "one waiter must use the 80 ms budget (d2={d2:?}, d3={d3:?})");
        assert!(shorter < std::time::Duration::from_millis(45), "second concurrent waiter must not overspend the same budget (d2={d2:?}, d3={d3:?})");
        assert!(d2 + d3 < std::time::Duration::from_millis(140), "combined wait must stay near 80 ms (d2={d2:?}, d3={d3:?})");
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(timeouts.load(Ordering::Relaxed), 2);

        hold_f.Signal(1).unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        drain_queue(&dev, &q3);

        // Early completion refunds the unused portion of the reserved budget.
        let refund_budget = Arc::new(AtomicU64::new(500_000)); // 500 ms
        let refund_timeouts = Arc::new(AtomicU64::new(0));
        let cl1b: ID3D12CommandList = l1b.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f2, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1b.as_raw()],
                std::time::Duration::from_millis(400),
                &refund_budget,
                &refund_timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1b.clone())]),
            ));
        });
        let hold_f2_t = hold_f2.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            hold_f2_t.Signal(1).unwrap();
        });
        let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl2b: ID3D12CommandList = l2b.cast().unwrap();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate2.submit_with_shared_wait(
                q2.as_raw(),
                &[l2b.as_raw()],
                std::time::Duration::from_millis(400),
                &refund_budget,
                &refund_timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl2b.clone())]),
            ));
        });
        releaser.join().unwrap();
        assert_eq!(refund_timeouts.load(Ordering::Relaxed), 0);
        let refund_left = refund_budget.load(Ordering::Acquire);
        assert!(
            refund_left > 300_000 && refund_left <= 500_000,
            "unused portion of the 400 ms reservation must be refunded once without exceeding initial budget, left {refund_left} us",
        );

        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l1b, &a1b);
        cleanup_test_list(&l2, &a2);
        cleanup_test_list(&l2b, &a2b);
        cleanup_test_list(&l3, &a3);
        drop((sh1, sh1b, sh2, sh2b, sh3));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_wait_budget_lease_refunds_unused_portion_once() {
    let budget = AtomicU64::new(500_000);
    let mut lease = SharedWaitBudgetLease::reserve(&budget, 400_000).expect("reserve");
    assert_eq!(budget.load(Ordering::Acquire), 100_000);
    lease.record_poll(std::time::Duration::from_millis(20));
    assert_eq!(lease.finish(), std::time::Duration::from_millis(20));
    assert_eq!(budget.load(Ordering::Acquire), 480_000, "finish must refund exactly once");

    let budget_drop = AtomicU64::new(500_000);
    {
        let mut lease = SharedWaitBudgetLease::reserve(&budget_drop, 400_000).expect("reserve");
        lease.record_poll(std::time::Duration::from_millis(20));
    }
    assert_eq!(budget_drop.load(Ordering::Acquire), 480_000, "drop must refund unused portion once");

    let budget_spent = AtomicU64::new(500_000);
    let mut lease = SharedWaitBudgetLease::reserve(&budget_spent, 400_000).expect("reserve");
    lease.record_poll(std::time::Duration::from_millis(500));
    assert!(lease.remaining.is_zero());
    assert_eq!(lease.finish(), std::time::Duration::from_millis(500));
    assert_eq!(budget_spent.load(Ordering::Acquire), 100_000, "exhausted lease refunds nothing");
}

#[test]
fn shared_two_pass_gate_wait_limit_excludes_time_blocked_on_marks_lock() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hold_f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hold_f3: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 0x51, 0);
        let (a2, l2, _u2, _rb2, sh2) = record_shared_copy_list(&dev, 0x52, 0);
        let (a1b, l1b, _u1b, _rb1b, sh1b) = record_shared_copy_list(&dev, 0x53, 0);
        let (a3, l3, _u3, _rb3, sh3) = record_shared_copy_list(&dev, 0x54, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2) && Arc::ptr_eq(&sh1, &sh1b) && Arc::ptr_eq(&sh1, &sh3));

        // Phase 1: contention on the initial `marks` lock before polling begins.
        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(50),
                &budget,
                &timeouts,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1.clone())]),
            ));
        });

        // Hold `marks` longer than Q2's 50 ms wait limit while Q2 blocks waiting to lock `marks`.
        let marks_guard = sh1.marks.lock().unwrap();
        let entered = Arc::new(AtomicBool::new(false));
        let entered_t = Arc::clone(&entered);
        let budget_t = Arc::clone(&budget);
        let timeouts_t = Arc::clone(&timeouts);
        let q2_t = q2.clone();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        let raw2_addr = l2.as_raw() as usize;
        let worker = std::thread::spawn(move || {
            let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();
            let raw2 = raw2_addr as *mut c_void;
            super::super::super::queue_submit::with(q2_t.as_raw() as usize, || {
                assert!(gate2.submit_with_shared_wait(
                    q2_t.as_raw(),
                    &[raw2],
                    std::time::Duration::from_millis(50),
                    &budget_t,
                    &timeouts_t,
                    || entered_t.store(true, Ordering::Release),
                    || q2_t.ExecuteCommandLists(&[Some(cl2.clone())]),
                ));
            });
            std::time::Instant::now()
        });

        let spin = std::time::Instant::now();
        while !entered.load(Ordering::Acquire) {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(80));
        let unlocked_at = std::time::Instant::now();
        drop(marks_guard);

        let finished_at = worker.join().unwrap();
        let after_unlock = finished_at.saturating_duration_since(unlocked_at);
        assert!(
            after_unlock >= std::time::Duration::from_millis(40),
            "time blocked waiting for marks must not consume the 50 ms poll limit (polled {after_unlock:?})"
        );
        assert_eq!(timeouts.load(Ordering::Relaxed), 1);

        hold_f.Signal(1).unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);

        // Phase 2: contention on the re-lock of `marks` after a first poll round completes.
        let budget2 = Arc::new(AtomicU64::new(5_000_000));
        let timeouts2 = Arc::new(AtomicU64::new(0));
        let cl1b: ID3D12CommandList = l1b.cast().unwrap();
        super::super::super::queue_submit::with(q1.as_raw() as usize, || {
            q1.Wait(&hold_f2, 1).unwrap();
            assert!(gate1.submit_with_shared_wait(
                q1.as_raw(),
                &[l1b.as_raw()],
                std::time::Duration::from_millis(400),
                &budget2,
                &timeouts2,
                || {},
                || q1.ExecuteCommandLists(&[Some(cl1b.clone())]),
            ));
        });

        let polls_before = SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire);
        let executed2 = Arc::new(AtomicBool::new(false));
        let executed2_t = Arc::clone(&executed2);
        let budget2_t = Arc::clone(&budget2);
        let timeouts2_t = Arc::clone(&timeouts2);
        let q2_t2 = q2.clone();
        let cl3: ID3D12CommandList = l3.cast().unwrap();
        let raw3_addr = l3.as_raw() as usize;
        let worker2 = std::thread::spawn(move || {
            let mut gate3 = super::super::super::alloc_pool::SubmissionGate::default();
            let raw3 = raw3_addr as *mut c_void;
            super::super::super::queue_submit::with(q2_t2.as_raw() as usize, || {
                assert!(gate3.submit_with_shared_wait(
                    q2_t2.as_raw(),
                    &[raw3],
                    std::time::Duration::from_millis(400),
                    &budget2_t,
                    &timeouts2_t,
                    || {},
                    || {
                        executed2_t.store(true, Ordering::Release);
                        q2_t2.ExecuteCommandLists(&[Some(cl3.clone())]);
                    },
                ));
            });
        });

        let spin = std::time::Instant::now();
        while SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire) == polls_before {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        // Acquire `marks` right after Q2 drops it to poll; install a second pending foreign mark,
        // complete Q1 so Q2 blocks on the re-lock, and hold `marks` past Q2's 400 ms limit.
        let polls_mid = {
            let mut marks_guard = sh1.marks.lock().unwrap();
            marks_guard.push((0x7650_0099usize, SharedMark::Done(hold_f3.clone(), 1)));
            hold_f2.Signal(1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(550));
            SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire)
        };
        let spin = std::time::Instant::now();
        while SHARED_WAIT_POLLS_FOR_TEST.load(Ordering::Acquire) == polls_mid && !executed2.load(Ordering::Acquire) {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(
            !executed2.load(Ordering::Acquire),
            "time blocked re-locking marks must not expire Q2's poll limit before polling the new pending mark"
        );
        hold_f3.Signal(1).unwrap();
        worker2.join().unwrap();
        assert_eq!(timeouts2.load(Ordering::Relaxed), 0);

        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        cleanup_test_list(&l1b, &a1b);
        cleanup_test_list(&l3, &a3);
        drop((sh1, sh2, sh1b, sh3));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_same_queue_overlap_does_not_wait_or_disable_sharing() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, rb1, sh1) = record_shared_copy_list(&dev, 0x7100_0001, 0);
        let (a2, l2, _u2, rb2, sh2) = record_shared_copy_list(&dev, 0x7100_0002, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2));

        let budget = AtomicU64::new(5_000_000);
        let timeouts = AtomicU64::new(0);
        let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
        let q1_key = q1.as_raw() as usize;

        let mut l1_exec = false;
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        super::super::super::queue_submit::with(q1_key, || {
            q1.Wait(&hold_f, 1).unwrap();
            assert!(gate.submit_with_shared_wait(
                q1.as_raw(),
                &[l1.as_raw()],
                std::time::Duration::from_millis(500),
                &budget,
                &timeouts,
                || {},
                || {
                    l1_exec = true;
                    q1.ExecuteCommandLists(&[Some(cl1.clone())]);
                },
            ));
        });
        assert!(l1_exec);
        let val1 = {
            let marks = sh1.marks.lock().unwrap();
            assert_eq!(marks.len(), 1);
            match &marks[0] {
                (q, SharedMark::Done(f, v)) if *q == q1_key => {
                    assert_eq!(fence_state(f, *v), FenceState::Pending);
                    *v
                }
                _ => panic!("expected one pending Done mark for Q1"),
            }
        };

        // Submit a second shared list on the SAME queue while L1 is still held by hold_f:
        // must not wait, must not spend budget, must not set `off`, and must advance Q1's mark.
        let mut l2_exec = false;
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        super::super::super::queue_submit::with(q1_key, || {
            assert!(gate.submit_with_shared_wait(
                q1.as_raw(),
                &[l2.as_raw()],
                std::time::Duration::from_millis(500),
                &budget,
                &timeouts,
                || {},
                || {
                    l2_exec = true;
                    q1.ExecuteCommandLists(&[Some(cl2.clone())]);
                },
            ));
        });
        assert!(l2_exec, "second shared list on same queue must execute immediately");
        assert_eq!(budget.load(Ordering::Acquire), 5_000_000, "same-queue overlap must not consume wait budget");
        assert_eq!(timeouts.load(Ordering::Relaxed), 0, "same-queue overlap must not time out");
        assert!(!sh1.off.load(Ordering::Acquire), "same-queue overlap must keep sharing enabled");
        {
            let marks = sh1.marks.lock().unwrap();
            assert_eq!(marks.len(), 1, "marks must keep a single entry for Q1");
            match &marks[0] {
                (q, SharedMark::Done(f, v)) if *q == q1_key => {
                    assert_eq!(fence_state(f, *v), FenceState::Pending);
                    assert!(*v > val1, "Q1 mark must advance to the second submit's value ({v} > {val1})");
                }
                _ => panic!("expected updated Done mark for Q1"),
            }
        }

        // A new recording must still take the shared buffer.
        let (a3, l3, _u3, _rb3, sh3) = record_shared_copy_list(&dev, 0x7100_0003, 0);
        assert!(Arc::ptr_eq(&sh1, &sh3), "new recording after same-queue overlap must still share");

        hold_f.Signal(1).unwrap();
        drain_queue(&dev, &q1);
        assert_eq!(read_buf_u32(&rb1), 0x7100_0001);
        assert_eq!(read_buf_u32(&rb2), 0x7100_0002);

        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        cleanup_test_list(&l3, &a3);
        drop((sh1, sh2, sh3));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gate_holds_marks_across_execute_and_signal() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, rb1, sh1) = record_shared_copy_list(&dev, 0x8100_0001, 0);
        let (a2, l2, _u2, rb2, sh2) = record_shared_copy_list(&dev, 0x8100_0002, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2));

        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let q1_in_exec = Arc::new(AtomicBool::new(false));
        let q1_exec_done = Arc::new(AtomicBool::new(false));
        let q2_in_prepare = Arc::new(AtomicBool::new(false));
        let q2_executed = Arc::new(AtomicBool::new(false));
        let q2_seen_hold = Arc::new(AtomicU64::new(0));
        let q2_marks_locked = Arc::new(AtomicBool::new(false));

        // Q1 starts Execute (held on hold_f), waits for Q2 to reach prepare and pauses briefly
        // while still inside Execute. Because `marks` stays held across Execute + Signal, Q2
        // cannot run until Q1 has recorded its mark AND hold_f has been signalled.
        let t_q1 = {
            let q1_t = q1.clone();
            let hold_t = hold_f.clone();
            let cl1: ID3D12CommandList = l1.cast().unwrap();
            let raw1_addr = l1.as_raw() as usize;
            let budget_t = Arc::clone(&budget);
            let timeouts_t = Arc::clone(&timeouts);
            let q1_in_exec_t = Arc::clone(&q1_in_exec);
            let q1_exec_done_t = Arc::clone(&q1_exec_done);
            let q2_in_prepare_t = Arc::clone(&q2_in_prepare);
            let q2_executed_t = Arc::clone(&q2_executed);
            std::thread::spawn(move || {
                let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
                let raw1 = raw1_addr as *mut c_void;
                super::super::super::queue_submit::with(q1_t.as_raw() as usize, || {
                    q1_t.Wait(&hold_t, 1).unwrap();
                    assert!(gate1.submit_with_shared_wait(
                        q1_t.as_raw(),
                        &[raw1],
                        std::time::Duration::from_secs(5),
                        &budget_t,
                        &timeouts_t,
                        || {},
                        || {
                            q1_in_exec_t.store(true, Ordering::Release);
                            let spin = std::time::Instant::now();
                            while !q2_in_prepare_t.load(Ordering::Acquire) {
                                assert!(spin.elapsed() < std::time::Duration::from_secs(5));
                                std::thread::yield_now();
                            }
                            std::thread::sleep(std::time::Duration::from_millis(40));
                            assert!(
                                !q2_executed_t.load(Ordering::Acquire),
                                "Q2 must not execute while Q1 still holds marks during Execute"
                            );
                            q1_t.ExecuteCommandLists(&[Some(cl1.clone())]);
                        },
                    ));
                });
                q1_exec_done_t.store(true, Ordering::Release);
            })
        };

        let spin = std::time::Instant::now();
        while !q1_in_exec.load(Ordering::Acquire) {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }

        let t_q2 = {
            let q2_t = q2.clone();
            let hold_t = hold_f.clone();
            let sh2_t = Arc::clone(&sh2);
            let cl2: ID3D12CommandList = l2.cast().unwrap();
            let raw2_addr = l2.as_raw() as usize;
            let budget_t = Arc::clone(&budget);
            let timeouts_t = Arc::clone(&timeouts);
            let q2_in_prepare_t = Arc::clone(&q2_in_prepare);
            let q2_executed_t = Arc::clone(&q2_executed);
            let q2_seen_hold_t = Arc::clone(&q2_seen_hold);
            let q2_marks_locked_t = Arc::clone(&q2_marks_locked);
            std::thread::spawn(move || {
                let mut gate2 = super::super::super::alloc_pool::SubmissionGate::default();
                let raw2 = raw2_addr as *mut c_void;
                super::super::super::queue_submit::with(q2_t.as_raw() as usize, || {
                    assert!(gate2.submit_with_shared_wait(
                        q2_t.as_raw(),
                        &[raw2],
                        std::time::Duration::from_secs(5),
                        &budget_t,
                        &timeouts_t,
                        || q2_in_prepare_t.store(true, Ordering::Release),
                        || {
                            q2_seen_hold_t.store(hold_t.GetCompletedValue(), Ordering::Release);
                            q2_marks_locked_t.store(sh2_t.marks.try_lock().is_err(), Ordering::Release);
                            q2_executed_t.store(true, Ordering::Release);
                            q2_t.ExecuteCommandLists(&[Some(cl2.clone())]);
                        },
                    ));
                });
            })
        };

        t_q1.join().unwrap();
        assert!(q1_exec_done.load(Ordering::Acquire));
        let spin2 = std::time::Instant::now();
        while !sh1.off.load(Ordering::Acquire) && !q2_executed.load(Ordering::Acquire) {
            assert!(spin2.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!q2_executed.load(Ordering::Acquire), "Q2 must wait for Q1's mark after Q1 releases marks");
        hold_f.Signal(1).unwrap();
        t_q2.join().unwrap();

        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);
        assert!(q2_executed.load(Ordering::Acquire));
        assert_eq!(q2_seen_hold.load(Ordering::Acquire), 1, "Q2 Execute must observe hold_f signalled");
        assert!(q2_marks_locked.load(Ordering::Acquire), "marks lock must stay held during Q2 Execute");
        assert_eq!(timeouts.load(Ordering::Relaxed), 0);
        assert_eq!(read_buf_u32(&rb1), 0x8100_0001);
        assert_eq!(read_buf_u32(&rb2), 0x8100_0002);

        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        drop((sh1, sh2));
        remove_shared_device_for_test(dev_key);
    }
}

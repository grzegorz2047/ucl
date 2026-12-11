use super::*;

#[test]
fn two_pass_shared_eligibility_matches_slicing_and_record_limits() {
    let mib = 1u64 << 20;
    let record_bytes = 64 << 10;
    let split = 1u32;
    let groups_32m = record_groups(INDIRECT_RECORDS, record_bytes, split);
    let groups_128m = record_groups(RECORD_MAX, record_bytes, split);
    assert_eq!(groups_32m as u64 * record_bytes, INDIRECT_RECORDS);
    assert_eq!(groups_128m as u64 * record_bytes, RECORD_MAX);

    // At 32 MiB: both MS and non-MS fit in the shared buffer.
    assert!(can_slice_two_pass_mesh("MS", groups_32m, record_bytes, split));
    assert!(!can_slice_two_pass_mesh("AS+MS", groups_32m, record_bytes, split));
    assert!(can_share_two_pass_records(INDIRECT_RECORDS, record_bytes, can_slice_two_pass_mesh("MS", groups_32m, record_bytes, split)));
    assert!(can_share_two_pass_records(INDIRECT_RECORDS, record_bytes, can_slice_two_pass_mesh("AS+MS", groups_32m, record_bytes, split)));

    // Just above 32 MiB (32 MiB + 1 B / + 1 group): MS slices and shares; non-MS uses per-list.
    assert!(can_slice_two_pass_mesh("MS", groups_32m + 1, record_bytes, split));
    assert!(!can_slice_two_pass_mesh("AS+MS", groups_32m + 1, record_bytes, split));
    assert!(can_share_two_pass_records(INDIRECT_RECORDS + 1, record_bytes, can_slice_two_pass_mesh("MS", groups_32m + 1, record_bytes, split)));
    assert!(!can_share_two_pass_records(INDIRECT_RECORDS + 1, record_bytes, can_slice_two_pass_mesh("AS+MS", groups_32m + 1, record_bytes, split)));

    // At RECORD_MAX group limit vs one group above it: MS slices up to RECORD_MAX, then falls
    // back to per-list so it does not keep only a quarter of the groups.
    assert!(can_slice_two_pass_mesh("MS", groups_128m, record_bytes, split));
    assert!(can_share_two_pass_records(RECORD_MAX, record_bytes, can_slice_two_pass_mesh("MS", groups_128m, record_bytes, split)));
    assert!(!can_slice_two_pass_mesh("MS", groups_128m + 1, record_bytes, split));
    assert!(!can_share_two_pass_records(
        (groups_128m + 1) as u64 * record_bytes,
        record_bytes,
        can_slice_two_pass_mesh("MS", groups_128m + 1, record_bytes, split),
    ));

    // Split > 1 lowers the X-dimension group cap for RECORD_MAX too.
    let split4_limit = record_groups(RECORD_MAX, 1024, 4);
    assert_eq!(split4_limit, 65_535 / 4);
    assert!(can_slice_two_pass_mesh("MS", split4_limit, 1024, 4));
    assert!(!can_slice_two_pass_mesh("MS", split4_limit + 1, 1024, 4));
    assert!(!can_share_two_pass_records(
        INDIRECT_RECORDS + 1,
        1024,
        can_slice_two_pass_mesh("MS", split4_limit + 1, 1024, 4),
    ));

    // Single record larger than 32 MiB cannot fit a slice in the shared buffer.
    assert!(!can_share_two_pass_records(40 * mib, 40 * mib, can_slice_two_pass_mesh("MS", 1, 40 * mib, 1)));
}

#[test]
fn shared_two_pass_learning_and_first_exception_behavior() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw = list.as_raw();
        super::super::super::list_x::on_create(raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw, alloc.as_raw() as usize, 0);

        // Case (iv): two queues take turns from the start -> no list ever holds Shared.
        let (done_f, _) = make_test_fence(1);
        for i in 0..8 {
            let buf = TwoPassBuf::make(&dev, RECORD_MIN, "learning private").unwrap();
            with(raw, |s| s.res_buf = Some(buf));
            track_two_pass_list(raw as usize);
            let q = if i % 2 == 0 { q1.as_raw() } else { q2.as_raw() };
            two_pass_submitted(q, Some(&done_f), 1, &[raw]);
            reset(raw, alloc.as_raw() as usize, 0);
            assert!(
                shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 4, || Some(dev.clone())).is_none(),
                "alternating queues must never enable sharing"
            );
            assert!(with(raw, |s| s.shared.is_none()));
        }

        // Case (v): SHARE_AFTER lists on one queue enables sharing; one list on a second queue
        // while the first queue is idle disables it for later recordings.
        remove_shared_device_for_test(dev_key);
        let share_after = 4u32;
        for i in 0..share_after {
            assert!(
                shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone())).is_none(),
                "must not share before {share_after} lists on one queue (at {i})"
            );
            let buf = TwoPassBuf::make(&dev, RECORD_MIN, "learning private").unwrap();
            with(raw, |s| s.res_buf = Some(buf));
            track_two_pass_list(raw as usize);
            two_pass_submitted(q1.as_raw(), Some(&done_f), 1, &[raw]);
            reset(raw, alloc.as_raw() as usize, 0);
        }

        // Next recording takes the shared buffer (shared-only: no private res_buf).
        let got = shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone()));
        assert!(got.is_some(), "recording after {share_after} single-queue lists must share");
        let sh_first = with(raw, |s| {
            assert!(s.res_buf.is_none());
            s.shared.clone().expect("State::shared set")
        });

        // A shared-only list submitted on the owner queue raises `seen` and keeps `off` false.
        two_pass_submitted(q1.as_raw(), Some(&done_f), 1, &[raw]);
        {
            let g = SHARED.lock().unwrap();
            let entry = g.as_ref().unwrap().get(&dev_key).unwrap();
            assert_eq!(entry.seen, share_after + 1, "shared-only submit on owner must increment seen");
            assert!(!entry.off, "shared-only submit on owner must leave off false");
        }
        assert!(!sh_first.off.load(Ordering::Acquire));

        // A shared-only list submitted on a second queue while q1 is idle permanently disables sharing
        // without touching the wait budget.
        let (a_shared_q2, l_shared_q2, _u_sq2, _rb_sq2, sh_sq2) = record_shared_copy_list(&dev, 0x55, share_after);
        assert!(Arc::ptr_eq(&sh_first, &sh_sq2));
        let idle_budget = AtomicU64::new(5_000_000);
        let idle_timeouts = AtomicU64::new(0);
        let mut gate_sq2 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl_sq2: ID3D12CommandList = l_shared_q2.cast().unwrap();
        super::super::super::queue_submit::with(q2.as_raw() as usize, || {
            assert!(gate_sq2.submit_with_shared_wait(
                q2.as_raw(),
                &[l_shared_q2.as_raw()],
                std::time::Duration::from_secs(5),
                &idle_budget,
                &idle_timeouts,
                || {},
                || q2.ExecuteCommandLists(&[Some(cl_sq2.clone())]),
            ));
        });
        drain_queue(&dev, &q2);
        assert_eq!(idle_budget.load(Ordering::Acquire), 5_000_000, "idle first queue must not consume wait budget");
        assert_eq!(idle_timeouts.load(Ordering::Relaxed), 0);
        assert!(sh_first.off.load(Ordering::Acquire), "shared-only submit on second queue must set off");

        // The already-open recording keeps its shared buffer even though `off` is now set.
        let kept = shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone()));
        assert!(kept.is_some());
        assert!(Arc::ptr_eq(&sh_first, &with(raw, |s| s.shared.clone().unwrap())));

        // Any new recording does not share.
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        let raw2 = list2.as_raw();
        super::super::super::list_x::on_create(raw2, alloc2.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw2, alloc2.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw2, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone())).is_none(),
            "new recording after second-queue shared-only submit must not share"
        );
        assert!(with(raw2, |s| s.shared.is_none()));

        // A private-buffer list on q2 while q1 is idle also disables sharing for good.
        remove_shared_device_for_test(dev_key);
        reset(raw, alloc.as_raw() as usize, 0);
        for _ in 0..share_after {
            let buf = TwoPassBuf::make(&dev, RECORD_MIN, "learning private 2").unwrap();
            with(raw, |s| s.res_buf = Some(buf));
            track_two_pass_list(raw as usize);
            two_pass_submitted(q1.as_raw(), Some(&done_f), 1, &[raw]);
            reset(raw, alloc.as_raw() as usize, 0);
        }
        let got2 = shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone()));
        assert!(got2.is_some());
        let sh_second = with(raw, |s| s.shared.clone().unwrap());
        reset(raw2, alloc2.as_raw() as usize, 0);
        let buf2 = TwoPassBuf::make(&dev, RECORD_MIN, "second queue private").unwrap();
        with(raw2, |s| s.res_buf = Some(buf2));
        track_two_pass_list(raw2 as usize);
        two_pass_submitted(q2.as_raw(), Some(&done_f), 1, &[raw2]);
        assert!(sh_second.off.load(Ordering::Acquire));
        reset(raw2, alloc2.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw2, 64 << 10, 64 << 10, true, false, true, || u64::MAX, share_after, || Some(dev.clone())).is_none(),
            "new recording after second-queue private submit must not share"
        );

        cleanup_test_list(&l_shared_q2, &a_shared_q2);
        cleanup_test_list(&list, &alloc);
        cleanup_test_list(&list2, &alloc2);
        drop((sh_first, sh_sq2, sh_second));
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_concurrent_first_request_and_cap_refusal() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let alloc1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list1: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc1, None).unwrap();
        let raw1 = list1.as_raw();
        super::super::super::list_x::on_create(raw1, alloc1.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw1, alloc1.as_raw() as usize, 0);

        // Creation refused under tight cap: falls back to per-list path, TP_REFUSED stays 0,
        // and 250 ms retry backoff prevents an immediate second creation attempt on a fresh recording.
        let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (16 << 20);
        let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);
        let made_before = TWO_PASS[TP_MADE].load(Ordering::Relaxed);
        assert!(
            shared_records_for_with(raw1, 64 << 10, 64 << 10, true, false, true, || tight_cap, 0, || Some(dev.clone())).is_none()
        );
        assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before, "shared cap refusal must not call refuse_two_pass");
        assert_eq!(TWO_PASS[TP_MADE].load(Ordering::Relaxed), made_before);
        reset(raw1, alloc1.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw1, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_none(),
            "retry backoff must skip creation for 250 ms"
        );

        // Two threads ask first at once: SHARED lock serializes creation so only 1 buffer is made.
        remove_shared_device_for_test(dev_key);
        reset(raw1, alloc1.as_raw() as usize, 0);
        let alloc2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list2: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc2, None).unwrap();
        let raw2 = list2.as_raw();
        super::super::super::list_x::on_create(raw2, alloc2.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw2, alloc2.as_raw() as usize, 0);

        let made_before = TWO_PASS[TP_MADE].load(Ordering::Relaxed);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let b2 = Arc::clone(&barrier);
        let d1 = dev.clone();
        let d2 = dev.clone();
        let p1 = raw1 as usize;
        let p2 = raw2 as usize;
        let t1 = std::thread::spawn(move || {
            b1.wait();
            shared_records_for_with(p1 as *mut c_void, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(d1)).is_some()
        });
        let t2 = std::thread::spawn(move || {
            b2.wait();
            shared_records_for_with(p2 as *mut c_void, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(d2)).is_some()
        });
        assert!(t1.join().unwrap());
        assert!(t2.join().unwrap());
        assert_eq!(TWO_PASS[TP_MADE].load(Ordering::Relaxed) - made_before, 1, "only one shared buffer may be created");
        let sh1 = with(raw1, |s| {
            assert!(s.res_buf.is_none());
            s.shared.clone().unwrap()
        });
        let sh2 = with(raw2, |s| {
            assert!(s.res_buf.is_none());
            s.shared.clone().unwrap()
        });
        assert!(Arc::ptr_eq(&sh1, &sh2));

        cleanup_test_list(&list1, &alloc1);
        cleanup_test_list(&list2, &alloc2);
        drop((sh1, sh2));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_plan_and_list_tracking_across_reset_split_forget_and_kickoff() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    let is_tracked = |list: *mut c_void| -> bool {
        TWO_PASS_LISTS
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|set| set.contains(&(list as usize)))
    };
    unsafe {
        remove_shared_device_for_test(dev_key);
        let a1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let a2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l1: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1, None).unwrap();
        let l2: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2, None).unwrap();
        let (raw1, raw2) = (l1.as_raw(), l2.as_raw());
        super::super::super::list_x::on_create(raw1, a1.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        super::super::super::list_x::on_create(raw2, a2.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw1, a1.as_raw() as usize, 0);
        reset(raw2, a2.as_raw() as usize, 0);

        // First shared draw after Reset starts with a barrier and puts a barrier after every pass.
        assert!(shared_records_for_with(raw1, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some());
        assert!(is_tracked(raw1), "list address must be in TWO_PASS_LISTS after taking Shared");
        assert!(with(raw1, |s| s.shared.is_some() && s.res_buf.is_none()));
        let plan1 = two_pass_plan(2, Records::Whole, with(raw1, |s| s.record_open));
        assert_eq!(plan1[0], TwoPassStep::Barrier, "first shared draw after Reset must start with a barrier");
        assert_eq!(
            &plan1[1..],
            &[
                TwoPassStep::Pass { k: 0, compute: true, region: WHOLE },
                TwoPassStep::Barrier,
                TwoPassStep::Pass { k: 0, compute: false, region: WHOLE },
                TwoPassStep::Barrier,
                TwoPassStep::Pass { k: 1, compute: true, region: WHOLE },
                TwoPassStep::Barrier,
                TwoPassStep::Pass { k: 1, compute: false, region: WHOLE },
                TwoPassStep::Barrier,
            ]
        );
        with(raw1, |s| {
            for &step in &plan1 {
                s.record_open = open_after(s.record_open, step);
            }
        });

        // Second shared draw in the same recording does NOT start with a barrier.
        assert!(shared_records_for_with(raw1, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some());
        let plan2 = two_pass_plan(1, Records::Whole, with(raw1, |s| s.record_open));
        assert_eq!(
            plan2,
            vec![
                TwoPassStep::Pass { k: 0, compute: true, region: WHOLE },
                TwoPassStep::Barrier,
                TwoPassStep::Pass { k: 0, compute: false, region: WHOLE },
                TwoPassStep::Barrier,
            ]
        );

        // Reset removes list's own address from TWO_PASS_LISTS; next shared draw starts with barrier again.
        reset(raw1, a1.as_raw() as usize, 0);
        assert!(!is_tracked(raw1), "Reset must remove shared-only list from TWO_PASS_LISTS");
        assert!(shared_records_for_with(raw1, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some());
        assert_eq!(two_pass_plan(1, Records::Whole, with(raw1, |s| s.record_open))[0], TwoPassStep::Barrier);

        // Split (`prepare_split`) clears destination's shared state and untracks its address; next
        // shared draw on destination starts with a leading barrier again.
        assert!(shared_records_for_with(raw2, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some());
        assert!(is_tracked(raw2));
        let prep = prepare_split(raw1, raw2, a2.as_raw() as usize);
        assert!(!is_tracked(raw2), "prepare_split must remove shared-only destination from TWO_PASS_LISTS");
        install_prepared_split(prep);
        assert!(shared_records_for_with(raw2, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some());
        assert!(is_tracked(raw2));
        assert_eq!(
            two_pass_plan(1, Records::Whole, with(raw2, |s| s.record_open))[0],
            TwoPassStep::Barrier,
            "first shared draw after prepare_split must start with a barrier"
        );

        // KickoffX-style mid-recording submit keeps the recording tracked, then Reset untracks it.
        let (done_f, _) = make_test_fence(1);
        two_pass_submitted(0x7500_AA01 as *mut c_void, Some(&done_f), 1, &[raw1]);
        assert!(is_tracked(raw1), "mid-recording KickoffX submit keeps shared list tracked until Reset");
        reset(raw1, a1.as_raw() as usize, 0);
        assert!(!is_tracked(raw1), "Reset after KickoffX must untrack list address");

        // `forget` untracks a shared-only list.
        forget(raw2);
        assert!(!is_tracked(raw2), "forget must untrack shared-only list address");

        cleanup_test_list(&l1, &a1);
        super::super::super::list_x::on_release(raw2 as usize);
        super::super::super::alloc_pool::remove_for_test(a2.as_raw() as usize);
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_production_submit_and_submit_receipted_record_marks_and_unknown() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let q1 = TestQueue::new(&dev);
        let hold_f1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let hold_f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (a1, l1, _u1, _rb1, sh1) = record_shared_copy_list(&dev, 0x61, 0);
        let (a2, l2, _u2, _rb2, sh2) = record_shared_copy_list(&dev, 0x62, 0);
        let (a3, l3, _u3, _rb3, sh3) = record_shared_copy_list(&dev, 0x63, 0);
        assert!(Arc::ptr_eq(&sh1, &sh2));
        assert!(Arc::ptr_eq(&sh1, &sh3));

        // 1. Production SubmissionGate::submit records Done for Q1.
        let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let q1_key = q1.as_raw() as usize;
        super::super::super::queue_submit::with(q1_key, || {
            q1.Wait(&hold_f1, 1).unwrap();
            assert!(gate.submit(q1.as_raw(), &[l1.as_raw()], || {}, || {
                q1.ExecuteCommandLists(&[Some(cl1.clone())]);
            }));
        });
        {
            let marks = sh1.marks.lock().unwrap();
            assert!(
                marks.iter().any(|(q, m)| *q == q1_key
                    && matches!(m, SharedMark::Done(f, v) if fence_state(f, *v) == FenceState::Pending)),
                "production SubmissionGate::submit must record a pending Done mark for Q1"
            );
        }
        hold_f1.Signal(1).unwrap();
        drain_queue(&dev, &q1);

        // 2. Production SubmissionGate::submit_receipted records Done for Q1 matching its receipt.
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        let receipt = super::super::super::queue_submit::with(q1_key, || {
            q1.Wait(&hold_f2, 1).unwrap();
            gate.submit_receipted(q1.as_raw(), &[l2.as_raw()], || {}, || {
                q1.ExecuteCommandLists(&[Some(cl2.clone())]);
            })
        });
        let receipt = match receipt {
            super::super::super::alloc_pool::ReceiptedSubmission::Executed(r) => r,
            other => panic!("expected Executed receipt, got {:?}", std::mem::discriminant(&other)),
        };
        {
            let marks = sh1.marks.lock().unwrap();
            assert!(
                marks.iter().any(|(q, m)| *q == q1_key
                    && matches!(m, SharedMark::Done(f, v) if fence_state(f, *v) == FenceState::Pending && *v == receipt.target_value())),
                "production SubmissionGate::submit_receipted must record Q1's exact Done mark"
            );
        }
        hold_f2.Signal(1).unwrap();
        drain_queue(&dev, &q1);

        // 3. Production SubmissionGate::submit_receipted with injected signal failure records Unknown and sets off.
        let mut gate_fail = super::super::super::alloc_pool::SubmissionGate::default();
        let cl3: ID3D12CommandList = l3.cast().unwrap();
        let res = super::super::super::queue_submit::with(q1_key, || {
            super::super::super::alloc_pool::fail_next_signal_for_test();
            gate_fail.submit_receipted(q1.as_raw(), &[l3.as_raw()], || {}, || {
                q1.ExecuteCommandLists(&[Some(cl3.clone())]);
            })
        });
        assert!(matches!(res, super::super::super::alloc_pool::ReceiptedSubmission::ExecutedUntracked));
        assert!(gate_fail.failed());
        assert!(sh1.off.load(Ordering::Acquire));
        {
            let marks = sh1.marks.lock().unwrap();
            assert!(
                marks.iter().any(|(q, m)| *q == q1_key && matches!(m, SharedMark::Unknown)),
                "failed submit_receipted must record SharedMark::Unknown for Q1"
            );
        }

        drain_queue(&dev, &q1);
        cleanup_test_list(&l1, &a1);
        cleanup_test_list(&l2, &a2);
        cleanup_test_list(&l3, &a3);
        drop((sh1, sh2, sh3));
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_refusal_is_remembered_per_recording_until_reset() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let raw = list.as_raw();
        super::super::super::list_x::on_create(raw, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        reset(raw, alloc.as_raw() as usize, 0);

        // Force `off` on this device via two queues.
        note_two_pass_queue_use(dev_key, 0x7610_0001);
        note_two_pass_queue_use(dev_key, 0x7610_0002);

        let mut dev_calls = 0u32;
        let mut cap_calls = 0u32;
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls += 1;
                    u64::MAX
                },
                0,
                || {
                    dev_calls += 1;
                    Some(dev.clone())
                },
            )
            .is_none()
        );
        assert_eq!(dev_calls, 1, "first eligible draw of a recording checks device once");
        assert_eq!(cap_calls, 0, "refused draw must not query budget cap");

        // Second eligible draw of the same recording remembers the refusal without calling device_of.
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls += 1;
                    u64::MAX
                },
                0,
                || {
                    dev_calls += 1;
                    Some(dev.clone())
                },
            )
            .is_none()
        );
        assert_eq!(dev_calls, 1, "remembered refusal must not call device_of again in the same recording");
        assert_eq!(cap_calls, 0);

        // Reset clears the remembered refusal so the next recording asks again.
        reset(raw, alloc.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls += 1;
                    u64::MAX
                },
                0,
                || {
                    dev_calls += 1;
                    Some(dev.clone())
                },
            )
            .is_none()
        );
        assert_eq!(dev_calls, 2, "reset must clear remembered refusal");
        assert_eq!(cap_calls, 0);

        // `prepare_split` (`inherit_for_split`) must also clear remembered refusal while `off` is set.
        inherit_for_split(raw, raw, alloc.as_raw() as usize);
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls += 1;
                    u64::MAX
                },
                0,
                || {
                    dev_calls += 1;
                    Some(dev.clone())
                },
            )
            .is_none()
        );
        assert_eq!(dev_calls, 3, "prepare_split must clear remembered refusal");
        assert_eq!(cap_calls, 0);

        // Transient cap refusal (Ok(None) / RetryAfter) must NOT pin `shared_refused` on the recording:
        // once the retry backoff expires, a later draw in the same recording can share without a reset.
        remove_shared_device_for_test(dev_key);
        reset(raw, alloc.as_raw() as usize, 0);
        assert!(
            shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || 0, 0, || Some(dev.clone())).is_none()
        );
        assert!(!with(raw, |s| s.shared_refused), "transient cap refusal must not set shared_refused");
        {
            let mut g = SHARED.lock().unwrap();
            let entry = g.as_mut().unwrap().get_mut(&dev_key).unwrap();
            entry.buf = Some(SharedBufSlot::RetryAfter(std::time::Instant::now() - std::time::Duration::from_secs(1)));
        }
        assert!(
            shared_records_for_with(raw, 64 << 10, 64 << 10, true, false, true, || u64::MAX, 0, || Some(dev.clone())).is_some(),
            "same recording must share once transient cap backoff expires"
        );

        // Draw-level refusal (non-MS draw > 32 MiB) must NOT set shared_refused for later draws.
        remove_shared_device_for_test(dev_key);
        reset(raw, alloc.as_raw() as usize, 0);
        let mut cap_calls_ok = 0u32;
        assert!(
            shared_records_for_with(
                raw,
                INDIRECT_RECORDS + (1 << 20),
                64 << 10,
                false,
                false,
                true,
                || {
                    cap_calls_ok += 1;
                    u64::MAX
                },
                0,
                || Some(dev.clone()),
            )
            .is_none()
        );
        assert_eq!(cap_calls_ok, 0);
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls_ok += 1;
                    u64::MAX
                },
                0,
                || Some(dev.clone()),
            )
            .is_some(),
            "draw-level refusal must not prevent a later eligible draw in the same recording from sharing"
        );
        assert_eq!(cap_calls_ok, 1, "budget cap closure runs only when creating the shared buffer");

        // Fast-path hit on the next draw also skips the cap closure.
        assert!(
            shared_records_for_with(
                raw,
                64 << 10,
                64 << 10,
                true,
                false,
                true,
                || {
                    cap_calls_ok += 1;
                    u64::MAX
                },
                0,
                || panic!("fast path must not call device_of"),
            )
            .is_some()
        );
        assert_eq!(cap_calls_ok, 1, "fast-path hit must not re-evaluate budget cap");

        cleanup_test_list(&list, &alloc);
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_production_records_for_draw_shares_after_learning_and_falls_back() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(2);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let fake = FakeDeviceListHandle::new(&dev, alloc.as_raw() as usize);

        // Before reaching SHARE_AFTER_DEFAULT, production `records_for_draw` uses a private buffer.
        let (_rec_priv, _va_priv, cap_priv, lay_priv) =
            records_for_draw(fake.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!(cap_priv, RECORD_MIN);
        assert_eq!(lay_priv, Records::Whole);
        assert!(with(fake.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));

        // After SHARE_AFTER_DEFAULT single-queue submits and a reset, production `records_for_draw`
        // takes the shared 32 MiB buffer with no private res_buf.
        let (done_f, _) = make_test_fence(1);
        for _ in 0..SHARE_AFTER_DEFAULT {
            two_pass_submitted(0x7620_0001 as *mut c_void, Some(&done_f), 1, &[fake.ptr()]);
        }
        reset(fake.ptr(), alloc.as_raw() as usize, 0);

        let (rec_sh, _va_sh, cap_sh, lay_sh) =
            records_for_draw(fake.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!(cap_sh, INDIRECT_RECORDS);
        assert_eq!(lay_sh, Records::Whole);
        assert!(
            with(fake.ptr(), |s| s.shared.is_some() && s.res_buf.is_none()),
            "production records_for_draw must share after SHARE_AFTER_DEFAULT single-queue submits"
        );

        // An ineligible draw (> 32 MiB non-MS) in the same recording falls back to a private buffer.
        let big_need = 48 << 20;
        let (rec_big, _va_big, cap_big, _lay_big) =
            records_for_draw(fake.ptr(), big_need, 64 << 10, false, false).unwrap();
        assert_eq!(cap_big, big_need);
        assert_ne!(rec_big.as_raw(), rec_sh.as_raw());
        assert!(with(fake.ptr(), |s| s.shared.is_some() && s.res_buf.is_some()));

        drop((fake, rec_sh, rec_big));
        super::super::super::alloc_pool::remove_for_test(alloc.as_raw() as usize);
        reclaim_fenced();
        release_allocator_res(alloc.as_raw() as usize);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn private_record_cap_leaves_scratch_reserve_under_tight_cap() {
    assert_eq!(record_cap(256 << 20), 240 << 20);
    assert_eq!(record_cap(64 << 20), 60 << 20);
    assert_eq!(record_cap(1 << 30), (1 << 30) - SCRATCH_CAP);
    assert_eq!(record_cap(2 << 20), (2 << 20) - SCRATCH_BLOCK);
    assert_eq!(record_cap(0), 0);

    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(2);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let alive_before = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let cap = alive_before + (64 << 20);
        let rec_cap = record_cap(cap);
        let reserve = cap - rec_cap;
        assert!(reserve >= 4 << 20 && reserve <= SCRATCH_CAP);
        let _cap_override = TwoPassCapOverride::set(cap);

        // Fill up to 2 MiB below `record_cap(cap)` so a 32 MiB private record request must shrink
        // while leaving `reserve` bytes under `cap` for argument scratch.
        let filler_bytes = (rec_cap - alive_before - (2 << 20)).next_multiple_of(256);
        let filler = TwoPassBuf::try_make_with_cap(&dev, filler_bytes, "test filler", cap)
            .unwrap()
            .expect("filler must fit under cap");

        let shrunk_before = TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed);
        let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);

        let h1 = FakeDeviceListHandle::new(&dev, 0x7700_2001);
        let (_rec1, _va1, cap1, lay1) =
            records_for_draw(h1.ptr(), INDIRECT_RECORDS, 47_632, false, false)
                .expect("shrunk private record buffer must fit below record_cap");
        assert_eq!(lay1, Records::Whole);
        assert!(cap1 <= 2 << 20, "private record buffer ({cap1}) must shrink to stay within record_cap");
        assert!(
            TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed) > shrunk_before,
            "tight record_cap must shrink the 32 MiB private record request"
        );
        assert!(with(h1.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));

        // A 256 KiB scratch block on the same recording still fits inside the full cap reserve.
        let (_s1, off1) = scratch_args(h1.ptr(), &dev, 256)
            .expect("256 KiB scratch block must still fit in the reserve after record buffer shrank");
        assert_eq!(off1, 0);
        assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before);

        // `records_for_draw_with` with sharing off also enforces `record_cap(budget_cap)` while
        // leaving the reserve available for another scratch block.
        let h2 = FakeDeviceListHandle::new(&dev, 0x7700_2002);
        let err = records_for_draw_with(h2.ptr(), INDIRECT_RECORDS, 47_632, false, false, false, cap, 0)
            .expect_err("once record_cap is full, a second private record buffer must not consume the scratch reserve");
        assert!(
            err.contains("record cap of"),
            "private record refusal must distinguish reduced record cap from UCL_TWO_PASS_MB: {err}"
        );
        let (_s2, off2) = scratch_args(h2.ptr(), &dev, 256)
            .expect("scratch reserve must remain available after private record refusal");
        assert_eq!(off2, 0);

        drop((h1, h2, filler));
        release_allocator_res(0x7700_2001);
        release_allocator_res(0x7700_2002);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_record_buffer_respects_record_cap_scratch_reserve() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(1);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let alive_before = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let cap_32m = alive_before + INDIRECT_RECORDS;
        assert!(record_cap(cap_32m) < cap_32m);
        let _cap_override = TwoPassCapOverride::set(cap_32m);

        // Under a 32 MiB budget, the 32 MiB shared buffer exceeds record_cap(cap) and must not be
        // created, so argument scratch still fits in the held-back reserve.
        let h = FakeDeviceListHandle::new(&dev, 0x7700_2010);
        let (_rec, _va, region_cap, layout) =
            records_for_draw_with(h.ptr(), INDIRECT_RECORDS, 47_632, false, false, true, cap_32m, 0)
                .expect("private shrunk fallback must succeed under record_cap(32 MiB)");
        assert_eq!(layout, Records::Whole);
        assert!(region_cap < INDIRECT_RECORDS, "fallback buffer ({region_cap}) must shrink below 32 MiB");
        assert!(with(h.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));

        let (_s, off) = scratch_args(h.ptr(), &dev, 256)
            .expect("256 KiB scratch block must still fit under 32 MiB cap");
        assert_eq!(off, 0);

        drop(h);
        release_allocator_res(0x7700_2010);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_batch_record_buffer_reuses_single_buffer_across_direct_lists() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(1);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let h1 = FakeDeviceListHandle::new(&dev, 0x7700_3001);
        let h2 = FakeDeviceListHandle::new(&dev, 0x7700_3002);
        let bytes = 64u64 << 20;
        let sh1 = shared_batch_records_for_with(h1.ptr(), bytes, true, || u64::MAX, 0, || Some(dev.clone()))
            .expect("first direct list must create shared 64 MiB batch buffer");
        assert_eq!(sh1.buf.bytes, bytes);
        assert!(with(h1.ptr(), |s| s.shared.is_some() && s.batch_open && s.record_open == Some(WHOLE)));

        let alive_after_first = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let sh2 = shared_batch_records_for_with(h2.ptr(), bytes, true, || u64::MAX, 0, || Some(dev.clone()))
            .expect("second direct list must reuse the exact same shared 64 MiB batch buffer");
        assert_eq!(sh1.buf.res.as_raw(), sh2.buf.res.as_raw(), "both lists must share one PC buffer");
        assert_eq!(
            TWO_PASS[TP_ALIVE].load(Ordering::Relaxed),
            alive_after_first,
            "second direct list must allocate 0 extra VRAM"
        );
        assert!(with(h2.ptr(), |s| s.shared.is_some() && s.batch_open && s.record_open == Some(WHOLE)));

        // A second queue permanently disables sharing for new recordings.
        note_two_pass_queue_use(dev_key, 0x7700_9001);
        note_two_pass_queue_use(dev_key, 0x7700_9002);
        let h3 = FakeDeviceListHandle::new(&dev, 0x7700_3003);
        assert!(
            shared_batch_records_for_with(h3.ptr(), bytes, true, || u64::MAX, 0, || Some(dev.clone())).is_none(),
            "second direct queue must disable shared batch buffer for subsequent lists"
        );

        drop((sh1, sh2, h1, h2, h3));
        release_allocator_res(0x7700_3001);
        release_allocator_res(0x7700_3002);
        release_allocator_res(0x7700_3003);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn late_release_let_go_cap_predicate() {
    let mib = 1u64 << 20;
    assert!(!super::super::super::late_release::let_go_exceeds_cap(0, 0, 64 * mib, 128 * mib));
    assert!(!super::super::super::late_release::let_go_exceeds_cap(64 * mib, 0, 64 * mib, 128 * mib));
    assert!(super::super::super::late_release::let_go_exceeds_cap(64 * mib, 32 * mib, 64 * mib, 128 * mib));
    assert!(!super::super::super::late_release::let_go_exceeds_cap(1024 * mib, 1024 * mib, 64 * mib, 0));
}

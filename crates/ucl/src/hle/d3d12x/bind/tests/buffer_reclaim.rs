use super::*;

#[test]
fn submitted_two_pass_buffers_reclaim_via_fence_without_allocator_reset() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 4]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2, q1) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);
    reset(list, alloc1, 0);
    let (_, _, first_scratch_raw, rec_raw) = unsafe {
        let (s, _) = scratch_args(list, &dev, SCRATCH_BLOCK).unwrap();
        let rec = TwoPassBuf::make(&dev, RECORD_MIN, "record buffer").unwrap();
        let rec_raw = rec.res.as_raw() as usize;
        with(list, |st| {
            st.res_buf = Some(rec);
        });
        track_two_pass_list(list as usize);
        (s.clone(), s.GetDesc().Width, s.as_raw() as usize, rec_raw)
    };
    let (fence, val) = make_test_fence(4);
    unsafe { two_pass_submitted(q1, Some(&fence), 5, &[list]) };
    reset(list, alloc2, 0);
    let still_in_alloc = ALLOC_RES.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&alloc1));
    let early = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    val.store(5, Ordering::Release);
    let mut got = Vec::new();
    while let Some(b) = take_free(key, 1, u64::MAX) {
        got.push(b.res.as_raw() as usize);
    }
    forget(list);
    assert!(!still_in_alloc, "submitted buffers must wait on their fence, not alloc1");
    assert!(early.is_none(), "incomplete fence must keep buffers out of FREE_RES");
    assert!(got.contains(&first_scratch_raw) && got.contains(&rec_raw), "fence completion reclaims both without allocator reset: got={got:?}");
}

#[test]
fn split_segment_without_allocator_reclaims_via_fence_instead_of_aging() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 4]);
    let (from, to, q1) = (ids.as_ptr() as *mut c_void, (ids.as_ptr() as usize + 1) as *mut c_void, (ids.as_ptr() as usize + 2) as *mut c_void);
    let rec = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let rec_raw = rec.res.as_raw() as usize;
    with(to, |s| {
        s.allocator = 0;
        s.res_buf = Some(rec);
    });
    track_two_pass_list(to as usize);
    let (fence, val) = make_test_fence(2);
    unsafe { two_pass_submitted(q1, Some(&fence), 3, &[to]) };
    inherit_for_split(from, to, 0);
    let early = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    val.store(3, Ordering::Release);
    let after = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    forget(from);
    forget(to);
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    assert!(early.is_none());
    assert_eq!(after, Some(rec_raw), "submitted split segment reclaims on fence completion instead of waiting 10 s in UNKNOWN_RES");
}

#[test]
fn untracked_submit_falls_back_to_allocator_res() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    let ids = Box::new([0u8; 4]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2, q1) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);
    reset(list, alloc1, 0);
    let rec = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let rec_raw = rec.res.as_raw() as usize;
    with(list, |s| s.res_buf = Some(rec));
    track_two_pass_list(list as usize);
    unsafe { two_pass_submitted(q1, None, 0, &[list]) };
    reset(list, alloc2, 0);
    let held: Vec<usize> = ALLOC_RES.lock().unwrap().as_ref().and_then(|m| m.get(&alloc1)).map_or(Vec::new(), |v| v.iter().map(|b| b.res.as_raw() as usize).collect());
    release_allocator_res(alloc1);
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(list);
    assert_eq!(held, vec![rec_raw]);
}

#[test]
fn resubmitted_list_waits_for_all_queue_fences() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 5]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2);
    let (q1, q2) = ((ids.as_ptr() as usize + 3) as *mut c_void, (ids.as_ptr() as usize + 4) as *mut c_void);
    reset(list, alloc1, 0);
    let rec = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let rec_raw = rec.res.as_raw() as usize;
    with(list, |s| s.res_buf = Some(rec));
    track_two_pass_list(list as usize);
    let (f1, v1) = make_test_fence(9);
    let (f2, v2) = make_test_fence(1);
    unsafe {
        two_pass_submitted(q1, Some(&f1), 10, &[list]);
        two_pass_submitted(q1, Some(&f1), 15, &[list]);
        // The callback for the earlier Signal can arrive after the later one.
        two_pass_submitted(q1, Some(&f1), 12, &[list]);
        two_pass_submitted(q2, Some(&f2), 2, &[list]);
    }
    reset(list, alloc2, 0);
    v1.store(12, Ordering::Release);
    v2.store(2, Ordering::Release);
    let after_first_only = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    v1.store(15, Ordering::Release);
    v2.store(1, Ordering::Release);
    let missing_q2 = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    v2.store(2, Ordering::Release);
    let ready = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(list);
    assert!(after_first_only.is_none());
    assert!(missing_q2.is_none());
    assert_eq!(ready, Some(rec_raw));
}

/// Buffers on their way from the submitted ones to the free ones on one thread are not lost to
/// another that looks meanwhile: before, it found them in neither and made a new one.
#[test]
fn buffers_another_thread_is_reclaiming_are_found() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let (fence, value) = make_test_fence(0);
    let buf = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let raw = buf.res.as_raw() as usize;
    retire_recording_res(0, vec![buf], vec![(1, fence, 1)], false);
    let (reached_tx, reached) = std::sync::mpsc::channel();
    let got = std::thread::scope(|s| {
        s.spawn(|| {
            BEFORE_FREE.set(Some(Box::new(move || {
                let _ = reached_tx.send(());
                std::thread::sleep(std::time::Duration::from_millis(100));
            })));
            value.store(1, Ordering::Release);
            reclaim_fenced();
            BEFORE_FREE.set(None);
        });
        // (an error: a third thread took the batch first, then it is free just as well)
        let _ = reached.recv_timeout(std::time::Duration::from_secs(10));
        take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize)
    });
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    assert_eq!(got, Some(raw));
}

#[test]
fn empty_allocator_release_trims_idle_two_pass_buffers() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let buf = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "idle record buffer") }.unwrap();
    let now = std::time::Instant::now();
    let evicted = {
        let mut free = FREE_RES.lock().unwrap();
        let evicted = free.put(now - FREE_RES_IDLE, buf.bytes, key, buf);
        free.free.sort_by_key(|entry| entry.0);
        evicted
    };
    drop(evicted);
    let allocator_key = Box::new(0u8);

    release_allocator_res((&*allocator_key as *const u8) as usize);

    // Query the pool directly. take_free would sweep idle buffers itself.
    let retained = FREE_RES.lock().unwrap().take(key, 0, u64::MAX);
    assert!(retained.is_none(), "idle buffer survived an empty allocator release");
}

#[test]
fn removed_device_fence_never_reclaims_two_pass_buffers_for_reuse() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let (f, v) = make_test_fence(16);
    unsafe {
        assert_eq!(fence_state(&f, 17), FenceState::Pending);
        v.store(17, Ordering::Release);
        assert_eq!(fence_state(&f, 17), FenceState::Completed);
        v.store(18, Ordering::Release);
        assert_eq!(fence_state(&f, 17), FenceState::Completed);
        v.store(u64::MAX, Ordering::Release);
        assert_eq!(fence_state(&f, 17), FenceState::Removed);
        assert_eq!(fence_state(&f, 0), FenceState::Removed);
    }

    let ids = Box::new([0u8; 4]);
    let (list1, list2) = (ids.as_ptr() as *mut c_void, (ids.as_ptr() as usize + 1) as *mut c_void);
    let (alloc, q) = (ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);

    // Case 1: already removed when retired.
    reset(list1, alloc, 0);
    let rec1 = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let rec1_raw = rec1.res.as_raw() as usize;
    with(list1, |s| s.res_buf = Some(rec1));
    track_two_pass_list(list1 as usize);
    unsafe { two_pass_submitted(q, Some(&f), 17, &[list1]) };
    reset(list1, alloc, 0);
    let retired_removed_free = take_free(key, RECORD_MIN, u64::MAX);

    // Case 2: pending when retired, then transitions to u64::MAX.
    let (f2, v2) = make_test_fence(16);
    reset(list2, alloc, 0);
    let rec2 = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let rec2_raw = rec2.res.as_raw() as usize;
    with(list2, |s| s.res_buf = Some(rec2));
    track_two_pass_list(list2 as usize);
    unsafe { two_pass_submitted(q, Some(&f2), 17, &[list2]) };
    reset(list2, alloc, 0);
    v2.store(u64::MAX, Ordering::Release);
    assert_eq!(reclaim_fenced(), 0, "u64::MAX sentinel must not reclaim pending batches");
    let flipped_removed_free = take_free(key, RECORD_MIN, u64::MAX);

    // Clean up the synthetic FENCED_RES batches before asserting.
    let mut drained = Vec::new();
    let mut removed_bytes = 0u64;
    {
        let mut fenced = FENCED_RES.lock().unwrap();
        let mut i = 0;
        while i < fenced.len() {
            if fenced[i].bufs.iter().any(|b| {
                let r = b.res.as_raw() as usize;
                r == rec1_raw || r == rec2_raw
            }) {
                let batch = fenced.remove(i).unwrap();
                removed_bytes += batch.bytes;
                drained.extend(batch.bufs);
            } else {
                i += 1;
            }
        }
        if removed_bytes > 0 {
            FENCED_BYTES.fetch_sub(removed_bytes, Ordering::Release);
        }
    }
    drop(drained);
    forget(list1);
    forget(list2);

    assert!(retired_removed_free.is_none(), "device removal must keep retired buffers out of FREE_RES");
    assert!(flipped_removed_free.is_none(), "transition to u64::MAX must keep buffers out of FREE_RES");
}

#[test]
fn closed_list_replay_keeps_two_pass_buffer_across_fence_and_idle_trim() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list_obj: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let list = list_obj.as_raw();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let make_buf = |heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).unwrap();
            r.unwrap()
        };
        let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        let rec = TwoPassBuf::make(&dev, RECORD_MIN, "record buffer").unwrap();
        let rec_raw = rec.res.as_raw() as usize;
        list_obj.CopyBufferRegion(&rec.res, 0, &upload, 0, 4);
        emit_transition(&list_obj, &rec.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list_obj.CopyBufferRegion(&readback, 0, &rec.res, 0, 4);
        emit_transition(&list_obj, &rec.res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        list_obj.Close().unwrap();

        reset(list, alloc.as_raw() as usize, 0);
        with(list, |s| s.res_buf = Some(rec));
        track_two_pass_list(list as usize);

        let write_upload = |val: u32| {
            let mut p = std::ptr::null_mut();
            upload.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)).unwrap();
            *p.cast::<u32>() = val;
            upload.Unmap(0, None);
        };
        let clear_readback = || {
            let mut p = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut p)).unwrap();
            *p.cast::<u32>() = 0;
            readback.Unmap(0, None);
        };
        let read_word = || -> u32 {
            let mut p = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut p)).unwrap();
            let out = *p.cast::<u32>();
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            out
        };
        let cl: ID3D12CommandList = list_obj.cast().unwrap();

        // Execution #1 of closed list.
        write_upload(0x1122_3344);
        clear_readback();
        queue.ExecuteCommandLists(&[Some(cl.clone())]);
        queue.Signal(&fence, 1).unwrap();
        two_pass_submitted(queue.as_raw(), Some(&fence), 1, &[list]);
        while super::super::super::real::fence_completed(&fence) < 1 {
            std::thread::yield_now();
        }
        assert_eq!(read_word(), 0x1122_3344);

        // Completing the fence and trimming idle FREE_RES must leave the closed list's buffer intact.
        reclaim_fenced();
        let idle_gone = FREE_RES.lock().unwrap().take_idle(std::time::Instant::now() + FREE_RES_IDLE + std::time::Duration::from_secs(1), FREE_RES_IDLE);
        drop(idle_gone);
        assert!(take_free(key, RECORD_MIN, u64::MAX).is_none(), "closed list must retain its buffer until Reset/Release");
        assert_eq!(with(list, |s| s.res_buf.as_ref().map(|b| b.res.as_raw() as usize)), Some(rec_raw));

        // Replay #2 of the SAME closed list without Reset.
        write_upload(0x5566_7788);
        clear_readback();
        queue.ExecuteCommandLists(&[Some(cl)]);
        queue.Signal(&fence, 2).unwrap();
        two_pass_submitted(queue.as_raw(), Some(&fence), 2, &[list]);
        while super::super::super::real::fence_completed(&fence) < 2 {
            std::thread::yield_now();
        }
        assert_eq!(read_word(), 0x5566_7788);

        // Resetting the list now releases its buffer via the completed submit fence.
        reset(list, 0, 0);
        let reclaimed = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
        while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
        forget(list);
        assert_eq!(reclaimed, Some(rec_raw));
    }
}

#[test]
fn fenced_batch_stays_locked_until_its_bytes_are_counted() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let buf = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "record buffer") }.unwrap();
    let (fence, completed) = make_test_fence(0);

    FENCED_PUBLISH_OBSERVATION.set(Some(false));
    retire_recording_res(0, vec![buf], vec![(1, fence, 1)], false);
    let observed = FENCED_PUBLISH_OBSERVATION.take();

    completed.store(1, Ordering::Release);
    drop(take_free(key, RECORD_MIN, RECORD_MIN));
    assert_eq!(observed, Some(true), "reclamation must wait until the batch is counted");
}

#[test]
fn batch_buffer_reclaims_via_fence_when_recording_resets() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 4]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2, q1) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);
    reset(list, alloc1, 0);
    let batch = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "two-pass batch records") }.unwrap();
    let batch_raw = batch.res.as_raw() as usize;
    with(list, |s| s.batch_buf = Some(batch));
    track_two_pass_list(list as usize);
    let (fence, val) = make_test_fence(2);
    unsafe { two_pass_submitted(q1, Some(&fence), 3, &[list]) };
    reset(list, alloc2, 0);
    let early = take_free(key, RECORD_MIN, u64::MAX);
    val.store(3, Ordering::Release);
    let ready = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(list);
    assert!(early.is_none());
    assert_eq!(ready, Some(batch_raw));
}

#[test]
fn budget_two_pass_cap_scales_with_headroom_and_stays_bounded() {
    let mib = 1u64 << 20;
    assert_eq!(budget_two_pass_cap(0, 0), 1024 * mib);
    assert_eq!(budget_two_pass_cap(0, 800 * mib), 200 * mib);
    // Tight-VRAM GPUs (< 6.5 GiB): floor drops to 64 MiB while ample headroom still scales at 25%.
    assert_eq!(budget_two_pass_cap(2500 * mib, 3500 * mib), 256 * mib);
    assert_eq!(budget_two_pass_cap(3400 * mib, 3500 * mib), 256 * mib);
    assert_eq!(budget_two_pass_cap(5100 * mib, 5226 * mib), 256 * mib);
    assert_eq!(budget_two_pass_cap(5226 * mib, 5226 * mib), 256 * mib);
    assert_eq!(budget_two_pass_cap(4000 * mib, 5226 * mib), (1226 * mib) / 4);
    // >= 6.5 GiB GPUs keep the 256..=512 MiB floor.
    assert_eq!(budget_two_pass_cap(4000 * mib, 7200 * mib), 800 * mib);
    assert_eq!(budget_two_pass_cap(7000 * mib, 7200 * mib), 256 * mib);
    assert_eq!(budget_two_pass_cap(10_800 * mib, 11_200 * mib), 350 * mib);
    assert_eq!(budget_two_pass_cap(15_000 * mib, 16_384 * mib), 512 * mib);
    assert_eq!(budget_two_pass_cap(15_000 * mib, 31_419 * mib), 2048 * mib);
    assert_eq!(budget_two_pass_cap(28_000 * mib, 31_419 * mib), (3419 * mib) / 4);
    assert_eq!(budget_two_pass_cap(30_000 * mib, 31_419 * mib), 512 * mib);
}

#[test]
fn two_pass_free_res_idle_tightens_under_hard_vram_pressure() {
    assert_eq!(effective_free_res_idle(false), FREE_RES_IDLE);
    assert_eq!(effective_free_res_idle(true), super::super::super::vram::HARD_IDLE);
    assert!(effective_free_res_idle(true) < effective_free_res_idle(false));
}

#[test]
fn wait_oldest_fenced_reclaims_in_flight_buffer_before_refusing() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 4]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2, q1) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);
    let size = 64 << 20;
    reset(list, alloc1, 0);
    let rec = unsafe { TwoPassBuf::make(&dev, size, "record buffer") }.unwrap();
    let rec_raw = rec.res.as_raw() as usize;
    with(list, |s| s.res_buf = Some(rec));
    track_two_pass_list(list as usize);
    let (fence, val) = make_test_fence(0);
    unsafe { two_pass_submitted(q1, Some(&fence), 1, &[list]) };
    reset(list, alloc2, 0);

    let waited_before = TWO_PASS[TP_WAITED].load(Ordering::Relaxed);
    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (8 << 20);
    FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(|signals| signals.push((fence, val)));
    let got = unsafe {
        acquire_two_pass_buf_with_cap(&dev, size, size.saturating_mul(2), u64::MAX, "record buffer", tight_cap, std::time::Duration::from_millis(250))
    };
    let missed = FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(std::mem::take);
    for (_, value) in &missed {
        value.store(1, Ordering::Release);
    }
    let got = got.unwrap();
    let got_raw = got.as_ref().map(|b| b.res.as_raw() as usize);
    drop(got);
    reclaim_fenced();
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(list);
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    assert!(missed.is_empty(), "the acquisition must wait for the pending fence");
    assert_eq!(got_raw, Some(rec_raw));
    assert!(TWO_PASS[TP_WAITED].load(Ordering::Relaxed) > waited_before);
}

#[test]
fn wait_oldest_fenced_advances_past_small_batch_to_reclaim_large_batch() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 6]);
    let (l1, l2) = (ids.as_ptr() as *mut c_void, (ids.as_ptr() as usize + 1) as *mut c_void);
    let (a1, a2, a3, q1) = (
        ids.as_ptr() as usize + 2,
        ids.as_ptr() as usize + 3,
        ids.as_ptr() as usize + 4,
        (ids.as_ptr() as usize + 5) as *mut c_void,
    );
    let small = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "small buffer") }.unwrap();
    let large_size = 64 << 20;
    let large = unsafe { TwoPassBuf::make(&dev, large_size, "large buffer") }.unwrap();
    let large_raw = large.res.as_raw() as usize;

    reset(l1, a1, 0);
    with(l1, |s| s.res_buf = Some(small));
    track_two_pass_list(l1 as usize);
    let (f1, v1) = make_test_fence(0);
    unsafe { two_pass_submitted(q1, Some(&f1), 1, &[l1]) };
    reset(l1, a3, 0);

    reset(l2, a2, 0);
    with(l2, |s| s.res_buf = Some(large));
    track_two_pass_list(l2 as usize);
    let (f2, v2) = make_test_fence(0);
    unsafe { two_pass_submitted(q1, Some(&f2), 1, &[l2]) };
    reset(l2, a3, 0);

    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (8 << 20);
    FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(|signals| signals.extend([(f1, v1), (f2, v2)]));
    let got = unsafe {
        acquire_two_pass_buf_with_cap(&dev, large_size, large_size.saturating_mul(2), u64::MAX, "record buffer", tight_cap, std::time::Duration::from_millis(250))
    };
    let missed = FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(std::mem::take);
    for (_, value) in &missed {
        value.store(1, Ordering::Release);
    }
    let got = got.unwrap();
    let got_raw = got.as_ref().map(|b| b.res.as_raw() as usize);
    drop(got);
    reclaim_fenced();
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(l1);
    forget(l2);
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    assert!(missed.is_empty(), "the acquisition must wait for both pending fences");
    assert_eq!(got_raw, Some(large_raw));
}

#[test]
fn later_queue_completion_during_sleep_reclaims_before_wait_deadline() {
    later_queue_completion_ends_the_wait(false);
}

/// Every recording that takes a buffer reclaims the completed batches, on its own thread: one
/// that does so first leaves nothing for the waiting thread to reclaim. Before, that one stood
/// until its deadline with the buffer free, gave up and kept all waits off for a while.
#[test]
fn a_batch_another_thread_reclaims_ends_the_wait() {
    later_queue_completion_ends_the_wait(true);
}

fn later_queue_completion_ends_the_wait(taken_by_another: bool) {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let (oldest_fence, oldest_value) = make_test_fence(0);
    let (later_fence, later_value) = make_test_fence(0);
    let oldest = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "oldest queue") }.unwrap();
    let size = 64 << 20;
    let later = unsafe { TwoPassBuf::make(&dev, size, "later queue") }.unwrap();
    let later_raw = later.res.as_raw() as usize;
    retire_recording_res(0, vec![oldest], vec![(1, oldest_fence.clone(), 1)], false);
    retire_recording_res(0, vec![later], vec![(2, later_fence, 1)], false);

    let start = std::time::Instant::now();
    let deadline = start + FENCE_WAIT_LIMIT;
    LATER_FENCE_COMPLETION.with_borrow_mut(|schedule| {
        *schedule = Some(LaterFenceCompletion { oldest: oldest_fence, later_value: later_value.clone(), now: start, taken_by_another });
    });
    let result = wait_oldest_fenced_until(deadline);
    let finished_at = LATER_FENCE_COMPLETION.with_borrow_mut(Option::take).unwrap().now;
    let got = FREE_RES.lock().unwrap().take(key, size, size);
    let got_raw = got.as_ref().map(|buf| buf.res.as_raw() as usize);
    let oldest_still_pending = oldest_value.load(Ordering::Acquire) == 0;

    oldest_value.store(1, Ordering::Release);
    later_value.store(1, Ordering::Release);
    drop(got);
    reclaim_fenced();
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);

    assert_eq!(result, WaitStep::Progressed);
    assert_eq!(got_raw, Some(later_raw));
    assert!(oldest_still_pending);
    assert!(finished_at < deadline, "later queue completion was only reclaimed at the wait deadline");
}

#[test]
fn acquire_res_buf_shrinks_under_tight_cap_instead_of_skipping() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (48 << 20);
    let shrunk_before = TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed);
    let buf = unsafe { acquire_res_buf_with_cap(&dev, 96 << 20, 47_632, 0, tight_cap, std::time::Duration::ZERO) }.unwrap().unwrap();
    let got_bytes = buf.bytes;
    drop(buf);
    assert!(got_bytes < (96 << 20) && got_bytes >= RECORD_MIN, "expected shrunk size, got {got_bytes}");
    assert!(TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed) > shrunk_before);
}

#[test]
fn acquire_res_buf_uses_finer_bucket_when_it_fits_the_cap() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (48 << 20);
    let buf = unsafe { acquire_res_buf_with_cap(&dev, 64 << 20, 64 << 10, 0, tight_cap, std::time::Duration::ZERO) }.unwrap().unwrap();
    assert_eq!(buf.bytes, 48 << 20, "the next smaller half-step bucket fits available headroom");
    assert_eq!(record_groups(buf.bytes, 64 << 10, 1), 768);
    drop(buf);

    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (32 << 20);
    let buf = unsafe { acquire_res_buf_with_cap(&dev, 48 << 20, 64 << 10, 0, tight_cap, std::time::Duration::ZERO) }.unwrap().unwrap();
    assert_eq!(buf.bytes, 32 << 20, "the bucket below 48 MiB also fits");
    drop(buf);
}

#[test]
fn acquire_res_buf_stops_shrinking_at_existing_buffer_size() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (8 << 20);
    let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);
    let res = unsafe { acquire_res_buf_with_cap(&dev, 64 << 20, 47_632, 16 << 20, tight_cap, std::time::Duration::ZERO) }.unwrap();
    assert!(res.is_none());
    assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before);
}

#[test]
fn wait_oldest_fenced_exits_immediately_on_device_removal_without_reclaiming() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 6]);
    let (l1, l2) = (ids.as_ptr() as *mut c_void, (ids.as_ptr() as usize + 1) as *mut c_void);
    let (a1, a2, a3, q1) = (
        ids.as_ptr() as usize + 2,
        ids.as_ptr() as usize + 3,
        ids.as_ptr() as usize + 4,
        (ids.as_ptr() as usize + 5) as *mut c_void,
    );

    reset(l1, a1, 0);
    let rem = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "removed buffer") }.unwrap();
    let rem_raw = rem.res.as_raw() as usize;
    with(l1, |s| s.res_buf = Some(rem));
    track_two_pass_list(l1 as usize);
    let (f_rem, _) = make_test_fence(u64::MAX);
    unsafe { two_pass_submitted(q1, Some(&f_rem), 1, &[l1]) };
    reset(l1, a3, 0);

    let timeouts_before = TWO_PASS[TP_WAIT_TIMEOUTS].load(Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let step1 = wait_oldest_fenced_until(t0 + std::time::Duration::from_millis(200));
    assert_eq!(step1, WaitStep::Stopped);
    assert!(t0.elapsed() < std::time::Duration::from_millis(50), "device removal must exit immediately without spinning");
    assert_eq!(TWO_PASS[TP_WAIT_TIMEOUTS].load(Ordering::Relaxed), timeouts_before);
    assert_eq!(WAIT_BACKOFF_UNTIL_MS.load(Ordering::Acquire), 0);
    assert!(take_free(key, RECORD_MIN, u64::MAX).is_none());

    // Leading removed batch must not starve a healthy batch queued behind it.
    reset(l2, a2, 0);
    let healthy = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "healthy buffer") }.unwrap();
    let healthy_raw = healthy.res.as_raw() as usize;
    with(l2, |s| s.res_buf = Some(healthy));
    track_two_pass_list(l2 as usize);
    let (f_ok, v_ok) = make_test_fence(0);
    unsafe { two_pass_submitted(q1, Some(&f_ok), 1, &[l2]) };
    reset(l2, a3, 0);

    FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(|signals| signals.push((f_ok, v_ok.clone())));
    let step2 = wait_oldest_fenced_until(std::time::Instant::now() + std::time::Duration::from_millis(200));
    let missed = FENCES_TO_SIGNAL_ON_WAIT.with_borrow_mut(std::mem::take);
    v_ok.store(1, Ordering::Release);
    let got = take_free(key, RECORD_MIN, u64::MAX).map(|b| b.res.as_raw() as usize);

    // Drain the synthetic removed batch left in FENCED_RES so later tests start clean.
    {
        let mut fenced = FENCED_RES.lock().unwrap();
        let mut removed_bytes = 0u64;
        fenced.retain(|batch| {
            if batch.bufs.iter().any(|b| b.res.as_raw() as usize == rem_raw) {
                removed_bytes += batch.bytes;
                false
            } else {
                true
            }
        });
        FENCED_BYTES.fetch_sub(removed_bytes, Ordering::Release);
    }
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(l1);
    forget(l2);
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    assert_eq!(step2, WaitStep::Progressed);
    assert!(missed.is_empty());
    assert_eq!(got, Some(healthy_raw));
}

#[test]
fn fence_wait_timeout_backs_off_subsequent_waits_until_reclaim() {
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let ids = Box::new([0u8; 4]);
    let list = ids.as_ptr() as *mut c_void;
    let (alloc1, alloc2, q1) = (ids.as_ptr() as usize + 1, ids.as_ptr() as usize + 2, (ids.as_ptr() as usize + 3) as *mut c_void);
    let size = 64 << 20;
    reset(list, alloc1, 0);
    let rec = unsafe { TwoPassBuf::make(&dev, size, "timeout buffer") }.unwrap();
    let rec_raw = rec.res.as_raw() as usize;
    with(list, |s| s.res_buf = Some(rec));
    track_two_pass_list(list as usize);
    let (fence, val) = make_test_fence(0);
    unsafe { two_pass_submitted(q1, Some(&fence), 1, &[list]) };
    reset(list, alloc2, 0);

    let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + (8 << 20);
    let timeouts_before = TWO_PASS[TP_WAIT_TIMEOUTS].load(Ordering::Relaxed);
    let res1 = unsafe {
        acquire_two_pass_buf_with_cap(&dev, size, size.saturating_mul(2), u64::MAX, "record buffer", tight_cap, std::time::Duration::from_millis(5))
    }.unwrap();
    assert!(res1.is_none());
    assert_eq!(TWO_PASS[TP_WAIT_TIMEOUTS].load(Ordering::Relaxed), timeouts_before + 1);
    assert_eq!(active_wait_limit(std::time::Duration::from_millis(200)), std::time::Duration::ZERO);

    // During backoff, a 200 ms wait returns immediately without sleeping or incrementing timeouts.
    let t1 = std::time::Instant::now();
    let res2 = unsafe {
        acquire_two_pass_buf_with_cap(&dev, size, size.saturating_mul(2), u64::MAX, "record buffer", tight_cap, std::time::Duration::from_millis(200))
    }.unwrap();
    assert!(res2.is_none());
    assert!(t1.elapsed() < std::time::Duration::from_millis(50));
    assert_eq!(TWO_PASS[TP_WAIT_TIMEOUTS].load(Ordering::Relaxed), timeouts_before + 1);

    // Once the GPU fence completes and reclaim_fenced runs, wait backoff clears immediately.
    val.store(1, Ordering::Release);
    assert!(reclaim_fenced() >= size);
    assert_eq!(active_wait_limit(FENCE_WAIT_LIMIT), FENCE_WAIT_LIMIT);
    let taken = take_free(key, size, u64::MAX).map(|b| b.res.as_raw() as usize);
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    forget(list);
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    assert_eq!(taken, Some(rec_raw));
}

#[test]
fn put_free_bufs_retains_buffers_up_to_cap_without_halving_churn() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    let buf = unsafe { TwoPassBuf::make(&dev, RECORD_MIN, "pool cap test") }.unwrap();
    let expected_cap = two_pass_cap().min(FREE_RES_CAP);
    put_free_bufs(vec![buf]);
    let pool_cap = FREE_RES.lock().unwrap().cap;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    assert_eq!(pool_cap, expected_cap);
}

#[test]
fn aging_over_cap_drops_are_tagged() {
    assert_eq!(end_path(None), "dropped in place");
    assert_eq!(end_path(Some("VRAM drain")), "VRAM drain");
    let now = std::time::Instant::now();
    let mut aging: Aging<u64> = Aging::new(100);
    assert_eq!(aging.hold(now, vec![(60, 1), (60, 2)]), 1);
    assert_eq!(aging.bytes, 60);
    assert_eq!(aging.hold(now, vec![(50, 3), (50, 4)]), 1);
    assert_eq!(aging.bytes, 100);
    assert_eq!(aging.hold(now, vec![(60, 5), (60, 6)]), 3);
    assert_eq!(aging.bytes, 60);
}

#[test]
fn records_for_falls_back_to_whole_before_shrinking_halves() {
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        dev: ID3D12Device,
    }
    unsafe extern "system" fn fake_get_device(this: *mut c_void, _iid: *const c_void, out: *mut *mut c_void) -> i32 {
        let f = &*(this as *const FakeList);
        *out = f.dev.clone().into_raw();
        0
    }
    let _warp_guard = lock_warp_tests();
    WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);
    let Some(dev) = warp_device_for_test() else { return };
    let key = dev.as_raw() as usize;
    while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
    unsafe {
        let mut orig_vt = [0usize; 16];
        orig_vt[7] = fake_get_device as *const () as usize;
        let mut ext_vt = vec![0usize; 17];
        ext_vt[0] = orig_vt.as_ptr() as usize;
        ext_vt[1..].copy_from_slice(&orig_vt);
        let fake = FakeList { vt: ext_vt.as_ptr().add(1), dev };
        let list = &fake as *const FakeList as *mut c_void;
        let alloc_id = list as usize + 1;
        reset(list, alloc_id, 0);

        let need = 32 << 20;
        let tight_cap = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) + need;
        let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);
        let shrunk_before = TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed);

        let (buf, _va, region_cap, layout) = records_for_with_cap(list, need, 47_632, true, tight_cap).unwrap();
        drop(buf);
        reset(list, 0, 0);
        forget(list);
        release_allocator_res(alloc_id);
        while FREE_RES.lock().unwrap().take(key, 0, u64::MAX).is_some() {}
        WAIT_BACKOFF_UNTIL_MS.store(0, Ordering::Release);

        assert_eq!(layout, Records::Whole);
        assert_eq!(region_cap, need);
        assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before);
        assert_eq!(TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed), shrunk_before);
    }
}

#[test]
fn adaptive_scratch_defaults_on_under_wine_and_respects_overrides() {
    assert!(!parse_adaptive_scratch(None, false));
    assert!(parse_adaptive_scratch(None, true));
    assert!(!parse_adaptive_scratch(Some("0"), true));
    assert!(!parse_adaptive_scratch(Some("off"), true));
    assert!(parse_adaptive_scratch(Some("1"), false));
    assert!(parse_adaptive_scratch(Some("true"), false));
    assert!(parse_adaptive_scratch(Some("bad"), true));
    assert!(!parse_adaptive_scratch(Some("bad"), false));
}

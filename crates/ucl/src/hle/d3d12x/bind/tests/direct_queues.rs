use super::*;

#[test]
fn shared_two_pass_share_after_for_only_starts_at_zero_for_one_direct_queue() {
    assert_eq!(share_after_for(0), SHARE_AFTER_DEFAULT);
    assert_eq!(share_after_for(1), 0);
    assert_eq!(share_after_for(2), SHARE_AFTER_DEFAULT);
    assert_eq!(share_after_for(5), SHARE_AFTER_DEFAULT);
}

#[test]
fn shared_two_pass_one_direct_queue_shares_from_first_recording_and_fits_256_mib_with_scratch() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(1);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let alive_before = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let made_before = TWO_PASS[TP_MADE].load(Ordering::Relaxed);
        let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);
        let shrunk_before = TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed);
        let _cap = TwoPassCapOverride::set(alive_before + (256 << 20));

        // 12 concurrent open recordings, BEFORE any submit: each takes the shared 32 MiB record
        // buffer via production `records_for_draw` plus a 256 KiB argument scratch block.
        const OPEN: usize = 12;
        let mut lists = Vec::with_capacity(OPEN);
        let mut first_shared: Option<Arc<Shared>> = None;
        for i in 0..OPEN {
            let handle = FakeDeviceListHandle::new(&dev, 0x7700_1000 + i);
            let (_rec, _va, region_cap, layout) =
                records_for_draw(handle.ptr(), INDIRECT_RECORDS, 47_632, false, false)
                    .expect("first and subsequent recordings with 1 direct queue must share");
            assert_eq!(region_cap, INDIRECT_RECORDS);
            assert_eq!(layout, Records::Whole);
            let sh = with(handle.ptr(), |s| {
                assert!(s.res_buf.is_none(), "recording {i} must not allocate a private record buffer");
                s.shared.clone().expect("recording must hold Shared")
            });
            if let Some(ref first) = first_shared {
                assert!(Arc::ptr_eq(first, &sh));
            } else {
                first_shared = Some(sh);
            }
            let (_scratch_res, scratch_off) =
                scratch_args(handle.ptr(), &dev, 256).expect("each recording must get a 256 KiB scratch block");
            assert_eq!(scratch_off, 0);
            lists.push(handle);
        }

        // 1 shared 32 MiB record buffer + OPEN scratch blocks of 256 KiB each, 0 refused, 0 shrunk.
        assert_eq!(TWO_PASS[TP_MADE].load(Ordering::Relaxed) - made_before, 1 + OPEN as u64);
        assert_eq!(
            TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) - alive_before,
            INDIRECT_RECORDS + (OPEN as u64) * SCRATCH_BLOCK
        );
        assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before);
        assert_eq!(TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed), shrunk_before);

        drop(first_shared);
        drop(lists);
        for i in 0..OPEN {
            release_allocator_res(0x7700_1000 + i);
        }
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_two_direct_queues_keep_private_before_submit_and_make_no_shared_buf() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(2);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let fake = FakeDeviceListHandle::new(&dev, alloc.as_raw() as usize);

        let (_rec, _va, region_cap, layout) =
            records_for_draw(fake.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!(region_cap, RECORD_MIN);
        assert_eq!(layout, Records::Whole);
        assert!(with(fake.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));
        let has_shared_buf = {
            let g = SHARED.lock().unwrap();
            g.as_ref()
                .and_then(|m| m.get(&dev_key))
                .is_some_and(|e| e.buf.is_some())
        };
        assert!(!has_shared_buf, "two direct queues must not create a shared buffer before learning");

        drop(fake);
        super::super::super::alloc_pool::remove_for_test(alloc.as_raw() as usize);
        release_allocator_res(alloc.as_raw() as usize);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn direct_queue_counter_tracks_both_creators_submit_fallback_and_ignores_own_work() {
    const CHILD_ENV: &str = "UCL_TEST_DIRECT_QUEUE_COUNTER_CHILD";
    if std::env::var(CHILD_ENV).is_err() {
        let exe = std::env::current_exe().expect("current_exe");
        let output = std::process::Command::new(exe)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "hle::d3d12x::bind::tests::direct_queues::direct_queue_counter_tracks_both_creators_submit_fallback_and_ignores_own_work",
                "--nocapture",
            ])
            .output()
            .expect("spawn child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stderr.lines() {
            if line.starts_with("SKIPPED ") {
                let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("{line}\n"));
            }
        }
        assert!(
            output.status.success(),
            "child test failed ({:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        assert!(stdout.contains("1 passed"), "child stdout missing '1 passed':\n{stdout}");
        return;
    }

    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                    return crate::gpu::recomp::runner::skip_test("no DXGI factory");
                };
                let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                    return crate::gpu::recomp::runner::skip_test("no WARP adapter");
                };
                let Ok(d) = crate::gpu::agility::create_device(&warp, D3D_FEATURE_LEVEL_11_0) else {
                    return crate::gpu::recomp::runner::skip_test("no D3D12 device");
                };
                d
            }
        };
        let dev9: ID3D12Device9 = match dev.cast::<ID3D12Device9>() {
            Ok(d9) => d9,
            Err(_) => return crate::gpu::recomp::runner::skip_test("no ID3D12Device9 for CreateCommandQueue1"),
        };

        // Adopt the device so CreateCommandQueue and CreateCommandQueue1 pass through `creator!`.
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 0);

        // 1) CreateCommandQueue(DIRECT) counts once before caller submits; on_queue_create and
        //    note_queue_for_lists do not double-count it.
        let q1: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("q1");
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 1, "CreateCommandQueue(DIRECT) must count once");
        super::super::super::list_x::on_queue_create(
            q1.as_raw() as usize,
            dev.as_raw() as usize,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
        );
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 1, "on_queue_create must not double-count");
        super::super::super::list_x::note_queue_for_lists(q1.as_raw() as usize, &[]);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 1, "note_queue_for_lists must not double-count q1");

        // 2) COMPUTE and COPY queues do not count.
        let q_compute: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("q_compute");
        let q_copy: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })
            .expect("q_copy");
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 1, "COMPUTE and COPY queues must not count");
        super::super::super::list_x::note_queue_for_lists(q_compute.as_raw() as usize, &[]);
        super::super::super::list_x::note_queue_for_lists(q_copy.as_raw() as usize, &[]);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 1);

        // 3) CreateCommandQueue1(DIRECT) counts once; note_queue_for_lists does not double-count.
        let creator_id = windows::core::GUID::zeroed();
        let q2: ID3D12CommandQueue = dev9
            .CreateCommandQueue1(
                &D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                },
                &creator_id,
            )
            .expect("q2 via CreateCommandQueue1");
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 2, "CreateCommandQueue1(DIRECT) must count once");
        super::super::super::list_x::note_queue_for_lists(q2.as_raw() as usize, &[]);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 2, "note_queue_for_lists must not double-count q2");

        // 4) Releasing q1 does not lower the counter.
        drain_queue(&dev, &q1);
        drop(q1);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 2, "releasing a queue must not decrement counter");

        // 5) UCL's own upload, sparse, and vram mapping queues created on the adopted device do
        //    not increment the counter.
        let _up_q = super::super::super::title_textures::create_upload_queue_for_test(&dev)
            .expect("upload queue");
        assert!(super::super::super::sparse::create_sparse_queues_for_test(&dev));
        let _ = super::super::super::vram::create_mapping_queue_for_test(&dev);
        assert_eq!(
            DIRECT_QUEUES_SEEN.load(Ordering::Acquire),
            2,
            "UCL's own upload, sparse, and mapping queues must leave counter unchanged"
        );

        // 6) A DIRECT queue created outside `creator!` is counted once when first seen at
        //    `note_queue_for_lists`.
        let raw_q: ID3D12CommandQueue = {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("factory");
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("warp");
            let raw_dev: ID3D12Device =
                crate::gpu::agility::create_device(&warp, D3D_FEATURE_LEVEL_11_0).expect("raw warp dev");
            let desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            };
            super::super::super::title_textures::own_work(|| raw_dev.CreateCommandQueue(&desc)).expect("raw_q")
        };
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 2);
        super::super::super::list_x::note_queue_for_lists(raw_q.as_raw() as usize, &[]);
        assert_eq!(
            DIRECT_QUEUES_SEEN.load(Ordering::Acquire),
            3,
            "queue first seen at submit must increment counter"
        );
        super::super::super::list_x::note_queue_for_lists(raw_q.as_raw() as usize, &[]);
        assert_eq!(DIRECT_QUEUES_SEEN.load(Ordering::Acquire), 3, "second submit must not recount");

        super::super::super::list_x::on_queue_release(raw_q.as_raw() as usize);
        drain_queue(&dev, &q2);
        drain_queue(&dev, &q_compute);
        drain_queue(&dev, &q_copy);
        drop((q2, q_compute, q_copy, raw_q));
    }
}

#[test]
fn shared_two_pass_one_queue_early_share_then_second_queue_submit_orders_gpu_and_disables() {
    let _warp_guard = lock_warp_tests();
    let _dq = DirectQueuesOverride::set(1);
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let hold_f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let record_prod_shared_copy = |tag: u32| {
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let fake = FakeDeviceListHandle::new(&dev, alloc.as_raw() as usize);
            let (rec, _va, cap, layout) =
                records_for_draw(fake.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
            assert_eq!((cap, layout), (INDIRECT_RECORDS, Records::Whole));
            let sh = with(fake.ptr(), |s| {
                assert!(s.res_buf.is_none());
                s.shared.clone().expect("recording with 1 direct queue must share from the start")
            });
            let upload = make_warp_copy_buf(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let readback = make_warp_copy_buf(&dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            write_buf_u32(&upload, tag);
            write_buf_u32(&readback, 0);
            list.CopyBufferRegion(&rec, 0, &upload, 0, 4);
            emit_transition(&list, &rec, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&readback, 0, &rec, 0, 4);
            emit_transition(&list, &rec, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            list.Close().unwrap();
            (alloc, list, fake, upload, readback, sh)
        };

        // Record both lists BEFORE any submit — both take the shared buffer immediately.
        let (a1, l1, f1, _u1, rb1, sh1) = record_prod_shared_copy(0x1111_2222);
        let (a2, l2, f2, _u2, rb2, sh2) = record_prod_shared_copy(0x3333_4444);
        assert!(Arc::ptr_eq(&sh1, &sh2));

        let budget = Arc::new(AtomicU64::new(5_000_000));
        let timeouts = Arc::new(AtomicU64::new(0));
        let mut gate1 = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let raw1 = f1.ptr();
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
        two_pass_submitted(q1.as_raw(), None, 0, &[raw1]);

        let q2_executed = Arc::new(AtomicBool::new(false));
        let exec_t = Arc::clone(&q2_executed);
        let budget_t = Arc::clone(&budget);
        let timeouts_t = Arc::clone(&timeouts);
        let q2_t = q2.clone();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        let raw2_addr = f2.ptr() as usize;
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
                        exec_t.store(true, Ordering::Release);
                        q2_t.ExecuteCommandLists(&[Some(cl2.clone())]);
                    },
                ));
            });
            two_pass_submitted(q2_t.as_raw(), None, 0, &[raw2]);
        });

        let spin = std::time::Instant::now();
        while !sh1.off.load(Ordering::Acquire) && !q2_executed.load(Ordering::Acquire) {
            assert!(spin.elapsed() < std::time::Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert!(!q2_executed.load(Ordering::Acquire), "Q2 must wait while Q1 holds the shared buffer");
        assert!(sh1.off.load(Ordering::Acquire), "foreign submit must disable sharing");

        hold_f.Signal(1).unwrap();
        worker.join().unwrap();
        drain_queue(&dev, &q1);
        drain_queue(&dev, &q2);

        assert!(q2_executed.load(Ordering::Acquire));
        assert_eq!(timeouts.load(Ordering::Relaxed), 0);
        assert_eq!(read_buf_u32(&rb1), 0x1111_2222);
        assert_eq!(read_buf_u32(&rb2), 0x3333_4444);

        // Even with the single-queue count still in effect, `off` stays sticky and new recordings
        // via production `records_for_draw` are private.
        let a3: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let f3 = FakeDeviceListHandle::new(&dev, a3.as_raw() as usize);
        let (_rec3, _va3, cap3, lay3) =
            records_for_draw(f3.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!((cap3, lay3), (RECORD_MIN, Records::Whole));
        assert!(with(f3.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));

        drop((f1, f2, f3, l1, l2, sh1, sh2));
        super::super::super::alloc_pool::remove_for_test(a1.as_raw() as usize);
        super::super::super::alloc_pool::remove_for_test(a2.as_raw() as usize);
        super::super::super::alloc_pool::remove_for_test(a3.as_raw() as usize);
        release_allocator_res(a3.as_raw() as usize);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

use super::*;

/// Compile a tiny two-pass compute pair (`cs` writes `tag` into `rec`, `ms` reads `rec` and
/// writes into `out[slot * 16 + g.x]`) for GPU verification of shared two-pass records.
unsafe fn make_two_pass_gpu_pair(dev: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState) {
    let src = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint tag; uint slot; };
RWByteAddressBuffer rec : register(u0);
RWByteAddressBuffer o : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void cs(uint3 g : SV_GroupID) { rec.Store(g.x * 4u, tag + g.x); }
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void ms(uint3 g : SV_GroupID) { o.Store((slot * 16u + g.x) * 4u, rec.Load(g.x * 4u)); }
"#;
    let cs = crate::gpu::recomp::dxc::compile(src, "cs", "cs_6_6", &[]).unwrap();
    let ms = crate::gpu::recomp::dxc::compile(src, "ms", "cs_6_6", &[]).unwrap();
    let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &cs).unwrap();
    let make_pso = |dxil: &[u8]| -> ID3D12PipelineState {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() },
            ..Default::default()
        };
        dev.CreateComputePipelineState(&desc).unwrap()
    };
    let cs_pso = make_pso(&cs);
    let ms_pso = make_pso(&ms);
    (rs, cs_pso, ms_pso)
}

unsafe fn make_gpu_uav_readback_buf(dev: &ID3D12Device, bytes: u64) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
    r.unwrap()
}

#[allow(clippy::too_many_arguments)]
unsafe fn record_gpu_two_pass_draw(
    this: *mut c_void,
    list: &ID3D12GraphicsCommandList,
    rs: &ID3D12RootSignature,
    cs: &ID3D12PipelineState,
    ms: &ID3D12PipelineState,
    rec: &ID3D12Resource,
    rec_va: u64,
    records: Records,
    out_va: u64,
    tag: u32,
    slot: u32,
    groups: u32,
) {
    list.SetComputeRootSignature(rs);
    list.SetComputeRoot32BitConstant(0, tag, 0);
    list.SetComputeRoot32BitConstant(0, slot, 1);
    list.SetComputeRootUnorderedAccessView(2, out_va);
    let plan = two_pass_plan(1, records, with(this, |s| s.record_open));
    run_two_pass_plan(this, list, &plan, rec, rec_va, 0, |_k, compute, va| {
        list.SetComputeRootUnorderedAccessView(1, va);
        list.SetPipelineState(if compute { cs } else { ms });
        list.Dispatch(groups, 1, 1);
        Ok(())
    })
    .unwrap();
}

#[test]
fn shared_two_pass_gpu_concurrent_recordings_reordered_replayed_and_switch_off() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let (rs, cs, ms) = make_two_pass_gpu_pair(&dev);
        let queue = TestQueue::new(&dev);
        let out = make_gpu_uav_readback_buf(&dev, 4096);
        let mut out_ptr = std::ptr::null_mut();
        out.Map(0, None, Some(&mut out_ptr)).unwrap();
        let out_u32 = out_ptr as *mut u32;
        std::ptr::write_bytes(out_u32, 0, 1024);

        let a1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let a2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1, None).unwrap();
        let l2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2, None).unwrap();
        let f1 = FakeDeviceListHandle::new(&dev, a1.as_raw() as usize);
        let f2 = FakeDeviceListHandle::new(&dev, a2.as_raw() as usize);

        let alive_before = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let made_before = TWO_PASS[TP_MADE].load(Ordering::Relaxed);

        // Reach the single-queue learning threshold so production `records_for_draw` shares.
        for _ in 0..SHARE_AFTER_DEFAULT {
            note_two_pass_queue_use(dev_key, queue.as_raw() as usize);
        }

        // Record both lists concurrently before either closes.
        let (rec1, va1, cap1, lay1) = records_for_draw(f1.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        let (rec2, va2, cap2, lay2) = records_for_draw(f2.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!((cap1, lay1, cap2, lay2), (INDIRECT_RECORDS, Records::Whole, INDIRECT_RECORDS, Records::Whole));
        let sh1 = with(f1.ptr(), |s| {
            assert!(s.res_buf.is_none());
            s.shared.clone().expect("L1 must hold Shared")
        });
        let sh2 = with(f2.ptr(), |s| {
            assert!(s.res_buf.is_none());
            s.shared.clone().expect("L2 must hold Shared")
        });
        assert!(Arc::ptr_eq(&sh1, &sh2));
        assert_eq!(TWO_PASS[TP_MADE].load(Ordering::Relaxed) - made_before, 1);
        assert_eq!(TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) - alive_before, INDIRECT_RECORDS);

        record_gpu_two_pass_draw(f1.ptr(), &l1, &rs, &cs, &ms, &rec1, va1, lay1, out.GetGPUVirtualAddress(), 0x100, 0, 8);
        record_gpu_two_pass_draw(f2.ptr(), &l2, &rs, &cs, &ms, &rec2, va2, lay2, out.GetGPUVirtualAddress(), 0x200, 1, 8);
        l1.Close().unwrap();
        l2.Close().unwrap();

        // Submit in reverse order [L2, L1], then replay L2 a second time without Reset.
        let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            assert!(gate.submit(queue.as_raw(), &[f2.ptr(), f1.ptr()], || {}, || {
                queue.ExecuteCommandLists(&[Some(cl2.clone()), Some(cl1.clone())]);
            }));
        });
        drain_queue(&dev, &queue);
        for g in 0..8u32 {
            assert_eq!(*out_u32.add(g as usize), 0x100 + g);
            assert_eq!(*out_u32.add(16 + g as usize), 0x200 + g);
        }

        // Clear slot 1 and replay L2 again without Reset.
        for g in 0..8usize {
            *out_u32.add(16 + g) = 0;
        }
        super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            assert!(gate.submit(queue.as_raw(), &[f2.ptr()], || {}, || {
                queue.ExecuteCommandLists(&[Some(cl2.clone())]);
            }));
        });
        drain_queue(&dev, &queue);
        for g in 0..8u32 {
            assert_eq!(*out_u32.add(16 + g as usize), 0x200 + g);
        }
        assert_eq!(TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) - alive_before, INDIRECT_RECORDS);

        // Switch off (`shared_enabled = false`) uses today's per-list buffer path.
        let a_off: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let f_off = FakeDeviceListHandle::new(&dev, a_off.as_raw() as usize);
        let (_rec_off, _va_off, cap_off, lay_off) =
            records_for_draw_with(f_off.ptr(), 64 << 10, 64 << 10, true, false, false, u64::MAX, 0).unwrap();
        assert_eq!(cap_off, RECORD_MIN);
        assert_eq!(lay_off, Records::Whole);
        assert!(with(f_off.ptr(), |s| s.shared.is_none() && s.res_buf.is_some()));

        out.Unmap(0, None);
        drop((f1, f2, f_off, sh1, sh2, rec1, rec2));
        super::super::super::alloc_pool::remove_for_test(a1.as_raw() as usize);
        super::super::super::alloc_pool::remove_for_test(a2.as_raw() as usize);
        super::super::super::alloc_pool::remove_for_test(a_off.as_raw() as usize);
        release_allocator_res(a_off.as_raw() as usize);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gpu_non_ms_over_32m_next_to_shared_draw() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let (rs, cs, ms) = make_two_pass_gpu_pair(&dev);
        let queue = TestQueue::new(&dev);
        let out = make_gpu_uav_readback_buf(&dev, 4096);
        let mut out_ptr = std::ptr::null_mut();
        out.Map(0, None, Some(&mut out_ptr)).unwrap();
        let out_u32 = out_ptr as *mut u32;
        std::ptr::write_bytes(out_u32, 0, 1024);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        let fake = FakeDeviceListHandle::new(&dev, alloc.as_raw() as usize);

        for _ in 0..SHARE_AFTER_DEFAULT {
            note_two_pass_queue_use(dev_key, queue.as_raw() as usize);
        }

        // Draw 1: eligible MS draw takes the shared 32 MiB buffer via production `records_for_draw`.
        let (rec_shared, va_shared, cap_shared, lay_shared) = records_for_draw(
            fake.ptr(),
            64 << 10,
            64 << 10,
            can_slice_two_pass_mesh("MS", 1, 64 << 10, 1),
            false,
        )
        .unwrap();
        assert_eq!(cap_shared, INDIRECT_RECORDS);
        assert!(with(fake.ptr(), |s| s.shared.is_some() && s.res_buf.is_none()));
        record_gpu_two_pass_draw(fake.ptr(), &list, &rs, &cs, &ms, &rec_shared, va_shared, lay_shared, out.GetGPUVirtualAddress(), 0x300, 0, 8);

        // Draw 2 in the SAME recording: non-MS draw over 32 MiB falls back to a per-list buffer.
        let big_need = 48 << 20;
        let (rec_big, va_big, cap_big, lay_big) = records_for_draw(
            fake.ptr(),
            big_need,
            64 << 10,
            can_slice_two_pass_mesh("AS+MS", (big_need / (64 << 10)) as u32, 64 << 10, 1),
            false,
        )
        .unwrap();
        assert_eq!(cap_big, big_need, "non-MS draw > 32 MiB must allocate a 48 MiB per-list buffer");
        assert_ne!(rec_big.as_raw(), rec_shared.as_raw());
        assert!(with(fake.ptr(), |s| s.shared.is_some() && s.res_buf.as_ref().is_some_and(|b| b.bytes == big_need)));
        record_gpu_two_pass_draw(fake.ptr(), &list, &rs, &cs, &ms, &rec_big, va_big, lay_big, out.GetGPUVirtualAddress(), 0x400, 1, 8);
        list.Close().unwrap();

        let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
        let cl: ID3D12CommandList = list.cast().unwrap();
        super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            assert!(gate.submit(queue.as_raw(), &[fake.ptr()], || {}, || {
                queue.ExecuteCommandLists(&[Some(cl.clone())]);
            }));
        });
        drain_queue(&dev, &queue);

        for g in 0..8u32 {
            assert_eq!(*out_u32.add(g as usize), 0x300 + g, "shared draw output mismatch");
            assert_eq!(*out_u32.add(16 + g as usize), 0x400 + g, "non-MS > 32 MiB fallback output mismatch");
        }

        out.Unmap(0, None);
        drop((fake, rec_shared, rec_big));
        super::super::super::alloc_pool::remove_for_test(alloc.as_raw() as usize);
        reclaim_fenced();
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_gpu_split_recording_executes_with_leading_barrier() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}
        let (rs, cs, ms) = make_two_pass_gpu_pair(&dev);
        let queue = TestQueue::new(&dev);
        let out = make_gpu_uav_readback_buf(&dev, 4096);
        let mut out_ptr = std::ptr::null_mut();
        out.Map(0, None, Some(&mut out_ptr)).unwrap();
        let out_u32 = out_ptr as *mut u32;
        std::ptr::write_bytes(out_u32, 0, 1024);

        let a1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let a2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let l1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1, None).unwrap();
        let l2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2, None).unwrap();
        let f1 = FakeDeviceListHandle::new(&dev, a1.as_raw() as usize);
        let f2 = FakeDeviceListHandle::new(&dev, a2.as_raw() as usize);

        for _ in 0..SHARE_AFTER_DEFAULT {
            note_two_pass_queue_use(dev_key, queue.as_raw() as usize);
        }

        let (rec1, va1, _, lay1) = records_for_draw(f1.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        record_gpu_two_pass_draw(f1.ptr(), &l1, &rs, &cs, &ms, &rec1, va1, lay1, out.GetGPUVirtualAddress(), 0x500, 0, 8);
        l1.Close().unwrap();

        // Split into f2: f2 clears prior state and sets leading barrier on its first shared draw.
        let prep = prepare_split(f1.ptr(), f2.ptr(), a2.as_raw() as usize);
        install_prepared_split(prep);
        let (rec2, va2, _, lay2) = records_for_draw(f2.ptr(), 64 << 10, 64 << 10, true, false).unwrap();
        assert_eq!(with(f2.ptr(), |s| s.record_open), Some(WHOLE), "split continuation must emit a leading barrier");
        assert!(Arc::ptr_eq(
            &with(f1.ptr(), |s| s.shared.clone().unwrap()),
            &with(f2.ptr(), |s| {
                assert!(s.res_buf.is_none());
                s.shared.clone().unwrap()
            }),
        ));
        record_gpu_two_pass_draw(f2.ptr(), &l2, &rs, &cs, &ms, &rec2, va2, lay2, out.GetGPUVirtualAddress(), 0x600, 1, 8);
        l2.Close().unwrap();

        let mut gate = super::super::super::alloc_pool::SubmissionGate::default();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        super::super::super::queue_submit::with(queue.as_raw() as usize, || {
            assert!(gate.submit(queue.as_raw(), &[f1.ptr(), f2.ptr()], || {}, || {
                queue.ExecuteCommandLists(&[Some(cl1.clone()), Some(cl2.clone())]);
            }));
        });
        drain_queue(&dev, &queue);
        for g in 0..8u32 {
            assert_eq!(*out_u32.add(g as usize), 0x500 + g);
            assert_eq!(*out_u32.add(16 + g as usize), 0x600 + g);
        }

        out.Unmap(0, None);
        drop((f1, f2, rec1, rec2));
        super::super::super::alloc_pool::remove_for_test(a1.as_raw() as usize);
        super::super::super::alloc_pool::remove_for_test(a2.as_raw() as usize);
        remove_shared_device_for_test(dev_key);
    }
}

#[test]
fn shared_two_pass_25_open_recordings_within_256_mib_cap() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        remove_shared_device_for_test(dev_key);
        while FREE_RES.lock().unwrap().take(dev_key, 0, u64::MAX).is_some() {}

        let alive_before = TWO_PASS[TP_ALIVE].load(Ordering::Relaxed);
        let made_before = TWO_PASS[TP_MADE].load(Ordering::Relaxed);
        let refused_before = TWO_PASS[TP_REFUSED].load(Ordering::Relaxed);
        let shrunk_before = TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed);
        let cap_256m = alive_before + (256 << 20);

        let mut lists = Vec::with_capacity(25);
        let mut first_shared: Option<Arc<Shared>> = None;
        for i in 0..25usize {
            let handle = FakeDeviceListHandle::new(&dev, 0x7600_1000 + i);
            let (_rec, _va, region_cap, layout) = records_for_draw_with(
                handle.ptr(),
                INDIRECT_RECORDS,
                47_632,
                false,
                false,
                true,
                cap_256m,
                0,
            )
            .expect("shared recording must succeed under 256 MiB cap");
            assert_eq!(region_cap, INDIRECT_RECORDS, "no clamping or shrinking for recording {i}");
            assert_eq!(layout, Records::Whole);
            let sh = with(handle.ptr(), |s| {
                assert!(s.res_buf.is_none(), "recording {i} must not hold a private res_buf");
                s.shared.clone().expect("recording must hold Shared")
            });
            if let Some(ref first) = first_shared {
                assert!(Arc::ptr_eq(first, &sh));
            } else {
                first_shared = Some(sh);
            }
            lists.push(handle);
        }

        assert_eq!(TWO_PASS[TP_MADE].load(Ordering::Relaxed) - made_before, 1);
        assert_eq!(TWO_PASS[TP_ALIVE].load(Ordering::Relaxed) - alive_before, INDIRECT_RECORDS);
        assert_eq!(TWO_PASS[TP_REFUSED].load(Ordering::Relaxed), refused_before, "0 not made");
        assert_eq!(TWO_PASS[TP_SHRUNK].load(Ordering::Relaxed), shrunk_before, "0 shrunk/clamped");

        drop(first_shared);
        drop(lists);
        remove_shared_device_for_test(dev_key);
    }
}

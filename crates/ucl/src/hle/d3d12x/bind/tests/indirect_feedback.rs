use super::*;

unsafe fn test_feedback_buf(
    dev: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    bytes: u64,
) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut r).unwrap();
    r.unwrap()
}

#[test]
fn gpu_split_slicer_reads_gpu_written_grids_legacy() {
    check_split_slicer_grids(false);
}

#[test]
fn gpu_split_slicer_reads_gpu_written_grids_enhanced() {
    check_split_slicer_grids(true);
}

/// Use the real slicer, 16 count-buffer rounds and one small compute piece. Check a
/// single resource with an explicit transition first, then two views over one heap
/// as in execute_indirect_reads_the_arguments_written_before_it. A CPU upload of
/// dispatch arguments would miss stale GPU writes. No readback until after the EIs.
fn check_split_slicer_grids(enhanced: bool) {
    use crate::gpu::{fence, recomp::{dxc, pso, runner}};
    use crate::hle::d3d12x::list_x::enhanced_barriers as barriers;

    const ROUNDS: u32 = 16;
    const DELTA: u64 = 0xe600;
    const OFFSET: u32 = 0x500;
    // Every mask 0..7, including X nonzero with Y or Z zero. Nonempty grids remain 1D.
    const GRIDS: [[u32; 3]; 9] = [
        [7, 1, 1], [0, 1, 1], [3, 1, 1], [0, 0, 0], [5, 0, 1],
        [0, 0, 7], [5, 1, 0], [0, 7, 0], [5, 0, 0],
    ];
    const GUARD: u32 = 0xa57e_cafe;
    // One PSO for both writer and consumer. Only the writer supplies a nonzero
    // byte offset in n.w. The slicer writes n.w=0, origin.x and dispatch groups.
    const SHADER: &str = r#"
#define RS "UAV(u0), UAV(u1), UAV(u2), UAV(u3), UAV(u4), UAV(u5), UAV(u6), RootConstants(num32BitConstants=8, b0)"
cbuffer C : register(b0) { uint4 n; uint4 origin; };
RWByteAddressBuffer buf : register(u6);
[RootSignature(RS)]
[numthreads(1,1,1)]
void main(uint3 group : SV_GroupID) {
    if (n.w != 0u) {
        buf.Store3(0, uint3(11, 1, 1)); // decoy if the suballocation offset gets dropped
        buf.Store4(n.w, uint4(n.xyz, 0xabcdef01u));
    } else {
        buf.InterlockedAdd(128, 1u);
        buf.InterlockedOr(132, 1u << (origin.x + group.x));
    }
}
"#;
    let _guard = lock_warp_tests();
    if dxc::location().is_err() {
        runner::skip_test("no DXC");
        return;
    }
    let dev = match runner::device() {
        Ok(dev) => dev,
        Err(reason) => { runner::skip_test(&reason); return; }
    };
    let _mode = barriers::set_enhanced_barriers_for_test(Some(enhanced));
    let _legacy_transitions = barriers::set_enhanced_tp_buf_barrier_for_test(Some(false));
    unsafe {
        if enhanced {
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            if dev.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12, &mut opts as *mut _ as _, std::mem::size_of_val(&opts) as u32,
            ).is_err() || !opts.EnhancedBarriersSupported.as_bool() {
                runner::skip_test("no Enhanced Barriers");
                return;
            }
        }
        println!("split slicer adapter={} enhanced={enhanced}", runner::adapter().unwrap());
        let dxil = dxc::compile(SHADER, "main", "cs_6_0", &[]).unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
        let piece: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&rs),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        }).unwrap();
        let sig = pso::chain_command_signature(&dev, &rs).unwrap();
        let command_bytes = pso::chain_commands_bytes(ROUNDS, true);
        let upload = test_feedback_buf(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, 256);
        let readback = test_feedback_buf(&dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, 256 + command_bytes);
        let mut ptr = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr)).unwrap();
        std::ptr::write_bytes(ptr.cast::<u8>(), 0, 256);
        // Bytes 0..128 hold counters. The consumer owns 128..136.
        for i in [34usize, 35] { ptr.cast::<u32>().add(i).write(GUARD); }
        upload.Unmap(0, None);

        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut serial = 0u64;
            for alias in [false, true] {
                let mut heap: Option<ID3D12Heap> = None;
                dev.CreateHeap(&D3D12_HEAP_DESC {
                    SizeInBytes: 65536,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                    ..Default::default()
                }, &mut heap).unwrap();
                let heap = heap.unwrap();
                let placed = || {
                    let mut r: Option<ID3D12Resource> = None;
                    dev.CreatePlacedResource(&heap, 0, &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 65536, Height: 1,
                        DepthOrArraySize: 1, MipLevels: 1, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    }, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                    r.unwrap()
                };
                let written = placed();
                let args = if alias { placed() } else { written.clone() };
                // Reuse the same input location across submissions so stale data
                // would alternate active and inactive work in both directions.
                for (count, stats) in [(false, true), (true, true), (false, false), (true, false)] {
                    for [x, y, z] in GRIDS {
                        let label = format!("queue={ty:?} enhanced={enhanced} alias={alias} stats={stats} count={count} grid={x},{y},{z}");
                        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
                        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, &piece).unwrap();
                        if enhanced {
                            list.cast::<ID3D12GraphicsCommandList7>().expect("no list7 despite OPTIONS12 support");
                        }
                        let make = |state, bytes| test_feedback_buf(&dev, D3D12_HEAP_TYPE_DEFAULT, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, bytes);
                        let observed = make(D3D12_RESOURCE_STATE_COPY_DEST, 256);
                        let commands = make(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, command_bytes);
                        list.CopyBufferRegion(&observed, 0, &upload, 0, 256);
                        emit_transition(&list, &observed, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                        list.SetComputeRootSignature(&rs);
                        list.SetComputeRootUnorderedAccessView(6, written.GetGPUVirtualAddress() + DELTA);
                        list.SetComputeRoot32BitConstants(7, 8, [x, y, z, OFFSET, 0, 0, 0, 0].as_ptr().cast(), 0);
                        list.Dispatch(1, 1, 1);
                        if !alias {
                            emit_transition(&list, &written, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                        }
                        let at = DELTA + u64::from(OFFSET);
                        let stats_va = stats.then_some((observed.GetGPUVirtualAddress(), false));
                        let address = args.GetGPUVirtualAddress() + at;
                        if count {
                            pso::record_indirect_slicer_count_with(&list, address, ROUNDS, 4, &commands,
                                stats_va, |p| list.SetPipelineState(p)).unwrap();
                        } else {
                            pso::record_indirect_slicer_with(&list, address, ROUNDS, 4, &commands,
                                stats_va, |p| list.SetPipelineState(p)).unwrap();
                        }
                        list.SetComputeRootSignature(&rs);
                        pso::record_dispatch_chain_indirect(&list, &sig, &commands, ROUNDS, &observed, [&piece], |p| list.SetPipelineState(p));
                        emit_transition(&list, &commands, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        emit_transition(&list, &observed, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        emit_transition(&list, &args, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        list.CopyBufferRegion(&readback, 0, &observed, 0, 144);
                        list.CopyBufferRegion(&readback, 144, &args, at, 16);
                        list.CopyBufferRegion(&readback, 256, &commands, 0, command_bytes);
                        list.Close().unwrap();
                        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                        serial += 1;
                        queue.Signal(&done, serial).unwrap();
                        fence::wait(&done, serial, &dev, None, 10_000).unwrap();
                        let mut p = std::ptr::null_mut();
                        readback.Map(0, None, Some(&mut p)).unwrap();
                        // Only read initialized words. The 256-byte command records contain padding.
                        let word = |i: usize| p.cast::<u32>().add(i).read();
                        let words: [u32; 36] = std::array::from_fn(word);
                        let input: [u32; 4] = std::array::from_fn(|i| word(36 + i));
                        let records: [[u32; 4]; ROUNDS as usize] = std::array::from_fn(|round| {
                            let base = 64 + round * pso::CHAIN_COMMAND_BYTES as usize / 4;
                            [word(base + 8), word(base + 9), word(base + 10), word(base + 12)]
                        });
                        let tail = 64 + ROUNDS as usize * pso::CHAIN_COMMAND_BYTES as usize / 4;
                        let whole: [u32; 3] = std::array::from_fn(|i| word(tail + i));
                        // Only the count variant writes these two words. Never inspect padding.
                        let counts = count.then(|| [word(tail + 4), word(tail + 5)]);
                        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                        assert_eq!(input, [x, y, z, 0xabcdef01], "producer {label}");
                        let mask = usize::from(x == 0) | (usize::from(y == 0) << 1) | (usize::from(z == 0) << 2);
                        let groups = if mask == 0 { x } else { 0 };
                        assert_eq!(&words[34..36], &[GUARD; 2], "guard {label}");
                        if let Some(counts) = counts {
                            assert_eq!(counts, [u32::from(groups != 0), 0], "tail counts {label}");
                        }
                        let mut expected = [0u32; 32];
                        if stats {
                            let used = groups.div_ceil(4);
                            expected[0] = 1;
                            expected[1] = u32::from(mask != 0);
                            expected[24 + mask] = 1;
                            expected[4] = used;
                            expected[5 + used as usize] = 1;
                        }
                        assert_eq!(&words[..32], &expected, "slicer counters {label}");
                        assert_eq!(whole, [0; 3], "unexpected whole-tail work {label}");
                        for (round, cmd) in records.iter().enumerate() {
                            let n = groups.saturating_sub(4 * round as u32).min(4);
                            let active = u32::from(n != 0);
                            assert_eq!(cmd, &[n, active, active, active], "round {round} grid and count {label}");
                        }
                        assert_eq!(&words[32..34], &[groups, (1u32 << groups) - 1], "executed count and group mask {label}");
                    }
                }
            }
        }
    }

    println!("split-axes-ok enhanced={enhanced} masks=8 queues=2 alias_modes=2 slicers=4 grids=9 checked=144");
}

#[test]
fn gpu_scale_args_reports_uncapped_group_count_feedback() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    unsafe {
        let (rs, pso) = scale_indirect_pipeline(&dev).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let mut fb = IndirectFeedback::new(&dev).unwrap();
        fb.slots.push(IndirectFeedbackSlot::new());

        let make_buf = |heap, state, flags, bytes| test_feedback_buf(&dev, heap, state, flags, bytes);
        let run_once = |io_words: [u32; 10], src_words: [u32; 4], cnt_val: u32, fb: &mut IndirectFeedback, last_cap: u32, flush_warm: bool| -> (Vec<u32>, [u32; 3]) {
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, 1024);
            let io = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let src = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let cnt = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let rb = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, 256);
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            let u = p as *mut u32;
            std::ptr::copy_nonoverlapping(io_words.as_ptr(), u, 10);
            std::ptr::copy_nonoverlapping(src_words.as_ptr(), u.add(64), 4);
            *u.add(128) = cnt_val;
            upload.Unmap(0, None);
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso)).unwrap();
            list.CopyBufferRegion(&io, 0, &upload, 0, 40);
            list.CopyBufferRegion(&src, 0, &upload, 256, 16);
            list.CopyBufferRegion(&cnt, 0, &upload, 512, 4);
            emit_transition(&list, &io, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &cnt, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetComputeRootSignature(&rs);
            for (slot, va) in scale_views(io.GetGPUVirtualAddress(), (io_words[9] != 0).then_some(fb.gpu_va), src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress(), (io_words[7] != 0).then_some(cnt.GetGPUVirtualAddress())) {
                list.SetComputeRootUnorderedAccessView(slot, va);
            }
            list.Dispatch(1, 1, 1);
            emit_transition(&list, &dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&rb, 0, &dst, 0, 32);
            list.Close().unwrap();
            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            fb.slots[0].last_cap = last_cap;
            fb.slots[0].dirty = true;
            fb.dirty = true;
            if flush_warm {
                fb.last_copy = std::time::Instant::now();
                assert!(fb.schedule_copy(queue.as_raw() as usize).is_none(), "warm window throttles copyback before 250 ms");
                fb.last_copy = std::time::Instant::now() - std::time::Duration::from_millis(FEEDBACK_WINDOW_MS as u64 + 50);
            }
            let (copy_cl, fence, val) = fb.schedule_copy(queue.as_raw() as usize).unwrap();
            queue.ExecuteCommandLists(&[Some(copy_cl)]);
            queue.Signal(&fence, val).unwrap();
            while super::super::super::real::fence_completed(&fence) < val {
                std::thread::yield_now();
            }
            assert!(fb.consume_completed());
            let mut rp = std::ptr::null_mut();
            let rrange = D3D12_RANGE { Begin: 0, End: 32 };
            rb.Map(0, Some(&rrange), Some(&mut rp)).unwrap();
            let dst_words = std::slice::from_raw_parts(rp as *const u32, 8).to_vec();
            rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            let rb_range = D3D12_RANGE { Begin: 0, End: 12 };
            let mut fp = std::ptr::null_mut();
            fb.readback.Map(0, Some(&rb_range), Some(&mut fp)).unwrap();
            let hdr_and_slot = std::slice::from_raw_parts(fp.cast::<u32>(), 3);
            let out_fb = [hdr_and_slot[0], hdr_and_slot[1], hdr_and_slot[2]];
            fb.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            (dst_words, out_fb)
        };

        let clamped_before = TWO_PASS[TP_INDIRECT_CLAMPED].load(Ordering::Relaxed);
        let dropped_before = TWO_PASS[TP_INDIRECT_GROUPS_DROPPED].load(Ordering::Relaxed);
        // Case A: 500 groups clamped to cap=16, feedback enabled (slot 1) -> cold flush, 1 cmd clamped, 484 dropped, raw_n=500
        let (dst_a, fb_a) = run_once([1, 16, 4, 2, 16, 0, 0, 1, 0, 1], [7, 500, 1, 1], 1, &mut fb, 16, false);
        assert_eq!(&dst_a[0..8], &[7, 16, 1, 1, 7, 32, 1, 1]);
        assert_eq!(fb_a, [1, 484, 501]);
        assert_eq!(fb.slots[0].hint(), Some(500));
        assert_eq!(TWO_PASS[TP_INDIRECT_CLAMPED].load(Ordering::Relaxed) - clamped_before, 1);
        assert_eq!(TWO_PASS[TP_INDIRECT_GROUPS_DROPPED].load(Ordering::Relaxed) - dropped_before, 484);

        // Case B: live=0 (count=0) after copy_list cleared gpu buffer -> encoded=1 (raw_n=0), active slot stays warm
        let (dst_b, fb_b) = run_once([1, 16, 4, 2, 16, 0, 0, 1, 0, 1], [7, 500, 1, 1], 0, &mut fb, 16, true);
        assert_eq!(&dst_b[0..8], &[7, 0, 1, 1, 7, 0, 1, 1]);
        assert_eq!(fb_b, [0, 0, 1]);
        assert_eq!(fb.slots[0].hint(), Some(500), "active slot stays warm across zero-group culling");

        // Case C: fb_slot=0 leaves feedback buffer at 0 while still clamping normally
        let (_, fb_c) = run_once([1, 16, 4, 2, 16, 0, 0, 1, 0, 0], [7, 999, 1, 1], 1, &mut fb, 16, true);
        assert_eq!(fb_c, [0, 0, 0]);
    }
}

#[test]
fn gpu_scale_args_wave_reduced_feedback_matches_multi_and_partial_waves() {
    let _warp_guard = lock_warp_tests();
    let dxil = crate::gpu::recomp::dxc::compile(SCALE_ARGS_HLSL, "main", "cs_6_6", &[]).expect("compile SCALE_ARGS_HLSL");
    let dis = crate::gpu::dxil::validate::disassemble(&dxil).expect("disassemble SCALE_ARGS_HLSL");
    assert!(dis.contains("dx.op.waveIsFirstLane"), "SCALE_ARGS_HLSL must guard global atomics with WaveIsFirstLane:\n{dis}");
    assert!(dis.contains("dx.op.waveAllOp(i32 135,"), "SCALE_ARGS_HLSL must wave-count overflowed commands via WaveAllBitCount:\n{dis}");
    assert!(dis.contains("dx.op.waveActiveOp.i32(i32 119,") && dis.contains(", i8 0, i8 1)"), "SCALE_ARGS_HLSL must wave-sum excess groups:\n{dis}");
    assert!(dis.contains("dx.op.waveActiveOp.i32(i32 119,") && dis.contains(", i8 3, i8 1)"), "SCALE_ARGS_HLSL must wave-max raw_n + 1:\n{dis}");

    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    unsafe {
        let (rs, pso) = scale_indirect_pipeline(&dev).unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let mut fb = IndirectFeedback::new(&dev).unwrap();
        fb.slots.push(IndirectFeedbackSlot::new());

        let make_buf = |heap, state, flags, bytes| test_feedback_buf(&dev, heap, state, flags, bytes);

        let run_batch = |cmds: &[[u32; 4]], live: u32, cap: u32, fb: &mut IndirectFeedback, flush_warm: bool| -> [u32; 3] {
            let count = cmds.len() as u32;
            let src_bytes = (cmds.len() * 16).max(16) as u64;
            let dst_bytes = (src_bytes * 2).max(256);
            let upload_bytes = (512 + src_bytes + 256).next_multiple_of(256);
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, upload_bytes);
            let io = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let src = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, src_bytes);
            let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dst_bytes);
            let cnt = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let io_words: [u32; 11] = [count, 16, 4, 2, cap, 0, 0, 1, 0, 1, 0];
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            let u = p as *mut u32;
            std::ptr::copy_nonoverlapping(io_words.as_ptr(), u, io_words.len());
            *u.add(64) = live;
            for (i, c) in cmds.iter().enumerate() {
                std::ptr::copy_nonoverlapping(c.as_ptr(), u.add(128 + i * 4), 4);
            }
            upload.Unmap(0, None);

            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso)).unwrap();
            list.CopyBufferRegion(&io, 0, &upload, 0, (io_words.len() * 4) as u64);
            list.CopyBufferRegion(&cnt, 0, &upload, 256, 4);
            list.CopyBufferRegion(&src, 0, &upload, 512, src_bytes);
            emit_transition(&list, &io, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &cnt, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetComputeRootSignature(&rs);
            for (slot, va) in scale_views(io.GetGPUVirtualAddress(), Some(fb.gpu_va), src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress(), Some(cnt.GetGPUVirtualAddress())) {
                list.SetComputeRootUnorderedAccessView(slot, va);
            }
            list.Dispatch(count.div_ceil(64), 1, 1);
            list.Close().unwrap();
            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            fb.slots[0].last_cap = cap;
            fb.slots[0].dirty = true;
            fb.dirty = true;
            if flush_warm {
                fb.last_copy = std::time::Instant::now() - std::time::Duration::from_millis(FEEDBACK_WINDOW_MS as u64 + 50);
            }
            let (copy_cl, fence, val) = fb.schedule_copy(queue.as_raw() as usize).unwrap();
            queue.ExecuteCommandLists(&[Some(copy_cl)]);
            queue.Signal(&fence, val).unwrap();
            while super::super::super::real::fence_completed(&fence) < val {
                std::thread::yield_now();
            }
            assert!(fb.consume_completed());
            let rb_range = D3D12_RANGE { Begin: 0, End: 12 };
            let mut fp = std::ptr::null_mut();
            fb.readback.Map(0, Some(&rb_range), Some(&mut fp)).unwrap();
            let hdr_and_slot = std::slice::from_raw_parts(fp.cast::<u32>(), 3);
            let out_fb = [hdr_and_slot[0], hdr_and_slot[1], hdr_and_slot[2]];
            fb.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            out_fb
        };

        // 75 commands (2 threadgroups, partial tail wave), live=70 (last 5 culled), cap=32.
        let mut cmds = Vec::with_capacity(75);
        let mut exp_over = 0u32;
        let mut exp_excess = 0u32;
        let mut exp_max = 0u32;
        for i in 0..75u32 {
            let (gx, gy, gz) = match i % 5 {
                0 => (0, 1, 1),                // zero groups
                1 => (10 + (i % 17), 1, 1),    // <= cap
                2 => (40 + i, 1, 1),           // > cap
                3 => (7, 9, 1),                // 63 > cap
                _ => (2, 3, 2),                // 12 <= cap
            };
            cmds.push([i, gx, gy, gz]);
            let raw_n = if i < 70 && gx != 0 && gy != 0 && gz != 0 { gx * gy * gz } else { 0 };
            if raw_n > 32 {
                exp_over += 1;
                exp_excess = exp_excess.wrapping_add(raw_n - 32);
            }
            exp_max = exp_max.max(raw_n);
        }
        let fb_multi = run_batch(&cmds, 70, 32, &mut fb, false);
        assert_eq!(fb_multi, [exp_over, exp_excess, exp_max + 1], "multi-wave partial tail feedback mismatch");

        // Second dispatch with zero overflows (every command <= cap=1000) across 37 commands (partial wave).
        let small: Vec<[u32; 4]> = (0..37u32).map(|i| [i, (i % 20) + 1, 1, 1]).collect();
        let fb_no_over = run_batch(&small, 37, 1000, &mut fb, true);
        assert_eq!(fb_no_over, [0, 0, 21], "non-overflowing partial wave must record 0 clamped / 0 excess / max=20");
    }
}

#[test]
fn indirect_feedback_copyback_grows_on_clamp_and_decays_over_windows() {
    let _warp_guard = lock_warp_tests();
    // Unused PSO drops straight to 0 hint on its first 0-group window.
    let mut unused = IndirectFeedbackSlot::new();
    assert_eq!(unused.hint(), None);
    unused.in_flight_cap = 100;
    unused.apply_window(1); // raw_n = 0, !ever_nonzero
    assert_eq!(unused.hint(), Some(0));

    let mut slot = IndirectFeedbackSlot::new();
    assert_eq!(slot.hint(), None);
    // First clamped window bumps all history entries immediately and marks ever_nonzero.
    slot.in_flight_cap = 16;
    slot.apply_window(501); // raw_n = 500 > cap 16
    assert_eq!(slot.hint(), Some(500));
    // Idle window (encoded=0) preserves history.
    slot.in_flight_cap = u32::MAX;
    slot.apply_window(0);
    assert_eq!(slot.hint(), Some(500));
    // FEEDBACK_HISTORY smaller non-zero windows retain monotonic peak_ever (500) so the next
    // full-visibility frame does not clamp after a quiet/culled interval.
    for _ in 0..FEEDBACK_HISTORY {
        slot.in_flight_cap = 1000;
        slot.apply_window(11); // raw_n = 10
    }
    assert_eq!(slot.hint(), Some(500));
    // Frustum-culled active PSO (encoded=1 -> raw_n=0) also retains peak_ever instead of collapsing.
    for _ in 0..FEEDBACK_HISTORY {
        slot.in_flight_cap = 100;
        slot.apply_window(1);
    }
    assert_eq!(slot.hint(), Some(500));

    // Also exercise pre-recorded copy_list submission through poll_two_pass_feedback on WARP.
    let Some(dev) = warp_device_for_test() else { return };
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let q_raw = queue.as_raw();
        let dev_key = dev.as_raw() as usize;
        let (_va, fb_slot, cold_hint) = prepare_indirect_feedback(&dev, 0x7700_0001).unwrap();
        assert_eq!(cold_hint, None);
        mark_indirect_feedback_used(dev_key, fb_slot, 64, q_raw as usize, None);
        poll_two_pass_feedback(q_raw);
        let wait_fence = {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(fb.copy_in_flight);
            (fb.copy_fence.clone(), fb.copy_val)
        };
        while super::super::super::real::fence_completed(&wait_fence.0) < wait_fence.1 {
            std::thread::yield_now();
        }
        poll_two_pass_feedback(q_raw);
        FEEDBACK.lock().unwrap().as_mut().unwrap().remove(&dev_key);
    }
}

#[test]
fn indirect_feedback_mixed_cap_marks_ambiguous_vs_confirmed_overflow() {
    assert_eq!(classify_window_clamp(100, 100, 100), ClampAttribution::None);
    assert_eq!(classify_window_clamp(101, 100, 100), ClampAttribution::Confirmed);
    assert_eq!(classify_window_clamp(160, 100, 200), ClampAttribution::MixedCapAmbiguous);
    assert_eq!(classify_window_clamp(200, 100, 200), ClampAttribution::MixedCapAmbiguous);
    assert_eq!(classify_window_clamp(201, 100, 200), ClampAttribution::Confirmed);
    assert_eq!(classify_window_clamp(160, u32::MAX, 0), ClampAttribution::None);

    let mut slot = IndirectFeedbackSlot::for_pso(0x1234, 46_592, 1);
    slot.note_use(100, 10);
    slot.note_use(200, 12);
    slot.snapshot_for_copy();
    assert_eq!(slot.in_flight_cap, 100);
    assert_eq!(slot.in_flight_cap_max, 200);
    assert_eq!(slot.in_flight_frame_min, 10);
    assert_eq!(slot.in_flight_frame_max, 12);
    assert_eq!(slot.window_gen, 1);
    // Mixed-cap (80,100)+(160,200) -> raw=160 is ambiguous, must not flood all history slots as confirmed.
    assert_eq!(slot.apply_window(161), ClampAttribution::MixedCapAmbiguous);
    assert_eq!(slot.hint(), Some(160));
    // Raw > cap_max (201 > 200) is confirmed overflow even under mixed caps.
    slot.note_use(100, 13);
    slot.note_use(200, 14);
    slot.snapshot_for_copy();
    assert_eq!(slot.window_gen, 2);
    assert_eq!(slot.apply_window(202), ClampAttribution::Confirmed);
    assert_eq!(slot.hint(), Some(201));
}

#[test]
fn indirect_feedback_waits_for_submit_before_copyback() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let q_raw = queue.as_raw();
        let dev_key = dev.as_raw() as usize;
        let ids = Box::new([0u8; 2]);
        let list = ids.as_ptr() as *mut c_void;
        reset(list, ids.as_ptr() as usize + 1, 0);
        let (_va, fb_slot, _) = prepare_indirect_feedback(&dev, 0x7700_0002).unwrap();
        with(list, |s| s.fb_uses.push((dev_key, fb_slot, 64, Default::default())));
        track_two_pass_list(list as usize);

        // Recording without submission must not trigger copyback.
        poll_two_pass_feedback(q_raw);
        {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(!fb.dirty && !fb.copy_in_flight);
        }

        // Submitting commits `fb_uses`, after which polling submits the copyback.
        let (fence, _) = make_test_fence(0);
        two_pass_submitted(q_raw, Some(&fence), 2, &[list]);
        two_pass_submitted(q_raw, Some(&fence), 1, &[list]);
        let pending_value = FEEDBACK.lock().unwrap().as_ref().unwrap()[&dev_key]
            .pending_fences.iter().find(|(q, ..)| *q == q_raw as usize).map(|(_, _, value)| *value);
        poll_two_pass_feedback(q_raw);
        let wait_fence = {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(fb.copy_in_flight);
            (fb.copy_fence.clone(), fb.copy_val)
        };
        while super::super::super::real::fence_completed(&wait_fence.0) < wait_fence.1 {
            std::thread::yield_now();
        }
        poll_two_pass_feedback(q_raw);
        forget(list);
        FEEDBACK.lock().unwrap().as_mut().unwrap().remove(&dev_key);
        assert_eq!(pending_value, Some(2), "the delayed callback must not lower the feedback fence");
    }
}

#[test]
fn indirect_feedback_ignores_readback_after_device_removal() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    unsafe {
        let mut fb = IndirectFeedback::new(&dev).unwrap();
        assert!(fb.slot_for(0x7700_0003).is_some());
        let (removed_fence, _) = make_test_fence(u64::MAX);
        fb.copy_fence = removed_fence.clone();
        fb.copy_val = 1;
        fb.copy_in_flight = true;
        fb.dirty = true;
        assert!(!fb.consume_completed());
        assert!(fb.removed);
        assert!(fb.copy_in_flight, "removed fence must not release copy_in_flight or map readback");
        assert_eq!(fb.slots[0].hint(), None);
        assert!(fb.schedule_copy(0).is_none());
        assert!(fb.slot_for(0x7700_0004).is_none());

        // Also verify schedule_copy aborts cleanly if a pending queue fence already hit u64::MAX.
        let mut fb2 = IndirectFeedback::new(&dev).unwrap();
        assert!(fb2.slot_for(0x7700_0005).is_some());
        fb2.dirty = true;
        fb2.pending_fences.push((1, removed_fence, 4));
        assert!(fb2.schedule_copy(0).is_none());
        assert!(fb2.removed);
    }
}

#[test]
fn indirect_feedback_defers_copy_across_foreign_queue_without_wait() {
    let _warp_guard = lock_warp_tests();
    let Some(dev) = warp_device_for_test() else { return };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        let q1 = TestQueue::new(&dev);
        let q2 = TestQueue::new(&dev);
        let q1_raw = q1.as_raw();
        let q2_raw = q2.as_raw();
        let (_va, fb_slot, _) = prepare_indirect_feedback(&dev, 0x7700_0006).unwrap();

        // Record feedback use on Q1 with a pending fence mark.
        let (f1, completed1) = make_test_fence(0);
        mark_indirect_feedback_used(dev_key, fb_slot, 64, q1_raw as usize, Some((&f1, 1)));

        // Polling on another queue Q2 while Q1's mark is pending defers the copy (no Wait).
        poll_two_pass_feedback(q2_raw);
        {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(!fb.copy_in_flight, "copy must defer while another queue's feedback mark is pending");
            assert!(fb.dirty, "deferred copy must remain dirty for a later poll");
            assert_eq!(fb.pending_fences.len(), 1);
        }

        // Once Q1's fence completes, Q2 schedules and finishes the copy without emitting Wait.
        completed1.store(1, Ordering::Release);
        poll_two_pass_feedback(q2_raw);
        let wait_fence = {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(fb.copy_in_flight, "copy must schedule once foreign queue fence completes");
            assert!(!fb.dirty);
            assert!(fb.pending_fences.is_empty());
            (fb.copy_fence.clone(), fb.copy_val)
        };
        while super::super::super::real::fence_completed(&wait_fence.0) < wait_fence.1 {
            std::thread::yield_now();
        }
        poll_two_pass_feedback(q2_raw);
        {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(!fb.copy_in_flight);
        }
        FEEDBACK.lock().unwrap().as_mut().unwrap().remove(&dev_key);
    }
}

#[test]
fn indirect_feedback_expired_deferral_clears_hint_and_waits_for_foreign_writer() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    let dev_key = dev.as_raw() as usize;
    unsafe {
        let Ok(q1): windows::core::Result<ID3D12CommandQueue> =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        else {
            crate::gpu::recomp::runner::skip_test("no direct command queue");
            return;
        };
        let Ok(q2): windows::core::Result<ID3D12CommandQueue> =
            dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
        else {
            crate::gpu::recomp::runner::skip_test("no second direct command queue");
            return;
        };
        if let Some(m) = FEEDBACK.lock().unwrap().as_mut() {
            m.remove(&dev_key);
        }
        let (rs, pso) = scale_indirect_pipeline(&dev).unwrap();
        let q1_raw = q1.as_raw();
        let q2_raw = q2.as_raw();
        let (fb_va, fb_slot, _) = prepare_indirect_feedback(&dev, 0x7700_0007).unwrap();
        let slot_idx = (fb_slot - 1) as usize;

        // Seed a stale warm CPU hint and make the copy window due.
        {
            let mut g = FEEDBACK.lock().unwrap();
            let fb = g.as_mut().unwrap().get_mut(&dev_key).unwrap();
            fb.slots[slot_idx].apply_window(17); // raw_n = 16
            assert_eq!(fb.slots[slot_idx].hint(), Some(16));
            fb.last_copy = std::time::Instant::now() - std::time::Duration::from_millis(FEEDBACK_WINDOW_MS as u64 + 50);
        }

        let make_buf = |heap, state, flags, bytes| test_feedback_buf(&dev, heap, state, flags, bytes);
        let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, 1024);
        let io = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
        let src = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
        let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
        let cnt = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
        let io_words = [1u32, 16, 4, 2, 16, 0, 0, 1, 0, fb_slot];
        let src_words = [7u32, 500, 1, 1];
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        let u = p as *mut u32;
        std::ptr::copy_nonoverlapping(io_words.as_ptr(), u, 10);
        std::ptr::copy_nonoverlapping(src_words.as_ptr(), u.add(64), 4);
        *u.add(128) = 1;
        upload.Unmap(0, None);

        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso)).unwrap();
        list.CopyBufferRegion(&io, 0, &upload, 0, 40);
        list.CopyBufferRegion(&src, 0, &upload, 256, 16);
        list.CopyBufferRegion(&cnt, 0, &upload, 512, 4);
        emit_transition(&list, &io, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        emit_transition(&list, &src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        emit_transition(&list, &cnt, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list.SetComputeRootSignature(&rs);
        for (slot, va) in scale_views(io.GetGPUVirtualAddress(), Some(fb_va), src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress(), Some(cnt.GetGPUVirtualAddress())) {
            list.SetComputeRootUnorderedAccessView(slot, va);
        }
        list.Dispatch(1, 1, 1);
        list.Close().unwrap();

        // Always signal the gate fence and drain queued work on every exit path (including panic),
        // dropping before the GPU buffers/allocator above so nothing in flight is freed early.
        struct FeedbackGateCleanup {
            dev_key: usize,
            gate: ID3D12Fence,
            q1_done: Option<ID3D12Fence>,
            q1_raw: usize,
            q2_raw: usize,
        }
        impl Drop for FeedbackGateCleanup {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.gate.Signal(1);
                    if let Some(done) = &self.q1_done {
                        let _ = done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default());
                    }
                    let in_flight = FEEDBACK
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .and_then(|m| m.get(&self.dev_key))
                        .filter(|fb| fb.copy_in_flight)
                        .map(|fb| (fb.copy_fence.clone(), fb.copy_val));
                    if let Some((f, v)) = in_flight {
                        let _ = f.SetEventOnCompletion(v, windows::Win32::Foundation::HANDLE::default());
                    }
                    if let Some(m) = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                        m.remove(&self.dev_key);
                    }
                    super::super::super::queue_submit::release(self.q2_raw, || 0);
                    super::super::super::queue_submit::release(self.q1_raw, || 0);
                }
            }
        }

        // Put a real GPU feedback writer on Q1 behind a gate fence so Q1's UAV dispatch stays in flight.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let q1_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut cleanup = FeedbackGateCleanup {
            dev_key,
            gate: gate.clone(),
            q1_done: None,
            q1_raw: q1_raw as usize,
            q2_raw: q2_raw as usize,
        };
        q1.Wait(&gate, 1).unwrap();
        let cl: ID3D12CommandList = list.cast().unwrap();
        q1.ExecuteCommandLists(&[Some(cl)]);
        q1.Signal(&q1_done, 1).unwrap();
        cleanup.q1_done = Some(q1_done.clone());

        mark_indirect_feedback_used(dev_key, fb_slot, 16, q1_raw as usize, Some((&q1_done, 1)));

        // 1. Before FEEDBACK_DEFER_LIMIT, Q2 defers and keeps the existing CPU hint intact.
        poll_two_pass_feedback(q2_raw);
        {
            let mut g = FEEDBACK.lock().unwrap();
            let fb = g.as_mut().unwrap().get_mut(&dev_key).unwrap();
            assert!(!fb.copy_in_flight, "copy must defer while Q1's feedback writer is pending");
            assert!(fb.dirty);
            assert_eq!(fb.pending_fences.len(), 1);
            assert!(fb.deferred_since.is_some());
            assert_eq!(fb.slots[slot_idx].hint(), Some(16), "hint stays intact before deferral limit");
            fb.deferred_since = Some(std::time::Instant::now() - FEEDBACK_DEFER_LIMIT - std::time::Duration::from_millis(50));
        }

        // 2. Past FEEDBACK_DEFER_LIMIT, Q2 expires the stale CPU hint while STILL deferring the
        //    GPU readback/clear and preserving Q1's foreign mark and dirty state.
        poll_two_pass_feedback(q2_raw);
        {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(!fb.copy_in_flight, "Q2 must not issue readback/clear while Q1's feedback writer is still gated");
            assert!(fb.dirty, "dirty state must stay set while waiting for Q1");
            assert_eq!(fb.pending_fences.len(), 1, "foreign queue mark must stay preserved");
            assert_eq!(fb.slots[slot_idx].hint(), None, "stale CPU hint must clear past FEEDBACK_DEFER_LIMIT");
        }

        // 3. Unblock Q1, wait for its feedback writer and mark, then Q2 collects Q1's real sample (500).
        gate.Signal(1).unwrap();
        q1_done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        poll_two_pass_feedback(q2_raw);
        let wait_fence = {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(fb.copy_in_flight, "Q2 must schedule copyback once Q1's mark completes");
            assert!(fb.deferred_since.is_none());
            assert!(!fb.dirty);
            assert!(fb.pending_fences.is_empty());
            (fb.copy_fence.clone(), fb.copy_val)
        };
        wait_fence.0.SetEventOnCompletion(wait_fence.1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        poll_two_pass_feedback(q2_raw);
        {
            let g = FEEDBACK.lock().unwrap();
            let fb = &g.as_ref().unwrap()[&dev_key];
            assert!(!fb.copy_in_flight);
            assert_eq!(fb.slots[slot_idx].hint(), Some(500), "Q2 must read back the sample written by Q1");
        }
        drop(cleanup);
    }
}

#[test]
fn gpu_scale_args_multi_slice_partitions_groups_and_reports_total_cap_feedback() {
    let _warp_guard = lock_warp_tests();
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        crate::gpu::recomp::runner::skip_test("no SM 6.6 GPU");
        return;
    };
    unsafe {
        let (rs, pso) = scale_indirect_pipeline(&dev).unwrap();
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let mut fb = IndirectFeedback::new(&dev).unwrap();
        fb.slots.push(IndirectFeedbackSlot::new());

        let make_buf = |heap, state, flags, bytes| test_feedback_buf(&dev, heap, state, flags, bytes);
        let run_sliced = |raw_n: u32,
                          cap: u32,
                          split: u32,
                          slices: u32,
                          fb: &mut IndirectFeedback,
                          flush_warm: bool|
         -> (Vec<u32>, [u32; 3]) {
            let dst_words_count = (slices as usize) * 8;
            let dst_bytes = (dst_words_count * 4).max(256) as u64;
            let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE, 1024);
            let io = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let src = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, dst_bytes);
            let cnt = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 256);
            let rb = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE, dst_bytes);

            assert_eq!(feedback_word(0, slices, true), 0);
            assert_eq!(feedback_word(1, slices, false), 1);
            assert_eq!(feedback_word(1, 1, true), 1);
            let io_words: [u32; 12] = [1, 16, 4, split, cap, 0, 0, 1, 0, feedback_word(1, slices, true), 0, slices];
            let src_words: [u32; 4] = [0xBEEF, raw_n, 1, 1];
            let mut p = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut p)).unwrap();
            let u = p as *mut u32;
            std::ptr::copy_nonoverlapping(io_words.as_ptr(), u, io_words.len());
            std::ptr::copy_nonoverlapping(src_words.as_ptr(), u.add(64), 4);
            *u.add(128) = 1;
            upload.Unmap(0, None);

            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso)).unwrap();
            list.CopyBufferRegion(&io, 0, &upload, 0, (io_words.len() * 4) as u64);
            list.CopyBufferRegion(&src, 0, &upload, 256, 16);
            list.CopyBufferRegion(&cnt, 0, &upload, 512, 4);
            emit_transition(&list, &io, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &src, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            emit_transition(&list, &cnt, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetComputeRootSignature(&rs);
            for (slot, va) in scale_views(io.GetGPUVirtualAddress(), Some(fb.gpu_va), src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress(), Some(cnt.GetGPUVirtualAddress())) {
                list.SetComputeRootUnorderedAccessView(slot, va);
            }
            list.Dispatch(1, 1, 1);
            emit_transition(&list, &dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list.CopyBufferRegion(&rb, 0, &dst, 0, (dst_words_count * 4) as u64);
            list.Close().unwrap();

            let cl: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(cl)]);
            fb.slots[0].last_cap = cap * slices;
            fb.slots[0].dirty = true;
            fb.dirty = true;
            if flush_warm {
                fb.last_copy = std::time::Instant::now() - std::time::Duration::from_millis(FEEDBACK_WINDOW_MS as u64 + 50);
            }
            let (copy_cl, fence, val) = fb.schedule_copy(queue.as_raw() as usize).unwrap();
            queue.ExecuteCommandLists(&[Some(copy_cl)]);
            queue.Signal(&fence, val).unwrap();
            while super::super::super::real::fence_completed(&fence) < val {
                std::thread::yield_now();
            }
            assert!(fb.consume_completed());

            let mut rp = std::ptr::null_mut();
            let rrange = D3D12_RANGE { Begin: 0, End: dst_words_count * 4 };
            rb.Map(0, Some(&rrange), Some(&mut rp)).unwrap();
            let dst_words = std::slice::from_raw_parts(rp as *const u32, dst_words_count).to_vec();
            rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));

            let mut fp = std::ptr::null_mut();
            let words = SLICE_STATS_WORD + 2;
            fb.readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: words * 4 }), Some(&mut fp)).unwrap();
            let hdr_and_slot = std::slice::from_raw_parts(fp.cast::<u32>(), words);
            let stats = [hdr_and_slot[SLICE_STATS_WORD], hdr_and_slot[SLICE_STATS_WORD + 1]];
            let out_fb = [hdr_and_slot[0], hdr_and_slot[1], hdr_and_slot[2]];
            fb.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert_eq!(stats, [slices, raw_n.div_ceil(cap).min(slices)]);
            (dst_words, out_fb)
        };

        // Case 1: 12,320 groups across 3 slices of cap=5236 (split=2) -> [5236, 5236, 1848], 0 dropped!
        let (dst1, fb1) = run_sliced(12_320, 5_236, 2, 3, &mut fb, false);
        assert_eq!(
            dst1,
            vec![
                0xBEEF, 5_236, 1, 1, 0xBEEF, 10_472, 1, 1, // slice 0 (compute, mesh)
                0xBEEF, 5_236, 1, 1, 0xBEEF, 10_472, 1, 1, // slice 1 (compute, mesh)
                0xBEEF, 1_848, 1, 1, 0xBEEF, 3_696, 1, 1,  // slice 2 (compute, mesh)
            ]
        );
        assert_eq!(fb1, [0, 0, 12_321]);

        // Case 2: small draw (200 groups) in 3-slice layout -> slice 0 gets 200, slices 1..2 become GPU no-ops (0,1,1).
        let (dst2, fb2) = run_sliced(200, 5_236, 1, 3, &mut fb, true);
        assert_eq!(
            dst2,
            vec![
                0xBEEF, 200, 1, 1, 0xBEEF, 200, 1, 1,
                0xBEEF, 0, 1, 1, 0xBEEF, 0, 1, 1,
                0xBEEF, 0, 1, 1, 0xBEEF, 0, 1, 1,
            ]
        );
        assert_eq!(fb2, [0, 0, 201]);

        // Case 3: overflow past total_cap (20,000 > 3 * 5,236 = 15,708) -> clamps all 3 slices and reports 4,292 excess.
        let (dst3, fb3) = run_sliced(20_000, 5_236, 1, 3, &mut fb, true);
        assert_eq!(
            dst3,
            vec![
                0xBEEF, 5_236, 1, 1, 0xBEEF, 5_236, 1, 1,
                0xBEEF, 5_236, 1, 1, 0xBEEF, 5_236, 1, 1,
                0xBEEF, 5_236, 1, 1, 0xBEEF, 5_236, 1, 1,
            ]
        );
        assert_eq!(fb3, [1, 4_292, 20_001]);
    }
}

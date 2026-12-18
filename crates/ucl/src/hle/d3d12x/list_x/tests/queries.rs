use super::*;

#[test]
fn query_overrides_keep_the_same_order_for_dense_and_sparse_ranges() {
    let m = HashMap::from([((5, 1), 8), ((5, 4), 12), ((3, 3), 15), ((5, 2), 9), ((5, u32::MAX), 20)]);
    for limit in [5, u32::MAX] {
        assert_eq!(super::super::graphics_state::query_overrides(&m, 5, 2, limit), [(2, 9), (4, 12)]);
    }
}

#[test]
fn resolve_rejects_unrepresentable_ranges_before_recording() {
    #[repr(C)]
    struct List { vt: *const usize, seen: Vec<u64> }
    unsafe extern "system" fn record(this: *mut c_void, _: usize, _: D3D12_QUERY_TYPE,
        _: u32, _: u32, _: usize, offset: u64) {
        (*this.cast::<List>()).seen.push(offset);
    }
    let mut orig = [0usize; 70];
    orig[PC_RESOLVE_QUERY_DATA] = record as usize;
    let ext = [orig.as_ptr() as usize, 0];
    let mut list = List { vt: unsafe { ext.as_ptr().add(1) }, seen: Vec::new() };
    let ptr = (&mut list as *mut List).cast();
    let dest = 0x7700_0240;
    let _vram_lock = super::super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    real::set_test_console_buffer(dest, Some((0x4560_0000, 64)));
    let resolve = |first, count, offset| unsafe {
        resolve_query_data_x(ptr, 0x1000, D3D12_QUERY_TYPE_TIMESTAMP, first, count, dest, offset)
    };
    resolve(0, 2, 48);
    resolve(0, 2, 56);
    resolve(0, 1, 4);
    resolve(0, 0, 0);
    resolve(u32::MAX, 2, 0);
    resolve(0, 1, u64::MAX - 7);
    unsafe {
        // Even a single pipeline statistics record is larger than this buffer.
        resolve_query_data_x(ptr, 0x1000, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, dest, 0);
        resolve_query_data_x(ptr, 0, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, dest, 0);
        resolve_query_data_x(ptr, 0x1000, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, 0, 0);
    }
    real::set_test_buffer_delta(dest, Some(4));
    resolve(0, 1, 0);
    real::set_test_buffer_delta(dest, Some(256));
    resolve(0, 2, 48);
    real::set_test_buffer_delta(dest, Some(u64::MAX - 7));
    resolve(0, 1, 8);
    resolve(0, 1, 0);
    real::set_test_buffer_delta(dest, None);
    real::set_test_console_buffer(dest, None);
    LISTS.remove(ptr as usize);
    assert_eq!(list.seen, [48, 304]);
}

/// Write64BitValueBottomOfPipeX / Write64BitValueTopOfPipeX with timestamp flags targeting
/// writable memory outside unified memory resolve through the timestamp readback buffer and
/// land once the queue completes. Unaligned and unwritable addresses are ignored.
#[test]
fn timestamps_outside_unified_memory_land_after_the_queue() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
        }
        let dev = dev.unwrap();
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();

        let list_ptr = list.as_raw();
        let orig_vt = *(list_ptr as *const *const usize);
        let mut ext_vt = [0usize; 65];
        ext_vt[0] = orig_vt as usize;
        std::ptr::copy_nonoverlapping(orig_vt, ext_vt.as_mut_ptr().add(1), 64);

        on_create(list_ptr, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        *(list_ptr as *mut *const usize) = ext_vt.as_ptr().add(1);

        let bottom_ts = Box::new(0u64);
        let top_ts = Box::new(0u64);
        let bottom_va = bottom_ts.as_ref() as *const u64 as u64;
        let top_va = top_ts.as_ref() as *const u64 as u64;

        // Unaligned and null targets are ignored without queueing CPU writes.
        write64_bottom_x(list_ptr, bottom_va + 4, 0, 0, BOTTOM_TIMESTAMPS);
        write64_bottom_x(list_ptr, 0, 0, 0, BOTTOM_TIMESTAMPS);
        LISTS.with_if_present(list_ptr as usize, |s| {
            assert!(s.cpu_writes.is_empty());
        }).unwrap();

        // Valid 8-byte aligned non-UMA targets record GPU timestamp queries + readback copies.
        write64_top_x(list_ptr, top_va, 0, TOP_TIMESTAMPS);
        write64_bottom_x(list_ptr, bottom_va, 0, 0, BOTTOM_TIMESTAMPS);
        LISTS.with_if_present(list_ptr as usize, |state| {
            assert_eq!(state.cpu_writes.len(), 2);
            assert!(state.written_ranges.overlaps(WriteProducer::CpuAfterSegment, top_va, 8));
            assert!(state.written_ranges.overlaps(WriteProducer::CpuAfterSegment, bottom_va, 8));
            assert!(!state.written_ranges.overlaps(WriteProducer::InSegmentGpu, top_va, 8));
        }).unwrap();

        // Restore the real vtable before closing and executing on the PC queue.
        *(list_ptr as *mut *const usize) = orig_vt;
        list.Close().unwrap();
        let cl: ID3D12CommandList = list.cast().unwrap();
        q.ExecuteCommandLists(&[Some(cl)]);
        cpu_writes_after(q.as_raw(), &[list_ptr]);

        let t = Instant::now();
        while (*(bottom_va as *const AtomicU64)).load(Ordering::Acquire) == 0 || (*(top_va as *const AtomicU64)).load(Ordering::Acquire) == 0 {
            assert!(t.elapsed().as_secs() < 5, "non-UMA GPU timestamp never landed (top={}, bottom={})", *top_ts, *bottom_ts);
            std::thread::yield_now();
        }
        assert_ne!(*top_ts, 0);
        assert_ne!(*bottom_ts, 0);

        on_release(list_ptr as usize);
    }
}

#[test]
fn write_buffer_immediate_on_open_existing_heap_visible_to_cpu() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
        }
        let dev = dev.unwrap();
        let dev3: ID3D12Device3 = dev.cast().unwrap();

        let mem = VirtualAlloc(std::ptr::null(), 0x1_0000, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
        assert!(!mem.is_null());
        let base = mem as usize;

        let heap: ID3D12Heap = dev3.OpenExistingHeapFromAddress(mem).expect("OpenExistingHeapFromAddress");
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 0x1_0000,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        dev.CreatePlacedResource(&heap, 0, &buf_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buf).unwrap();
        let buf = buf.unwrap();
        let gpu_va = buf.GetGPUVirtualAddress();

        // Upload buffer holding known u64 for CopyBufferRegion comparison
        let up_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut up: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &up_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut up,
        )
        .unwrap();
        let up = up.unwrap();
        let mut up_ptr = std::ptr::null_mut();
        up.Map(0, None, Some(&mut up_ptr)).unwrap();
        *(up_ptr as *mut u64) = 0xCAFE_BABE_DEAD_BEEFu64;
        up.Unmap(0, None);

        // Readback buffer to inspect what the GPU itself sees at +0x100, +0x180, +0x200
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &up_desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .unwrap();
        let rb = rb.unwrap();

        // 1. DIRECT queue: WriteBufferImmediate at +0x100 and CopyBufferRegion at +0x200
        let dq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let dl: ID3D12GraphicsCommandList2 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let make_barrier = |before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(buf.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };

        dl.ResourceBarrier(&[make_barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        let p_direct = [
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: gpu_va + 0x100, Value: 0x0000_0677 },
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: gpu_va + 0x104, Value: 0x0000_0000 },
        ];
        let m_direct = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT; 2];
        dl.WriteBufferImmediate(2, p_direct.as_ptr(), Some(m_direct.as_ptr()));
        dl.CopyBufferRegion(&buf, 0x200, &up, 0, 8);
        dl.ResourceBarrier(&[make_barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        dl.Close().unwrap();
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl)]);
        dq.Signal(&fence, 1).unwrap();
        crate::gpu::fence::wait(&fence, 1, &dev, None, 2000).unwrap();

        // 2. COMPUTE queue: WriteBufferImmediate at +0x180
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let cl2: ID3D12GraphicsCommandList2 = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).unwrap();
        cl2.ResourceBarrier(&[make_barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        let p_comp = [
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: gpu_va + 0x180, Value: 0x0000_0677 },
            D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: gpu_va + 0x184, Value: 0x1122_3344 },
        ];
        let m_comp = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT; 2];
        cl2.WriteBufferImmediate(2, p_comp.as_ptr(), Some(m_comp.as_ptr()));
        cl2.ResourceBarrier(&[make_barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
        cl2.Close().unwrap();
        let ccl: ID3D12CommandList = cl2.cast().unwrap();
        cq.ExecuteCommandLists(&[Some(ccl)]);
        cq.Signal(&fence, 2).unwrap();
        crate::gpu::fence::wait(&fence, 2, &dev, None, 2000).unwrap();

        // 3. GPU readback of +0x100, +0x180, +0x200
        let da2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let dl2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da2, None).unwrap();
        dl2.CopyBufferRegion(&rb, 0, &buf, 0x100, 8);
        dl2.CopyBufferRegion(&rb, 8, &buf, 0x180, 8);
        dl2.CopyBufferRegion(&rb, 16, &buf, 0x200, 8);
        dl2.Close().unwrap();
        let dcl2: ID3D12CommandList = dl2.cast().unwrap();
        dq.ExecuteCommandLists(&[Some(dcl2)]);
        dq.Signal(&fence, 3).unwrap();
        crate::gpu::fence::wait(&fence, 3, &dev, None, 2000).unwrap();

        let cpu_direct = *((base + 0x100) as *const u64);
        let cpu_comp = *((base + 0x180) as *const u64);
        let cpu_copy = *((base + 0x200) as *const u64);
        let mut rb_ptr = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut rb_ptr)).unwrap();
        let gpu_direct = *(rb_ptr as *const u64);
        let gpu_comp = *((rb_ptr as *const u64).add(1));
        let gpu_copy = *((rb_ptr as *const u64).add(2));
        rb.Unmap(0, None);

        drop(dl);
        drop(dl2);
        drop(cl2);
        drop(buf);
        drop(heap);
        VirtualFree(mem, 0, MEM_RELEASE);

        assert_eq!(cpu_direct, 0x677, "DIRECT WriteBufferImmediate must be visible to CPU (gpu={gpu_direct:#x})");
        assert_eq!(cpu_comp, 0x1122_3344_0000_0677, "COMPUTE WriteBufferImmediate must be visible to CPU (gpu={gpu_comp:#x})");
        assert_eq!(cpu_copy, 0xCAFE_BABE_DEAD_BEEF, "DIRECT CopyBufferRegion must be visible to CPU (gpu={gpu_copy:#x})");
    }
}

#[test]
fn occlusion_tracks_dropped_draws_and_active_counter() {
    let mut occ = Occlusion::default();
    // Clean query with no dropped draws: forwards PC EndQuery and keeps true GPU count.
    assert_eq!(occ.begin((1, 0), D3D12_QUERY_TYPE_OCCLUSION), None);
    assert!(ACTIVE_OCCLUSION_LISTS.load(Ordering::Relaxed) >= 1);
    assert_eq!(occ.end((1, 0)), (true, false));

    // Query that sees a dropped/pending draw: forwards PC EndQuery AND forces visible.
    assert_eq!(occ.begin((1, 1), D3D12_QUERY_TYPE_OCCLUSION), None);
    occ.mark_dropped_draw();
    assert_eq!(occ.end((1, 1)), (true, true));

    // Nested query: outer ends early (force visible, no second PC EndQuery), inner counts cleanly.
    assert_eq!(occ.begin((1, 2), D3D12_QUERY_TYPE_OCCLUSION), None);
    assert_eq!(occ.begin((1, 3), D3D12_QUERY_TYPE_BINARY_OCCLUSION), Some(((1, 2), D3D12_QUERY_TYPE_OCCLUSION)));
    assert!(ACTIVE_OCCLUSION_LISTS.load(Ordering::Relaxed) >= 1);
    assert_eq!(occ.end((1, 3)), (true, false));
    assert_eq!(occ.end((1, 2)), (false, true));

    // End-to-end `note_dropped_draw` fast-path + LISTS integration.
    let fake_list = 0xDEAD_BEE0usize as *mut c_void;
    LISTS.with(fake_list as usize, |s| {
        s.occlusion.begin((7, 42), D3D12_QUERY_TYPE_OCCLUSION);
    });
    note_dropped_draw(fake_list);
    let res = LISTS.remove(fake_list as usize).unwrap().occlusion.end((7, 42));
    assert_eq!(res, (true, true));
}

#[test]
fn resolve_query_data_x_notes_exact_result_bytes_for_all_query_types() {
    const CHILD: &str = "UCL_TEST_RESOLVE_QUERY_SIZES_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::list_x::tests::queries::resolve_query_data_x_notes_exact_result_bytes_for_all_query_types",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_UMA_MB", "64")
            .env("UCL_COHERENT_MB", "64")
            .output()
            .unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }
    let Some(u) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no UMA") };
    u.set_shadowed();
    let committed_win = (0..16).find(|&k| u.is_committed_window(k)).expect("committed UMA window");
    let buf_ptr = u.alloc_in(committed_win, 4096, 256).expect("committed UMA buffer");
    let buf_va = buf_ptr as usize;
    assert!(u.is_committed(buf_va), "buffer must live in committed UMA window");

    let dest = 0x7777_0001usize;
    real::set_test_console_buffer(dest, Some((buf_va, 4096)));

    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
    }
    unsafe extern "system" fn fake_resolve(_: *mut c_void, _: usize, _: D3D12_QUERY_TYPE, _: u32, _: u32, _: usize, _: u64) {}
    let mut orig_list_vt = [0usize; 70];
    orig_list_vt[PC_RESOLVE_QUERY_DATA] = fake_resolve as usize;
    let ext_list_vt = [orig_list_vt.as_ptr() as usize, 0usize];
    let mut fake_list = FakeCom { vt: unsafe { ext_list_vt.as_ptr().add(1) } };
    let list_ptr = &mut fake_list as *mut FakeCom as *mut c_void;
    let list_id = list_ptr as usize;

    let cases = [
        ("OCCLUSION", D3D12_QUERY_TYPE_OCCLUSION, 2u32, 16usize),
        ("BINARY_OCCLUSION", D3D12_QUERY_TYPE_BINARY_OCCLUSION, 3, 24),
        ("TIMESTAMP", D3D12_QUERY_TYPE_TIMESTAMP, 4, 32),
        ("PIPELINE_STATISTICS", D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 2, 176),
        ("SO_STATISTICS_STREAM0", D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0, 2, 32),
        ("SO_STATISTICS_STREAM1", D3D12_QUERY_TYPE_SO_STATISTICS_STREAM1, 1, 16),
        ("SO_STATISTICS_STREAM2", D3D12_QUERY_TYPE_SO_STATISTICS_STREAM2, 3, 48),
        ("SO_STATISTICS_STREAM3", D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3, 2, 32),
        ("VIDEO_DECODE_STATISTICS", D3D12_QUERY_TYPE_VIDEO_DECODE_STATISTICS, 2, 64),
        ("PIPELINE_STATISTICS1", D3D12_QUERY_TYPE_PIPELINE_STATISTICS1, 2, 224),
    ];

    for (label, ty, count, expected_bytes) in cases {
        LISTS.remove(list_id);
        unsafe { resolve_query_data_x(list_ptr, 0x1000, ty, 0, count, dest, 64) };
        let writes = LISTS.with_if_present(list_id, |l| l.sparse_writes.clone()).unwrap_or_default();
        assert_eq!(writes, vec![(buf_va + 64, expected_bytes)], "{label}: recorded write span");
    }
    real::set_test_console_buffer(dest, None);
    u.free(buf_va);
}

/// `name_imm_write` (called directly by `write()` to obtain its route) names every covered
/// GPU-view tile in `sparse::IMM_TILES` across 1 word, > 2 words, tile borders,
/// `UCL_IMM_BY_CPU=0`, and non-read-back views while leaving non-views and naming-off calls
/// untouched.
#[test]
fn name_imm_write_names_view_tiles_across_borders_words_and_switches() {
    use crate::hle::d3d12x::sparse;
    const TILE: usize = 64 * 1024;
    let base = 0x6240_0000_0000usize;
    sparse::forget_imm_tiles(base, 12 * TILE);

    // 1 word, UCL_IMM_BY_CPU=1, read-back view -> CpuStore + named.
    let t0 = base;
    assert_eq!(name_imm_write((t0 + 0x10) as u64, 1, true, true, true, true), ImmWriteRoute::CpuStore);
    assert!(sparse::is_imm_tile(t0));

    // > 2 words (3 & 8 words) -> GpuReadback + STILL named.
    let t1 = base + TILE;
    assert_eq!(name_imm_write((t1 + 0x20) as u64, 3, true, true, true, true), ImmWriteRoute::GpuReadback);
    assert!(sparse::is_imm_tile(t1));
    let t2 = base + 2 * TILE;
    assert_eq!(name_imm_write((t2 + 0x40) as u64, 8, true, true, true, true), ImmWriteRoute::GpuReadback);
    assert!(sparse::is_imm_tile(t2));

    // Tile border crossing (2 words starting 4 bytes before tile boundary) -> names BOTH tiles.
    let t3 = base + 3 * TILE;
    let t4 = base + 4 * TILE;
    assert_eq!(name_imm_write((t4 - 4) as u64, 2, true, true, true, true), ImmWriteRoute::CpuStore);
    assert!(sparse::is_imm_tile(t3) && sparse::is_imm_tile(t4));

    // UCL_IMM_BY_CPU=0 -> GpuReadback + STILL named.
    let t5 = base + 5 * TILE;
    assert_eq!(name_imm_write((t5 + 0x8) as u64, 2, true, true, false, true), ImmWriteRoute::GpuReadback);
    assert!(sparse::is_imm_tile(t5));

    // Non-read-back GPU view -> GpuReadback + STILL named.
    let t6 = base + 6 * TILE;
    assert_eq!(name_imm_write((t6 + 0x8) as u64, 2, true, true, true, false), ImmWriteRoute::GpuReadback);
    assert!(sparse::is_imm_tile(t6));

    // Outside GPU views -> NEVER named.
    let t7 = base + 7 * TILE;
    assert_eq!(name_imm_write((t7 + 0x10) as u64, 2, true, false, true, true), ImmWriteRoute::CpuStore);
    assert_eq!(name_imm_write((t7 + 0x20) as u64, 4, true, false, false, true), ImmWriteRoute::GpuReadback);
    assert!(!sparse::is_imm_tile(t7));

    // IMM_NAMING off -> NEVER named.
    let t8 = base + 8 * TILE;
    assert_eq!(name_imm_write((t8 + 0x10) as u64, 2, false, true, true, true), ImmWriteRoute::CpuStore);
    assert_eq!(name_imm_write((t8 + 0x20) as u64, 4, false, true, false, true), ImmWriteRoute::GpuReadback);
    assert!(!sparse::is_imm_tile(t8));

    // Zero-length -> NEVER named.
    let t9 = base + 9 * TILE;
    assert_eq!(name_imm_write((t9 + 0x10) as u64, 0, true, true, true, true), ImmWriteRoute::CpuStore);
    assert!(!sparse::is_imm_tile(t9));

    sparse::forget_imm_tiles(base, 12 * TILE);
}

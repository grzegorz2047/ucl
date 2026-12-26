use super::*;

#[test]
fn an_indirect_draw_runs_the_commands_its_buffer_holds() {
    assert_eq!(commands_in(120, 12, 4), 4, "all the title asked for");
    assert_eq!(commands_in(120, 12, 100), 10, "a maximum past the buffer's end");
    assert_eq!(commands_in(130, 12, u32::MAX), 10, "no part of a command");
    assert_eq!(commands_in(8, 12, 1), 0);
}

#[test]
fn each_reason_to_skip_an_indirect_draw_gets_its_own_lines() {
    let log = |e: &str| indirect_skip_to_log(e);
    assert_eq!((1..=9).map(|k| log(&format!("a test's reason (buffer {k})"))).collect::<Vec<_>>(), [Some(1), Some(2), Some(3), Some(4), None, None, None, Some(8), None]);
    assert_eq!(log("another test's reason (buffer 1)"), Some(1), "not used up by the first");
    let reason = |cap: u64, total: u64| two_pass_full(cap << 20, total << 20).split(" (").next().unwrap().to_owned();
    assert_eq!(reason(300, 300), reason(301, 301), "a cap that moves is no new reason");
    assert_eq!(reason(284, 300), reason(300, 300), "a reduced record cap shares the same skip reason prefix");
}

#[test]
fn a_slice_size_is_a_positive_number_of_groups() {
    assert_eq!(slice_from(None), None);
    assert_eq!(slice_from(Some("0")), None);
    assert_eq!(slice_from(Some("x")), None);
    assert_eq!(slice_from(Some(" 16 ")), Some(16));
}

#[test]
fn the_mesh_pass_is_left_out_only_when_told() {
    assert!(!no_mesh_from(None));
    assert!(!no_mesh_from(Some("0")));
    assert!(!no_mesh_from(Some("yes")));
    assert!(no_mesh_from(Some(" 1 ")));
}

/// Counts D3D12 takes are dispatched as they are; more than 65 535 in X with 1 in Y are
/// folded into Y with the console's count kept (a retail game's 72 512 × 1 × 1); others past
/// the limit are clamped.
#[test]
fn dispatches_past_the_d3d12_limit_are_folded_or_clamped() {
    assert_eq!(fold(64, 2, 1), (0, [64, 2, 1]));
    assert_eq!(fold(65_535, 1, 1), (0, [65_535, 1, 1]));
    assert_eq!(fold(72_512, 1, 1), (72_512, [65_535, 2, 1]));
    assert_eq!(fold(131_071, 1, 3), (131_071, [65_535, 3, 3]));
    assert_eq!(fold(70_000, 2, 1), (0, [65_535, 2, 1]), "two dimensions in use: clamped");
    // every console group is in the folded grid exactly once, and no more than 65 535 more
    for n in [65_536u32, 72_512, 75_072, 200_000] {
        let (limit, [x, y, _]) = fold(n, 1, 1);
        assert_eq!(limit, n);
        assert!(x * y >= n && x * y - n < x, "{n}: {x}x{y}");
    }
}

/// A dispatch that needs folding or clamping runs at most the groups a dispatch may have: the
/// bits of 1.0f where a count should be are 16 257 rows of 65 535 groups once folded, and
/// nothing of that runs. Counts D3D12 takes are never looked at.
#[test]
fn a_dispatch_past_the_limit_with_more_groups_than_any_title_asks_for_is_left_out() {
    let most = 1 << 22;
    assert_eq!(fold_counts_within(most, 1, 1, most), (most, [65_535, 65, 1]), "the most that is folded");
    assert_eq!(fold_counts_within(most + 65_536, 1, 1, most), (0, [0, 0, 0]));
    assert_eq!(fold_counts_within(0x3F80_0000, 1, 1, most), (0, [0, 0, 0]), "1.0f in X");
    assert_eq!(fold_counts_within(70_000, 70_000, 16, most), (0, [0, 0, 0]), "clamped it is 65 535 x 65 535 x 16");
    assert_eq!(fold_counts_within(u32::MAX, 1, 1, most), (0, [65_535, 1, 1]), "not foldable: one row, as before");
    assert_eq!(fold_counts_within(70_000, 2, 1, most), (0, [65_535, 2, 1]));
    assert_eq!(fold_counts_within(4_096, 4_096, 1, most), (0, [4_096, 4_096, 1]), "within D3D12's limits: as it is, whatever the product");
    assert_eq!(fold_counts_within(60_000, 60_000, 2, most), (0, [60_000, 60_000, 2]));
    assert!(left_out([0x3F80_0000, 1, 1], [0, 0, 0]) && !left_out([0, 5, 1], [0, 0, 0]) && !left_out([70_000, 2, 1], [65_535, 2, 1]));
}

/// A pipeline with the rect list GS draws its rect lists whole: draw_rects leaves them alone.
#[test]
fn rect_lists_with_the_rect_list_gs_are_not_expanded_on_the_cpu() {
    let (with_gs, without) = (0x7E57_4000usize, 0x7E57_5000usize);
    real::register_rect_list_gs_for_test(with_gs);
    assert!(!cpu_rect_expansion(with_gs));
    assert!(cpu_rect_expansion(without) && cpu_rect_expansion(0));
    real::forget_pso_for_test(with_gs);
    assert!(cpu_rect_expansion(with_gs));
}

/// An ExecuteIndirect whose bound pipeline is still being built is skipped (its stand-in
/// with UCL's ABI root signature on the list is the debug layer's 953 and a hung GPU);
/// a built or failed one goes to the PC call. The gate `execute_indirect` uses.
#[test]
fn execute_indirect_with_a_pipeline_still_building_is_skipped() {
    let (building, built, failed) = (0x7E57_6001usize, 0x7E57_6002usize, 0x7E57_6003usize);
    // lazy submits: no worker starts them, so the states stay under the test's control
    pso_async::submit_lazy(building, false, Box::new(|| 0x1234), 0);
    pso_async::submit_lazy(built, false, Box::new(|| 0x1235), 0);
    pso_async::submit_lazy(failed, false, Box::new(|| 0), 0);
    assert!(pso_async::is_pending(building));
    assert_eq!(pso_async::resolve_wait(built), 0x1235);
    assert_eq!(pso_async::resolve_wait(failed), failed);
    assert!(!pso_async::is_pending(built) && !pso_async::is_pending(failed));
    // never resolved: still pending (the skip case), then forgotten
    assert!(pso_async::is_pending(building));
    pso_async::released(building);
    pso_async::released(built);
    pso_async::released(failed);
    assert!(!pso_async::is_pending(building));
}

#[test]
fn two_pass_raw_records_are_counted() {
    use crate::hle::d3d12x::va_checks::{self, Reason, Site};
    let before_compute = va_checks::count_for_test(Site::TwoPassCompute, Reason::RawRecords);
    let before_gfx = va_checks::count_for_test(Site::TwoPassGraphics, Reason::RawRecords);
    let plain = IndirectSignatureInfo::new(false, false, None);
    note_two_pass_raw(plain, false, 0, 0, 0);
    assert_eq!(va_checks::count_for_test(Site::TwoPassCompute, Reason::RawRecords), before_compute);
    let with_vb = IndirectSignatureInfo::new(false, false, None).with_arg_types(1 << 3);
    note_two_pass_raw(with_vb, false, 0, 0, 0x40);
    assert_eq!(va_checks::count_for_test(Site::TwoPassCompute, Reason::RawRecords), before_compute + 1);
    let with_rays = IndirectSignatureInfo::new(false, false, None).with_arg_types(1 << 9);
    // (what `view_parts` lets through: only records known to hold no address)
    let draw = IndirectSignatureInfo::new(false, false, None).with_arg_types(1 << 0);
    assert!(draw.free_of_addresses() && !draw.with_raw_records(true).free_of_addresses());
    assert!(!with_vb.free_of_addresses() && !with_rays.free_of_addresses());
    assert!(!IndirectSignatureInfo::default().free_of_addresses(), "never noted");
    // a type nobody knows (`device_x::arg_types_mask`: bit 15), alone and next to a draw
    for mask in [1 << 15, 1 << 15 | 1, 1 << 9, 1 << 11, 1 << 12] {
        let odd = IndirectSignatureInfo::new(false, false, None).with_arg_types(mask);
        assert!(!odd.free_of_addresses() && !odd.allowed(true, false), "{mask:#x}");
        assert!(odd.allowed(false, false) && odd.allowed(true, true), "without parts, or UCL's own: as before");
    }
    assert!(draw.allowed(true, false) && !IndirectSignatureInfo::default().allowed(true, false));
    note_two_pass_raw(with_rays, true, 0, 0, 0x80);
    assert_eq!(va_checks::count_for_test(Site::TwoPassGraphics, Reason::RawRecords), before_gfx + 1);
}

/// A window's buffer is made and its parts are mapped before the arguments' address is taken.
#[test]
fn indirect_arguments_in_a_view_are_in_one_open_buffer() {
    const END: usize = 0x10_0000;
    let made = std::cell::Cell::new(false);
    let open = |ok: bool| { let made = &made; move |p: usize, n: usize| { made.set(true); ok && p + n <= END } };
    let va = |p: usize| made.get().then_some(p as u64);
    assert_eq!(argument_va(END - 12, true, open(true), va), Some(END as u64 - 12), "first use");
    made.set(false);
    assert_eq!(argument_va(0x8_0000 - 4, true, open(false), va), None, "the next part cannot be mapped");
    assert_eq!(argument_va(END - 4, true, open(true), va), None, "across the end of the window");
    made.set(true);
    assert_eq!(argument_va(END - 4, false, |_, _| panic!("no view"), va), Some(END as u64 - 4), "elsewhere: as before");
}

/// A dispatch writes an ExecuteIndirect's group count through another buffer over the same
/// memory (as translated shaders write through the memory windows), a UAV barrier (what a
/// console barrier becomes), then the ExecuteIndirect: it runs the count just written, not
/// the one the memory held before the list (`fresh_indirect_arguments`; without it an RTX
/// 5090 ran the old count in nearly every try).
#[test]
fn execute_indirect_reads_the_arguments_written_before_it() {
    use crate::gpu::{fence, recomp::runner::skip_test};
    use std::mem::{transmute_copy, ManuallyDrop};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIAdapter1, IDXGIFactory6, DXGI_CREATE_FACTORY_FLAGS};

    const TRIES: u32 = 40;
    // mode 0: write (x, 1, 1) at a[0..12]; mode 1: count the groups
    let src = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)"
cbuffer C : register(b0) { uint mode; uint x; };
RWByteAddressBuffer a : register(u0);
RWByteAddressBuffer c : register(u1);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint t : SV_GroupIndex) {
    if (t != 0u) return;
    if (mode == 0u) a.Store3(0, uint3(x, 1u, 1u)); else c.InterlockedAdd(0, 1u);
}
"#;
    if crate::gpu::recomp::dxc::location().is_err() {
        skip_test("no DXC");
        return;
    }
    unsafe {
        let setup = || -> Result<(ID3D12Device, String), String> {
            let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("DXGI factory unavailable: {e}"))?;
            let sel = crate::gpu::adapter::Selector::from_env_or("auto");
            let (adapter, name): (IDXGIAdapter1, String) = if sel == crate::gpu::adapter::Selector::Warp {
                (factory.EnumWarpAdapter().map_err(|e| format!("WARP unavailable: {e}"))?, "WARP (software renderer)".into())
            } else {
                let (adapter, desc) = crate::gpu::adapter::candidates(&factory, &sel).into_iter().next()
                    .ok_or_else(|| crate::gpu::adapter::no_match(&factory, &sel))?;
                (adapter, crate::gpu::adapter::name(&desc))
            };
            let dev = crate::gpu::agility::create_device(&adapter, D3D_FEATURE_LEVEL_11_0).map_err(|e| format!("{name}: D3D12 device unavailable ({e})"))?;
            let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            dev.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &mut sm as *mut _ as _, std::mem::size_of_val(&sm) as u32)
                .map_err(|e| format!("{name}: cannot query SM 6.6 ({e})"))?;
            if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                return Err(crate::gpu::agility::format_no_sm66_message(&name, crate::gpu::agility::state()));
            }
            Ok((dev, name))
        };
        let (dev, name) = match setup() {
            Ok(selected) => selected,
            Err(reason) => { skip_test(&reason); return; }
        };
        println!("ExecuteIndirect adapter: {name}");
        let dxil = crate::gpu::recomp::dxc::compile(src, "main", "cs_6_6", &[]).unwrap();
        let rs: ID3D12RootSignature = dev.CreateRootSignature(0, &dxil).unwrap();
        let cs = D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr() as _, BytecodeLength: dxil.len() };
        let pso: ID3D12PipelineState = dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: cs, ..Default::default() }).unwrap();
        let arg = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
        let mut sig: Option<ID3D12CommandSignature> = None;
        dev.CreateCommandSignature(&D3D12_COMMAND_SIGNATURE_DESC { ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &arg, NodeMask: 0 }, None, &mut sig).unwrap();
        let sig = sig.unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let desc = |width| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        // the arguments and the buffer the dispatch writes them through: one memory
        let mut heap: Option<ID3D12Heap> = None;
        let heap_desc = D3D12_HEAP_DESC { SizeInBytes: 1 << 16, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
        dev.CreateHeap(&heap_desc, &mut heap).unwrap();
        let heap = heap.unwrap();
        let placed = || {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreatePlacedResource(&heap, 0, &desc(1 << 16), D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            r.unwrap()
        };
        let (args, written) = (placed(), placed());
        // the group count, read on the CPU
        let cpu_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
        let mut groups: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(&cpu_heap, D3D12_HEAP_FLAG_NONE, &desc(256), D3D12_RESOURCE_STATE_COMMON, None, &mut groups).unwrap();
        let groups = groups.unwrap();
        let mut count = std::ptr::null_mut();
        groups.Map(0, None, Some(&mut count)).unwrap();
        let count = count as *mut u32;
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }) },
        };
        let run = |list: &ID3D12GraphicsCommandList, close: &dyn Fn()| {
            close();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let v = done.GetCompletedValue() + 1;
            queue.Signal(&done, v).unwrap();
            fence::wait(&done, v, &dev, None, 10_000).unwrap();
        };
        let (mut old, mut wrong) = (0u32, Vec::new());
        for k in 0..TRIES {
            // each try writes a count the memory does not hold yet
            let new = if k % 2 == 0 { 4096 } else { 0 };
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
            let record = |x: u32| -> ID3D12GraphicsCommandList {
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, &pso).unwrap();
                list.SetComputeRootSignature(&rs);
                list.SetComputeRootUnorderedAccessView(1, written.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, groups.GetGPUVirtualAddress());
                list.SetComputeRoot32BitConstants(0, 2, [0u32, x].as_ptr() as _, 0);
                list.Dispatch(1, 1, 1);
                list
            };
            let before = record(old);
            run(&before, &|| before.Close().unwrap());
            alloc.Reset().unwrap();
            *count = 0;
            let list = record(new);
            list.ResourceBarrier(&[uav_barrier.clone()]);
            list.SetComputeRoot32BitConstants(0, 2, [1u32, 0].as_ptr() as _, 0);
            // from here as UCL records a title's ExecuteIndirect: on the adopted list
            let raw = list.as_raw();
            real::adopt(raw, real::Kind::CommandList);
            list_x::on_create(raw, alloc.as_raw() as usize, 0, ty);
            type Ei = unsafe extern "system" fn(*mut c_void, usize, u32, usize, u64, usize, u64);
            type Close = unsafe extern "system" fn(*mut c_void) -> windows::core::HRESULT;
            let ei: Ei = std::mem::transmute(real::orig_fn(raw, 59));
            fresh_indirect_arguments(raw, || ei(raw, sig.as_raw() as usize, 1, args.as_raw() as usize, 0, 0, 0));
            let close: Close = std::mem::transmute(real::orig_fn(raw, 9));
            run(&list, &|| close(raw).unwrap());
            let ran = std::ptr::read_volatile(count);
            if ran != new {
                wrong.push((k, ran));
            }
            old = new;
        }
        groups.Unmap(0, None);
        assert!(wrong.is_empty(), "{} of {TRIES} ExecuteIndirects ran another group count than the one written before them (try, groups): {wrong:?}", wrong.len());
    }
}

#[test]
fn resolve_indirect_pipeline_fails_closed_on_zero_pso_without_resolution() {
    assert_eq!(resolve_indirect_pipeline(0x7E57_7001, 0, None), None);
    assert_eq!(resolve_indirect_pipeline(0x7E57_7001, 0x1234_5678, None), Some((0x1234_5678, false)));
    assert!(!pso_async::has_real(0), "zero pipeline handle must never count as real");
}

#[test]
fn overlapping_root_sparse_reads_extend_uncovered_tail() {
    let base = 0x7E58_0000usize;
    let mut reads = Vec::new();
    // Unknown-VA 256 KiB fallback at `base`.
    record_root_sparse_read_with(&mut reads, base as u64, |_| None);
    assert_eq!(reads, vec![(base, 256 << 10)]);
    // Rebind at `base + 252 KiB` (unknown VA): start page is inside `[base, base + 256 KiB)`
    // but the +252 KiB tail `[base + 256 KiB, base + 508 KiB)` must NOT be omitted.
    record_root_sparse_read_with(&mut reads, (base + (252 << 10)) as u64, |_| None);
    assert_eq!(reads, vec![(base, 508 << 10)]);
    // Known 1 MiB console buffer starting at `base` extends further to 1 MiB.
    record_root_sparse_read_with(&mut reads, base as u64, |_| Some(1 << 20));
    assert_eq!(reads, vec![(base, 1 << 20)]);
    // Subrange fully inside `[base, base + 1 MiB)` is covered and leaves `reads` unchanged.
    record_root_sparse_read_with(&mut reads, (base + (252 << 10)) as u64, |_| Some(772 << 10));
    assert_eq!(reads, vec![(base, 1 << 20)]);
    // Partial overlap with a smaller prior span `[base + 2 MiB, base + 2 MiB + 4 KiB)` extends to full length.
    let other = base + (2 << 20);
    record_root_sparse_read_with(&mut reads, other as u64, |_| Some(4 << 10));
    assert_eq!(reads, vec![(base, 1 << 20), (other, 4 << 10)]);
    record_root_sparse_read_with(&mut reads, other as u64, |_| Some(64 << 10));
    assert_eq!(reads, vec![(base, 1 << 20), (other, 64 << 10)]);
}

#[test]
fn vsharp_buffer_range_decodes_buffers_and_ignores_images_and_sentinels() {
    use crate::hle::d3d12x::console_heap::{MAX_TABLE_BUFFER_READ_BYTES, vsharp_buffer_range};
    use crate::gpu::desc;

    // CBV (stride 16, size rounded up to 16-byte rows)
    let cbv = desc::cbv_words(0x4_2000_1000, 4096);
    assert_eq!(vsharp_buffer_range(&cbv), Some((0x4_2000_1000, 4096)));

    // Raw buffer (stride 0, num_records in bytes)
    let raw = desc::buffer_words(0x4_2400_0000, 0, 65536, 22);
    assert_eq!(vsharp_buffer_range(&raw), Some((0x4_2400_0000, 65536)));

    // Structured buffer (stride 64, 512 elements)
    let structured = desc::buffer_words(0x4_2500_0000, 64, 512, 0);
    assert_eq!(vsharp_buffer_range(&structured), Some((0x4_2500_0000, 32768)));

    // Image T# (type >= 8) must be ignored
    let img = desc::ucl_image_for_view(42, 56, desc::ImageType::D2, 256, 256, 1, 1);
    assert_eq!(vsharp_buffer_range(&[img[0], img[1], img[2], img[3]]), None);

    // Null / empty / low address / BVH / oversized must be ignored
    assert_eq!(vsharp_buffer_range(&[0; 4]), None);
    assert_eq!(vsharp_buffer_range(&desc::cbv_words(0, 256)), None);
    assert_eq!(vsharp_buffer_range(&desc::cbv_words(0x4_2000_1000, 0)), None);
    assert_eq!(vsharp_buffer_range(&desc::bvh_words(0x4_2000_0000, false)), None);
    let oversized = desc::buffer_words(
        0x4_2000_0000,
        0,
        (MAX_TABLE_BUFFER_READ_BYTES + 4096) as u32,
        22,
    );
    assert_eq!(vsharp_buffer_range(&oversized), None);
}

#[test]
fn table_scan_slots_deduplicates_and_skips_sampler_tables() {
    let mut s = State::default();
    s.layout_table_slots_gfx = Some(Arc::new(vec![4, 0, 8]));
    let h0 = 0x4_0002_0020u64;
    let h1 = 0x4_0002_0040u64;

    if crate::hle::d3d12x::title_textures::hot_looks_enabled() {
        // First bind of view table 0 scans 4 slots; immediate rebind deduplicates to 0.
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h0), 4);
        finish_table_scan(&mut s, h0, 4, &[(h0 as usize, 128)], true);
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h0), 0);
        // Different handle scans again.
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h1), 4);
        // Sampler table (slot count 0) is always skipped.
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 1, h0), 0);
        // Unknown root parameter index falls back to 1 slot.
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 9, h1), 1);
        // Null handle is always skipped.
        assert_eq!(table_scan_slots_for_bind(&mut s, true, 2, 0), 0);
    }
}

#[test]
fn table_scan_slots_retry_missing_partial_and_changed_layout() {
    if !crate::hle::d3d12x::title_textures::hot_looks_enabled() {
        return;
    }
    let mut s = State::default();
    s.layout_table_slots_gfx = Some(Arc::new(vec![4, 0, 8]));
    s.layout_table_slots = Some(Arc::new(vec![4]));
    let h = 0x4_0002_0020u64;
    let first = [(h as usize, 128), (0x4_0400_0000, 64)];
    // The heap lookup missed. No finish callback.
    assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h), 4);
    assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h), 4);
    finish_table_scan(&mut s, h, 4, &first, false);
    assert!(crate::hle::d3d12x::title_textures::sparse_reads_cover_range(&s.sparse_reads, first[1].0, 64));
    // Failed after a valid prefix. The following compute bind may see the full table.
    assert_eq!(table_scan_slots_for_bind(&mut s, false, 0, h), 4);
    let last = (0x4_0800_0000, 4096);
    finish_table_scan(&mut s, h, 4, &[first[0], first[1], last], true);
    assert!(crate::hle::d3d12x::title_textures::sparse_reads_cover_range(&s.sparse_reads, last.0, last.1));
    assert_eq!(table_scan_slots_for_bind(&mut s, true, 0, h), 0);
    assert_eq!(table_scan_slots_for_bind(&mut s, true, 2, h), 8);
    finish_table_scan(&mut s, h, 8, &[], true);
    assert_eq!(table_scan_slots_for_bind(&mut s, true, 2, h), 8);
    println!("TABLE21_RETRY_OK");
}

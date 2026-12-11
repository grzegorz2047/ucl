use super::*;

#[test]
fn queue_picking_prefers_last_queue_and_respects_release() {
    let dev = 0x8000_0001usize;
    let q1 = 0x8000_0010usize;
    let q2 = 0x8000_0020usize;
    let q_copy = 0x8000_0030usize;
    on_queue_create(q1, dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    on_queue_create(q2, dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
    on_queue_create(q_copy, dev, D3D12_COMMAND_LIST_TYPE_COPY);

    // Most recently created matching queue wins when no last_queue
    assert_eq!(pick_queue(None, dev, D3D12_COMMAND_LIST_TYPE_DIRECT), Some(q2));
    assert_eq!(pick_queue(None, dev, D3D12_COMMAND_LIST_TYPE_COPY), Some(q_copy));
    // Explicit last_queue wins when still live
    assert_eq!(pick_queue(Some(q1), dev, D3D12_COMMAND_LIST_TYPE_DIRECT), Some(q1));
    // Releasing q1 falls back to q2
    on_queue_release(q1);
    assert_eq!(pick_queue(Some(q1), dev, D3D12_COMMAND_LIST_TYPE_DIRECT), Some(q2));
    on_queue_release(q2);
    on_queue_release(q_copy);
    assert_eq!(pick_queue(None, dev, D3D12_COMMAND_LIST_TYPE_DIRECT), None);
}

#[test]
fn sync_graph_forgets_every_reference_to_a_retired_queue() {
    let (gone, kept) = (0x9100usize, 0x9200usize);
    let mut graph = SyncGraph::default();
    graph.queue_seq.insert(gone, 3);
    graph.queue_seq.insert(kept, 4);
    let mut cell = SyncCell { recorded_last_queue: Some(gone), submitted_queue: Some(gone), ..Default::default() };
    cell.armed_waits.push(ArmedGpuWait::new(1, gone, 0, 1, Instant::now(), false));
    cell.armed_waits.push(ArmedGpuWait { waiting_queue: kept, ..cell.armed_waits[0] });
    cell.submitted_signals.push(SubmittedSignal { val: 1, queue: gone, seq: 1 });
    cell.submitted_signals.push(SubmittedSignal { val: 2, queue: kept, seq: 2 });
    graph.cells.insert(0x1000, cell);
    graph.title_fences.insert(
        0x2000,
        TitleFenceSync {
            waits: vec![(1, gone, 1), (2, kept, 2)],
            signals: vec![SubmittedSignal { val: 1, queue: gone, seq: 1 }, SubmittedSignal { val: 2, queue: kept, seq: 2 }],
        },
    );

    assert_eq!(graph.forget_queue(gone), 1);
    assert!(!graph.queue_seq.contains_key(&gone) && graph.queue_seq.contains_key(&kept));
    let cell = &graph.cells[&0x1000];
    assert_eq!((cell.recorded_last_queue, cell.submitted_queue), (None, None));
    assert_eq!(cell.armed_waits.iter().map(|wait| wait.waiting_queue).collect::<Vec<_>>(), [kept]);
    assert_eq!(cell.submitted_signals.iter().map(|signal| signal.queue).collect::<Vec<_>>(), [kept]);
    let title = &graph.title_fences[&0x2000];
    assert_eq!(title.waits.iter().map(|&(_, queue, _)| queue).collect::<Vec<_>>(), [kept]);
    assert_eq!(title.signals.iter().map(|signal| signal.queue).collect::<Vec<_>>(), [kept]);
}

#[test]
fn depth_bias_state_tracks_fallback_and_clear() {
    let l = 0x9000_0001usize as *mut c_void;
    let key = l as usize;
    unsafe {
        on_create(l, 0x100, 0xAAA, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_set_pipeline_state(l, 0xBBB);
    }
    {
        let mut g = LISTS.lock().unwrap();
        let s = g.as_mut().unwrap().get_mut(&key).unwrap();
        assert_eq!(s.bound_pso, 0xBBB);
        assert!(!s.pso_dirty);
        s.depth_bias = Some(DepthBias::new(-10.0, 0.0, 1.0));
        s.pso_dirty = true;
    }
    // Switching to a non-dynamic PSO while depth bias is active keeps pso_dirty for fallback
    unsafe { on_set_pipeline_state(l, 0xCCC) };
    {
        let g = LISTS.lock().unwrap();
        let s = g.as_ref().unwrap().get(&key).unwrap();
        assert_eq!(s.bound_pso, 0xCCC);
        assert!(s.pso_dirty);
    }
    // ClearState resets depth bias, native_bias, and dirty flag
    unsafe { on_clear_state(l, 0xDDD) };
    {
        let g = LISTS.lock().unwrap();
        let s = g.as_ref().unwrap().get(&key).unwrap();
        assert_eq!(s.bound_pso, 0xDDD);
        assert!(s.depth_bias.is_none());
        assert_eq!(s.native_bias, DepthBias::ZERO);
        assert!(!s.pso_dirty);
    }
    on_release(key);
}

#[test]
fn depth_bias_native_list9_and_bundle_fallback() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
            D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
        }
        let dev = dev.expect("D3D12 device");
        let supported = device_x::probe_dynamic_depth_bias(&dev);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let has_list9 = list.cast::<ID3D12GraphicsCommandList9>().is_ok();
        let raw = list.as_raw();
        let key = raw as usize;

        let pso_dyn_zero = 0x9100_0001usize;
        let pso_dyn_static = 0x9100_0002usize;
        let pso_static_only = 0x9100_0003usize;
        let static_bias = DepthBias::new(-500.0, 0.0, 0.0);
        device_x::register_test_base(pso_dyn_zero, true, DepthBias::ZERO);
        device_x::register_test_base(pso_dyn_static, true, static_bias);
        device_x::register_test_base(pso_static_only, false, DepthBias::ZERO);

        let cache_before = device_x::depth_bias_cache_len();
        on_create(raw, alloc.as_raw() as usize, pso_dyn_zero, D3D12_COMMAND_LIST_TYPE_DIRECT);

        if supported && has_list9 {
            // Fractional f32 depth bias takes the native ID3D12GraphicsCommandList9 path
            // without rounding to i32 or dirtying the patched-PSO fallback cache.
            set_depth_bias_x(raw, -125.75, 0.05, 1.25);
            {
                let g = LISTS.lock().unwrap();
                let s = g.as_ref().unwrap().get(&key).unwrap();
                assert_eq!(s.depth_bias, Some(DepthBias::new(-125.75, 0.05, 1.25)));
                assert_eq!(s.native_bias, DepthBias::new(-125.75, 0.05, 1.25));
                assert_eq!(s.native_bias.depth_bias(), -125.75);
                assert!(!s.pso_dirty);
            }
            assert_eq!(device_x::depth_bias_cache_len(), cache_before);

            // Resetting depth bias to 0 updates native_bias to ZERO without touching fallback cache.
            set_depth_bias_x(raw, 0.0, 0.0, 0.0);
            {
                let g = LISTS.lock().unwrap();
                let s = g.as_ref().unwrap().get(&key).unwrap();
                assert!(s.depth_bias.is_none());
                assert_eq!(s.native_bias, DepthBias::ZERO);
                assert!(!s.pso_dirty);
            }

            // Binding a dynamic PSO with non-zero static bias syncs native_bias to its static bias.
            on_set_pipeline_state(raw, pso_dyn_static);
            {
                let g = LISTS.lock().unwrap();
                let s = g.as_ref().unwrap().get(&key).unwrap();
                assert_eq!(s.native_bias, static_bias);
                assert!(!s.pso_dirty);
            }

            // Switching back to a zero-static-bias dynamic PSO restores native_bias to ZERO.
            on_set_pipeline_state(raw, pso_dyn_zero);
            {
                let g = LISTS.lock().unwrap();
                let s = g.as_ref().unwrap().get(&key).unwrap();
                assert_eq!(s.native_bias, DepthBias::ZERO);
                assert!(!s.pso_dirty);
            }
        }

        // Non-dynamic PSO must fall back to the patched-PSO cache (pso_dirty = true).
        on_set_pipeline_state(raw, pso_static_only);
        set_depth_bias_x(raw, -50.0, 0.0, 0.0);
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&key).unwrap();
            assert_eq!(s.depth_bias, Some(DepthBias::new(-50.0, 0.0, 0.0)));
            assert!(s.pso_dirty);
        }
        on_release(key);

        // Bundle lists cannot call ID3D12GraphicsCommandList9::RSSetDepthBias and must fall back.
        let b_raw = 0x9100_00F0usize as *mut c_void;
        on_create(b_raw, 0x100, pso_dyn_zero, D3D12_COMMAND_LIST_TYPE_BUNDLE);
        set_depth_bias_x(b_raw, -75.0, 0.0, 0.0);
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&(b_raw as usize)).unwrap();
            assert!(s.pso_dirty);
            assert_eq!(s.native_bias, DepthBias::ZERO);
        }
        on_release(b_raw as usize);

        device_x::forget_base(pso_dyn_zero);
        device_x::forget_base(pso_dyn_static);
        device_x::forget_base(pso_static_only);
    }
}

#[test]
fn depth_bias_native_path_exact_f32_and_list9_fallback() {
    use std::cell::RefCell;
    use std::rc::Rc;

    // Verify PC vtable slot of ID3D12GraphicsCommandList9::RSSetDepthBias is in layout table.
    let cl9 = super::super::super::layout::find("ID3D12GraphicsCommandList9").expect("ID3D12GraphicsCommandList9 in layout");
    assert_eq!(super::super::super::layout::slot(cl9, "RSSetDepthBias"), Some(82));

    let calls: Rc<RefCell<Vec<(usize, f32, f32, f32)>>> = Rc::new(RefCell::new(Vec::new()));
    let allow = Rc::new(std::cell::Cell::new(true));
    let calls_cb = calls.clone();
    let allow_cb = allow.clone();
    TEST_NATIVE_BIAS.with(|h| {
        *h.borrow_mut() = Some(Box::new(move |list, bias| {
            if !allow_cb.get() {
                return false;
            }
            calls_cb.borrow_mut().push((list, bias.depth_bias(), bias.depth_bias_clamp(), bias.slope_scaled_depth_bias()));
            true
        }));
    });

    let l = 0x9200_0001usize as *mut c_void;
    let key = l as usize;
    let pso_dyn_zero = 0x9200_0010usize;
    let pso_dyn_static = 0x9200_0011usize;
    let pso_static_only = 0x9200_0012usize;
    device_x::register_test_base(pso_dyn_zero, true, DepthBias::ZERO);
    device_x::register_test_base(pso_dyn_static, true, DepthBias::new(-500.0, 0.25, 2.0));
    device_x::register_test_base(pso_static_only, false, DepthBias::ZERO);

    let cache_before = device_x::depth_bias_cache_len();
    unsafe {
        // 1. Initial PSO with baked static bias seeds native RSSetDepthBias on CreateCommandList.
        on_create(l, 0x100, pso_dyn_static, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(*calls.borrow(), vec![(key, -500.0, 0.25, 2.0)]);

        // 2. Switching to zero-static-bias dynamic PSO resets native RSSetDepthBias to (0, 0, 0).
        on_set_pipeline_state(l, pso_dyn_zero);
        assert_eq!(calls.borrow().last(), Some(&(key, 0.0, 0.0, 0.0)));

        // 3. Fractional f32 override is forwarded verbatim (no i32 rounding, no fallback PSO cache).
        set_depth_bias_x(l, -1000.5, 0.05, 1.5);
        assert_eq!(calls.borrow().last(), Some(&(key, -1000.5, 0.05, 1.5)));
        assert_eq!(device_x::depth_bias_cache_len(), cache_before);
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&key).unwrap();
            assert!(!s.pso_dirty);
            assert_eq!(s.native_bias, DepthBias::new(-1000.5, 0.05, 1.5));
        }

        // 4. Switching between dynamic PSOs while override is active keeps the override without redundant calls.
        let n_before = calls.borrow().len();
        on_set_pipeline_state(l, pso_dyn_static);
        assert_eq!(calls.borrow().len(), n_before);

        // 5. Resetting to (0, 0, 0) sets native bias to (0, 0, 0); ClearState with static-bias PSO re-seeds it.
        set_depth_bias_x(l, 0.0, 0.0, 0.0);
        assert_eq!(calls.borrow().last(), Some(&(key, 0.0, 0.0, 0.0)));
        on_clear_state(l, pso_dyn_static);
        assert_eq!(calls.borrow().last(), Some(&(key, -500.0, 0.25, 2.0)));

        // 6. If ID3D12GraphicsCommandList9 is unavailable, set_depth_bias_x falls back cleanly to pso_dirty.
        on_set_pipeline_state(l, pso_dyn_zero);
        allow.set(false);
        set_depth_bias_x(l, -42.5, 0.0, 0.0);
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&key).unwrap();
            assert!(s.pso_dirty);
            assert_eq!(s.depth_bias, Some(DepthBias::new(-42.5, 0.0, 0.0)));
        }

        // 7. Non-dynamic PSO always uses the patched-PSO fallback and never invokes RSSetDepthBias.
        allow.set(true);
        let n_before = calls.borrow().len();
        on_set_pipeline_state(l, pso_static_only);
        set_depth_bias_x(l, -10.0, 0.0, 0.0);
        assert_eq!(calls.borrow().len(), n_before);
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&key).unwrap();
            assert!(s.pso_dirty);
        }
    }

    TEST_NATIVE_BIAS.with(|h| *h.borrow_mut() = None);
    on_release(key);
    device_x::forget_base(pso_dyn_zero);
    device_x::forget_base(pso_dyn_static);
    device_x::forget_base(pso_static_only);
}

#[test]
fn resolve_query_data_applies_buffer_delta_to_pc_resolve_and_occlusion_writeback() {
    use std::cell::RefCell;

    thread_local! {
        static RESOLVED: RefCell<Vec<(usize, u32, u32, usize, u64)>> = const { RefCell::new(Vec::new()) };
        static WRITES: RefCell<Vec<(u64, u32)>> = const { RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn fake_resolve(
        _this: *mut c_void,
        heap: usize,
        _ty: D3D12_QUERY_TYPE,
        first: u32,
        count: u32,
        dest: usize,
        offset: u64,
    ) {
        RESOLVED.with(|r| r.borrow_mut().push((heap, first, count, dest, offset)));
    }

    unsafe extern "system" fn fake_write_immediate(
        _this: *mut c_void,
        count: u32,
        params: *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER,
        _modes: *const D3D12_WRITEBUFFERIMMEDIATE_MODE,
    ) {
        let slice = std::slice::from_raw_parts(params, count as usize);
        WRITES.with(|w| {
            let mut w = w.borrow_mut();
            for p in slice {
                w.push((p.Dest, p.Value));
            }
        });
    }

    const BASE_GPU_VA: u64 = 0x1_0000_0000;
    unsafe extern "system" fn fake_gpu_va(_this: *mut c_void) -> u64 {
        BASE_GPU_VA
    }

    #[repr(C)]
    struct FakeCom {
        vt: *const usize,
    }

    let mut orig_list_vt = [0usize; 70];
    orig_list_vt[PC_RESOLVE_QUERY_DATA] = fake_resolve as usize;
    orig_list_vt[PC_WRITE_BUFFER_IMMEDIATE] = fake_write_immediate as usize;
    // Adopted objects store `orig` at `ext[-1]`.
    let ext_list_vt = [orig_list_vt.as_ptr() as usize, 0usize];
    let mut fake_list = FakeCom {
        // SAFETY: `ext_list_vt` has 2 elements; `.add(1)` points at `ext[0]` with `ext[-1] = orig`.
        vt: unsafe { ext_list_vt.as_ptr().add(1) },
    };

    let mut res_vt = [0usize; 16];
    res_vt[11] = fake_gpu_va as usize;
    let mut fake_res = FakeCom { vt: res_vt.as_ptr() };

    let heap = 0x5555_0001usize;
    let dest = &mut fake_res as *mut FakeCom as usize;
    let delta = 0x3400u64;
    let title_offset = 0x100u64;

    real::set_test_buffer_delta(dest, Some(delta));
    VISIBLE.lock().unwrap().get_or_insert_with(HashMap::new).insert((heap, 2), VISIBLE_SAMPLES);
    RESOLVED.with(|r| r.borrow_mut().clear());
    WRITES.with(|w| w.borrow_mut().clear());

    unsafe {
        resolve_query_data_x(
            &mut fake_list as *mut FakeCom as *mut c_void,
            heap,
            D3D12_QUERY_TYPE_OCCLUSION,
            1,
            3,
            dest,
            title_offset,
        );
    }

    real::set_test_buffer_delta(dest, None);
    if let Some(m) = VISIBLE.lock().unwrap().as_mut() {
        m.remove(&(heap, 2));
    }

    let expected_off = title_offset + delta;
    RESOLVED.with(|r| {
        assert_eq!(*r.borrow(), vec![(heap, 1, 3, dest, expected_off)]);
    });
    WRITES.with(|w| {
        let expected_va = BASE_GPU_VA + expected_off + 8; // query index 2 = slot (2 - 1) = +8 bytes
        assert_eq!(
            *w.borrow(),
            vec![
                (expected_va, VISIBLE_SAMPLES as u32),
                (expected_va + 4, (VISIBLE_SAMPLES >> 32) as u32),
            ]
        );
    });
}

/// SetDescriptorHeaps(0, NULL) unbinds every heap: the list must not still count the
/// shared heap as bound, or a translated draw after it reads the memory windows
/// (`ResourceDescriptorHeap[0..3]`) from no heap at all.
#[test]
fn unbinding_all_heaps_lets_the_shared_heap_be_bound_again() {
    #[repr(C)]
    struct FakeList {
        vt: *const usize,
        calls: Mutex<Vec<Vec<usize>>>,
    }
    unsafe extern "system" fn fake_set_heaps(this: *mut c_void, n: u32, heaps: *const usize) {
        let v = if heaps.is_null() { Vec::new() } else { std::slice::from_raw_parts(heaps, n as usize).to_vec() };
        (*(this as *const FakeList)).calls.lock().unwrap().push(v);
    }
    let mut orig_vt = [0usize; 64];
    orig_vt[28] = fake_set_heaps as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let fake = Box::new(FakeList { vt: unsafe { ext_vt.as_ptr().add(1) }, calls: Mutex::new(Vec::new()) });
    let list = &*fake as *const FakeList as *mut c_void;
    with_bindings(list, |b| b.heaps = vec![0x1234_0000]);
    unsafe {
        set_descriptor_heaps_x(list, 0, std::ptr::null());
        let mut bound = Vec::new();
        with_bindings(list, |b| bound = b.heaps.clone());
        assert!(bound.is_empty(), "no heap is bound after SetDescriptorHeaps(0, NULL)");
        assert_eq!(fake.calls.lock().unwrap().last(), Some(&Vec::new()));
        ensure_view_heap(list);
        with_bindings(list, |b| bound = b.heaps.clone());
        let mut expected = Vec::new();
        if crate::gpu::recomp::pso::heap_windows() {
            if let Some(g) = super::super::super::console_heap::global_heap() {
                expected.push(g.as_raw() as usize);
            }
        }
        if let Some(s) = super::super::super::console_heap::global_sampler_heap() {
            expected.push(s.as_raw() as usize);
        }
        assert_eq!(bound, expected, "the shared heaps are bound again");
        if !expected.is_empty() {
            assert_eq!(fake.calls.lock().unwrap().last(), Some(&expected));
        }
    }
    LISTS.lock().unwrap().as_mut().map(|m| m.remove(&(list as usize)));
}

/// A two-pass draw by a vertex shader sets a triangle list for itself only.
#[test]
fn a_draw_with_a_triangle_list_gives_the_titles_topology_back() {
    static SET: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    unsafe extern "system" fn fake_topology(_this: *mut c_void, t: u32) {
        SET.lock().unwrap().push(t);
    }
    let mut orig_vt = [0usize; 64];
    orig_vt[20] = fake_topology as usize;
    let mut ext_vt = vec![orig_vt.as_ptr() as usize];
    ext_vt.extend_from_slice(&orig_vt);
    // (the list: its vtable, with the original one's address in front)
    let list = Box::new(unsafe { ext_vt.as_ptr().add(1) });
    let list = &*list as *const *const usize as *mut c_void;
    let draws = |topology: Option<u32>| {
        if let Some(t) = topology {
            unsafe { apply_topology(list, t) };
        }
        SET.lock().unwrap().clear();
        unsafe { with_triangle_list(list, || SET.lock().unwrap().push(1000)) };
        let mut kept = (None, false);
        with_bindings(list, |b| kept = (b.topology, b.rect_list));
        (std::mem::take(&mut *SET.lock().unwrap()), kept)
    };
    assert_eq!(draws(None), (vec![4, 1000], (None, false)), "the title set none: nothing to give back");
    assert_eq!(draws(Some(5)), (vec![4, 1000, 5], (Some(5), false)), "a strip");
    assert_eq!(draws(Some(4)), (vec![1000], (Some(4), false)), "a triangle list is there already");
    assert_eq!(draws(Some(RECT_LIST)), (vec![1000], (Some(4), true)), "a rect list stays one");
    LISTS.lock().unwrap().as_mut().map(|m| m.remove(&(list as usize)));
}

#[test]
fn draw_indexed_x_routes_through_bind_and_restores_index_buffer() {
    #[repr(C)]
    struct FakeDrawList {
        vt: *const usize,
        refs: AtomicUsize,
        draws: Mutex<Vec<(u32, u32, u32, i32, u32)>>,
        index_buffers: Mutex<Vec<Option<D3D12_INDEX_BUFFER_VIEW>>>,
    }

    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeDrawList)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }
    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeDrawList)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }
    unsafe extern "system" fn fake_draw_indexed(this: *mut c_void, ic: u32, inst: u32, si: u32, bv: i32, sinst: u32) {
        (*(this as *const FakeDrawList)).draws.lock().unwrap().push((ic, inst, si, bv, sinst));
    }
    unsafe extern "system" fn fake_set_ib(this: *mut c_void, view: *const D3D12_INDEX_BUFFER_VIEW) {
        let v = view.as_ref().copied();
        (*(this as *const FakeDrawList)).index_buffers.lock().unwrap().push(v);
    }
    unsafe extern "system" fn fake_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}
    unsafe extern "system" fn fake_noop_uav(_this: *mut c_void, _slot: u32, _va: u64) {}
    unsafe extern "system" fn fake_set_heaps(_this: *mut c_void, _n: u32, _heaps: *const usize) {}

    let mut orig_vt = [0usize; 64];
    orig_vt[1] = fake_add_ref as usize;
    orig_vt[2] = fake_release as usize;
    orig_vt[13] = fake_draw_indexed as usize;
    orig_vt[25] = fake_noop_ptr as usize; // SetPipelineState
    orig_vt[28] = fake_set_heaps as usize; // SetDescriptorHeaps (memory windows from the heap)
    orig_vt[30] = fake_noop_ptr as usize; // SetGraphicsRootSignature
    orig_vt[42] = fake_noop_uav as usize; // SetGraphicsRootUnorderedAccessView
    orig_vt[43] = fake_set_ib as usize;

    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeDrawList {
        // SAFETY: `ext_vt` has 65 entries so `.add(1)` points to slot 0 with `orig_vt` at `-1`.
        vt: unsafe { ext_vt.as_ptr().add(1) },
        refs: AtomicUsize::new(1),
        draws: Mutex::new(Vec::new()),
        index_buffers: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeDrawList as *mut c_void;

    // The index buffers' addresses: reserved outside unified memory and registered as a live PC
    // buffer so `gpu_va` passes them straight through without mirroring.
    let reserved = unsafe {
        windows_sys::Win32::System::Memory::VirtualAlloc(std::ptr::null(), 0x1_0000, windows_sys::Win32::System::Memory::MEM_RESERVE, windows_sys::Win32::System::Memory::PAGE_NOACCESS)
    } as u64;
    assert_ne!(reserved, 0, "reserve the index buffers' addresses");
    let live_pc_ib = real::TestPcBufferVaGuard::new(reserved, 0x1_0000);
    let ib = |k: u64| reserved + k * 0x1000;
    let orig_ib = D3D12_INDEX_BUFFER_VIEW {
        BufferLocation: ib(1),
        SizeInBytes: 64,
        Format: DXGI_FORMAT_R16_UINT,
    };

    unsafe {
        ia_set_index_buffer_x(list_ptr, &orig_ib);
        fake.index_buffers.lock().unwrap().clear();

        // 1. Untranslated (PC) PSO: routes through bind::draw_indexed_instanced -> DrawIndexedInstanced,
        // records DRAW_ARGS, binds temp IB, then restores orig_ib.
        super::super::super::bind::reset(list_ptr, 0x7400_0100, 0);
        // (a draw with a PC pipeline needs the title's root signature on the list)
        super::super::super::bind::set_graphics_root_signature(list_ptr, 0x7400_0200 as *mut c_void);
        let before = super::super::super::bind::counts_snapshot();
        draw_indexed_x(list_ptr, ib(2), DXGI_FORMAT_R16_UINT, 6, 0);
        let after = super::super::super::bind::counts_snapshot();
        assert_eq!(super::super::super::bind::last_draw_args(), (true, 6, 1, 0, 0));
        assert!(after[2] > before[2], "DRAWS_PC must increment via bind::draw_indexed_instanced");
        assert_eq!(*fake.draws.lock().unwrap(), vec![(6, 1, 0, 0, 0)]);
        let ibs = std::mem::take(&mut *fake.index_buffers.lock().unwrap());
        assert_eq!(ibs.len(), 2);
        assert_eq!(ibs[0].unwrap().BufferLocation, ib(2));
        assert_eq!(ibs[0].unwrap().SizeInBytes, 12);
        assert_eq!(ibs[0].unwrap().Format, DXGI_FORMAT_R16_UINT);
        assert_eq!(ibs[1].unwrap().BufferLocation, orig_ib.BufferLocation);
        assert_eq!(ibs[1].unwrap().SizeInBytes, orig_ib.SizeInBytes);

        // 2. Translated graphics PSO: enters bind::graphics_bound translated path (DRAWS or
        // DRAWS_SKIPPED, NOT DRAWS_PC) instead of bypassing bind.rs directly to PC slot 13.
        let translated_pso = 0x7400_0055usize;
        real::register_translated_graphics_for_test(translated_pso);
        super::super::super::bind::reset(list_ptr, 0x7400_0100, translated_pso);
        let before = super::super::super::bind::counts_snapshot();
        draw_indexed_x(list_ptr, ib(3), DXGI_FORMAT_R32_UINT, 12, 0);
        let after = super::super::super::bind::counts_snapshot();
        assert_eq!(super::super::super::bind::last_draw_args(), (true, 12, 1, 0, 0));
        assert_eq!(
            (after[0] + after[1]) - (before[0] + before[1]),
            1,
            "translated graphics PSO must go through bind::graphics_bound (DRAWS or DRAWS_SKIPPED)"
        );
        assert_eq!(after[2], before[2], "translated graphics PSO must not take the PC draw path");
        let ibs = std::mem::take(&mut *fake.index_buffers.lock().unwrap());
        if after[0] > before[0] {
            assert_eq!(ibs.len(), 2);
            assert_eq!(ibs[0].unwrap().SizeInBytes, 48);
            assert_eq!(ibs[0].unwrap().Format, DXGI_FORMAT_R32_UINT);
            assert_eq!(ibs[1].unwrap().BufferLocation, orig_ib.BufferLocation);
        } else {
            assert!(ibs.is_empty(), "a rejected preparation must not mutate the native index buffer");
        }

        // 3. Zero count or invalid format returns early without touching IB or draws.
        let draws_before = fake.draws.lock().unwrap().len();
        draw_indexed_x(list_ptr, ib(4), DXGI_FORMAT_R16_UINT, 0, 0);
        draw_indexed_x(list_ptr, ib(4), DXGI_FORMAT_R8_UINT, 3, 0);
        assert_eq!(fake.draws.lock().unwrap().len(), draws_before);
        assert!(fake.index_buffers.lock().unwrap().is_empty());

        real::forget_pso_for_test(translated_pso);
    }

    super::super::super::bind::forget(list_ptr);
    on_release(list_ptr as usize);
    // Drop the live PC buffer entry before VirtualFree so another thread cannot receive the same
    // address from VirtualAlloc while our test guard is still active.
    drop(live_pc_ib);
    unsafe { windows_sys::Win32::System::Memory::VirtualFree(reserved as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE) };
}

#[test]
fn kickoff_x_render_targets_preserve_mrt_count_for_single_descriptor_range() {
    #[derive(Debug, PartialEq, Eq)]
    struct RtCall {
        n: u32,
        handles: Vec<usize>,
        rtvs_was_null: bool,
        single: i32,
        dsv: Option<usize>,
    }

    #[repr(C)]
    struct FakeRtList {
        vt: *const usize,
        calls: Mutex<Vec<RtCall>>,
    }

    unsafe extern "system" fn fake_om_set_render_targets(
        this: *mut c_void,
        n: u32,
        rtvs: *const usize,
        single: i32,
        dsv: *const usize,
    ) {
        let read_n = if rtvs.is_null() {
            0
        } else if single != 0 {
            n.min(1) as usize
        } else {
            n as usize
        };
        let handles = if read_n == 0 { Vec::new() } else { std::slice::from_raw_parts(rtvs, read_n).to_vec() };
        (*(this as *const FakeRtList)).calls.lock().unwrap().push(RtCall {
            n,
            handles,
            rtvs_was_null: rtvs.is_null(),
            single,
            dsv: dsv.as_ref().copied(),
        });
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_OM_SET_RENDER_TARGETS] = fake_om_set_render_targets as usize;
    let mut ext_vt = [0usize; 2];
    ext_vt[0] = orig_vt.as_ptr() as usize;

    let fake = Box::new(FakeRtList {
        // SAFETY: `ext_vt` has 2 entries so `.add(1)` has `orig_vt` at `-1` as `real::orig_fn` expects.
        vt: unsafe { ext_vt.as_ptr().add(1) },
        calls: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeRtList as *mut c_void;

    let restore = || {
        let b = LISTS.lock().unwrap().as_ref().unwrap().get(&(list_ptr as usize)).unwrap().bindings.clone();
        unsafe { restore_bindings(list_ptr, &b, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    };

    unsafe {
        // 1. Single contiguous descriptor range for 4 MRTs + DSV: only 1 handle exists at `rtvs`,
        //    yet restore_bindings must pass `n = 4` (not 1!) to OMSetRenderTargets.
        let single_base = [0x1000usize];
        let dsv_val = 0x9000usize;
        note_render_targets(list_ptr, 4, single_base.as_ptr(), 1, &dsv_val);
        assert!(
            state_summary(list_ptr).contains("render targets Some((4, true))"),
            "state_summary should report full MRT count: {}",
            state_summary(list_ptr)
        );
        restore();

        // 2. Oversized count with single range is clamped to D3D12 max (8).
        note_render_targets(list_ptr, 12, single_base.as_ptr(), 1, std::ptr::null());
        restore();

        // 3. Separate handles (single == 0) for 3 MRTs.
        let multi = [0x2000usize, 0x2020, 0x2040];
        note_render_targets(list_ptr, 3, multi.as_ptr(), 0, std::ptr::null());
        restore();

        // 4. Depth-only (n == 0, rtvs == null, dsv != null).
        note_render_targets(list_ptr, 0, std::ptr::null(), 0, &dsv_val);
        restore();

        // 5. Null rtvs pointer with non-zero n must safely restore n == 0, null pointer.
        note_render_targets(list_ptr, 4, std::ptr::null(), 1, std::ptr::null());
        restore();
    }

    let calls = fake.calls.lock().unwrap();
    assert_eq!(
        *calls,
        vec![
            RtCall { n: 4, handles: vec![0x1000], rtvs_was_null: false, single: 1, dsv: Some(0x9000) },
            RtCall { n: 8, handles: vec![0x1000], rtvs_was_null: false, single: 1, dsv: None },
            RtCall { n: 3, handles: vec![0x2000, 0x2020, 0x2040], rtvs_was_null: false, single: 0, dsv: None },
            RtCall { n: 0, handles: vec![], rtvs_was_null: true, single: 0, dsv: Some(0x9000) },
            RtCall { n: 0, handles: vec![], rtvs_was_null: true, single: 1, dsv: None },
        ]
    );

    on_release(list_ptr as usize);
}

#[test]
fn set_predication_buffer_state_transitions_and_lifecycle() {
    #[derive(Debug, PartialEq, Eq)]
    enum PredEvent {
        Barrier(usize, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES),
        Copy(usize, u64, usize, u64, u64),
        SetPred(usize, u64, D3D12_PREDICATION_OP),
    }

    #[repr(C)]
    struct PredDesc {
        va: u64,
        op: u32,
    }

    #[repr(C)]
    struct FakePredList {
        vt: *const usize,
        ty: Mutex<D3D12_COMMAND_LIST_TYPE>,
        events: Mutex<Vec<PredEvent>>,
    }

    #[repr(C)]
    struct FakeComRes {
        vt: *const usize,
        refs: AtomicUsize,
    }

    unsafe extern "system" fn fake_get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        *(*(this as *const FakePredList)).ty.lock().unwrap()
    }

    unsafe extern "system" fn fake_resource_barrier(this: *mut c_void, count: u32, barriers: *const D3D12_RESOURCE_BARRIER) {
        let mut events = (*(this as *const FakePredList)).events.lock().unwrap();
        for i in 0..count as usize {
            let b = &*barriers.add(i);
            assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION);
            let tr = &*b.Anonymous.Transition;
            let res = (std::ptr::addr_of!(tr.pResource) as *const usize).read_unaligned();
            events.push(PredEvent::Barrier(res, tr.StateBefore, tr.StateAfter));
        }
    }

    unsafe extern "system" fn fake_copy_buffer_region(
        this: *mut c_void,
        dst: usize,
        dst_off: u64,
        src: usize,
        src_off: u64,
        n: u64,
    ) {
        (*(this as *const FakePredList))
            .events
            .lock()
            .unwrap()
            .push(PredEvent::Copy(dst, dst_off, src, src_off, n));
    }

    unsafe extern "system" fn fake_set_predication(
        this: *mut c_void,
        res: usize,
        off: u64,
        op: D3D12_PREDICATION_OP,
    ) {
        (*(this as *const FakePredList))
            .events
            .lock()
            .unwrap()
            .push(PredEvent::SetPred(res, off, op));
    }

    unsafe extern "system" fn res_add_ref(this: *mut c_void) -> u32 {
        (*(this as *const FakeComRes)).refs.fetch_add(1, Ordering::Relaxed) as u32 + 1
    }

    unsafe extern "system" fn res_release(this: *mut c_void) -> u32 {
        (*(this as *const FakeComRes)).refs.fetch_sub(1, Ordering::Relaxed) as u32 - 1
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = fake_get_type as usize;
    orig_vt[PC_COPY_BUFFER_REGION] = fake_copy_buffer_region as usize;
    orig_vt[PC_RESOURCE_BARRIER] = fake_resource_barrier as usize;
    orig_vt[PC_SET_PREDICATION] = fake_set_predication as usize;

    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakePredList {
        // SAFETY: `ext_vt` has 65 entries so `.add(1)` points at slot 0 with `orig_vt` at `-1`.
        vt: unsafe { ext_vt.as_ptr().add(1) },
        ty: Mutex::new(D3D12_COMMAND_LIST_TYPE_DIRECT),
        events: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakePredList as *mut c_void;
    let list_key = list_ptr as usize;

    let mut res_vt = [0usize; 16];
    res_vt[1] = res_add_ref as usize;
    res_vt[2] = res_release as usize;
    let fake_res = Box::new(FakeComRes {
        vt: res_vt.as_ptr(),
        refs: AtomicUsize::new(1),
    });
    let pb_raw = &*fake_res as *const FakeComRes as usize;
    let uma_buf = 0xDEAD_BEEFusize;

    let take_events = || std::mem::take(&mut *fake.events.lock().unwrap());

    unsafe {
        // Seed ListState with fake dedicated predication resource and verify initial rejections.
        on_create(list_ptr, 0x100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        {
            let mut g = LISTS.lock().unwrap();
            let s = g.as_mut().unwrap().get_mut(&list_key).unwrap();
            s.pred_buf = Some(ID3D12Resource::from_raw(pb_raw as *mut c_void));
        }

        // (a) BUNDLE and COPY lists are rejected without emitting any commands.
        *fake.ty.lock().unwrap() = D3D12_COMMAND_LIST_TYPE_BUNDLE;
        set_predication_buffer_x(list_ptr, std::ptr::null());
        assert!(take_events().is_empty(), "BUNDLE list must reject SetPredicationBufferX");

        *fake.ty.lock().unwrap() = D3D12_COMMAND_LIST_TYPE_COPY;
        set_predication_buffer_x(list_ptr, std::ptr::null());
        assert!(take_events().is_empty(), "COPY list must reject SetPredicationBufferX");

        // (b) DIRECT and COMPUTE lists reject invalid descriptors / ops / alignments / non-UMA VAs.
        let non_uma_slot = 0u64;
        let non_uma_va = &non_uma_slot as *const u64 as u64;
        let bad_op = PredDesc { va: 0x1000, op: 2 };
        let unaligned = PredDesc { va: 0x1004, op: 0 };
        let non_uma = PredDesc { va: non_uma_va, op: 0 };
        let bad_desc = std::ptr::without_provenance::<u64>(1);
        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            *fake.ty.lock().unwrap() = ty;
            set_predication_buffer_x(list_ptr, bad_desc);
            set_predication_buffer_x(list_ptr, &bad_op as *const PredDesc as *const u64);
            set_predication_buffer_x(list_ptr, &unaligned as *const PredDesc as *const u64);
            set_predication_buffer_x(list_ptr, &non_uma as *const PredDesc as *const u64);
            assert!(take_events().is_empty(), "invalid inputs on {ty:?} must emit no events");
        }

        // (c) Initial apply_predication_copy emits exact barriers + copy + SetPredication without disarm.
        *fake.ty.lock().unwrap() = D3D12_COMMAND_LIST_TYPE_DIRECT;
        apply_predication_copy(list_ptr, uma_buf, 0x100, pb_raw, D3D12_PREDICATION_OP_EQUAL_ZERO);
        assert_eq!(
            take_events(),
            vec![
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                PredEvent::Copy(pb_raw, 0, uma_buf, 0x100, 8),
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION),
                PredEvent::SetPred(pb_raw, 0, D3D12_PREDICATION_OP_EQUAL_ZERO),
            ]
        );

        // Rejections while a predicate is active must neither emit events nor disturb tracked state.
        for ty in [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE] {
            *fake.ty.lock().unwrap() = ty;
            set_predication_buffer_x(list_ptr, bad_desc);
            set_predication_buffer_x(list_ptr, &bad_op as *const PredDesc as *const u64);
            set_predication_buffer_x(list_ptr, &unaligned as *const PredDesc as *const u64);
            set_predication_buffer_x(list_ptr, &non_uma as *const PredDesc as *const u64);
            assert!(take_events().is_empty());
        }
        *fake.ty.lock().unwrap() = D3D12_COMMAND_LIST_TYPE_DIRECT;
        {
            let g = LISTS.lock().unwrap();
            let s = g.as_ref().unwrap().get(&list_key).unwrap();
            assert_eq!(s.predication, Some(D3D12_PREDICATION_OP_EQUAL_ZERO));
            assert!(s.pred_in_state);
        }

        // (d) Direct switch without NULL disarms active predicate BEFORE copy and transitions PREDICATION -> COPY_DEST.
        apply_predication_copy(list_ptr, uma_buf, 0x200, pb_raw, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
        assert_eq!(
            take_events(),
            vec![
                PredEvent::SetPred(0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO),
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COPY_DEST),
                PredEvent::Copy(pb_raw, 0, uma_buf, 0x200, 8),
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION),
                PredEvent::SetPred(pb_raw, 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
            ]
        );

        // (e) ClearState clears predication while keeping pred_in_state == true:
        // re-arming omits redundant SetPred(0, ...) yet transitions pb_raw from PREDICATION -> COPY_DEST,
        // and ClearState + before_close still transitions pb_raw from PREDICATION -> COMMON (once).
        on_clear_state(list_ptr, 0);
        apply_predication_copy(list_ptr, uma_buf, 0x300, pb_raw, D3D12_PREDICATION_OP_EQUAL_ZERO);
        assert_eq!(
            take_events(),
            vec![
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COPY_DEST),
                PredEvent::Copy(pb_raw, 0, uma_buf, 0x300, 8),
                PredEvent::Barrier(uma_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PREDICATION),
                PredEvent::SetPred(pb_raw, 0, D3D12_PREDICATION_OP_EQUAL_ZERO),
            ]
        );

        on_clear_state(list_ptr, 0);
        before_close(list_ptr);
        assert_eq!(
            take_events(),
            vec![PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON)]
        );
        before_close(list_ptr);
        assert!(take_events().is_empty(), "second before_close must be idempotent");

        // (f) NULL transitions PREDICATION -> COMMON when active; second NULL emits 0 barriers.
        apply_predication_copy(list_ptr, uma_buf, 0x100, pb_raw, D3D12_PREDICATION_OP_EQUAL_ZERO);
        take_events();
        set_predication_buffer_x(list_ptr, std::ptr::null());
        assert_eq!(
            take_events(),
            vec![
                PredEvent::SetPred(0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO),
                PredEvent::Barrier(pb_raw, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COMMON),
            ]
        );
        set_predication_buffer_x(list_ptr, std::ptr::null());
        assert_eq!(take_events(), vec![PredEvent::SetPred(0, 0, D3D12_PREDICATION_OP_EQUAL_ZERO)]);

        // (g) on_pc_reset clears predication & pred_in_state so subsequent before_close emits 0 barriers.
        apply_predication_copy(list_ptr, uma_buf, 0x100, pb_raw, D3D12_PREDICATION_OP_EQUAL_ZERO);
        take_events();
        on_pc_reset(list_ptr);
        before_close(list_ptr);
        assert!(take_events().is_empty(), "on_pc_reset must clear pred_in_state before before_close");
    }

    // (h) on_release removes ListState and releases the dedicated COM resource.
    on_release(list_key);
    assert!(!has_list_state(list_key));
    assert_eq!(fake_res.refs.load(Ordering::Relaxed), 0);
}

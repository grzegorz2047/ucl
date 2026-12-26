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
    LISTS.with_if_present(key, |s| {
        assert_eq!(s.bound_pso, 0xBBB);
        assert!(!s.pso_dirty);
        s.depth_bias = Some(DepthBias::new(-10.0, 0.0, 1.0));
        s.pso_dirty = true;
    }).unwrap();
    // Default (`UCL_DEPTH_BIAS_CLEAR_ON_PSO=1`): switching PSOs clears dynamic depth bias and pso_dirty
    unsafe { on_set_pipeline_state(l, 0xCCC) };
    LISTS.with_if_present(key, |s| {
        assert_eq!(s.bound_pso, 0xCCC);
        assert!(s.depth_bias.is_none());
        assert!(!s.pso_dirty);
        assert!(s.bindings.cleared_bias_on_pso_switch);
        // Re-arm an override to verify opt-out sticky mode keeps pso_dirty across PSO switches
        s.depth_bias = Some(DepthBias::new(-10.0, 0.0, 1.0));
        s.pso_dirty = true;
    }).unwrap();
    {
        let _sticky = graphics_state::set_depth_bias_clear_on_pso_for_test(false);
        unsafe { on_set_pipeline_state(l, 0xCCE) };
        LISTS.with_if_present(key, |s| {
            assert_eq!(s.bound_pso, 0xCCE);
            assert!(s.depth_bias.is_some());
            assert!(s.pso_dirty);
        }).unwrap();
    }
    // ClearState resets depth bias, native_bias, and dirty flag
    unsafe { on_clear_state(l, 0xDDD) };
    LISTS.with_if_present(key, |s| {
        assert_eq!(s.bound_pso, 0xDDD);
        assert!(s.depth_bias.is_none());
        assert_eq!(s.native_bias, DepthBias::ZERO);
        assert!(!s.pso_dirty);
    }).unwrap();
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
            // Integer depth bias + fractional clamp/slope take the native ID3D12GraphicsCommandList9
            // path without dirtying the patched-PSO fallback cache.
            set_depth_bias_x(raw, -125, 0.05, 1.25, 1);
            LISTS.with_if_present(key, |s| {
                assert_eq!(s.depth_bias, Some(DepthBias::new(-125.0, 0.05, 1.25)));
                assert_eq!(s.native_bias, DepthBias::new(-125.0, 0.05, 1.25));
                assert_eq!(s.native_bias.depth_bias(), -125.0);
                assert_eq!(s.bindings.depth_clip_enable, Some(true));
                assert!(!s.pso_dirty);
            }).unwrap();
            assert_eq!(device_x::depth_bias_cache_len(), cache_before);

            // Explicit (0, 0, 0) override keeps `Some(DepthBias::ZERO)` on the current PSO (must not
            // collapse to `None`).
            set_depth_bias_x(raw, 0, 0.0, 0.0, 1);
            LISTS.with_if_present(key, |s| {
                assert_eq!(s.depth_bias, Some(DepthBias::ZERO));
                assert_eq!(s.native_bias, DepthBias::ZERO);
                assert!(!s.pso_dirty);
            }).unwrap();

            // SetPipelineState to `pso_dyn_static` clears prior PSO override back to `None` and loads
            // `pso_dyn_static`'s baked static bias natively; explicit `(0, 0, 0)` on `pso_dyn_static`
            // then overrides it back to 0.
            on_set_pipeline_state(raw, pso_dyn_static);
            LISTS.with_if_present(key, |s| {
                assert!(s.depth_bias.is_none());
                assert_eq!(s.native_bias, static_bias);
                assert!(!s.pso_dirty);
            }).unwrap();
            set_depth_bias_x(raw, 0, 0.0, 0.0, 1);
            LISTS.with_if_present(key, |s| {
                assert_eq!(s.depth_bias, Some(DepthBias::ZERO));
                assert_eq!(s.native_bias, DepthBias::ZERO);
                assert!(!s.pso_dirty);
            }).unwrap();

            // ClearState clears dynamic override (`None`) and seeds `pso_dyn_static`'s static bias.
            on_clear_state(raw, pso_dyn_static);
            LISTS.with_if_present(key, |s| {
                assert!(s.depth_bias.is_none());
                assert_eq!(s.native_bias, static_bias);
                assert!(!s.pso_dirty);
            }).unwrap();

            // Switching back to a zero-static-bias dynamic PSO with `depth_bias == None` restores ZERO.
            on_set_pipeline_state(raw, pso_dyn_zero);
            LISTS.with_if_present(key, |s| {
                assert_eq!(s.native_bias, DepthBias::ZERO);
                assert!(!s.pso_dirty);
            }).unwrap();
        }

        // Non-dynamic PSO must fall back to the patched-PSO cache (pso_dirty = true).
        on_set_pipeline_state(raw, pso_static_only);
        set_depth_bias_x(raw, -50, 0.0, 0.0, 1);
        LISTS.with_if_present(key, |s| {
            assert_eq!(s.depth_bias, Some(DepthBias::new(-50.0, 0.0, 0.0)));
            assert!(s.pso_dirty);
        }).unwrap();
        on_release(key);

        // Bundle lists cannot call ID3D12GraphicsCommandList9::RSSetDepthBias and must fall back.
        let b_raw = 0x9100_00F0usize as *mut c_void;
        on_create(b_raw, 0x100, pso_dyn_zero, D3D12_COMMAND_LIST_TYPE_BUNDLE);
        set_depth_bias_x(b_raw, -75, 0.0, 0.0, 1);
        LISTS.with_if_present(b_raw as usize, |s| {
            assert!(s.pso_dirty);
            assert_eq!(s.native_bias, DepthBias::ZERO);
        }).unwrap();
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

        // 2. Switching to zero-static-bias dynamic PSO loads its baked ZERO bias natively
        //    without emitting a redundant RSSetDepthBias call.
        let n_after_create = calls.borrow().len();
        on_set_pipeline_state(l, pso_dyn_zero);
        assert_eq!(calls.borrow().len(), n_after_create);
        LISTS.with_if_present(key, |s| {
            assert_eq!(s.depth_bias, None);
            assert_eq!(s.native_bias, DepthBias::ZERO);
        }).unwrap();

        // 3. Integer depth bias + fractional clamp/slope are forwarded cleanly (no fallback PSO cache).
        set_depth_bias_x(l, -1000, 0.05, 1.5, 1);
        assert_eq!(calls.borrow().last(), Some(&(key, -1000.0, 0.05, 1.5)));
        assert_eq!(device_x::depth_bias_cache_len(), cache_before);
        LISTS.with_if_present(key, |s| {
            assert!(!s.pso_dirty);
            assert_eq!(s.native_bias, DepthBias::new(-1000.0, 0.05, 1.5));
        }).unwrap();

        // 4. Switching to `pso_dyn_static` clears the prior PSO override back to `None` and records
        //    `pso_dyn_static`'s baked static bias without a redundant RSSetDepthBias call.
        let n_before = calls.borrow().len();
        on_set_pipeline_state(l, pso_dyn_static);
        assert_eq!(calls.borrow().len(), n_before);
        LISTS.with_if_present(key, |s| {
            assert_eq!(s.depth_bias, None);
            assert_eq!(s.native_bias, DepthBias::new(-500.0, 0.25, 2.0));
        }).unwrap();

        // 5. Explicit (0, 0, 0) on `pso_dyn_static` overrides baked static bias to (0, 0, 0);
        //    ClearState with static-bias PSO clears override and re-seeds baked bias.
        set_depth_bias_x(l, 0, 0.0, 0.0, 1);
        assert_eq!(calls.borrow().last(), Some(&(key, 0.0, 0.0, 0.0)));
        on_clear_state(l, pso_dyn_static);
        assert_eq!(calls.borrow().last(), Some(&(key, -500.0, 0.25, 2.0)));

        // 6. If ID3D12GraphicsCommandList9 is unavailable, set_depth_bias_x falls back cleanly to pso_dirty.
        on_set_pipeline_state(l, pso_dyn_zero);
        allow.set(false);
        set_depth_bias_x(l, -42, 0.0, 0.0, 1);
        LISTS.with_if_present(key, |s| {
            assert!(s.pso_dirty);
            assert_eq!(s.depth_bias, Some(DepthBias::new(-42.0, 0.0, 0.0)));
        }).unwrap();

        // 7. Non-dynamic PSO always uses the patched-PSO fallback and never invokes RSSetDepthBias.
        allow.set(true);
        let n_before = calls.borrow().len();
        on_set_pipeline_state(l, pso_static_only);
        set_depth_bias_x(l, -10, 0.0, 0.0, 1);
        assert_eq!(calls.borrow().len(), n_before);
        LISTS.with_if_present(key, |s| {
            assert!(s.pso_dirty);
        }).unwrap();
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
    LISTS.remove(list as usize);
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
    LISTS.remove(list as usize);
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
        let b = LISTS.with_if_present(list_ptr as usize, |s| s.bindings.clone()).unwrap();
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
        LISTS.with_if_present(list_key, |s| {
            s.pred_buf = Some(ID3D12Resource::from_raw(pb_raw as *mut c_void));
        }).unwrap();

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
        LISTS.with_if_present(list_key, |s| {
            assert_eq!(s.predication, Some(D3D12_PREDICATION_OP_EQUAL_ZERO));
            assert!(s.pred_in_state);
        }).unwrap();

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
        on_pc_reset(list_ptr, 0);
        before_close(list_ptr);
        assert!(take_events().is_empty(), "on_pc_reset must clear pred_in_state before before_close");
    }

    // (h) on_release removes ListState and releases the dedicated COM resource.
    on_release(list_key);
    assert!(!has_list_state(list_key));
    assert_eq!(fake_res.refs.load(Ordering::Relaxed), 0);
}

#[test]
fn fixed_function_state_dedup_bitwise_and_passthrough() {
    use windows::Win32::Foundation::RECT;

    #[repr(C)]
    struct FakeFixedList {
        vt: *const usize,
        viewports: Mutex<Vec<(u32, Vec<[u32; 6]>)>>,
        scissors: Mutex<Vec<(u32, Vec<[i32; 4]>)>>,
        blends: Mutex<Vec<Option<[u32; 4]>>>,
        stencils: Mutex<Vec<u32>>,
        depth_bounds: Mutex<Vec<(u32, u32)>>,
    }

    unsafe extern "system" fn fake_viewports(this: *mut c_void, n: u32, v: *const D3D12_VIEWPORT) {
        let items = if v.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(v, n as usize)
                .iter()
                .map(|vp| [
                    vp.TopLeftX.to_bits(),
                    vp.TopLeftY.to_bits(),
                    vp.Width.to_bits(),
                    vp.Height.to_bits(),
                    vp.MinDepth.to_bits(),
                    vp.MaxDepth.to_bits(),
                ])
                .collect()
        };
        (*(this as *const FakeFixedList)).viewports.lock().unwrap().push((n, items));
    }

    unsafe extern "system" fn fake_scissors(this: *mut c_void, n: u32, r: *const RECT) {
        let items = if r.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(r, n as usize)
                .iter()
                .map(|rc| [rc.left, rc.top, rc.right, rc.bottom])
                .collect()
        };
        (*(this as *const FakeFixedList)).scissors.lock().unwrap().push((n, items));
    }

    unsafe extern "system" fn fake_blend(this: *mut c_void, f: *const [f32; 4]) {
        let bits = f.as_ref().map(|v| v.map(f32::to_bits));
        (*(this as *const FakeFixedList)).blends.lock().unwrap().push(bits);
    }

    unsafe extern "system" fn fake_stencil(this: *mut c_void, r: u32) {
        (*(this as *const FakeFixedList)).stencils.lock().unwrap().push(r);
    }

    unsafe extern "system" fn fake_depth_bounds(this: *mut c_void, min: f32, max: f32) {
        (*(this as *const FakeFixedList)).depth_bounds.lock().unwrap().push((min.to_bits(), max.to_bits()));
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_RS_SET_VIEWPORTS] = fake_viewports as usize;
    orig_vt[PC_RS_SET_SCISSOR_RECTS] = fake_scissors as usize;
    orig_vt[PC_OM_SET_BLEND_FACTOR] = fake_blend as usize;
    orig_vt[PC_OM_SET_STENCIL_REF] = fake_stencil as usize;
    orig_vt[PC_OM_SET_DEPTH_BOUNDS] = fake_depth_bounds as usize;
    let mut ext_vt = [0usize; 2];
    ext_vt[0] = orig_vt.as_ptr() as usize;

    let fake = Box::new(FakeFixedList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        viewports: Mutex::new(Vec::new()),
        scissors: Mutex::new(Vec::new()),
        blends: Mutex::new(Vec::new()),
        stencils: Mutex::new(Vec::new()),
        depth_bounds: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeFixedList as *mut c_void;

    let vp_pos_zero = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 1920.0,
        Height: 1080.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let vp_pos_zero_bits = [
        vp_pos_zero.TopLeftX.to_bits(),
        vp_pos_zero.TopLeftY.to_bits(),
        vp_pos_zero.Width.to_bits(),
        vp_pos_zero.Height.to_bits(),
        vp_pos_zero.MinDepth.to_bits(),
        vp_pos_zero.MaxDepth.to_bits(),
    ];
    let vp_neg_zero = D3D12_VIEWPORT { TopLeftX: -0.0, ..vp_pos_zero };
    let nan_a = f32::from_bits(0x7fc0_0001);
    let nan_b = f32::from_bits(0x7fc0_0002);
    let vp_nan_a = D3D12_VIEWPORT { MinDepth: nan_a, ..vp_pos_zero };
    let vp_nan_b = D3D12_VIEWPORT { MinDepth: nan_b, ..vp_pos_zero };
    let vp_16 = [vp_pos_zero; MAX_VIEWPORTS_SCISSORS];
    let vp_17 = [vp_pos_zero; MAX_VIEWPORTS_SCISSORS + 1];

    let sc_a = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
    let sc_b = RECT { left: 10, top: 20, right: 640, bottom: 360 };
    let sc_16 = [sc_a; MAX_VIEWPORTS_SCISSORS];
    let sc_17 = [sc_a; MAX_VIEWPORTS_SCISSORS + 1];

    unsafe {
        // 1. Viewports: exact bitwise dedup (+0.0 vs -0.0, NaN payloads), len 16 cached, empty and >16 passthrough,
        //    and apply_viewports consistency.
        rs_set_viewports_x(list_ptr, 1, &vp_pos_zero);
        rs_set_viewports_x(list_ptr, 1, &vp_pos_zero); // dedup hit
        apply_viewports(list_ptr, &[vp_pos_zero_bits]); // matches cached vp_pos_zero -> dedup hit
        rs_set_viewports_x(list_ptr, 1, &vp_neg_zero); // -0.0 != +0.0 bitwise -> forward
        rs_set_viewports_x(list_ptr, 1, &vp_neg_zero); // dedup hit
        rs_set_viewports_x(list_ptr, 1, &vp_nan_a); // forward
        rs_set_viewports_x(list_ptr, 1, &vp_nan_a); // same NaN bits -> dedup hit
        rs_set_viewports_x(list_ptr, 1, &vp_nan_b); // distinct NaN payload -> forward
        rs_set_viewports_x(list_ptr, 16, vp_16.as_ptr()); // max inline -> forward & cached
        rs_set_viewports_x(list_ptr, 16, vp_16.as_ptr()); // dedup hit
        rs_set_viewports_x(list_ptr, 0, std::ptr::null()); // empty -> passthrough + invalidate
        rs_set_viewports_x(list_ptr, 0, std::ptr::null()); // empty -> always passthrough
        rs_set_viewports_x(list_ptr, 16, vp_16.as_ptr()); // cache invalidated -> forward
        rs_set_viewports_x(list_ptr, 17, vp_17.as_ptr()); // >16 -> passthrough + invalidate
        rs_set_viewports_x(list_ptr, 17, vp_17.as_ptr()); // >16 -> always passthrough
        apply_viewports(list_ptr, &[vp_pos_zero_bits]); // invalidated -> forward
        apply_viewports(list_ptr, &[]); // empty -> passthrough + invalidate
        apply_viewports(list_ptr, &[vp_pos_zero_bits]); // invalidated -> forward

        // 2. Scissors: dedup, len 16 cached, empty and >16 passthrough, apply_scissors consistency.
        rs_set_scissors_x(list_ptr, 1, &sc_a);
        rs_set_scissors_x(list_ptr, 1, &sc_a); // dedup hit
        apply_scissors(list_ptr, &[[0, 0, 1920, 1080]]); // matches cached sc_a -> dedup hit
        rs_set_scissors_x(list_ptr, 1, &sc_b); // changed -> forward
        rs_set_scissors_x(list_ptr, 16, sc_16.as_ptr()); // max inline -> forward & cached
        rs_set_scissors_x(list_ptr, 16, sc_16.as_ptr()); // dedup hit
        rs_set_scissors_x(list_ptr, 0, std::ptr::null()); // empty -> passthrough + invalidate
        rs_set_scissors_x(list_ptr, 0, std::ptr::null()); // empty -> always passthrough
        rs_set_scissors_x(list_ptr, 1, &sc_a); // invalidated -> forward
        rs_set_scissors_x(list_ptr, 17, sc_17.as_ptr()); // >16 -> passthrough + invalidate
        rs_set_scissors_x(list_ptr, 17, sc_17.as_ptr()); // >16 -> always passthrough
        apply_scissors(list_ptr, &[[0, 0, 1920, 1080]]); // invalidated -> forward
        apply_scissors(list_ptr, &[]); // empty -> passthrough + invalidate
        apply_scissors(list_ptr, &[[0, 0, 1920, 1080]]); // invalidated -> forward

        // 3. Blend factor: bitwise dedup (+0.0 vs -0.0, NaN payloads), NULL passthrough + invalidation,
        //    and apply_blend_factor consistency.
        let b_pos = [0.0f32, 0.5, 1.0, 1.0];
        let b_neg = [-0.0f32, 0.5, 1.0, 1.0];
        let b_nan_a = [nan_a, 0.0, 0.0, 1.0];
        let b_nan_b = [nan_b, 0.0, 0.0, 1.0];
        om_set_blend_factor_x(list_ptr, &b_pos);
        om_set_blend_factor_x(list_ptr, &b_pos); // dedup hit
        apply_blend_factor(list_ptr, Some(b_pos.map(f32::to_bits))); // dedup hit
        om_set_blend_factor_x(list_ptr, &b_neg); // -0.0 != +0.0 -> forward
        om_set_blend_factor_x(list_ptr, &b_neg); // dedup hit
        om_set_blend_factor_x(list_ptr, &b_nan_a); // forward
        om_set_blend_factor_x(list_ptr, &b_nan_a); // same NaN bits -> dedup hit
        om_set_blend_factor_x(list_ptr, &b_nan_b); // distinct NaN -> forward
        om_set_blend_factor_x(list_ptr, std::ptr::null()); // null -> passthrough + invalidate
        om_set_blend_factor_x(list_ptr, std::ptr::null()); // null -> always passthrough
        apply_blend_factor(list_ptr, None); // null -> always passthrough
        apply_blend_factor(list_ptr, Some(b_neg.map(f32::to_bits))); // invalidated -> forward
        om_set_blend_factor_x(list_ptr, &b_neg); // dedup hit

        // 4. Stencil ref: dedup and change forwarding.
        om_set_stencil_ref_x(list_ptr, 7);
        om_set_stencil_ref_x(list_ptr, 7); // dedup hit
        apply_stencil_ref(list_ptr, 7); // dedup hit
        om_set_stencil_ref_x(list_ptr, 12); // forward
        om_set_stencil_ref_x(list_ptr, 12); // dedup hit

        // 5. Depth bounds: bitwise dedup (+0.0 vs -0.0, NaN payloads) and apply_depth_bounds consistency.
        set_depth_bounds_x(list_ptr, 0.0, 1.0);
        set_depth_bounds_x(list_ptr, 0.0, 1.0); // dedup hit
        apply_depth_bounds(list_ptr, 0.0, 1.0); // dedup hit
        set_depth_bounds_x(list_ptr, -0.0, 1.0); // -0.0 != +0.0 -> forward
        set_depth_bounds_x(list_ptr, -0.0, 1.0); // dedup hit
        set_depth_bounds_x(list_ptr, nan_a, 1.0); // forward
        set_depth_bounds_x(list_ptr, nan_a, 1.0); // same NaN bits -> dedup hit
        set_depth_bounds_x(list_ptr, nan_b, 1.0); // distinct NaN -> forward

        // 6. restore_bindings preserves exact bitwise blend factor (-0.0) and inline viewports/scissors.
        let b = LISTS.with_if_present(list_ptr as usize, |s| s.bindings.clone()).unwrap();
        restore_bindings(list_ptr, &b, D3D12_COMMAND_LIST_TYPE_DIRECT);
    }

    {
        let vps = fake.viewports.lock().unwrap();
        assert_eq!(
            vps.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            vec![1, 1, 1, 1, 16, 0, 0, 16, 17, 17, 1, 0, 1, 1],
            "viewports must deduplicate bitwise-equal <=16 calls and always pass through empty / >16"
        );
        assert_eq!(vps[0].1[0][0], 0.0f32.to_bits());
        assert_eq!(vps[1].1[0][0], (-0.0f32).to_bits());
        assert_eq!(vps[2].1[0][4], nan_a.to_bits());
        assert_eq!(vps[3].1[0][4], nan_b.to_bits());
        assert_eq!(vps[13].1[0][0], 0.0f32.to_bits());
    }
    {
        let scs = fake.scissors.lock().unwrap();
        assert_eq!(
            scs.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            vec![1, 1, 16, 0, 0, 1, 17, 17, 1, 0, 1, 1],
            "scissors must deduplicate equal <=16 calls and always pass through empty / >16"
        );
        assert_eq!(scs[0].1, vec![[0, 0, 1920, 1080]]);
        assert_eq!(scs[1].1, vec![[10, 20, 640, 360]]);
        assert_eq!(scs[11].1, vec![[0, 0, 1920, 1080]]);
    }
    assert_eq!(
        *fake.blends.lock().unwrap(),
        vec![
            Some([0.0f32.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]),
            Some([(-0.0f32).to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]),
            Some([nan_a.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]),
            Some([nan_b.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]),
            None,
            None,
            None,
            Some([(-0.0f32).to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]),
            Some([(-0.0f32).to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()]),
        ],
        "blend factor must use exact bitwise equality and preserve -0.0 across restore_bindings"
    );
    assert_eq!(*fake.stencils.lock().unwrap(), vec![7, 12, 12]);
    assert_eq!(
        *fake.depth_bounds.lock().unwrap(),
        vec![
            (0.0f32.to_bits(), 1.0f32.to_bits()),
            ((-0.0f32).to_bits(), 1.0f32.to_bits()),
            (nan_a.to_bits(), 1.0f32.to_bits()),
            (nan_b.to_bits(), 1.0f32.to_bits()),
        ]
    );

    on_release(list_ptr as usize);
}

#[test]
fn fixed_function_state_dedup_invalidated_by_reset_clear_bundle_and_segment_clear() {
    use windows::Win32::Foundation::RECT;

    #[repr(C)]
    struct FakeResetList {
        vt: *const usize,
        counts: [AtomicUsize; 5],
    }

    unsafe extern "system" fn fake_get_type(_this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn fake_reset_ok(_this: *mut c_void, _alloc: usize, _pso: usize) -> i32 {
        0
    }
    unsafe extern "system" fn count_vp(this: *mut c_void, _n: u32, _v: *const D3D12_VIEWPORT) {
        (*(this as *const FakeResetList)).counts[0].fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn count_sc(this: *mut c_void, _n: u32, _r: *const RECT) {
        (*(this as *const FakeResetList)).counts[1].fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn count_blend(this: *mut c_void, _f: *const [f32; 4]) {
        (*(this as *const FakeResetList)).counts[2].fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn count_stencil(this: *mut c_void, _r: u32) {
        (*(this as *const FakeResetList)).counts[3].fetch_add(1, Ordering::Relaxed);
    }
    unsafe extern "system" fn count_db(this: *mut c_void, _min: f32, _max: f32) {
        (*(this as *const FakeResetList)).counts[4].fetch_add(1, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = fake_get_type as usize;
    orig_vt[PC_RESET] = fake_reset_ok as usize;
    orig_vt[PC_RS_SET_VIEWPORTS] = count_vp as usize;
    orig_vt[PC_RS_SET_SCISSOR_RECTS] = count_sc as usize;
    orig_vt[PC_OM_SET_BLEND_FACTOR] = count_blend as usize;
    orig_vt[PC_OM_SET_STENCIL_REF] = count_stencil as usize;
    orig_vt[PC_OM_SET_DEPTH_BOUNDS] = count_db as usize;
    let mut ext_vt = [0usize; 2];
    ext_vt[0] = orig_vt.as_ptr() as usize;

    let fake = Box::new(FakeResetList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        counts: [
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ],
    });
    let list_ptr = &*fake as *const FakeResetList as *mut c_void;
    let list_key = list_ptr as usize;
    let alloc_a = 0x5511_0001usize;
    let alloc_b = 0x5511_0002usize;

    let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 800.0, Height: 600.0, MinDepth: 0.0, MaxDepth: 1.0 };
    let sc = RECT { left: 0, top: 0, right: 800, bottom: 600 };
    let blend = [1.0f32, 0.5, 0.25, 1.0];

    let send_all = || unsafe {
        rs_set_viewports_x(list_ptr, 1, &vp);
        rs_set_scissors_x(list_ptr, 1, &sc);
        om_set_blend_factor_x(list_ptr, &blend);
        om_set_stencil_ref_x(list_ptr, 3);
        set_depth_bounds_x(list_ptr, 0.1, 0.9);
    };
    let snapshot = || [0, 1, 2, 3, 4].map(|i| fake.counts[i].load(Ordering::Relaxed));

    unsafe {
        on_create(list_ptr, alloc_a, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        send_all();
        assert_eq!(snapshot(), [1, 1, 1, 1, 1]);
        send_all();
        assert_eq!(snapshot(), [1, 1, 1, 1, 1], "identical calls must deduplicate");

        // ClearState invalidates all 5 cached fixed-function states.
        on_clear_state(list_ptr, 0);
        send_all();
        assert_eq!(snapshot(), [2, 2, 2, 2, 2], "on_clear_state must invalidate dedup cache");
        send_all();
        assert_eq!(snapshot(), [2, 2, 2, 2, 2]);

        // PC Reset invalidates all 5 cached fixed-function states.
        on_pc_reset(list_ptr, 0);
        send_all();
        assert_eq!(snapshot(), [3, 3, 3, 3, 3], "on_pc_reset must invalidate dedup cache");
        send_all();
        assert_eq!(snapshot(), [3, 3, 3, 3, 3]);

        // ExecuteBundle invalidates dedup cache while keeping KickoffX bindings intact.
        on_execute_bundle(list_key, 0x5511_BEEF);
        LISTS.with_if_present(list_key, |s| {
            assert_eq!(s.bindings.fixed_dedup_valid, 0);
            assert_eq!(s.bindings.viewports.len(), 1);
            assert_eq!(s.bindings.scissors.len(), 1);
        }).unwrap();
        send_all();
        assert_eq!(snapshot(), [4, 4, 4, 4, 4], "on_execute_bundle must invalidate dedup cache");
        send_all();
        assert_eq!(snapshot(), [4, 4, 4, 4, 4]);

        // clear_segment_state invalidates all 5 cached fixed-function states.
        clear_segment_state(list_key);
        send_all();
        assert_eq!(snapshot(), [5, 5, 5, 5, 5], "clear_segment_state must invalidate dedup cache");
        send_all();
        assert_eq!(snapshot(), [5, 5, 5, 5, 5]);

        // Console Reset (reset_pc_inner) invalidates all 5 cached fixed-function states.
        assert_eq!(reset_pc_inner(list_ptr, alloc_b, 0), 0);
        send_all();
        assert_eq!(snapshot(), [6, 6, 6, 6, 6], "reset_pc_inner must invalidate dedup cache");
        send_all();
        assert_eq!(snapshot(), [6, 6, 6, 6, 6]);

        // Re-creating a list at the same address resets the cache cleanly.
        on_release(list_key);
        on_create(list_ptr, alloc_a, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        send_all();
        assert_eq!(snapshot(), [7, 7, 7, 7, 7], "on_release + on_create must start with empty cache");
    }

    on_release(list_key);
    super::super::super::bind::remove_state_for_test(list_ptr);
    super::super::super::alloc_pool::forget_list(list_key);
    unsafe {
        super::super::super::alloc_pool::forget(alloc_a);
        super::super::super::alloc_pool::forget(alloc_b);
    }
}

#[test]
fn d24_convert_helper_draw_invalidates_viewport_and_scissor_dedup() {
    use windows::Win32::Foundation::RECT;

    #[repr(C)]
    struct FakeD24List {
        vt: *const usize,
        viewports: Mutex<Vec<Vec<[u32; 6]>>>,
        scissors: Mutex<Vec<Vec<[i32; 4]>>>,
        topologies: Mutex<Vec<u32>>,
        rt_calls: AtomicUsize,
        pso_calls: AtomicUsize,
    }

    let vp_bits = |vp: &D3D12_VIEWPORT| [
        vp.TopLeftX.to_bits(),
        vp.TopLeftY.to_bits(),
        vp.Width.to_bits(),
        vp.Height.to_bits(),
        vp.MinDepth.to_bits(),
        vp.MaxDepth.to_bits(),
    ];
    let rc_arr = |r: &RECT| [r.left, r.top, r.right, r.bottom];

    unsafe extern "system" fn fake_viewports(this: *mut c_void, n: u32, v: *const D3D12_VIEWPORT) {
        let items = if v.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(v, n as usize)
                .iter()
                .map(|vp| [
                    vp.TopLeftX.to_bits(),
                    vp.TopLeftY.to_bits(),
                    vp.Width.to_bits(),
                    vp.Height.to_bits(),
                    vp.MinDepth.to_bits(),
                    vp.MaxDepth.to_bits(),
                ])
                .collect()
        };
        (*(this as *const FakeD24List)).viewports.lock().unwrap().push(items);
    }

    unsafe extern "system" fn fake_scissors(this: *mut c_void, n: u32, r: *const RECT) {
        let items = if r.is_null() || n == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(r, n as usize)
                .iter()
                .map(|rc| [rc.left, rc.top, rc.right, rc.bottom])
                .collect()
        };
        (*(this as *const FakeD24List)).scissors.lock().unwrap().push(items);
    }

    unsafe extern "system" fn fake_topology(this: *mut c_void, t: u32) {
        (*(this as *const FakeD24List)).topologies.lock().unwrap().push(t);
    }

    unsafe extern "system" fn fake_render_targets(
        this: *mut c_void,
        _n: u32,
        _rts: *const usize,
        _single: i32,
        _dsv: *const usize,
    ) {
        (*(this as *const FakeD24List)).rt_calls.fetch_add(1, Ordering::Relaxed);
    }

    unsafe extern "system" fn fake_pso(this: *mut c_void, _pso: usize) {
        (*(this as *const FakeD24List)).pso_calls.fetch_add(1, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_IA_SET_PRIMITIVE_TOPOLOGY] = fake_topology as usize;
    orig_vt[PC_RS_SET_VIEWPORTS] = fake_viewports as usize;
    orig_vt[PC_RS_SET_SCISSOR_RECTS] = fake_scissors as usize;
    orig_vt[PC_OM_SET_RENDER_TARGETS] = fake_render_targets as usize;
    orig_vt[PC_SET_PIPELINE_STATE] = fake_pso as usize;
    let mut ext_vt = [0usize; 2];
    ext_vt[0] = orig_vt.as_ptr() as usize;

    let fake = Box::new(FakeD24List {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        viewports: Mutex::new(Vec::new()),
        scissors: Mutex::new(Vec::new()),
        topologies: Mutex::new(Vec::new()),
        rt_calls: AtomicUsize::new(0),
        pso_calls: AtomicUsize::new(0),
    });
    let list_ptr = &*fake as *const FakeD24List as *mut c_void;
    let list_key = list_ptr as usize;
    let alloc = 0x5533_0001usize;

    let vp_title = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 1920.0,
        Height: 1080.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let sc_title = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };
    let vp_helper = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 512.0,
        Height: 256.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let sc_helper = RECT { left: 0, top: 0, right: 512, bottom: 256 };

    unsafe {
        // Case 1: title had prior viewport & scissor before the helper draw.
        on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        rs_set_viewports_x(list_ptr, 1, &vp_title);
        rs_set_scissors_x(list_ptr, 1, &sc_title);
        rs_set_viewports_x(list_ptr, 1, &vp_title);
        rs_set_scissors_x(list_ptr, 1, &sc_title);
        assert_eq!(fake.viewports.lock().unwrap().len(), 1, "identical viewport must deduplicate");
        assert_eq!(fake.scissors.lock().unwrap().len(), 1, "identical scissor must deduplicate");

        // Helper draw writes its own RS state directly through the native vtable, then restores.
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(list_ptr, PC_RS_SET_VIEWPORTS)(list_ptr, 1, &vp_helper);
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const RECT)>(list_ptr, PC_RS_SET_SCISSOR_RECTS)(list_ptr, 1, &sc_helper);
        restore_after_d24_convert(list_ptr, false, true);

        LISTS.with_if_present(list_key, |s| {
            assert_eq!(
                s.bindings.fixed_dedup_valid & (DEDUP_VIEWPORTS | DEDUP_SCISSORS),
                0,
                "helper graphics pass must clear viewport/scissor dedup valid bits"
            );
        }).unwrap();
        assert_eq!(
            *fake.viewports.lock().unwrap(),
            vec![vec![vp_bits(&vp_title)], vec![vp_bits(&vp_helper)], vec![vp_bits(&vp_title)]],
            "restore_after_d24_convert must restore prior title viewport onto native vtable"
        );
        assert_eq!(
            *fake.scissors.lock().unwrap(),
            vec![vec![rc_arr(&sc_title)], vec![rc_arr(&sc_helper)], vec![rc_arr(&sc_title)]],
            "restore_after_d24_convert must restore prior title scissor onto native vtable"
        );
        assert_eq!(fake.rt_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fake.pso_calls.load(Ordering::Relaxed), 0);
        assert!(fake.topologies.lock().unwrap().is_empty());

        // Title re-emits the exact same viewport & scissor: both must forward once, then dedup again.
        rs_set_viewports_x(list_ptr, 1, &vp_title);
        rs_set_scissors_x(list_ptr, 1, &sc_title);
        assert_eq!(fake.viewports.lock().unwrap().len(), 4, "first viewport after helper draw must forward");
        assert_eq!(fake.scissors.lock().unwrap().len(), 4, "first scissor after helper draw must forward");
        assert_eq!(fake.viewports.lock().unwrap()[3], vec![vp_bits(&vp_title)]);
        assert_eq!(fake.scissors.lock().unwrap()[3], vec![rc_arr(&sc_title)]);

        rs_set_viewports_x(list_ptr, 1, &vp_title);
        rs_set_scissors_x(list_ptr, 1, &sc_title);
        assert_eq!(fake.viewports.lock().unwrap().len(), 4, "subsequent identical viewport must deduplicate again");
        assert_eq!(fake.scissors.lock().unwrap().len(), 4, "subsequent identical scissor must deduplicate again");

        // Case 2: fresh/reset list with NO prior title viewport or scissor before helper draw.
        on_pc_reset(list_ptr, 0);
        fake.viewports.lock().unwrap().clear();
        fake.scissors.lock().unwrap().clear();

        pc::<unsafe extern "system" fn(*mut c_void, u32, *const D3D12_VIEWPORT)>(list_ptr, PC_RS_SET_VIEWPORTS)(list_ptr, 1, &vp_helper);
        pc::<unsafe extern "system" fn(*mut c_void, u32, *const RECT)>(list_ptr, PC_RS_SET_SCISSOR_RECTS)(list_ptr, 1, &sc_helper);
        restore_after_d24_convert(list_ptr, false, true);

        assert_eq!(fake.viewports.lock().unwrap().len(), 1, "empty title viewports must not emit restore call");
        assert_eq!(fake.scissors.lock().unwrap().len(), 1, "empty title scissors must not emit restore call");
        assert_eq!(fake.rt_calls.load(Ordering::Relaxed), 2);

        // Title sets the same values the helper wrote: both must still forward to the native vtable.
        rs_set_viewports_x(list_ptr, 1, &vp_helper);
        rs_set_scissors_x(list_ptr, 1, &sc_helper);
        assert_eq!(
            *fake.viewports.lock().unwrap(),
            vec![vec![vp_bits(&vp_helper)], vec![vp_bits(&vp_helper)]],
            "title viewport after unprimed helper draw must forward"
        );
        assert_eq!(
            *fake.scissors.lock().unwrap(),
            vec![vec![rc_arr(&sc_helper)], vec![rc_arr(&sc_helper)]],
            "title scissor after unprimed helper draw must forward"
        );

        rs_set_viewports_x(list_ptr, 1, &vp_helper);
        rs_set_scissors_x(list_ptr, 1, &sc_helper);
        assert_eq!(fake.viewports.lock().unwrap().len(), 2, "subsequent identical viewport must deduplicate");
        assert_eq!(fake.scissors.lock().unwrap().len(), 2, "subsequent identical scissor must deduplicate");
    }

    on_release(list_key);
    super::super::super::bind::remove_state_for_test(list_ptr);
    super::super::super::alloc_pool::forget_list(list_key);
    unsafe {
        super::super::super::alloc_pool::forget(alloc);
    }
}

#[test]
fn native_depth_bias_cache_probes_qi_once_follows_vtable_swap_and_handles_tearoff_and_unsupported() {
    #[repr(C)]
    struct FakeCl9 {
        vt: AtomicUsize,
        qi_calls: AtomicUsize,
        release_calls: AtomicUsize,
        tearoff_ptr: AtomicUsize,
        calls: Mutex<Vec<(u8, u32, u32, u32)>>,
    }

    #[repr(C)]
    struct FakeTearoff {
        vt: *const usize,
        parent: *const FakeCl9,
    }

    unsafe extern "system" fn fake_addref(_this: *mut c_void) -> u32 {
        2
    }
    unsafe extern "system" fn fake_release_direct(this: *mut c_void) -> u32 {
        (*(this as *const FakeCl9)).release_calls.fetch_add(1, Ordering::Relaxed);
        1
    }
    unsafe extern "system" fn fake_qi_direct(
        this: *mut c_void,
        riid: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        (*(this as *const FakeCl9)).qi_calls.fetch_add(1, Ordering::Relaxed);
        if !riid.is_null() && *riid == ID3D12GraphicsCommandList9::IID {
            *ppv = this;
            0
        } else {
            *ppv = std::ptr::null_mut();
            0x8000_4002u32 as i32
        }
    }
    unsafe extern "system" fn fake_qi_unsupported(
        this: *mut c_void,
        _riid: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        (*(this as *const FakeCl9)).qi_calls.fetch_add(1, Ordering::Relaxed);
        *ppv = std::ptr::null_mut();
        0x8000_4002u32 as i32
    }
    unsafe extern "system" fn fake_qi_tearoff(
        this: *mut c_void,
        riid: *const windows::core::GUID,
        ppv: *mut *mut c_void,
    ) -> i32 {
        let obj = &*(this as *const FakeCl9);
        obj.qi_calls.fetch_add(1, Ordering::Relaxed);
        if !riid.is_null() && *riid == ID3D12GraphicsCommandList9::IID {
            *ppv = obj.tearoff_ptr.load(Ordering::Acquire) as *mut c_void;
            0
        } else {
            *ppv = std::ptr::null_mut();
            0x8000_4002u32 as i32
        }
    }
    unsafe extern "system" fn fake_bias_v1(this: *mut c_void, b: f32, c: f32, s: f32) {
        (*(this as *const FakeCl9)).calls.lock().unwrap().push((1, b.to_bits(), c.to_bits(), s.to_bits()));
    }
    unsafe extern "system" fn fake_bias_v2(this: *mut c_void, b: f32, c: f32, s: f32) {
        (*(this as *const FakeCl9)).calls.lock().unwrap().push((2, b.to_bits(), c.to_bits(), s.to_bits()));
    }
    unsafe extern "system" fn fake_release_tearoff(this: *mut c_void) -> u32 {
        let parent = &*(*(this as *const FakeTearoff)).parent;
        parent.release_calls.fetch_add(1, Ordering::Relaxed);
        1
    }
    unsafe extern "system" fn fake_bias_tearoff(this: *mut c_void, b: f32, c: f32, s: f32) {
        let parent = &*(*(this as *const FakeTearoff)).parent;
        parent.calls.lock().unwrap().push((3, b.to_bits(), c.to_bits(), s.to_bits()));
    }

    // 1. Same-identity COM object caches DirectSlot after 1 QueryInterface and follows vtable swaps.
    let mut vt1 = [0usize; PC_RS_SET_DEPTH_BIAS + 1];
    vt1[0] = fake_qi_direct as usize;
    vt1[1] = fake_addref as usize;
    vt1[2] = fake_release_direct as usize;
    vt1[PC_RS_SET_DEPTH_BIAS] = fake_bias_v1 as usize;

    let mut vt2 = vt1;
    vt2[PC_RS_SET_DEPTH_BIAS] = fake_bias_v2 as usize;

    let direct = Box::new(FakeCl9 {
        vt: AtomicUsize::new(vt1.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let direct_ptr = &*direct as *const FakeCl9 as *mut c_void;
    let direct_key = direct_ptr as usize;
    let alloc_direct = 0x5522_0001usize;

    unsafe {
        on_create(direct_ptr, alloc_direct, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(try_native_depth_bias(direct_ptr, DepthBias::new(-10.5, 0.25, 1.0)));
        assert!(try_native_depth_bias(direct_ptr, DepthBias::new(-20.25, 0.5, 2.0)));
        assert!(try_native_depth_bias(direct_ptr, DepthBias::new(0.0, 0.0, 0.0)));
        assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 1, "DirectSlot must call QueryInterface only once");
        assert_eq!(direct.release_calls.load(Ordering::Relaxed), 1, "probed cl9 ref must be released immediately");

        // Simulate Agility SDK Reset() swapping to a second native vtable without another QI.
        direct.vt.store(vt2.as_ptr() as usize, Ordering::Release);
        assert!(try_native_depth_bias(direct_ptr, DepthBias::new(-5.0, 0.0, 0.5)));
        assert_eq!(direct.qi_calls.load(Ordering::Relaxed), 1, "vtable swap must refresh slot 82 without QI");
    }
    assert_eq!(
        *direct.calls.lock().unwrap(),
        vec![
            (1, (-10.5f32).to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits()),
            (1, (-20.25f32).to_bits(), 0.5f32.to_bits(), 2.0f32.to_bits()),
            (1, 0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()),
            (2, (-5.0f32).to_bits(), 0.0f32.to_bits(), 0.5f32.to_bits()),
        ]
    );
    on_release(direct_key);
    unsafe { super::super::super::alloc_pool::forget(alloc_direct) };

    // 2. Unsupported list caches Unsupported after 1 QueryInterface.
    let mut vt_unsup = [0usize; PC_RS_SET_DEPTH_BIAS + 1];
    vt_unsup[0] = fake_qi_unsupported as usize;
    vt_unsup[1] = fake_addref as usize;
    vt_unsup[2] = fake_release_direct as usize;
    let unsup = Box::new(FakeCl9 {
        vt: AtomicUsize::new(vt_unsup.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let unsup_ptr = &*unsup as *const FakeCl9 as *mut c_void;
    let unsup_key = unsup_ptr as usize;
    let alloc_unsup = 0x5522_0002usize;
    unsafe {
        on_create(unsup_ptr, alloc_unsup, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(!try_native_depth_bias(unsup_ptr, DepthBias::new(-1.0, 0.0, 0.0)));
        assert!(!try_native_depth_bias(unsup_ptr, DepthBias::new(-2.0, 0.0, 0.0)));
        assert!(!try_native_depth_bias(unsup_ptr, DepthBias::new(-3.0, 0.0, 0.0)));
    }
    assert_eq!(unsup.qi_calls.load(Ordering::Relaxed), 1, "Unsupported list must skip repeat QI");
    LISTS.with_if_present(unsup_key, |s| {
        assert_eq!(s.native_depth_bias_cache, NativeDepthBiasCache::Unsupported);
    }).unwrap();
    on_release(unsup_key);
    unsafe { super::super::super::alloc_pool::forget(alloc_unsup) };

    // 3. Tearoff COM interface (cl9.as_raw() != list) classifies as Tearoff and balances Release.
    let mut vt_tear_parent = [0usize; PC_RS_SET_DEPTH_BIAS + 1];
    vt_tear_parent[0] = fake_qi_tearoff as usize;
    vt_tear_parent[1] = fake_addref as usize;
    vt_tear_parent[2] = fake_release_direct as usize;
    let mut vt_tear_obj = [0usize; PC_RS_SET_DEPTH_BIAS + 1];
    vt_tear_obj[1] = fake_addref as usize;
    vt_tear_obj[2] = fake_release_tearoff as usize;
    vt_tear_obj[PC_RS_SET_DEPTH_BIAS] = fake_bias_tearoff as usize;

    let tear_parent = Box::new(FakeCl9 {
        vt: AtomicUsize::new(vt_tear_parent.as_ptr() as usize),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let tear_obj = Box::new(FakeTearoff {
        vt: vt_tear_obj.as_ptr(),
        parent: &*tear_parent as *const FakeCl9,
    });
    tear_parent.tearoff_ptr.store(&*tear_obj as *const FakeTearoff as usize, Ordering::Release);
    let tear_ptr = &*tear_parent as *const FakeCl9 as *mut c_void;
    let tear_key = tear_ptr as usize;
    let alloc_tear = 0x5522_0003usize;

    unsafe {
        on_create(tear_ptr, alloc_tear, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(try_native_depth_bias(tear_ptr, DepthBias::new(-7.5, 0.0, 1.5)));
        assert!(try_native_depth_bias(tear_ptr, DepthBias::new(-8.5, 0.0, 2.5)));
    }
    LISTS.with_if_present(tear_key, |s| {
        assert_eq!(s.native_depth_bias_cache, NativeDepthBiasCache::Tearoff);
    }).unwrap();
    assert_eq!(tear_parent.qi_calls.load(Ordering::Relaxed), 2);
    assert_eq!(tear_parent.release_calls.load(Ordering::Relaxed), 2, "each Tearoff QI must release immediately");
    assert_eq!(
        *tear_parent.calls.lock().unwrap(),
        vec![
            (3, (-7.5f32).to_bits(), 0.0f32.to_bits(), 1.5f32.to_bits()),
            (3, (-8.5f32).to_bits(), 0.0f32.to_bits(), 2.5f32.to_bits()),
        ]
    );
    on_release(tear_key);
    unsafe { super::super::super::alloc_pool::forget(alloc_tear) };

    // 4. Adopted command list (`real::is_adopted == true`) resolves slot 82 via `real::orig_fn`,
    //    bypassing a poison stub installed at `ext[82]`.
    unsafe extern "system" fn fake_bias_poison(_this: *mut c_void, _b: f32, _c: f32, _s: f32) {
        panic!("adopted DirectSlot must invoke orig_fn[82], not ext[82]");
    }
    struct TestExtGuard(usize);
    impl Drop for TestExtGuard {
        fn drop(&mut self) {
            real::unregister_test_ext_vtable(self.0);
        }
    }
    let mut orig_vt_adopted = [0usize; PC_RS_SET_DEPTH_BIAS + 1];
    orig_vt_adopted[PC_RS_SET_DEPTH_BIAS] = fake_bias_v2 as usize;
    let mut ext_backing = [0usize; PC_RS_SET_DEPTH_BIAS + 2];
    ext_backing[0] = orig_vt_adopted.as_ptr() as usize;
    ext_backing[1] = fake_qi_direct as usize;
    ext_backing[2] = fake_addref as usize;
    ext_backing[3] = fake_release_direct as usize;
    ext_backing[1 + PC_RS_SET_DEPTH_BIAS] = fake_bias_poison as usize;
    let ext_ptr = unsafe { ext_backing.as_ptr().add(1) } as usize;
    real::register_test_ext_vtable(ext_ptr);
    let _ext_guard = TestExtGuard(ext_ptr);

    let adopted = Box::new(FakeCl9 {
        vt: AtomicUsize::new(ext_ptr),
        qi_calls: AtomicUsize::new(0),
        release_calls: AtomicUsize::new(0),
        tearoff_ptr: AtomicUsize::new(0),
        calls: Mutex::new(Vec::new()),
    });
    let adopted_ptr = &*adopted as *const FakeCl9 as *mut c_void;
    let adopted_key = adopted_ptr as usize;
    let alloc_adopted = 0x5522_0004usize;
    unsafe {
        assert!(real::is_adopted(adopted_ptr), "synthetic adopted vtable must register as adopted");
        on_create(adopted_ptr, alloc_adopted, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert!(try_native_depth_bias(adopted_ptr, DepthBias::new(-3.25, 0.125, 0.5)));
        assert!(try_native_depth_bias(adopted_ptr, DepthBias::new(-6.5, 0.25, 1.0)));
    }
    assert_eq!(adopted.qi_calls.load(Ordering::Relaxed), 1, "adopted DirectSlot must call QI only once");
    assert_eq!(adopted.release_calls.load(Ordering::Relaxed), 1, "adopted probed cl9 ref must release immediately");
    assert_eq!(
        *adopted.calls.lock().unwrap(),
        vec![
            (2, (-3.25f32).to_bits(), 0.125f32.to_bits(), 0.5f32.to_bits()),
            (2, (-6.5f32).to_bits(), 0.25f32.to_bits(), 1.0f32.to_bits()),
        ]
    );
    on_release(adopted_key);
    unsafe { super::super::super::alloc_pool::forget(alloc_adopted) };
}

#[test]
fn copy_self_subresource_and_empty_dsv_clear_guards() {
    #[derive(Debug, PartialEq, Eq)]
    enum GuardCall {
        CopyTex(usize, u32, [u32; 3], usize, u32, Option<[u32; 6]>),
        CopyRes(usize, usize),
        ClearDsv(usize, u32),
    }

    #[repr(C)]
    struct FakeGuardList {
        vt: *const usize,
        calls: Mutex<Vec<GuardCall>>,
    }

    unsafe extern "system" fn fake_copy_tex(
        this: *mut c_void,
        dst: *const D3D12_TEXTURE_COPY_LOCATION,
        x: u32,
        y: u32,
        z: u32,
        src: *const D3D12_TEXTURE_COPY_LOCATION,
        bx: *const D3D12_BOX,
    ) {
        let d = &*dst;
        let s = &*src;
        let dr: usize = transmute_copy(&d.pResource);
        let sr: usize = transmute_copy(&s.pResource);
        let dsub = if d.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX { d.Anonymous.SubresourceIndex } else { u32::MAX };
        let ssub = if s.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX { s.Anonymous.SubresourceIndex } else { u32::MAX };
        let b = bx.as_ref().map(|b| [b.left, b.top, b.front, b.right, b.bottom, b.back]);
        (*(this as *const FakeGuardList))
            .calls
            .lock()
            .unwrap()
            .push(GuardCall::CopyTex(dr, dsub, [x, y, z], sr, ssub, b));
    }

    unsafe extern "system" fn fake_copy_res(this: *mut c_void, dst: usize, src: usize) {
        (*(this as *const FakeGuardList)).calls.lock().unwrap().push(GuardCall::CopyRes(dst, src));
    }

    unsafe extern "system" fn fake_clear_dsv(
        this: *mut c_void,
        dsv: usize,
        flags: u32,
        _depth: f32,
        _stencil: u8,
        _n: u32,
        _rects: *const windows::Win32::Foundation::RECT,
    ) {
        (*(this as *const FakeGuardList)).calls.lock().unwrap().push(GuardCall::ClearDsv(dsv, flags));
    }

    // copy_texture_region_x asks a texture for its description (does the copy overwrite the whole
    // subresource?), so the textures are objects that answer GetDesc, not bare numbers. (Leaked, so
    // that no other test's object gets an address noted here.)
    unsafe extern "system" fn fake_get_desc(_: *mut c_void, out: *mut D3D12_RESOURCE_DESC) -> *mut D3D12_RESOURCE_DESC {
        out.write(D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 4,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        });
        out
    }
    let fake_texture = || -> usize {
        let mut vt = [0usize; 16];
        vt[10] = fake_get_desc as usize;
        let vt: &'static [usize; 16] = Box::leak(Box::new(vt));
        Box::leak(Box::new(vt.as_ptr())) as *mut *const usize as usize
    };
    let (tex_a, tex_b) = (fake_texture(), fake_texture());

    let sub_loc = |res: usize, sub: u32| -> ManuallyDrop<D3D12_TEXTURE_COPY_LOCATION> {
        ManuallyDrop::new(D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { transmute_copy(&res) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
        })
    };
    let placed_loc = |res: usize| -> ManuallyDrop<D3D12_TEXTURE_COPY_LOCATION> {
        ManuallyDrop::new(D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { transmute_copy(&res) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 64,
                        Height: 64,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        })
    };

    // Pure predicate checks.
    assert!(!has_dsv_clear_flags(0));
    assert!(!has_dsv_clear_flags(0x4));
    assert!(!has_dsv_clear_flags(0xFFFF_FFFC));
    assert!(has_dsv_clear_flags(1));
    assert!(has_dsv_clear_flags(2));
    assert!(has_dsv_clear_flags(3));
    assert!(has_dsv_clear_flags(0x8000_0001));

    let a_sub2 = sub_loc(tex_a, 2);
    let a_sub3 = sub_loc(tex_a, 3);
    let b_sub2 = sub_loc(tex_b, 2);
    let null_sub0 = sub_loc(0, 0);
    let a_placed = placed_loc(tex_a);
    let src_box = D3D12_BOX { left: 16, top: 32, front: 0, right: 64, bottom: 96, back: 1 };
    unsafe {
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 0, &a_sub2, None), SelfSubresourceCopy::IdentityNoop);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 16, 0, 0, &a_sub2, None), SelfSubresourceCopy::Shifted);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 1, 0, &a_sub2, None), SelfSubresourceCopy::Shifted);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 1, &a_sub2, None), SelfSubresourceCopy::Shifted);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 16, 32, 0, &a_sub2, Some(&src_box)), SelfSubresourceCopy::IdentityNoop);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 0, &a_sub2, Some(&src_box)), SelfSubresourceCopy::Shifted);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 16, 32, 1, &a_sub2, Some(&src_box)), SelfSubresourceCopy::Shifted);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 0, &a_sub3, None), SelfSubresourceCopy::No);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 0, &b_sub2, None), SelfSubresourceCopy::No);
        assert_eq!(classify_self_subresource_copy(&null_sub0, 0, 0, 0, &null_sub0, None), SelfSubresourceCopy::No);
        assert_eq!(classify_self_subresource_copy(&a_sub2, 0, 0, 0, &a_placed, None), SelfSubresourceCopy::No);
        assert_eq!(classify_self_subresource_copy(&a_placed, 0, 0, 0, &a_sub2, None), SelfSubresourceCopy::No);
        assert_eq!(classify_self_subresource_copy(&a_placed, 0, 0, 0, &a_placed, None), SelfSubresourceCopy::No);
    }

    // End-to-end forwarding through fake COM vtable.
    let mut orig_vt = [0usize; 64];
    orig_vt[PC_COPY_TEXTURE_REGION] = fake_copy_tex as usize;
    orig_vt[PC_COPY_RESOURCE] = fake_copy_res as usize;
    orig_vt[PC_CLEAR_DEPTH_STENCIL_VIEW] = fake_clear_dsv as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeGuardList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        calls: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeGuardList as *mut c_void;
    let list_key = list_ptr as usize;
    let take_calls = || std::mem::take(&mut *fake.calls.lock().unwrap());

    unsafe {
        on_create(list_ptr, 0x200, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let noop_before = SELF_COPY_NOOP.load(Ordering::Relaxed);
        let shifted_before = SELF_COPY_SHIFTED.load(Ordering::Relaxed);

        // Identity self-subresource CopyTextureRegion (both null box at (0,0,0) and matching
        // box origin (16,32,0)) is skipped and increments SELF_COPY_NOOP.
        copy_texture_region_x(list_ptr, &*a_sub2, 0, 0, 0, &*a_sub2, std::ptr::null());
        copy_texture_region_x(list_ptr, &*a_sub2, 16, 32, 0, &*a_sub2, &src_box);
        assert!(take_calls().is_empty(), "identity self-subresource copy must be skipped");
        assert_eq!(SELF_COPY_NOOP.load(Ordering::Relaxed) - noop_before, 2);
        assert_eq!(SELF_COPY_SHIFTED.load(Ordering::Relaxed) - shifted_before, 0);

        // Shifted same-subresource CopyTextureRegion (both null box at (8,0,0) and box
        // (16,32,0..64,96,1) at (0,0,0)) forwards to native PC CopyTextureRegion and
        // increments SELF_COPY_SHIFTED.
        copy_texture_region_x(list_ptr, &*a_sub2, 8, 0, 0, &*a_sub2, std::ptr::null());
        copy_texture_region_x(list_ptr, &*a_sub2, 0, 0, 0, &*a_sub2, &src_box);
        assert_eq!(
            take_calls(),
            vec![
                GuardCall::CopyTex(tex_a, 2, [8, 0, 0], tex_a, 2, None),
                GuardCall::CopyTex(tex_a, 2, [0, 0, 0], tex_a, 2, Some([16, 32, 0, 64, 96, 1])),
            ],
            "shifted same-subresource copy must forward to native CopyTextureRegion"
        );
        assert_eq!(SELF_COPY_NOOP.load(Ordering::Relaxed) - noop_before, 2);
        assert_eq!(SELF_COPY_SHIFTED.load(Ordering::Relaxed) - shifted_before, 2);

        // Distinct subresources, distinct resources, and placed-footprint copies forward
        // without touching either self-copy counter.
        copy_texture_region_x(list_ptr, &*a_sub2, 0, 0, 0, &*a_sub3, std::ptr::null());
        copy_texture_region_x(list_ptr, &*a_sub2, 0, 0, 0, &*b_sub2, std::ptr::null());
        copy_texture_region_x(list_ptr, &*a_sub2, 0, 0, 0, &*a_placed, std::ptr::null());
        assert_eq!(
            take_calls(),
            vec![
                GuardCall::CopyTex(tex_a, 2, [0, 0, 0], tex_a, 3, None),
                GuardCall::CopyTex(tex_a, 2, [0, 0, 0], tex_b, 2, None),
                GuardCall::CopyTex(tex_a, 2, [0, 0, 0], tex_a, u32::MAX, None),
            ]
        );
        assert_eq!(SELF_COPY_NOOP.load(Ordering::Relaxed) - noop_before, 2);
        assert_eq!(SELF_COPY_SHIFTED.load(Ordering::Relaxed) - shifted_before, 2);

        // Self CopyResource is skipped; distinct resources forward.
        copy_resource_x(list_ptr, 0x3333_0000, 0x3333_0000);
        assert!(take_calls().is_empty(), "self CopyResource must be skipped");
        copy_resource_x(list_ptr, 0x3333_0000, 0x4444_0000);
        assert_eq!(take_calls(), vec![GuardCall::CopyRes(0x3333_0000, 0x4444_0000)]);

        // ClearDepthStencilView skips flags with neither DEPTH(1) nor STENCIL(2), forwards valid flags.
        clear_depth_stencil_x(list_ptr, 0x5555_0000, 0, 1.0, 0, 0, std::ptr::null());
        clear_depth_stencil_x(list_ptr, 0x5555_0000, 0x4, 1.0, 0, 0, std::ptr::null());
        assert!(take_calls().is_empty(), "DSV clear without DEPTH/STENCIL flags must be skipped");

        clear_depth_stencil_x(list_ptr, 0x5555_0000, 1, 1.0, 0, 0, std::ptr::null());
        clear_depth_stencil_x(list_ptr, 0x5555_0000, 2, 0.0, 7, 0, std::ptr::null());
        clear_depth_stencil_x(list_ptr, 0x5555_0000, 3, 0.5, 9, 0, std::ptr::null());
        assert_eq!(
            take_calls(),
            vec![
                GuardCall::ClearDsv(0x5555_0000, 1),
                GuardCall::ClearDsv(0x5555_0000, 2),
                GuardCall::ClearDsv(0x5555_0000, 3),
            ]
        );
    }
    on_release(list_key);
    unsafe { super::super::super::alloc_pool::forget(0x200) };
}

#[test]
fn topology_dedup_rect_list_and_lifecycle_invalidation() {
    #[repr(C)]
    struct FakeTopoList {
        vt: *const usize,
        calls: Mutex<Vec<u32>>,
    }

    unsafe extern "system" fn fake_get_type(_this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE_DIRECT
    }
    unsafe extern "system" fn fake_reset_ok(_this: *mut c_void, _alloc: usize, _pso: usize) -> i32 {
        0
    }
    unsafe extern "system" fn fake_topology(this: *mut c_void, t: u32) {
        (*(this as *const FakeTopoList)).calls.lock().unwrap().push(t);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = fake_get_type as usize;
    orig_vt[PC_RESET] = fake_reset_ok as usize;
    orig_vt[PC_IA_SET_PRIMITIVE_TOPOLOGY] = fake_topology as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeTopoList {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        calls: Mutex::new(Vec::new()),
    });
    let list_ptr = &*fake as *const FakeTopoList as *mut c_void;
    let list_key = list_ptr as usize;
    let alloc_a = 0x5533_0001usize;
    let alloc_b = 0x5533_0002usize;
    let take_calls = || std::mem::take(&mut *fake.calls.lock().unwrap());

    unsafe {
        on_create(list_ptr, alloc_a, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        // 1. Topology dedup + RECT_LIST shares PC TRIANGLELIST(4) while still updating rect_list.
        ia_set_topology_x(list_ptr, 4);
        ia_set_topology_x(list_ptr, 4);
        ia_set_topology_x(list_ptr, RECT_LIST);
        let mut rect_flag = false;
        with_bindings(list_ptr, |b| rect_flag = b.rect_list);
        assert!(rect_flag, "RECT_LIST must set rect_list even when PC topology is already TRIANGLELIST");
        ia_set_topology_x(list_ptr, 4);
        with_bindings(list_ptr, |b| rect_flag = b.rect_list);
        assert!(!rect_flag, "switching from RECT_LIST back to TRIANGLELIST must clear rect_list");
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        apply_topology(list_ptr, 5);
        assert_eq!(take_calls(), vec![4, 5]);

        // 2. ClearState invalidates DEDUP_TOPOLOGY.
        on_clear_state(list_ptr, 0);
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_calls(), vec![5], "on_clear_state must invalidate DEDUP_TOPOLOGY");

        // 3. PC Reset invalidates DEDUP_TOPOLOGY.
        on_pc_reset(list_ptr, 0);
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_calls(), vec![5], "on_pc_reset must invalidate DEDUP_TOPOLOGY");

        // 4. ExecuteBundle invalidates fixed_dedup_valid (including DEDUP_TOPOLOGY) while keeping
        //    heaps and cached bindings intact for KickoffX restoration.
        with_bindings(list_ptr, |b| b.heaps = vec![0xABCD_0000]);
        on_execute_bundle(list_key, 0xDEAD_9999);
        LISTS.with_if_present(list_key, |s| {
            assert_eq!(s.bindings.fixed_dedup_valid, 0);
            assert_eq!(s.bindings.heaps, vec![0xABCD_0000]);
            assert_eq!(s.bindings.topology, Some(5));
        }).unwrap();
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_calls(), vec![5], "on_execute_bundle must invalidate DEDUP_TOPOLOGY");

        // 5. clear_segment_state invalidates DEDUP_TOPOLOGY.
        clear_segment_state(list_key);
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_calls(), vec![5], "clear_segment_state must invalidate DEDUP_TOPOLOGY");

        // 6. reset_pc_inner invalidates DEDUP_TOPOLOGY.
        assert_eq!(reset_pc_inner(list_ptr, alloc_b, 0), 0);
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_calls(), vec![5], "reset_pc_inner must invalidate DEDUP_TOPOLOGY");

        // 7. restore_bindings re-emits cached topology intact.
        let snapshot = {
            let mut b_copy = Bindings::default();
            with_bindings(list_ptr, |b| {
                b.heaps.clear();
                b_copy = b.clone();
            });
            b_copy
        };
        restore_bindings(list_ptr, &snapshot, D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(take_calls(), vec![5], "restore_bindings must re-emit cached topology");
    }

    on_release(list_key);
    super::super::super::bind::remove_state_for_test(list_ptr);
    super::super::super::alloc_pool::forget_list(list_key);
    unsafe {
        super::super::super::alloc_pool::forget(alloc_a);
        super::super::super::alloc_pool::forget(alloc_b);
    }
}

#[test]
fn d24_convert_helper_draw_invalidates_topology_dedup_and_bundle_triangle_list() {
    #[repr(C)]
    struct FakeTopoD24List {
        vt: *const usize,
        events: Mutex<Vec<u32>>,
        rt_calls: AtomicUsize,
    }

    unsafe extern "system" fn fake_topology(this: *mut c_void, t: u32) {
        (*(this as *const FakeTopoD24List)).events.lock().unwrap().push(t);
    }

    unsafe extern "system" fn fake_render_targets(
        this: *mut c_void,
        _n: u32,
        _rts: *const usize,
        _single: i32,
        _dsv: *const usize,
    ) {
        (*(this as *const FakeTopoD24List)).rt_calls.fetch_add(1, Ordering::Relaxed);
    }

    let mut orig_vt = [0usize; 64];
    orig_vt[PC_IA_SET_PRIMITIVE_TOPOLOGY] = fake_topology as usize;
    orig_vt[PC_OM_SET_RENDER_TARGETS] = fake_render_targets as usize;
    let mut ext_vt = [0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);

    let fake = Box::new(FakeTopoD24List {
        vt: unsafe { ext_vt.as_ptr().add(1) },
        events: Mutex::new(Vec::new()),
        rt_calls: AtomicUsize::new(0),
    });
    let list_ptr = &*fake as *const FakeTopoD24List as *mut c_void;
    let list_key = list_ptr as usize;
    let alloc = 0x5544_0001usize;
    let take_events = || std::mem::take(&mut *fake.events.lock().unwrap());

    unsafe {
        on_create(list_ptr, alloc, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        // 1. Title sets TRIANGLESTRIP (5), repeat dedups; helper draws with native
        //    TRIANGLELIST (4) and restores via restore_after_d24_convert.
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(take_events(), vec![5], "identical topology must deduplicate");

        pc::<unsafe extern "system" fn(*mut c_void, u32)>(list_ptr, PC_IA_SET_PRIMITIVE_TOPOLOGY)(list_ptr, 4);
        restore_after_d24_convert(list_ptr, false, true);

        LISTS.with_if_present(list_key, |s| {
            assert_eq!(
                s.bindings.fixed_dedup_valid & DEDUP_TOPOLOGY,
                0,
                "restore_after_d24_convert must clear DEDUP_TOPOLOGY"
            );
        }).unwrap();
        assert_eq!(
            take_events(),
            vec![4, 5],
            "helper native set_topo(4) followed by restore_after_d24_convert must restore title topology 5"
        );
        assert_eq!(fake.rt_calls.load(Ordering::Relaxed), 1);

        // Title's next identical ia_set_topology_x(5) must forward to native vtable, then dedup.
        ia_set_topology_x(list_ptr, 5);
        ia_set_topology_x(list_ptr, 5);
        assert_eq!(
            take_events(),
            vec![5],
            "first identical topology after restore_after_d24_convert must forward, repeat must dedup"
        );

        // 2. Unprimed list (no prior title topology) after helper native set_topo(4) + restore:
        //    title's first ia_set_topology_x(4) must still forward to native vtable.
        on_pc_reset(list_ptr, 0);
        pc::<unsafe extern "system" fn(*mut c_void, u32)>(list_ptr, PC_IA_SET_PRIMITIVE_TOPOLOGY)(list_ptr, 4);
        restore_after_d24_convert(list_ptr, false, true);
        assert_eq!(take_events(), vec![4], "unprimed list must not emit a restore topology call");
        ia_set_topology_x(list_ptr, 4);
        ia_set_topology_x(list_ptr, 4);
        assert_eq!(
            take_events(),
            vec![4],
            "title topology after unprimed helper draw must forward once, then dedup"
        );

        // 3. Post-ExecuteBundle with_triangle_list safety: after ia_set_topology_x(4) and
        //    on_execute_bundle, cached topology is still Some(4) but DEDUP_TOPOLOGY is cleared,
        //    so with_triangle_list must re-emit TRIANGLELIST (4) before the draw.
        ia_set_topology_x(list_ptr, 4);
        assert!(take_events().is_empty(), "topology 4 is already valid and deduplicated");
        with_triangle_list(list_ptr, || fake.events.lock().unwrap().push(1000));
        assert_eq!(
            take_events(),
            vec![1000],
            "valid cached TRIANGLELIST must skip redundant set_topo before draw"
        );

        on_execute_bundle(list_key, 0xDEAD_8888);
        LISTS.with_if_present(list_key, |s| {
            assert_eq!(s.bindings.topology, Some(4));
            assert_eq!(s.bindings.fixed_dedup_valid & DEDUP_TOPOLOGY, 0);
        }).unwrap();
        with_triangle_list(list_ptr, || fake.events.lock().unwrap().push(1000));
        assert_eq!(
            take_events(),
            vec![4, 1000],
            "post-bundle with_triangle_list must re-emit TRIANGLELIST (4) when DEDUP_TOPOLOGY is clear"
        );
    }

    on_release(list_key);
    super::super::super::bind::remove_state_for_test(list_ptr);
    super::super::super::alloc_pool::forget_list(list_key);
    unsafe {
        super::super::super::alloc_pool::forget(alloc);
    }
}

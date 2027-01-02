use super::*;

/// CPU-only. Simulate the first producer failing Close after prepare_deferred_segment has
/// installed the allocator, with no later split to create a replacement before the submit.
#[test]
fn failed_split_move_preserves_primary_deferred_owner() {
    // Only AddRef and Release are exercised. Each COM reference owns one strong Arc.
    #[repr(C)]
    struct Allocator {
        vtable: &'static [unsafe extern "system" fn(*mut c_void) -> u32; 3],
    }
    unsafe extern "system" fn unexpected(_: *mut c_void) -> u32 { std::process::abort() }
    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        let owner = ManuallyDrop::new(Arc::from_raw(this.cast::<Allocator>()));
        Arc::increment_strong_count(this.cast::<Allocator>());
        Arc::strong_count(&owner) as u32
    }
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        let owner = Arc::from_raw(this.cast::<Allocator>());
        (Arc::strong_count(&owner) - 1) as u32
    }
    let tracker = Arc::new(Allocator { vtable: &[unexpected, add_ref, release] });
    let raw = Arc::into_raw(tracker.clone()).cast_mut().cast::<c_void>();
    let owner = unsafe { ID3D12CommandAllocator::from_raw(raw) };
    let keys = [0usize; 2];
    let primary = std::ptr::addr_of!(keys[0]) as usize;
    let stand = std::ptr::addr_of!(keys[1]) as usize;
    let ty = Some(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    LISTS.with(primary, |s| {
        s.list_type = ty;
        s.own_alloc = Some(owner);
        s.allocator = 19;
        s.push_write64_signal(41, 5);
    });

    super::super::move_list_state_for_test(primary, stand);
    // Same lookup as record_deferred. Obtain the actual states before assertions for cleanup.
    let for_submit = LISTS.with_if_present(primary, |s| s.own_alloc.clone()).flatten();
    let retained = LISTS.remove(primary);
    let mut moved = LISTS.remove(stand).expect("stand-in recording");
    let signals = moved.clear_write64_signals();
    let retained = retained.expect("the immutable primary still owns deferred work");
    assert_eq!(for_submit.as_ref().map(|a| a.as_raw()), Some(raw));
    assert_eq!(retained.list_type, ty);
    assert_eq!(retained.allocator, 0);
    assert!(retained.write64_signals.is_empty());
    assert_eq!(moved.allocator, 19);
    assert_eq!(moved.list_type, ty);
    assert_eq!(signals, vec![(41, 5)]);
    assert!(moved.own_alloc.is_none());
    drop((moved, for_submit));
    assert_eq!(Arc::strong_count(&tracker), 2, "recycling the stand-in keeps the owner alive");
    drop(retained);
    assert_eq!(Arc::strong_count(&tracker), 1, "primary teardown releases its only reference");
}

#[test]
fn failed_split_move_removes_source_without_deferred_owner() {
    let keys = [0usize; 2];
    let source = std::ptr::addr_of!(keys[0]) as usize;
    let stand = std::ptr::addr_of!(keys[1]) as usize;
    LISTS.with(source, |s| s.allocator = 27);
    super::super::move_list_state_for_test(source, stand);
    let old = LISTS.remove(source);
    let moved = LISTS.remove(stand).expect("stand-in recording");
    assert!(old.is_none());
    assert_eq!(moved.allocator, 27);
    assert!(moved.own_alloc.is_none());
}

/// A direct list of a title wrapper, its queue and allocator, and a readback buffer for
/// `mark` (Err: why the test cannot run here).
unsafe fn split_close_rig() -> Result<(ID3D12Device, ID3D12CommandQueue, ID3D12CommandAllocator, *mut c_void, *mut c_void, ID3D12Resource), &'static str> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let dev = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0).map_err(|_| "no GPU")?;
    if !close_refuses_open_query(&dev) {
        return Err("Close does not refuse an open pipeline-statistics query");
    }
    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
    let a = alloc.as_raw() as usize;
    let primary = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, ty, &alloc, None).unwrap().into_raw();
    real::adopt(primary, real::Kind::CommandList);
    on_create(primary, a, 0, ty);
    super::super::super::bind::reset(primary, a, 0);
    let w = super::super::super::title_list::wrap(primary);
    let mut rb: Option<ID3D12Resource> = None;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
    Ok((dev, q, alloc, primary, w, rb.unwrap()))
}

/// Whether the runtime refuses to Close a list of its own with a query begun as `refuse_close`
/// does (vkd3d-proton under Wine records it and closes the list: #2622).
unsafe fn close_refuses_open_query(dev: &ID3D12Device) -> bool {
    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
    let mut heap: Option<ID3D12QueryHeap> = None;
    dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Count: 1, NodeMask: 0 }, &mut heap).unwrap();
    list.BeginQuery(heap.as_ref().unwrap(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    list.Close().is_err()
}

/// The PC lists `w`'s submit runs.
fn segments_of(w: *mut c_void) -> Vec<*mut c_void> {
    let mut s = Vec::new();
    assert!(super::super::super::title_list::push_segments(w, &mut s));
    s
}

/// Writes `value` at `at` of `rb` on the GPU, recorded on `list`.
unsafe fn mark(list: *mut c_void, rb: &ID3D12Resource, at: u64, value: u32) {
    type F = unsafe extern "system" fn(*mut c_void, u32, *const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER, *const D3D12_WRITEBUFFERIMMEDIATE_MODE);
    let p = D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: rb.GetGPUVirtualAddress() + at, Value: value };
    pc::<F>(list, PC_WRITE_BUFFER_IMMEDIATE)(list, 1, &p, &D3D12_WRITEBUFFERIMMEDIATE_MODE_DEFAULT);
}

/// Submits `segs` on `q` as the title's ExecuteCommandLists does and waits for the GPU: false
/// when the device was removed.
unsafe fn submit_segments(dev: &ID3D12Device, q: &ID3D12CommandQueue, segs: &[*mut c_void]) -> bool {
    execute_with_waits_on(q.as_raw(), segs, |chunk| {
        type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        let exec: ExecFn = std::mem::transmute(*(*(q.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
        exec(q.as_raw(), chunk.len() as u32, chunk.as_ptr());
        signal_write64_fences(q.as_raw(), chunk);
    });
    let Ok(done) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { return false };
    q.Signal(&done, 1).is_ok() && crate::gpu::fence::wait(&done, 1, dev, None, 5000).is_ok() && dev.GetDeviceRemovedReason().is_ok()
}

/// Makes the native Close of `list` fail, as a recording the runtime refuses does: a pipeline
/// statistics query begun and not ended (UCL ends only occlusion queries at a split).
unsafe fn refuse_close(dev: &ID3D12Device, list: *mut c_void) -> ID3D12QueryHeap {
    let mut heap: Option<ID3D12QueryHeap> = None;
    dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, Count: 1, NodeMask: 0 }, &mut heap).unwrap();
    let heap = heap.unwrap();
    pc::<QueryFn>(list, PC_BEGIN_QUERY)(list, heap.as_raw() as usize, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    heap
}

/// A mid-list split whose Close fails leaves only that list out: a closed list takes its
/// place with its Write64 signal, the recording goes on in the next segment and reaches the
/// GPU, and the title's next Reset records on another list, since the failed one cannot be
/// Reset. Before, the whole recording failed closed until the next Reset.
#[test]
fn a_split_whose_close_fails_leaves_that_list_out_and_goes_on() {
    unsafe {
        let (dev, q, alloc, primary, w, rb) = match split_close_rig() {
            Ok(rig) => rig,
            Err(reason) => return crate::gpu::recomp::runner::skip_test(reason),
        };
        let slot = |i: usize| *(*(w as *const *const usize)).add(i);
        let close: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(slot(9));
        let reset: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(slot(10));
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        let cells = Box::new([AtomicU64::new(0), AtomicU64::new(1)]);
        let va = |i: usize| &cells[i] as *const AtomicU64 as u64;
        let ge = D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32;

        mark(primary, &rb, 0, 0x1111);
        let _heap = refuse_close(&dev, primary);
        note_write64_recorded(primary, va(0), 1);
        wait64_x(primary, va(1), ge, 1, 0, 0);
        let segs = segments_of(w);
        assert_eq!(segs.len(), 2, "the split went on");
        assert!(!segs.contains(&primary), "the list whose Close failed is not submitted");
        mark(segs[1], &rb, 4, 0x2733);
        assert_eq!(close(w), 0, "the title's Close finds its list recording");

        assert!(submit_segments(&dev, &q, &segments_of(w)), "the device stays");
        let mut p = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).unwrap();
        let got = [*(p as *const u32), *(p as *const u32).add(1)];
        rb.Unmap(0, None);
        assert_eq!(got, [0, 0x2733], "what was recorded after the split ran on the GPU");
        let submitted = SYNC_GRAPH.lock().unwrap().as_ref().unwrap().cells.get(&va(0)).map(|c| c.submitted_max);
        assert_eq!(submitted, Some(1), "the failed list's Write64 was signalled in its place");

        // the next recording: the primary cannot be Reset, another list records
        assert_eq!(reset(w, alloc.as_raw() as usize, 0), 0);
        let segs = segments_of(w);
        assert_eq!(segs.len(), 1);
        assert_ne!(segs[0], primary);
        mark(segs[0], &rb, 8, 0x3344);
        assert_eq!(close(w), 0);
        assert!(submit_segments(&dev, &q, &segments_of(w)), "the device stays");

        assert_eq!(release(w), 0);
        if let Some(g) = SYNC_GRAPH.lock().unwrap().as_mut() {
            for i in 0..2 {
                g.cells.remove(&va(i));
            }
        };
    }
}

/// A mid-list split whose Close fails where no list can be recorded empty in its place fails
/// the whole recording closed, as before: only the closed standby is left to submit, not the
/// failed list. (Not submitted here: on an RTX 2070 SUPER, main's standby, made closed and
/// never recorded, removed the device when submitted, which ends the whole test binary.)
#[test]
fn a_split_whose_close_fails_with_no_list_in_its_place_fails_the_recording_closed() {
    unsafe {
        let (dev, _q, _alloc, primary, w, _rb) = match split_close_rig() {
            Ok(rig) => rig,
            Err(reason) => return crate::gpu::recomp::runner::skip_test(reason),
        };
        let slot = |i: usize| *(*(w as *const *const usize)).add(i);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        let cells = Box::new([AtomicU64::new(0), AtomicU64::new(1)]);
        let va = |i: usize| &cells[i] as *const AtomicU64 as u64;
        let ge = D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32;

        let _heap = refuse_close(&dev, primary);
        note_write64_recorded(primary, va(0), 1);
        RECORD_EMPTY_FAILS.with(|f| f.set(true));
        wait64_x(primary, va(1), ge, 1, 0, 0);
        RECORD_EMPTY_FAILS.with(|f| f.set(false));
        let segs = segments_of(w);
        assert_eq!(segs.len(), 1, "only the closed standby is submitted");
        assert_ne!(segs[0], primary, "the list whose Close failed is not submitted");
        assert_eq!(release(w), 0);
        if let Some(g) = SYNC_GRAPH.lock().unwrap().as_mut() {
            for i in 0..2 {
                g.cells.remove(&va(i));
            }
        };
    }
}

#[test]
fn failed_cpu_wait_split_never_reuses_the_producer_segment() {
    let producer = 0x7ffe_1801usize as *mut c_void;
    let continuation = 0x7ffe_1802usize as *mut c_void;
    assert_eq!(wait_target_after_split(producer, WaitPlacement::SplitAfterCpuWrite, Some(continuation)), Some(continuation));
    assert_eq!(wait_target_after_split(producer, WaitPlacement::SplitAfterCpuWrite, None), None);
    assert_eq!(
        wait_target_after_split(producer, WaitPlacement::SplitAfterWrite64, None),
        Some(producer),
        "keep the existing Write64 fallback"
    );
}

#[test]
fn cpu_producer_completion_precedes_the_continuation_wait() {
    let producer = 0x7ffe_2801usize as *mut c_void;
    let continuation = 0x7ffe_2802usize as *mut c_void;
    let cell = Box::new(AtomicU64::new(1));
    let va = &*cell as *const AtomicU64 as u64;
    {
        let mut first = ListState::default();
        first.note_write(WriteProducer::CpuAfterSegment, va, 8);
        first.texture_transitions.push(super::super::super::title_textures::Transition {
            res: 0x8100,
            generation: 1,
            subresource: 0,
            after: D3D12_RESOURCE_STATE_COPY_SOURCE,
        });
        LISTS.replace(producer as usize, first);
        LISTS.replace(
            continuation as usize,
            ListState {
                pending_waits: vec![PendingWait {
                    va,
                    width: 8,
                    comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
                    value: 1,
                    mask: u64::MAX,
                    after_write64: false,
                }],
                texture_transitions: vec![super::super::super::title_textures::Transition {
                    res: 0x8200,
                    generation: 1,
                    subresource: 0,
                    after: D3D12_RESOURCE_STATE_COPY_DEST,
                }],
                ..Default::default()
            },
        );
    }
    let plan = SubmissionPlan::capture(&[producer, continuation]);
    LISTS.remove(producer as usize);
    LISTS.remove(continuation as usize);
    assert!(plan.effects[0].producer_overlaps(WriteProducer::CpuAfterSegment, va, 8));
    assert!(!plan.effects[1].producer_overlaps(WriteProducer::CpuAfterSegment, va, 8));
    assert_eq!(plan.waits_after_cpu_write, vec![false, true]);
    assert!(plan.chunk_needs_cpu_completion(0, 1, &[]));
    assert!(!plan.chunk_needs_cpu_completion(1, 2, &[]));
    let unrelated = PendingWait { va: va + 8, width: 8, comparison: 7, value: 1, mask: u64::MAX, after_write64: false };
    assert!(!SubmissionPlan {
        lists: vec![producer],
        effects: vec![plan.effects[0].clone()],
        traces: Vec::new(),
        waits_after_cpu_write: Vec::new(),
        has_waits: false,
    }
    .chunk_needs_cpu_completion(0, 1, &[unrelated]));

    let completed = Arc::new(AtomicBool::new(false));
    let mut chunks = Vec::new();
    let mut transition_chunks = Vec::new();
    unsafe {
        let leftovers = execute_submission_plan_with_completions(std::ptr::null_mut(), &plan, &[], |_, _, _| (), |chunk| {
            let lists = chunk.lists().to_vec();
            chunks.push(lists.clone());
            transition_chunks.push(chunk.effects.iter().flat_map(|e| &e.texture_transitions).map(|t| t.res).collect::<Vec<_>>());
            if lists == vec![producer] {
                assert!(chunk.needs_cpu_completion());
                let (receipt, done) = super::super::super::cpu_writes::completion_pair_for_test();
                let completed = completed.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(20));
                    completed.store(true, Ordering::Release);
                    let _ = done.send(());
                });
                (true, Some(receipt))
            } else {
                assert!(!chunk.needs_cpu_completion());
                assert!(completed.load(Ordering::Acquire), "the CPU producer must complete before the wait segment is submitted");
                (true, None)
            }
        }).0;
        assert!(leftovers.is_empty());
    }
    assert_eq!(chunks, vec![vec![producer], vec![continuation]]);
    assert_eq!(transition_chunks, vec![vec![0x8100], vec![0x8200]], "wait splitting keeps transition effects with their physical segment");

    let mut callbacks = 0;
    let completed_all = unsafe {
        execute_submission_plan_with_completions(std::ptr::null_mut(), &plan, &[], |_, _, _| (), |_| {
            callbacks += 1;
            (false, None)
        })
        .1
    };
    assert!(!completed_all);
    assert_eq!(callbacks, 1, "a failed first chunk suppresses later waits and submissions");
}

#[test]
fn segment_reasons_keep_the_existing_segment_costs() {
    assert_eq!(SegmentReason::WaitAfterWrite64.extra_segments(), 1);
    assert_eq!(SegmentReason::WaitAfterCpuWrite.extra_segments(), 1);
    let deferred = SegmentReason::DeferredDispatch(Deferred::Dispatch(1, 2, 3, 0x8020));
    let SegmentReason::DeferredDispatch(Deferred::Dispatch(x, y, z, flags)) = &deferred else { unreachable!() };
    assert_eq!((*x, *y, *z, *flags), (1, 2, 3, 0x8020), "deferred replay retains DispatchX flags");
    assert_eq!(deferred.extra_segments(), 2);
}

#[test]
fn bounded_wait_skips_defer_and_unbounded_demand_precedes_split() {
    let demanded = std::cell::Cell::new(0);
    let mut splits = 0;
    assert!(!defer_pipeline_wait(true, || demanded.set(demanded.get() + 1), || { splits += 1; true }));
    assert_eq!(demanded.get(), 0);
    assert_eq!(splits, 0);
    assert!(defer_pipeline_wait(false, || demanded.set(demanded.get() + 1), || {
        assert_eq!(demanded.get(), 1, "pipeline demand must be visible before split preparation");
        splits += 1;
        true
    }));
    assert_eq!(demanded.get(), 1);
    assert_eq!(splits, 1, "the default still defers to the submit");
    assert!(!exact_restoration_waits_bounded(true),
        "UCL_PSO_WAIT_MS must not turn mandatory exact restoration into a skipped dispatch");
}

#[test]
fn failed_split_preflight_does_not_consume_recording_state() {
    let query = (0x7000, 2);
    let mut state = ListState { pred_in_state: true, ..Default::default() };
    assert!(state.occlusion.begin(query, D3D12_QUERY_TYPE_OCCLUSION).is_none());
    assert!(SplitCarry::capture(&state).is_none());
    assert!(state.pred_in_state);
    assert!(state.occlusion.active.is_some());
    assert!(state.occlusion.ended_early.is_empty());
}

#[test]
fn reserved_closed_standby_cannot_kickoff_stale_recording_state() {
    let list = 0x7ffe_2a01usize;
    let wait = PendingWait { va: 0x4000, width: 8, comparison: 7, value: 1, mask: u64::MAX, after_write64: false };
    let mut state = ListState {
        allocator: 0xa110,
        list_type: Some(D3D12_COMMAND_LIST_TYPE_COMPUTE),
        pending_waits: vec![wait],
        texture_writes: vec![super::super::super::title_textures::GpuWrite { res: 0x4800, generation: 2, subresource: 0, level_pages_only: false, overwrites_whole: false }],
        cpu_writes: vec![super::super::super::cpu_writes::Write::Immediate(0x5000, vec![1])],
        ..Default::default()
    };
    state.segment_write_producers.insert(WriteProducer::CpuAfterSegment, 0x5000, 4);
    LISTS.replace(list, state);

    note_reserved_closed(list, D3D12_COMMAND_LIST_TYPE_DIRECT);

    LISTS.with_if_present(list, |state| {
        assert_eq!(state.allocator, 0, "KickoffX must take its allocator-unknown no-op path");
        assert_eq!(state.list_type, Some(D3D12_COMMAND_LIST_TYPE_DIRECT));
        assert!(state.pending_waits.is_empty() && state.texture_writes.is_empty() && state.cpu_writes.is_empty() && state.segment_write_producers.is_empty());
    }).unwrap();
    LISTS.remove(list);
}

#[test]
fn close_failure_keeps_effects_and_query_bookkeeping_on_the_producer() {
    let query = (0x7100, 3);
    let wait = PendingWait { va: 0xd440, width: 8, comparison: 7, value: 5, mask: u64::MAX, after_write64: false };
    let mut state = ListState { allocator: 0xa110, pending_waits: vec![wait], ..Default::default() };
    state.written_ranges.insert(WriteProducer::CpuAfterSegment, 0x3000, 8);
    assert!(state.occlusion.begin(query, D3D12_QUERY_TYPE_OCCLUSION).is_none());
    let carry = SplitCarry::capture(&state).unwrap();
    carry.commit_state(&mut state);
    assert!(state.occlusion.active.is_none());
    assert_eq!(state.occlusion.ended_early, vec![query]);
    assert_eq!(state.pending_waits.len(), 1);
    assert!(state.written_ranges.overlaps(WriteProducer::CpuAfterSegment, 0x3000, 8));
}

#[test]
fn wrapper_kickoff_defers_effect_consumption_until_close_succeeds() {
    let wait = PendingWait { va: 0x4000, width: 8, comparison: 7, value: 1, mask: u64::MAX, after_write64: false };
    let mut state = ListState {
        pending_waits: vec![wait],
        texture_writes: vec![super::super::super::title_textures::GpuWrite { res: 0x4800, generation: 3, subresource: 1, level_pages_only: false, overwrites_whole: false }],
        cpu_writes: vec![super::super::super::cpu_writes::Write::Immediate(0x5000, vec![1])],
        ..Default::default()
    };
    state.note_write(WriteProducer::CpuAfterSegment, 0x5000, 4);

    assert!(take_kickoff_effects_before_close(&mut state, true).is_none());
    assert_eq!(state.pending_waits, vec![wait]);
    assert_eq!(state.texture_writes.len(), 1);
    assert_eq!(state.cpu_writes.len(), 1);
    assert!(state.written_ranges.overlaps(WriteProducer::CpuAfterSegment, 0x5000, 4));
    assert!(state.segment_write_producers.overlaps(WriteProducer::CpuAfterSegment, 0x5000, 4));

    let effects = take_kickoff_effects_before_close(&mut state, false).unwrap();
    assert_eq!(effects.waits, vec![wait]);
    assert_eq!(effects.texture_writes.len(), 1);
    assert_eq!(effects.cpu_writes.len(), 1);
    assert!(state.pending_waits.is_empty() && state.texture_writes.is_empty() && state.cpu_writes.is_empty());
    assert!(state.written_ranges.is_empty() && state.segment_write_producers.is_empty());
}

#[test]
fn kickoff_standby_ownership_settles_only_after_target_reset() {
    use std::cell::Cell;
    let returned = Cell::new(None);
    let failed = Cell::new(None);
    settle_kickoff_standby(
        Some((0x7100usize, 0x7200usize)),
        true,
        |w, s| returned.set(Some((w, s))),
        |w, s, producer_broken| failed.set(Some((w, s, producer_broken))),
    );
    assert_eq!(returned.get(), Some((0x7100, 0x7200)));
    assert_eq!(failed.get(), None);

    returned.set(None);
    settle_kickoff_standby(
        Some((0x7300usize, 0x7400usize)),
        false,
        |w, s| returned.set(Some((w, s))),
        |w, s, producer_broken| failed.set(Some((w, s, producer_broken))),
    );
    assert_eq!(returned.get(), None);
    assert_eq!(failed.get(), Some((0x7300, 0x7400, false)));

    failed.set(None);
    settle_kickoff_standby(
        None::<(usize, usize)>,
        false,
        |w, s| returned.set(Some((w, s))),
        |w, s, producer_broken| failed.set(Some((w, s, producer_broken))),
    );
    assert_eq!(returned.get(), None);
    assert_eq!(failed.get(), None);
}

#[test]
fn split_carry_recreates_the_continuation_state() {
    let query = (0x7100, 3);
    let earlier_query = (0x7000, 2);
    let mut state = ListState {
        allocator: 0xa110,
        list_type: Some(D3D12_COMMAND_LIST_TYPE_DIRECT),
        last_queue: Some(0x9000),
        bound_pso: 0xb220,
        depth_bias: Some(DepthBias::new(-2.5, 0.25, 4.0)),
        native_bias: DepthBias::new(-1.0, 1.0, 1.0),
        pso_dirty: true,
        using_fallback_pso: true,
        index_buffer: Some(D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0xc330, SizeInBytes: 24, Format: DXGI_FORMAT_R32_UINT }),
        depth_bounds: Some((0.2, 0.8)),
        pred_in_state: true,
        predication: Some(D3D12_PREDICATION_OP_NOT_EQUAL_ZERO),
        pending_waits: vec![PendingWait { va: 0xd440, width: 8, comparison: 7, value: 5, mask: u64::MAX, after_write64: false }],
        write64_signals: vec![(0xe550, 6)],
        sparse_writes: vec![(0xf660, 8)],
        texture_writes: vec![super::super::super::title_textures::GpuWrite { res: 0xf770, generation: 5, subresource: 0, level_pages_only: false, overwrites_whole: false }],
        bindings: Bindings { heaps: vec![0x1010, 0x2020], topology: Some(4), stencil: Some(9), ..Default::default() },
        ..Default::default()
    };
    state.note_write(WriteProducer::InSegmentGpu, 0x3000, 0x20);
    state.occlusion.ended_early.push(earlier_query);
    assert!(state.occlusion.begin(query, D3D12_QUERY_TYPE_OCCLUSION).is_none());

    let carry = SplitCarry::capture(&state).unwrap();
    assert!(state.pred_in_state && state.occlusion.active.is_some(), "preflight must not mutate the producer");
    assert_eq!(state.occlusion.ended_early, vec![earlier_query]);
    carry.commit_state(&mut state);
    assert!(!state.pred_in_state && state.occlusion.active.is_none());
    assert_eq!(state.occlusion.ended_early, vec![earlier_query, query]);
    state.bindings.heaps.clear();
    state.written_ranges.clear();
    let continued = carry.continuation_state(D3D12_COMMAND_LIST_TYPE_DIRECT);

    assert_eq!(carry.active_query, Some((query, D3D12_QUERY_TYPE_OCCLUSION)));
    assert_eq!(continued.allocator, 0xa110);
    assert_eq!(continued.last_queue, Some(0x9000));
    assert_eq!(continued.bound_pso, 0xb220);
    assert_eq!(continued.depth_bias, Some(DepthBias::new(-2.5, 0.25, 4.0)));
    assert_eq!(continued.native_bias, DepthBias::ZERO);
    assert!(!continued.pso_dirty && !continued.using_fallback_pso);
    assert_eq!(continued.index_buffer.as_ref().unwrap().BufferLocation, 0xc330);
    assert_eq!(continued.depth_bounds, Some((0.2, 0.8)));
    assert_eq!(continued.predication, Some(D3D12_PREDICATION_OP_NOT_EQUAL_ZERO));
    assert!(!continued.pred_in_state);
    assert_eq!(continued.occlusion.ended_early, vec![earlier_query, query]);
    assert_eq!(continued.bindings.heaps, vec![0x1010, 0x2020]);
    assert_eq!(continued.bindings.topology, Some(4));
    assert_eq!(continued.bindings.stencil, Some(9));
    assert!(continued.written_ranges.overlaps(WriteProducer::InSegmentGpu, 0x3010, 4));
    assert!(continued.segment_write_producers.is_empty(), "a continuation has not produced the carried ranges");
    assert!(continued.pending_waits.is_empty() && continued.write64_signals.is_empty() && continued.sparse_writes.is_empty() && continued.texture_writes.is_empty());
    assert!(continued.cpu_writes.is_empty() && continued.deferred.is_none() && continued.own_alloc.is_none());
    assert_eq!(state.pending_waits.len(), 1, "effects remain on the closed segment");
    assert_eq!(state.write64_signals, vec![(0xe550, 6)]);
    assert_eq!(state.sparse_writes, vec![(0xf660, 8)]);
    assert_eq!(state.texture_writes.len(), 1);
    assert!(state.segment_write_producers.overlaps(WriteProducer::InSegmentGpu, 0x3010, 4));
}

#[test]
fn execute_with_waits_splits_batches_before_unsatisfied_list() {
    // Use synthetic non-zero list pointers distinct from real COM objects.
    let l0 = 0x7000_0001usize as *mut c_void;
    let l1 = 0x7000_0002usize as *mut c_void;
    let l2 = 0x7000_0003usize as *mut c_void;
    let cell = Box::new(AtomicU32::new(0));
    let va = &*cell as *const AtomicU32 as u64;

    unsafe {
        on_create(l0, 0x100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_create(l1, 0x100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_create(l2, 0x100, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
    }
    LISTS.with_if_present(l1 as usize, |s| {
        s.push_wait(PendingWait {
            va,
            width: 4,
            comparison: D3D12_COMPARISON_FUNC_EQUAL.0 as u32,
            value: 42,
            mask: u32::MAX as u64,
            after_write64: false,
        });
    }).unwrap();

    let mut batches: Vec<Vec<usize>> = Vec::new();
    unsafe {
        execute_with_waits(&[l0, l1, l2], |chunk| {
            batches.push(chunk.iter().map(|&p| p as usize).collect());
            // Simulate l0's GPU execution satisfying l1's wait!
            if chunk.contains(&l0) {
                cell.store(42, Ordering::Release);
            }
        });
    }
    assert_eq!(batches, vec![vec![l0 as usize], vec![l1 as usize, l2 as usize]]);

    // Now that cell == 42 is already satisfied, the whole batch submits in one call.
    batches.clear();
    unsafe {
        execute_with_waits(&[l0, l1, l2], |chunk| {
            batches.push(chunk.iter().map(|&p| p as usize).collect());
        });
    }
    assert_eq!(batches, vec![vec![l0 as usize, l1 as usize, l2 as usize]]);

    on_release(l0 as usize);
    on_release(l1 as usize);
    on_release(l2 as usize);
}

/// Reproduces the exact intra-list fork-join pattern seen on retail compute queues:
///   q_compute list O_c: Write64(cell_A, frame) -> Wait64(cell_B >= frame) -> Write64(cell_C, frame)
///   q_direct  list O_d: Wait64(cell_A >= frame) -> Write64(cell_B, frame)
/// Without deferred mid-list splitting, hoisting Wait64(cell_B) ahead of Write64(cell_A) creates
/// a 2-queue deadlock cycle every frame. With deferred splitting, O_c expands into `[pc_c0, pc_c1]`,
/// completes on GPU with ZERO CPU cycle breaks, and reuses `pc_c1` from the spare pool on Reset.
#[test]
fn mid_list_write64_wait64_split_avoids_cycle_and_reuses_spares() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // This test submits raw `ExecuteCommandLists` / `Signal` on unadopted queues alongside
    // `execute_with_waits_on`, so keep wait deferral off on this thread.
    let _defer_off = super::super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();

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
        let q_comp: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let q_dir: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let a_comp: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a_dir: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let raw_c: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a_comp, None).unwrap();
        let raw_d: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a_dir, None).unwrap();
        let done_c: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done_d: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        // Transfer raw_c into `title_list::wrap` (the wrapper owns the COM ref).
        let pc_c0 = raw_c.into_raw();
        real::adopt(pc_c0, real::Kind::CommandList);
        on_create(pc_c0, a_comp.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        super::super::super::bind::reset(pc_c0, a_comp.as_raw() as usize, 0);
        let wrap_c = super::super::super::title_list::wrap(pc_c0);

        let pc_d0 = raw_d.as_raw();
        real::adopt(pc_d0, real::Kind::CommandList);
        on_create(pc_d0, a_dir.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);

        let cell_a = Box::new(AtomicU64::new(0));
        let cell_b = Box::new(AtomicU64::new(0));
        let cell_c = Box::new(AtomicU64::new(0));
        let va_a = &*cell_a as *const AtomicU64 as u64;
        let va_b = &*cell_b as *const AtomicU64 as u64;
        let va_c = &*cell_c as *const AtomicU64 as u64;

        let mut first_seg1: *mut c_void = std::ptr::null_mut();
        for frame in 1u64..=2 {
            if frame > 1 {
                a_comp.Reset().unwrap();
                a_dir.Reset().unwrap();
                // Reset through `title_list` slot #10: must switch back to `pc_c0` and keep `seg1` as spare.
                let reset_fn: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 =
                    std::mem::transmute(*(*(wrap_c as *const *const usize)).add(10));
                assert_eq!(reset_fn(wrap_c, a_comp.as_raw() as usize, 0), 0);
                assert_eq!(reset_x(pc_d0, a_dir.as_raw() as usize, 0), 0);
            }

            // Record O_d: Wait64(A >= frame) -> Write64(B, frame) -> Close (seed cell_B recorded
            // first so O_c's Wait64(B) bridges to GPU even though O_c submits before O_d).
            note_write64_recorded(pc_c0, va_a, frame);
            let mut g = SYNC_GRAPH.lock().unwrap();
            let cell_b_entry = g.get_or_insert_with(SyncGraph::default).cells.entry(va_b).or_default();
            cell_b_entry.recorded_max = cell_b_entry.recorded_max.max(frame);
            cell_b_entry.recorded_list_type = Some(D3D12_COMMAND_LIST_TYPE_DIRECT);
            drop(g);
            // Call wait64_x on the active PC segment (`pc_c0`); it looks up `wrap_c`, splits into
            // `[pc_c0, seg1]`, and switches `wrap_c`'s `F_BACKING` to `seg1`.
            wait64_x(pc_c0, va_b, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, frame, 0, 0);

            // Verify the split created/reused a second segment.
            let mut segs_c = Vec::new();
            assert!(super::super::super::title_list::push_segments(wrap_c, &mut segs_c));
            assert_eq!(segs_c.len(), 2, "frame {frame}: mid-list Wait64 after Write64 must split into 2 segments");
            assert_eq!(segs_c[0], pc_c0);
            assert_ne!(segs_c[1], pc_c0);
            if frame == 1 {
                first_seg1 = segs_c[1];
            } else {
                assert_eq!(segs_c[1], first_seg1, "frame 2 split must reuse spare PC command list");
            }

            // Write64(C, frame) lands on the second segment.
            note_write64_recorded(segs_c[1], va_c, frame);

            // Close O_c via title_list slot #9 (closes segs_c[1]; segs_c[0] was already closed on split).
            let close_fn: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute(*(*(wrap_c as *const *const usize)).add(9));
            assert_eq!(close_fn(wrap_c), 0, "frame {frame}: Close on split title_list failed");

            // Record O_d: Wait64(A >= frame) -> Write64(B, frame) -> Close.
            wait64_x(pc_d0, va_a, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, frame, 0, 0);
            note_write64_recorded(pc_d0, va_b, frame);
            let cl_d_raw = ID3D12GraphicsCommandList::from_raw_borrowed(&pc_d0).unwrap();
            cl_d_raw.Close().unwrap();

            // Execute O_c segments on q_comp FIRST (just like the real title!).
            execute_with_waits_on(q_comp.as_raw(), &segs_c, |chunk| {
                type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
                let exec: ExecFn = std::mem::transmute(*(*(q_comp.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
                exec(q_comp.as_raw(), chunk.len() as u32, chunk.as_ptr());
                signal_write64_fences(q_comp.as_raw(), chunk);
                if chunk.contains(&pc_c0) {
                    cell_a.store(frame, Ordering::Release);
                }
            });
            q_comp.Signal(&done_c, frame).unwrap();

            // Execute O_d on q_dir SECOND.
            let one_d = [pc_d0];
            execute_with_waits_on(q_dir.as_raw(), &one_d, |chunk| {
                type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
                let exec: ExecFn = std::mem::transmute(*(*(q_dir.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
                exec(q_dir.as_raw(), chunk.len() as u32, chunk.as_ptr());
                signal_write64_fences(q_dir.as_raw(), chunk);
                cell_b.store(frame, Ordering::Release);
            });
            q_dir.Signal(&done_d, frame).unwrap();

            crate::gpu::fence::wait(&done_c, frame, &dev, None, 2000).expect("compute queue must complete without cycle");
            crate::gpu::fence::wait(&done_d, frame, &dev, None, 2000).expect("direct queue must complete without cycle");

            // CRITICAL: verify ZERO CPU cycle breaks occurred on ANY of the 3 cells!
            let g = SYNC_GRAPH.lock().unwrap();
            let gr = g.as_ref().unwrap();
            for (name, va) in [("cell_A", va_a), ("cell_B", va_b), ("cell_C", va_c)] {
                let c = gr.cells.get(&va).unwrap();
                assert_eq!(c.cpu_signaled_max, 0, "frame {frame}: {name} must NOT trigger a CPU cycle break");
                assert_eq!(c.submitted_max, frame, "frame {frame}: {name} must reach frame {frame} on GPU");
            }
        }

        // Release wrapped list (must release primary + spare segment cleanly).
        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*(*(wrap_c as *const *const usize)).add(2));
        assert_eq!(rel_fn(wrap_c), 0);
        on_release(pc_d0 as usize);
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&va_a);
            gr.cells.remove(&va_b);
            gr.cells.remove(&va_c);
        };
    }
}

/// #1452: `KickoffX` on a split list submits its segments and moves them to the spares; the
/// GPU still runs them (held here by a queue Wait on a fence not yet signalled). The next
/// split of the recording that goes on must not record on the segment just submitted (the PC
/// forbids submitting it again before that submit is done, debug layer id 553).
#[test]
fn a_split_after_kickoff_does_not_take_the_segment_just_submitted() {
    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    // Exercise the direct GPU-in-flight KickoffX spare path where `q.Wait(&gate, 1)` holds the
    // GPU directly and `primary` is not deferred into `deferred_queue` (which would swap a standby).
    let _defer_off = super::super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        // (`KickoffX` submits through the queue's original ExecuteCommandLists)
        real::adopt(q.as_raw(), real::Kind::CommandQueue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let a = alloc.as_raw() as usize;
        let primary = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, ty, &alloc, None).unwrap().into_raw();
        real::adopt(primary, real::Kind::CommandList);
        on_create(primary, a, 0, ty);
        super::super::super::bind::reset(primary, a, 0);
        let w = super::super::super::title_list::wrap(primary);
        note_queue_for_lists(q.as_raw() as usize, &[primary]);
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // a write, then a wait on another cell, splits the list; the waited-for memory holds
        // the value already, so the waits pass on the CPU
        let cell_a = Box::new(AtomicU64::new(0));
        let cell_b = Box::new(AtomicU64::new(5));
        let (va_a, va_b) = (&*cell_a as *const AtomicU64 as u64, &*cell_b as *const AtomicU64 as u64);
        let split = |list: *mut c_void, frame: u64| {
            note_write64_recorded(list, va_a, frame);
            wait64_x(list, va_b, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, frame, 0, 0);
            let mut segs = Vec::new();
            assert!(super::super::super::title_list::push_segments(w, &mut segs));
            segs
        };

        q.Wait(&gate, 1).unwrap();
        let first = split(primary, 1);
        kickoff_x(first[first.len() - 1]);
        let second = split(primary, 2);
        gate.Signal(1).unwrap();
        q.Signal(&done, 1).unwrap();
        let ran = crate::gpu::fence::wait(&done, 1, &dev, None, 5000).is_ok();
        let removed = dev.GetDeviceRemovedReason();
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(w as *const *const usize)).add(2));
        assert_eq!(release(w), 0);
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&cpu_at(va_a));
            gr.cells.remove(&cpu_at(va_b));
        }

        assert_eq!(first.len(), 2, "the wait after the write splits the list");
        assert_eq!(first[0], primary);
        assert_eq!(second.len(), 2, "the recording after KickoffX splits again");
        assert_eq!(second[0], primary, "after KickoffX the recording goes on on the primary PC list");
        assert_ne!(second[1], first[1], "the segment KickoffX just submitted is still on the GPU");
        assert!(ran, "the queue finishes");
        assert!(removed.is_ok());
    }
}

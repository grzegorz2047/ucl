use super::*;

#[test]
fn submission_plan_preserves_segment_and_effect_order() {
    let lists = [0x7ffe_1001usize as *mut c_void, 0x7ffe_1002usize as *mut c_void, 0x7ffe_1003usize as *mut c_void];
    for (i, &list) in lists.iter().enumerate() {
        LISTS.replace(
            list as usize,
            ListState {
                write64_signals: vec![(0x1000 + i as u64, 10 + i as u64)],
                sparse_writes: vec![(0x2000 + i, 4 + i)],
                texture_writes: vec![super::super::super::title_textures::GpuWrite { res: 0x2500 + i, generation: 20 + i as u64, subresource: i as u32, level_pages_only: false, overwrites_whole: false }],
                texture_transitions: vec![super::super::super::title_textures::Transition {
                    res: 0x2600 + i,
                    generation: 30 + i as u64,
                    subresource: i as u32,
                    after: D3D12_RESOURCE_STATE_COPY_DEST,
                }],
                cpu_writes: vec![super::super::super::cpu_writes::Write::Immediate(0x3000 + i, vec![i as u32])],
                ..Default::default()
            },
        );
    }

    let plan = SubmissionPlan::capture(&lists);
    for &list in &lists {
        LISTS.remove(list as usize);
    }

    assert_eq!(plan.lists, lists);
    for (i, effects) in plan.effects.iter().enumerate() {
        assert_eq!(effects.write64_signals, vec![(0x1000 + i as u64, 10 + i as u64)]);
        assert_eq!(effects.sparse_writes, vec![(0x2000 + i, 4 + i)]);
        assert_eq!(effects.texture_writes, vec![super::super::super::title_textures::GpuWrite { res: 0x2500 + i, generation: 20 + i as u64, subresource: i as u32, level_pages_only: false, overwrites_whole: false }]);
        assert_eq!(effects.texture_transitions.iter().map(|t| t.res).collect::<Vec<_>>(), vec![0x2600 + i]);
        match effects.cpu_writes.as_slice() {
            [super::super::super::cpu_writes::Write::Immediate(va, words)] => assert_eq!((*va, words.as_slice()), (0x3000 + i, &[i as u32][..])),
            _ => panic!("unexpected CPU write snapshot"),
        }
    }
}

#[test]
fn submission_plan_keeps_shared_view_use_after_rerecord() {
    let list = 0x7ffe_1901usize as *mut c_void;
    LISTS.replace(
        list as usize,
        ListState { uses_shared_view_heap: true, ..Default::default() },
    );
    let plan = SubmissionPlan::capture(&[list]);
    LISTS.with_if_present(list as usize, |s| s.uses_shared_view_heap = false).unwrap();

    let mut captured = false;
    unsafe {
        execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| captured = chunk.uses_shared_view_heap());
    }
    assert!(captured, "the immutable plan owns the submitted recording's flag");
    LISTS.remove(list as usize);
}

#[test]
fn console_replay_registers_the_physical_list_until_release() {
    let pc = 0x7ffe_1981usize as *mut c_void;
    assert!(!has_list_state(pc as usize));
    unsafe { on_console_list_create(pc, 0xa110, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE) };
    note_shared_view_heap_use(pc);

    let plan = SubmissionPlan::capture(&[pc]);
    let mut captured = false;
    unsafe {
        execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| captured = chunk.uses_shared_view_heap());
    }
    assert!(captured, "the plan uses the physical PC list mapped at queue submission");

    on_release(pc as usize);
    assert!(!has_list_state(pc as usize), "the physical list's final Release removes its state");
}

#[test]
fn clearing_a_reused_segment_clears_shared_view_use() {
    let list = 0x7ffe_1a01usize;
    LISTS.replace(
        list,
        ListState { uses_shared_view_heap: true, ..Default::default() },
    );
    clear_segment_state(list);

    assert!(!LISTS.with_if_present(list, |s| s.uses_shared_view_heap).unwrap());
    LISTS.remove(list);
}

#[test]
fn kickoff_moves_shared_view_use_to_the_finished_segment() {
    let mut state = ListState { uses_shared_view_heap: true, ..Default::default() };
    let effects = take_kickoff_effects(&mut state);
    assert!(effects.uses_shared_view_heap);
    assert!(!state.uses_shared_view_heap, "the continuing recording starts a new segment");
    assert!(!take_kickoff_effects(&mut state).uses_shared_view_heap);
}

#[test]
fn execute_bundle_use_survives_bundle_reset() {
    let (parent, bundle) = (0x7ffe_1b01usize, 0x7ffe_1b02usize);
    let mut states = HashMap::from([
        (parent, ListState::default()),
        (bundle, ListState { uses_shared_view_heap: true, ..Default::default() }),
    ]);
    propagate_bundle_shared_view_use(&mut states, parent, bundle);
    states.get_mut(&bundle).unwrap().uses_shared_view_heap = false;
    assert!(states[&parent].uses_shared_view_heap);

    propagate_bundle_shared_view_use(&mut states, parent, bundle);
    assert!(states[&parent].uses_shared_view_heap, "executing an unused bundle cannot clear prior use");
}

#[test]
fn queue_identity_changes_when_a_raw_address_is_reused() {
    let raw = 0x7ffe_1801usize;
    on_queue_create(raw, 0x2000, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let first = queue_identity(raw).unwrap();
    on_queue_release(raw);
    on_queue_create(raw, 0x2000, D3D12_COMMAND_LIST_TYPE_DIRECT);
    let second = queue_identity(raw).unwrap();
    assert_eq!((first.raw, second.raw), (raw, raw));
    assert_ne!(first.generation, second.generation);
    on_queue_release(raw);
}

/// An adopted native queue whose very first submit arrives through `KickoffX`
/// must already appear in `present::queue_completion_snapshot` before the driver call finishes.
#[test]
fn kickoff_x_tracks_unseen_queue_before_driver_execute() {
    use std::sync::mpsc;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
            .expect("queue");
        real::adopt(queue.as_raw(), real::Kind::CommandQueue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("allocator");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("command list");
        real::adopt(list.as_raw(), real::Kind::CommandList);

        let dev_raw = dev.as_raw() as usize;
        let q_raw = queue.as_raw() as usize;
        let alloc_raw = alloc.as_raw() as usize;
        let list_raw = list.as_raw() as usize;

        on_create(list.as_raw(), alloc_raw, 0, ty);
        super::super::super::bind::reset(list.as_raw(), alloc_raw, 0);
        on_queue_create(q_raw, dev_raw, ty);
        note_queue_for_lists(q_raw, &[list.as_raw()]);

        assert!(
            !super::super::super::present::queue_completion_snapshot()
                .active
                .iter()
                .any(|q| q.as_raw() as usize == q_raw),
            "queue must not be tracked before KickoffX"
        );

        // Hold q's submit lease briefly while KickoffX runs: KickoffX tracks the queue before
        // prepare_title_submission and then waits on the lease right at the driver execute.
        let (ready_tx, ready_rx) = mpsc::channel();
        let tracked = super::super::super::queue_submit::with(q_raw, || {
            let worker = std::thread::spawn(move || {
                let _ = ready_tx.send(());
                kickoff_x(list_raw as *mut c_void);
            });
            let _ = ready_rx.recv_timeout(std::time::Duration::from_secs(10));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let mut seen = false;
            while std::time::Instant::now() < deadline {
                if super::super::super::present::queue_completion_snapshot()
                    .active
                    .iter()
                    .any(|q| q.as_raw() as usize == q_raw)
                {
                    seen = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            (seen, worker)
        });
        tracked.1.join().expect("kickoff_x worker panicked");

        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let _ = real::native_queue_signal(&queue, &fence, 1);
        let _ = crate::gpu::fence::wait(&fence, 1, &dev, None, 5000);

        drop(list);
        drop(queue);

        assert!(
            tracked.0,
            "KickoffX queue missing from queue_completion_snapshot before driver execute"
        );
    }
}

/// The common non-split, non-standby `KickoffX` native reset path must restore `uav_dirty = true`
/// on the reset list so the first `UAV(NULL)` of the next recorded segment is not erroneously
/// elided across a submission boundary.
#[test]
fn kickoff_x_native_reset_restores_uav_dirty_for_next_segment() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue = dev
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
            .expect("queue");
        real::adopt(queue.as_raw(), real::Kind::CommandQueue);
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("allocator");
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("command list");
        real::adopt(list.as_raw(), real::Kind::CommandList);

        let dev_raw = dev.as_raw() as usize;
        let q_raw = queue.as_raw() as usize;
        let alloc_raw = alloc.as_raw() as usize;
        let list_ptr = list.as_raw();

        on_create(list_ptr, alloc_raw, 0, ty);
        super::super::super::bind::reset(list_ptr, alloc_raw, 0);
        on_queue_create(q_raw, dev_raw, ty);
        note_queue_for_lists(q_raw, &[list_ptr]);

        assert!(super::super::super::bind::is_uav_dirty(list_ptr));
        uav_barrier_x(list_ptr, 0, std::ptr::null());
        assert!(
            !super::super::super::bind::is_uav_dirty(list_ptr),
            "initial UAV(NULL) must mark the current segment clean"
        );

        kickoff_x(list_ptr);
        assert!(
            super::super::super::bind::is_uav_dirty(list_ptr),
            "KickoffX native reset must restore uav_dirty=true across submission boundaries"
        );

        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let _ = real::native_queue_signal(&queue, &fence, 1);
        let _ = crate::gpu::fence::wait(&fence, 1, &dev, None, 5000);

        drop(list);
        drop(queue);
    }
}

#[test]
fn submission_plan_is_isolated_from_reset_and_rerecord() {
    let list = 0x7ffe_2001usize as *mut c_void;
    let old_wait = PendingWait { va: 0x4000, width: 8, comparison: 7, value: 4, mask: u64::MAX, after_write64: true };
    {
        let mut state = ListState {
            pending_waits: vec![old_wait],
            write64_signals: vec![(0x4000, 4)],
            sparse_writes: vec![(0x5000, 8)],
            texture_writes: vec![super::super::super::title_textures::GpuWrite { res: 0x5500, generation: 4, subresource: 2, level_pages_only: false, overwrites_whole: false }],
            texture_transitions: vec![super::super::super::title_textures::Transition {
                res: 0x5600,
                generation: 4,
                subresource: 2,
                after: D3D12_RESOURCE_STATE_COPY_SOURCE,
            }],
            cpu_writes: vec![super::super::super::cpu_writes::Write::Immediate(0x6000, vec![4])],
            ..Default::default()
        };
        state.note_write(WriteProducer::InSegmentGpu, 0x4100, 8);
        state.note_write(WriteProducer::CpuAfterSegment, 0x4200, 8);
        LISTS.replace(list as usize, state);
    }
    let plan = SubmissionPlan::capture(&[list]);

    LISTS.with_if_present(list as usize, |state| {
        state.pending_waits = vec![PendingWait { value: 9, ..old_wait }];
        state.write64_signals = vec![(0x4000, 9)];
        state.sparse_writes = vec![(0x7000, 16)];
        state.texture_writes = vec![super::super::super::title_textures::GpuWrite { res: 0x7500, generation: 9, subresource: 3, level_pages_only: false, overwrites_whole: false }];
        state.texture_transitions = vec![super::super::super::title_textures::Transition {
            res: 0x7600,
            generation: 9,
            subresource: 3,
            after: D3D12_RESOURCE_STATE_RENDER_TARGET,
        }];
        state.cpu_writes = vec![super::super::super::cpu_writes::Write::Immediate(0x8000, vec![9])];
        state.written_ranges.clear();
        state.segment_write_producers.clear();
        state.note_write(WriteProducer::CpuAfterSegment, 0x4300, 8);
    }).unwrap();

    let effects = &plan.effects[0];
    assert_eq!(effects.waits, vec![old_wait]);
    assert_eq!(effects.write64_signals, vec![(0x4000, 4)]);
    assert_eq!(effects.sparse_writes, vec![(0x5000, 8)]);
    assert_eq!(effects.texture_writes, vec![super::super::super::title_textures::GpuWrite { res: 0x5500, generation: 4, subresource: 2, level_pages_only: false, overwrites_whole: false }]);
    assert_eq!(effects.texture_transitions, vec![super::super::super::title_textures::Transition {
        res: 0x5600,
        generation: 4,
        subresource: 2,
        after: D3D12_RESOURCE_STATE_COPY_SOURCE,
    }]);
    assert!(effects.producer_overlaps(WriteProducer::InSegmentGpu, 0x4100, 8));
    assert!(effects.producer_overlaps(WriteProducer::CpuAfterSegment, 0x4200, 8));
    assert!(!effects.producer_overlaps(WriteProducer::CpuAfterSegment, 0x4300, 8));
    match effects.cpu_writes.as_slice() {
        [super::super::super::cpu_writes::Write::Immediate(va, words)] => assert_eq!((*va, words.as_slice()), (0x6000, &[4][..])),
        _ => panic!("unexpected CPU write snapshot"),
    }
    LISTS.remove(list as usize);
}

#[test]
fn submission_plan_prepares_prior_cpu_write_dependencies() {
    let lists = [0x7ffe_2401usize as *mut c_void, 0x7ffe_2402usize as *mut c_void, 0x7ffe_2403usize as *mut c_void, 0x7ffe_2404usize as *mut c_void];
    let wait = |va| PendingWait { va, width: 8, comparison: 7, value: 1, mask: u64::MAX, after_write64: false };
    let mut states: Vec<ListState> = (0..4).map(|_| ListState::default()).collect();
    states[0].note_write(WriteProducer::CpuAfterSegment, 0x1000, 8);
    states[1].pending_waits.push(wait(0x1000));
    states[2].note_write(WriteProducer::CpuAfterSegment, 0x2000, 8);
    states[2].pending_waits.push(wait(0x2000));
    states[3].pending_waits.push(wait(0x2000));
    for (&list, state) in lists.iter().zip(states) {
        LISTS.replace(list as usize, state);
    }
    let plan = SubmissionPlan::capture(&lists);
    assert_eq!(plan.waits_after_cpu_write, vec![false, true, false, true], "same-segment producers must not satisfy their own wait");
    for list in lists {
        LISTS.remove(list as usize);
    }
}

#[test]
fn empty_submission_plan_uses_the_lock_free_fast_path() {
    let lists_guard = LISTS.lock_all_shards();
    let plan = SubmissionPlan::capture(&[]);
    drop(lists_guard);
    assert!(plan.lists.is_empty() && plan.effects.is_empty() && plan.waits_after_cpu_write.is_empty() && !plan.has_waits);

    let mut submitted = 0;
    unsafe {
        execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| {
            assert!(chunk.lists().is_empty());
            submitted += 1;
        });
    }
    assert_eq!(submitted, 1);
}

#[test]
fn nonempty_no_wait_plan_loop_does_not_index_empty_dependencies() {
    let list = 0x7ffe_2601usize as *mut c_void;
    let mut plan = SubmissionPlan::capture(&[list]);
    assert!(plan.waits_after_cpu_write.is_empty());
    // Exercise the loop independently of capture's no-wait early-return flag.
    plan.has_waits = true;
    let mut submitted = Vec::new();
    unsafe {
        execute_submission_plan_on(std::ptr::null_mut(), &plan, |chunk| submitted.push(chunk.lists().to_vec()));
    }
    assert_eq!(submitted, vec![vec![list]]);
}

#[test]
fn submission_plan_captures_and_coalesces_list_and_bind_sparse_reads() {
    let list = 0x7ffe_2801usize as *mut c_void;
    let mut state = ListState::default();
    // Simulate CopyBufferRegion + ExecuteIndirect + IASetVertexBuffers reads on `ListState`.
    state.record_sparse_read(0x10_0000_0100, 0x2000);
    state.record_sparse_read(0x10_0000_2000, 0x1000);
    state.record_sparse_read(0x10_0010_0000, 0x4000);
    LISTS.replace(list as usize, state);

    // Simulate SetGraphicsRootShaderResourceView + SetComputeRootConstantBufferView on `bind::State`.
    unsafe {
        super::super::super::bind::set_graphics_root_srv(list, 0, 0x10_0020_0040);
        super::super::super::bind::set_compute_root_descriptor(list, 1, 0x10_0020_0080);
    }

    let plan = SubmissionPlan::capture(&[list]);
    let reads = plan.sparse_read_ranges();
    if super::super::super::title_textures::hot_looks_enabled() {
        assert!(reads.iter().any(|&(b, n)| b == 0x10_0000_0000 && n == 0x3000), "adjacent list reads must coalesce: {reads:#x?}");
        assert!(reads.iter().any(|&(b, n)| b == 0x10_0010_0000 && n == 0x4000), "disjoint list read preserved: {reads:#x?}");
        assert!(reads.iter().any(|&(b, n)| b <= 0x10_0020_0000 && b + n >= 0x10_0020_1000), "bind root SRV/CBV read captured: {reads:#x?}");
    }

    // Mutating/clearing after capture must not alter captured SubmissionPlan.
    LISTS.with_if_present(list as usize, |s| {
        s.clear_sparse_reads();
    });
    super::super::super::bind::forget(list);
    assert_eq!(plan.sparse_read_ranges(), reads);
    LISTS.remove(list as usize);
}

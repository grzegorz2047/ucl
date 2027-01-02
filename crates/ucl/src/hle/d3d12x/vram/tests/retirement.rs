use super::*;

#[test]
fn retire_queue_waits_for_all_queues_and_prunes_dead_queue_fences() {
    use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
    let (mut rq, unmap_f) = (RetireQueue::<u32, Arc<AtomicU64>>::new(), Arc::new(AtomicU64::new(0)));
    let mut qf: std::collections::HashMap<usize, Arc<AtomicU64>> = std::collections::HashMap::new();
    let mk = || Some(Arc::new(AtomicU64::new(0)));
    assert_eq!(rq.retire_with(vec![101], Vec::is_empty, |h| h, Some((unmap_f.clone(), 1)), Some((&[(1, 1usize), (2, 2), (3, 3)], &[])), mk, |q, f, _| { qf.entry(*q).or_insert_with(|| f.clone()); true }), RetireOutcome::Sealed);
    assert_eq!(rq.retire_with(vec![202], Vec::is_empty, |h| h, None, Some((&[(1, 1usize), (2, 2), (4, 4)], &[])), mk, |q, f, _| { qf.entry(*q).or_insert_with(|| f.clone()); true }), RetireOutcome::Sealed);
    qf[&2].store(2, Ordering::SeqCst);
    qf[&3].store(1, Ordering::SeqCst);
    unmap_f.store(1, Ordering::SeqCst);
    let live: HashSet<usize> = [1, 2].into_iter().collect();
    let (done, pruned) = rq.sweep_with(Some(&live), |f| f.load(Ordering::SeqCst));
    assert!(done.is_empty() && pruned.len() == 1 && Arc::ptr_eq(&pruned[0], &qf[&3]) && rq.fences.contains_key(&4));
    drop(pruned);
    qf[&1].store(1, Ordering::SeqCst);
    let (done, pruned) = rq.sweep_with(Some(&live), |f| f.load(Ordering::SeqCst));
    assert_eq!((done.len(), done[0].heaps.as_slice(), pruned.len()), (1, &[101][..], 0));
    assert!(Arc::strong_count(&qf[&3]) > 1, "completed batch fences must drop outside lock");
    drop(done);
    qf[&1].store(2, Ordering::SeqCst);
    qf[&4].store(1, Ordering::SeqCst);
    let (done, pruned) = rq.sweep_with(Some(&live), |f| f.load(Ordering::SeqCst));
    assert_eq!((done[0].heaps.as_slice(), pruned.len(), rq.batches.is_empty()), (&[202][..], 1, true));
    assert!(Arc::ptr_eq(&pruned[0], &qf[&4]));
    assert_eq!(rq.retire_with(vec![303], Vec::is_empty, |h| h, None, Some((&[] as &[(usize, usize)], &[])), mk, |_, _, _| true), RetireOutcome::Immediate(vec![303]));
}

#[test]
fn deferred_unmap_requires_every_queue_mark() {
    use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
    let first = Arc::new(AtomicU64::new(0));
    let second = Arc::new(AtomicU64::new(0));
    let marks = [(first.clone(), 2), (second.clone(), 1)];
    assert!(!all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)));
    first.store(2, Ordering::SeqCst);
    assert!(!all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)), "one completed queue must not release the mapping");
    second.store(1, Ordering::SeqCst);
    assert!(all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)));
}

#[test]
fn retirement_completion_poll_is_unlocked_and_new_marks_fail_closed() {
    use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
    let first = Arc::new(AtomicU64::new(1));
    let late = Arc::new(AtomicU64::new(0));
    let state = Mutex::new(RetireQueue::<u32, Arc<AtomicU64>>::new());
    {
        let mut rq = state.lock().unwrap();
        rq.fences.insert(1, (first.clone(), 1));
        rq.batches.push(RetiringBatch { heaps: vec![101], unmap_mark: None, marks: vec![(first.clone(), 1)] });
    }

    let probes = state.lock().unwrap().completion_fences();
    let mut inserted = false;
    let observed: Vec<_> = probes.into_iter().map(|fence| {
        assert!(state.try_lock().is_ok(), "completion polling held retirement state");
        if !inserted {
            inserted = true;
            state.lock().unwrap().batches.extend([
                RetiringBatch { heaps: vec![202], unmap_mark: None, marks: vec![(first.clone(), 2)] },
                RetiringBatch { heaps: vec![303], unmap_mark: None, marks: vec![(late.clone(), 1)] },
            ]);
        }
        let completed = fence.load(Ordering::SeqCst);
        (fence, completed)
    }).collect();

    let (done, pruned) = state.lock().unwrap().sweep_with(Some(&HashSet::from([1])), |fence| {
        observed_completion(&observed, fence, Arc::ptr_eq)
    });
    assert_eq!(done.iter().flat_map(|batch| &batch.heaps).copied().collect::<Vec<_>>(), [101]);
    assert!(pruned.is_empty());
    let rq = state.lock().unwrap();
    assert_eq!(rq.batches.len(), 2);
    assert_eq!(rq.batches[0].heaps, [202], "a higher requirement added during the poll must be tested against the observed value");
    assert_eq!(rq.batches[1].heaps, [303], "a new fence added during the poll had no observation and must remain retired");
}

#[test]
fn device_retirement_state_is_leased_outside_the_registry() {
    let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (first_key, second_key) = (0x7ffe_7600usize, 0x7ffe_7700usize);
    {
        let mut registry = RETIRE.lock().unwrap();
        let map = registry.get_or_insert_with(std::collections::HashMap::new);
        map.remove(&first_key);
        map.remove(&second_key);
    }

    let first = device_retire_state(first_key);
    let second = device_retire_state(second_key);
    let first_guard = first.lock().unwrap();
    assert!(RETIRE.try_lock().is_ok(), "one device's driver turn must not hold the retirement registry");
    assert!(second.try_lock().is_ok(), "one device must not serialize another device's retirement work");

    let removed = RETIRE.lock().unwrap().as_mut().unwrap().remove(&first_key).unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &removed));
    let replacement = device_retire_state(first_key);
    assert!(!std::sync::Arc::ptr_eq(&first, &replacement), "a removed device key gets a fresh state while old work retains its lease");

    drop(first_guard);
    drop(removed);
    let mut registry = RETIRE.lock().unwrap();
    registry.as_mut().unwrap().remove(&first_key);
    registry.as_mut().unwrap().remove(&second_key);
}

#[test]
fn forgetting_queue_cache_preserves_inflight_batch_marks() {
    use std::sync::{atomic::AtomicU64, Arc};
    let mut rq = RetireQueue::<u32, Arc<AtomicU64>>::new();
    assert_eq!(
        rq.retire_with(vec![101], Vec::is_empty, |h| h, None, Some((&[(7, 7usize)], &[])), || Some(Arc::new(AtomicU64::new(0))), |_, _, _| true),
        RetireOutcome::Sealed
    );
    let cached = rq.fences[&7].0.clone();
    let gone = rq.forget_queue(7).expect("cached queue fence");
    assert!(Arc::ptr_eq(&gone, &cached) && !rq.fences.contains_key(&7));
    assert_eq!(rq.batches.len(), 1);
    assert!(Arc::strong_count(&cached) >= 3, "the in-flight batch lost its own fence clone");
}

#[test]
fn gpu_retire_queue_holds_heap_until_blocked_queue_passes_mark() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
    struct GuardedHeap(#[allow(dead_code)] ID3D12Heap, Arc<AtomicBool>);
    impl Drop for GuardedHeap { fn drop(&mut self) { self.1.store(true, Ordering::SeqCst); } }
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let probe: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let desc = D3D12_HEAP_DESC { SizeInBytes: PAGE as u64, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: PAGE as u64, Flags: D3D12_HEAP_FLAG_NONE };
        let mut heap: Option<ID3D12Heap> = None;
        dev.CreateHeap(&desc, &mut heap).unwrap();
        let dropped = Arc::new(AtomicBool::new(false));
        q1.Wait(&gate, 1).unwrap();
        let (k1, k2) = (q1.as_raw() as usize, q2.as_raw() as usize);
        let mut rq: RetireQueue<GuardedHeap, ID3D12Fence> = RetireQueue::new();
        assert!(matches!(
            rq.retire_with(
                vec![GuardedHeap(heap.unwrap(), dropped.clone())],
                Vec::is_empty,
                |h| h,
                None,
                Some((&[(k1, q1.clone()), (k2, q2.clone())], &[])),
                || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
                |q, f, v| q.Signal(f, v).is_ok(),
            ),
            RetireOutcome::Sealed,
        ));
        q2.Signal(&probe, 1).unwrap();
        probe.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let (done, pruned) = rq.sweep_with(Some(&[k1, k2].into_iter().collect()), |f| f.GetCompletedValue());
        assert!(done.is_empty() && pruned.is_empty() && !dropped.load(Ordering::SeqCst), "heap dropped while Q1 was still blocked");
        gate.Signal(1).unwrap();
        q1.Signal(&probe, 2).unwrap();
        probe.SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let (done, pruned) = rq.sweep_with(Some(&[k1].into_iter().collect()), |f| f.GetCompletedValue());
        assert_eq!((done.len(), pruned.len(), dropped.load(Ordering::SeqCst)), (1, 1, false));
        drop((done, pruned));
        assert!(dropped.load(Ordering::SeqCst));
    }
}

#[test]
fn superseded_texture_waits_for_every_title_queue() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let first: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let second: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let polling: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::super::present::note_execute(first.as_raw(), &[]);
        super::super::super::present::note_execute(second.as_raw(), &[]);
        let gate_first: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let gate_second: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        first.Wait(&gate_first, 1).unwrap();
        second.Wait(&gate_second, 1).unwrap();

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mut raw = std::ptr::null_mut();
        let hr = place_pages(dev.as_raw(), 0x7_1000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw);
        if hr.is_none_or(|hr| hr < 0) || raw.is_null() {
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let resource = ID3D12Resource::from_raw(raw);
        let dev_key = dev.as_raw() as usize;
        sweep_idle_pages_for_test(dev_key);
        let bytes = page_bytes_for(dev_key).0;
        assert!(bytes >= 16 * PAGE);

        let assert_held_count_synced = || {
            let g = PAGES.lock().unwrap();
            let total_live: usize = g.values().flatten().map(|p| p.held_unmaps.len()).sum();
            assert_eq!(held_unmaps_count_for_test(), total_live);
        };

        unmap_superseded(&resource);
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 1);
        assert_held_count_synced();
        assert_eq!(page_bytes_for(dev_key).0, bytes, "blocked queues must keep the physical tiles live");

        gate_first.Signal(1).unwrap();
        let first_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        first.Signal(&first_done, 1).unwrap();
        first_done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 1, "the second queue still owns prior work");

        gate_second.Signal(1).unwrap();
        let second_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        second.Signal(&second_done, 1).unwrap();
        second_done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 0);
        assert_held_count_synced();
        assert!(page_bytes_for(dev_key).0 < bytes, "tiles return only after every queue completes");

        let mut remap_raw = std::ptr::null_mut();
        let remap_hr = place_pages(dev.as_raw(), 0x7_2000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut remap_raw);
        assert!(remap_hr.is_some_and(|hr| hr >= 0) && !remap_raw.is_null());
        let remapped = ID3D12Resource::from_raw(remap_raw);
        sweep_idle_pages_for_test(dev_key);
        let remap_bytes = page_bytes_for(dev_key).0;
        first.Wait(&gate_first, 2).unwrap();
        second.Wait(&gate_second, 2).unwrap();
        unmap_superseded(&remapped);
        assert_eq!(held_unmaps_for(dev_key), 1);
        assert_held_count_synced();
        assert_eq!(remap_if_unmapped(&remapped), RemapOutcome::Mapped);
        assert_eq!(held_unmaps_for(dev_key), 0, "remapping cancels the deferred unmap");
        assert_held_count_synced();
        assert_eq!(page_bytes_for(dev_key).0, remap_bytes, "cancellation preserves the original tiles");
        gate_first.Signal(2).unwrap();
        gate_second.Signal(2).unwrap();
        drop(remapped);
        drop(resource);
        sweep_idle_pages_for_test(dev_key);
    }
}

/// Concurrent superseded-texture unmaps each allocate a fresh fence per queue (value `1`) rather
/// than sharing one monotonically incremented fence: if caller A pauses after releasing `PAGES`
/// while caller B reserves and signals first and caller A signals second, draining the queue
/// completes both unmaps instead of rewinding a shared fence and stranding B's tiles.
#[test]
fn concurrent_superseded_unmaps_out_of_order_signals_both_complete() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::super::super::present::{self, QueueCompletionSnapshot};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let polling: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qraw = queue.as_raw() as usize;
        let _watch = present::watch_test_queue(qraw);

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mut raw_a = std::ptr::null_mut();
        let hr_a = place_pages(dev.as_raw(), 0x7_3000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw_a);
        if hr_a.is_none_or(|hr| hr < 0) || raw_a.is_null() {
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let mut raw_b = std::ptr::null_mut();
        let hr_b = place_pages(dev.as_raw(), 0x7_3100_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw_b);
        if hr_b.is_none_or(|hr| hr < 0) || raw_b.is_null() {
            drop(ID3D12Resource::from_raw(raw_a));
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let res_a = ID3D12Resource::from_raw(raw_a);
        let res_b = ID3D12Resource::from_raw(raw_b);
        let dev_key = dev.as_raw() as usize;
        sweep_idle_pages_for_test(dev_key);
        let initial_bytes = page_bytes_for(dev_key).0;
        assert!(initial_bytes >= 32 * PAGE);

        struct SendRes(ID3D12Resource);
        unsafe impl Send for SendRes {}
        struct SendDev(ID3D12Device);
        unsafe impl Send for SendDev {}
        struct SendQueue(ID3D12CommandQueue);
        unsafe impl Send for SendQueue {}

        let (reserved_tx, reserved_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let a_res = SendRes(res_a.clone());
        let a_dev = SendDev(dev.clone());
        let a_queue = SendQueue(queue.clone());

        std::thread::scope(|s| {
            let caller_a = s.spawn(move || {
                let (r, d, q) = (a_res, a_dev, a_queue);
                unmap_placed_with(
                    &r.0,
                    &d.0,
                    true,
                    QueueCompletionSnapshot { active: vec![q.0], retiring: Vec::new(), blocked: false },
                    || {
                        reserved_tx.send(()).unwrap();
                        go_rx.recv().unwrap();
                    },
                );
            });

            // Caller A has recorded its HeldUnmap under PAGES and paused before Signal.
            reserved_rx.recv().unwrap();

            // Caller B reserves and signals first on the same queue.
            unmap_placed_with(
                &res_b,
                &dev,
                true,
                QueueCompletionSnapshot { active: vec![queue.clone()], retiring: Vec::new(), blocked: false },
                || {},
            );

            // Both HeldUnmaps must have distinct fresh fences (value 1), not a shared fence.
            {
                let g = PAGES.lock().unwrap();
                let pages = g.get(&dev_key).and_then(Option::as_ref).unwrap();
                let a_marks = pages.held_unmaps.iter().find(|h| h.res.as_raw() == res_a.as_raw()).expect("res_a held");
                let b_marks = pages.held_unmaps.iter().find(|h| h.res.as_raw() == res_b.as_raw()).expect("res_b held");
                assert_eq!(a_marks.marks.len(), 1);
                assert_eq!(b_marks.marks.len(), 1);
                assert_eq!(a_marks.marks[0].1, 1);
                assert_eq!(b_marks.marks[0].1, 1);
                assert_ne!(
                    a_marks.marks[0].0.as_raw(),
                    b_marks.marks[0].0.as_raw(),
                    "concurrent unmaps must use distinct fresh fences"
                );
            }

            // Now let caller A signal second on the same queue.
            go_tx.send(()).unwrap();
            caller_a.join().unwrap();
        });

        // Drain the queue: both unmaps must complete and release their tiles.
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 0, "both out-of-order unmaps must complete after queue drain");
        assert!(page_bytes_for(dev_key).0 < initial_bytes, "both unmaps must return their physical tiles");

        let poll_drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        polling.Signal(&poll_drain, 1).unwrap();
        poll_drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();

        let start = std::time::Instant::now();
        while !present::test_was_dropped_by_drop_later(qraw) && start.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert!(present::test_was_dropped_by_drop_later(qraw), "queue refs must drop via present::drop_later");

        drop(res_b);
        drop(res_a);
        sweep_idle_pages_for_test(dev_key);
        super::super::super::queue_submit::release(qraw, || 0);
        super::super::super::queue_submit::release(polling.as_raw() as usize, || 0);
    }
}

/// Superseded-texture unmaps allocate their fresh per-queue fences with `PAGES` unlocked, and if
/// the target becomes unmapped before the second `PAGES` check, the unused fences and snapshot
/// queues are released outside `PAGES` without signalling.
#[test]
fn superseded_unmap_creates_fences_with_pages_unlocked_and_drops_unused_on_race() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::super::super::present::{self, QueueCompletionSnapshot};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let polling: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qraw = queue.as_raw() as usize;
        let _watch = present::watch_test_queue(qraw);

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mut raw_a = std::ptr::null_mut();
        let hr_a = place_pages(dev.as_raw(), 0x7_3200_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw_a);
        if hr_a.is_none_or(|hr| hr < 0) || raw_a.is_null() {
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let mut raw_b = std::ptr::null_mut();
        let hr_b = place_pages(dev.as_raw(), 0x7_3300_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw_b);
        if hr_b.is_none_or(|hr| hr < 0) || raw_b.is_null() {
            drop(ID3D12Resource::from_raw(raw_a));
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let res_a = ID3D12Resource::from_raw(raw_a);
        let res_b = ID3D12Resource::from_raw(raw_b);
        let dev_key = dev.as_raw() as usize;

        // 1. Normal path: `PAGES` must be unlocked while CreateFence runs.
        let mut pages_free_during_create = false;
        unmap_placed_with_hooks(
            &res_a,
            &dev,
            true,
            QueueCompletionSnapshot { active: vec![queue.clone()], retiring: Vec::new(), blocked: false },
            || {
                pages_free_during_create = PAGES.try_lock().is_ok();
                dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()
            },
            || {},
        );
        assert!(pages_free_during_create, "PAGES must be unlocked while per-queue fences are created");
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 0);

        // 2. Concurrent unmap race between first and second `PAGES` check: unused fences and queues
        //    drop outside `PAGES` and no signal is submitted.
        let b_key = res_b.as_raw() as usize;
        let mut signal_hook_ran = false;
        unmap_placed_with_hooks(
            &res_b,
            &dev,
            true,
            QueueCompletionSnapshot { active: vec![queue.clone()], retiring: Vec::new(), blocked: false },
            || {
                let mut g = PAGES.try_lock().expect("PAGES must be unlocked during fence creation");
                g.get_mut(&dev_key)
                    .and_then(Option::as_mut)
                    .unwrap()
                    .targets
                    .get_mut(&b_key)
                    .unwrap()
                    .mapped = false;
                drop(g);
                dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()
            },
            || {
                signal_hook_ran = true;
            },
        );
        assert!(!signal_hook_ran, "second check seeing unmapped target must skip signalling");
        assert_eq!(held_unmaps_for(dev_key), 0, "aborted race must not push a HeldUnmap");

        // Restore `mapped = true` and cleanly unmap `res_b` before dropping.
        {
            let mut g = PAGES.lock().unwrap();
            g.get_mut(&dev_key)
                .and_then(Option::as_mut)
                .unwrap()
                .targets
                .get_mut(&b_key)
                .unwrap()
                .mapped = true;
        }
        unmap_placed_with(
            &res_b,
            &dev,
            true,
            QueueCompletionSnapshot { active: vec![queue.clone()], retiring: Vec::new(), blocked: false },
            || {},
        );
        queue.Signal(&drain, 2).unwrap();
        drain.SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE::default()).unwrap();
        before_execute(&polling);
        assert_eq!(held_unmaps_for(dev_key), 0);

        let poll_drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        polling.Signal(&poll_drain, 1).unwrap();
        poll_drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();

        let start = std::time::Instant::now();
        while !present::test_was_dropped_by_drop_later(qraw) && start.elapsed() < std::time::Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert!(present::test_was_dropped_by_drop_later(qraw), "snapshot queue ref must drop via drop_later");

        drop(res_b);
        drop(res_a);
        sweep_idle_pages_for_test(dev_key);
        super::super::super::queue_submit::release(qraw, || 0);
        super::super::super::queue_submit::release(polling.as_raw() as usize, || 0);
    }
}

/// Cancelling a pending superseded-texture unmap via `remap_if_unmapped` while the signalled
/// queue is still gated behind a Wait must keep the successfully signalled fresh fence alive in
/// the in-flight retention pool until GPU completion, then sweep it once the queue drains.
#[test]
fn remapping_cancelled_unmap_retains_signaled_fence_until_gpu_completes() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use super::super::super::{console_heap, present::QueueCompletionSnapshot};
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qraw = queue.as_raw() as usize;
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512,
            Height: 512,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mut raw = std::ptr::null_mut();
        let hr = place_pages(dev.as_raw(), 0x7_3400_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw);
        if hr.is_none_or(|hr| hr < 0) || raw.is_null() {
            gate.Signal(1).unwrap();
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let res = ID3D12Resource::from_raw(raw);
        let dev_key = dev.as_raw() as usize;

        unmap_placed_with(
            &res,
            &dev,
            true,
            QueueCompletionSnapshot { active: vec![queue.clone()], retiring: Vec::new(), blocked: false },
            || {},
        );
        let fence_raw = {
            let g = PAGES.lock().unwrap();
            let pages = g.get(&dev_key).and_then(Option::as_ref).unwrap();
            let held = pages.held_unmaps.iter().find(|h| h.res.as_raw() == res.as_raw()).expect("held unmap");
            assert_eq!(held.marks.len(), 1);
            held.marks[0].0.as_raw() as usize
        };
        assert!(console_heap::has_retained_in_flight_fence_for_test(fence_raw));

        // Cancel the deferred unmap while `queue` is still blocked before Signal(1).
        assert_eq!(remap_if_unmapped(&res), RemapOutcome::Mapped);
        assert_eq!(held_unmaps_for(dev_key), 0);
        console_heap::sweep_retained_in_flight_fences();
        assert!(
            console_heap::has_retained_in_flight_fence_for_test(fence_raw),
            "cancelled unmap's signalled fence must remain retained while queue is still gated"
        );

        // Release the gate and drain `queue`: the retained fence is now swept.
        gate.Signal(1).unwrap();
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        console_heap::sweep_retained_in_flight_fences();
        assert!(
            !console_heap::has_retained_in_flight_fence_for_test(fence_raw),
            "retained fence must be swept once its GPU signal completes"
        );

        drop(res);
        sweep_idle_pages_for_test(dev_key);
        super::super::super::queue_submit::release(qraw, || 0);
    }
}

#[test]
fn retire_queue_holds_heaps_on_unavailable_snapshot_and_retiring_marks() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };
    let mut rq = RetireQueue::<u32, Arc<AtomicU64>>::new();
    let live_f = Arc::new(AtomicU64::new(1));
    let done_f = Arc::new(AtomicU64::new(1));
    let busy_f = Arc::new(AtomicU64::new(0));
    rq.fences.insert(1, (live_f.clone(), 1));
    rq.batches.push(RetiringBatch { heaps: vec![900], unmap_mark: None, marks: vec![(done_f, 1)] });
    rq.batches.push(RetiringBatch { heaps: vec![901], unmap_mark: None, marks: vec![(busy_f.clone(), 1)] });

    // Unavailable snapshot (`Pending`/`Failed`): returns incoming heaps for rollback without
    // queuing a batch; completed sealed batches still reap while live queue fences are NOT pruned.
    assert_eq!(
        rq.retire_with(
            vec![101],
            Vec::is_empty,
            |h| h,
            None,
            None::<(&[(usize, usize)], &[(Arc<AtomicU64>, u64)])>,
            || Some(Arc::new(AtomicU64::new(0))),
            |_, _, _| true,
        ),
        RetireOutcome::Failed(vec![101]),
        "unavailable snapshot must return heaps for rollback",
    );
    assert_eq!(rq.batches.len(), 2);
    let (done, pruned) = rq.sweep_with(None, |f| f.load(Ordering::SeqCst));
    assert_eq!(done.iter().flat_map(|b| &b.heaps).copied().collect::<Vec<_>>(), [900]);
    assert!(pruned.is_empty(), "sweep without a live-queue snapshot must not prune reusable fences");
    assert!(rq.fences.contains_key(&1));

    // Ready snapshot with a retiring-queue mark seals both batches behind it and holds them until
    // both `unmap_mark` and `retire_f` complete.
    let unmap_f = Arc::new(AtomicU64::new(0));
    let retire_f = Arc::new(AtomicU64::new(0));
    let empty_queues: [(usize, usize); 0] = [];
    let retiring = [(retire_f.clone(), 1)];
    assert_eq!(
        rq.retire_with(vec![101], Vec::is_empty, |h| h, None, Some((&empty_queues, &retiring)), || Some(Arc::new(AtomicU64::new(0))), |_, _, _| true),
        RetireOutcome::Sealed,
    );
    assert_eq!(
        rq.retire_with(
            vec![202],
            Vec::is_empty,
            |h| h,
            Some((unmap_f.clone(), 1)),
            Some((&empty_queues, &retiring)),
            || Some(Arc::new(AtomicU64::new(0))),
            |_, _, _| true,
        ),
        RetireOutcome::Sealed,
    );
    assert_eq!(rq.batches.len(), 3);

    unmap_f.store(1, Ordering::SeqCst);
    busy_f.store(1, Ordering::SeqCst);
    let empty_live: HashSet<usize> = HashSet::new();
    let (done, pruned) = rq.sweep_with(Some(&empty_live), |f| f.load(Ordering::SeqCst));
    assert_eq!(done.iter().flat_map(|b| &b.heaps).copied().collect::<Vec<_>>(), [901]);
    assert_eq!(pruned.len(), 1);
    assert_eq!(rq.batches.len(), 2, "retiring-queue mark must hold both batches until completed");

    retire_f.store(1, Ordering::SeqCst);
    let (done, _) = rq.sweep_with(Some(&empty_live), |f| f.load(Ordering::SeqCst));
    let mut reaped: Vec<u32> = done.into_iter().flat_map(|b| b.heaps).collect();
    reaped.sort_unstable();
    assert_eq!(reaped, [101, 202]);
    assert!(rq.batches.is_empty());

    // Ready snapshot with zero active queues and zero retiring marks: heaps without an unmap mark
    // return `Immediate`, while those with an unmap mark seal behind it.
    let unmap_f2 = Arc::new(AtomicU64::new(0));
    assert_eq!(
        rq.retire_with(vec![303], Vec::is_empty, |h| h, None, Some((&empty_queues, &[])), || None, |_, _, _| true),
        RetireOutcome::Immediate(vec![303]),
    );
    assert_eq!(
        rq.retire_with(vec![404], Vec::is_empty, |h| h, Some((unmap_f2.clone(), 1)), Some((&empty_queues, &[])), || None, |_, _, _| true),
        RetireOutcome::Sealed,
    );
    assert_eq!(rq.batches.len(), 1);
    assert_eq!(rq.batches[0].heaps, vec![404]);
    let (done, _) = rq.sweep_with(Some(&empty_live), |f| f.load(Ordering::SeqCst));
    assert!(done.is_empty());
    unmap_f2.store(1, Ordering::SeqCst);
    let (done, _) = rq.sweep_with(Some(&empty_live), |f| f.load(Ordering::SeqCst));
    assert_eq!(done.iter().flat_map(|b| &b.heaps).copied().collect::<Vec<_>>(), [404]);
}

#[test]
fn retire_queue_fails_closed_when_fence_or_signal_fails_for_any_queue() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };
    let mut rq = RetireQueue::<u32, Arc<AtomicU64>>::new();
    let mut qf: std::collections::HashMap<usize, Arc<AtomicU64>> = std::collections::HashMap::new();
    let mk = || Some(Arc::new(AtomicU64::new(0)));

    // 1. Signal fails on the second of two queues: must NOT seal behind Q1 alone or release early;
    //    returns exact input heaps in `Failed` for rollback.
    let res = rq.retire_with(
        vec![101],
        Vec::is_empty,
        |h| h,
        None,
        Some((&[(1, 1usize), (2, 2)], &[])),
        mk,
        |q, f, _| {
            qf.entry(*q).or_insert_with(|| f.clone());
            *q == 1
        },
    );
    assert_eq!(res, RetireOutcome::Failed(vec![101]));
    assert!(rq.batches.is_empty(), "partial signal failure must not seal an incomplete batch");
    qf[&1].store(1, Ordering::SeqCst);
    let (done, _) = rq.sweep_with(Some(&HashSet::from([1, 2])), |f| f.load(Ordering::SeqCst));
    assert!(done.is_empty());

    // Retrying with the rolled-back heap when both queues signal seals behind Q1 (val 2) and Q2 (val 1).
    let res = rq.retire_with(
        vec![101],
        Vec::is_empty,
        |h| h,
        None,
        Some((&[(1, 1usize), (2, 2)], &[])),
        mk,
        |q, f, _| {
            qf.entry(*q).or_insert_with(|| f.clone());
            true
        },
    );
    assert_eq!(res, RetireOutcome::Sealed);
    assert_eq!(rq.batches.len(), 1);
    qf[&1].store(2, Ordering::SeqCst);
    let (done, _) = rq.sweep_with(Some(&HashSet::from([1, 2])), |f| f.load(Ordering::SeqCst));
    assert!(done.is_empty(), "Q2 mark is still pending");
    qf[&2].store(1, Ordering::SeqCst);
    let (done, _) = rq.sweep_with(Some(&HashSet::from([1, 2])), |f| f.load(Ordering::SeqCst));
    assert_eq!(done.iter().flat_map(|b| &b.heaps).copied().collect::<Vec<_>>(), [101]);

    // 2. Fence creation fails on the second queue: must NOT seal behind Q1 alone.
    let res = rq.retire_with(vec![202], Vec::is_empty, |h| h, None, Some((&[(1, 1usize), (3, 3)], &[])), || None, |_, _, _| true);
    assert_eq!(res, RetireOutcome::Failed(vec![202]));
    assert!(rq.batches.is_empty());

    // 3. Single queue failing make_fence / signal with no unmap_mark must NOT release immediately.
    let mut single = RetireQueue::<u32, Arc<AtomicU64>>::new();
    assert_eq!(
        single.retire_with(vec![303], Vec::is_empty, |h| h, None, Some((&[(9, 9usize)], &[])), || None, |_, _, _| true),
        RetireOutcome::Failed(vec![303]),
    );
    assert_eq!(
        single.retire_with(vec![404], Vec::is_empty, |h| h, None, Some((&[(9, 9usize)], &[])), mk, |_, _, _| false),
        RetireOutcome::Failed(vec![404]),
    );
    assert!(single.batches.is_empty());
}

#[test]
fn gpu_retire_heaps_and_sweep_respects_preparing_and_retiring_queues() {
    use super::super::super::present::{self, QueueRetirementMark};
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_RETIRE_PREPARING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_retire_heaps_and_sweep_respects_preparing_and_retiring_queues",
            CHILD,
            "vram heap retirement with preparing/retiring queues",
        );
        return;
    }
    // Disable `late_release`'s background `ucl-late-seal` thread so `test_was_dropped_by_drop_later`
    // exclusively proves `vram`'s own `present::drop_later` handoff.
    std::env::set_var("UCL_LATE_RELEASE", "0");

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let mut d: Option<ID3D12Device> = None;
                match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                    Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() => d.unwrap(),
                    _ => crate::gpu::recomp::runner::child_skip("no D3D12 device"),
                }
            }
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let q_active: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_retiring: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::super::real::adopt(q_retiring.as_raw(), super::super::super::real::Kind::CommandQueue);

        let active_raw = q_active.as_raw() as usize;
        let retiring_raw = q_retiring.as_raw() as usize;
        let _watch = present::watch_test_queue(active_raw);
        present::note_execute(q_active.as_raw(), &[]);
        present::note_execute(q_retiring.as_raw(), &[]);

        // Release our local reference natively so only `present::QUEUES`'s owner remains, then move
        // `q_retiring` into `Preparing` (`try_queue_completion_snapshot() == Pending`).
        let native_release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(super::super::super::real::orig_fn(q_retiring.as_raw(), 2));
        std::mem::forget(q_retiring);
        let _ = native_release(retiring_raw as *mut c_void);
        let (retire_id, retiring_owner) =
            present::begin_queue_retirement(retiring_raw).expect("queue must enter Preparing state");

        let dev_key = dev.as_raw() as usize;
        let state = device_retire_state(dev_key);
        let now = std::time::Instant::now();
        let va = 0x7_3900_0000usize;
        let (taken, _) = ARENAS.lock().unwrap().take_for_with_size(dev_key, va, PAGE, PAGE, now, |size, align| {
            arena_heap(&dev, va, size, align)
        });
        let (_heap, _off, arena_id) = taken.expect("create test arena");
        ARENAS.lock().unwrap().release(arena_id, now);
        let detached = ARENAS.lock().unwrap().sweep_all_idle_arenas_for(dev_key);
        assert_eq!(detached.len(), 1);

        // 1. While `q_retiring` is `Preparing` (`Unavailable`): retirement rolls the detached arena
        //    right back into `ARENAS`, keeps `RETIRING_BATCHES == 0` and `RETIRE_BYTES == None`,
        //    and hands nothing off early.
        let unavail_snap = collect_device_queue_snapshot(dev_key, None);
        assert!(matches!(unavail_snap, DeviceQueueSnapshot::Unavailable));
        assert!(!retire_candidates_and_sweep_with_snapshot(
            &dev,
            dev_key,
            RetireCandidates { pools: Vec::new(), arenas: detached, small_tex: Vec::new() },
            None,
            unavail_snap,
            Vec::new(),
        ));
        assert!(state.lock().unwrap().batches.is_empty(), "Preparing queue must not seal a batch");
        assert_eq!(ARENAS.lock().unwrap().bytes_for(dev_key), PAGE, "Unavailable snapshot must roll arena back");
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        // 2. Gate `q_retiring` and install its retiring completion mark: Ready snapshot seals the
        //    detached arena behind both `q_active` and `retire_fence`, and drops cloned active
        //    queues via `present::drop_later` BEFORE any heap reaches `late_release`.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let retire_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        retiring_owner.Wait(&gate, 1).unwrap();
        super::super::super::real::native_queue_signal(&retiring_owner, &retire_fence, 1).unwrap();
        assert!(
            present::mark_queue_retirement(retire_id, QueueRetirementMark { fence: retire_fence.clone(), value: 1 })
                .is_ok(),
            "install retiring mark",
        );

        let ready_snap = collect_device_queue_snapshot(dev_key, None);
        assert!(matches!(ready_snap, DeviceQueueSnapshot::Ready { .. }));
        let detached2 = ARENAS.lock().unwrap().sweep_all_idle_arenas_for(dev_key);
        assert_eq!(detached2.len(), 1);
        assert!(retire_candidates_and_sweep_with_snapshot(
            &dev,
            dev_key,
            RetireCandidates { pools: Vec::new(), arenas: detached2, small_tex: Vec::new() },
            None,
            ready_snap,
            Vec::new(),
        ));
        assert_eq!(state.lock().unwrap().batches.len(), 1, "unfinished retiring-queue mark must hold the sealed batch");
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 1);
        assert_eq!(
            RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()),
            Some((PAGE as u64, 0)),
        );

        // Verify `vram`'s own `present::drop_later` dropped `q_active` while the heap is still
        // held in `batches` (before `hold_heap_with_bytes` is ever called).
        let start = std::time::Instant::now();
        while !present::test_was_dropped_by_drop_later(active_raw)
            && start.elapsed() < std::time::Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert!(
            present::test_was_dropped_by_drop_later(active_raw),
            "active queue clones collected for heap retirement must drop via present::drop_later",
        );

        // Drain `q_active` alone: batch MUST still stay held behind `retire_fence`.
        let active_drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q_active.Signal(&active_drain, 1).unwrap();
        active_drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let sweep_snap = collect_device_queue_snapshot(dev_key, None);
        assert!(retire_candidates_and_sweep_with_snapshot(&dev, dev_key, RetireCandidates::default(), None, sweep_snap, Vec::new()));
        assert_eq!(state.lock().unwrap().batches.len(), 1, "retiring-queue mark must still hold the batch");

        // 3. Unblock `q_retiring` and wait for `retire_fence`: sweep now reaps the batch cleanly.
        gate.Signal(1).unwrap();
        retire_fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        let sweep_snap2 = collect_device_queue_snapshot(dev_key, None);
        assert!(retire_candidates_and_sweep_with_snapshot(&dev, dev_key, RetireCandidates::default(), None, sweep_snap2, Vec::new()));
        assert!(state.lock().unwrap().batches.is_empty(), "completed retiring mark must allow sweep");
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        let retired = present::sweep_queue_retirements(&[retire_id]);
        drop((retired, retiring_owner));
        super::super::super::late_release::flush_wait(std::time::Duration::from_secs(2));
        super::super::super::queue_submit::release(active_raw, || 0);
        super::super::super::queue_submit::release(retiring_raw, || 0);
    }
}

/// When the device's queue snapshot is unavailable (`Preparing`/`Failed`), both the periodic
/// `before_execute` reclaim pass and OOM `reclaim_under_pressure` must leave empty pool heaps and
/// idle/expired arenas pooled rather than detaching them, so allocations can reuse them directly.
#[test]
fn gpu_reclaim_under_pressure_keeps_pools_and_arenas_when_snapshot_unavailable() {
    use super::super::super::present::{self, QueueRetirementMark};
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_PRESSURE_UNAVAILABLE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_reclaim_under_pressure_keeps_pools_and_arenas_when_snapshot_unavailable",
            CHILD,
            "vram periodic and pressure reclaim with unavailable snapshot",
        );
        return;
    }
    std::env::set_var("UCL_LATE_RELEASE", "0");

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let mut d: Option<ID3D12Device> = None;
                match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                    Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() => d.unwrap(),
                    _ => crate::gpu::recomp::runner::child_skip("no D3D12 device"),
                }
            }
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let q_prep: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_poll: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::super::real::adopt(q_prep.as_raw(), super::super::super::real::Kind::CommandQueue);
        let q_raw = q_prep.as_raw() as usize;
        present::note_execute(q_prep.as_raw(), &[]);

        // Release caller's native ref and hold `q_prep` in `Preparing` so snapshots are Unavailable.
        let native_release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(super::super::super::real::orig_fn(q_prep.as_raw(), 2));
        std::mem::forget(q_prep);
        let _ = native_release(q_raw as *mut c_void);
        let (retire_id, prep_owner) = present::begin_queue_retirement(q_raw).expect("enter Preparing");

        let dev_key = dev.as_raw() as usize;
        let now = std::time::Instant::now();
        let expired_time = now - IDLE - std::time::Duration::from_secs(2);
        let va = 0x7_4000_0000usize;
        let (taken, _) = ARENAS.lock().unwrap().take_for_with_size(dev_key, va, PAGE, PAGE, now, |size, align| {
            arena_heap(&dev, va, size, align)
        });
        let (_heap, _off, arena_id) = taken.expect("create idle test arena");
        ARENAS.lock().unwrap().release(arena_id, expired_time);

        // Also seed cooled empty pool heaps in `PAGES` (exceeding warm spare count so `before_execute`
        // would reclaim if a Ready snapshot were available) if tiled heaps exist on this device.
        let seeded_pool = {
            let mut g = PAGES.lock().unwrap();
            let entry = g.entry(dev_key).or_insert_with(|| Pages::new(&dev));
            if let Some(pages) = entry.as_mut() {
                let want = keep_spare_pools() + 1;
                let mut added = 0usize;
                for _ in 0..want {
                    let mut h: Option<ID3D12Heap> = None;
                    let desc = D3D12_HEAP_DESC {
                        SizeInBytes: pages.pool_pages as u64 * PAGE as u64,
                        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        Alignment: PAGE as u64,
                        Flags: D3D12_HEAP_FLAG_NONE,
                    };
                    if dev.CreateHeap(&desc, &mut h).is_ok() {
                        if let Some(h) = h {
                            let slot = pages.pools.push_heap(h);
                            pages.pool.add_heap_at(slot, pages.pool_pages, false);
                            added += 1;
                        }
                    }
                }
                pages.last_reclaim = now - std::time::Duration::from_secs(5);
                added == want
            } else {
                false
            }
        };
        let pool_heaps_before = PAGES
            .lock()
            .unwrap()
            .get(&dev_key)
            .and_then(Option::as_ref)
            .map_or(0, |p| p.pools.len());
        if !seeded_pool {
            println!("SKIPPED gpu_reclaim_under_pressure_keeps_pools_and_arenas_when_snapshot_unavailable: Pages::new returned None (tiled pools unavailable)");
        }

        // 1. Periodic 1-s `before_execute` reclaim while snapshot is Unavailable: Ready gate must
        //    prevent ANY detach (`TEST_RETIRE_DETACH_CALLS` unchanged) and leave both the expired
        //    idle arena and empty pool heaps untouched.
        let detaches_before_be = TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire);
        before_execute(&q_poll);
        assert_eq!(
            TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire),
            detaches_before_be,
            "before_execute Ready gate must perform zero detaches when snapshot is Unavailable",
        );
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);
        assert_eq!(ARENAS.lock().unwrap().bytes_for(dev_key), PAGE, "before_execute must keep expired arena when snapshot is Unavailable");
        if seeded_pool {
            let pool_heaps_after = PAGES
                .lock()
                .unwrap()
                .get(&dev_key)
                .and_then(Option::as_ref)
                .map_or(0, |p| p.pools.len());
            assert_eq!(pool_heaps_after, pool_heaps_before, "before_execute must keep empty pool heaps when snapshot is Unavailable");
        }

        // 2. Pressure reclaim while snapshot is Unavailable: Ready gate must prevent ANY detach
        //    (`TEST_RETIRE_DETACH_CALLS` unchanged), keeping pools and arenas reusable directly.
        let detaches_before_oom = TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire);
        reclaim_under_pressure(&dev, dev_key);
        assert_eq!(
            TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire),
            detaches_before_oom,
            "reclaim_under_pressure Ready gate must perform zero detaches when snapshot is Unavailable",
        );
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);
        if seeded_pool {
            let pool_heaps_after = PAGES
                .lock()
                .unwrap()
                .get(&dev_key)
                .and_then(Option::as_ref)
                .map_or(0, |p| p.pools.len());
            assert_eq!(pool_heaps_after, pool_heaps_before, "empty pool heaps must remain pooled when snapshot is Unavailable");
        }
        let mut created_new = false;
        let reused = ARENAS.lock().unwrap().take_existing_or_make(dev_key, va, PAGE, PAGE, |_, _| {
            created_new = true;
            None
        });
        assert!(!created_new && reused.is_some(), "retried allocation must reuse the kept idle arena");
        ARENAS.lock().unwrap().release(reused.unwrap().2, std::time::Instant::now());

        // 3. Once the queue installs a completed mark (`Ready`), pressure reclaim detaches and
        //    frees the idle arena cleanly.
        let retire_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        super::super::super::real::native_queue_signal(&prep_owner, &retire_fence, 1).unwrap();
        retire_fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(present::mark_queue_retirement(retire_id, QueueRetirementMark { fence: retire_fence, value: 1 }).is_ok());

        reclaim_under_pressure(&dev, dev_key);
        assert!(TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire) > detaches_before_oom);
        let mut recreated = false;
        let after_ready = ARENAS.lock().unwrap().take_existing_or_make(dev_key, va, PAGE, PAGE, |_, _| {
            recreated = true;
            None
        });
        assert!(recreated && after_ready.is_none(), "Ready pressure reclaim must free the idle arena");
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        let retired = present::sweep_queue_retirements(&[retire_id]);
        drop((retired, prep_owner));
        super::super::super::queue_submit::release(q_raw, || 0);
        super::super::super::queue_submit::release(q_poll.as_raw() as usize, || 0);
    }
}

/// On the `place()` arena path, a matching expired idle arena must be reused directly (no new
/// `CreateHeap`, zero detaches) under BOTH an `Unavailable` snapshot and a `Ready` snapshot;
/// placing at a different VA while `Unavailable` must perform zero detaches and keep expired
/// arenas pooled, while placing at a different VA when `Ready` sweeps expired arenas cleanly.
#[test]
fn gpu_place_reuses_matching_idle_arena_when_snapshot_unavailable() {
    use super::super::super::present::{self, QueueRetirementMark};
    use std::sync::atomic::Ordering;
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_PLACE_REUSE_UNAVAILABLE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_place_reuses_matching_idle_arena_when_snapshot_unavailable",
            CHILD,
            "vram place() reuses matching idle arena before expiry (Unavailable and Ready)",
        );
        return;
    }
    std::env::set_var("UCL_LATE_RELEASE", "0");
    std::env::set_var("UCL_VRAM_ARENAS", "1");

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let mut d: Option<ID3D12Device> = None;
                match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                    Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() => d.unwrap(),
                    _ => crate::gpu::recomp::runner::child_skip("no D3D12 device"),
                }
            }
        };
        if !tier2(&dev) {
            crate::gpu::recomp::runner::child_skip("no tiled resources tier 2");
        }
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let q_prep: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::super::real::adopt(q_prep.as_raw(), super::super::super::real::Kind::CommandQueue);
        let q_raw = q_prep.as_raw() as usize;
        present::note_execute(q_prep.as_raw(), &[]);

        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let va = 0x7_4000_0000usize;
        let dev_key = dev.as_raw() as usize;

        // Seed an arena at `va` through `place()`, then release it and backdate its `idle_since`
        // past `IDLE` age.
        let mut raw1 = std::ptr::null_mut();
        let hr1 = place(dev.as_raw(), va, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw1);
        assert!(hr1.is_some_and(|hr| hr >= 0) && !raw1.is_null(), "initial arena placement failed");
        let arena_id = ARENA_OF.lock().unwrap().as_ref().unwrap()[&(raw1 as usize)];
        drop(ID3D12Resource::from_raw(raw1));
        {
            let mut arenas = ARENAS.lock().unwrap();
            let a = arenas.list.iter_mut().find(|a| a.id == arena_id).expect("arena present");
            a.users = 0;
            a.idle_since = Some(std::time::Instant::now() - IDLE - std::time::Duration::from_secs(2));
        }
        let made_before = MADE_BYTES.load(Ordering::Relaxed);

        // Hold `q_prep` in `Preparing` so device completion snapshots are `Unavailable`.
        let native_release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(super::super::super::real::orig_fn(q_prep.as_raw(), 2));
        std::mem::forget(q_prep);
        let _ = native_release(q_raw as *mut c_void);
        let (retire_id, prep_owner) = present::begin_queue_retirement(q_raw).expect("enter Preparing");
        assert!(matches!(collect_device_queue_snapshot(dev_key, None), DeviceQueueSnapshot::Unavailable));

        // 1. Placing at the same `va` while `Unavailable` reuses the expired matching idle arena
        //    without creating a new heap or detaching anything.
        let detaches_0 = TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire);
        let mut raw2 = std::ptr::null_mut();
        let hr2 = place(dev.as_raw(), va, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw2);
        assert!(hr2.is_some_and(|hr| hr >= 0) && !raw2.is_null(), "reuse arena placement failed");
        assert_eq!(MADE_BYTES.load(Ordering::Relaxed), made_before, "matching expired idle arena must be reused without CreateHeap");
        assert_eq!(TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire), detaches_0);
        {
            let arenas = ARENAS.lock().unwrap();
            assert_eq!(arenas.list.len(), 1);
            assert_eq!(arenas.list[0].id, arena_id);
            assert_eq!(arenas.list[0].users, 1);
            assert!(arenas.list[0].idle_since.is_none());
        }
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        // 2. Release again (backdated past `IDLE`) and place at a DIFFERENT VA while still
        //    `Unavailable`: Ready gate must perform ZERO detaches and keep the expired arena pooled.
        drop(ID3D12Resource::from_raw(raw2));
        {
            let mut arenas = ARENAS.lock().unwrap();
            let a = arenas.list.iter_mut().find(|a| a.id == arena_id).expect("arena present");
            a.users = 0;
            a.idle_since = Some(std::time::Instant::now() - IDLE - std::time::Duration::from_secs(2));
        }
        let va2 = 0x7_4200_0000usize;
        let mut raw3 = std::ptr::null_mut();
        let hr3 = place(dev.as_raw(), va2, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw3);
        assert!(hr3.is_some_and(|hr| hr >= 0) && !raw3.is_null(), "second VA arena placement failed");
        assert_eq!(
            TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire),
            detaches_0,
            "place() Ready gate must perform zero detaches when snapshot is Unavailable",
        );
        {
            let arenas = ARENAS.lock().unwrap();
            assert_eq!(arenas.list.len(), 2, "Unavailable snapshot must not detach unrelated expired arenas");
            assert!(arenas.list.iter().any(|a| a.id == arena_id && a.users == 0));
        }
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);

        // 3. Move `q_prep` to a completed `Mark` so the snapshot is now `Ready`: placing at `va`
        //    while `arena_id` is expired MUST still reuse `arena_id` directly (before expiry sweep),
        //    with no new `CreateHeap` and zero detaches!
        let retire_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        super::super::super::real::native_queue_signal(&prep_owner, &retire_fence, 1).unwrap();
        retire_fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(present::mark_queue_retirement(retire_id, QueueRetirementMark { fence: retire_fence, value: 1 }).is_ok());
        assert!(matches!(collect_device_queue_snapshot(dev_key, None), DeviceQueueSnapshot::Ready { .. }));

        let made_before_ready_reuse = MADE_BYTES.load(Ordering::Relaxed);
        let detaches_before_ready_reuse = TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire);
        let mut raw4 = std::ptr::null_mut();
        let hr4 = place(dev.as_raw(), va, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw4);
        assert!(hr4.is_some_and(|hr| hr >= 0) && !raw4.is_null(), "Ready-snapshot reuse placement failed");
        assert_eq!(
            MADE_BYTES.load(Ordering::Relaxed),
            made_before_ready_reuse,
            "place() with Ready snapshot must reuse matching expired arena without CreateHeap",
        );
        assert_eq!(
            TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire),
            detaches_before_ready_reuse,
            "place() matching reuse must not trigger expired-arena sweep",
        );
        {
            let arenas = ARENAS.lock().unwrap();
            let a = arenas.list.iter().find(|a| a.id == arena_id).expect("reused arena present");
            assert_eq!(a.users, 1);
            assert!(a.idle_since.is_none());
        }

        // Release `raw4`, backdate past `IDLE`, and place at a non-matching `va3` with `Ready`:
        // now `place()` DOES sweep the expired arena cleanly.
        drop(ID3D12Resource::from_raw(raw4));
        {
            let mut arenas = ARENAS.lock().unwrap();
            let a = arenas.list.iter_mut().find(|a| a.id == arena_id).expect("arena present");
            a.users = 0;
            a.idle_since = Some(std::time::Instant::now() - IDLE - std::time::Duration::from_secs(2));
        }
        let va3 = 0x7_4400_0000usize;
        let mut raw5 = std::ptr::null_mut();
        let hr5 = place(dev.as_raw(), va3, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw5);
        assert!(hr5.is_some_and(|hr| hr >= 0) && !raw5.is_null(), "Ready non-matching placement failed");
        assert!(TEST_RETIRE_DETACH_CALLS.load(Ordering::Acquire) > detaches_before_ready_reuse);
        assert!(
            !ARENAS.lock().unwrap().list.iter().any(|a| a.id == arena_id),
            "Ready non-matching place() must retire the unrelated expired arena",
        );

        drop(ID3D12Resource::from_raw(raw5));
        drop(ID3D12Resource::from_raw(raw3));
        let retired = present::sweep_queue_retirements(&[retire_id]);
        drop((retired, prep_owner));
        super::super::super::queue_submit::release(q_raw, || 0);
    }
}

/// When sealing a batch behind multiple active queues fails midway (queue 1 signals, queue 2
/// fails), `retire_candidates_and_sweep_with_hooks` must roll back BOTH the detached pool heap
/// (preserving its exact `evictable` class and `ID3D12Heap` pointer) AND the detached full
/// `Arena` entry in its original `Arena::id` insertion order (so a newer overlapping arena still
/// wins `take_existing`), with `RETIRING_BATCHES == 0`, `RETIRE_BYTES == None`, and zero heaps
/// passed to `late_release`.
#[test]
fn gpu_partial_signal_failure_rolls_back_pool_class_and_arena_metadata() {
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_PARTIAL_SIGNAL_ROLLBACK_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_partial_signal_failure_rolls_back_pool_class_and_arena_metadata",
            CHILD,
            "vram partial signal failure rollback of pool class and arena insertion order",
        );
        return;
    }

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let mut d: Option<ID3D12Device> = None;
                match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                    Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() => d.unwrap(),
                    _ => crate::gpu::recomp::runner::child_skip("no D3D12 device"),
                }
            }
        };
        let dev_key = dev.as_raw() as usize;
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let (k1, k2) = (q1.as_raw() as usize, q2.as_raw() as usize);

        // Seed an older idle 1-page arena (`id_old`) AND a newer live 2-page overlapping arena
        // (`id_new`) at the SAME `va`: rolling back `id_old` must restore insertion order so
        // `take_existing` for 1 page at `va` still chooses `id_new` (newest-fitting invariant).
        let idle_stamp = std::time::Instant::now() - std::time::Duration::from_secs(3);
        let va = 0x7_4500_0000usize;
        let old_size = PAGE;
        let new_size = 2 * PAGE;
        let (old_heap, _, id_old) = ARENAS
            .lock()
            .unwrap()
            .take_existing_or_make(dev_key, va, old_size, PAGE, |size, align| arena_heap(&dev, va, size, align))
            .expect("seed older 1-page arena");
        let old_raw = old_heap.as_raw() as usize;
        drop(old_heap);
        ARENAS.lock().unwrap().release(id_old, idle_stamp);

        let (new_heap, _, id_new) = ARENAS
            .lock()
            .unwrap()
            .take_existing_or_make(dev_key, va, new_size, PAGE, |size, align| arena_heap(&dev, va, size, align))
            .expect("seed newer overlapping 2-page arena");
        drop(new_heap);
        assert!(id_new > id_old);

        // Seed an empty `evictable = true` pool heap in `PAGES` if tiled pages are supported.
        let seeded_pool_raw: Option<usize> = {
            let mut g = PAGES.lock().unwrap();
            let entry = g.entry(dev_key).or_insert_with(|| Pages::new(&dev));
            if let Some(pages) = entry.as_mut() {
                let mut h: Option<ID3D12Heap> = None;
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: pages.pool_pages as u64 * PAGE as u64,
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: PAGE as u64,
                    Flags: D3D12_HEAP_FLAG_NONE,
                };
                if dev.CreateHeap(&desc, &mut h).is_ok() {
                    h.map(|h| {
                        let raw = h.as_raw() as usize;
                        let slot = pages.pools.push_heap(h);
                        pages.pool.add_heap_at(slot, pages.pool_pages, true);
                        raw
                    })
                } else {
                    None
                }
            } else {
                None
            }
        };
        if seeded_pool_raw.is_none() {
            println!("SKIPPED gpu_partial_signal_failure_rolls_back_pool_class_and_arena_metadata: Pages::new returned None (tiled pools unavailable)");
        }

        // Detach idle candidates (`id_old` + empty pool heap); live `id_new` stays in `ARENAS`.
        let pools = {
            let mut g = PAGES.lock().unwrap();
            g.get_mut(&dev_key)
                .and_then(Option::as_mut)
                .map(|p| p.reclaim_empty_heaps_with_class(0))
                .unwrap_or_default()
        };
        let arenas = ARENAS.lock().unwrap().sweep_all_idle_arenas_for(dev_key);
        assert_eq!(arenas.len(), 1);
        assert_eq!(arenas[0].id, id_old);
        if seeded_pool_raw.is_some() {
            assert_eq!(pools.len(), 1);
            assert!(pools[0].evictable, "detached pool heap must carry evictable=true");
        }
        let late_before = super::super::super::late_release::held_bytes_for(dev_key);

        // Fail signal on `q2` after `q1` succeeds.
        let mut signaled = Vec::new();
        let snapshot = DeviceQueueSnapshot::Ready {
            active: vec![(k1, q1.clone()), (k2, q2.clone())],
            retiring: Vec::new(),
            state_gen: 1,
            extra_drop: Vec::new(),
        };
        let sealed = retire_candidates_and_sweep_with_hooks(
            dev_key,
            RetireCandidates { pools, arenas, small_tex: Vec::new() },
            None,
            snapshot,
            Vec::new(),
            || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(),
            |q, f, v| {
                let raw = q.as_raw() as usize;
                signaled.push(raw);
                if raw == k1 {
                    super::super::super::real::native_queue_signal(q, f, v).is_ok()
                } else {
                    false
                }
            },
        );
        assert!(!sealed, "partial signal failure must return false");
        assert_eq!(signaled, vec![k1, k2], "both queues must have been attempted before failing on q2");
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);
        assert!(device_retire_state(dev_key).lock().unwrap().batches.is_empty());
        assert_eq!(
            super::super::super::late_release::held_bytes_for(dev_key),
            late_before,
            "partial signal failure must pass zero heaps to late_release",
        );

        // Verify exact `Arena` metadata rollback AND original `id` insertion order (`id_old` before
        // `id_new`) so `take_existing` still selects `id_new` for a 1-page placement at `va`.
        {
            let mut arenas = ARENAS.lock().unwrap();
            let ids: Vec<u64> = arenas.list.iter().map(|a| a.id).collect();
            assert_eq!(ids, vec![id_old, id_new], "rollback must restore original Arena::id insertion order");
            let a = &arenas.list[0];
            assert_eq!((a.dev, a.base, a.size, a.align, a.users, a.id), (dev_key, va, old_size, PAGE, 0, id_old));
            assert_eq!(a.idle_since, Some(idle_stamp));
            assert_eq!(a.heap.as_raw() as usize, old_raw, "exact Arena ID3D12Heap must be restored");

            let (_, _, chosen_id) = arenas
                .take_existing(dev_key, va, old_size, PAGE)
                .expect("take_existing at va");
            assert_eq!(chosen_id, id_new, "newest overlapping arena must still win take_existing after rollback");
            arenas.release(chosen_id, std::time::Instant::now());
        }

        // Verify exact `Pages` pool heap rollback AND preserved `evictable == true` class.
        if let Some(expected_pool_raw) = seeded_pool_raw {
            let mut g = PAGES.lock().unwrap();
            let pages = g.get_mut(&dev_key).and_then(Option::as_mut).expect("pages");
            assert_eq!(pages.pools.len(), 1);
            let reclaimed_again = pages.reclaim_empty_heaps_with_class(0);
            assert_eq!(reclaimed_again.len(), 1);
            assert_eq!(reclaimed_again[0].heap.as_raw() as usize, expected_pool_raw, "exact pool ID3D12Heap must be restored");
            assert!(reclaimed_again[0].evictable, "rolled-back pool heap must preserve evictable=true class");
            pages.restore_pool_heaps(reclaimed_again);
        }

        // Drain `q1` before dropping fences.
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q1.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
    }
}

/// If a new queue registers (or enters `Preparing`) between the pre-detach `Ready` snapshot and
/// detachment, `detach_and_retire` must detect the `QUEUES` state generation change after
/// detachment and take a post-detach snapshot: either sealing the newly detached arena behind the
/// newly registered gated queue (never dropping it early under `UCL_LATE_RELEASE=0`) or rolling
/// back cleanly if the new snapshot is `Unavailable`.
#[test]
fn gpu_reclaim_reconciles_new_queue_registered_between_snapshot_and_detach() {
    use super::super::super::present::{self, QueueRetirementMark};
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_STALE_READY_SNAPSHOT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_reclaim_reconciles_new_queue_registered_between_snapshot_and_detach",
            CHILD,
            "vram stale Ready snapshot reconciliation against newly tracked queue",
        );
        return;
    }
    std::env::set_var("UCL_LATE_RELEASE", "0");

    unsafe {
        let dev: ID3D12Device = match crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) {
            Ok(d) => d,
            Err(_) => {
                let mut d: Option<ID3D12Device> = None;
                match CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) {
                    Ok(warp) if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok() => d.unwrap(),
                    _ => crate::gpu::recomp::runner::child_skip("no D3D12 device"),
                }
            }
        };
        let dev_key = dev.as_raw() as usize;

        // 1. Seed a LIVE arena (`users == 1`). Create `q_late` (NOT tracked yet!) and a gate fence.
        let va1 = 0x7_4600_0000usize;
        let (_h1, _, id1) = ARENAS
            .lock()
            .unwrap()
            .take_existing_or_make(dev_key, va1, PAGE, PAGE, |size, align| arena_heap(&dev, va1, size, align))
            .expect("seed live arena 1");
        let q_late: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_late_raw = q_late.as_raw() as usize;
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q_late.Wait(&gate, 1).unwrap();

        // Between the pre-detach `Ready` snapshot (which sees 0 queues!) and `detach()`, track
        // `q_late` and release the live arena so `detach()` detaches it.
        let _hook1 = install_test_before_detach_hook(move || {
            present::track_queue(q_late_raw);
            ARENAS.lock().unwrap().release(id1, std::time::Instant::now());
        });
        reclaim_under_pressure(&dev, dev_key);

        assert_eq!(ARENAS.lock().unwrap().bytes_for(dev_key), 0, "arena 1 was detached");
        assert_eq!(
            RETIRING_BATCHES.load(Ordering::Acquire),
            1,
            "post-detach re-snapshot must capture q_late and hold arena 1 behind its gated fence",
        );
        assert_eq!(device_retire_state(dev_key).lock().unwrap().batches.len(), 1);

        // Unblock `q_late` and drain: batch completes cleanly.
        gate.Signal(1).unwrap();
        let drain: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        q_late.Signal(&drain, 1).unwrap();
        drain.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        reclaim_under_pressure(&dev, dev_key);
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert!(device_retire_state(dev_key).lock().unwrap().batches.is_empty());

        // 2. If a newly tracked queue enters `Preparing` between the pre-detach `Ready` snapshot
        //    and `detach()`, the post-detach re-snapshot sees `Unavailable` and rolls back the
        //    detached arena.
        let q_prep: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_prep_raw = q_prep.as_raw() as usize;
        super::super::super::real::adopt(q_prep.as_raw(), super::super::super::real::Kind::CommandQueue);
        let native_release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(super::super::super::real::orig_fn(q_prep.as_raw(), 2));
        std::mem::forget(q_prep);

        let va2 = 0x7_4700_0000usize;
        let (_h2, _, id2) = ARENAS
            .lock()
            .unwrap()
            .take_existing_or_make(dev_key, va2, PAGE, PAGE, |size, align| arena_heap(&dev, va2, size, align))
            .expect("seed live arena 2");
        let (retire_tx, retire_rx) = std::sync::mpsc::channel();
        let _hook2 = install_test_before_detach_hook(move || {
            present::track_queue(q_prep_raw);
            let _ = native_release(q_prep_raw as *mut c_void);
            let (rid, owner) = present::begin_queue_retirement(q_prep_raw).expect("enter Preparing");
            let _ = retire_tx.send((rid, owner.as_raw() as usize));
            std::mem::forget(owner);
            ARENAS.lock().unwrap().release(id2, std::time::Instant::now());
        });
        reclaim_under_pressure(&dev, dev_key);
        let (retire_id, owner_raw) = retire_rx.recv().expect("hook ran");
        let prep_owner = ID3D12CommandQueue::from_raw(owner_raw as *mut c_void);

        assert_eq!(
            ARENAS.lock().unwrap().bytes_for(dev_key),
            PAGE,
            "Unavailable post-detach re-snapshot must roll arena 2 back into ARENAS",
        );
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        let retire_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        super::super::super::real::native_queue_signal(&prep_owner, &retire_fence, 1).unwrap();
        retire_fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(present::mark_queue_retirement(retire_id, QueueRetirementMark { fence: retire_fence, value: 1 }).is_ok());
        let retired = present::sweep_queue_retirements(&[retire_id]);
        drop((retired, prep_owner, q_late));
        super::super::super::queue_submit::release(q_prep_raw, || 0);
    }
}

/// A queue whose retirement marker failed (`Retiring::Failed`) must not block another device's
/// snapshots or cause per-submit churn (`RETIRING_BATCHES` stays 0), must leave pools/arenas
/// intact while `Failed`, and with backoff pinned to 30 s, OOM `reclaim_under_pressure` waking
/// `ucl-queue-retire-retry` at its start is what recovers the queue within `< 1.5 s` and lets
/// idle arenas free cleanly with `RETIRING_BATCHES == 0` and `RETIRE_BYTES == None`.
#[test]
fn gpu_failed_queue_retirement_wakes_retry_worker_and_allows_reclaim() {
    use super::super::super::present::{self, QueueCompletionTry, RetryMarkOutcome};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_VRAM_FAILED_RETRY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::vram::tests::retirement::gpu_failed_queue_retirement_wakes_retry_worker_and_allows_reclaim",
            CHILD,
            "vram failed queue retirement retry worker wake under pinned backoff",
        );
        return;
    }
    std::env::set_var("UCL_LATE_RELEASE", "0");

    unsafe {
        let dev = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0)
            .ok()
            .or_else(|| {
                let mut d: Option<ID3D12Device> = None;
                CreateDXGIFactory1::<IDXGIFactory4>()
                    .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
                    .ok()
                    .filter(|warp| D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok())?;
                d
            });
        let Some(dev) = dev else {
            crate::gpu::recomp::runner::child_skip("no D3D12 device");
        };
        let mut dev2: Option<ID3D12Device> = None;
        let _ = CreateDXGIFactory1::<IDXGIFactory4>()
            .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
            .map(|warp| D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev2));
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let q_fail: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::super::real::adopt(q_fail.as_raw(), super::super::super::real::Kind::CommandQueue);
        let q_raw = q_fail.as_raw() as usize;
        present::note_execute(q_fail.as_raw(), &[]);

        // Pin retry backoff to 30 s so the background timer CANNOT recover `q_fail` inside the
        // assertion window without `reclaim_under_pressure` sending `wake_failed_queue_retry()`.
        let _pinned_backoff = present::set_test_retry_backoff_min(std::time::Duration::from_secs(30));

        let _hook = present::install_test_retry_mark_hook(move |_id, q| {
            let mut d: Option<ID3D12Device> = None;
            let Ok(()) = q.GetDevice(&mut d) else { return RetryMarkOutcome::TransientFail };
            let Some(d) = d else { return RetryMarkOutcome::TransientFail };
            let Ok(f) = d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else {
                return RetryMarkOutcome::TransientFail;
            };
            if super::super::super::real::native_queue_signal(q, &f, 1).is_err() {
                return RetryMarkOutcome::TransientFail;
            }
            RetryMarkOutcome::Mark(present::QueueRetirementMark { fence: f, value: 1 })
        });

        let native_release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(super::super::super::real::orig_fn(q_fail.as_raw(), 2));
        std::mem::forget(q_fail);
        let _ = native_release(q_raw as *mut c_void);
        let (retire_id, fail_owner) = present::begin_queue_retirement(q_raw).expect("enter Preparing");
        assert!(present::fail_queue_retirement(retire_id), "move Preparing -> Failed");

        let dev_key = dev.as_raw() as usize;
        let dev2_key = dev2
            .as_ref()
            .map(|d| d.as_raw() as usize)
            .filter(|&k| k != dev_key)
            .unwrap_or_else(|| dev_key.wrapping_add(0x1000));
        assert!(matches!(present::try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Failed));
        assert!(
            matches!(present::try_queue_completion_snapshot_for_device(dev2_key), QueueCompletionTry::Ready { .. }),
            "Failed queue on dev1 must not block dev2's completion snapshot",
        );

        let va = 0x7_4800_0000usize;
        let taken = ARENAS.lock().unwrap().take_existing_or_make(dev_key, va, PAGE, PAGE, |size, align| {
            arena_heap(&dev, va, size, align)
        });
        let (_h, _, arena_id) = taken.expect("seed idle arena");
        ARENAS.lock().unwrap().release(arena_id, std::time::Instant::now());

        // 1. With no prior `RetryNow` sent (`fail_queue_retirement` sends `Schedule` only), the
        //    pinned 30 s backoff keeps `q_fail` Failed on its own without a wake.
        std::thread::sleep(std::time::Duration::from_millis(120));
        assert!(
            matches!(present::try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Failed),
            "30 s backoff must not recover on its own before OOM wake",
        );

        // 2. Single `reclaim_under_pressure` call (the sole `RetryNow` source): the early
        //    `wake_failed_queue_retry()` at entry must recover `q_fail` BEFORE Step 3's second
        //    wake runs, allowing this same call to detach and free the idle arena.
        let recovered_before_step3 = Arc::new(AtomicBool::new(false));
        let recovered_hook = recovered_before_step3.clone();
        let _step3_hook = install_test_before_reclaim_step3_hook(move || {
            let t0 = std::time::Instant::now();
            while !matches!(present::try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. })
                && t0.elapsed() < std::time::Duration::from_millis(1500)
            {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if matches!(present::try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. }) {
                recovered_hook.store(true, Ordering::Release);
            }
        });
        reclaim_under_pressure(&dev, dev_key);
        drop(_step3_hook);

        assert!(
            recovered_before_step3.load(Ordering::Acquire),
            "early wake at the start of reclaim_under_pressure must recover q_fail before Step 3 under pinned 30 s backoff",
        );
        assert_eq!(
            ARENAS.lock().unwrap().bytes_for(dev_key),
            0,
            "the same reclaim_under_pressure call must free the idle arena without a fallback second call",
        );
        assert!(device_retire_state(dev_key).lock().unwrap().batches.is_empty());
        assert_eq!(RETIRING_BATCHES.load(Ordering::Acquire), 0);
        assert_eq!(RETIRE_BYTES.lock().unwrap().as_ref().and_then(|m| m.get(&dev_key).copied()), None);

        let retired = present::sweep_queue_retirements(&[retire_id]);
        drop((retired, fail_owner));
        super::super::super::queue_submit::release(q_raw, || 0);
    }
}

#[test]
fn reclaim_scope_from_pressure_gates_non_local_and_host_ram() {
    use crate::hle::d3d12x::vram::local_budget::RefusalReason;
    const MIB: u64 = 1 << 20;

    assert_eq!(NON_LOCAL_STAGING_KEEP_HEADROOM, 512 * MIB);
    assert_eq!(HOST_RAM_STAGING_KEEP_FLOOR, 256 * MIB);
    assert_eq!(HOST_RAM_EMERGENCY_BYTES, 192 * MIB);
    assert_eq!(HOST_RAM_CRITICAL_BYTES, 128 * MIB);
    assert_eq!(RESERVED_POOL_LOCAL_KEEP, 64);

    let local_reason = RefusalReason::Local { local_usage: 5400 * MIB, local_budget: 5034 * MIB };
    let total_reason = RefusalReason::TotalResidency {
        local_usage: 5000 * MIB,
        non_local_usage: 7200 * MIB,
        total_usage: 12200 * MIB,
        total_os_budget: 12621 * MIB,
        headroom: 512 * MIB,
        effective_ceiling: 12109 * MIB,
    };

    // ReclaimScope::ALL covers all three segments (used by direct OOM recovery).
    assert_eq!(ReclaimScope::ALL, ReclaimScope { local: true, non_local: true, host_ram: true });
    assert!(ReclaimScope::ALL.trims_non_local());
    assert_eq!(ReclaimScope::ALL.label(), "all");

    // Local-only pressure with healthy non-local headroom (>= 512 MiB) and host RAM (>= 384 MiB):
    // keeps non-local upload staging warm.
    let local_only = ReclaimScope::from_pressure(
        NON_LOCAL_STAGING_KEEP_HEADROOM,
        HOST_RAM_STAGING_KEEP_FLOOR,
        local_reason,
    );
    assert_eq!(local_only, ReclaimScope { local: true, non_local: false, host_ram: false });
    assert!(!local_only.trims_non_local());
    assert_eq!(local_only.label(), "local-only");

    let local_plenty = ReclaimScope::from_pressure(2048 * MIB, 2048 * MIB, local_reason);
    assert_eq!(local_plenty, ReclaimScope { local: true, non_local: false, host_ram: false });
    assert!(!local_plenty.trims_non_local());

    // Low non-local headroom (< 512 MiB) enables non_local drain.
    let low_nl = ReclaimScope::from_pressure(
        NON_LOCAL_STAGING_KEEP_HEADROOM - 1,
        2048 * MIB,
        local_reason,
    );
    assert_eq!(low_nl, ReclaimScope { local: true, non_local: true, host_ram: false });
    assert!(low_nl.trims_non_local());

    // Low host physical RAM (< 384 MiB) enables host_ram drain.
    let low_host = ReclaimScope::from_pressure(
        2048 * MIB,
        HOST_RAM_STAGING_KEEP_FLOOR - 1,
        local_reason,
    );
    assert_eq!(low_host, ReclaimScope { local: true, non_local: false, host_ram: true });
    assert!(low_host.trims_non_local());

    // TotalResidency refusal always enables non_local drain even when headroom is high.
    let total_scope = ReclaimScope::from_pressure(2048 * MIB, 2048 * MIB, total_reason);
    assert_eq!(total_scope, ReclaimScope { local: true, non_local: true, host_ram: false });
    assert!(total_scope.trims_non_local());

    // Both low non-local headroom and low host RAM trigger all three segments.
    let both_low = ReclaimScope::from_pressure(0, 128 * MIB, local_reason);
    assert_eq!(both_low, ReclaimScope::ALL);
}

#[test]
fn held_unmap_completions_empty_fast_path_skips_pages_lock() {
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Hold `PAGES` on this thread while verifying `HELD_UNMAPS_COUNT` matches live entries and
    // calling `held_unmap_completions`: if it attempted to acquire `PAGES.lock()` when
    // `HELD_UNMAPS_COUNT == 0`, this would deadlock immediately.
    let pages_guard = PAGES.lock().unwrap();
    let total_live: usize = pages_guard.values().flatten().map(|p| p.held_unmaps.len()).sum();
    assert_eq!(held_unmaps_count_for_test(), total_live);
    if total_live == 0 {
        let completions = unsafe { held_unmap_completions(0xDEAD_BEEF) };
        assert!(completions.is_empty());
    }
}

#[test]
fn soft_budget_reclaim_gate_backoff_epochs_concurrency_and_scope_isolation() {
    use crate::hle::d3d12x::vram::local_budget::{
        soft_reclaim_scope_for_sample, BudgetConfig, HostMemoryAvail, MemorySample,
    };
    use std::time::{Duration, Instant};

    const MB: u64 = 1 << 20;

    // 1. Exponential zero-yield cooldown on local-only vs capped 2 s cooldown on non-local pressure.
    assert_eq!(soft_budget_reclaim_cooldown(0, false), SOFT_RECLAIM_BURST_GUARD);
    assert_eq!(soft_budget_reclaim_cooldown(1, false), Duration::from_secs(2));
    assert_eq!(soft_budget_reclaim_cooldown(2, false), Duration::from_secs(4));
    assert_eq!(soft_budget_reclaim_cooldown(3, false), Duration::from_secs(8));
    assert_eq!(soft_budget_reclaim_cooldown(4, false), Duration::from_secs(15));
    assert_eq!(soft_budget_reclaim_cooldown(4, true), SOFT_RECLAIM_NON_LOCAL_MAX_COOLDOWN);

    // 2. Gate progression: burst suppression, in_flight concurrency guard, cancel on unwind,
    //    cooldown expiry advancing streak, and immediate reset on any progress epoch.
    let mut gate = SoftBudgetReclaimGate::new();
    let t0 = Instant::now();
    let mut epochs = SoftReclaimEpochs { reclaim_open: 1, backoff_reset: 1, retired_heaps: 1 };

    assert!(gate.try_begin(t0, epochs, false).is_ok());
    // Concurrent caller while in_flight is suppressed immediately.
    assert!(gate.try_begin(t0, epochs, false).is_err());
    // Unwind cancel releases `in_flight` cleanly without advancing streak.
    gate.cancel();
    assert_eq!(gate.zero_yield_streak(), 0);

    // First zero-yield pass -> streak = 1 (2 s cooldown).
    assert!(gate.try_begin(t0, epochs, false).is_ok());
    gate.finish(t0, 0, 4 * MB, epochs);
    assert_eq!(gate.zero_yield_streak(), 1);
    assert!(gate.try_begin(t0 + Duration::from_millis(1999), epochs, false).is_err());

    // After 2 s cooldown, second zero-yield pass -> streak = 2 (4 s cooldown).
    let t1 = t0 + Duration::from_secs(2);
    assert!(gate.try_begin(t1, epochs, false).is_ok());
    gate.finish(t1, 0, 4 * MB, epochs);
    assert_eq!(gate.zero_yield_streak(), 2);
    assert!(gate.try_begin(t1 + Duration::from_secs(3), epochs, false).is_err());

    // Advancing `reclaim_open` or `backoff_reset` or `retired_heaps` immediately resets streak!
    epochs.reclaim_open += 1;
    let t2 = t1 + Duration::from_millis(50);
    assert!(gate.try_begin(t2, epochs, false).is_ok(), "reclaim_open epoch must reset backoff");
    assert_eq!(gate.zero_yield_streak(), 0);
    gate.finish(t2, 0, 4 * MB, epochs);
    assert_eq!(gate.zero_yield_streak(), 1);

    epochs.backoff_reset += 1;
    assert!(gate.try_begin(t2 + Duration::from_millis(10), epochs, false).is_ok(), "backoff_reset epoch must reset backoff");
    gate.finish(t2 + Duration::from_millis(10), 0, 4 * MB, epochs);
    assert_eq!(gate.zero_yield_streak(), 1);

    // Real retirement finishing DURING a reclaim pass leaves `last_run = None` and `streak = 0`.
    let t3 = t2 + Duration::from_secs(3);
    assert!(gate.try_begin(t3, epochs, false).is_ok());
    let epochs_after = SoftReclaimEpochs { retired_heaps: epochs.retired_heaps + 1, ..epochs };
    gate.finish(t3, 0, 4 * MB, epochs_after);
    assert_eq!(gate.zero_yield_streak(), 0);
    assert!(
        gate.try_begin(t3, epochs_after, false).is_ok(),
        "progress epoch advancing during reclaim must allow immediate retry"
    );
    gate.finish(t3, 16 * MB, 4 * MB, epochs_after);
    assert_eq!(gate.zero_yield_streak(), 0);
    // Even after a good-yield pass, the 250 ms burst guard suppresses immediate same-frame storms.
    assert!(gate.try_begin(t3 + Duration::from_millis(100), epochs_after, false).is_err());
    assert!(gate.try_begin(t3 + SOFT_RECLAIM_BURST_GUARD, epochs_after, false).is_ok());
    gate.cancel();

    // 3. Soft reclaim scope uses actual segment budgets & host RAM/commit floors (never conflating
    //    `L0 cap` withholding with combined OS total pressure): when local is over OS budget
    //    (5285 / 5226 MB) while non-local has 2.59 GB free (4806 / 7395 MB) and host RAM is 600 MB
    //    (>= 256 MB floor) with 9 GB commit, scope MUST stay `local-only`.
    let cfg = BudgetConfig {
        local_bytes: None,
        local_os_margin_bytes: Some(192 * MB),
        local_os_margin_auto: false,
        total_headroom_bytes: Some(512 * MB),
    };
    let sample_local_only = MemorySample {
        local_usage: 5285 * MB,
        local_os_budget: 5226 * MB,
        non_local_usage: 4806 * MB,
        non_local_os_budget: 7395 * MB,
    };
    let host_600 = Some(HostMemoryAvail { avail_phys: 600 * MB, avail_commit: 9000 * MB });
    assert_eq!(
        soft_reclaim_scope_for_sample(false, Some(sample_local_only), 0, 4 * MB, cfg, host_600, false, false),
        ReclaimScope { local: true, non_local: false, host_ram: false },
        "local-over-budget with 2.59 GB free non-local and 600 MB host RAM must stay local-only"
    );
    // Dropping host physical RAM below 256 MB floor enables `host_ram` trim, while keeping
    // `scope.non_local == false` so `SoftBudgetReclaimGate` STILL backs off exponentially up to 15 s!
    let host_200 = Some(HostMemoryAvail { avail_phys: 200 * MB, avail_commit: 9000 * MB });
    let host_only_scope =
        soft_reclaim_scope_for_sample(false, Some(sample_local_only), 0, 4 * MB, cfg, host_200, false, false);
    assert_eq!(
        host_only_scope,
        ReclaimScope { local: true, non_local: false, host_ram: true }
    );
    assert!(host_only_scope.trims_non_local());
    assert!(!host_only_scope.non_local);
    // Host-RAM-only scope MUST NOT clamp `SoftBudgetReclaimGate` backoff to 2 s: exponential
    // backoff (`2s -> 4s -> 8s -> 15s`) applies because `host_only_scope.non_local == false`.
    assert_eq!(
        soft_budget_reclaim_cooldown(1, host_only_scope.non_local),
        Duration::from_secs(2)
    );
    assert_eq!(
        soft_budget_reclaim_cooldown(2, host_only_scope.non_local),
        Duration::from_secs(4)
    );
    assert_eq!(
        soft_budget_reclaim_cooldown(3, host_only_scope.non_local),
        Duration::from_secs(8)
    );
    assert_eq!(
        soft_budget_reclaim_cooldown(4, host_only_scope.non_local),
        Duration::from_secs(15)
    );
    let mut host_only_gate = SoftBudgetReclaimGate::new();
    let ht0 = Instant::now();
    let hepochs = SoftReclaimEpochs { reclaim_open: 1, backoff_reset: 1, retired_heaps: 1 };
    let mut ht = ht0;
    for expected_wait in [2u64, 4, 8, 15] {
        assert!(host_only_gate.try_begin(ht, hepochs, host_only_scope.non_local).is_ok());
        host_only_gate.finish(ht, 0, 4 * MB, hepochs);
        // Suppressed at 2 s once streak >= 2 (proving NOT clamped to 2 s when host_ram && !non_local).
        if expected_wait > 2 {
            assert!(
                host_only_gate
                    .try_begin(ht + Duration::from_secs(2), hepochs, host_only_scope.non_local)
                    .is_err(),
                "host_ram-only SoftBudget must NOT clamp backoff to 2 s (expected {expected_wait} s)"
            );
        }
        assert!(
            host_only_gate
                .try_begin(
                    ht + Duration::from_secs(expected_wait) - Duration::from_millis(1),
                    hepochs,
                    host_only_scope.non_local
                )
                .is_err()
        );
        ht += Duration::from_secs(expected_wait);
    }
    // Combined OS residency tight or non-local headroom < 512 MB enables `non_local` trim.
    let sample_total_tight = MemorySample { non_local_usage: 6950 * MB, ..sample_local_only };
    let nl_scope =
        soft_reclaim_scope_for_sample(false, Some(sample_total_tight), 0, 4 * MB, cfg, host_600, false, false);
    assert_eq!(
        nl_scope,
        ReclaimScope { local: true, non_local: true, host_ram: false }
    );
    assert_eq!(
        soft_budget_reclaim_cooldown(4, nl_scope.non_local),
        SOFT_RECLAIM_NON_LOCAL_MAX_COOLDOWN
    );
    // Distinct cause labels for telemetry logs.
    assert_eq!(ReclaimCause::Oom.label(), "oom");
    assert_eq!(ReclaimCause::SoftBudget.label(), "soft-budget");
    assert_eq!(ReclaimCause::Worker.label(), "worker");
    assert_eq!(ReclaimCause::OsTrim.label(), "os-trim");
}

#[test]
fn soft_budget_reclaim_telemetry_separates_soft_suppressed_from_oom_recovery() {
    let Ok(dev) = crate::gpu::agility::create_device(
        None,
        windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
    ) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _global = crate::hle::d3d12x::vram::local_budget::test_global_lock();
    // Use an isolated synthetic device key so parallel/prior tests do not share a gate entry.
    let dev_key = 0x7ffe_d312_50f7usize;
    let (oom0, soft0, sup0) = soft_budget_reclaim_stats();

    let first = unsafe { reclaim_for_soft_budget_refusal(&dev, dev_key, 4 << 20) };
    assert_eq!(first, SoftReclaimOutcome::Ran { freed_bytes: 0 });
    let second = unsafe { reclaim_for_soft_budget_refusal(&dev, dev_key, 4 << 20) };
    assert_eq!(second, SoftReclaimOutcome::Suppressed);

    let (oom1, soft1, sup1) = soft_budget_reclaim_stats();
    assert_eq!(oom1, oom0, "soft-budget reclaim must NOT increment OOM counter");
    assert_eq!(soft1, soft0 + 1, "first soft-budget attempt runs once");
    assert_eq!(sup1, sup0 + 1, "immediate repeat soft-budget attempt is suppressed");

    // Genuine OOM recovery ALWAYS runs unconditionally even while the soft gate is in backoff,
    // increments OOM_RECLAIMS_RUN, and resets backoff_reset_epoch so soft reclaim re-opens cleanly.
    unsafe { reclaim_under_pressure(&dev, dev_key) };
    let (oom2, soft2, sup2) = soft_budget_reclaim_stats();
    assert_eq!(oom2, oom1 + 1, "real E_OUTOFMEMORY recovery must increment OOM counter");
    assert_eq!(soft2, soft1);
    assert_eq!(sup2, sup1);

    let after_oom = unsafe { reclaim_for_soft_budget_refusal(&dev, dev_key, 4 << 20) };
    assert!(
        matches!(after_oom, SoftReclaimOutcome::Ran { .. }),
        "reclaim_under_pressure advancing backoff_reset_epoch must re-open soft gate"
    );

    // Verify external wrapper returns false on null device, true on first pass for the real
    // device raw pointer, and false when immediately suppressed on the same device.
    // Pre-flush any pooled reserved resources or empty pools left on the shared singleton CI
    // device by earlier tests so the first soft reclaim does not seal a pool heap and bump
    // `RETIRED_HEAPS_EPOCH` (which intentionally permits an immediate follow-up retry).
    unsafe { reclaim_under_pressure(&dev, dev.as_raw() as usize) };
    let _ = drain_empty_pools_for_test(dev.as_raw() as usize);
    reset_soft_budget_reclaim_gate_for_test(dev.as_raw() as usize);
    assert!(!unsafe { reclaim_for_soft_budget_refusal_for(std::ptr::null_mut(), 4 << 20) });
    assert!(unsafe { reclaim_for_soft_budget_refusal_for(dev.as_raw(), 4 << 20) });
    assert!(!unsafe { reclaim_for_soft_budget_refusal_for(dev.as_raw(), 4 << 20) });
}

#[test]
fn retire_candidates_include_small_tex_heaps_and_sum_separately_from_pools_and_arenas() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

    let mut dev: Option<ID3D12Device> = None;
    if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    }
    let dev = dev.unwrap();
    let hd = D3D12_HEAP_DESC {
        SizeInBytes: 64 << 10,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    if unsafe { dev.CreateHeap(&hd, &mut heap) }.is_err() {
        return crate::gpu::recomp::runner::skip_test("CreateHeap failed");
    }
    let Some(heap) = heap else { return };

    let cands = RetireCandidates {
        pools: Vec::new(),
        arenas: Vec::new(),
        small_tex: vec![crate::hle::d3d12x::small_tex::ReclaimedSmallTexHeap {
            heap,
            bytes: 4 << 20,
            alloc_bytes: 4 << 20,
            is_l0: false,
        }],
    };
    assert!(!cands.is_empty());
    let heaps = cands.into_retiring_heaps();
    assert_eq!(heaps.len(), 1);
    assert_eq!(heaps[0].kind, RetiringHeapKind::SmallTex);
    assert_eq!(heaps[0].bytes, 4 << 20);
    // Must NOT pollute `RETIRE_BYTES` arena/target-pool counters.
    assert_eq!(sum_retiring_heaps(&heaps), (0, 0));
}

#[test]
fn mapped_dirty_retry_epoch_resets_when_headroom_returns_or_cooldown_elapses() {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    // 1. Pure state-machine checks:
    let t0 = std::time::Instant::now();
    // Stale pause with empty mapped_dirty clears immediately.
    assert!(should_reset_mapped_dirty_retry_epoch(false, Some(7), Some(t0), true, 7, t0, true));
    // Same epoch + still over ceiling + < 1 s stays paused (no reserve hammering).
    assert!(!should_reset_mapped_dirty_retry_epoch(
        true,
        Some(7),
        Some(t0),
        true,
        7,
        t0 + std::time::Duration::from_millis(500),
        true,
    ));
    // Dropping below local ceiling wakes immediately even when reclaim_open_epoch did NOT advance.
    assert!(should_reset_mapped_dirty_retry_epoch(true, Some(7), Some(t0), true, 7, t0, false));
    // Under-ceiling refusal (e.g. TotalResidency) respects 250 ms cooldown before retrying.
    assert!(!should_reset_mapped_dirty_retry_epoch(
        true,
        Some(7),
        Some(t0),
        false,
        7,
        t0 + std::time::Duration::from_millis(100),
        false,
    ));
    assert!(should_reset_mapped_dirty_retry_epoch(
        true,
        Some(7),
        Some(t0),
        false,
        7,
        t0 + MAPPED_DIRTY_HEADROOM_COOLDOWN,
        false,
    ));
    // Persistent over-ceiling pause still recovers after 1 s bounded periodic cooldown.
    assert!(should_reset_mapped_dirty_retry_epoch(
        true,
        Some(7),
        Some(t0),
        true,
        7,
        t0 + MAPPED_DIRTY_PERIODIC_COOLDOWN,
        true,
    ));
    // Advancing reclaim_open_epoch always wakes immediately.
    assert!(should_reset_mapped_dirty_retry_epoch(true, Some(7), Some(t0), true, 8, t0, true));

    // 2. End-to-end `before_execute` integration on `Pages`:
    let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _alias_on = set_alias_invalidate_for_test(true);
    let _hard_on = set_test_hard_reclaim_enabled(true);
    let _hard_none = set_test_hard_pressure_level(HardPressureLevel::None);
    unsafe {
        let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        };
        super::super::super::real::adopt(dev.as_raw(), super::super::super::real::Kind::Device);
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        let mut raw = std::ptr::null_mut();
        let hr = place_pages(dev.as_raw(), 0x7_4000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, riid, &mut raw);
        if hr.is_none_or(|hr| hr < 0) || raw.is_null() {
            return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
        }
        let resource = ID3D12Resource::from_raw(raw);
        let key = resource.as_raw() as usize;
        let dev_key = dev.as_raw() as usize;
        let epoch0 = local_budget_reclaim_open_epoch();

        // Pause `mapped_dirty` while over local budget at `epoch0`: stays paused on immediate submit.
        let over_on = set_test_local_over_budget(true);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.mark_mapped_dirty(key);
            p.pause_mapped_dirty_retries(epoch0, std::time::Instant::now(), true);
        }
        before_execute(&queue);
        {
            let g = PAGES.lock().unwrap();
            let p = g.get(&dev_key).and_then(Option::as_ref).unwrap();
            assert!(p.mapped_dirty.contains(&key), "while still over ceiling within cooldown, pause holds");
            assert_eq!(p.mapped_dirty_retry_epoch, Some(epoch0));
        }

        // Drop below local ceiling with ZERO `reclaim_open_epoch` advance -> `before_execute` resets pause and retries!
        drop(over_on);
        let over_off = set_test_local_over_budget(false);
        before_execute(&queue);
        {
            let g = PAGES.lock().unwrap();
            let p = g.get(&dev_key).and_then(Option::as_ref).unwrap();
            assert!(!p.mapped_dirty.contains(&key), "headroom return must clear wedged mapped_dirty retry");
            assert_eq!(p.mapped_dirty_retry_epoch, None);
        }
        drop(over_off);

        // Also verify bounded periodic cooldown un-wedges even while still over local ceiling.
        let _over_still = set_test_local_over_budget(true);
        {
            let mut g = PAGES.lock().unwrap();
            let p = g.get_mut(&dev_key).and_then(Option::as_mut).unwrap();
            p.mark_mapped_dirty(key);
            p.pause_mapped_dirty_retries(
                epoch0,
                std::time::Instant::now() - MAPPED_DIRTY_PERIODIC_COOLDOWN,
                true,
            );
        }
        before_execute(&queue);
        {
            let g = PAGES.lock().unwrap();
            let p = g.get(&dev_key).and_then(Option::as_ref).unwrap();
            assert!(!p.mapped_dirty.contains(&key), "periodic cooldown must un-wedge mapped_dirty");
            assert_eq!(p.mapped_dirty_retry_epoch, None);
        }

        drop(resource);
        sweep_idle_pages_for_test(dev_key);
    }
}

#[test]
fn worker_and_os_trim_local_only_wait_budgets_raise_queues_idle_to_45ms_without_affecting_render_thread() {
    let local_only = ReclaimScope { local: true, non_local: false, host_ram: false };
    let host_ram_only = ReclaimScope { local: true, non_local: false, host_ram: true };
    for scope in [local_only, host_ram_only, ReclaimScope::ALL] {
        let render_budgets = reclaim_wait_budgets_for_cause(scope, ReclaimCause::SoftBudget);
        assert_eq!(render_budgets.queues_idle, Duration::from_millis(4));
        assert_eq!(render_budgets.total_cap, Some(Duration::from_millis(16)));
    }

    for cause in [ReclaimCause::Worker, ReclaimCause::OsTrim] {
        for scope in [local_only, host_ram_only, ReclaimScope::ALL] {
            let b = reclaim_wait_budgets_for_cause(scope, cause);
            assert_eq!(b.queues_idle, Duration::from_millis(45));
            assert_eq!(b.total_cap, Some(Duration::from_millis(80)));
            let prior = b.reclaim_views_max_wall
                + b.mip_trim_queue_wait
                + b.pre_late_release
                + b.held_unmaps
                + b.pages_fence
                + b.queues_idle
                + b.post_late_release;
            assert!(b.total_cap.unwrap().saturating_sub(prior) >= Duration::from_millis(5));
        }
    }

    let oom = reclaim_wait_budgets_for_cause(ReclaimScope::ALL, ReclaimCause::Oom);
    assert_eq!(oom.total_cap, None);
    assert_eq!(oom.queues_idle, Duration::from_millis(150));
}

/// Useless full OOM passes keep a bounded share of the time, and one that helps ends the rest.
#[test]
fn oom_reclaims_rest_after_passes_that_did_not_help() {
    use std::time::Duration;
    let t0 = std::time::Instant::now();
    let pass = Duration::from_millis(250);
    let mut r = OomRest::new();
    let (mut now, mut spent) = (t0, Duration::ZERO);
    while now - t0 < Duration::from_secs(120) {
        if r.may_run(now) {
            now += pass;
            spent += pass;
            r.done(now, pass, false);
        } else {
            now += Duration::from_millis(5);
        }
    }
    assert!(spent < Duration::from_secs(6), "{spent:?} of 120 s");
    assert!(r.skipped() > 0);

    // the rest never passes its cap, however long a pass took
    let mut r = OomRest::new();
    r.done(t0, Duration::from_secs(60), false);
    assert!(!r.may_run(t0 + OomRest::MAX - Duration::from_millis(1)));
    assert!(r.may_run(t0 + OomRest::MAX));

    // memory came back: the next failure runs its pass at once, and rests from the start again
    r.done(t0 + OomRest::MAX, pass, true);
    assert!(r.may_run(t0 + OomRest::MAX));
    r.done(t0, Duration::from_millis(1), false);
    assert!(!r.may_run(t0 + OomRest::MIN - Duration::from_millis(1)));
    assert!(r.may_run(t0 + OomRest::MIN));
}

#[test]
fn oom_rest_classes_are_isolated() {
    use std::time::Duration;
    let dev = 0xCAFE_5024usize;
    let t0 = std::time::Instant::now();
    let pass = Duration::from_millis(400);
    let mut rests: std::collections::HashMap<(usize, OomClass), OomRest> =
        std::collections::HashMap::new();

    rests.entry((dev, OomClass::Upload)).or_default().done(t0, pass, false);
    assert!(!rests.entry((dev, OomClass::Upload)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::SmallHeap)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::Deferred)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::Title)).or_default().may_run(t0 + Duration::from_millis(100)));

    // A resting multi-MiB small-texture heap must NOT deny a 64 KiB Deferred bind or Title alloc.
    rests.entry((dev, OomClass::SmallHeap)).or_default().done(t0, pass, false);
    assert!(!rests.entry((dev, OomClass::SmallHeap)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::Deferred)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::Title)).or_default().may_run(t0 + Duration::from_millis(100)));

    rests.entry((dev, OomClass::Deferred)).or_default().done(t0, pass, false);
    assert!(!rests.entry((dev, OomClass::Deferred)).or_default().may_run(t0 + Duration::from_millis(100)));
    assert!(rests.entry((dev, OomClass::Title)).or_default().may_run(t0 + Duration::from_millis(100)));
}

#[test]
fn oom_rest_bounds_100_failing_upload_allocations_and_recovers_when_memory_returns() {
    use std::time::Duration;
    let t0 = std::time::Instant::now();
    let pass = Duration::from_millis(400);
    let mut r = OomRest::new();
    let mut now = t0;
    let mut runs = 0u64;
    for _ in 0..100 {
        if r.may_run(now) {
            runs += 1;
            now += pass;
            r.done(now, pass, false);
        } else {
            now += Duration::from_millis(100);
        }
    }
    assert!(runs <= 3, "100 failing uploads at 100 ms spacing ran {runs} passes");
    assert_eq!(runs + r.skipped(), 100);
    assert!(r.skipped() >= 95);

    // Memory returns: helped=true clears the rest immediately.
    r.done(now, pass, true);
    assert!(r.may_run(now));
}

#[test]
fn reclaim_by_cause_formats_oom_caller_labels() {
    let empty_causes = [ReclaimCauseStats::default(); 4];
    let empty_callers = [OomCallerStats::default(); OomCaller::COUNT];
    assert_eq!(format_reclaim_by_cause_line_with_callers(&empty_causes, &empty_callers), None);

    let mut causes = [ReclaimCauseStats::default(); 4];
    causes[ReclaimCause::Oom as usize] = ReclaimCauseStats {
        calls: 5,
        total_ns: 1_500_000_000,
        max_ns: 650_000_000,
        local_freed_bytes: 16 << 20,
        staging_trimmed_bytes: 0,
    };
    let mut callers = [OomCallerStats::default(); OomCaller::COUNT];
    callers[OomCaller::Upload as usize] = OomCallerStats {
        calls: 2,
        skipped: 14,
        total_ns: 900_000_000,
        max_ns: 500_000_000,
    };
    callers[OomCaller::SmallTex as usize] = OomCallerStats {
        calls: 1,
        skipped: 7,
        total_ns: 400_000_000,
        max_ns: 400_000_000,
    };
    callers[OomCaller::Placement as usize] = OomCallerStats {
        calls: 2,
        skipped: 0,
        total_ns: 200_000_000,
        max_ns: 120_000_000,
    };
    let line = format_reclaim_by_cause_line_with_callers(&causes, &callers).unwrap();
    assert!(line.starts_with("reclaim_by_cause: oom(calls=5,"), "{line}");
    assert!(line.contains("oom_callers: "), "{line}");
    assert!(line.contains("upload(calls=2, skip=14, total=900.0ms, max=500.0ms)"), "{line}");
    assert!(line.contains("small_tex(calls=1, skip=7, total=400.0ms, max=400.0ms)"), "{line}");
    assert!(line.contains("placement(calls=2, skip=0, total=200.0ms, max=120.0ms)"), "{line}");
    assert!(!line.contains("deferred("), "zero caller must be omitted: {line}");
    assert!(!line.contains("device("), "zero caller must be omitted: {line}");
    assert!(!line.contains("other("), "zero caller must be omitted: {line}");

    // Skips alone still emit a status line so resting callers are visible.
    let skip_only = format_reclaim_by_cause_line_with_callers(&empty_causes, &callers).unwrap();
    assert!(skip_only.starts_with("reclaim_by_cause: oom_callers: "), "{skip_only}");
}

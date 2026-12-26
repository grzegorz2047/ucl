use super::*;

/// An internal wait shows in the watchdog's summary while its fence is short of the value,
/// and is gone from it once the fence gets there.
#[test]
fn an_internal_wait_is_listed_until_its_fence_reaches_the_value() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let queue = fence.as_raw() as usize; // any address no real queue has
        note_internal_wait(queue, "test wait 7d1c", &fence, 3);
        let s = internal_waits_summary();
        assert!(s.contains("test wait 7d1c >= 0x3 (done 0x0"), "{s}");
        fence.Signal(3).unwrap();
        let s = internal_waits_summary();
        assert!(!s.contains("test wait 7d1c"), "{s}");
    }
}

#[test]
fn copy_scratch_budget_counts_resources_until_gpu_completion() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let first: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        first.Close().unwrap();
        let second: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut cache = CopyScratchCache::default();
        let small = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
        let first_raw = first.as_raw();
        let second_raw = second.as_raw();

        let initial = cache.acquire(first_raw, small).unwrap();
        assert_eq!(cache.acquire(first_raw, MAX_COPY_SCRATCH), Some(initial));
        let scratch = cache.active.get_mut(&(first_raw as usize)).unwrap();
        scratch.recorded = false;
        scratch.marks.insert(fence.as_raw() as usize, (fence.clone(), 1));
        assert!(cache.acquire(first_raw, MAX_COPY_SCRATCH).is_none());
        fence.Signal(1).unwrap();
        assert_eq!(cache.acquire(first_raw, MAX_COPY_SCRATCH).unwrap().1, MAX_COPY_SCRATCH);
        assert_eq!(cache.bytes, MAX_COPY_SCRATCH);
        assert!(cache.acquire(second_raw, small).is_none());

        let scratch = cache.active.get_mut(&(first_raw as usize)).unwrap();
        scratch.marks.insert(fence.as_raw() as usize, (fence.clone(), 2));
        cache.release(first_raw as usize);
        assert!(!cache.active.contains_key(&(first_raw as usize)));
        assert!(cache.acquire(second_raw, small).is_none());
        fence.Signal(2).unwrap();
        assert!(cache.acquire(second_raw, small).is_some());
        assert_eq!(cache.bytes, small);
        cache.release(second_raw as usize);
        assert_eq!(cache.bytes, 0);
    }
}

/// A new list at the address of one whose release was not seen does not go on with that one's
/// scratch buffer, which the GPU may still use.
#[test]
fn a_new_list_takes_no_copy_scratch_of_an_earlier_one() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (raw, key) = (list.as_raw(), list.as_raw() as usize);
        let small = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
        {
            let mut cache = COPY_SCRATCH.lock().unwrap();
            cache.acquire(raw, small).unwrap();
            let scratch = cache.active.get_mut(&key).unwrap();
            scratch.marks.insert(fence.as_raw() as usize, (fence.clone(), 1));
        }
        on_create(raw, alloc.as_raw() as usize, 0, ty);
        // Read under the lock, assert after it: a failed assert while holding the lock poisons
        // COPY_SCRATCH, the list's Release hook (`real::cl_release`) then panics on it while the
        // test unwinds, and that aborts the whole test binary.
        let (active, released) = {
            let cache = COPY_SCRATCH.lock().unwrap();
            (cache.active.contains_key(&key), !cache.released.is_empty())
        };
        assert!(!active, "the new list starts without one");
        assert!(released, "the GPU may still use it: it stays until the fence");
        fence.Signal(1).unwrap();
        on_release(key);
        super::super::super::alloc_pool::forget(alloc.as_raw() as usize);
    }
}

static RESET_TEST_HR: AtomicU32 = AtomicU32::new(0);
static RESET_TEST_REPLACEMENT_VT: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn reset_test_native(this: *mut c_void, _alloc: usize, _pso: usize) -> i32 {
    *(this as *mut usize) = RESET_TEST_REPLACEMENT_VT.load(Ordering::SeqCst) as usize;
    RESET_TEST_HR.load(Ordering::SeqCst) as i32
}

#[test]
fn nested_occlusion_queries_end_the_outer_one_early() {
    let ty = D3D12_QUERY_TYPE_OCCLUSION;
    let mut o = Occlusion::default();
    assert_eq!(o.begin((1, 0), ty), None);
    assert_eq!(o.begin((1, 1), ty), Some(((1, 0), ty)), "the outer one ends on the PC");
    assert_eq!(o.end((1, 1)), (true, false), "inner: a real query");
    // more per-object queries inside the same outer one
    assert_eq!(o.begin((1, 2), ty), None);
    assert_eq!(o.end((1, 2)), (true, false));
    assert_eq!(o.end((1, 0)), (false, true), "outer: already ended");
    // overlapping, not nested: A, B, end A, end B
    assert_eq!(o.begin((1, 3), ty), None);
    assert_eq!(o.begin((1, 4), ty), Some(((1, 3), ty)));
    assert_eq!(o.end((1, 3)), (false, true));
    assert_eq!(o.end((1, 4)), (true, false));
    assert!(o.active.is_none() && o.ended_early.is_empty());
    assert_eq!(o.end((1, 9)), (true, false), "a query not begun here: the PC's call");
    // kickoff ends active query early so EndQuery later resolves it as visible
    assert_eq!(o.begin((1, 5), D3D12_QUERY_TYPE_BINARY_OCCLUSION), None);
    assert_eq!(o.end_active_early(), Some(((1, 5), D3D12_QUERY_TYPE_BINARY_OCCLUSION)));
    assert_eq!(o.end((1, 5)), (false, true));
}

#[test]
fn reset_commits_state_only_after_native_success_and_always_restores_vtable() {
    let mut native = vec![0usize; PC_RESET + 1];
    native[PC_RESET] = reset_test_native as usize;
    let extended = [native.as_ptr() as usize, 0usize];
    let ext = unsafe { extended.as_ptr().add(1) as usize };
    let replacement = 0x1234_5678usize;
    let mut object = [ext];
    let list = object.as_mut_ptr() as *mut c_void;
    let key = list as usize;

    unsafe { on_create(list, 0x111, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    LISTS.with_if_present(key, |s| {
        s.allocator = 0x111;
        s.bound_pso = 0x222;
        s.depth_bias = Some(DepthBias::new(-3.5, 0.25, 2.0));
        s.native_bias = DepthBias::new(-4.5, 0.5, 3.0);
        s.pso_dirty = true;
        s.using_fallback_pso = true;
        s.index_buffer = Some(D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: 0x5000,
            SizeInBytes: 12,
            Format: DXGI_FORMAT_R32_UINT,
        });
        s.depth_bounds = Some((0.25, 0.75));
        s.written_ranges.insert(WriteProducer::InSegmentGpu, 0x6000, 0x10);
    }).unwrap();
    super::super::super::bind::seed_reset_state_for_test(list, 0x111, 0x222, vec![0x4444]);
    RESET_TEST_REPLACEMENT_VT.store(replacement as u64, Ordering::SeqCst);

    super::super::super::sparse::name_for_test(key);
    RESET_TEST_HR.store(0x8000_4005, Ordering::SeqCst);
    assert!(unsafe { reset_x(list, 0x333, 0x555) } < 0);
    assert!(super::super::super::sparse::names_anything(key), "the old recording may still be submitted");
    let failed_backing = super::super::super::alloc_pool::recording_backing_for_test(key);
    assert_eq!(object[0], ext);
    LISTS.with_if_present(key, |s| {
        assert_eq!((s.allocator, s.bound_pso), (0x111, 0x222));
        assert_eq!(s.depth_bias, Some(DepthBias::new(-3.5, 0.25, 2.0)));
        assert_eq!(s.native_bias, DepthBias::new(-4.5, 0.5, 3.0));
        assert!(s.pso_dirty && s.using_fallback_pso);
        assert_eq!(s.index_buffer.as_ref().unwrap().BufferLocation, 0x5000);
        assert_eq!(s.depth_bounds, Some((0.25, 0.75)));
        assert_eq!(s.written_ranges.in_segment_gpu.ranges, BTreeMap::from([(0x6000, 0x6010)]));
    }).unwrap();
    assert_eq!(
        super::super::super::bind::reset_state_for_test(list),
        (0x111, 0x222, vec![1, 2, 3, 4], vec![5, 6, 7, 8], vec![0x4444])
    );
    assert!(super::super::super::console_list::take_pending_for_test(0x111).is_empty());

    RESET_TEST_HR.store(0, Ordering::SeqCst);
    assert_eq!(unsafe { reset_x(list, 0x333, 0x555) }, 0);
    assert!(!super::super::super::sparse::names_anything(key));
    let successful_backing = super::super::super::alloc_pool::recording_backing_for_test(key);
    assert_eq!(object[0], ext);
    LISTS.with_if_present(key, |s| {
        assert_eq!((s.allocator, s.bound_pso), (0x333, 0x555));
        assert!(s.depth_bias.is_none() && s.index_buffer.is_none() && s.depth_bounds.is_none());
        assert!(!s.pso_dirty && !s.using_fallback_pso && s.written_ranges.is_empty());
    }).unwrap();
    assert_eq!(
        super::super::super::bind::reset_state_for_test(list),
        (0x333, 0x555, Vec::new(), Vec::new(), Vec::new())
    );
    assert_eq!(super::super::super::console_list::take_pending_for_test(0x111), vec![0x4444]);

    LISTS.remove(key);
    super::super::super::bind::remove_state_for_test(list);
    // (the list first: an allocator it still records on would be released as a COM object once
    // a list of another test at this address goes)
    super::super::super::alloc_pool::forget_list(key);
    unsafe {
        super::super::super::alloc_pool::forget(0x111);
        super::super::super::alloc_pool::forget(0x333);
    }
    assert_eq!(failed_backing, Some(0x111), "failed Reset must keep holding the old recording's allocator");
    assert_eq!(successful_backing, Some(0x333), "only successful Reset moves the recording to its new allocator");
}

unsafe extern "system" fn reset_ok_native(_this: *mut c_void, _alloc: usize, _pso: usize) -> i32 {
    0
}

/// A list reset on a title allocator that stands for another PC allocator (`alloc_pool`)
/// records on that one, and what the recording puts in unified memory is held for it after
/// the next Reset – not for the title's allocator, whose own submits the GPU may have passed
/// while this one's still run (#1358).
#[test]
fn a_recordings_memory_is_held_for_the_pc_allocator_it_is_on() {
    let mut native = vec![0usize; PC_RESET + 1];
    native[PC_RESET] = reset_ok_native as usize;
    let extended = [native.as_ptr() as usize, 0usize];
    let ext = unsafe { extended.as_ptr().add(1) as usize };
    let mut object = [ext];
    let list = object.as_mut_ptr() as *mut c_void;
    let key = list as usize;
    let ids = Box::new([0u8; 4]);
    let title = ids.as_ptr() as usize;
    let (pc, other, block) = (title + 1, title + 2, title + 3);
    super::super::super::alloc_pool::stand_in_for_test(title, pc);
    unsafe { on_create(list, title, 0, D3D12_COMMAND_LIST_TYPE_DIRECT) };

    assert_eq!(unsafe { reset_x(list, title, 0) }, 0);
    let recording_on = super::super::super::bind::reset_state_for_test(list).0;
    super::super::super::bind::seed_reset_state_for_test(list, recording_on, 0, vec![block]);
    assert_eq!(unsafe { reset_x(list, other, 0) }, 0);
    let held_for_pc = super::super::super::console_list::take_pending_for_test(pc);
    let held_for_title = super::super::super::console_list::take_pending_for_test(title);

    LISTS.remove(key);
    super::super::super::bind::remove_state_for_test(list);
    super::super::super::alloc_pool::stand_in_for_test(title, title);
    super::super::super::alloc_pool::forget_list(key); // (before its allocators, which are no COM objects)
    unsafe {
        super::super::super::alloc_pool::forget(title);
        super::super::super::alloc_pool::forget(pc);
        super::super::super::alloc_pool::forget(other);
    }
    assert_eq!(recording_on, pc, "the recording is on the PC allocator the title's allocator stands for");
    assert_eq!(held_for_pc, vec![block]);
    assert!(held_for_title.is_empty());
}

/// #1452: the title Resets its list and submits the new recording while the GPU still runs
/// the previous one (held here by a queue Wait on a fence not yet signalled). The new
/// recording must be on another PC list (the PC forbids submitting one again before its last
/// submit is done, debug layer id 553), also the times after (not on a stand-in moved to the
/// spares while its submit runs); once the GPU is done, the list
/// records on its own PC list again. Both ways a title Resets: the list's #10, and the newer
/// console layout's #139, which goes through the list's thunk to the PC list it records on
/// (`reset_x` on that one) – the retail title's way, which the stand-in did not see at first.
#[test]
fn a_reset_while_the_last_submit_runs_records_on_another_pc_list() {
    let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    for newer_layout in [false, true] {
        reset_while_the_last_submit_runs(&dev, newer_layout);
    }
}

fn reset_while_the_last_submit_runs(dev: &ID3D12Device, newer_layout: bool) {
    unsafe {
        let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
        let a = alloc.as_raw() as usize;
        let primary = dev.CreateCommandList::<_, _, ID3D12GraphicsCommandList>(0, ty, &alloc, None).unwrap().into_raw();
        real::adopt(primary, real::Kind::CommandList);
        on_create(primary, a, 0, ty);
        super::super::super::bind::reset(primary, a, 0);
        let w = super::super::super::title_list::wrap(primary);
        let slot = |i: usize| *(*(w as *const *const usize)).add(i);
        let close: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(slot(9));
        let reset_10: unsafe extern "system" fn(*mut c_void, usize, usize) -> i32 = std::mem::transmute(slot(10));
        // #139 (allocator, NULL, 0): the thunk passes the PC list last recorded on (`F_BACKING`)
        let reset = |w: *mut c_void, a: usize, pso: usize, last: *mut c_void| if newer_layout { reset_x(last, a, pso) } else { reset_10(w, a, pso) };
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(slot(2));
        let exec: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void) =
            std::mem::transmute(*(*(q.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        // Close, then submit as ExecuteCommandLists does: the PC lists the title's list stands for
        let submit = || {
            assert_eq!(close(w), 0);
            let mut segs = Vec::new();
            assert!(super::super::super::title_list::push_segments(w, &mut segs));
            let again = super::super::super::alloc_pool::note_resubmits(q.as_raw(), &segs);
            exec(q.as_raw(), segs.len() as u32, segs.as_ptr());
            super::super::super::alloc_pool::executed(q.as_raw(), &segs);
            (segs, again)
        };

        q.Wait(&gate, 1).unwrap();
        let (first, _) = submit();
        assert_eq!(first, vec![primary]);
        assert_eq!(reset(w, a, 0, first[0]), 0);
        let (second, again) = submit();
        assert_eq!(reset(w, a, 0, second[0]), 0);
        let (third, again3) = submit();
        // the first stand-in is a spare now, its submit still on the GPU
        assert_eq!(reset(w, a, 0, third[0]), 0);
        let (more, again4) = submit();
        gate.Signal(1).unwrap();
        q.Signal(&done, 1).unwrap();
        crate::gpu::fence::wait(&done, 1, &dev, None, 5000).expect("the queue finishes");
        assert_eq!(reset(w, a, 0, more[0]), 0);
        let (fourth, _) = submit();
        q.Signal(&done, 2).unwrap();
        crate::gpu::fence::wait(&done, 2, &dev, None, 5000).expect("the queue finishes");
        let removed = dev.GetDeviceRemovedReason();
        assert_eq!(release(w), 0);

        let how = if newer_layout { "Reset #139" } else { "Reset #10" };
        assert_eq!(second.len(), 1);
        assert_ne!(second[0], primary, "{how}: the new recording must not be on the PC list still on the GPU");
        assert_eq!(again, 0, "{how}: no PC list is submitted while its last submit runs");
        assert_eq!(third.len(), 1);
        assert!(third[0] != primary && third[0] != second[0], "{how}: nor on the one standing in, also still on the GPU");
        assert_eq!(again3, 0, "{how}");
        assert_eq!(more.len(), 1);
        assert!(![primary, second[0], third[0]].contains(&more[0]), "{how}: nor on a spare whose submit is still on the GPU");
        assert_eq!(again4, 0, "{how}");
        assert_eq!(fourth, vec![primary], "{how}: once the GPU is done the list records on its own PC list");
        assert!(removed.is_ok());
    }
}

#[test]
fn sharded_lists_concurrent_access_and_aba_release_safety() {
    use std::sync::{Arc, Barrier};

    // 1. Concurrent multi-thread insert/lookup/mutate/reset/release across all 64 shards.
    const THREADS: usize = 8;
    const LISTS_PER_THREAD: usize = 16;
    const BASE: usize = 0x7A00_0000;
    let start = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for t in 0..THREADS {
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            for iter in 0..4usize {
                for i in 0..LISTS_PER_THREAD {
                    let key = BASE + (t * LISTS_PER_THREAD + i) * 64 + 8;
                    let ptr = key as *mut c_void;
                    let alloc = 0xB000 + t * 100 + i;
                    let ty = if (i + iter) % 2 == 0 {
                        D3D12_COMMAND_LIST_TYPE_DIRECT
                    } else {
                        D3D12_COMMAND_LIST_TYPE_COMPUTE
                    };
                    unsafe { on_create(ptr, alloc, iter + 1, ty) };
                    assert_eq!(LISTS.tracked_type(key), Some(ty));
                    LISTS.with(key, |s| {
                        assert_eq!(s.allocator, alloc);
                        assert_eq!(s.bound_pso, iter + 1);
                        s.bound_pso = iter + 100;
                    });
                    assert_eq!(LISTS.with_if_present(key, |s| s.bound_pso), Some(iter + 100));
                    clear_segment_state(key);
                    assert_eq!(LISTS.with_if_present(key, |s| (s.allocator, s.bound_pso)), Some((alloc, 0)));
                    on_release(key);
                    assert!(!LISTS.contains(key));
                    assert_eq!(LISTS.tracked_type(key), None);
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("sharded LISTS worker panicked");
    }

    // 2. Explicit ABA test: thread A caches key in its 4-entry TLS cache; thread B releases
    //    `key` and re-creates a brand-new list at the exact same address. Thread A's next lookup
    //    MUST detect `live == false` on the stale TLS entry and observe thread B's new state.
    let aba_key = 0x7A99_0040usize;
    let aba_ptr = aba_key as *mut c_void;
    unsafe { on_create(aba_ptr, 0x1111, 0xAAAA, D3D12_COMMAND_LIST_TYPE_DIRECT) };
    // Prime this thread's TLS cache with the first generation entry.
    assert_eq!(LISTS.with_if_present(aba_key, |s| (s.allocator, s.bound_pso)), Some((0x1111, 0xAAAA)));

    // Another thread releases the old list and re-creates a new list at the exact same pointer.
    std::thread::spawn(move || {
        on_release(aba_key);
        unsafe { on_create(aba_key as *mut c_void, 0x2222, 0xBBBB, D3D12_COMMAND_LIST_TYPE_COMPUTE) };
    })
    .join()
    .expect("ABA replacer thread");

    // Current thread still held old Arc in TLS, but `live == false` forces shard refresh.
    assert_eq!(LISTS.tracked_type(aba_key), Some(D3D12_COMMAND_LIST_TYPE_COMPUTE));
    assert_eq!(
        LISTS.with_if_present(aba_key, |s| {
            let prev = (s.allocator, s.bound_pso);
            s.bound_pso = 0xCCCC;
            prev
        }),
        Some((0x2222, 0xBBBB))
    );
    // Mutation landed on the new live entry, not the dead one.
    LISTS.clear_tls_cache_for_test();
    assert_eq!(LISTS.with_if_present(aba_key, |s| s.bound_pso), Some(0xCCCC));
    on_release(aba_key);
    assert!(!LISTS.contains(aba_key));
}

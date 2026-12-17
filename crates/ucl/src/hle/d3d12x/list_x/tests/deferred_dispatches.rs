use super::*;

#[test]
fn a_dispatch_with_a_pipeline_still_building_waits_at_the_submit() {
    use super::super::super::{bind, pso_async, title_list};
    use std::time::{Duration, Instant};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            let warp = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>());
            if warp.and_then(|w| D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev)).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
        }
        let dev = dev.unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let raw: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let standin = 0x7E57_D001usize;
        static BUILD: AtomicBool = AtomicBool::new(false);
        pso_async::submit(
            standin,
            true,
            Box::new(|| {
                let t = Instant::now();
                while !BUILD.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(10) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                0
            }),
        );
        let pc0 = raw.into_raw();
        real::adopt(pc0, real::Kind::CommandList);
        on_create(pc0, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        bind::reset(pc0, alloc.as_raw() as usize, standin);
        let wrap = title_list::wrap(pc0);

        const DISPATCHES: usize = 210;
        let mut segs = vec![pc0];
        for n in 1..=DISPATCHES {
            let t = Instant::now();
            bind::dispatch(*segs.last().unwrap(), 1, 1, 1);
            assert!(t.elapsed() < Duration::from_millis(700), "dispatch {n} waited for the build ({:?})", t.elapsed());
            segs.clear();
            assert!(title_list::push_segments(wrap, &mut segs));
        }
        assert_eq!(segs.len(), 1 + 2 * DISPATCHES, "the list before each dispatch, the dispatch, the list after it");
        assert!(pso_async::is_pending(standin));

        let close_fn: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(9));
        assert_eq!(close_fn(wrap), 0);
        assert!(pso_async::is_pending(standin), "Close waited for the build");

        let skipped = bind::counts_snapshot()[4];
        let build = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            BUILD.store(true, Ordering::Release);
        });
        record_deferred(wrap);
        assert!(!pso_async::is_pending(standin), "the submit waits for the build");
        assert!(bind::counts_snapshot()[4] > skipped, "the dispatch of a build that failed is skipped, at the submit");
        build.join().unwrap();

        type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        let exec: ExecFn = std::mem::transmute(*(*(queue.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
        exec(queue.as_raw(), segs.len() as u32, segs.as_ptr());
        queue.Signal(&done, 1).unwrap();
        crate::gpu::fence::wait(&done, 1, &dev, None, 2000).expect("the split list runs");

        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(2));
        assert_eq!(rel_fn(wrap), 0);
        let _ = pso_async::released(standin);
    }
}

/// A direct queue, its allocator and a title list wrapped as UCL wraps one, bound to `standin`
/// (None: no adapter).
unsafe fn put_off_rig(standin: usize) -> Option<(ID3D12Device, ID3D12CommandQueue, ID3D12CommandAllocator, *mut c_void, *mut c_void)> {
    use super::super::super::{bind, title_list};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    let mut dev: Option<ID3D12Device> = None;
    if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
        let warp = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>());
        if warp.and_then(|w| D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev)).is_err() {
            return None;
        }
    }
    let dev = dev.unwrap();
    let ty = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() }).unwrap();
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).unwrap();
    let raw: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).unwrap();
    let pc0 = raw.into_raw();
    real::adopt(pc0, real::Kind::CommandList);
    on_create(pc0, alloc.as_raw() as usize, 0, ty);
    bind::reset(pc0, alloc.as_raw() as usize, standin);
    let wrap = title_list::wrap(pc0);
    Some((dev, queue, alloc, pc0, wrap))
}

/// A put-off call whose recording the driver refuses at the submit (its segment's Close
/// fails) is not submitted as it is: the segment goes out empty, the call is dropped, and the
/// rest of the submission runs (its fence is signalled, the device stays).
#[test]
fn a_put_off_call_whose_close_fails_is_not_submitted() {
    use super::super::super::{bind, pso_async, title_list};
    use std::time::{Duration, Instant};
    unsafe {
        let standin = 0x7E57_C105usize;
        static BUILD: AtomicBool = AtomicBool::new(false);
        BUILD.store(false, Ordering::Release);
        pso_async::submit(standin, true, Box::new(|| {
            let t = Instant::now();
            while !BUILD.load(Ordering::Acquire) && t.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(5));
            }
            0
        }));
        let Some((dev, queue, _alloc, pc0, wrap)) = put_off_rig(standin) else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        bind::dispatch(pc0, 1, 1, 1);
        let mut segs = Vec::new();
        assert!(title_list::push_segments(wrap, &mut segs));
        assert_eq!(segs.len(), 3, "the dispatch was put off");

        // the replay's recording fails in the runtime: a query begun and never ended
        let mut heap: Option<ID3D12QueryHeap> = None;
        dev.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_OCCLUSION, Count: 1, NodeMask: 0 }, &mut heap).unwrap();
        let heap = heap.unwrap();
        let h = heap.as_raw() as usize;
        static REFUSED: AtomicU32 = AtomicU32::new(0);
        CLOSE_HOOK.lock().unwrap().push((wrap as usize, Box::new(move |p| {
            pc::<QueryFn>(p, PC_BEGIN_QUERY)(p, h, D3D12_QUERY_TYPE_OCCLUSION, 0);
            let hr = pc::<unsafe extern "system" fn(*mut c_void) -> i32>(p, PC_CLOSE)(p);
            REFUSED.store(hr as u32, Ordering::Release);
            hr
        })));
        let close_fn: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(9));
        assert_eq!(close_fn(wrap), 0);
        let dropped_before = pso_async::put_off_count(pso_async::PutOff::Dropped);
        let recorded_before = pso_async::put_off_count(pso_async::PutOff::Recorded);
        BUILD.store(true, Ordering::Release);
        record_deferred(wrap);
        assert!(
            pso_async::put_off_count(pso_async::PutOff::Dropped) > dropped_before,
            "failed Close must count as PutOff::Dropped"
        );
        assert_eq!(
            pso_async::put_off_count(pso_async::PutOff::Recorded),
            recorded_before,
            "failed Close must never count as PutOff::Recorded"
        );
        assert!(!CLOSE_HOOK.lock().unwrap().iter().any(|h| h.0 == wrap as usize), "the replay closed its segment");
        assert!((REFUSED.load(Ordering::Acquire) as i32) < 0, "the runtime refused the recording ({:#x})", REFUSED.load(Ordering::Acquire));
        // what the submit collects after the replay (`q_execute_command_lists`)
        segs.clear();
        assert!(title_list::push_segments(wrap, &mut segs));
        assert_eq!(segs.len(), 2, "the refused segment is not submitted");

        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        let exec: ExecFn = std::mem::transmute(*(*(queue.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
        exec(queue.as_raw(), segs.len() as u32, segs.as_ptr());
        queue.Signal(&done, 1).unwrap();
        crate::gpu::fence::wait(&done, 1, &dev, None, 2000).expect("the submission runs");
        assert!(dev.GetDeviceRemovedReason().is_ok(), "the device stays");

        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(2));
        rel_fn(wrap);
        let _ = pso_async::released(standin);
    }
}

/// A put-off segment that does not close when it is made is not used: the call waits in its
/// list instead of being put off.
#[test]
fn a_put_off_segment_that_does_not_close_is_not_used() {
    use super::super::super::{bind, pso_async, title_list};
    unsafe {
        let standin = 0x7E57_C106usize;
        static BUILD: AtomicBool = AtomicBool::new(false);
        BUILD.store(false, Ordering::Release);
        pso_async::submit(standin, true, Box::new(|| {
            let t = std::time::Instant::now();
            while !BUILD.load(Ordering::Acquire) && t.elapsed() < std::time::Duration::from_secs(10) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            0
        }));
        let Some((_dev, _queue, _alloc, pc0, wrap)) = put_off_rig(standin) else {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        };
        CLOSE_HOOK.lock().unwrap().push((wrap as usize, Box::new(|p| {
            pc::<unsafe extern "system" fn(*mut c_void) -> i32>(p, PC_CLOSE)(p);
            windows::Win32::Foundation::E_FAIL.0
        })));
        // (the call that is not put off waits for the build in the call; started here, after
        // the device is made, so the build is still going when the call comes)
        let ends = std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(300));
            BUILD.store(true, Ordering::Release);
        });
        bind::dispatch(pc0, 1, 1, 1);
        ends.join().unwrap();
        assert!(!CLOSE_HOOK.lock().unwrap().iter().any(|h| h.0 == wrap as usize), "the put-off segment was closed");
        let mut segs = Vec::new();
        assert!(title_list::push_segments(wrap, &mut segs));
        assert_eq!(segs.len(), 1, "nothing was put off");
        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(2));
        rel_fn(wrap);
        let _ = pso_async::released(standin);
    }
}

/// On the software adapter (the test above opens the default one): two dispatches put off on
/// a title list are recorded at its submit, on the allocator kept on the list's primary PC
/// list, and wait there for the build without being put off again; the segments run.
#[test]
fn put_off_dispatches_wait_at_the_submit_and_run_on_the_software_adapter() {
    use super::super::super::{bind, pso_async, title_list};
    use std::time::Duration;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        let warp = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>());
        if warp.and_then(|w| D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev)).is_err() {
            crate::gpu::recomp::runner::skip_test("no WARP adapter");
            return;
        }
        let dev = dev.unwrap();
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let raw: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &alloc, None).unwrap();
        let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let standin = 0x7E57_D101usize;
        pso_async::submit(
            standin,
            true,
            Box::new(|| {
                std::thread::sleep(Duration::from_millis(500));
                0
            }),
        );
        let pc0 = raw.into_raw();
        real::adopt(pc0, real::Kind::CommandList);
        on_create(pc0, alloc.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        bind::reset(pc0, alloc.as_raw() as usize, standin);
        let wrap = title_list::wrap(pc0);

        let mut segs = vec![pc0];
        for _ in 0..2 {
            bind::dispatch(*segs.last().unwrap(), 1, 1, 1);
            segs.clear();
            assert!(title_list::push_segments(wrap, &mut segs));
        }
        assert_eq!(segs.len(), 5, "the list before each dispatch, the dispatch, the list after it");
        let close_fn: unsafe extern "system" fn(*mut c_void) -> i32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(9));
        assert_eq!(close_fn(wrap), 0);

        assert!(pso_async::is_pending(standin));
        let refused = pso_async::put_off_count(pso_async::PutOff::Refused);
        record_deferred(wrap);
        assert!(!pso_async::is_pending(standin), "the submit waits for the build");
        assert_eq!(pso_async::put_off_count(pso_async::PutOff::Refused), refused, "a dispatch the submit records is not put off again: it waits there");
        let own = LISTS.with_if_present(pc0 as usize, |s| s.own_alloc.clone()).flatten();
        assert!(own.is_some(), "the list's own allocator is kept on its primary PC list");

        type ExecFn = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
        let exec: ExecFn = std::mem::transmute(*(*(queue.as_raw() as *const *const usize)).add(PC_QUEUE_EXECUTE_COMMAND_LISTS));
        exec(queue.as_raw(), segs.len() as u32, segs.as_ptr());
        queue.Signal(&done, 1).unwrap();
        crate::gpu::fence::wait(&done, 1, &dev, None, 2000).expect("the split list runs");

        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*(*(wrap as *const *const usize)).add(2));
        assert_eq!(rel_fn(wrap), 0);
        let _ = pso_async::released(standin);
    }
}

use super::*;

#[test]
fn sync_watchdog_pair_is_set_before_the_thread_starts() {
    static WAKE: OnceLock<(Mutex<()>, Condvar)> = OnceLock::new();
    let mut seen = Vec::new();
    for _ in 0..2 {
        // the thread runs its first line before the spawn returns
        sync_watchdog_pair(&WAKE, || seen.push(std::thread::spawn(|| WAKE.get().is_some()).join().unwrap()));
    }
    assert_eq!(seen, [true]);
}

/// A wait armed between the watchdog's check (no wait armed) and its `cv.wait` wakes it: the
/// watchdog pauses there (`after_check`) until the arm's notify is done, or 200 ms when the
/// notify waits for the lock. A notify that does not take the lock is lost there, and the
/// watchdog sleeps with the wait armed (no "did not complete" release).
#[test]
fn a_wait_armed_during_the_watchdogs_check_wakes_it() {
    use std::sync::{mpsc, Arc};
    let pair = Arc::new((Mutex::new(()), Condvar::new()));
    let armed = Arc::new(AtomicUsize::new(0));
    let (checked_tx, checked_rx) = mpsc::channel();
    let (notified_tx, notified_rx) = mpsc::channel::<()>();
    let (woke_tx, woke_rx) = mpsc::channel();
    let (p, a) = (pair.clone(), armed.clone());
    let watchdog = std::thread::spawn(move || {
        let slept = sync_watchdog_sleep_if_idle(&p, &a, || {
            checked_tx.send(()).unwrap();
            let _ = notified_rx.recv_timeout(Duration::from_millis(200));
        })
        .is_none();
        woke_tx.send(slept).unwrap();
    });
    checked_rx.recv().unwrap();
    armed.fetch_add(1, Ordering::AcqRel);
    notify_sync_watchdog(&pair);
    // (the pause may be over already: then nobody receives this)
    let _ = notified_tx.send(());
    let woke = woke_rx.recv_timeout(Duration::from_secs(2));
    if woke.is_err() {
        // let the thread end before the test fails
        pair.1.notify_one();
    }
    watchdog.join().unwrap();
    assert_eq!(woke, Ok(true), "the watchdog slept through the arm's notify");
    // a wait already armed: no sleep, the lock comes back
    assert!(sync_watchdog_sleep_if_idle(&pair, &armed, || unreachable!()).is_some());
}

/// Submitting a DIRECT list with `Wait64BitValueX(va, >=, 0x677)` BEFORE submitting the
/// COMPUTE list that recorded `Write64BitValueBottomOfPipeX(va, 0x677)` must bridge via
/// GPU `queue.Wait`/`queue.Signal` without blocking the submitter thread for `WAIT_TIMEOUT`.
#[test]
fn cross_queue_wait64_before_signal_does_not_deadlock_submit_thread() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // Submits raw `ExecuteCommandLists` / `Signal` on unadopted queues alongside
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
        let dq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let dl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).unwrap();
        let cl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).unwrap();
        let done_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let cell = Box::new(AtomicU64::new(0));
        let va = &*cell as *const AtomicU64 as u64;

        let dl_ptr = dl.as_raw();
        let cl_ptr = cl.as_raw();
        on_create(dl_ptr, da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_create(cl_ptr, ca.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        // Worker threads record both lists: COMPUTE writes `va = 0x677`, DIRECT waits `va >= 0x677`.
        note_write64_recorded(cl_ptr, va, 0x677);
        wait64_x(dl_ptr, va, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x677, 1, 0);
        dl.Close().unwrap();
        cl.Close().unwrap();

        // Single submitter thread submits DIRECT (consumer) FIRST — before COMPUTE (producer)!
        let t0 = Instant::now();
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        execute_with_waits_on(dq.as_raw(), &[dl_ptr], |chunk| {
            assert_eq!(chunk, &[dl_ptr]);
            dq.ExecuteCommandLists(&[Some(dcl.clone())]);
            signal_write64_fences(dq.as_raw(), chunk);
        });
        let direct_submit_ms = t0.elapsed().as_millis();
        assert!(
            direct_submit_ms < 500,
            "wait-before-signal must bridge to GPU queue.Wait without blocking CPU (took {direct_submit_ms} ms)"
        );
        dq.Signal(&done_fence, 1).unwrap();

        // Now submit COMPUTE (producer) which signals the per-VA GPU fence.
        let ccl: ID3D12CommandList = cl.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[cl_ptr], |chunk| {
            assert_eq!(chunk, &[cl_ptr]);
            cq.ExecuteCommandLists(&[Some(ccl.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });

        // DIRECT queue must now unblock and finish promptly on the GPU.
        crate::gpu::fence::wait(&done_fence, 1, &dev, None, 2000).expect("DIRECT queue must complete after COMPUTE signals per-VA fence");

        on_release(dl_ptr as usize);
        on_release(cl_ptr as usize);
        SYNC_GRAPH.lock().unwrap().as_mut().map(|gr| gr.cells.remove(&va));
    }
}

/// Cross-queue cycle detection (`DIRECT` waits on `COMPUTE` while `COMPUTE` is already
/// blocked on an unsubmitted write from `DIRECT`) and same-queue FIFO bypass must both
/// complete immediately without stalling CPU or hanging GPU.
#[test]
fn cross_queue_cycle_and_same_queue_fifo_do_not_deadlock() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // Submits raw `ExecuteCommandLists` / `Signal` on unadopted queues alongside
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
        let dq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let ca1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let ca2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let dl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).unwrap();
        let cl1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca1, None).unwrap();
        let cl2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca2, None).unwrap();
        let done_d: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done_c: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let cell_a = Box::new(AtomicU64::new(0));
        let cell_b = Box::new(AtomicU64::new(0));
        let va_a = &*cell_a as *const AtomicU64 as u64;
        let va_b = &*cell_b as *const AtomicU64 as u64;

        let (dl_ptr, cl1_ptr, cl2_ptr) = (dl.as_raw(), cl1.as_raw(), cl2.as_raw());
        on_create(dl_ptr, da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_create(cl1_ptr, ca1.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(cl2_ptr, ca2.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        // Fork-join cycle: DIRECT writes A then waits on B; COMPUTE1 waits on A then writes B;
        // COMPUTE2 waits on B (same-queue FIFO after COMPUTE1) after writing something else.
        note_write64_recorded(dl_ptr, va_a, 0x702);
        wait64_x(dl_ptr, va_b, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x702, 1, 0);
        wait64_x(cl1_ptr, va_a, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x702, 1, 0);
        note_write64_recorded(cl1_ptr, va_b, 0x702);
        wait64_x(cl2_ptr, va_b, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x702, 1, 0);
        dl.Close().unwrap();
        cl1.Close().unwrap();
        cl2.Close().unwrap();

        let t0 = Instant::now();
        let ccl1: ID3D12CommandList = cl1.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[cl1_ptr], |chunk| {
            cq.ExecuteCommandLists(&[Some(ccl1.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });
        // Same-queue FIFO bypass: cl2 waits on va_b already submitted on cq.
        let ccl2: ID3D12CommandList = cl2.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[cl2_ptr], |chunk| {
            cq.ExecuteCommandLists(&[Some(ccl2.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });
        cq.Signal(&done_c, 1).unwrap();

        // Cycle breaking: dl writes va_a (which cq is blocked on) and waits on va_b (from cq).
        // Must detect the cycle, skip hoisting va_b ahead of dl, submit dl immediately, and unblock BOTH queues!
        let dcl: ID3D12CommandList = dl.cast().unwrap();
        execute_with_waits_on(dq.as_raw(), &[dl_ptr], |chunk| {
            dq.ExecuteCommandLists(&[Some(dcl.clone())]);
            signal_write64_fences(dq.as_raw(), chunk);
        });
        dq.Signal(&done_d, 1).unwrap();

        assert!(t0.elapsed().as_millis() < 500, "submits must not stall CPU (took {} ms)", t0.elapsed().as_millis());
        crate::gpu::fence::wait(&done_d, 1, &dev, None, 2000).expect("DIRECT must finish without GPU deadlock");
        crate::gpu::fence::wait(&done_c, 1, &dev, None, 2000).expect("COMPUTE must finish once DIRECT signals A");

        on_release(dl_ptr as usize);
        on_release(cl1_ptr as usize);
        on_release(cl2_ptr as usize);
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&va_a);
            gr.cells.remove(&va_b);
        };
    }
}

/// `publish_cpu_cycle_break_with` advances writable 8-byte-aligned memory monotonically via
/// `fetch_max` (both plain title memory and committed coherent UMA), while safely skipping
/// sparse UMA windows, zero/unaligned targets, and read-only / inaccessible / guard pages.
#[test]
fn publish_cpu_cycle_break_uses_fetch_max_and_skips_sparse_or_unwritable() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    };

    unsafe {
        // Plain title memory: monotonic fetch_max, never rewinds.
        let cell = Box::new(AtomicU64::new(0));
        let va = &*cell as *const AtomicU64 as u64;
        publish_cpu_cycle_break_with(va, 0, None);
        assert_eq!(cell.load(Ordering::Acquire), 0);
        publish_cpu_cycle_break_with(va, 0x702, None);
        assert_eq!(cell.load(Ordering::Acquire), 0x702);
        publish_cpu_cycle_break_with(va, 0x500, None);
        assert_eq!(cell.load(Ordering::Acquire), 0x702, "must not rewind below current value");
        publish_cpu_cycle_break_with(va, 0x900, None);
        assert_eq!(cell.load(Ordering::Acquire), 0x900);

        // Misaligned and null addresses are ignored safely.
        let buf = Box::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let base = buf.as_ptr() as u64;
        publish_cpu_cycle_break_with(base + 4, 0x1234, None);
        assert_eq!(buf[0].load(Ordering::Acquire), 0);
        assert_eq!(buf[1].load(Ordering::Acquire), 0);
        publish_cpu_cycle_break_with(0, 0x1234, None);

        // Non-writable and guard pages are skipped without faulting.
        let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        assert!(!page.is_null());
        let page_va = page as u64;
        (*(page as *const AtomicU64)).store(0x11, Ordering::Release);
        let mut old = 0u32;
        assert_ne!(VirtualProtect(page, 0x1000, PAGE_READONLY, &mut old), 0);
        publish_cpu_cycle_break_with(page_va, 0x22, None);
        assert_eq!((*(page as *const AtomicU64)).load(Ordering::Acquire), 0x11, "PAGE_READONLY must be skipped");

        // Surviving PAGE_NOACCESS / PAGE_GUARD without faulting and still reading 0x11 once
        // PAGE_READWRITE is restored verifies both protections were skipped.
        assert_ne!(VirtualProtect(page, 0x1000, PAGE_NOACCESS, &mut old), 0);
        publish_cpu_cycle_break_with(page_va, 0x33, None);

        assert_ne!(VirtualProtect(page, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
        publish_cpu_cycle_break_with(page_va, 0x44, None);

        assert_ne!(VirtualProtect(page, 0x1000, PAGE_READWRITE, &mut old), 0);
        assert_eq!((*(page as *const AtomicU64)).load(Ordering::Acquire), 0x11, "NOACCESS/GUARD must not write");
        VirtualFree(page, 0, MEM_RELEASE);

        // Real runtime UMA layout: committed coherent window gets updated; sparse window is
        // skipped even when its CPU page is committed and writable.
        let uma = crate::gpu::uma::Uma::for_runtime(16 << 20).expect("runtime UMA");
        let coherent = uma.alloc(0x1000, 8).expect("coherent UMA slot") as usize;
        assert!(uma.in_committed_window(coherent, 8) && !uma.is_sparse(coherent));
        (*(coherent as *const AtomicU64)).store(0, Ordering::Release);
        publish_cpu_cycle_break_with(coherent as u64, 0xabc, Some(&uma));
        assert_eq!((*(coherent as *const AtomicU64)).load(Ordering::Acquire), 0xabc);
        assert!(uma.free(coherent));

        let (sparse_va, _) = uma.sparse_alloc(0x1_0000, 0x1_0000).expect("sparse UMA slot");
        assert!(uma.is_sparse(sparse_va));
        let committed = VirtualAlloc(sparse_va as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE);
        assert_eq!(committed as usize, sparse_va);
        (*(sparse_va as *const AtomicU64)).store(0, Ordering::Release);
        publish_cpu_cycle_break_with(sparse_va as u64, 0xdef, Some(&uma));
        assert_eq!(
            (*(sparse_va as *const AtomicU64)).load(Ordering::Acquire),
            0,
            "sparse UMA window must not be written on CPU cycle break"
        );
        VirtualFree(sparse_va as *mut c_void, 0x1000, MEM_DECOMMIT);
        assert!(uma.sparse_release(sparse_va).is_some());
    }
}

/// A CPU cycle-break (`SignalAction::CpuCycleBreak` and `break_cycles_before_title_signal`)
/// must publish the released value into title memory with `fetch_max` so CPU polls and
/// subsequent `Wait64BitValueX` checks observe it without re-arming or rewinding.
#[test]
fn cpu_cycle_break_publishes_value_to_title_memory_and_keeps_it_monotonic() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // Submits raw `ExecuteCommandLists` / `Signal` on unadopted queues alongside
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
        let dq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let cq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let da: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let ca: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let dl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &da, None).unwrap();
        let cl: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &ca, None).unwrap();
        let done_d: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done_c: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        // 1. 2-queue cycle broken by `SignalAction::CpuCycleBreak` publishes 0x702 to `cell_a`.
        let cell_a = Box::new(AtomicU64::new(0));
        let cell_b = Box::new(AtomicU64::new(0));
        let va_a = &*cell_a as *const AtomicU64 as u64;
        let va_b = &*cell_b as *const AtomicU64 as u64;
        let (dl_ptr, cl_ptr) = (dl.as_raw(), cl.as_raw());
        on_create(dl_ptr, da.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_DIRECT);
        on_create(cl_ptr, ca.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        note_write64_recorded(dl_ptr, va_a, 0x702);
        wait64_x(dl_ptr, va_b, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x702, 1, 0);
        wait64_x(cl_ptr, va_a, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x702, 1, 0);
        note_write64_recorded(cl_ptr, va_b, 0x702);
        dl.Close().unwrap();
        cl.Close().unwrap();

        let ccl: ID3D12CommandList = cl.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[cl_ptr], |chunk| {
            cq.ExecuteCommandLists(&[Some(ccl.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });
        cq.Signal(&done_c, 1).unwrap();
        assert_eq!(cell_a.load(Ordering::Acquire), 0);

        let dcl: ID3D12CommandList = dl.cast().unwrap();
        execute_with_waits_on(dq.as_raw(), &[dl_ptr], |chunk| {
            dq.ExecuteCommandLists(&[Some(dcl.clone())]);
            signal_write64_fences(dq.as_raw(), chunk);
        });
        dq.Signal(&done_d, 1).unwrap();

        assert_eq!(cell_a.load(Ordering::Acquire), 0x702, "CpuCycleBreak must publish released value to title memory");
        let follow_up = PendingWait {
            va: va_a,
            width: 8,
            comparison: D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32,
            value: 0x702,
            mask: u64::MAX,
            after_write64: false,
        };
        assert!(follow_up.is_satisfied(), "subsequent CPU/memory wait must see the published value");
        assert!(try_gpu_wait(cq.as_raw(), &follow_up, &[]) == GpuWaitOutcome::Handled);
        {
            let g = SYNC_GRAPH.lock().unwrap();
            let c = g.as_ref().unwrap().cells.get(&va_a).unwrap();
            assert_eq!(c.cpu_signaled_max, 0x702);
            assert!(c.armed_waits.is_empty(), "released wait must not be re-armed");
        }

        crate::gpu::fence::wait(&done_d, 1, &dev, None, 2000).expect("DIRECT must finish after cycle break");
        crate::gpu::fence::wait(&done_c, 1, &dev, None, 2000).expect("COMPUTE must finish after cycle break");

        // 2. Same-queue self-deadlock cycle-break must NOT rewind memory already holding a higher value.
        let cell_hi = Box::new(AtomicU64::new(0));
        let va_hi = &*cell_hi as *const AtomicU64 as u64;
        let a_w: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a_s: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let l_w: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a_w, None).unwrap();
        let l_s: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a_s, None).unwrap();
        let done_hi: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (lw_ptr, ls_ptr) = (l_w.as_raw(), l_s.as_raw());
        on_create(lw_ptr, a_w.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(ls_ptr, a_s.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        note_write64_recorded(ls_ptr, va_hi, 0x800);
        wait64_x(lw_ptr, va_hi, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x800, 1, 0);
        l_w.Close().unwrap();
        l_s.Close().unwrap();

        let cl_w: ID3D12CommandList = l_w.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[lw_ptr], |chunk| {
            cq.ExecuteCommandLists(&[Some(cl_w.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });
        // Simulate a newer write already advancing memory past 0x800 before the cycle-break fires.
        cell_hi.store(0x900, Ordering::Release);
        let cl_s: ID3D12CommandList = l_s.cast().unwrap();
        execute_with_waits_on(cq.as_raw(), &[ls_ptr], |chunk| {
            cq.ExecuteCommandLists(&[Some(cl_s.clone())]);
            signal_write64_fences(cq.as_raw(), chunk);
        });
        cq.Signal(&done_hi, 1).unwrap();
        {
            let g = SYNC_GRAPH.lock().unwrap();
            assert_eq!(g.as_ref().unwrap().cells[&va_hi].cpu_signaled_max, 0x800, "self-deadlock must trigger CpuCycleBreak");
        }
        assert_eq!(cell_hi.load(Ordering::Acquire), 0x900, "CpuCycleBreak must not rewind memory");
        crate::gpu::fence::wait(&done_hi, 1, &dev, None, 2000).expect("self-deadlock must complete");

        // 3. Mixed title-fence + Wait64 cycle broken by `break_cycles_before_title_signal`
        //    also publishes the released value into title memory.
        let cell_m = Box::new(AtomicU64::new(0));
        let va_m = &*cell_m as *const AtomicU64 as u64;
        let cell_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let title_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let qa = dq.as_raw() as usize;
        let qb = cq.as_raw() as usize;
        let tf_raw = title_fence.as_raw() as usize;
        {
            let mut g = SYNC_GRAPH.lock().unwrap();
            let gr = g.get_or_insert_with(SyncGraph::default);
            gr.cells.insert(
                va_m,
                SyncCell {
                    fence: Some(cell_fence.clone()),
                    device: dev.as_raw() as usize,
                    recorded_max: 0x50,
                    submitted_max: 0x50,
                    submitted_queue: Some(qb),
                    armed_waits: vec![ArmedGpuWait::new(
                        0x50,
                        qa,
                        D3D12_COMMAND_LIST_TYPE_DIRECT.0,
                        1,
                        Instant::now(),
                        false,
                    )],
                    submitted_signals: vec![SubmittedSignal { val: 0x50, queue: qb, seq: 2 }],
                    ..Default::default()
                },
            );
            // Matches the `fetch_sub(removed)` performed by `break_cycles_before_title_signal`.
            ARMED_GPU_WAITS.fetch_add(1, Ordering::AcqRel);
            gr.title_fences.insert(tf_raw, TitleFenceSync { waits: vec![(1, qb, 1)], signals: Vec::new() });
        }
        break_cycles_before_title_signal(qa, tf_raw, 1);
        assert_eq!(cell_m.load(Ordering::Acquire), 0x50, "mixed cycle break must publish released value to title memory");
        crate::gpu::fence::wait(&cell_fence, 0x50, &dev, None, 2000).expect("mixed cycle break must signal cell fence");

        for p in [dl_ptr, cl_ptr, lw_ptr, ls_ptr] {
            on_release(p as usize);
        }
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&va_a);
            gr.cells.remove(&va_b);
            gr.cells.remove(&va_hi);
            gr.cells.remove(&va_m);
            gr.title_fences.remove(&tf_raw);
        };
    }
}

/// Exact `(queue, seq)` cycle detection must catch k=1 self-deadlocks, k=2 and k=3 transitive
/// cycles (including mixed title-fence + Wait64 cycles) while NEVER false-positiving on
/// pipelined frame N/N+1 or back-to-back cross-queue handshakes (`wait_seq > prod_sig_seq`).
#[test]
fn pipelined_next_frame_write_is_not_false_cycle() {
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

        // 1. Back-to-back handshake (NOT a cycle):
        //    q0 signals A=10 at seq=2, then waits on B=10 at seq=3.
        //    q1 waits on A=10 at seq=1, then wants to signal B=10 (seq=2).
        //    Since q0's wait on B (seq=3) is AFTER q0's signal of A (seq=2), NOT a cycle!
        let f_a: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f_b: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut g = SyncGraph::default();
        g.cells.insert(
            0x1000,
            SyncCell {
                fence: Some(f_a),
                device: dev.as_raw() as usize,
                recorded_max: 10,
                submitted_max: 10,
                submitted_queue: Some(0xC001),
                armed_waits: vec![ArmedGpuWait::new(
                    10,
                    0xD001,
                    D3D12_COMMAND_LIST_TYPE_DIRECT.0,
                    1,
                    Instant::now(),
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 10, queue: 0xC001, seq: 2 }],
                ..Default::default()
            },
        );
        g.cells.insert(
            0x2000,
            SyncCell {
                fence: Some(f_b),
                device: dev.as_raw() as usize,
                recorded_max: 10,
                armed_waits: vec![ArmedGpuWait::new(
                    10,
                    0xC001,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                    3, // AFTER q0's signal of A (seq=2)!
                    Instant::now(),
                    false,
                )],
                ..Default::default()
            },
        );
        assert!(
            !would_signal_close_cycle(&mut g, 0xD001, 0x2000, 10),
            "back-to-back handshake (wait_seq=3 > sig_seq=2) must NOT be treated as a cycle"
        );
        // Now invert q0's order: q0 waited on B at seq=1 BEFORE signaling A at seq=2 -> TRUE cycle!
        g.cells.get_mut(&0x2000).unwrap().armed_waits[0].wait_seq = 1;
        assert!(
            would_signal_close_cycle(&mut g, 0xD001, 0x2000, 10),
            "2-queue cycle (wait_seq=1 < sig_seq=2) MUST be detected at Signal time"
        );
        // k = 1 self-deadlock: q0 signaling B when q0 itself is waiting on B.
        assert!(
            would_signal_close_cycle(&mut g, 0xC001, 0x2000, 10),
            "same-queue self-deadlock MUST be detected at Signal time"
        );

        // 2. 3-queue transitive cycle: Direct -> C1 -> C2 -> Direct.
        //    C2 waits on D (0x3000, seq=1), then signals C2_out (0x2000, seq=2).
        //    C1 waits on C2_out (0x2000, seq=1), then signals C1_out (0x1000, seq=2).
        //    Direct waits on C1_out (0x1000, seq=1), then wants to signal D (0x3000).
        let f1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f3: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut g3 = SyncGraph::default();
        g3.cells.insert(
            0x1000,
            SyncCell {
                fence: Some(f1),
                device: dev.as_raw() as usize,
                recorded_max: 0x78d,
                submitted_max: 0x78d,
                submitted_queue: Some(0xC001),
                armed_waits: vec![ArmedGpuWait::new(
                    0x78d,
                    0xD001,
                    D3D12_COMMAND_LIST_TYPE_DIRECT.0,
                    1,
                    Instant::now(),
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 0x78d, queue: 0xC001, seq: 2 }],
                ..Default::default()
            },
        );
        g3.cells.insert(
            0x2000,
            SyncCell {
                fence: Some(f2),
                device: dev.as_raw() as usize,
                recorded_max: 0x78d,
                submitted_max: 0x78d,
                submitted_queue: Some(0xC002),
                armed_waits: vec![ArmedGpuWait::new(
                    0x78d,
                    0xC001,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                    1,
                    Instant::now(),
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 0x78d, queue: 0xC002, seq: 2 }],
                ..Default::default()
            },
        );
        g3.cells.insert(
            0x3000,
            SyncCell {
                fence: Some(f3),
                device: dev.as_raw() as usize,
                recorded_max: 0x78d,
                armed_waits: vec![ArmedGpuWait::new(
                    0x78d,
                    0xC002,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                    1,
                    Instant::now(),
                    false,
                )],
                ..Default::default()
            },
        );
        assert!(
            would_signal_close_cycle(&mut g3, 0xD001, 0x3000, 0x78d),
            "3-queue transitive cycle Direct -> C1 -> C2 -> Direct MUST be detected at Signal time"
        );
        // If C2 waited on D AFTER signaling C2_out (wait_seq=3 > sig_seq=2), NOT a cycle.
        g3.cells.get_mut(&0x3000).unwrap().armed_waits[0].wait_seq = 3;
        assert!(
            !would_signal_close_cycle(&mut g3, 0xD001, 0x3000, 0x78d),
            "pipelined 3-queue chain with wait_seq > sig_seq must NOT be treated as a cycle"
        );

        // 3. Next frame's signal on a cell whose armed wait an earlier signal already covers
        //    (a retail title, frame 0x6dc): C (0xC001) signalled A=0x6db, Direct (0xD001)
        //    waits A >= 0x6db (seq 3544) and later signals B=0x6dc (seq 3572); C waits on
        //    B >= 0x6dc (seq 34) and now signals A=0x6dc. Direct's wait is satisfied by C's
        //    0x6db signal, not by this one: no cycle.
        let fa: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let fb: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut gp = SyncGraph::default();
        gp.cells.insert(
            0x4000,
            SyncCell {
                fence: Some(fa),
                device: dev.as_raw() as usize,
                recorded_max: 0x6dc,
                submitted_max: 0x6db,
                submitted_queue: Some(0xC001),
                armed_waits: vec![ArmedGpuWait::new(
                    0x6db,
                    0xD001,
                    D3D12_COMMAND_LIST_TYPE_DIRECT.0,
                    3544,
                    Instant::now(),
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 0x6db, queue: 0xC001, seq: 16 }],
                ..Default::default()
            },
        );
        gp.cells.insert(
            0x5000,
            SyncCell {
                fence: Some(fb),
                device: dev.as_raw() as usize,
                recorded_max: 0x6dc,
                submitted_max: 0x6dc,
                submitted_queue: Some(0xD001),
                armed_waits: vec![ArmedGpuWait::new(
                    0x6dc,
                    0xC001,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                    34,
                    Instant::now(),
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 0x6dc, queue: 0xD001, seq: 3572 }],
                ..Default::default()
            },
        );
        assert!(
            !would_signal_close_cycle(&mut gp, 0xC001, 0x4000, 0x6dc),
            "a wait an earlier signal already satisfies must NOT make the next frame's signal a cycle"
        );
        // Direct waiting on A >= 0x6dc instead (only this signal satisfies it): a true cycle.
        gp.cells.get_mut(&0x4000).unwrap().armed_waits[0].val = 0x6dc;
        assert!(
            would_signal_close_cycle(&mut gp, 0xC001, 0x4000, 0x6dc),
            "a wait only this signal satisfies, armed before the waiter's own signal, MUST be a cycle"
        );
    }
}

/// The console's cache flushes are UAV barriers for all resources on lists that take them; a
/// flush of nothing, a copy list's and a bundle's are not.
#[test]
fn cache_flushes_are_uav_barriers() {
    #[repr(C)]
    struct FakeFlushList {
        vt: *const usize,
        ty: i32,
        barriers: Mutex<Vec<(i32, usize)>>,
    }
    unsafe extern "system" fn get_type(this: *mut c_void) -> D3D12_COMMAND_LIST_TYPE {
        D3D12_COMMAND_LIST_TYPE((*(this as *const FakeFlushList)).ty)
    }
    unsafe extern "system" fn barrier(this: *mut c_void, n: u32, b: *const D3D12_RESOURCE_BARRIER) {
        for k in 0..n as usize {
            let b = &*b.add(k);
            let res = (*b.Anonymous.UAV).pResource.as_ref().map_or(0, |r| r.as_raw() as usize);
            (*(this as *const FakeFlushList)).barriers.lock().unwrap().push((b.Type.0, res));
        }
    }
    let mut orig_vt = [0usize; 64];
    orig_vt[PC_GET_TYPE] = get_type as usize;
    orig_vt[PC_RESOURCE_BARRIER] = barrier as usize;
    let mut ext_vt = vec![0usize; 65];
    ext_vt[0] = orig_vt.as_ptr() as usize;
    ext_vt[1..].copy_from_slice(&orig_vt);
    let mut fake = Box::new(FakeFlushList { vt: unsafe { ext_vt.as_ptr().add(1) }, ty: D3D12_COMMAND_LIST_TYPE_COMPUTE.0, barriers: Mutex::new(Vec::new()) });
    let uav = (D3D12_RESOURCE_BARRIER_TYPE_UAV.0, 0);
    unsafe {
        let list = &mut *fake as *mut FakeFlushList as *mut c_void;
        flush_cache_range_x(list, 0xc3c0, 0x8002_0000, 0, 0xFFFF_FFFF_FF00);
        flush_cache_range_x(list, 0, 0x8000_0000, 0x1000, 0x100);
        flush_pipeline_x(list, 1, 0, 0);
        assert_eq!(*fake.barriers.lock().unwrap(), vec![uav; 3]);
        // nothing asked for, or of no memory
        flush_cache_range_x(list, 0, 0, 0, 0x1000);
        flush_cache_range_x(list, 0xc3c0, 0, 0, 0);
        assert_eq!(fake.barriers.lock().unwrap().len(), 3);
        fake.ty = D3D12_COMMAND_LIST_TYPE_DIRECT.0;
        flush_cache_range_x(list, 0xc3c0, 0, 0, 1);
        assert_eq!(fake.barriers.lock().unwrap().len(), 4);
        for ty in [D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_BUNDLE] {
            fake.ty = ty.0;
            flush_cache_range_x(list, 0xc3c0, 0, 0, 1);
            flush_pipeline_x(list, 1, 0, 0);
        }
        assert_eq!(fake.barriers.lock().unwrap().len(), 4);
        super::super::super::bind::forget(list);
    }
}

/// The next frame's Signal of a title fence does not break a "cycle" through a wait an earlier
/// signal of that fence satisfies; one that only the new signal satisfies is a cycle, broken
/// by releasing the cell's wait.
#[test]
fn a_title_fence_wait_an_earlier_signal_covers_is_no_cycle() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    unsafe {
        let mut dev: Option<ID3D12Device> = None;
        if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        let dev = dev.unwrap();
        let title: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let cell: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (q0, q1, va, f) = (0xC0F0usize, 0xC0F1usize, 0x7E57_C0F0u64, title.as_raw() as usize);
        // q1 signalled the fence at 1; q0 waits for that and signals the cell later, which q1
        // waits for; q1 is about to signal the fence at 2
        let set = |wait: u64| {
            let mut g = SYNC_GRAPH.lock().unwrap();
            let gr = g.get_or_insert_with(SyncGraph::default);
            let mut tf = TitleFenceSync::default();
            tf.waits.push((wait, q0, 5));
            tf.signals.push(SubmittedSignal { val: 1, queue: q1, seq: 3 });
            gr.title_fences.insert(f, tf);
            if !gr.cells.contains_key(&va) {
                ARMED_GPU_WAITS.fetch_add(1, Ordering::AcqRel);
                gr.cells.insert(
                    va,
                    SyncCell {
                        fence: Some(cell.clone()),
                        device: dev.as_raw() as usize,
                        recorded_max: 9,
                        submitted_max: 9,
                        submitted_queue: Some(q0),
                        armed_waits: vec![ArmedGpuWait::new(
                            9,
                            q1,
                            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                            4,
                            Instant::now(),
                            false,
                        )],
                        submitted_signals: vec![SubmittedSignal { val: 9, queue: q0, seq: 7 }],
                        ..Default::default()
                    },
                );
            }
        };
        set(1);
        break_cycles_before_title_signal(q1, f, 2);
        assert_eq!(cell.GetCompletedValue(), 0, "the wait is the earlier signal's: nothing is released");
        set(2);
        break_cycles_before_title_signal(q1, f, 2);
        assert_eq!(cell.GetCompletedValue(), 9, "a wait only the new signal satisfies: released");
        let mut g = SYNC_GRAPH.lock().unwrap();
        let gr = g.as_mut().unwrap();
        gr.title_fences.remove(&f);
        let left = gr.cells.remove(&va).map_or(0, |c| c.armed_waits.len());
        if left > 0 {
            ARMED_GPU_WAITS.fetch_sub(left, Ordering::AcqRel);
        }
    }
}

/// Reproduces two real multi-queue hazards seen in retail titles:
/// 1. Rotating compute queues where cell `va` was previously written by `cq0` in frame N,
///    then in frame N+1 `cq1` waits on `va` before `cq1` itself submits the write to `va`
///    (same-queue self-deadlock despite stale `submitted_queue == cq0`).
/// 2. A Wait64 cell becoming non-monotonic (`value < submitted_max`) while another queue
///    already has an armed `queue.Wait` on it — must rescue the waiter instead of orphaning it.
#[test]
fn rotating_queue_self_deadlock_and_non_monotonic_rescue_do_not_hang() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    // Submits raw `ExecuteCommandLists` / `Signal` on unadopted queues alongside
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
        let cq0: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let cq1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let a0: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a1: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a2: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let l0: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a0, None).unwrap();
        let l1: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a1, None).unwrap();
        let l2: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a2, None).unwrap();
        let done1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let cell_rot = Box::new(AtomicU64::new(0));
        let va_rot = &*cell_rot as *const AtomicU64 as u64;
        let (l0_ptr, l1_ptr, l2_ptr) = (l0.as_raw(), l1.as_raw(), l2.as_raw());
        on_create(l0_ptr, a0.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(l1_ptr, a1.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(l2_ptr, a2.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        // Frame 0x69f: cq0 writes va_rot = 0x69f (sets stale submitted_queue = cq0).
        note_write64_recorded(l0_ptr, va_rot, 0x69f);
        l0.Close().unwrap();
        let cl0: ID3D12CommandList = l0.cast().unwrap();
        execute_with_waits_on(cq0.as_raw(), &[l0_ptr], |chunk| {
            cq0.ExecuteCommandLists(&[Some(cl0.clone())]);
            signal_write64_fences(cq0.as_raw(), chunk);
        });

        // Frame 0x6a0: l2 records write va_rot = 0x6a0, l1 waits on va_rot >= 0x6a0.
        // Both l1 and l2 are submitted on cq1 (rotated from cq0 -> cq1)!
        note_write64_recorded(l2_ptr, va_rot, 0x6a0);
        wait64_x(l1_ptr, va_rot, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 0x6a0, 1, 0);
        l1.Close().unwrap();
        l2.Close().unwrap();

        let t0 = Instant::now();
        let cl1: ID3D12CommandList = l1.cast().unwrap();
        let cl2: ID3D12CommandList = l2.cast().unwrap();
        execute_with_waits_on(cq1.as_raw(), &[l1_ptr], |chunk| {
            cq1.ExecuteCommandLists(&[Some(cl1.clone())]);
            signal_write64_fences(cq1.as_raw(), chunk);
        });
        execute_with_waits_on(cq1.as_raw(), &[l2_ptr], |chunk| {
            cq1.ExecuteCommandLists(&[Some(cl2.clone())]);
            signal_write64_fences(cq1.as_raw(), chunk);
        });
        cq1.Signal(&done1, 1).unwrap();

        // Must break self-deadlock immediately on CPU at Signal time (not wait 5s for watchdog!).
        crate::gpu::fence::wait(&done1, 1, &dev, None, 1500).expect("cq1 must complete immediately without self-deadlock");
        assert!(t0.elapsed().as_millis() < 1500, "took {} ms", t0.elapsed().as_millis());

        // Part 2: Non-monotonic rescue while a GPU wait is armed.
        let cell_nm = Box::new(AtomicU64::new(0));
        let va_nm = &*cell_nm as *const AtomicU64 as u64;
        let a3: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a4: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let a5: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let l3: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a3, None).unwrap();
        let l4: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a4, None).unwrap();
        let l5: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &a5, None).unwrap();
        let done2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let (l3_ptr, l4_ptr, l5_ptr) = (l3.as_raw(), l4.as_raw(), l5.as_raw());
        on_create(l3_ptr, a3.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(l4_ptr, a4.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        on_create(l5_ptr, a5.as_raw() as usize, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE);

        // Submit 10 first -> submitted_max = 10.
        note_write64_recorded(l3_ptr, va_nm, 10);
        l3.Close().unwrap();
        let cl3: ID3D12CommandList = l3.cast().unwrap();
        execute_with_waits_on(cq0.as_raw(), &[l3_ptr], |chunk| {
            cq0.ExecuteCommandLists(&[Some(cl3.clone())]);
            signal_write64_fences(cq0.as_raw(), chunk);
        });
        // Record 20 (unsubmitted), then arm cq1 wait for >= 20.
        note_write64_recorded(l4_ptr, va_nm, 20);
        wait64_x(l5_ptr, va_nm, D3D12_COMPARISON_FUNC_GREATER_EQUAL.0 as u32, 20, 1, 0);
        l5.Close().unwrap();
        let cl5: ID3D12CommandList = l5.cast().unwrap();
        execute_with_waits_on(cq1.as_raw(), &[l5_ptr], |chunk| {
            cq1.ExecuteCommandLists(&[Some(cl5.clone())]);
            signal_write64_fences(cq1.as_raw(), chunk);
        });
        cq1.Signal(&done2, 1).unwrap();
        // Now record a strictly decreasing write (5 < submitted_max 10) -> non_monotonic!
        // Must rescue cq1's armed wait on CPU before dropping the fence!
        note_write64_recorded(l4_ptr, va_nm, 5);
        crate::gpu::fence::wait(&done2, 1, &dev, None, 1500).expect("cq1 must be rescued when cell goes non-monotonic");

        for p in [l0_ptr, l1_ptr, l2_ptr, l3_ptr, l4_ptr, l5_ptr] {
            on_release(p as usize);
        }
        if let Some(gr) = SYNC_GRAPH.lock().unwrap().as_mut() {
            gr.cells.remove(&va_rot);
            gr.cells.remove(&va_nm);
        };
    }
}

/// Verifies that CPU-signalling a fence while a GPU `queue.Signal` to the same value is
/// already in flight (watchdog release path) does not hang subsequent queue completions.
#[test]
fn cpu_watchdog_signal_with_inflight_gpu_signal_completes_cleanly() {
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
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
        let f_a: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f_b: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        // Deliberate 2-queue cycle with in-flight GPU signals to value 10 on both fences.
        q1.Wait(&f_a, 10).unwrap();
        q1.Signal(&f_b, 10).unwrap();
        q1.Signal(&done1, 1).unwrap();
        q2.Wait(&f_b, 10).unwrap();
        q2.Signal(&f_a, 10).unwrap();
        q2.Signal(&done2, 1).unwrap();

        // Simulate watchdog breaking the deadlock from CPU on both fences while GPU signals are in flight.
        f_a.Signal(10).unwrap();
        f_b.Signal(10).unwrap();

        crate::gpu::fence::wait(&done1, 1, &dev, None, 2000).expect("q1 must complete after watchdog CPU signal");
        crate::gpu::fence::wait(&done2, 1, &dev, None, 2000).expect("q2 must complete after watchdog CPU signal");
    }
}

/// `title_held()` / `pc_call()` may hold back `armed_at` up to `held_cap`, but must NEVER mute
/// the watchdog forever: once `first_armed_at + held_cap` is reached, `armed_at` stops resetting,
/// `dump_held_cap` fires exactly once even while `held == true`, and `timeout` later the wait
/// expires cleanly.
#[test]
fn watchdog_title_held_cap_dumps_once_and_expires_instead_of_muting_forever() {
    assert_eq!(parse_gpu_wait_held_cap(None), GPU_WAIT_HELD_CAP);
    assert_eq!(parse_gpu_wait_held_cap(Some("")), GPU_WAIT_HELD_CAP);
    assert_eq!(parse_gpu_wait_held_cap(Some("0")), GPU_WAIT_HELD_CAP);
    assert_eq!(parse_gpu_wait_held_cap(Some("-1")), GPU_WAIT_HELD_CAP);
    assert_eq!(parse_gpu_wait_held_cap(Some("bad")), GPU_WAIT_HELD_CAP);
    assert_eq!(parse_gpu_wait_held_cap(Some(" 15000 ")), Duration::from_millis(15_000));

    let t0 = Instant::now();
    let timeout = Duration::from_secs(5);
    let held_cap = Duration::from_secs(60);
    let held_ceiling = Duration::from_secs(300);
    let mut cell = SyncCell {
        armed_waits: vec![ArmedGpuWait::new_at_completions(
            42,
            0x3333,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            1,
            t0,
            false,
            0,
        )],
        ..Default::default()
    };

    // While held and below held_cap (t = 10 s, 30 s, 59 s): armed_at keeps advancing, no dump, no expiry.
    for secs in [10u64, 30, 59] {
        let now = t0 + Duration::from_secs(secs);
        let (expired, dump) = take_expired_gpu_wait_at(&mut cell, true, now, timeout, held_cap, held_ceiling, 0);
        assert_eq!(expired, None, "held below cap at {secs} s must not expire");
        assert!(!dump, "held below cap at {secs} s must not dump");
        assert_eq!(cell.armed_waits[0].armed_at, now);
    }

    // At exactly held_cap (t = 60 s) while still held with 0 completions: armed_at STOPS advancing
    // (stays at t+59 s) and dump_held_cap fires ONCE even while title_held remains true.
    let (expired_60, dump_60) =
        take_expired_gpu_wait_at(&mut cell, true, t0 + Duration::from_secs(60), timeout, held_cap, held_ceiling, 0);
    assert_eq!(expired_60, None, "at held_cap, timeout has not elapsed since last armed_at yet");
    assert!(dump_60, "crossing held_cap while title_held must emit the one-shot diagnostic dump");
    assert_eq!(cell.armed_waits[0].armed_at, t0 + Duration::from_secs(59), "armed_at must stop resetting at held_cap");

    // Next tick (t = 62 s) while still held: does NOT dump a second time and still does not reset armed_at.
    let (expired_62, dump_62) =
        take_expired_gpu_wait_at(&mut cell, true, t0 + Duration::from_secs(62), timeout, held_cap, held_ceiling, 0);
    assert_eq!(expired_62, None);
    assert!(!dump_62, "held-cap dump must fire once per stuck wait, not every 50 ms tick");
    assert_eq!(cell.armed_waits[0].armed_at, t0 + Duration::from_secs(59));

    // At t = 64 s (5 s after armed_at froze at t+59 s), even with held == true, the wait expires!
    let (expired_64, dump_64) =
        take_expired_gpu_wait_at(&mut cell, true, t0 + Duration::from_secs(64), timeout, held_cap, held_ceiling, 0);
    assert!(!dump_64);
    assert_eq!(
        expired_64,
        Some(ExpiredGpuWait {
            val: 42,
            waiting_queue: 0x3333,
            waiting_queue_ty: D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
        }),
        "stuck held wait must expire once timeout elapses after held_cap"
    );
    assert!(cell.armed_waits.is_empty());

    // Flickering `held` (true -> false -> true) across `held_cap` cannot extend expiry past
    // `first_armed_at + held_cap + timeout`, and same-tick cap+expiry sets both `dump` and `expired`.
    let mut flicker = SyncCell {
        armed_waits: vec![ArmedGpuWait::new_at_completions(
            77,
            0x3334,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            2,
            t0,
            false,
            0,
        )],
        ..Default::default()
    };
    assert_eq!(
        take_expired_gpu_wait_at(&mut flicker, true, t0 + Duration::from_secs(55), timeout, held_cap, held_ceiling, 0),
        (None, false)
    );
    assert_eq!(
        take_expired_gpu_wait_at(&mut flicker, false, t0 + Duration::from_secs(58), timeout, held_cap, held_ceiling, 0),
        (None, false)
    );
    // Now at t = 61 s (>= held_cap) `held` turns true again: `armed_at` stayed at t+55 s (6 s >= 5 s timeout),
    // so both `dump_held_cap` AND `expired` trigger on the same tick.
    let (exp_same, dump_same) =
        take_expired_gpu_wait_at(&mut flicker, true, t0 + Duration::from_secs(61), timeout, held_cap, held_ceiling, 0);
    assert!(dump_same, "crossing held_cap while held must signal dump even on same-tick expiry");
    assert!(exp_same.is_some(), "flickering held cannot reset armed_at past held_cap");
}

#[test]
fn watchdog_progress_aware_held_cap_extends_on_completions_and_respects_ceiling() {
    assert_eq!(parse_gpu_wait_held_ceiling(None), GPU_WAIT_HELD_CEILING);
    assert_eq!(parse_gpu_wait_held_ceiling(Some("")), GPU_WAIT_HELD_CEILING);
    assert_eq!(parse_gpu_wait_held_ceiling(Some("0")), GPU_WAIT_HELD_CEILING);
    assert_eq!(parse_gpu_wait_held_ceiling(Some("-5")), GPU_WAIT_HELD_CEILING);
    assert_eq!(parse_gpu_wait_held_ceiling(Some("bad")), GPU_WAIT_HELD_CEILING);
    assert_eq!(parse_gpu_wait_held_ceiling(Some(" 180000 ")), Duration::from_millis(180_000));

    let t0 = Instant::now();
    let timeout = Duration::from_secs(5);
    let held_cap = Duration::from_secs(60);
    let held_ceiling = Duration::from_secs(300);

    // 1. Advancing completions every 30 s extends well past the 60 s held_cap without expiring.
    let mut active = SyncCell {
        armed_waits: vec![ArmedGpuWait::new_at_completions(
            10,
            0x4001,
            D3D12_COMMAND_LIST_TYPE_DIRECT.0,
            1,
            t0,
            false,
            100,
        )],
        ..Default::default()
    };
    let mut completions = 100u64;
    for step in 1..=9u64 {
        // At t = 30s, 60s, 90s, ..., 270s: one completion arrives every 30 s.
        completions += 1;
        let now = t0 + Duration::from_secs(step * 30);
        let (expired, dump) =
            take_expired_gpu_wait_at(&mut active, true, now, timeout, held_cap, held_ceiling, completions);
        assert_eq!(expired, None, "progress at t={} s must keep extending held wait", step * 30);
        assert!(!dump, "progress at t={} s must not trigger held_cap dump", step * 30);
        assert_eq!(active.armed_waits[0].armed_at, now);
    }
    // Check intermediate tick at t = 299 s (29 s since last progress at 270 s, < 300 s ceiling).
    let (exp_299, dump_299) = take_expired_gpu_wait_at(
        &mut active,
        true,
        t0 + Duration::from_secs(299),
        timeout,
        held_cap,
        held_ceiling,
        completions,
    );
    assert_eq!((exp_299, dump_299), (None, false));
    assert_eq!(active.armed_waits[0].armed_at, t0 + Duration::from_secs(299));

    // 3. Reaching held_ceiling (300 s) STILL dumps once and expires even with fresh completions!
    completions += 1;
    let (exp_300, dump_300) = take_expired_gpu_wait_at(
        &mut active,
        true,
        t0 + Duration::from_secs(300),
        timeout,
        held_cap,
        held_ceiling,
        completions,
    );
    assert_eq!(exp_300, None, "timeout has not elapsed after armed_at froze at 299 s");
    assert!(dump_300, "crossing held_ceiling must emit one-shot dump even with completions");
    assert_eq!(active.armed_waits[0].armed_at, t0 + Duration::from_secs(299));

    completions += 1;
    let (exp_304, dump_304) = take_expired_gpu_wait_at(
        &mut active,
        true,
        t0 + Duration::from_secs(304),
        timeout,
        held_cap,
        held_ceiling,
        completions,
    );
    assert!(!dump_304, "ceiling dump fires only once");
    assert!(exp_304.is_some(), "wait MUST expire after held_ceiling + timeout even with completions");

    // 2. Zero completions for held_cap (60 s) STILL expires even after earlier progress.
    let mut wedged = SyncCell {
        armed_waits: vec![ArmedGpuWait::new_at_completions(
            20,
            0x4002,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            2,
            t0,
            false,
            50,
        )],
        ..Default::default()
    };
    // Progress once at t = 30 s (resets last_progress_at to t+30 s), then driver wedges (no more completions).
    assert_eq!(
        take_expired_gpu_wait_at(&mut wedged, true, t0 + Duration::from_secs(30), timeout, held_cap, held_ceiling, 51),
        (None, false)
    );
    assert_eq!(
        take_expired_gpu_wait_at(&mut wedged, true, t0 + Duration::from_secs(89), timeout, held_cap, held_ceiling, 51),
        (None, false)
    );
    // At t = 90 s (60 s since last_progress_at = 30 s): stops resetting armed_at and dumps once.
    let (exp_90, dump_90) =
        take_expired_gpu_wait_at(&mut wedged, true, t0 + Duration::from_secs(90), timeout, held_cap, held_ceiling, 51);
    assert_eq!(exp_90, None);
    assert!(dump_90, "60 s with zero completions must dump held_cap");
    assert_eq!(wedged.armed_waits[0].armed_at, t0 + Duration::from_secs(89));
    // At t = 94 s (5 s after armed_at froze at 89 s): expires cleanly.
    let (exp_94, dump_94) =
        take_expired_gpu_wait_at(&mut wedged, true, t0 + Duration::from_secs(94), timeout, held_cap, held_ceiling, 51);
    assert!(!dump_94);
    assert!(exp_94.is_some(), "wedged driver with zero completions for held_cap must expire");
}

/// Deterministic `pso_async::PcCalls` -> watchdog integration test (local `PcCalls` instance,
/// zero global `PC_CALLS`/`PRESENTS` state pollution or sleep): a wedged `pc_call` starts holding
/// `PcCalls::holds` true at `PC_CALL_HOLDS_AFTER` (250 ms), keeps `armed_at` refreshed until
/// `held_cap`, triggers `dump_held_cap` once at `held_cap`, and expires cleanly once `timeout`
/// elapses after `armed_at` freezes.
#[test]
fn stuck_pc_call_hits_held_cap_and_expires_armed_wait() {
    use crate::hle::d3d12x::pso_async::{PcCalls, PC_CALL_HOLDS_AFTER};

    let t0 = Instant::now();
    let timeout = Duration::from_secs(5);
    let held_cap = Duration::from_secs(60);
    let held_ceiling = Duration::from_secs(300);

    let mut pc_calls = PcCalls::new();
    pc_calls.begin(1, 3625, t0);
    assert!(!pc_calls.holds(3625, t0 + PC_CALL_HOLDS_AFTER - Duration::from_millis(1)));
    assert!(
        pc_calls.holds(3625, t0 + PC_CALL_HOLDS_AFTER),
        "a wedged pc_call past PC_CALL_HOLDS_AFTER must report title_held == true"
    );

    let mut cell = SyncCell {
        armed_waits: vec![ArmedGpuWait::new_at_completions(
            7,
            0x4444,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            1,
            t0,
            false,
            0,
        )],
        ..Default::default()
    };

    // Simulate watchdog ticks at 59 s (below cap), 60 s (at cap), and 64 s (5 s after 59 s freeze).
    let t59 = t0 + Duration::from_secs(59);
    let held59 = pc_calls.holds(3625, t59);
    assert!(held59);
    assert_eq!(take_expired_gpu_wait_at(&mut cell, held59, t59, timeout, held_cap, held_ceiling, 0), (None, false));

    let t60 = t0 + Duration::from_secs(60);
    let held60 = pc_calls.holds(3625, t60);
    assert!(held60);
    assert_eq!(take_expired_gpu_wait_at(&mut cell, held60, t60, timeout, held_cap, held_ceiling, 0), (None, true));

    let t64 = t0 + Duration::from_secs(64);
    let held64 = pc_calls.holds(3625, t64);
    assert!(held64);
    let (exp, dump) = take_expired_gpu_wait_at(&mut cell, held64, t64, timeout, held_cap, held_ceiling, 0);
    assert!(!dump, "held-cap dump must fire only once");
    assert!(exp.is_some(), "wedged pc_call must expire once timeout elapses after held_cap freeze");
}

#[test]
fn gpu_wait_held_ceiling_expands_for_bulk_compile_unless_overridden() {
    assert_eq!(
        parse_gpu_wait_held_ceiling_for_phase(None, false),
        GPU_WAIT_HELD_CEILING,
        "gameplay/idle default ceiling stays 300 s"
    );
    assert_eq!(
        parse_gpu_wait_held_ceiling_for_phase(None, true),
        GPU_WAIT_BULK_HELD_CEILING,
        "bulk-compile default ceiling expands to 900 s"
    );
    assert_eq!(GPU_WAIT_BULK_HELD_CEILING, Duration::from_secs(900));
    assert_eq!(
        parse_gpu_wait_held_ceiling_for_phase(Some("450000"), true),
        Duration::from_millis(450_000),
        "explicit UCL_GPU_WAIT_HELD_CEILING_MS overrides bulk phase too"
    );
    assert_eq!(
        parse_gpu_wait_held_ceiling_for_phase(Some("0"), true),
        GPU_WAIT_BULK_HELD_CEILING
    );
}

/// Reproduces the `run33b` acyclic cross-queue handshake (`q0@7736 signal -> q3@7 wait ->
/// q3@8 signal -> q0@7738 wait`) when an earlier submit on `q0` is delayed on the GPU:
/// 1) `would_signal_close_cycle` MUST classify it as acyclic (`false`),
/// 2) once the watchdog timeout elapses with `held == false`, both waits expire cleanly without
///    mutating `cpu_signaled_max` (no forced CPU signal),
/// 3) inverting `q0`'s wait ahead of its signal (`7735 < 7736`) IS detected as a true cycle.
#[test]
fn delayed_q0_handshake_dag_is_not_cycle_and_does_not_force_cpu_signal() {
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
        let f_fef8: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let f_ff00: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let (q0, q3) = (0xD000usize, 0xC003usize);
        let (va_fef8, va_ff00) = (0x1304_17fe_f8u64, 0x1304_17ff_00u64);
        let t0 = Instant::now();
        let mut g = SyncGraph::default();
        // q0@7736 signaled 0xf14 on cell fef8; q3@7 waits on cell fef8 >= 0xf14 (done 0x0 because earlier q0 submit is delayed).
        g.cells.insert(
            va_fef8,
            SyncCell {
                fence: Some(f_fef8.clone()),
                device: dev.as_raw() as usize,
                recorded_max: 0xf15,
                submitted_max: 0xf14,
                submitted_queue: Some(q0),
                armed_waits: vec![ArmedGpuWait::new(
                    0xf14,
                    q3,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
                    7,
                    t0,
                    false,
                )],
                submitted_signals: vec![SubmittedSignal { val: 0xf14, queue: q0, seq: 7736 }],
                ..Default::default()
            },
        );
        // q0@7738 waits on cell ff00 >= 0xf14 (AFTER q0@7736); q3@8 is about to signal cell ff00 = 0xf14.
        g.cells.insert(
            va_ff00,
            SyncCell {
                fence: Some(f_ff00.clone()),
                device: dev.as_raw() as usize,
                recorded_max: 0xf15,
                armed_waits: vec![ArmedGpuWait::new(
                    0xf14,
                    q0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT.0,
                    7738,
                    t0 + Duration::from_millis(1364),
                    false,
                )],
                ..Default::default()
            },
        );

        assert!(
            !would_signal_close_cycle(&mut g, q3, va_ff00, 0xf14),
            "delayed q0 handshake DAG (q0@7736 -> q3@7 -> q3@8 -> q0@7738) must NOT be classified as a cycle"
        );

        // Watchdog expiry when neither fence advances (continues == false path): expires both waits
        // without forcing a CPU signal (`cpu_signaled_max == 0`, fence completed stays 0).
        let timeout = Duration::from_secs(5);
        let held_cap = Duration::from_secs(60);
        let held_ceiling = Duration::from_secs(300);
        let t_exp = t0 + Duration::from_millis(8500);
        let (exp_q3, _) = take_expired_gpu_wait_at(
            g.cells.get_mut(&va_fef8).unwrap(),
            false,
            t_exp,
            timeout,
            held_cap,
            held_ceiling,
            0,
        );
        let (exp_q0, _) = take_expired_gpu_wait_at(
            g.cells.get_mut(&va_ff00).unwrap(),
            false,
            t_exp,
            timeout,
            held_cap,
            held_ceiling,
            0,
        );
        assert!(exp_q3.is_some() && exp_q0.is_some(), "both unmet DAG waits must expire cleanly after watchdog timeout");
        assert_eq!(g.cells[&va_fef8].cpu_signaled_max, 0, "DAG timeout must not force CPU signal");
        assert_eq!(g.cells[&va_ff00].cpu_signaled_max, 0, "DAG timeout must not force CPU signal");
        assert_eq!(f_fef8.GetCompletedValue(), 0);
        assert_eq!(f_ff00.GetCompletedValue(), 0);

        // True cycle control: re-arm both waits with q0 waiting BEFORE q0@7736 (seq 7735 < 7736).
        g.cells.get_mut(&va_fef8).unwrap().armed_waits.push(ArmedGpuWait::new(
            0xf14,
            q3,
            D3D12_COMMAND_LIST_TYPE_COMPUTE.0,
            7,
            t0,
            false,
        ));
        g.cells.get_mut(&va_ff00).unwrap().armed_waits.push(ArmedGpuWait::new(
            0xf14,
            q0,
            D3D12_COMMAND_LIST_TYPE_DIRECT.0,
            7735,
            t0,
            false,
        ));
        assert!(
            would_signal_close_cycle(&mut g, q3, va_ff00, 0xf14),
            "inverted order (q0@7735 waits before q0@7736 signals) MUST be detected as a true cycle"
        );
    }
}

#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use std::sync::{Arc, Barrier};

/// Serialize deferred_queue tests that inspect process-wide `STATE`.
static DEFER_TEST_LOCK: Mutex<()> = Mutex::new(());

struct SendDevice(windows::Win32::Graphics::Direct3D12::ID3D12Device);
unsafe impl Send for SendDevice {}
unsafe impl Sync for SendDevice {}

/// Reuse one D3D12 device across unit tests in this module to avoid transient `D3D12CreateDevice`
/// contention under 8-thread parallel test execution.
fn test_device() -> Option<windows::Win32::Graphics::Direct3D12::ID3D12Device> {
    static DEV: OnceLock<Option<SendDevice>> = OnceLock::new();
    DEV.get_or_init(|| {
        crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_12_0)
            .ok()
            .map(SendDevice)
    })
    .as_ref()
    .map(|d| d.0.clone())
}

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12Heap, ID3D12Resource,
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

unsafe fn make_queue(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device, ty: D3D12_COMMAND_LIST_TYPE) -> ID3D12CommandQueue {
    dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: ty, ..Default::default() })
        .expect("CreateCommandQueue")
}

unsafe fn make_buffer(
    dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ty: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    bytes: u64,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        state,
        None,
        &mut r,
    )
    .expect("CreateCommittedResource");
    r.unwrap()
}

unsafe fn make_copy_list(
    dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    ty: D3D12_COMMAND_LIST_TYPE,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
    bytes: u64,
) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList, ID3D12CommandList) {
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(ty).expect("CreateCommandAllocator");
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, ty, &alloc, None).expect("CreateCommandList");
    list.CopyBufferRegion(dst, 0, src, 0, bytes);
    list.Close().expect("Close");
    let cl: ID3D12CommandList = list.cast().expect("cast ID3D12CommandList");
    (alloc, list, cl)
}

unsafe fn write_u64(buf: &ID3D12Resource, val: u64) {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr)).expect("Map upload");
    *(ptr as *mut u64) = val;
    buf.Unmap(0, None);
}

unsafe fn read_u64(buf: &ID3D12Resource) -> u64 {
    let mut ptr: *mut c_void = std::ptr::null_mut();
    buf.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 8 }), Some(&mut ptr)).expect("Map readback");
    let v = *(ptr as *const u64);
    buf.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    v
}

unsafe fn wait_fence_until(fence: &ID3D12Fence, target: u64, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while fence.GetCompletedValue() < target {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    true
}

/// Panic-safe guard that waits for all submitted GPU work on `queues` to finish before any
/// command allocators or buffers declared earlier in the test are dropped. Declare immediately
/// BEFORE `QueueCleanup` so `QueueCleanup` flushes held queues first and `DrainQueuesOnDrop`
/// drains the GPU second.
struct DrainQueuesOnDrop {
    dev: windows::Win32::Graphics::Direct3D12::ID3D12Device,
    queues: Vec<ID3D12CommandQueue>,
}

impl Drop for DrainQueuesOnDrop {
    fn drop(&mut self) {
        unsafe {
            let Ok(f): windows::core::Result<ID3D12Fence> = self.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE) else {
                return;
            };
            for (i, q) in self.queues.iter().enumerate() {
                let target = i as u64 + 1;
                if q.Signal(&f, target).is_ok() {
                    let _ = wait_fence_until(&f, target, Duration::from_secs(2));
                }
            }
        }
    }
}

/// Panic-safe test guard ensuring held queues are released and fences pruned on exit.
struct QueueCleanup {
    fences: Vec<(ID3D12Fence, u64)>,
    queues: Vec<usize>,
}

impl Drop for QueueCleanup {
    fn drop(&mut self) {
        for (f, v) in &self.fences {
            unsafe {
                let _ = f.Signal(*v);
            }
            note_cpu_signal(f.as_raw() as usize, *v);
        }
        for &q in &self.queues {
            let _ = wait_queue_unheld(q, Duration::from_secs(2));
            test_hooks::forget_queue(q);
            crate::hle::d3d12x::queue_submit::release(q, || 0);
        }
        test_hooks::prune_completed();
    }
}

#[test]
fn wait_is_satisfied_pure_predicate() {
    assert!(wait_is_satisfied(0, 0, 0));
    assert!(!wait_is_satisfied(1, 0, 0));
    assert!(!wait_is_satisfied(5, 4, 4));
    assert!(wait_is_satisfied(5, 5, 0));
    assert!(wait_is_satisfied(5, 6, 0));
    assert!(wait_is_satisfied(5, 0, 5));
    assert!(wait_is_satisfied(5, 0, 9));
    assert!(wait_is_satisfied(5, 0, u64::MAX));
}

#[test]
fn switch_off_executes_native_callbacks_directly_without_deferral() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _off = test_hooks::ThreadEnableGuard::disable();
    assert!(!enabled(), "deferred waits must be disabled when guard disables it");
    unsafe {
        let q = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let _clean = QueueCleanup { fences: vec![(f.clone(), 1)], queues: vec![q.as_raw() as usize] };

        let mut called_wait = false;
        submit_wait(&q, &f, 1, || {
            called_wait = true;
            Ok(())
        })
        .expect("submit_wait");
        assert!(called_wait, "switch-off path must invoke native_wait directly");
        assert!(!is_queue_held(q.as_raw() as usize), "switch-off path must not hold queue");

        let mut called_sig = false;
        submit_signal(&q, &f, 1, || {
            called_sig = true;
            Ok(())
        })
        .expect("submit_signal");
        assert!(called_sig, "switch-off path must invoke native_sig directly");
    }
}

#[test]
fn two_queue_wait_before_signal_defers_and_flushes_in_exact_fifo_order() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let fence_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence_prod");
        let fence_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence_done");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let shared = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let readback = make_buffer(&dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 256);
        const MAGIC: u64 = 0xDEAD_BEEF_CAFE_BABE;
        write_u64(&upload, MAGIC);

        let (_a0, _l0, cl_prod) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &shared, &upload, 8);
        let (_a1, _l1, cl_cons) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &readback, &shared, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(fence_prod.clone(), 10), (fence_done.clone(), 10)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        let q1_raw = q1.as_raw() as usize;
        let cl_cons_raw = cl_cons.as_raw() as usize;

        // Consumer submits Wait + Execute + Signal + try_Signal BEFORE producer submits anything.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &fence_prod, 1).expect("q1 wait");
        crate::hle::d3d12x::real::native_queue_execute(&q1, &cl_cons);
        crate::hle::d3d12x::real::native_queue_signal(&q1, &fence_done, 1).expect("q1 signal 1");
        assert!(
            crate::hle::d3d12x::real::try_native_queue_signal(&q1, &fence_done, 2)
                .expect("lease uncontended")
                .is_ok(),
            "internal try_native_queue_signal on held queue must enqueue cleanly"
        );

        assert!(is_queue_held(q1_raw), "consumer queue must be held while producer signal is unsubmitted");
        assert_eq!(test_hooks::queued_op_count(q1_raw), 4, "Wait + Execute + 2 Signals must stay in FIFO backlog");
        assert!(is_list_deferred(cl_cons_raw), "deferred command list must be tracked as deferred");
        assert_eq!(fence_done.GetCompletedValue(), 0, "deferred Signals must not reach GPU prematurely");
        // `held_edges` uses non-blocking `STATE.try_lock()`; retry briefly if an unrelated
        // parallel GPU test happens to hold `STATE` for a microsecond.
        let edges_deadline = Instant::now() + Duration::from_millis(500);
        let edges = loop {
            let e = held_edges(|raw| if raw == q1_raw { 1 } else { 0 });
            if e.as_slice() != ["(deferred queues locked)"] || Instant::now() >= edges_deadline {
                break e;
            }
            std::thread::yield_now();
        };
        assert!(
            edges.iter().any(|e| e.contains("q1 deferred (4 ops, front Wait")),
            "ucl-sync-watch edges must expose held queue backlog, got: {edges:?}"
        );

        // Producer executes upload->shared and submits Signal(fence_prod, 1).
        let gpu_notifies_before = GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed);
        crate::hle::d3d12x::real::native_queue_execute(&q0, &cl_prod);
        crate::hle::d3d12x::real::native_queue_signal(&q0, &fence_prod, 1).expect("q0 signal");

        // Condvar-driven `ucl-defer-flush` must be woken directly by the GPU signal (not by
        // the 50 ms watchdog fallback).
        assert!(
            GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed) > gpu_notifies_before,
            "producer GPU signal must directly notify ucl-defer-flush"
        );
        assert!(
            wait_queue_unheld(q1_raw, Duration::from_secs(5)),
            "producer Signal must wake ucl-defer-flush to drain consumer queue"
        );
        assert!(!is_list_deferred(cl_cons_raw), "flushed command list must no longer be marked deferred");
        assert!(wait_fence_until(&fence_done, 2, Duration::from_secs(5)), "consumer work did not complete");
        assert_eq!(read_u64(&readback), MAGIC, "FIFO order across q0 -> q1 copy must deliver producer bytes");
    }
}

#[test]
fn multi_hop_chain_q0_q1_q2_cascades_and_preserves_fifo_order() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q2 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f0: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f0");
        let f1: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f1");
        let f2: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f2");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let buf0 = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let buf1 = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let readback = make_buffer(&dev, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 256);
        const MAGIC: u64 = 0x1122_3344_5566_7788;
        write_u64(&upload, MAGIC);

        let (_a0, _l0, cl0) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &buf0, &upload, 8);
        let (_a1, _l1, cl1) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &buf1, &buf0, 8);
        let (_a2, _l2, cl2) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &readback, &buf1, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone(), q2.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f0.clone(), 5), (f1.clone(), 5), (f2.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize, q2.as_raw() as usize],
        };

        // Run 3 multi-hop rounds so a rare 50 ms watchdog tick between `q1` Signal and
        // `record_gpu_signal_locked` cannot flake the cascade-notify assertion while a broken
        // cascade (<= 3 notifies) is always caught.
        let gpu_notifies_before = GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed);
        for round in 1..=3u64 {
            let magic = MAGIC.wrapping_add(round);
            write_u64(&upload, magic);

            // Submit q1 and q2 strictly before q0.
            crate::hle::d3d12x::real::native_queue_wait(&q1, &f0, round).expect("q1 wait f0");
            crate::hle::d3d12x::real::native_queue_execute(&q1, &cl1);
            crate::hle::d3d12x::real::native_queue_signal(&q1, &f1, round).expect("q1 signal f1");

            crate::hle::d3d12x::real::native_queue_wait(&q2, &f1, round).expect("q2 wait f1");
            crate::hle::d3d12x::real::native_queue_execute(&q2, &cl2);
            crate::hle::d3d12x::real::native_queue_signal(&q2, &f2, round).expect("q2 signal f2");

            // q1's Signal(f1, round) was deferred, so q2's Wait(f1, round) MUST also be held.
            assert!(is_queue_held(q1.as_raw() as usize), "q1 must wait for f0");
            assert!(is_queue_held(q2.as_raw() as usize), "q2 must wait for q1's deferred f1 signal");

            // Now q0 runs and signals f0 -> ucl-defer-flush cascades through q1 and q2!
            crate::hle::d3d12x::real::native_queue_execute(&q0, &cl0);
            crate::hle::d3d12x::real::native_queue_signal(&q0, &f0, round).expect("q0 signal f0");

            assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)), "q1 must flush");
            assert!(wait_queue_unheld(q2.as_raw() as usize, Duration::from_secs(5)), "q2 must cascade-flush after q1");
            assert!(wait_fence_until(&f2, round, Duration::from_secs(5)), "q2 completion fence timed out");
            assert_eq!(read_u64(&readback), magic, "multi-hop q0 -> q1 -> q2 copy must preserve exact bytes");
        }
        assert!(
            GPU_SIGNAL_NOTIFIES.load(Ordering::Relaxed) >= gpu_notifies_before + 4,
            "multi-hop cascade must notify on both q0->q1 and q1->q2 GPU signals across 3 rounds"
        );
    }
}

#[test]
fn cpu_fence_signal_releases_held_consumer_queue_promptly() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_cpu: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_cpu");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let dst = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let (_a, _l, cl) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &dst, &upload, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_cpu.clone(), 20), (f_done.clone(), 20)],
            queues: vec![q1.as_raw() as usize],
        };

        let q1_raw = q1.as_raw() as usize;
        let f_cpu_raw = f_cpu.as_raw() as usize;

        // Rounds 1..=2 arm `HoldFlushUntilCpuSignalGuard` across `f_cpu.Signal` -> `note_cpu_signal`
        // so neither `ucl-sync-watchdog` (woken immediately by `submit_wait`) nor unrelated parallel
        // GPU signal calls can claim `q1` during that unlocked gap and steal `CPU_SIGNAL_RELEASES`.
        // The guard is released atomically inside `note_cpu_signal` under `STATE` (so its `Drop` is
        // a no-op and `wait_queue_unheld` still proves `note_cpu_signal` directly woke the flusher).
        // Round 3 runs completely unguarded to exercise the raw production sequence end-to-end.
        for round in 1..=3u64 {
            let target = round * 5;
            crate::hle::d3d12x::real::native_queue_wait(&q1, &f_cpu, target).expect("q1 wait");
            crate::hle::d3d12x::real::native_queue_execute(&q1, &cl);
            crate::hle::d3d12x::real::native_queue_signal(&q1, &f_done, round).expect("q1 signal");
            assert!(is_queue_held(q1_raw));

            let _hold = (round <= 2).then(|| test_hooks::HoldFlushUntilCpuSignalGuard::arm(q1_raw, f_cpu_raw));

            // Snapshot BEFORE `f_cpu.Signal(target)`: in D3D12, `D3D12CreateDevice` returns a
            // process-wide singleton per adapter, so on single-adapter WARP CI runners an
            // unrelated parallel test adopting the WARP device makes `f_cpu` adopted as well;
            // its `Signal` hook then calls `note_cpu_signal` (releasing `_hold` and bumping
            // `CPU_SIGNAL_RELEASES`) before the explicit `note_cpu_signal` call below.
            let before = CPU_SIGNAL_RELEASES.load(Ordering::Relaxed);
            // Release via CPU fence.Signal + note_cpu_signal (cycle-break / title CPU signal path).
            f_cpu.Signal(target).expect("CPU fence.Signal");
            note_cpu_signal(f_cpu_raw, target);
            if round <= 2 {
                assert!(
                    CPU_SIGNAL_RELEASES.load(Ordering::Relaxed) > before,
                    "CPU signal releasing a held queue must record release and wake flusher (round {round})"
                );
            }

            assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)), "CPU signal must flush consumer queue");
            assert!(wait_fence_until(&f_done, round, Duration::from_secs(5)), "consumer work must complete after CPU signal");
        }
    }
}

#[test]
fn cpu_wait_on_held_consumer_fence_completes_when_producer_submits() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _global = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let dst = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let (_a, _l, cl) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &dst, &upload, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 5), (f_done.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        // Hold q1 on unsubmitted f_prod >= 1 with work that signals f_done = 1.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait");
        crate::hle::d3d12x::real::native_queue_execute(&q1, &cl);
        crate::hle::d3d12x::real::native_queue_signal(&q1, &f_done, 1).expect("q1 signal");
        assert!(is_queue_held(q1.as_raw() as usize));

        let ready = Arc::new(Barrier::new(2));
        let w_ready = Arc::clone(&ready);
        let w_fence = SendFence(f_done.clone());
        let waiter = std::thread::spawn(move || -> (u32, u64) {
            let ev = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            assert!(!ev.is_null());
            w_fence
                .0
                .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE(ev))
                .expect("SetEventOnCompletion");
            w_ready.wait();
            let rc = WaitForSingleObject(ev, 5_000);
            let val = w_fence.0.GetCompletedValue();
            CloseHandle(ev);
            (rc, val)
        });

        ready.wait();
        assert_eq!(f_done.GetCompletedValue(), 0, "f_done must stay 0 before producer submits");

        let p_q0 = SendQueue(q0.clone());
        let p_fence = SendFence(f_prod.clone());
        let producer = std::thread::spawn(move || {
            let _on = test_hooks::ThreadEnableGuard::enable();
            crate::hle::d3d12x::real::native_queue_signal(&p_q0.0, &p_fence.0, 1).expect("producer signal");
        });
        producer.join().expect("producer thread");

        let (rc, val) = waiter.join().expect("waiter thread");
        assert_eq!(rc, WAIT_OBJECT_0, "CPU SetEventOnCompletion wait on held consumer fence must not deadlock");
        assert!(val >= 1, "f_done GetCompletedValue must reach 1 after flush, got {val}");
        assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)));
    }
}

#[test]
fn already_submitted_and_completed_waits_bypass_deferral_unless_queue_already_held() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_sub: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_sub");
        let f_init: ID3D12Fence = dev.CreateFence(7, D3D12_FENCE_FLAG_NONE).expect("f_init");
        let f_hold: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_hold");
        let _clean = QueueCleanup {
            fences: vec![(f_sub.clone(), 5), (f_hold.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        // 1. Producer signals f_sub = 3 BEFORE consumer waits -> NOT deferred.
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_sub, 3).expect("q0 signal");
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_sub, 3).expect("q1 wait f_sub");
        assert!(!is_queue_held(q1.as_raw() as usize), "already-submitted wait must not defer");

        // 2. Fence initialized at 7 -> Wait(7) NOT deferred.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_init, 7).expect("q1 wait f_init");
        assert!(!is_queue_held(q1.as_raw() as usize), "already-completed wait must not defer");

        // 3. Once q1 IS held on f_hold >= 1, even an already-completed Wait(f_init, 7) MUST stay
        //    behind f_hold in FIFO order rather than overtaking it.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_hold, 1).expect("q1 wait f_hold");
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_init, 7).expect("q1 wait f_init behind hold");
        assert!(is_queue_held(q1.as_raw() as usize));
        assert_eq!(test_hooks::queued_op_count(q1.as_raw() as usize), 2, "satisfied wait on held queue must stay FIFO");

        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_hold, 1).expect("q0 signal f_hold");
        assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)));
    }
}

#[test]
fn signal_under_external_lock_flushes_off_caller_thread_and_unblocks_wait_list_executed() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _global = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let dst = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let (_a, _l, cl) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &dst, &upload, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 5), (f_done.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };
        let cl_raw = cl.as_raw() as usize;

        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait");
        crate::hle::d3d12x::real::native_queue_execute(&q1, &cl);
        crate::hle::d3d12x::real::native_queue_signal(&q1, &f_done, 1).expect("q1 signal");
        assert!(is_list_deferred(cl_raw));
        assert_eq!(
            wait_list_executed(cl_raw, Duration::from_millis(15)),
            WaitOutcome::Timeout,
            "wait_list_executed must time out while list is still deferred"
        );

        let waits_before = RAW_LIST_WAITS.load(Ordering::Relaxed);
        let barrier = Arc::new(Barrier::new(2));
        let b2 = Arc::clone(&barrier);
        let list_waiter = std::thread::spawn(move || {
            let _on = test_hooks::ThreadEnableGuard::enable();
            b2.wait();
            wait_list_executed(cl_raw, Duration::from_secs(5))
        });

        barrier.wait();
        // Wait until `list_waiter` has actually registered inside `wait_list_executed` before
        // signaling `q0`, so a slow scheduler cannot flush `q1` before `wait_list_executed` enters.
        let waiter_deadline = Instant::now() + Duration::from_secs(2);
        while RAW_LIST_WAITS.load(Ordering::Relaxed) == waits_before && Instant::now() < waiter_deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            RAW_LIST_WAITS.load(Ordering::Relaxed) > waits_before,
            "list_waiter must enter wait_list_executed before signal"
        );
        // Hold BOTH an outer queue_submit lease AND a non-reentrant caller lock across
        // native_queue_signal: flushing runs strictly on `ucl-defer-flush` (never inline on the
        // signaling thread), so `q1` drains even while the caller holds its own locks!
        let caller_lock = Mutex::new(());
        {
            let _held_subsystem_lock = caller_lock.lock().unwrap();
            crate::hle::d3d12x::queue_submit::with(q0.as_raw() as usize, || {
                crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal");
                assert!(
                    wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)),
                    "ucl-defer-flush must drain q1 off-thread even while producer still holds queue lease + subsystem lock"
                );
            });
        }
        assert_eq!(
            list_waiter.join().expect("list_waiter"),
            WaitOutcome::Waited,
            "wait_list_executed must unblock on flush"
        );
        assert!(wait_fence_until(&f_done, 1, Duration::from_secs(5)));
    }
}

#[test]
fn raw_entry_points_and_poll_watchdog_flush_external_signal() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_ext: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_ext");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let dst = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let (_a, _l, cl) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &dst, &upload, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_ext.clone(), 5), (f_done.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        let q1_raw = q1.as_raw();
        let f_ext_raw = f_ext.as_raw();
        let f_done_raw = f_done.as_raw();
        let mut native_wait_called = false;
        let hr = crate::hle::d3d12x::queue_submit::with(q1_raw as usize, || {
            submit_wait_raw(q1_raw, f_ext_raw, 2, || {
                native_wait_called = true;
                0
            })
        });
        assert_eq!(hr, 0);
        assert!(!native_wait_called, "unsatisfied submit_wait_raw must defer instead of calling native wait");

        let mut native_exec_called = false;
        let mut native_sig_called = false;
        crate::hle::d3d12x::queue_submit::with(q1_raw as usize, || {
            submit_execute_raw(q1_raw, &[cl.as_raw()], || {
                native_exec_called = true;
            });
            let sig_hr = submit_signal_raw(q1_raw, f_done_raw, 1, || {
                native_sig_called = true;
                0
            });
            assert_eq!(sig_hr, 0);
        });
        assert!(!native_exec_called && !native_sig_called, "held queue must defer raw execute and signal");
        assert!(is_queue_held(q1_raw as usize));
        assert!(stats_summary().contains("held_queues="));

        // Poll watchdog while still unsatisfied with zero timeout (exercises stuck-wait logging path).
        poll_watchdog(
            Duration::ZERO,
            false,
            Duration::from_secs(60),
            Duration::from_secs(300),
            0,
            |raw| raw,
            || "test-edges".into(),
        );
        assert!(is_queue_held(q1_raw as usize), "poll_watchdog must not flush an unsatisfied wait");

        // Signal fence directly on CPU WITHOUT note_cpu_signal: poll_watchdog must wake
        // ucl-defer-flush once fence completed externally.
        f_ext.Signal(2).expect("external CPU signal");
        poll_watchdog(
            Duration::from_secs(60),
            false,
            Duration::from_secs(60),
            Duration::from_secs(300),
            0,
            |raw| raw,
            || "test-edges".into(),
        );
        assert!(
            wait_queue_unheld(q1_raw as usize, Duration::from_secs(5)),
            "poll_watchdog must wake ucl-defer-flush once fence completed externally"
        );
        assert!(wait_fence_until(&f_done, 1, Duration::from_secs(5)), "deferred signal did not complete");
        forget_fence(f_done_raw as usize);
    }
}

#[test]
fn deferred_present_enqueues_behind_wait_flushes_in_fifo_and_cancels_cleanly() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory4, IDXGISwapChain3, DXGI_SCALING_STRETCH,
        DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, WS_OVERLAPPEDWINDOW,
    };

    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let f_after: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_after");
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 10), (f_after.clone(), 10)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let title: Vec<u16> = "ucl-defer-present-test\0".encode_utf16().collect();
        let hwnd_raw = CreateWindowExW(
            0,
            class.as_ptr(),
            title.as_ptr(),
            WS_OVERLAPPEDWINDOW,
            0,
            0,
            64,
            64,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
        );
        if hwnd_raw.is_null() {
            return crate::gpu::recomp::runner::skip_test("headless session without HWND");
        }
        struct HwndGuard(windows_sys::Win32::Foundation::HWND);
        impl Drop for HwndGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = DestroyWindow(self.0);
                }
            }
        }
        let _hwnd_guard = HwndGuard(hwnd_raw);
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            return crate::gpu::recomp::runner::skip_test("no DXGI factory");
        };
        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: 64,
            Height: 64,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            ..Default::default()
        };
        let Ok(sc1) = factory.CreateSwapChainForHwnd(
            &q1,
            windows::Win32::Foundation::HWND(hwnd_raw),
            &desc,
            None,
            None,
        ) else {
            return crate::gpu::recomp::runner::skip_test("CreateSwapChainForHwnd unavailable");
        };
        let sc: IDXGISwapChain3 = sc1.cast().expect("IDXGISwapChain3");
        let q1_raw = q1.as_raw() as usize;

        // When q1 is NOT held, try_begin_present allows presenting and enqueue_present_if_held is false.
        assert!(try_begin_present(q1_raw), "unheld queue must permit Present");
        assert!(!enqueue_present_if_held(&q1, &sc), "unheld queue must not defer Present");
        assert!(!test_hooks::has_queued_present(q1_raw));

        // 1. Hold q1 on f_prod >= 1 and enqueue Present -> must queue in FIFO behind Wait.
        let drops_before = PRESENT_DROPS.load(Ordering::Relaxed);
        let bb_before = sc.GetCurrentBackBufferIndex();
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait 1");
        assert!(enqueue_present_if_held(&q1, &sc), "held queue must defer Present in FIFO order");
        assert!(test_hooks::has_queued_present(q1_raw));
        assert!(
            !try_begin_present(q1_raw),
            "atomic try_begin_present must refuse overlapping Present while one is queued"
        );
        assert_eq!(
            PRESENT_DROPS.load(Ordering::Relaxed),
            drops_before + 1,
            "try_begin_present == false must increment PRESENT_DROPS"
        );
        assert_eq!(
            sc.GetCurrentBackBufferIndex(),
            bb_before,
            "deferred Present must not execute before producer Signal"
        );
        crate::hle::d3d12x::real::native_queue_signal(&q1, &f_after, 1).expect("q1 signal after present");

        // Producer signals f_prod = 1 -> ucl-defer-flush drains Wait, Present, Signal in FIFO order.
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal 1");
        assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
        assert!(try_begin_present(q1_raw), "after flush, try_begin_present must allow next Present");
        assert!(!test_hooks::has_queued_present(q1_raw));
        assert!(wait_fence_until(&f_after, 1, Duration::from_secs(5)));
        assert_ne!(
            sc.GetCurrentBackBufferIndex(),
            bb_before,
            "flushed DeferredOp::Present must advance the swap chain back-buffer index"
        );

        // 2. Cancel path: hold q1 on f_prod >= 2, enqueue Present, then cancel_queued_presents_and_wait.
        let bb_cancel = sc.GetCurrentBackBufferIndex();
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 2).expect("q1 wait 2");
        assert!(enqueue_present_if_held(&q1, &sc));
        assert!(!try_begin_present(q1_raw));
        assert_eq!(PRESENT_DROPS.load(Ordering::Relaxed), drops_before + 2);
        cancel_queued_presents_and_wait(q1_raw);
        assert!(try_begin_present(q1_raw), "cancel must clear queued Present");
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 2).expect("q0 signal 2");
        assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
        assert_eq!(
            sc.GetCurrentBackBufferIndex(),
            bb_cancel,
            "cancelled Present must not execute on flush"
        );
    }
}

#[test]
fn title_list_release_while_deferred_tears_down_wrapper_on_flush() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");

        let alloc: ID3D12CommandAllocator = dev
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("alloc");
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 5), (f_done.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };
        let primary_raw = crate::hle::d3d12x::real::create_raw_pc_command_list(
            dev.as_raw(),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            alloc.as_raw() as usize,
            0,
        )
        .expect("create_raw_pc_command_list");
        // Close the adopted primary PC command list through its adopted vtable (cl_close) so
        // Agility SDK 1.621+'s Close() vtable swap is re-adopted via preserve_vtable and keeps
        // cl_release hooked, matching real title execution.
        let vt_primary = *(primary_raw as *const *const usize);
        let close_fn: unsafe extern "system" fn(*mut c_void) -> i32 =
            std::mem::transmute(*vt_primary.add(9));
        assert!(close_fn(primary_raw) >= 0, "primary Close failed");
        let wrapper = crate::hle::d3d12x::title_list::wrap(primary_raw);
        assert_eq!(
            crate::hle::d3d12x::title_list::wrapper_of(primary_raw),
            Some(wrapper),
            "wrapper must be registered for primary"
        );

        // Hold q1 on f_prod >= 1 and defer Execute([primary_raw]) -> bumps primary COM refcount 1 -> 2.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait");
        crate::hle::d3d12x::queue_submit::with(q1.as_raw() as usize, || {
            submit_execute_raw(q1.as_raw(), &[primary_raw], || {
                panic!("must defer Execute on held queue")
            });
        });
        crate::hle::d3d12x::real::native_queue_signal(&q1, &f_done, 1).expect("q1 signal");
        assert!(is_list_deferred(primary_raw as usize));

        // Title releases the wrapper while primary is still sitting in DeferredOp::Execute (refcount 2 -> 1).
        let vt = *(wrapper as *const *const usize);
        let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
        let refs_after_title_release = rel_fn(wrapper);
        assert_eq!(
            refs_after_title_release, 1,
            "deferred_queue must keep primary alive until flushed"
        );

        // Producer signals f_prod = 1 -> ucl-defer-flush executes and drops SendCommandList(primary),
        // triggering real::cl_release -> forget_command_list -> title_list::on_primary_destroyed!
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal");
        assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)));
        assert!(wait_fence_until(&f_done, 1, Duration::from_secs(5)));
        assert_eq!(
            crate::hle::d3d12x::title_list::wrapper_of(primary_raw),
            None,
            "final Release of deferred primary must tear down title_list wrapper and clear WRAPPER_OF"
        );
    }
}

#[test]
fn title_list_aba_teardown_never_touches_new_wrapper_at_reused_primary() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        // Synthetic non-null primary pointer (never dereferenced by wrap/teardown_wrapper_if_live).
        let reused_primary = 0x0000_7FFF_1234_0000usize as *mut c_void;
        let w_old = crate::hle::d3d12x::title_list::wrap(reused_primary);
        let (peeked_old, gen_old) = crate::hle::d3d12x::title_list::peek_primary_wrapper(reused_primary as usize)
            .expect("w_old must be registered");
        assert_eq!(peeked_old, w_old as usize);
        assert_ne!(gen_old, 0);

        // Simulate address reuse: a newer wrapper `w_new` is wrapped at the SAME `reused_primary`
        // address BEFORE the racing thread finishes post-free teardown of `w_old`.
        let w_new = crate::hle::d3d12x::title_list::wrap(reused_primary);
        assert_ne!(w_old, w_new);
        let (peeked_new, gen_new) = crate::hle::d3d12x::title_list::peek_primary_wrapper(reused_primary as usize)
            .expect("w_new must be registered");
        assert_eq!(peeked_new, w_new as usize);
        assert_ne!(gen_new, 0);
        assert_ne!(gen_old, gen_new);

        // Late teardown of `w_old` MUST free only `w_old` and leave `w_new` completely intact!
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(reused_primary as usize, w_old as usize, gen_old);
        assert_eq!(
            crate::hle::d3d12x::title_list::peek_primary_wrapper(reused_primary as usize),
            Some((w_new as usize, gen_new)),
            "ABA teardown of W_old must never remove W_new from PRIMARY_TO_WRAPPER"
        );
        assert_eq!(
            crate::hle::d3d12x::title_list::wrapper_of(reused_primary),
            Some(w_new),
            "ABA teardown of W_old must never remove W_new from WRAPPER_OF"
        );

        // Second teardown of `w_old` is a safe idempotent no-op.
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(reused_primary as usize, w_old as usize, gen_old);
        assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(reused_primary), Some(w_new));

        // Clean up `w_new`.
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(reused_primary as usize, w_new as usize, gen_new);
        assert_eq!(crate::hle::d3d12x::title_list::peek_primary_wrapper(reused_primary as usize), None);
        assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(reused_primary), None);
    }
}

#[test]
fn title_list_wrapper_address_aba_teardown_never_frees_newer_generation() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = test_hooks::ThreadEnableGuard::enable();

    // 1. Deterministic same-wrapper-address ABA check: tear down `(w_old, gen1)`, register a
    //    brand-new `(w_new, gen2)`, and invoke `teardown_wrapper_if_live` against `w_new`'s exact
    //    address with stale `gen1` (modeling the allocator recycling `w_old`'s address for `w_new`
    //    between `real::cl_release`'s teardown and `title_list::release`'s trailing teardown).
    unsafe {
        let primary_old = 0x0000_7FFF_2234_0000usize as *mut c_void;
        let primary_new = 0x0000_7FFF_2234_1000usize as *mut c_void;

        let w_old = crate::hle::d3d12x::title_list::wrap(primary_old);
        let (_, gen1) = crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_old as usize)
            .expect("w_old must be registered");
        assert_ne!(gen1, 0);
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(primary_old as usize, w_old as usize, gen1);
        assert!(!crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w_old as usize, gen1));

        let w_new = crate::hle::d3d12x::title_list::wrap(primary_new);
        let (_, gen2) = crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_new as usize)
            .expect("w_new must be registered");
        assert_ne!(gen2, 0);
        assert_ne!(gen1, gen2, "each tracked wrapper allocation must receive a distinct generation");
        assert!(crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w_new as usize, gen2));

        // Stale `gen1` targeting `w_new`'s exact address (both with `primary_old` and `primary_new`)
        // MUST be a no-op and leave `(w_new, gen2)` completely live and intact.
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(primary_old as usize, w_new as usize, gen1);
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(primary_new as usize, w_new as usize, gen1);
        assert!(
            crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w_new as usize, gen2),
            "stale generation must never remove a newly allocated wrapper at the same address from LIVE_WRAPPERS"
        );
        assert_eq!(
            crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_new as usize),
            Some((w_new as usize, gen2)),
            "stale generation must never erase PRIMARY_TO_WRAPPER for the newer wrapper"
        );
        assert_eq!(
            crate::hle::d3d12x::title_list::wrapper_of(primary_new),
            Some(w_new),
            "stale generation must never erase WRAPPER_OF for the newer wrapper"
        );

        // Matching `(w_new, gen2)` tears down cleanly.
        crate::hle::d3d12x::title_list::teardown_wrapper_if_live(primary_new as usize, w_new as usize, gen2);
        assert!(!crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w_new as usize, gen2));
        assert_eq!(crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_new as usize), None);
        assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_new), None);
    }

    // 2. End-to-end `title_list::release` -> `real::cl_release` -> concurrent `title_list::wrap`
    //    during native `Release` -> trailing `teardown_wrapper_if_live` in `title_list::release`.
    {
        #[repr(C)]
        struct ReusedPrimary {
            vtable: usize,
            refs: u32,
            rewrapped: *mut c_void,
            rewrapped_gen: u64,
        }
        unsafe extern "system" fn rp_add_ref(this: *mut c_void) -> u32 {
            let p = &mut *(this as *mut ReusedPrimary);
            p.refs += 1;
            p.refs
        }
        unsafe extern "system" fn rp_release_and_rewrap(this: *mut c_void) -> u32 {
            let p = &mut *(this as *mut ReusedPrimary);
            p.refs -= 1;
            if p.refs == 0 && p.rewrapped.is_null() {
                p.refs = 1;
                let w2 = crate::hle::d3d12x::title_list::wrap(this);
                p.rewrapped = w2;
                p.rewrapped_gen = crate::hle::d3d12x::title_list::peek_primary_wrapper(this as usize)
                    .expect("fresh wrapper must be registered")
                    .1;
                return 0;
            }
            p.refs
        }

        let pc_vt = [0usize, rp_add_ref as usize, rp_release_and_rewrap as usize];
        let ext_vt = [
            pc_vt.as_ptr() as usize,
            0usize,
            rp_add_ref as usize,
            crate::hle::d3d12x::real::cl_release_ptr_for_test(),
        ];
        let ext_vtable_ptr = ext_vt.as_ptr() as usize + std::mem::size_of::<usize>();
        let mut primary = ReusedPrimary {
            vtable: ext_vtable_ptr,
            refs: 1,
            rewrapped: std::ptr::null_mut(),
            rewrapped_gen: 0,
        };
        let primary_raw = &mut primary as *mut ReusedPrimary as *mut c_void;
        unsafe {
            let w1 = crate::hle::d3d12x::title_list::wrap(primary_raw);
            let (_, gen1) = crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_raw as usize)
                .expect("w1 must be registered");
            let vt = *(w1 as *const *const usize);
            let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
            assert_eq!(rel_fn(w1), 0);

            let w2 = primary.rewrapped;
            let gen2 = primary.rewrapped_gen;
            assert!(!w2.is_null());
            assert_ne!(gen1, gen2, "re-wrapped object must have a distinct generation token");
            assert!(
                crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w2 as usize, gen2),
                "stale trailing teardown in title_list::release must never free w2"
            );
            assert_eq!(
                crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_raw as usize),
                Some((w2 as usize, gen2))
            );
            assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_raw), Some(w2));

            assert_eq!(rel_fn(w2), 0);
            assert_eq!(primary.refs, 0);
            assert!(!crate::hle::d3d12x::title_list::is_live_wrapper_gen_for_test(w2 as usize, gen2));
            assert_eq!(crate::hle::d3d12x::title_list::peek_primary_wrapper(primary_raw as usize), None);
            assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_raw), None);
        }
    }
}

#[test]
fn concurrent_caller_submits_and_flusher_preserve_fifo_order() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_gate");
        let f_seq: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_seq");

        let upload = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256);
        let dst = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 256);
        let (_a, _l, cl) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &dst, &upload, 8);
        let _drain = DrainQueuesOnDrop { dev: dev.clone(), queues: vec![q0.clone(), q1.clone()] };
        let _clean = QueueCleanup {
            fences: vec![(f_gate.clone(), 100), (f_seq.clone(), 100)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        // Hold q1 on f_gate >= 1, then release f_gate while caller concurrently submits 32
        // Execute+Signal pairs onto q1 (stressing the caller vs ucl-defer-flush handoff).
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_gate, 1).expect("q1 wait");
        let start = Arc::new(Barrier::new(2));
        let s2 = Arc::clone(&start);
        let pq0 = SendQueue(q0.clone());
        let pf = SendFence(f_gate.clone());
        let producer = std::thread::spawn(move || {
            let _on = test_hooks::ThreadEnableGuard::enable();
            s2.wait();
            crate::hle::d3d12x::real::native_queue_signal(&pq0.0, &pf.0, 1).expect("q0 signal");
        });

        start.wait();
        for i in 1..=32u64 {
            crate::hle::d3d12x::real::native_queue_execute(&q1, &cl);
            crate::hle::d3d12x::real::native_queue_signal(&q1, &f_seq, i).expect("q1 seq signal");
        }
        producer.join().expect("producer");
        assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)));
        assert!(
            wait_fence_until(&f_seq, 32, Duration::from_secs(5)),
            "all 32 concurrent Execute+Signal pairs must reach GPU in order"
        );
    }
}

/// Live RTX 3060 residency-cliff repro (`0848` requirement #6b): drives DEFAULT + UPLOAD heaps
/// right up to the OS residency cliff (within 128 MB of `lb + nlb`, far past the 512 MB pool
/// ceiling and with NO `local_budget` ceiling) while `q_compute` holds a deferred unsatisfied
/// `Wait(fence, 10)` + copy + `Signal(done_fence, 1)`. Because `UCL_DEFER_UNSATISFIED_WAITS=1`
/// never hands the unsatisfied `Wait` to the driver, recording 40,000 `CopyBufferRegion` commands
/// on `cl_direct` at the cliff MUST NOT wedge, and once `q_direct` signals `fence(10)`, `q_compute`
/// flushes and completes `done_fence=1`.
#[test]
#[ignore = "live GPU residency-cliff repro: allocates near OS VRAM+system budget on real adapter"]
fn gpu_two_queue_residency_cliff_deferred_wait_prevents_wedge() {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory4, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
        DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    const MB: u64 = 1024 * 1024;
    const CHUNK_BYTES: u64 = 64 * MB;
    const MAX_TEST_BUDGET_MB: u64 = 32 * 1024;

    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = test_hooks::ThreadEnableGuard::enable();

    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
            return crate::gpu::recomp::runner::skip_test("no DXGI factory");
        };
        let mut chosen: Option<(u64, IDXGIAdapter3)> = None;
        for idx in 0..8u32 {
            let Ok(a1) = factory.EnumAdapters1(idx) else { break };
            let Ok(desc) = a1.GetDesc1() else { continue };
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 || desc.DedicatedVideoMemory == 0 {
                continue;
            }
            if let Ok(a3) = a1.cast::<IDXGIAdapter3>() {
                let vram = desc.DedicatedVideoMemory as u64;
                if chosen.as_ref().is_none_or(|(best, _)| vram > *best) {
                    chosen = Some((vram, a3));
                }
            }
        }
        let Some((_, adapter)) = chosen else {
            return crate::gpu::recomp::runner::skip_test("no discrete hardware adapter");
        };
        let query_segments = || -> Option<(u64, u64, u64, u64)> {
            let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local).ok()?;
            let (nl_u, nl_b) = adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local)
                .ok()
                .map_or((0, 0), |_| (non_local.CurrentUsage, non_local.Budget));
            Some((local.CurrentUsage, local.Budget, nl_u, nl_b))
        };
        let Some((_, lb, _, nlb)) = query_segments() else {
            return crate::gpu::recomp::runner::skip_test("QueryVideoMemoryInfo unavailable");
        };
        let total_os_budget = lb.saturating_add(nlb);
        if total_os_budget < 1024 * MB || (total_os_budget >> 20) > MAX_TEST_BUDGET_MB {
            return crate::gpu::recomp::runner::skip_test("adapter total OS budget outside bounded cliff test range");
        }
        let adapter_unk: windows::core::IUnknown = adapter.cast().unwrap();
        let Ok(dev) = crate::gpu::agility::create_device(Some(&adapter_unk), D3D_FEATURE_LEVEL_12_0) else {
            return crate::gpu::recomp::runner::skip_test("D3D12CreateDevice failed on discrete hardware adapter");
        };

        let q_direct = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q_compute = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let done_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("done_fence");

        let sdef = make_buffer(&dev, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, 65536);
        let sup = make_buffer(&dev, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 65536);
        let (_ca_c, _cl_c_gfx, cl_c) = make_copy_list(&dev, D3D12_COMMAND_LIST_TYPE_COMPUTE, &sdef, &sup, 4096);

        let ca_d: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let cl_d: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &ca_d, None).unwrap();

        struct CliffGuard {
            heaps: Vec<ID3D12Heap>,
            fence: ID3D12Fence,
            done_fence: ID3D12Fence,
            q_direct_raw: usize,
            q_compute_raw: usize,
        }
        impl Drop for CliffGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.fence.Signal(10);
                }
                note_cpu_signal(self.fence.as_raw() as usize, 10);
                let _ = wait_queue_unheld(self.q_compute_raw, Duration::from_secs(5));
                let _ = unsafe { wait_fence_until(&self.done_fence, 1, Duration::from_secs(5)) };
                self.heaps.clear();
                test_hooks::forget_queue(self.q_compute_raw);
                test_hooks::forget_queue(self.q_direct_raw);
                crate::hle::d3d12x::queue_submit::release(self.q_compute_raw, || 0);
                crate::hle::d3d12x::queue_submit::release(self.q_direct_raw, || 0);
                test_hooks::prune_completed();
            }
        }
        let mut guard = CliffGuard {
            heaps: Vec::new(),
            fence: fence.clone(),
            done_fence: done_fence.clone(),
            q_direct_raw: q_direct.as_raw() as usize,
            q_compute_raw: q_compute.as_raw() as usize,
        };

        // Arm unsatisfied cross-queue Wait(fence, 10) + Execute + Signal on q_compute through UCL's
        // deferred queue layer (never reaches the driver until q_direct signals fence=10).
        crate::hle::d3d12x::real::native_queue_wait(&q_compute, &fence, 10).expect("q_compute.Wait");
        crate::hle::d3d12x::real::native_queue_execute(&q_compute, &cl_c);
        crate::hle::d3d12x::real::native_queue_signal(&q_compute, &done_fence, 1).expect("q_compute.Signal");
        assert!(is_queue_held(q_compute.as_raw() as usize), "q_compute must be held in deferred_queue");

        // Push DEFAULT up to local budget and UPLOAD deep into the OS residency cliff zone
        // (within 128 MB of `lb + nlb`, far past the 512 MB pool ceiling, leaving enough room for
        // `cl_d`'s pushbuffer slabs so `cl_d.Close()` succeeds cleanly without OS OOM).
        let fill_start = Instant::now();
        let mut reached_cliff = false;
        for heap_ty in [D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD] {
            while fill_start.elapsed() < Duration::from_secs(15) {
                if let Some((lu, cur_lb, nlu, cur_nlb)) = query_segments() {
                    if heap_ty == D3D12_HEAP_TYPE_DEFAULT && cur_nlb > 0 && lu >= cur_lb {
                        break;
                    }
                    if lu + nlu >= (cur_lb + cur_nlb).saturating_sub(128 * MB) {
                        reached_cliff = true;
                        break;
                    }
                }
                let mut h: Option<ID3D12Heap> = None;
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: CHUNK_BYTES,
                    Properties: D3D12_HEAP_PROPERTIES { Type: heap_ty, ..Default::default() },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_NONE,
                };
                if dev.CreateHeap(&desc, &mut h).is_err() {
                    let _ = guard.heaps.pop();
                    let _ = guard.heaps.pop();
                    reached_cliff = true;
                    break;
                }
                if let Some(h) = h {
                    guard.heaps.push(h);
                }
            }
            if reached_cliff {
                break;
            }
        }
        if !reached_cliff {
            return crate::gpu::recomp::runner::skip_test("adapter did not reach OS residency cliff within 15 s");
        }
        if let Some((lu, cur_lb, nlu, cur_nlb)) = query_segments() {
            eprintln!(
                "deferred_wait cliff repro: usage {}+{}={} MB / budget {}+{}={} MB ({} heaps)",
                lu / MB,
                nlu / MB,
                (lu + nlu) / MB,
                cur_lb / MB,
                cur_nlb / MB,
                (cur_lb + cur_nlb) / MB,
                guard.heaps.len(),
            );
        }

        // Background 8 s escape watchdog in case of regression.
        let rec_done = Arc::new((Mutex::new(false), Condvar::new()));
        let watchdog_fired = Arc::new(AtomicBool::new(false));
        struct WatchdogGuard {
            done: Arc<(Mutex<bool>, Condvar)>,
            handle: Option<std::thread::JoinHandle<()>>,
        }
        impl Drop for WatchdogGuard {
            fn drop(&mut self) {
                {
                    let mut d = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
                    *d = true;
                    self.done.1.notify_all();
                }
                if let Some(h) = self.handle.take() {
                    let _ = h.join();
                }
            }
        }
        let wd_done = Arc::clone(&rec_done);
        let wd_fired = Arc::clone(&watchdog_fired);
        let wd_fence = SendFence(fence.clone());
        let wd_handle = std::thread::spawn(move || {
            let (lock, cv) = &*wd_done;
            let mut d = lock.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(8);
            while !*d {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    wd_fired.store(true, Ordering::Release);
                    let _ = wd_fence.0.Signal(10);
                    return;
                };
                let (g, _) = cv.wait_timeout(d, rem).unwrap_or_else(|e| e.into_inner());
                d = g;
            }
        });
        let wd_guard = WatchdogGuard { done: Arc::clone(&rec_done), handle: Some(wd_handle) };

        // Record 40,000 CopyBufferRegion commands at the residency cliff.
        let rec_t0 = Instant::now();
        for _ in 0..40_000 {
            cl_d.CopyBufferRegion(&sdef, 0, &sup, 0, 64);
        }
        cl_d.Close().expect("cl_d.Close");
        let rec_ms = rec_t0.elapsed().as_millis();
        drop(wd_guard);

        assert!(!watchdog_fired.load(Ordering::Acquire), "recording wedged >8 s at residency cliff!");
        assert!(rec_ms < 4_000, "direct recording stalled ({rec_ms} ms) at residency cliff");
        assert!(is_queue_held(q_compute.as_raw() as usize), "q_compute must still be held before producer signals");
        assert_eq!(done_fence.GetCompletedValue(), 0, "q_compute must not have executed prematurely");

        // Now q_direct submits Signal(fence, 10) -> q_compute flushes and completes cleanly!
        crate::hle::d3d12x::real::native_queue_signal(&q_direct, &fence, 10).expect("q_direct.Signal");
        assert!(wait_queue_unheld(q_compute.as_raw() as usize, Duration::from_secs(5)), "q_compute must flush");
        assert!(
            wait_fence_until(&done_fence, 1, Duration::from_secs(5)),
            "flushed q_compute work did not complete on GPU"
        );
        drop(guard);
    }
}

#[test]
fn status_tracker_formats_deltas_hold_peaks_and_suppresses_quiet_windows() {
    let mut tracker = StatusTracker::new();

    // Startup with zero activity stays silent.
    assert_eq!(
        tracker.sample(TelemetrySnapshot::ZERO, 0, Duration::ZERO, Duration::ZERO),
        None
    );

    // Window 1: 3 waits held (2 released), 10 ops deferred (7 flushed), 1 queue still held
    // for 45 ms while a completed hold in the window peaked at 18 ms, 2 present drops, 1 raw wait.
    let s1 = TelemetrySnapshot {
        deferred_waits: 3,
        released_waits: 2,
        deferred_ops: 10,
        flushed_ops: 7,
        gpu_notifies: 2,
        cpu_releases: 0,
        present_drops: 2,
        raw_list_waits: 1,
        raw_list_wait_timeouts: 0,
    };
    let line1 = tracker
        .sample(s1, 1, Duration::from_millis(45), Duration::from_millis(18))
        .expect("active window 1 must emit status line");
    assert_eq!(
        line1,
        "D3D12.X: deferred-queue (2 s): waits +3 (3) held / +2 (2) released, ops +10 (10) deferred / +7 (7) flushed, wakes +2 (2) gpu / +0 (0) cpu; held now 1 (oldest 45 ms, peak 45 ms window / 45 ms max); presents dropped +2 (2); raw list waits +1 (1) (+0 (0) timeout)"
    );

    // Window 2: same queue stays held across the whole window (no new counter increments),
    // oldest hold grows to 120 ms -> must still emit so live stalls are visible every 2 s.
    let line2 = tracker
        .sample(s1, 1, Duration::from_millis(120), Duration::ZERO)
        .expect("still-held queue must keep emitting every 2 s");
    assert_eq!(
        line2,
        "D3D12.X: deferred-queue (2 s): waits +0 (3) held / +0 (2) released, ops +0 (10) deferred / +0 (7) flushed, wakes +0 (2) gpu / +0 (0) cpu; held now 1 (oldest 120 ms, peak 120 ms window / 120 ms max); presents dropped +0 (2); raw list waits +0 (1) (+0 (0) timeout)"
    );

    // Window 3: held queue releases via CPU signal after 150 ms total hold + 1 raw timeout.
    let s3 = TelemetrySnapshot {
        deferred_waits: 3,
        released_waits: 3,
        deferred_ops: 10,
        flushed_ops: 10,
        gpu_notifies: 2,
        cpu_releases: 1,
        present_drops: 2,
        raw_list_waits: 2,
        raw_list_wait_timeouts: 1,
    };
    let line3 = tracker
        .sample(s3, 0, Duration::ZERO, Duration::from_millis(150))
        .expect("release window must emit status line");
    assert_eq!(
        line3,
        "D3D12.X: deferred-queue (2 s): waits +0 (3) held / +1 (3) released, ops +0 (10) deferred / +3 (10) flushed, wakes +0 (2) gpu / +1 (1) cpu; held now 0 (oldest 0 ms, peak 150 ms window / 150 ms max); presents dropped +0 (2); raw list waits +1 (2) (+1 (1) timeout)"
    );

    // Window 4: idle follow-up window stays quiet.
    assert_eq!(
        tracker.sample(s3, 0, Duration::ZERO, Duration::ZERO),
        None,
        "idle follow-up window must be silent"
    );

    // Window 5: shorter 12 ms deferral resets window peak to 12 ms while keeping 150 ms max.
    let s5 = TelemetrySnapshot {
        deferred_waits: 4,
        released_waits: 4,
        deferred_ops: 11,
        flushed_ops: 11,
        gpu_notifies: 3,
        cpu_releases: 1,
        present_drops: 2,
        raw_list_waits: 2,
        raw_list_wait_timeouts: 1,
    };
    let line5 = tracker
        .sample(s5, 0, Duration::ZERO, Duration::from_millis(12))
        .expect("new activity window must emit status line");
    assert_eq!(
        line5,
        "D3D12.X: deferred-queue (2 s): waits +1 (4) held / +1 (4) released, ops +1 (11) deferred / +1 (11) flushed, wakes +1 (3) gpu / +0 (1) cpu; held now 0 (oldest 0 ms, peak 12 ms window / 150 ms max); presents dropped +0 (2); raw list waits +0 (2) (+0 (1) timeout)"
    );
}

#[test]
fn status_line_is_silent_when_switch_is_off() {
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _off = test_hooks::ThreadEnableGuard::disable();
    assert!(!enabled());
    assert_eq!(crate::hle::d3d12x::deferred_queue_status_line(), None);
    assert_eq!(stats_summary(), "off");
}

#[test]
fn status_line_reports_live_held_queue_duration_and_release_deltas() {
    const CHILD: &str = "UCL_TEST_DEFER_STATUS_LIVE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::deferred_queue::tests::status_line_reports_live_held_queue_duration_and_release_deltas",
            CHILD,
            "deferred_queue live status line test",
        );
    }
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let f_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_done");
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 5), (f_done.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };

        // Drain prior test baseline so this window starts quiet.
        let _ = status_line();
        assert_eq!(status_line(), None);

        // Hold q1 for ~25 ms so oldest hold is non-zero in ms.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait");
        crate::hle::d3d12x::real::native_queue_signal(&q1, &f_done, 1).expect("q1 signal");
        std::thread::sleep(Duration::from_millis(25));

        let held_line = crate::hle::d3d12x::deferred_queue_status_line()
            .expect("held queue must emit 2 s status line");
        assert!(held_line.contains("waits +1 ("), "got: {held_line}");
        assert!(held_line.contains("held / +0 ("), "got: {held_line}");
        assert!(held_line.contains("ops +2 ("), "got: {held_line}");
        assert!(held_line.contains("held now 1 ("), "got: {held_line}");
        assert!(!held_line.contains("oldest 0 ms,"), "expected >= 1 ms oldest hold, got: {held_line}");

        // Release q1 and verify release delta + quiet follow-up window.
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal");
        assert!(wait_queue_unheld(q1.as_raw() as usize, Duration::from_secs(5)));
        assert!(wait_fence_until(&f_done, 1, Duration::from_secs(5)));

        let done_line = crate::hle::d3d12x::deferred_queue_status_line()
            .expect("flushed queue must emit release status line");
        assert!(done_line.contains("held / +1 ("), "expected +1 released wait, got: {done_line}");
        assert!(done_line.contains("deferred / +2 ("), "expected +2 flushed ops, got: {done_line}");
        assert!(done_line.contains("held now 0 (oldest 0 ms,"), "got: {done_line}");
        assert_eq!(
            crate::hle::d3d12x::deferred_queue_status_line(),
            None,
            "idle follow-up window must be quiet"
        );
    }
}

#[test]
fn try_begin_present_false_increments_drop_counter_and_reports_on_status_line() {
    const CHILD: &str = "UCL_TEST_DEFER_PRESENT_DROPS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::deferred_queue::tests::try_begin_present_false_increments_drop_counter_and_reports_on_status_line",
            CHILD,
            "deferred_queue present drops status line test",
        );
    }
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 5)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };
        let q1_raw = q1.as_raw() as usize;

        // Establish clean baseline window.
        let _ = status_line();
        assert_eq!(status_line(), None);

        let drops_0 = PRESENT_DROPS.load(Ordering::Relaxed);
        assert!(try_begin_present(q1_raw), "unheld queue allows Present");
        assert_eq!(PRESENT_DROPS.load(Ordering::Relaxed), drops_0);

        // Hold q1 on unsatisfied wait and mark 1 queued Present in its backlog.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait");
        test_hooks::set_queued_presents(q1_raw, 1);

        assert!(!try_begin_present(q1_raw), "first overlapping Present must be dropped");
        assert!(!try_begin_present(q1_raw), "second overlapping Present must be dropped");
        assert_eq!(PRESENT_DROPS.load(Ordering::Relaxed), drops_0 + 2);

        let line = status_line().expect("present drops must emit 2 s status line");
        assert!(
            line.contains(&format!("presents dropped +2 ({})", drops_0 + 2)),
            "status line must report delta and total present drops, got: {line}"
        );
        assert!(line.contains("held now 1 ("), "got: {line}");
        assert!(
            stats_summary().contains(&format!("present_drops={}", drops_0 + 2)),
            "stats_summary must expose cumulative present_drops"
        );

        // Restore queued_presents before releasing f_prod so backlog stays consistent.
        test_hooks::set_queued_presents(q1_raw, 0);
        assert!(try_begin_present(q1_raw), "clearing queued Present allows Present again");
        assert_eq!(PRESENT_DROPS.load(Ordering::Relaxed), drops_0 + 2);

        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal");
        assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
        let release_line = status_line().expect("queue release must emit status line");
        assert!(release_line.contains("held now 0 ("), "got: {release_line}");
        assert_eq!(status_line(), None, "quiet follow-up window must stay silent");
    }
}

#[test]
fn raw_wait_list_executed_tracks_waits_timeouts_and_reports_on_status_line() {
    const CHILD: &str = "UCL_TEST_DEFER_RAW_LIST_WAITS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::deferred_queue::tests::raw_wait_list_executed_tracks_waits_timeouts_and_reports_on_status_line",
            CHILD,
            "deferred_queue raw list waits status line test",
        );
    }
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _on = test_hooks::ThreadEnableGuard::enable();

    // Establish clean status-line window baseline.
    let _ = status_line();
    assert_eq!(status_line(), None, "quiet window after baseline drain must stay silent");

    let synthetic_list = 0x0000_7E57_D001usize;

    // 1. Not deferred -> WaitOutcome::NotDeferred, zero counter increments, status stays quiet.
    let waits_0 = RAW_LIST_WAITS.load(Ordering::Relaxed);
    let timeouts_0 = RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed);
    assert_eq!(
        wait_list_executed(synthetic_list, Duration::from_millis(20)),
        WaitOutcome::NotDeferred
    );
    assert_eq!(RAW_LIST_WAITS.load(Ordering::Relaxed), waits_0);
    assert_eq!(RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed), timeouts_0);
    assert_eq!(status_line(), None);

    // 2. Deferred + timeout -> WaitOutcome::Timeout, increments both waits and timeouts by 1.
    let guard = test_hooks::DeferredListGuard::insert(synthetic_list);
    assert_eq!(
        wait_list_executed(synthetic_list, Duration::from_millis(15)),
        WaitOutcome::Timeout
    );
    assert_eq!(RAW_LIST_WAITS.load(Ordering::Relaxed), waits_0 + 1);
    assert_eq!(RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed), timeouts_0 + 1);
    let line1 = status_line().expect("timeout must emit 2 s status line");
    assert!(
        line1.contains(&format!(
            "raw list waits +1 ({}) (+1 ({}) timeout)",
            waits_0 + 1,
            timeouts_0 + 1
        )),
        "unexpected timeout status line: {line1}"
    );
    assert!(stats_summary().contains(&format!("raw_list_waits={}", waits_0 + 1)));
    assert!(stats_summary().contains(&format!("raw_list_timeouts={}", timeouts_0 + 1)));

    // 3. Deferred + unblocked before timeout -> WaitOutcome::Waited, increments waits only.
    let barrier = Arc::new(Barrier::new(2));
    let b2 = Arc::clone(&barrier);
    let waiter = std::thread::spawn(move || {
        let _on = test_hooks::ThreadEnableGuard::enable();
        b2.wait();
        wait_list_executed(synthetic_list, Duration::from_secs(5))
    });
    barrier.wait();
    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while RAW_LIST_WAITS.load(Ordering::Relaxed) < waits_0 + 2 && Instant::now() < wait_deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        RAW_LIST_WAITS.load(Ordering::Relaxed),
        waits_0 + 2,
        "waiter thread must enter wait_list_executed before release"
    );
    guard.release();
    assert_eq!(waiter.join().expect("waiter"), WaitOutcome::Waited);
    assert_eq!(RAW_LIST_WAITS.load(Ordering::Relaxed), waits_0 + 2);
    assert_eq!(RAW_LIST_WAIT_TIMEOUTS.load(Ordering::Relaxed), timeouts_0 + 1);
    let line2 = status_line().expect("raw list wait must emit 2 s status line");
    assert!(
        line2.contains(&format!(
            "raw list waits +1 ({}) (+0 ({}) timeout)",
            waits_0 + 2,
            timeouts_0 + 1
        )),
        "unexpected waited status line: {line2}"
    );
    assert_eq!(status_line(), None, "quiet follow-up window stays silent");
}

#[test]
fn off_path_cl_release_skips_title_list_tracking_while_wrapper_release_cleans_up() {
    #[repr(C)]
    struct FakePrimary {
        vtable: usize,
        refs: u32,
    }
    unsafe extern "system" fn fake_add_ref(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut FakePrimary);
        f.refs += 1;
        f.refs
    }
    unsafe extern "system" fn fake_release(this: *mut c_void) -> u32 {
        let f = &mut *(this as *mut FakePrimary);
        f.refs -= 1;
        f.refs
    }

    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pc_vt = [0usize, fake_add_ref as usize, fake_release as usize];
    let ext_vt = [
        pc_vt.as_ptr() as usize,
        0usize,
        fake_add_ref as usize,
        crate::hle::d3d12x::real::cl_release_ptr_for_test(),
    ];
    let ext_vtable_ptr = ext_vt.as_ptr() as usize + std::mem::size_of::<usize>();

    // 1. Switch OFF: wrap skips LIVE_WRAPPERS / PRIMARY_TO_WRAPPER, cl_release skips
    //    peek_primary_wrapper completely, and title_list::release runs original teardown.
    {
        let _off = test_hooks::ThreadEnableGuard::disable();
        assert!(!enabled());
        assert!(!wrapper_teardown_on_cl_release());

        let mut primary = FakePrimary { vtable: ext_vtable_ptr, refs: 1 };
        let primary_raw = &mut primary as *mut FakePrimary as *mut c_void;
        unsafe {
            let peeks_before = crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread();
            let wrapper = crate::hle::d3d12x::title_list::wrap(primary_raw);
            assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_raw), Some(wrapper));
            assert!(
                !crate::hle::d3d12x::title_list::is_live_wrapper_for_test(wrapper as usize),
                "off-path wrap must not lock/insert LIVE_WRAPPERS"
            );
            assert!(
                !crate::hle::d3d12x::title_list::has_primary_mapping_for_test(primary_raw as usize),
                "off-path wrap must not lock/insert PRIMARY_TO_WRAPPER"
            );

            let vt = *(wrapper as *const *const usize);
            let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
            assert_eq!(rel_fn(wrapper), 0);
            assert_eq!(primary.refs, 0);
            assert_eq!(
                crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread(),
                peeks_before,
                "off-path real::cl_release must not call peek_primary_wrapper"
            );
            assert_eq!(
                crate::hle::d3d12x::title_list::wrapper_of(primary_raw),
                None,
                "off-path title_list::release must clear WRAPPER_OF and free wrapper"
            );
        }
    }

    // 2. Switch ON: wrap populates LIVE_WRAPPERS / PRIMARY_TO_WRAPPER and cl_release performs
    //    idempotent teardown via peek_primary_wrapper + teardown_wrapper_if_live.
    {
        let _on = test_hooks::ThreadEnableGuard::enable();
        assert!(enabled());
        assert!(wrapper_teardown_on_cl_release());

        let mut primary = FakePrimary { vtable: ext_vtable_ptr, refs: 1 };
        let primary_raw = &mut primary as *mut FakePrimary as *mut c_void;
        unsafe {
            let peeks_before = crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread();
            let wrapper = crate::hle::d3d12x::title_list::wrap(primary_raw);
            assert!(crate::hle::d3d12x::title_list::is_live_wrapper_for_test(wrapper as usize));
            assert!(crate::hle::d3d12x::title_list::has_primary_mapping_for_test(primary_raw as usize));

            let vt = *(wrapper as *const *const usize);
            let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
            assert_eq!(rel_fn(wrapper), 0);
            assert_eq!(primary.refs, 0);
            assert_eq!(
                crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread(),
                peeks_before + 1,
                "enabled-path real::cl_release must peek primary wrapper once"
            );
            assert!(!crate::hle::d3d12x::title_list::is_live_wrapper_for_test(wrapper as usize));
            assert!(!crate::hle::d3d12x::title_list::has_primary_mapping_for_test(primary_raw as usize));
            assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_raw), None);
        }
    }

    // 3. When a real D3D12 device is available, also verify an adopted PC command list on off-path.
    if let Some(dev) = test_device() {
        let _off = test_hooks::ThreadEnableGuard::disable();
        unsafe {
            let alloc: ID3D12CommandAllocator = dev
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("alloc");
            let primary_raw = crate::hle::d3d12x::real::create_raw_pc_command_list(
                dev.as_raw(),
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                alloc.as_raw() as usize,
                0,
            )
            .expect("create_raw_pc_command_list");
            let peeks_before = crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread();
            let wrapper = crate::hle::d3d12x::title_list::wrap(primary_raw);
            assert!(!crate::hle::d3d12x::title_list::is_live_wrapper_for_test(wrapper as usize));
            assert!(!crate::hle::d3d12x::title_list::has_primary_mapping_for_test(primary_raw as usize));
            let vt = *(wrapper as *const *const usize);
            let rel_fn: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(*vt.add(2));
            assert_eq!(rel_fn(wrapper), 0);
            assert_eq!(
                crate::hle::d3d12x::title_list::peek_primary_calls_on_this_thread(),
                peeks_before,
                "off-path real adopted primary release must skip peek_primary_wrapper"
            );
            assert_eq!(crate::hle::d3d12x::title_list::wrapper_of(primary_raw), None);
        }
    }
}

#[test]
fn default_policy_enables_on_non_ps5_disables_on_ps5_and_honors_env_overrides() {
    // Pure boolean adapter-is-PS5 decision matrix.
    assert_eq!(
        decide_enabled(None, false),
        EnableDecision { enabled: true, reason: EnableReason::DefaultNonPs5 }
    );
    assert_eq!(
        decide_enabled(Some(""), false),
        EnableDecision { enabled: true, reason: EnableReason::DefaultNonPs5 }
    );
    assert_eq!(
        decide_enabled(Some("   "), false),
        EnableDecision { enabled: true, reason: EnableReason::DefaultNonPs5 }
    );
    assert_eq!(
        decide_enabled(None, true),
        EnableDecision { enabled: false, reason: EnableReason::DefaultPs5 }
    );
    assert_eq!(
        decide_enabled(Some(""), true),
        EnableDecision { enabled: false, reason: EnableReason::DefaultPs5 }
    );
    assert_eq!(
        decide_enabled(Some("   "), true),
        EnableDecision { enabled: false, reason: EnableReason::DefaultPs5 }
    );

    // Explicit env overrides win on both PS5 and non-PS5 adapters.
    for ps5 in [false, true] {
        for off in ["0", " 0 ", "false", "False", "off", "OFF"] {
            assert_eq!(
                decide_enabled(Some(off), ps5),
                EnableDecision { enabled: false, reason: EnableReason::EnvOverride },
                "env={off:?}, ps5={ps5}"
            );
        }
        for on in ["1", " 1 ", "true", "True", "on", "ON"] {
            assert_eq!(
                decide_enabled(Some(on), ps5),
                EnableDecision { enabled: true, reason: EnableReason::EnvOverride },
                "env={on:?}, ps5={ps5}"
            );
        }
    }

    // Adapter-name resolution reuses `vram::adapter_is_ps5` under Wine.
    const PC_NV: &str = "NVIDIA GeForce RTX 3060 (12129 MiB VRAM)";
    const PC_AMD: &str = "AMD Radeon RX 6800 (16368 MiB VRAM)";
    const WARP: &str = "Microsoft Basic Render Driver (WARP)";
    const PS5_FULL: &str = "PS5 (8160 MiB VRAM), feature level 11_0";

    for (under_wine, adapter) in [
        (false, PC_NV),
        (false, PC_AMD),
        (false, WARP),
        (false, ""),
        (false, PS5_FULL),
        (true, PC_AMD),
        (true, "PS50 (0 MiB VRAM)"),
    ] {
        assert_eq!(
            decide_for_adapter(None, under_wine, adapter),
            EnableDecision { enabled: true, reason: EnableReason::DefaultNonPs5 },
            "under_wine={under_wine}, adapter={adapter:?}"
        );
        assert_eq!(
            decide_for_adapter(Some("0"), under_wine, adapter),
            EnableDecision { enabled: false, reason: EnableReason::EnvOverride },
            "explicit 0 must disable on non-PS5 adapter {adapter:?}"
        );
        assert_eq!(
            decide_for_adapter(Some("1"), under_wine, adapter),
            EnableDecision { enabled: true, reason: EnableReason::EnvOverride },
            "explicit 1 must enable on non-PS5 adapter {adapter:?}"
        );
    }

    for adapter in [PS5_FULL, "PS5"] {
        assert_eq!(
            decide_for_adapter(None, true, adapter),
            EnableDecision { enabled: false, reason: EnableReason::DefaultPs5 },
            "PS5 under Wine must default off for {adapter:?}"
        );
        assert_eq!(
            decide_for_adapter(Some("1"), true, adapter),
            EnableDecision { enabled: true, reason: EnableReason::EnvOverride },
            "explicit 1 must override default off on PS5 {adapter:?}"
        );
        assert_eq!(
            decide_for_adapter(Some("0"), true, adapter),
            EnableDecision { enabled: false, reason: EnableReason::EnvOverride },
            "explicit 0 must override on PS5 {adapter:?}"
        );
    }

    // Startup log lines include chosen value, reason, and adapter name.
    let pc_default_log = format_startup_log(decide_for_adapter(None, false, PC_NV), PC_NV);
    assert!(pc_default_log.contains("UCL_DEFER_UNSATISFIED_WAITS=1"), "{pc_default_log}");
    assert!(pc_default_log.contains("default on for non-PS5 adapter"), "{pc_default_log}");
    assert!(pc_default_log.contains(PC_NV), "{pc_default_log}");

    let ps5_default_log = format_startup_log(decide_for_adapter(None, true, PS5_FULL), PS5_FULL);
    assert!(ps5_default_log.contains("UCL_DEFER_UNSATISFIED_WAITS=0"), "{ps5_default_log}");
    assert!(ps5_default_log.contains("default off on PS5 adapter"), "{ps5_default_log}");
    assert!(ps5_default_log.contains(PS5_FULL), "{ps5_default_log}");

    let override_on_log = format_startup_log(decide_for_adapter(Some("1"), true, PS5_FULL), PS5_FULL);
    assert!(override_on_log.contains("UCL_DEFER_UNSATISFIED_WAITS=1"), "{override_on_log}");
    assert!(override_on_log.contains("env override"), "{override_on_log}");

    let override_off_log = format_startup_log(decide_for_adapter(Some("0"), false, PC_NV), PC_NV);
    assert!(override_off_log.contains("UCL_DEFER_UNSATISFIED_WAITS=0"), "{override_off_log}");
    assert!(override_off_log.contains("env override"), "{override_off_log}");
}

#[test]
fn init_for_adapter_latches_once_without_premature_latch() {
    const CHILD: &str = "UCL_TEST_DEFER_INIT_ADAPTER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::deferred_queue::tests::init_for_adapter_latches_once_without_premature_latch",
            CHILD,
            "deferred_queue init_for_adapter latch test",
        );
    }
    std::env::remove_var("UCL_DEFER_UNSATISFIED_WAITS");

    // Querying `enabled()` before adapter initialization must not prematurely latch `ENABLED_STATE`.
    assert_eq!(ENABLED_STATE.load(Ordering::Acquire), STATE_UNINIT);
    assert!(!enabled());
    assert_eq!(ENABLED_STATE.load(Ordering::Acquire), STATE_UNINIT);

    // Non-PS5 adapter latches enabled on first call.
    init_for_adapter("NVIDIA GeForce RTX 3060 (12129 MiB VRAM)");
    assert_eq!(ENABLED_STATE.load(Ordering::Acquire), STATE_ON);
    assert!(enabled());

    // Subsequent calls do not overwrite the latched startup decision.
    std::env::set_var("UCL_DEFER_UNSATISFIED_WAITS", "0");
    init_for_adapter("PS5 (8160 MiB VRAM), feature level 11_0");
    assert_eq!(ENABLED_STATE.load(Ordering::Acquire), STATE_ON);
    assert!(enabled());
}

#[test]
fn long_hold_trigger_fires_once_at_5s_and_resets_for_subsequent_episode() {
    assert_eq!(LONG_HOLD_LOG_THRESHOLD, Duration::from_secs(5));
    let t0 = Instant::now();

    // Episode 1: silent strictly below 5 s, fires once at >= 5 s, stays quiet for later polls.
    let mut ep1 = LongHoldState::new(t0, 123.456);
    assert_eq!(ep1.check_trigger(t0, LONG_HOLD_LOG_THRESHOLD), None);
    assert_eq!(ep1.check_trigger(t0 + Duration::from_millis(4_999), LONG_HOLD_LOG_THRESHOLD), None);
    assert_eq!(
        ep1.check_trigger(t0 + Duration::from_secs(5), LONG_HOLD_LOG_THRESHOLD),
        Some(Duration::from_secs(5))
    );
    assert_eq!(ep1.check_trigger(t0 + Duration::from_millis(5_001), LONG_HOLD_LOG_THRESHOLD), None);
    assert_eq!(ep1.check_trigger(t0 + Duration::from_millis(48_016), LONG_HOLD_LOG_THRESHOLD), None);

    // Episode 2: fresh hold on the same queue resets trigger state and fires once at >= 5 s.
    let t1 = t0 + Duration::from_secs(60);
    let mut ep2 = LongHoldState::new(t1, 183.456);
    assert_eq!(ep2.check_trigger(t1 + Duration::from_millis(4_999), LONG_HOLD_LOG_THRESHOLD), None);
    assert_eq!(
        ep2.check_trigger(t1 + Duration::from_millis(5_250), LONG_HOLD_LOG_THRESHOLD),
        Some(Duration::from_millis(5_250))
    );
    assert_eq!(ep2.check_trigger(t1 + Duration::from_secs(10), LONG_HOLD_LOG_THRESHOLD), None);

    // Diagnostic log formatting carries queue id/address, start uptime, elapsed ms, ops, fence, and title_held.
    let active_snap = LongHoldSnapshot {
        q_raw: 0x1a2b_3c4d_0000,
        started_uptime_s: 123.456,
        elapsed_ms: 5_011,
        ops_len: 14,
        wait_fence: 0x1a2b_5550_0000,
        wait_value: 0x42,
        done: Some(0x41),
        gpu_sub: 0x41,
        title_held: Some(true),
        flushing: false,
    };
    let line = format_long_hold_log(&active_snap, Some(3));
    assert!(line.contains(">= 5000 ms"), "{line}");
    assert!(line.contains("q3 (0x1a2b3c4d0000)"), "{line}");
    assert!(line.contains("started at t=123.456s"), "{line}");
    assert!(line.contains("held 5011 ms (14 ops)"), "{line}");
    assert!(line.contains("waiting on fence 0x1a2b55500000 >= 0x42 (done 0x41, gpu_sub 0x41)"), "{line}");
    assert!(line.contains("title_held=true"), "{line}");

    let release_snap = LongHoldSnapshot {
        q_raw: 0x1a2b_3c4d_0000,
        started_uptime_s: 183.456,
        elapsed_ms: 5_250,
        ops_len: 3,
        wait_fence: 0x1a2b_5550_0000,
        wait_value: 0x43,
        done: None,
        gpu_sub: 0,
        title_held: None,
        flushing: true,
    };
    let release_line = format_long_hold_log(&release_snap, None);
    assert!(release_line.contains("queue 0x1a2b3c4d0000"), "{release_line}");
    assert!(release_line.contains("started at t=183.456s"), "{release_line}");
    assert!(release_line.contains("held 5250 ms (3 ops)"), "{release_line}");
    assert!(release_line.contains("last wait fence 0x1a2b55500000 >= 0x43"), "{release_line}");
    assert!(release_line.contains("; releasing"), "{release_line}");
}

#[test]
fn poll_watchdog_logs_long_hold_once_even_when_title_held_and_resets_next_episode() {
    const CHILD: &str = "UCL_TEST_DEFER_LONG_HOLD_WATCHDOG_CHILD";
    if std::env::var_os(CHILD).is_none() {
        return crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::deferred_queue::tests::poll_watchdog_logs_long_hold_once_even_when_title_held_and_resets_next_episode",
            CHILD,
            "deferred_queue long-hold watchdog test",
        );
    }
    let _serial = DEFER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(dev) = test_device() else {
        crate::gpu::recomp::runner::child_skip("no GPU");
    };
    let _on = test_hooks::ThreadEnableGuard::enable();
    unsafe {
        let q0 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let q1 = make_queue(&dev, D3D12_COMMAND_LIST_TYPE_DIRECT);
        let f_prod: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("f_prod");
        let _clean = QueueCleanup {
            fences: vec![(f_prod.clone(), 10)],
            queues: vec![q0.as_raw() as usize, q1.as_raw() as usize],
        };
        let q1_raw = q1.as_raw() as usize;

        // Episode 1: hold q1 behind unsatisfied wait >= 1.
        let logs_0 = LONG_HOLD_LOGS.load(Ordering::Relaxed);
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 1).expect("q1 wait 1");
        assert!(is_queue_held(q1_raw));
        let start1 = {
            let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            s.queues[&q1_raw].hold.started_at
        };

        // Below 5 s: does not log.
        poll_watchdog_at(
            start1 + Duration::from_millis(4_999),
            Duration::from_secs(60),
            true,
            Duration::from_secs(120),
            Duration::from_secs(300),
            0,
            |_| 1,
            || "edges".into(),
        );
        assert_eq!(LONG_HOLD_LOGS.load(Ordering::Relaxed), logs_0);

        // At 5 s with `held = true` (e.g. cold PSO build): logs once despite `title_held`.
        poll_watchdog_at(
            start1 + Duration::from_secs(5),
            Duration::from_secs(60),
            true,
            Duration::from_secs(120),
            Duration::from_secs(300),
            0,
            |_| 1,
            || "edges".into(),
        );
        assert_eq!(LONG_HOLD_LOGS.load(Ordering::Relaxed), logs_0 + 1);

        // Repeated polls in the same hold episode (up to 48 s): must not log again.
        poll_watchdog_at(
            start1 + Duration::from_secs(48),
            Duration::from_secs(60),
            true,
            Duration::from_secs(120),
            Duration::from_secs(300),
            0,
            |_| 1,
            || "edges".into(),
        );
        assert_eq!(LONG_HOLD_LOGS.load(Ordering::Relaxed), logs_0 + 1);

        // Release episode 1 and confirm q1 drains cleanly.
        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 1).expect("q0 signal 1");
        assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));

        // Episode 2: re-hold q1 on >= 2 -> trigger resets and fires once more at >= 5 s.
        crate::hle::d3d12x::real::native_queue_wait(&q1, &f_prod, 2).expect("q1 wait 2");
        assert!(is_queue_held(q1_raw));
        let start2 = {
            let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
            s.queues[&q1_raw].hold.started_at
        };
        poll_watchdog_at(
            start2 + Duration::from_millis(4_999),
            Duration::from_secs(60),
            true,
            Duration::from_secs(120),
            Duration::from_secs(300),
            0,
            |_| 1,
            || "edges".into(),
        );
        assert_eq!(LONG_HOLD_LOGS.load(Ordering::Relaxed), logs_0 + 1);

        poll_watchdog_at(
            start2 + Duration::from_millis(5_050),
            Duration::from_secs(60),
            true,
            Duration::from_secs(120),
            Duration::from_secs(300),
            0,
            |_| 1,
            || "edges".into(),
        );
        assert_eq!(LONG_HOLD_LOGS.load(Ordering::Relaxed), logs_0 + 2);

        crate::hle::d3d12x::real::native_queue_signal(&q0, &f_prod, 2).expect("q0 signal 2");
        assert!(wait_queue_unheld(q1_raw, Duration::from_secs(5)));
    }
}

#[test]
fn deferred_wait_watchdog_progress_aware_cap_and_ceiling() {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(5);
    let held_cap = Duration::from_secs(60);
    let held_ceiling = Duration::from_secs(300);

    // 1. Advancing completions every 30 s extends past 60 s held_cap without dumping or sticking.
    let mut armed_at = t0;
    let mut last_progress_at = t0;
    let mut last_completions = 10u64;
    let mut held_cap_dumped = false;
    let mut stuck_logged = false;
    for step in 1..=9u64 {
        let now = t0 + Duration::from_secs(step * 30);
        let s = deferred_wait_watchdog_step(
            &mut armed_at,
            t0,
            &mut last_progress_at,
            &mut last_completions,
            &mut held_cap_dumped,
            &mut stuck_logged,
            true,
            now,
            timeout,
            held_cap,
            held_ceiling,
            10 + step,
        );
        assert_eq!(s, DeferredWaitStep { dump_held_cap: false, stuck: false });
        assert_eq!(armed_at, now);
    }
    let s299 = deferred_wait_watchdog_step(
        &mut armed_at,
        t0,
        &mut last_progress_at,
        &mut last_completions,
        &mut held_cap_dumped,
        &mut stuck_logged,
        true,
        t0 + Duration::from_secs(299),
        timeout,
        held_cap,
        held_ceiling,
        19,
    );
    assert_eq!(s299, DeferredWaitStep { dump_held_cap: false, stuck: false });
    // Reaching held_ceiling (300 s) stops resetting armed_at, dumps once, and marks stuck after timeout.
    let s300 = deferred_wait_watchdog_step(
        &mut armed_at,
        t0,
        &mut last_progress_at,
        &mut last_completions,
        &mut held_cap_dumped,
        &mut stuck_logged,
        true,
        t0 + Duration::from_secs(300),
        timeout,
        held_cap,
        held_ceiling,
        20,
    );
    assert_eq!(s300, DeferredWaitStep { dump_held_cap: true, stuck: false });
    assert_eq!(armed_at, t0 + Duration::from_secs(299));
    let s304 = deferred_wait_watchdog_step(
        &mut armed_at,
        t0,
        &mut last_progress_at,
        &mut last_completions,
        &mut held_cap_dumped,
        &mut stuck_logged,
        true,
        t0 + Duration::from_secs(304),
        timeout,
        held_cap,
        held_ceiling,
        21,
    );
    assert_eq!(s304, DeferredWaitStep { dump_held_cap: false, stuck: true });

    // 2. Zero completions for held_cap (60 s) still dumps once and marks stuck after timeout.
    let mut armed_at = t0;
    let mut last_progress_at = t0;
    let mut last_completions = 5u64;
    let mut held_cap_dumped = false;
    let mut stuck_logged = false;
    assert_eq!(
        deferred_wait_watchdog_step(
            &mut armed_at,
            t0,
            &mut last_progress_at,
            &mut last_completions,
            &mut held_cap_dumped,
            &mut stuck_logged,
            true,
            t0 + Duration::from_secs(59),
            timeout,
            held_cap,
            held_ceiling,
            5,
        ),
        DeferredWaitStep { dump_held_cap: false, stuck: false }
    );
    assert_eq!(
        deferred_wait_watchdog_step(
            &mut armed_at,
            t0,
            &mut last_progress_at,
            &mut last_completions,
            &mut held_cap_dumped,
            &mut stuck_logged,
            true,
            t0 + Duration::from_secs(60),
            timeout,
            held_cap,
            held_ceiling,
            5,
        ),
        DeferredWaitStep { dump_held_cap: true, stuck: false }
    );
    assert_eq!(
        deferred_wait_watchdog_step(
            &mut armed_at,
            t0,
            &mut last_progress_at,
            &mut last_completions,
            &mut held_cap_dumped,
            &mut stuck_logged,
            true,
            t0 + Duration::from_secs(64),
            timeout,
            held_cap,
            held_ceiling,
            5,
        ),
        DeferredWaitStep { dump_held_cap: false, stuck: true }
    );
}

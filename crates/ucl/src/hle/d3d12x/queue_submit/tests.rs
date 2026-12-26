#![cfg(feature = "t-d3d12x-misc")]
use super::*;
use std::ffi::c_void;
use std::sync::mpsc;
use std::sync::atomic::AtomicU64;
use windows::core::Interface;

static NATIVE_SIGNAL: AtomicU64 = AtomicU64::new(0);
static WRAPPER_SIGNAL: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn fake_native_signal(_: *mut c_void, _: *mut c_void, value: u64) -> i32 {
    NATIVE_SIGNAL.store(value, Ordering::Relaxed);
    0
}

unsafe extern "system" fn fake_shifted_wrapper(_: *mut c_void, _: *mut c_void, value: u64) -> i32 {
    WRAPPER_SIGNAL.store(value, Ordering::Relaxed);
    0
}

#[test]
fn same_queue_is_reentrant_but_excludes_another_thread() {
    let queue = 0x5151_0001;
    let (entered_tx, entered_rx) = mpsc::channel();
    let (leave_tx, leave_rx) = mpsc::channel();
    let first = std::thread::spawn(move || {
        with(queue, || {
            with(queue, || entered_tx.send(()).unwrap());
            leave_rx.recv().unwrap();
        });
    });
    entered_rx.recv().unwrap();
    let (ready_tx, ready_rx) = mpsc::channel();
    let (second_tx, second_rx) = mpsc::channel();
    let second = std::thread::spawn(move || {
        ready_tx.send(()).unwrap();
        with(queue, || second_tx.send(()).unwrap())
    });
    ready_rx.recv().unwrap();
    let start = std::time::Instant::now();
    while old_waiter_count(queue) == 0 && start.elapsed() < Duration::from_secs(1) {
        std::thread::yield_now();
    }
    assert_eq!(old_waiter_count(queue), 1, "the second thread reached the held lease");
    assert!(second_rx.try_recv().is_err());
    leave_tx.send(()).unwrap();
    second_rx.recv_timeout(Duration::from_secs(1)).unwrap();
    first.join().unwrap();
    second.join().unwrap();
    release(queue, || 0);
}

#[test]
fn different_queues_do_not_share_a_turn() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (leave_tx, leave_rx) = mpsc::channel();
    let first = std::thread::spawn(move || with(0x5151_0002, || {
        entered_tx.send(()).unwrap();
        leave_rx.recv().unwrap();
    }));
    entered_rx.recv().unwrap();
    with(0x5151_0003, || {});
    leave_tx.send(()).unwrap();
    first.join().unwrap();
    release(0x5151_0002, || 0);
    release(0x5151_0003, || 0);
}

#[test]
fn an_old_final_release_does_not_remove_a_reused_address() {
    let queue = 0x5151_0004;
    created(queue);
    let old = lease(queue);
    let n = release(queue, || {
        created(queue);
        0
    });
    assert_eq!(n, 0);
    assert!(!Arc::ptr_eq(&old, &lease(queue)));
    release(queue, || 0);
}

#[test]
fn internal_signal_reenters_the_lease_and_uses_the_native_slot() {
    // This test constructs a zero-vtable fake `ID3D12Fence` to test vtable dispatch in
    // `native_queue_signal`; disable wait deferral on this thread so `deferred_queue::submit_signal`
    // does not call COM methods on the fake fence.
    let _defer_off = super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
    NATIVE_SIGNAL.store(0, Ordering::Relaxed);
    WRAPPER_SIGNAL.store(0, Ordering::Relaxed);
    let mut original = vec![0usize; 16];
    original[14] = fake_native_signal as usize;
    let mut extended = vec![0usize; 17];
    extended[0] = original.as_ptr() as usize;
    extended[15] = fake_shifted_wrapper as usize; // ext[14], as a shifted title layout sees it
    let ext = unsafe { extended.as_mut_ptr().add(1) };
    struct Registered(usize);
    impl Drop for Registered {
        fn drop(&mut self) { super::super::real::register_test_queue_vtable(self.0, false); }
    }
    super::super::real::register_test_queue_vtable(ext as usize, true);
    let _registered = Registered(ext as usize);
    let mut queue_object = [ext as usize];
    let mut fence_object = [0usize];
    let queue_raw = queue_object.as_mut_ptr() as *mut c_void;
    let fence_raw = fence_object.as_mut_ptr() as *mut c_void;
    let queue = unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue_raw).unwrap() };
    let fence = unsafe { ID3D12Fence::from_raw_borrowed(&fence_raw).unwrap() };

    with(queue_raw as usize, || unsafe {
        super::super::real::native_queue_signal(queue, fence, 0x5151).unwrap();
    });
    assert_eq!(NATIVE_SIGNAL.load(Ordering::Relaxed), 0x5151);
    assert_eq!(WRAPPER_SIGNAL.load(Ordering::Relaxed), 0, "the adopted title wrapper must be bypassed");
    release(queue_raw as usize, || 0);
}

#[test]
fn try_with_returns_none_when_busy_and_reenters_on_owner() {
    let queue = 0x5151_0005;
    let (entered_tx, entered_rx) = mpsc::channel();
    let (leave_tx, leave_rx) = mpsc::channel();
    let first = std::thread::spawn(move || {
        with(queue, || {
            assert_eq!(try_with(queue, || 42), Some(42), "owner thread must reenter via try_with");
            entered_tx.send(()).unwrap();
            leave_rx.recv().unwrap();
        });
    });
    entered_rx.recv().unwrap();
    assert_eq!(try_with(queue, || 1), None, "other thread must see None while lease is held");
    leave_tx.send(()).unwrap();
    first.join().unwrap();
    assert_eq!(try_with(queue, || 7), Some(7), "try_with succeeds once lease is released");
    release(queue, || 0);
}

#[test]
fn lease_depth_tracks_nesting_cross_thread_isolation_and_panic_unwind() {
    let q1 = 0x5151_0006;
    let q2 = 0x5151_0007;
    assert!(!holding_any());
    // `queue == 0` acquires no lease.
    with(0, || assert!(!holding_any()));
    assert_eq!(try_with(0, || holding_any()), Some(false));

    with(q1, || {
        assert!(holding_any());
        with(q1, || {
            assert!(holding_any());
            assert_eq!(try_with(q2, || holding_any()), Some(true));
            assert!(holding_any());
        });
        assert!(holding_any(), "still inside outer lease");
    });
    assert!(!holding_any());

    // A busy lease held by another thread must not affect this thread's depth.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (leave_tx, leave_rx) = mpsc::channel();
    let holder = std::thread::spawn(move || {
        with(q1, || {
            assert!(holding_any());
            entered_tx.send(()).unwrap();
            leave_rx.recv().unwrap();
        });
        assert!(!holding_any());
    });
    entered_rx.recv().unwrap();
    assert!(!holding_any());
    assert_eq!(try_with(q1, || 1), None);
    assert!(!holding_any());
    leave_tx.send(()).unwrap();
    holder.join().unwrap();

    // Panic unwind releases the guard and restores depth to 0.
    let panicked = std::panic::catch_unwind(|| {
        with(q1, || {
            assert!(holding_any());
            panic!("unwind lease guard");
        });
    });
    assert!(panicked.is_err());
    assert!(!holding_any());
    release(q1, || 0);
    release(q2, || 0);
}

fn old_waiter_count(queue: usize) -> usize {
    lease(queue).state.lock().unwrap_or_else(|e| e.into_inner()).waiters
}

/// (a gate of its own: the process's stays shut for good)
#[test]
fn the_end_waits_for_the_gpu_and_shuts_the_gate_for_others() {
    use windows::Win32::Graphics::Direct3D12::*;
    static MINE: Gate = Gate(Mutex::new(None), AtomicBool::new(false));
    let Ok(dev) = crate::gpu::recomp::runner::device() else {
        return crate::gpu::recomp::runner::skip_test("no D3D12 device");
    };
    let queue = || -> ID3D12CommandQueue { unsafe { dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap() } };
    let (free, stuck) = (queue(), queue());
    // a queue at work for ever
    let never: ID3D12Fence = unsafe { dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    unsafe { stuck.Wait(&never, 1).unwrap() };
    assert!(!MINE.shut_for_me());
    let t = Instant::now();
    assert_eq!(finish(&MINE, vec![free, stuck.clone()], Duration::from_millis(300)), (2, 1));
    assert!(t.elapsed() < Duration::from_secs(3), "it gives up in time");
    assert!(MINE.shut_for_me() && !GATE.shut_for_me());
    unsafe { never.Signal(1).unwrap() };
}

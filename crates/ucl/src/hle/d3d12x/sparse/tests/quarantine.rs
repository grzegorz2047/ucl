use super::*;

/// A thread holding a title queue's submit lease that then acquires `STATE` must not deadlock
/// with another thread flushing parked tiles under `STATE`; Q2 is gated on the GPU before the
/// flush, so after the lease is released and the sparse fence completes, the tile must stay
/// quarantined until Q2's gate opens.
#[test]
fn flush_parked_does_not_block_on_busy_title_queue_lease_and_completes_later() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let q2: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
        let q2_raw = q2.as_raw() as usize;
        struct ReleaseLease(usize);
        impl Drop for ReleaseLease {
            fn drop(&mut self) {
                super::super::super::queue_submit::release(self.0, || 0);
            }
        }
        let _lease_cleanup = ReleaseLease(q2_raw);

        // Gate Q2 on the GPU BEFORE the flush so the batch cannot finish without Q2's mark.
        let q2_gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("q2_gate");
        let _unblock_q2 = SignalOnDrop(q2_gate.clone(), 1);
        q2.Wait(&q2_gate, 1).expect("gate q2");

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let state_lock = Arc::new(Mutex::new(s));
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let lock_worker = Arc::clone(&state_lock);
        let worker = std::thread::spawn(move || {
            super::super::super::queue_submit::with(q2_raw, || {
                held_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                // Try to acquire STATE while still holding q2's lease (bounded so pre-fix
                // deadlock reports cleanly without hanging the test runner).
                let t0 = std::time::Instant::now();
                while t0.elapsed() < std::time::Duration::from_millis(1500) {
                    if let Ok(_g) = lock_worker.try_lock() {
                        return true;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                false
            })
        });

        held_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("worker did not acquire q2 lease");
        {
            let q2_snap = q2.clone();
            let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
                active: vec![q2_snap.clone()],
                retiring: Vec::new(),
            });
            let mut g = state_lock.lock().unwrap();
            go_tx.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(15));
            assert!(g.flush_parked_with(None));
            assert!(g.parked.is_empty(), "parked tiles must unmap immediately");
            assert_eq!(g.quarantined.len(), 1);
        }
        let worker_got_state = worker.join().unwrap();
        assert!(
            worker_got_state,
            "thread holding Q2's lease could not acquire STATE while flush_parked_with ran"
        );

        // Lease is now free and sparse fence is reached, but Q2 is still gated: draining must
        // signal Q2 and keep `tile` quarantined until Q2's gate opens.
        let q2_snap = q2.clone();
        let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
            active: vec![q2_snap.clone()],
            retiring: Vec::new(),
        });
        let mut g = state_lock.lock().unwrap();
        g.wait_for(g.value);
        assert!(
            !g.drain_quarantined(),
            "busy queue Q2 was dropped from todo instead of waiting on Q2's GPU gate"
        );
        assert_eq!(g.quarantined.len(), 1);
        assert!(!g.cooling.iter().any(|&(t, _)| t == tile), "tile cooled before gated Q2 finished");

        q2_gate.Signal(1).expect("open q2_gate");
        settle_quarantined(&mut g);
        assert!(g.quarantined.is_empty(), "batch should complete once Q2's gate opens");
        assert!(g.cooling.iter().any(|&(t, _)| t == tile), "unmapped tile must return to cooling");
        g.wait_for(g.value);
    }
}

/// When the queue completion snapshot says `Pending`, `flush_parked_with` returns immediately
/// after sending the unmap (leaving tiles quarantined, not free). Once the snapshot becomes
/// `Ready`, both the front batch and batches queued behind it complete and return their tiles.
/// A `Failed` snapshot remains fail-closed.
#[test]
fn flush_parked_handles_pending_snapshot_and_drains_queued_batches_when_ready() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(3);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let title_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title_q");

        s.commit_range(base, 3 * TILE);
        let t0_pool = s.mapped[&base].pool;
        let t1_pool = s.mapped[&(base + TILE)].pool;
        let t2_pool = s.mapped[&(base + 2 * TILE)].pool;
        s.wait_for(s.value);
        s.free.clear();

        // Mode 0 = Pending, 1 = Ready, 2 = Failed.
        let mode = std::rc::Rc::new(std::cell::Cell::new(0u8));
        let mode_cb = std::rc::Rc::clone(&mode);
        let q_cb = title_q.clone();
        let _snap = set_test_completion_snapshot(move || match mode_cb.get() {
            0 => super::super::super::present::QueueCompletionTry::Pending,
            1 => super::super::super::present::QueueCompletionTry::Ready {
                active: vec![q_cb.clone()],
                retiring: Vec::new(),
            },
            _ => super::super::super::present::QueueCompletionTry::Failed,
        });

        // Flush batch 1 while snapshot is Pending: must return at once, unmap sent, nothing free.
        s.decommit_range(base, TILE);
        let epoch0 = s.mapping_epoch;
        let started = std::time::Instant::now();
        assert!(s.flush_parked_with(None));
        let elapsed = started.elapsed();
        assert!(elapsed < std::time::Duration::from_millis(200), "flush_parked waited {elapsed:?} on Pending snapshot");
        assert!(s.mapping_epoch > epoch0, "unmap must be sent immediately");
        assert!(s.parked.is_empty());
        assert_eq!(s.quarantined.len(), 1);
        assert!(!s.drain_quarantined(), "nothing may become free while snapshot is Pending");

        // Flush batch 2 behind batch 1 while still Pending.
        s.decommit_range(base + TILE, TILE);
        assert!(s.flush_parked_with(None));
        assert_eq!(s.quarantined.len(), 2);
        assert!(!s.drain_quarantined());

        // Now snapshot turns Ready: both batch 1 and batch 2 behind it must return their tiles.
        mode.set(1);
        settle_quarantined(&mut s);
        assert!(s.quarantined.is_empty(), "pending batches stayed stuck after snapshot turned Ready");
        assert!(s.cooling.iter().any(|&(t, _)| t == t0_pool), "front batch tile must return");
        assert!(s.cooling.iter().any(|&(t, _)| t == t1_pool), "queued second batch tile must return");

        // A Failed snapshot stays fail-closed even after switching back to Ready.
        mode.set(2);
        s.decommit_range(base + 2 * TILE, TILE);
        assert!(s.flush_parked_with(None));
        assert_eq!(s.quarantined.len(), 1);
        mode.set(1);
        assert!(!s.drain_quarantined(), "Failed batch must stay fail-closed");
        assert!(!s.cooling.iter().any(|&(t, _)| t == t2_pool));
        s.wait_for(s.value);
    }
}

/// A queue from another D3D12 device (plus the sparse queue itself and duplicate active
/// queues) in the completion snapshot must be filtered out by the shared queue helper so
/// `advance` completes the batch cleanly.
#[test]
fn flush_parked_and_advance_ignore_other_device_and_sparse_and_duplicate_queues() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut other_dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut other_dev).expect("second device");
        let other_dev = other_dev.expect("second device");
        if other_dev.as_raw() == s.dev.as_raw() {
            return crate::gpu::recomp::runner::skip_test("no distinct second D3D12 device");
        }
        let other_q: ID3D12CommandQueue = other_dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("other_q");
        let own_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("own_q");

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        // Start Pending so `advance` (not just `flush_parked_with`) runs the filter helper.
        let ready = std::rc::Rc::new(std::cell::Cell::new(false));
        let ready_cb = std::rc::Rc::clone(&ready);
        let sparse_q = s.queue.clone();
        let _snap = set_test_completion_snapshot(move || {
            if !ready_cb.get() {
                super::super::super::present::QueueCompletionTry::Pending
            } else {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![other_q.clone(), sparse_q.clone(), own_q.clone(), own_q.clone()],
                    retiring: Vec::new(),
                }
            }
        });

        assert!(s.flush_parked_with(None));
        assert_eq!(s.quarantined.len(), 1);
        ready.set(true);
        settle_quarantined(&mut s);
        assert!(s.quarantined.is_empty(), "batch with other-device queue stayed open");
        assert!(s.cooling.iter().any(|&(t, _)| t == tile));
        s.wait_for(s.value);
    }
}

/// When a queue's lease is busy while a quarantine batch holds a reference to it and the title
/// drops its own reference, releasing the lease lets the batch finish signaling and hand the
/// queue reference to `ucl-queue-retirement` so queue retirement runs on the worker thread
/// instead of under `STATE`.
#[test]
fn released_queue_in_open_batch_retires_on_worker_not_under_state() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        let title_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title_q");
        super::super::super::real::adopt(title_q.as_raw(), super::super::super::real::Kind::CommandQueue);
        let q_raw = title_q.as_raw() as usize;
        let snap_q = title_q.clone();

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel();
        let title_send = SendQueue(title_q);
        let holder = std::thread::Builder::new()
            .name("test-queue-holder".to_string())
            .spawn(move || {
                let title_send = title_send;
                super::super::super::queue_submit::with(q_raw, || {
                    held_tx.send(()).unwrap();
                    let _ = unblock_rx.recv();
                    drop(title_send);
                });
            })
            .expect("spawn holder");

        held_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("holder did not acquire lease");
        let mut one_snap = Some(snap_q);
        {
            let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
                active: one_snap.take().into_iter().collect(),
                retiring: Vec::new(),
            });
            assert!(s.flush_parked_with(None));
        }
        // Track the queue right before the title drops its last ref so background threads
        // (`ucl-late-release`) cannot block on `holder`'s lease, and watch every Release
        // and retirement from here on.
        let _watch = super::super::super::present::watch_test_queue(q_raw);
        super::super::super::present::track_queue(q_raw);
        unblock_tx.send(()).unwrap();
        holder.join().unwrap();

        let this_thread = std::thread::current().name().unwrap_or("").to_string();
        settle_quarantined(&mut s);
        assert!(s.quarantined.is_empty(), "batch should complete once lease is freed");
        assert!(s.cooling.iter().any(|&(t, _)| t == tile));
        assert!(
            !super::super::super::present::test_queue_release_threads(q_raw).iter().any(|t| t == &this_thread),
            "queue Release ran synchronously on '{this_thread}' (under STATE) instead of ucl-queue-retirement"
        );

        let t0 = std::time::Instant::now();
        let retire_thread = loop {
            if let Some(name) = super::super::super::present::test_retire_thread(q_raw) {
                if name == this_thread || super::super::super::present::test_was_dropped_by_drop_later(q_raw) {
                    break name;
                }
            }
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "queue retirement did not run");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert!(
            super::super::super::present::test_was_dropped_by_drop_later(q_raw),
            "batch queue reference was not dropped by ucl-queue-retirement via drop_later"
        );
        assert_ne!(
            retire_thread,
            this_thread,
            "queue retirement ran on '{retire_thread}' (under STATE) instead of off-STATE"
        );
        s.wait_for(s.value);
    }
}

/// With `FAIL_HEAPS = 1` and the queue registry reporting `Pending`, `take_tile` must run its
/// recovery path and return promptly without blocking on the registry.
#[test]
fn take_tile_with_fail_heaps_and_pending_snapshot_returns_without_waiting() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        struct ResetFailHeaps;
        impl Drop for ResetFailHeaps {
            fn drop(&mut self) {
                FAIL_HEAPS.with(|c| c.set(0));
            }
        }
        let _reset = ResetFailHeaps;

        s.commit_range(base, TILE);
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();
        assert!(!s.parked.is_empty());

        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Pending);
        FAIL_HEAPS.with(|c| c.set(1));
        let t0 = std::time::Instant::now();
        let got = s.take_tile();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(200),
            "take_tile waited {elapsed:?} for Pending queue registry"
        );
        assert!(got.is_some(), "retry CreateHeap after FAIL_HEAPS=1 should succeed");
        assert!(s.parked.is_empty(), "take_tile recovery should flush parked unmaps immediately");
        assert_eq!(s.quarantined.len(), 1);
        s.wait_for(s.value);
    }
}

/// Advancing all open batches at the start of a single drain (sharing one snapshot and at most
/// one signal per queue across batches) empties all three queued batches in the very next
/// single drain once Q2's fence is reached — both after a busy Q2 lease and after a `Pending`
/// snapshot turns `Ready`.
#[test]
fn flush_parked_advances_all_open_batches_in_one_drain_for_busy_lease_and_pending() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(6);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let q2: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
        let q2_raw = q2.as_raw() as usize;
        struct ReleaseLease(usize);
        impl Drop for ReleaseLease {
            fn drop(&mut self) {
                super::super::super::queue_submit::release(self.0, || 0);
            }
        }
        let _lease_cleanup = ReleaseLease(q2_raw);

        // Part 1: three batches pushed while another thread holds Q2's lease (and Q2 is gated).
        let gate1: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate1");
        let _unblock1 = SignalOnDrop(gate1.clone(), 1);
        q2.Wait(&gate1, 1).expect("gate q2 part 1");

        s.commit_range(base, 3 * TILE);
        let tiles1 = [s.mapped[&base].pool, s.mapped[&(base + TILE)].pool, s.mapped[&(base + 2 * TILE)].pool];
        s.wait_for(s.value);
        s.free.clear();

        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            super::super::super::queue_submit::with(q2_raw, || {
                held_tx.send(()).unwrap();
                let _ = release_rx.recv();
            });
        });
        held_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("holder did not acquire q2 lease");

        {
            let q2_snap = q2.clone();
            let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
                active: vec![q2_snap.clone()],
                retiring: Vec::new(),
            });
            for i in 0..3 {
                s.decommit_range(base + i * TILE, TILE);
                assert!(s.flush_parked_with(None));
            }
            assert_eq!(s.quarantined.len(), 3);
            release_tx.send(()).unwrap();
            holder.join().unwrap();

            // One drain must advance and signal Q2 ONCE for all three open batches.
            s.wait_for(s.value);
            assert!(!s.drain_quarantined(), "Q2 is still gated");
            assert!(
                s.quarantined.iter().all(|b| b.behind.ready_to_check()),
                "all three batches must receive Q2's mark in a single drain"
            );
            let q2_fence_val = s.queue_fences[&q2_raw].1;
            assert_eq!(q2_fence_val, 1, "Q2 should be signaled at most once per drain across all open batches");

            // Open Q2's gate, wait for Q2's fence, then ONE single drain must empty quarantined.
            gate1.Signal(1).expect("open gate1");
            let (q2_fence, target_val) = s.queue_fences[&q2_raw].clone();
            let t0 = std::time::Instant::now();
            while super::super::super::real::fence_completed(&q2_fence) < target_val {
                assert!(t0.elapsed() < std::time::Duration::from_secs(5));
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert!(s.drain_quarantined());
            assert!(
                s.quarantined.is_empty(),
                "single drain after Q2 fence completion must empty all 3 batches (left: {})",
                s.quarantined.len()
            );
            for t in tiles1 {
                assert!(s.cooling.iter().any(|&(c, _)| c == t));
            }
        }

        // Part 2: three batches pushed while snapshot says Pending, then Ready.
        let gate2: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate2");
        let _unblock2 = SignalOnDrop(gate2.clone(), 1);
        q2.Wait(&gate2, 1).expect("gate q2 part 2");

        s.commit_range(base + 3 * TILE, 3 * TILE);
        let tiles2 = [
            s.mapped[&(base + 3 * TILE)].pool,
            s.mapped[&(base + 4 * TILE)].pool,
            s.mapped[&(base + 5 * TILE)].pool,
        ];
        s.wait_for(s.value);
        s.free.clear();

        let pending = std::rc::Rc::new(std::cell::Cell::new(true));
        let pending_cb = std::rc::Rc::clone(&pending);
        let q2_snap = q2.clone();
        let snap_calls = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let calls_cb = std::rc::Rc::clone(&snap_calls);
        let _snap = set_test_completion_snapshot(move || {
            calls_cb.set(calls_cb.get() + 1);
            if pending_cb.get() {
                super::super::super::present::QueueCompletionTry::Pending
            } else {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: vec![q2_snap.clone()],
                    retiring: Vec::new(),
                }
            }
        });
        for i in 3..6 {
            s.decommit_range(base + i * TILE, TILE);
            assert!(s.flush_parked_with(None));
        }
        assert_eq!(s.quarantined.len(), 3);

        pending.set(false);
        let calls_before = snap_calls.get();
        s.wait_for(s.value);
        assert!(!s.drain_quarantined(), "Q2 is still gated");
        assert_eq!(snap_calls.get() - calls_before, 1, "drain must take one snapshot for all unasked batches");
        assert!(s.quarantined.iter().all(|b| b.behind.ready_to_check()));
        assert_eq!(s.queue_fences[&q2_raw].1, 2, "Q2 should be signaled once in Part 2's drain");

        gate2.Signal(1).expect("open gate2");
        let (q2_fence, target_val) = s.queue_fences[&q2_raw].clone();
        let t0 = std::time::Instant::now();
        while super::super::super::real::fence_completed(&q2_fence) < target_val {
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(s.drain_quarantined());
        assert!(s.quarantined.is_empty(), "single drain after Pending->Ready must empty all 3 batches");
        for t in tiles2 {
            assert!(s.cooling.iter().any(|&(c, _)| c == t));
        }
        s.wait_for(s.value);
    }
}

/// Installed queue-retirement fence marks returned in `Ready { retiring, .. }` must hold
/// quarantined tiles until those marks complete (`flush_parked_for` real path).
#[test]
fn flush_parked_holds_tiles_until_installed_retirement_marks_complete() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("retiring gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        assert!(s.flush_parked_for(&[], &[(gate.clone(), 1)], false));
        s.wait_for(s.value);
        assert!(
            !s.drain_quarantined(),
            "quarantined batch ignored installed retirement mark and drained early"
        );
        assert!(!s.free.contains(&tile) && !s.cooling.iter().any(|&(t, _)| t == tile));

        gate.Signal(1).expect("complete retirement mark");
        assert!(s.drain_quarantined(), "batch must drain once installed retirement mark completes");
        assert!(s.cooling.iter().any(|&(t, _)| t == tile));
        s.wait_for(s.value);
    }
}

/// A batch whose `behind.failed` is set must remain quarantined (fail-closed) even after all
/// its recorded marks (including its own sparse unmap fence) have completed.
#[test]
fn failed_quarantine_batch_stays_held_even_after_its_marks_complete() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Failed);
        assert!(s.flush_parked_with(None));
        assert_eq!(s.quarantined.len(), 1);
        assert!(s.quarantined[0].behind.failed);
        s.wait_for(s.value);
        assert!(
            !s.drain_quarantined(),
            "failed batch was freed once its sparse fence completed instead of staying fail-closed"
        );
        assert_eq!(s.quarantined.len(), 1);
        assert!(!s.cooling.iter().any(|&(t, _)| t == tile) && !s.free.contains(&tile));
        s.wait_for(s.value);
    }
}

/// When a title-queue native `Signal` fails during `drain_quarantined` (here via a cross-device
/// fence installed in `queue_fences`), the shared `SignalOnce::Failed` result must mark BOTH
/// open batches failed and keep their tiles quarantined even after the sparse fence completes.
#[test]
fn failed_signal_in_drain_marks_both_open_batches_failed_and_keeps_tiles_quarantined() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(4);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut other_dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut other_dev).expect("second device");
        let other_dev = other_dev.expect("second device");
        if other_dev.as_raw() == s.dev.as_raw() {
            return crate::gpu::recomp::runner::skip_test("no distinct second D3D12 device");
        }
        let own_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("own_q");
        let own_raw = own_q.as_raw() as usize;
        struct ReleaseQ(usize);
        impl Drop for ReleaseQ {
            fn drop(&mut self) {
                super::super::super::queue_submit::release(self.0, || 0);
            }
        }
        let _rel_q = ReleaseQ(own_raw);

        // Install a fence created on `other_dev` for `own_q` so native `Signal` fails.
        let bad_fence: ID3D12Fence = other_dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("bad fence");
        s.queue_fences.insert(own_raw, (bad_fence, 0));

        s.commit_range(base, 2 * TILE);
        let tile0 = s.mapped[&base].pool;
        let tile1 = s.mapped[&(base + TILE)].pool;
        s.wait_for(s.value);
        s.free.clear();

        // Hold `own_q`'s lease on another thread while pushing two batches so both become
        // `asked` with `own_q` queued in `todo`.
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = std::thread::spawn(move || {
            super::super::super::queue_submit::with(own_raw, || {
                held_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
        });
        held_rx.recv().unwrap();

        let own_q_snap = own_q.clone();
        let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
            active: vec![own_q_snap.clone()],
            retiring: Vec::new(),
        });

        s.decommit_range(base, TILE);
        assert!(s.flush_parked_with(None));
        s.decommit_range(base + TILE, TILE);
        assert!(s.flush_parked_with(None));
        assert_eq!(s.quarantined.len(), 2);
        assert!(s.quarantined[0].behind.asked && !s.quarantined[0].behind.failed);
        assert!(s.quarantined[1].behind.asked && !s.quarantined[1].behind.failed);
        assert_eq!(s.quarantined[0].behind.todo.len(), 1);
        assert_eq!(s.quarantined[1].behind.todo.len(), 1);

        // Release lease and drain once: the failed signal on `own_q` must fail BOTH batches.
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        s.wait_for(s.value);
        assert!(
            !s.drain_quarantined(),
            "batches whose queue Signal failed must not drain into cooling"
        );
        assert_eq!(s.quarantined.len(), 2);
        assert!(s.quarantined[0].behind.failed, "batch 0 was not marked failed on Signal error");
        assert!(s.quarantined[1].behind.failed, "batch 1 did not share Signal error failure");
        assert!(!s.cooling.iter().any(|&(t, _)| t == tile0 || t == tile1));
        assert!(!s.free.contains(&tile0) && !s.free.contains(&tile1));
        s.queue_fences.remove(&own_raw);
        s.wait_for(s.value);
    }
}

/// Passing an `extra` queue to `flush_parked_with(Some(q))` must wait for `q` even when `q`
/// is absent from the completion snapshot.
#[test]
fn flush_parked_with_extra_queue_holds_tiles_until_extra_queue_finishes() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        let extra_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("extra_q");
        let gate: ID3D12Fence = s.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("extra gate");
        let _unblock = SignalOnDrop(gate.clone(), 1);
        extra_q.Wait(&gate, 1).expect("gate extra_q");

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
            active: Vec::new(),
            retiring: Vec::new(),
        });
        assert!(s.flush_parked_with(Some(&extra_q)));
        s.wait_for(s.value);
        assert!(
            !s.drain_quarantined(),
            "flush_parked_with(Some(extra)) ignored extra queue and drained before its GPU gate opened"
        );
        assert!(!s.cooling.iter().any(|&(t, _)| t == tile));

        gate.Signal(1).expect("open extra gate");
        settle_quarantined(&mut s);
        assert!(s.quarantined.is_empty());
        assert!(s.cooling.iter().any(|&(t, _)| t == tile));
        s.wait_for(s.value);
    }
}

/// Dropping a `State` that still owns an open quarantine batch holding a queue reference in
/// `Behind::todo` must send that queue to `ucl-queue-retirement` via `Drop for Behind`, never
/// calling `q_release` synchronously on the thread dropping `State`.
#[test]
fn dropping_state_with_open_batch_defers_queue_drop_to_worker() {
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);

        let title_q: ID3D12CommandQueue = s.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title_q");
        super::super::super::real::adopt(title_q.as_raw(), super::super::super::real::Kind::CommandQueue);
        let q_raw = title_q.as_raw() as usize;
        let snap_q = title_q.clone();

        s.commit_range(base, TILE);
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (unblock_tx, unblock_rx) = std::sync::mpsc::channel();
        let title_send = SendQueue(title_q);
        let holder = std::thread::Builder::new()
            .name("test-drop-behind-holder".to_string())
            .spawn(move || {
                let title_send = title_send;
                super::super::super::queue_submit::with(q_raw, || {
                    held_tx.send(()).unwrap();
                    let _ = unblock_rx.recv();
                    drop(title_send);
                });
            })
            .expect("spawn holder");

        held_rx.recv_timeout(std::time::Duration::from_secs(5)).expect("holder did not acquire lease");
        let mut one_snap = Some(snap_q);
        {
            let _snap = set_test_completion_snapshot(move || super::super::super::present::QueueCompletionTry::Ready {
                active: one_snap.take().into_iter().collect(),
                retiring: Vec::new(),
            });
            assert!(s.flush_parked_with(None));
        }
        assert_eq!(s.quarantined.len(), 1);
        assert!(!s.quarantined[0].behind.todo.is_empty(), "expected busy queue held in Behind::todo");

        // Finish our unmap and release `State`'s `ID3D12Resource`s before tracking `q_raw`:
        // if another test adopted the shared D3D12 device, dropping `s.windows` inside
        // `drop(s)` enters `res_release` -> `late_release::hold` -> `drain_known`, which takes
        // and drops its own temporary `present::QUEUES` snapshot on this thread.
        s.wait_for(s.value);
        s.windows.clear();
        s.zero_buf = None;
        s.staging = None;
        s.readback = None;

        let _watch = super::super::super::present::watch_test_queue(q_raw);
        super::super::super::present::track_queue(q_raw);
        unblock_tx.send(()).unwrap();
        holder.join().unwrap();

        // Drop `State` directly while `Behind::todo` still owns `snap_q`.
        let this_thread = std::thread::current().name().unwrap_or("").to_string();
        drop(s);
        assert!(
            !super::super::super::present::test_queue_release_threads(q_raw).iter().any(|t| t == &this_thread),
            "dropping State with an open batch released the queue on '{this_thread}' instead of ucl-queue-retirement"
        );
        let t0 = std::time::Instant::now();
        let retire_thread = loop {
            if let Some(name) = super::super::super::present::test_retire_thread(q_raw) {
                if name == this_thread || super::super::super::present::test_was_dropped_by_drop_later(q_raw) {
                    break name;
                }
            }
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "deferred queue drop did not retire");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        assert!(
            super::super::super::present::test_was_dropped_by_drop_later(q_raw),
            "Behind::drop did not route todo queue through drop_later"
        );
        assert_ne!(retire_thread, this_thread);
    }
}

/// Pushing a quarantine batch with an `extra` queue from another D3D12 device while the
/// completion snapshot is `Pending` (and draining while still `Pending`) must leave the batch
/// unasked and never signal the unfiltered `extra` queue; once `Ready`, `choose_queues` filters
/// out the foreign-device queue and the tiles come free cleanly.
#[test]
fn flush_parked_pending_does_not_signal_unfiltered_foreign_extra_queue() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows_sys::Win32::System::Memory::MEM_RELEASE;

    unsafe {
        let (base, mut s) = test_state_with_reserved(2);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
        let warp: IDXGIAdapter = factory.EnumWarpAdapter().expect("WARP");
        let mut other_dev: Option<ID3D12Device> = None;
        D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut other_dev).expect("second device");
        let other_dev = other_dev.expect("second device");
        if other_dev.as_raw() == s.dev.as_raw() {
            return crate::gpu::recomp::runner::skip_test("no distinct second D3D12 device");
        }
        let other_q: ID3D12CommandQueue = other_dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("other_q");

        s.commit_range(base, TILE);
        let tile = s.mapped[&base].pool;
        s.wait_for(s.value);
        s.decommit_range(base, TILE);
        s.free.clear();

        let ready = std::rc::Rc::new(std::cell::Cell::new(false));
        let ready_cb = std::rc::Rc::clone(&ready);
        let _snap = set_test_completion_snapshot(move || {
            if !ready_cb.get() {
                super::super::super::present::QueueCompletionTry::Pending
            } else {
                super::super::super::present::QueueCompletionTry::Ready {
                    active: Vec::new(),
                    retiring: Vec::new(),
                }
            }
        });

        assert!(s.flush_parked_with(Some(&other_q)));
        assert_eq!(s.quarantined.len(), 1);
        assert!(!s.quarantined[0].behind.asked);
        assert!(
            !s.quarantined[0].behind.failed,
            "Pending push signaled unfiltered foreign extra queue and failed batch"
        );
        assert!(s.queue_fences.is_empty(), "Pending push must not create fence for unfiltered extra queue");

        // Drain while still Pending: must still leave unasked extra untouched and not fail.
        s.wait_for(s.value);
        assert!(!s.drain_quarantined());
        assert_eq!(s.quarantined.len(), 1);
        assert!(!s.quarantined[0].behind.asked);
        assert!(
            !s.quarantined[0].behind.failed,
            "Pending drain signaled unfiltered foreign extra queue and permanently failed batch"
        );
        assert!(s.queue_fences.is_empty(), "Pending drain must not create fence for unfiltered extra queue");

        // Once Ready, choose_queues filters out `other_q` and the tiles complete cleanly.
        ready.set(true);
        settle_quarantined(&mut s);
        assert!(s.quarantined.is_empty(), "batch with filtered foreign extra queue stayed stuck");
        assert!(s.cooling.iter().any(|&(t, _)| t == tile));
        s.wait_for(s.value);
    }
}

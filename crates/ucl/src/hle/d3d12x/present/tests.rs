#![cfg(feature = "t-d3d12x-misc")]
use super::*;

#[test]
fn parse_frame_dump_every_disables_zero_false_off_and_empty() {
    assert_eq!(parse_frame_dump_every(None), 0);
    assert_eq!(parse_frame_dump_every(Some("")), 0);
    assert_eq!(parse_frame_dump_every(Some("0")), 0);
    assert_eq!(parse_frame_dump_every(Some(" 0 ")), 0);
    assert_eq!(parse_frame_dump_every(Some("false")), 0);
    assert_eq!(parse_frame_dump_every(Some("OFF")), 0);
    assert_eq!(parse_frame_dump_every(Some("1")), 120);
    assert_eq!(parse_frame_dump_every(Some("4")), 4);
}

#[test]
fn owned_queue_registry_deduplicates_without_making_a_temporary_owner() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, ()> = OwnedQueues::new();
    assert!(registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).is_some());
    assert!(registry.ensure_with(0xA, || -> Option<std::sync::Arc<i32>> { panic!("duplicate owner was made") }).is_none());
    assert!(registry.ensure_with(0xB, || Some(std::sync::Arc::new(2))).is_some());
    let values: Vec<_> = registry.snapshot().iter().map(|v| **v).collect();
    assert_eq!(values, [1, 2]);
}

#[test]
fn owned_queue_snapshot_has_its_own_lifetime() {
    let owner = std::sync::Arc::new(());
    let weak = std::sync::Arc::downgrade(&owner);
    let mut registry: OwnedQueues<std::sync::Arc<()>, ()> = OwnedQueues::new();
    assert!(registry.ensure_with(0xA, || Some(owner)).is_some());
    let snapshot = registry.snapshot();
    drop(registry);
    assert!(weak.upgrade().is_some(), "the snapshot did not keep its owner alive");
    drop(snapshot);
    assert!(weak.upgrade().is_none(), "the caller did not release its snapshot owner");
}

#[test]
fn retiring_queue_stays_in_snapshots_until_its_mark_completes() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let owner = std::sync::Arc::new(1);
    let weak = std::sync::Arc::downgrade(&owner);
    let id = registry.ensure_with(0xA, || Some(owner)).unwrap();
    assert!(registry.begin_retiring(id));
    assert_eq!(registry.snapshot().iter().map(|v| **v).collect::<Vec<_>>(), [1]);
    assert!(registry.retirement_marks().is_empty());
    assert!(registry.sweep(&[id]).is_empty(), "Preparing must remain pinned");
    assert!(registry.mark_retiring(id, 7).is_ok());
    assert_eq!(registry.retirement_marks(), [(id, 7)]);
    assert!(registry.sweep(&[]).is_empty());
    assert_eq!(registry.snapshot().iter().map(|v| **v).collect::<Vec<_>>(), [1]);
    let gone = registry.sweep(&[id]);
    assert_eq!(gone.iter().map(|(gone_id, owner, mark)| (*gone_id, **owner, *mark)).collect::<Vec<_>>(), [(id, 1, 7)]);
    assert!(registry.snapshot().is_empty());
    assert!(weak.upgrade().is_some(), "sweep dropped an owner instead of returning it");
    drop(gone);
    assert!(weak.upgrade().is_none(), "the returned owner was not released by its caller");
}

#[test]
fn failed_retirement_is_permanently_pinned() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let id = registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).unwrap();
    assert!(registry.begin_retiring(id));
    assert!(registry.fail_retiring(id));
    assert_eq!(registry.mark_retiring(id, 1), Err(1), "an uninstalled mark must be returned");
    assert!(!registry.begin_retiring(id));
    assert!(registry.retirement_marks().is_empty());
    assert!(registry.sweep(&[id]).is_empty());
    assert_eq!(registry.snapshot().iter().map(|v| **v).collect::<Vec<_>>(), [1]);
}

#[test]
fn reused_raw_queue_gets_a_new_generation() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let old = registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).unwrap();
    assert!(registry.begin_retiring(old));
    assert!(registry.mark_retiring(old, 1).is_ok());
    drop(registry.sweep(&[old]));
    let new = registry.ensure_with(0xA, || Some(std::sync::Arc::new(2))).unwrap();
    assert_ne!(old, new);
    assert!(!registry.begin_retiring(old), "a stale generation matched the reused address");
    assert!(registry.begin_retiring(new));
}

#[test]
fn held_submission_snapshot_delays_atomic_retirement() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let id = registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).unwrap();
    let held = registry.active_snapshot();
    assert!(registry.begin_retiring_if(0xA, |owner| std::sync::Arc::strong_count(owner) == 1).is_none());
    assert_eq!(registry.active_snapshot().len(), 1, "failed preflight changed Active state");
    drop(held);
    let (retiring, token) = registry
        .begin_retiring_if(0xA, |owner| std::sync::Arc::strong_count(owner) == 1)
        .expect("registry became sole owner");
    assert_eq!(retiring, id);
    assert_eq!(*token, 1);
}

#[test]
fn preparing_queue_is_visible_but_cannot_repopulate_submission_cache() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).unwrap();
    let (_, token) = registry.begin_retiring_if(0xA, |_| true).unwrap();
    assert_eq!(registry.snapshot().len(), 1, "retirement lost its diagnostic owner");
    assert!(registry.active_snapshot().is_empty(), "a post-transition producer acquired the queue");
    let mut cache = vec![0xA];
    cache.clear();
    cache.extend(registry.active_snapshot().into_iter().map(|_| 0xA));
    assert!(cache.is_empty(), "an inactive producer repopulated invalidated state");
    drop(token);
}

#[test]
fn owned_queue_try_completion_snapshot_distinguishes_ready_pending_and_failed() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let gen0 = registry.state_gen;
    let id_a = registry.ensure_with(0xA, || Some(std::sync::Arc::new(1))).unwrap();
    let gen1 = registry.state_gen;
    assert!(gen1 > gen0, "ensure_with must advance state_gen");
    let id_b = registry.ensure_with(0xB, || Some(std::sync::Arc::new(2))).unwrap();
    let gen2 = registry.state_gen;
    assert!(gen2 > gen1);
    assert_eq!(
        registry.try_completion_snapshot(),
        CompletionTry::Ready { active: vec![std::sync::Arc::new(1), std::sync::Arc::new(2)], retiring: vec![], state_gen: gen2 }
    );
    // Preparing => Pending without waiting.
    assert!(registry.begin_retiring(id_a));
    assert!(registry.state_gen > gen2);
    assert_eq!(registry.try_completion_snapshot(), CompletionTry::Pending);
    // Installing a mark returns to Ready with active + retiring mark and bumped state_gen.
    let gen_prep = registry.state_gen;
    assert!(registry.mark_retiring(id_a, 9).is_ok());
    let gen_mark = registry.state_gen;
    assert!(gen_mark > gen_prep);
    assert_eq!(
        registry.try_completion_snapshot(),
        CompletionTry::Ready { active: vec![std::sync::Arc::new(2)], retiring: vec![9], state_gen: gen_mark }
    );
    // Failed retirement takes precedence over Preparing.
    assert!(registry.begin_retiring(id_b));
    assert!(registry.fail_retiring(id_b));
    let id_c = registry.ensure_with(0xC, || Some(std::sync::Arc::new(3))).unwrap();
    assert!(registry.begin_retiring(id_c));
    assert_eq!(registry.try_completion_snapshot(), CompletionTry::Failed);
}

#[test]
fn owned_queue_failed_retirement_retries_and_is_scoped_per_device() {
    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let dev_a = 0x1000usize;
    let dev_b = 0x2000usize;
    let id_a = registry.ensure_with_device(0xA, || Some((std::sync::Arc::new(1), dev_a))).unwrap();
    let id_b = registry.ensure_with_device(0xB, || Some((std::sync::Arc::new(2), dev_b))).unwrap();

    // Preparing / Failed on dev_a must NOT block dev_b's device-scoped snapshot.
    assert!(registry.begin_retiring(id_a));
    assert_eq!(registry.try_completion_snapshot_for_device(dev_a), CompletionTry::Pending);
    assert_eq!(
        registry.try_completion_snapshot_for_device(dev_b),
        CompletionTry::Ready { active: vec![std::sync::Arc::new(2)], retiring: vec![], state_gen: registry.state_gen },
    );

    assert!(registry.fail_retiring(id_a));
    assert!(registry.has_failed());
    assert_eq!(registry.try_completion_snapshot_for_device(dev_a), CompletionTry::Failed);
    assert_eq!(
        registry.try_completion_snapshot_for_device(dev_b),
        CompletionTry::Ready { active: vec![std::sync::Arc::new(2)], retiring: vec![], state_gen: registry.state_gen },
    );
    assert_eq!(registry.try_completion_snapshot(), CompletionTry::Failed);

    // Retry claims one failed queue at a time (Failed -> Preparing) so other failed queues stay
    // untouched until their turn, and a fresh mark can be installed and swept.
    let id_a2 = registry.ensure_with_device(0xAA, || Some((std::sync::Arc::new(3), dev_a))).unwrap();
    assert!(registry.begin_retiring(id_a2));
    assert!(registry.fail_retiring(id_a2));
    let ids = registry.failed_ids_for_device(dev_a);
    assert_eq!(ids, vec![id_a, id_a2]);
    assert!(registry.begin_retry_failed_one(id_a).is_some());
    assert!(registry.has_failed(), "claiming id_a must leave id_a2 in Failed until its own turn");
    assert_eq!(registry.failed_ids_for_device(dev_a), vec![id_a2]);
    assert!(registry.mark_retiring(id_a, 11).is_ok());
    assert!(registry.begin_retry_failed_one(id_a2).is_some());
    assert!(!registry.has_failed());
    assert_eq!(registry.try_completion_snapshot_for_device(dev_a), CompletionTry::Pending);
    assert!(registry.mark_retiring(id_a2, 12).is_ok());
    assert_eq!(
        registry.try_completion_snapshot_for_device(dev_a),
        CompletionTry::Ready { active: vec![], retiring: vec![11, 12], state_gen: registry.state_gen },
    );
    let g_before_sweep = registry.state_gen;
    let gone = registry.sweep(&[id_a, id_a2]);
    assert_eq!(gone.len(), 2);
    assert!(registry.state_gen > g_before_sweep);
    assert_eq!(
        registry.try_completion_snapshot_for_device(dev_a),
        CompletionTry::Ready { active: vec![], retiring: vec![], state_gen: registry.state_gen },
    );
    let _ = id_b;
}

/// Parking a slow failed-retirement retry for device A must leave later failed queues untouched
/// (not prematurely moved to `Preparing`) and must not block `ucl-queue-retirement` from servicing
/// completed marks and `drop_later` drops for device B.
#[test]
fn parked_failed_retry_does_not_block_other_device_sweep_or_drop_later() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_PRESENT_PARKED_FAILED_RETRY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::present::tests::parked_failed_retry_does_not_block_other_device_sweep_or_drop_later",
            CHILD,
            "parked failed retry vs other device sweep/drop_later",
        );
        return;
    }

    unsafe {
        let dev_a = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0)
            .ok()
            .or_else(|| {
                let mut d: Option<ID3D12Device> = None;
                CreateDXGIFactory1::<IDXGIFactory4>()
                    .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
                    .ok()
                    .filter(|warp| D3D12CreateDevice(warp, D3D_FEATURE_LEVEL_11_0, &mut d).is_ok())?;
                d
            });
        let Some(dev_a) = dev_a else {
            crate::gpu::recomp::runner::child_skip("no D3D12 device");
        };
        let mut dev_b: Option<ID3D12Device> = None;
        let _ = CreateDXGIFactory1::<IDXGIFactory4>()
            .and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>())
            .map(|warp| D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev_b));
        let dev_b = dev_b.unwrap_or_else(|| dev_a.clone());
        let dev_a_key = dev_a.as_raw() as usize;
        let dev_b_key = if dev_b.as_raw() as usize == dev_a_key {
            dev_a_key.wrapping_add(0x1000)
        } else {
            dev_b.as_raw() as usize
        };

        let make_tracked = |dev: &ID3D12Device, dev_key: usize| -> (ID3D12CommandQueue, QueueId) {
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let raw = q.as_raw() as usize;
            let id = QUEUES
                .lock()
                .unwrap()
                .ensure_with_device(raw, || Some((q.clone(), dev_key)))
                .expect("track test queue");
            (q, id)
        };
        let (_qa1, id_a1) = make_tracked(&dev_a, dev_a_key);
        let (_qa2, id_a2) = make_tracked(&dev_a, dev_a_key);
        let (_qb_mark, id_b_mark) = make_tracked(&dev_b, dev_b_key);
        let qb_drop: ID3D12CommandQueue = dev_b.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qb_drop_raw = qb_drop.as_raw() as usize;
        let _watch = watch_test_queue(qb_drop_raw);

        // Move both device-A queues to `Failed`, and device-B's queue to a completed `Mark`.
        {
            let mut qs = QUEUES.lock().unwrap();
            assert!(qs.begin_retiring(id_a1) && qs.fail_retiring(id_a1));
            assert!(qs.begin_retiring(id_a2) && qs.fail_retiring(id_a2));
            assert!(qs.begin_retiring(id_b_mark));
        }
        let b_fence: ID3D12Fence = dev_b.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
        assert!(mark_queue_retirement(id_b_mark, QueueRetirementMark { fence: b_fence, value: 1 }).is_ok());

        // Park retry of `id_a1` on a separate thread while servicing device B on `ucl-queue-retirement`.
        let (parked_tx, parked_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        let retry_thread = std::thread::spawn(move || {
            retry_failed_queue_retirements_with(0, |id, q| {
                if id == id_a1 {
                    parked_tx.send(()).unwrap();
                    resume_rx.recv().unwrap();
                }
                build_queue_retirement_mark(q)
            })
        });
        parked_rx.recv_timeout(Duration::from_secs(5)).expect("id_a1 retry must park");

        // While `id_a1` is parked in `Preparing`, `id_a2` MUST still be `Failed` (not claimed yet),
        // device B's snapshot must be `Ready`, and `ucl-queue-retirement` must service BOTH
        // `id_b_mark`'s sweep and `qb_drop`'s deferred drop without waiting for `id_a1`.
        assert_eq!(QUEUES.lock().unwrap().failed_ids_for_device(dev_a_key), vec![id_a2]);
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_b_key), QueueCompletionTry::Ready { .. }));

        drop_later(vec![qb_drop]);
        if let Some(worker) = retirement_worker() {
            let _ = worker.send(WorkerMsg::Sweep);
        }
        let start = Instant::now();
        while (!test_was_dropped_by_drop_later(qb_drop_raw)
            || queue_retirement_marks().iter().any(|(id, _)| *id == id_b_mark))
            && start.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            test_was_dropped_by_drop_later(qb_drop_raw),
            "parked failed retry must not block DropQueues on ucl-queue-retirement",
        );
        assert!(
            !queue_retirement_marks().iter().any(|(id, _)| *id == id_b_mark),
            "parked failed retry must not block completed-mark sweep for device B",
        );

        // Resume `id_a1`: both device-A queues recover cleanly to `Mark`.
        resume_tx.send(()).unwrap();
        let (recovered, transient) = retry_thread.join().unwrap();
        assert_eq!((recovered, transient), (2, 0));
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_a_key), QueueCompletionTry::Ready { .. }));
    }
}

#[test]
fn retry_backoff_doubles_and_caps_and_removed_queue_unblocks_snapshots() {
    let mut b = RETRY_BACKOFF_MIN;
    let mut seen = vec![b];
    for _ in 0..8 {
        b = next_retry_backoff(b);
        seen.push(b);
    }
    assert_eq!(
        seen,
        vec![
            Duration::from_millis(50),
            Duration::from_millis(100),
            Duration::from_millis(200),
            Duration::from_millis(400),
            Duration::from_millis(800),
            Duration::from_millis(1600),
            Duration::from_millis(3200),
            Duration::from_millis(5000),
            Duration::from_millis(5000),
        ]
    );

    let mut registry: OwnedQueues<std::sync::Arc<i32>, u64> = OwnedQueues::new();
    let dev_a = 0x1000usize;
    let id_active = registry.ensure_with_device(0x1, || Some((std::sync::Arc::new(1), dev_a))).unwrap();
    let id_mark = registry.ensure_with_device(0x2, || Some((std::sync::Arc::new(2), dev_a))).unwrap();
    let id_failed = registry.ensure_with_device(0x3, || Some((std::sync::Arc::new(3), dev_a))).unwrap();
    let id_prep = registry.ensure_with_device(0x4, || Some((std::sync::Arc::new(4), dev_a))).unwrap();

    assert!(registry.begin_retiring(id_mark) && registry.mark_retiring(id_mark, 7).is_ok());
    assert!(registry.begin_retiring(id_failed) && registry.fail_retiring(id_failed));
    assert!(registry.begin_retiring(id_prep));

    assert!(registry.remove_retiring(id_active).is_none(), "Active queue must not be removed by remove_retiring");
    assert!(registry.remove_retiring(id_mark).is_none(), "Marked retiring queue must wait for normal sweep");
    assert_eq!(registry.try_completion_snapshot_for_device(dev_a), CompletionTry::Failed);

    let gone_failed = registry.remove_retiring(id_failed).expect("Failed queue removed");
    assert_eq!(*gone_failed, 3);
    assert!(!registry.has_failed());
    assert_eq!(registry.try_completion_snapshot_for_device(dev_a), CompletionTry::Pending);

    let gone_prep = registry.remove_retiring(id_prep).expect("Preparing queue removed");
    assert_eq!(*gone_prep, 4);
    assert_eq!(
        registry.try_completion_snapshot_for_device(dev_a),
        CompletionTry::Ready { active: vec![std::sync::Arc::new(1)], retiring: vec![7], state_gen: registry.state_gen },
    );
}

#[test]
fn classify_mark_error_distinguishes_device_removal_from_transient_failure() {
    use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY, S_OK};
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET};

    assert!(matches!(classify_mark_error(DXGI_ERROR_DEVICE_REMOVED, S_OK), RetryMarkOutcome::DeviceRemoved));
    assert!(matches!(classify_mark_error(DXGI_ERROR_DEVICE_RESET, S_OK), RetryMarkOutcome::DeviceRemoved));
    assert!(matches!(classify_mark_error(DXGI_ERROR_DEVICE_HUNG, S_OK), RetryMarkOutcome::DeviceRemoved));
    assert!(matches!(classify_mark_error(E_OUTOFMEMORY, DXGI_ERROR_DEVICE_REMOVED), RetryMarkOutcome::DeviceRemoved));
    assert!(matches!(classify_mark_error(E_FAIL, DXGI_ERROR_DEVICE_RESET), RetryMarkOutcome::DeviceRemoved));
    assert!(matches!(classify_mark_error(S_OK, DXGI_ERROR_DEVICE_HUNG), RetryMarkOutcome::DeviceRemoved));

    assert!(matches!(classify_mark_error(E_OUTOFMEMORY, S_OK), RetryMarkOutcome::TransientFail));
    assert!(matches!(classify_mark_error(E_FAIL, S_OK), RetryMarkOutcome::TransientFail));
}

/// Real `ucl-queue-retire-retry` worker coverage:
/// 1. Exponential backoff bounds actual worker attempts while a queue keeps failing transiently.
/// 2. Per-queue scheduling isolates a newly failed queue B (runs at MIN) from a backed-off queue A
///    and does not reset A's backoff when B succeeds.
/// 3. With backoff pinned to 30 s, only `wake_failed_queue_retry()` recovers a failed queue within
///    the window — including a `RetryNow` arriving while an attempt is mid-flight (`Preparing`).
/// 4. `DeviceRemoved` drops the retiring entry, unblocks snapshots, and stops retrying cleanly.
#[test]
fn failed_retry_worker_wakes_on_oom_and_stops_on_removed_device() {
    use std::sync::atomic::{AtomicU8, AtomicUsize};
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_PRESENT_FAILED_RETRY_WORKER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::present::tests::failed_retry_worker_wakes_on_oom_and_stops_on_removed_device",
            CHILD,
            "failed retry worker backoff, per-queue isolation, pinned wake, and device-removed stop",
        );
        return;
    }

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
        let dev_key = dev.as_raw() as usize;
        let dev_other_key = dev_key.wrapping_add(0x2000);

        let make_q = |dk: usize| -> (ID3D12CommandQueue, QueueId, usize) {
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let raw = q.as_raw() as usize;
            let id = QUEUES.lock().unwrap().ensure_with_device(raw, || Some((q.clone(), dk))).expect("track q");
            (q, id, raw)
        };
        let (qa, id_a, _) = make_q(dev_key);
        let (qc, id_c, _) = make_q(dev_other_key);
        let (qw, id_w, _) = make_q(dev_key);
        let (qp, id_p, _) = make_q(dev_key);
        let (qb, id_b, qb_raw) = make_q(dev_key);
        let _watch_b = watch_test_queue(qb_raw);

        // Mode: 0 = TransientFail, 1 = succeed, 2 = DeviceRemoved, 3 = park once then TransientFail.
        let mode_a = Arc::new(AtomicU8::new(0));
        let mode_c = Arc::new(AtomicU8::new(1));
        let mode_w = Arc::new(AtomicU8::new(0));
        let mode_p = Arc::new(AtomicU8::new(3));
        let mode_b = Arc::new(AtomicU8::new(2));
        let calls_a = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::new(AtomicUsize::new(0));
        let calls_w = Arc::new(AtomicUsize::new(0));
        let calls_p = Arc::new(AtomicUsize::new(0));
        let calls_b = Arc::new(AtomicUsize::new(0));
        let times_a: Arc<Mutex<Vec<Instant>>> = Arc::new(Mutex::new(Vec::new()));
        let time_c: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let attempt_order: Arc<Mutex<Vec<QueueId>>> = Arc::new(Mutex::new(Vec::new()));
        let a3_return_at: Arc<Mutex<Option<Instant>>> = Arc::new(Mutex::new(None));
        let hook_mutex_unlocked = Arc::new(AtomicBool::new(false));
        let (a3_parked_tx, a3_parked_rx) = std::sync::mpsc::channel::<()>();
        let (a3_unpark_tx, a3_unpark_rx) = std::sync::mpsc::channel::<()>();
        let a3_sync = Arc::new(Mutex::new((Some(a3_parked_tx), Some(a3_unpark_rx))));
        let (parked_tx, parked_rx) = std::sync::mpsc::channel::<()>();
        let (unpark_tx, unpark_rx) = std::sync::mpsc::channel::<()>();
        let park_sync = Arc::new(Mutex::new((Some(parked_tx), Some(unpark_rx))));

        let (ma, mc, mw, mp, mb) = (mode_a.clone(), mode_c.clone(), mode_w.clone(), mode_p.clone(), mode_b.clone());
        let (ca, cc, cw, cp, cb) = (calls_a.clone(), calls_c.clone(), calls_w.clone(), calls_p.clone(), calls_b.clone());
        let ta = times_a.clone();
        let tc = time_c.clone();
        let ord = attempt_order.clone();
        let a3_ret = a3_return_at.clone();
        let a3s = a3_sync.clone();
        let hmu = hook_mutex_unlocked.clone();
        let ps = park_sync.clone();
        let _hook = install_test_retry_mark_hook(move |id, q| {
            let mode = if id == id_a {
                let now = Instant::now();
                ord.lock().unwrap().push(id);
                ta.lock().unwrap().push(now);
                let n = ca.fetch_add(1, Ordering::AcqRel) + 1;
                if n == 3 {
                    // Park attempt #3 so the test enqueues `Schedule(id_c)` before the worker
                    // finishes this attempt: `rx.try_recv()` then ingests `id_c` (`T1 + 50 ms`)
                    // strictly before `id_a` schedules (`T2 + 400 ms`, `T2 >= T1`).
                    let (tx, rx) = {
                        let mut g = a3s.lock().unwrap();
                        (g.0.take(), g.1.take())
                    };
                    if let (Some(tx), Some(rx)) = (tx, rx) {
                        let _ = tx.send(());
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                    *a3_ret.lock().unwrap() = Some(Instant::now());
                }
                ma.load(Ordering::Acquire)
            } else if id == id_c {
                let now = Instant::now();
                ord.lock().unwrap().push(id);
                *tc.lock().unwrap() = Some(now);
                cc.fetch_add(1, Ordering::AcqRel);
                mc.load(Ordering::Acquire)
            } else if id == id_w {
                cw.fetch_add(1, Ordering::AcqRel);
                mw.load(Ordering::Acquire)
            } else if id == id_p {
                cp.fetch_add(1, Ordering::AcqRel);
                mp.load(Ordering::Acquire)
            } else if id == id_b {
                cb.fetch_add(1, Ordering::AcqRel);
                mb.load(Ordering::Acquire)
            } else {
                1
            };
            match mode {
                0 => RetryMarkOutcome::TransientFail,
                2 => RetryMarkOutcome::DeviceRemoved,
                3 => {
                    hmu.store(TEST_RETRY_MARK_HOOK.try_lock().is_ok(), Ordering::Release);
                    let (tx, rx) = {
                        let mut g = ps.lock().unwrap();
                        (g.0.take(), g.1.take())
                    };
                    if let (Some(tx), Some(rx)) = (tx, rx) {
                        let _ = tx.send(());
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                    RetryMarkOutcome::TransientFail
                }
                _ => build_queue_retirement_mark(q),
            }
        });

        // 1. Real worker exponential backoff (`50 ms -> 100 ms -> 200 ms -> 400 ms -> 800 ms`):
        //    wait for attempt #3 to enter the hook and assert lower-bound inter-attempt gaps on
        //    recorded timestamps (a worker or test-thread stall can only widen these gaps).
        assert!(QUEUES.lock().unwrap().begin_retiring(id_a));
        assert!(fail_queue_retirement(id_a));
        let a3_entered = a3_parked_rx.recv_timeout(Duration::from_secs(5)).is_ok();
        // 2. Per-queue isolation: enqueue `id_c` while `id_a` attempt #3 is parked so the worker
        //    deterministically ingests `Schedule(id_c)` at `T1 + 50 ms` before updating `id_a` to
        //    `T2 + 400 ms` (`T2 >= T1`). Even under an arbitrary stall, `min_by_key(next_attempt)`
        //    must run `id_c` before `id_a` #4, and `id_c`'s recovery must NOT reset `id_a`'s
        //    `next_attempt` or stored `backoff`.
        assert!(QUEUES.lock().unwrap().begin_retiring(id_c));
        assert!(fail_queue_retirement(id_c));
        let _ = a3_unpark_tx.send(());
        assert!(a3_entered, "expected id_a to reach attempt #3 under natural backoff");

        let t_c = Instant::now();
        while !matches!(try_queue_completion_snapshot_for_device(dev_other_key), QueueCompletionTry::Ready { .. })
            && t_c.elapsed() < Duration::from_secs(4)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(try_queue_completion_snapshot_for_device(dev_other_key), QueueCompletionTry::Ready { .. }),
            "newly failed queue on device B must recover without waiting behind device A",
        );
        assert_eq!(calls_c.load(Ordering::Acquire), 1);

        let t_a_follow = Instant::now();
        while calls_a.load(Ordering::Acquire) < 5 && t_a_follow.elapsed() < Duration::from_secs(8) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let ts_a = times_a.lock().unwrap().clone();
        assert!(ts_a.len() >= 5, "expected id_a to reach attempt #5 under natural backoff (got {})", ts_a.len());
        let ts_c = time_c.lock().unwrap().expect("expected recorded timestamp for id_c");
        let a3_ret = a3_return_at.lock().unwrap().expect("expected return timestamp for id_a attempt #3");
        let order = attempt_order.lock().unwrap().clone();
        let idx_c = order.iter().position(|&id| id == id_c).expect("id_c recorded in attempt_order");
        let idx_a4 = order
            .iter()
            .enumerate()
            .filter(|(_, &id)| id == id_a)
            .nth(3)
            .map(|(i, _)| i)
            .expect("id_a attempt #4 recorded in attempt_order");
        assert!(
            idx_c < idx_a4 && ts_c <= ts_a[3],
            "id_c (50 ms) must run before id_a attempt #4 (400 ms) even under stalls (idx_c={idx_c}, idx_a4={idx_a4})",
        );
        let gap_1_2 = ts_a[1].saturating_duration_since(ts_a[0]);
        let gap_2_3 = ts_a[2].saturating_duration_since(ts_a[1]);
        let gap_3_4 = ts_a[3].saturating_duration_since(a3_ret);
        let gap_4_5 = ts_a[4].saturating_duration_since(ts_a[3]);
        assert!(gap_1_2 >= Duration::from_millis(70), "backoff #1->#2 must be ~100 ms, not spinning ({gap_1_2:?})");
        assert!(gap_2_3 >= Duration::from_millis(150), "backoff #2->#3 must be ~200 ms, not spinning ({gap_2_3:?})");
        assert!(
            gap_3_4 >= Duration::from_millis(300),
            "device B recovery must not reset device A's 400 ms next_attempt (gap #3->#4 = {gap_3_4:?})",
        );
        assert!(
            gap_4_5 >= Duration::from_millis(600),
            "device B recovery must not reset device A's 800 ms per-queue backoff (gap #4->#5 = {gap_4_5:?})",
        );
        // Clean up `id_a` so device A becomes Ready for the pinned-backoff tests.
        mode_a.store(1, Ordering::Release);
        wake_failed_queue_retry();
        let t_a = Instant::now();
        while !matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. })
            && t_a.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. }));

        // 3. Pinned 30 s backoff proves `wake_failed_queue_retry()` is genuinely required.
        let _pinned = set_test_retry_backoff_min(Duration::from_secs(30));
        assert!(QUEUES.lock().unwrap().begin_retiring(id_w));
        assert!(fail_queue_retirement(id_w));
        std::thread::sleep(Duration::from_millis(120));
        assert_eq!(calls_w.load(Ordering::Acquire), 0, "30 s backoff must prevent timer retry in 120 ms");
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Failed));

        mode_w.store(1, Ordering::Release);
        wake_failed_queue_retry();
        let t_w = Instant::now();
        while !matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. })
            && t_w.elapsed() < Duration::from_secs(1)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. }),
            "wake_failed_queue_retry must wake immediately under 30 s backoff",
        );
        assert_eq!(calls_w.load(Ordering::Acquire), 1);

        // 4. `RetryNow` arriving while an attempt is mid-flight (`Preparing`, so `has_failed()` is
        //    false) must be remembered and run the next attempt immediately despite 30 s backoff,
        //    and while `id_p` is parked on the real retry worker, another device's snapshot and
        //    `drop_later` on `ucl-queue-retirement` must stay completely unblocked.
        assert!(QUEUES.lock().unwrap().begin_retiring(id_p));
        assert!(fail_queue_retirement(id_p));
        wake_failed_queue_retry();
        parked_rx.recv_timeout(Duration::from_secs(2)).expect("id_p attempt #1 must park in Preparing");
        assert!(!QUEUES.lock().unwrap().has_failed(), "id_p is mid-attempt in Preparing");
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Pending));
        assert!(
            matches!(try_queue_completion_snapshot_for_device(dev_other_key), QueueCompletionTry::Ready { .. }),
            "parked retry on real retry worker for device A must not block device B's snapshot",
        );
        let q_drop_other: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let q_drop_other_raw = q_drop_other.as_raw() as usize;
        let _watch_drop = watch_test_queue(q_drop_other_raw);
        drop_later(vec![q_drop_other]);
        let t_drop = Instant::now();
        while !test_was_dropped_by_drop_later(q_drop_other_raw) && t_drop.elapsed() < Duration::from_secs(1) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            test_was_dropped_by_drop_later(q_drop_other_raw),
            "parked retry on real retry worker must not block drop_later on ucl-queue-retirement",
        );
        // Send wake WHILE `id_p` is mid-attempt (`Preparing`), then let attempt #1 fail transiently
        // and attempt #2 succeed.
        mode_p.store(1, Ordering::Release);
        wake_failed_queue_retry();
        unpark_tx.send(()).unwrap();
        let t_p = Instant::now();
        while !matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. })
            && t_p.elapsed() < Duration::from_secs(1)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. }),
            "RetryNow arriving mid-attempt must trigger immediate retry instead of sleeping 30 s",
        );
        assert!(
            hook_mutex_unlocked.load(Ordering::Acquire),
            "TEST_RETRY_MARK_HOOK mutex must not stay held while the hook runs",
        );
        assert_eq!(calls_p.load(Ordering::Acquire), 2);

        // 5. `DeviceRemoved` drops `id_b` from registry, releases via `drop_later`, unblocks
        //    snapshots, and stops retrying without spinning.
        assert!(QUEUES.lock().unwrap().begin_retiring(id_b));
        assert!(fail_queue_retirement(id_b));
        wake_failed_queue_retry();
        let t_b = Instant::now();
        while (QUEUES.lock().unwrap().entries.iter().any(|e| e.id == id_b)
            || !test_was_dropped_by_drop_later(qb_raw))
            && t_b.elapsed() < Duration::from_secs(2)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(calls_b.load(Ordering::Acquire) >= 1);
        assert!(!QUEUES.lock().unwrap().entries.iter().any(|e| e.id == id_b));
        assert!(test_was_dropped_by_drop_later(qb_raw));
        assert!(!QUEUES.lock().unwrap().has_failed());
        assert!(matches!(try_queue_completion_snapshot_for_device(dev_key), QueueCompletionTry::Ready { .. }));

        std::thread::sleep(Duration::from_millis(50));
        let settled = retry_worker_attempts_for_test();
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(retry_worker_attempts_for_test(), settled, "retry worker must stop once no Failed queues remain");

        drop((qa, qc, qw, qp, qb));
    }
}

/// When `DropQueues` on `ucl-queue-retirement` drops the title's last reference to an adopted
/// tracked queue, `retire_released_queue` must offload initial marker creation (`CreateFence`/
/// `Signal`) to `ucl-queue-retire-retry` so a parked first marker never blocks `ucl-queue-retirement`
/// from dropping other queues or sweeping completed marks.
#[test]
fn parked_first_marker_via_drop_later_does_not_block_retirement_worker() {
    use std::sync::{Arc, Mutex};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};

    const CHILD: &str = "UCL_TEST_PRESENT_PARKED_FIRST_MARKER_CHILD";
    if std::env::var_os(CHILD).is_none() {
        crate::gpu::recomp::runner::run_child_test(
            "hle::d3d12x::present::tests::parked_first_marker_via_drop_later_does_not_block_retirement_worker",
            CHILD,
            "parked first marker via drop_later must not block ucl-queue-retirement",
        );
        return;
    }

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
        let qa: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qb_mark: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let qb_drop: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        super::super::real::adopt(qa.as_raw(), super::super::real::Kind::CommandQueue);
        super::super::real::adopt(qb_drop.as_raw(), super::super::real::Kind::CommandQueue);

        let qa_raw = qa.as_raw() as usize;
        let qb_drop_raw = qb_drop.as_raw() as usize;
        let _watch_a = watch_test_queue(qa_raw);
        let _watch_drop = watch_test_queue(qb_drop_raw);
        track_queue(qa_raw);
        track_queue(qb_mark.as_raw() as usize);
        let id_a = QUEUES.lock().unwrap().entries.iter().find(|e| e.id.raw == qa_raw).unwrap().id;
        let id_b_mark = QUEUES
            .lock()
            .unwrap()
            .entries
            .iter()
            .find(|e| e.id.raw == qb_mark.as_raw() as usize)
            .unwrap()
            .id;

        // Give `qb_mark` an already-completed retiring mark.
        assert!(QUEUES.lock().unwrap().begin_retiring(id_b_mark));
        let b_fence: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
        assert!(mark_queue_retirement(id_b_mark, QueueRetirementMark { fence: b_fence, value: 1 }).is_ok());

        // Park `qa`'s first marker on `ucl-queue-retire-retry`.
        let (parked_tx, parked_rx) = std::sync::mpsc::channel::<()>();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel::<()>();
        let park_sync = Arc::new(Mutex::new((Some(parked_tx), Some(resume_rx))));
        let ps = park_sync.clone();
        let _hook = install_test_retry_mark_hook(move |id, q| {
            if id == id_a {
                let (tx, rx) = {
                    let mut g = ps.lock().unwrap();
                    (g.0.take(), g.1.take())
                };
                if let (Some(tx), Some(rx)) = (tx, rx) {
                    let _ = tx.send(());
                    let _ = rx.recv();
                }
            }
            build_queue_retirement_mark(q)
        });

        // Release our last reference to `qa` via `drop_later`: triggers the real `DropQueues` ->
        // `q_release` -> `retire_released_queue` path on `ucl-queue-retirement`, which offloads
        // `qa`'s first marker to `ucl-queue-retire-retry`.
        drop_later(vec![qa]);
        parked_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("qa's first marker must offload to ucl-queue-retire-retry and park");

        // While `qa`'s first marker is parked, `ucl-queue-retirement` must still drop `qb_drop`
        // AND sweep `id_b_mark` promptly without waiting on `qa`.
        drop_later(vec![qb_drop]);
        if let Some(worker) = retirement_worker() {
            let _ = worker.send(WorkerMsg::Sweep);
        }
        let t0 = Instant::now();
        while (!test_was_dropped_by_drop_later(qb_drop_raw)
            || queue_retirement_marks().iter().any(|(id, _)| *id == id_b_mark))
            && t0.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(test_was_dropped_by_drop_later(qb_drop_raw), "parked first marker must not block DropQueues");
        assert!(
            !queue_retirement_marks().iter().any(|(id, _)| *id == id_b_mark),
            "parked first marker must not block completed-mark sweep",
        );

        // Resume `qa`: first marker completes and `qa` sweeps cleanly out of `QUEUES`.
        resume_tx.send(()).unwrap();
        let t1 = Instant::now();
        while QUEUES.lock().unwrap().entries.iter().any(|e| e.id == id_a) && t1.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!QUEUES.lock().unwrap().entries.iter().any(|e| e.id == id_a), "resumed qa must sweep cleanly");
        drop(qb_mark);
    }
}

#[test]
fn drop_later_releases_queues_on_worker_even_while_waiting_for_marks() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    let Ok(dev) = crate::gpu::agility::create_device(None, D3D_FEATURE_LEVEL_11_0) else {
        return crate::gpu::recomp::runner::skip_test("no GPU");
    };
    // Gate `blocked_q` directly on the GPU rather than holding a `SendQueue` ref in `deferred_queue`
    // so `drop(blocked_q)` immediately drops the queue to the registry's last ref and retires it.
    let _defer_off = super::super::deferred_queue::test_hooks::ThreadEnableGuard::disable();
    unsafe {
        let blocked_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("blocked_q");
        let drop_q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("drop_q");
        super::super::real::adopt(blocked_q.as_raw(), super::super::real::Kind::CommandQueue);
        super::super::real::adopt(drop_q.as_raw(), super::super::real::Kind::CommandQueue);
        let blocked_raw = blocked_q.as_raw() as usize;
        let drop_raw = drop_q.as_raw() as usize;
        let _watch_blocked = watch_test_queue(blocked_raw);
        let _watch_drop = watch_test_queue(drop_raw);
        track_queue(blocked_raw);

        // Gate `blocked_q` so `ucl-queue-retirement` enters its mark-waiting loop.
        let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate");
        struct SignalGuard(ID3D12Fence);
        impl Drop for SignalGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = self.0.Signal(1);
                }
            }
        }
        let _unblock = SignalGuard(gate.clone());
        blocked_q.Wait(&gate, 1).expect("gate blocked_q");
        drop(blocked_q);

        let t0 = std::time::Instant::now();
        while test_retire_thread(blocked_raw).is_none() {
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(2));
        }
        // Wait until the worker has completed at least two sweep rounds over `blocked_q`'s
        // unfinished mark, so it is genuinely waiting in `rx.recv_timeout(10ms)` rather than
        // draining `DropQueues` alongside the initial `Sweep` wakeup.
        let rounds_before = WORKER_SWEEP_ROUNDS.load(Ordering::Acquire);
        while WORKER_SWEEP_ROUNDS.load(Ordering::Acquire) < rounds_before + 2 {
            assert!(t0.elapsed() < Duration::from_secs(5), "worker did not enter sweeping rounds");
            std::thread::sleep(Duration::from_millis(2));
        }

        // While `blocked_q`'s retirement mark is still pending, send `drop_q` through
        // `drop_later`: the worker must still accept and drop it promptly.
        let this_thread = std::thread::current().name().unwrap_or("").to_string();
        track_queue(drop_raw);
        drop_later(vec![drop_q]);
        let t1 = std::time::Instant::now();
        let retire_thread = loop {
            if test_was_dropped_by_drop_later(drop_raw) {
                if let Some(name) = test_retire_thread(drop_raw) {
                    break name;
                }
            }
            assert!(t1.elapsed() < Duration::from_secs(5), "worker did not service drop_later while waiting for marks");
            std::thread::sleep(Duration::from_millis(2));
        };
        assert!(test_was_dropped_by_drop_later(drop_raw), "drop_later did not execute on ucl-queue-retirement");
        assert!(
            !test_queue_release_threads(drop_raw).iter().any(|t| t == &this_thread),
            "drop_q was released on caller thread '{this_thread}' instead of worker"
        );
        assert_ne!(retire_thread, this_thread, "drop_q retired on caller thread '{this_thread}'");
        let _ = gate.Signal(1);
    }
}

#[test]
fn the_title_counts_dxc_compiles_and_driver_builds() {
    use compile_overlay::CompileCounters;
    let work = CompileCounters {
        dxc_done: 12, driver_building: 2, driver_waiting: 1, driver_done: 40, queued: 5, ..Default::default()
    };
    assert_eq!(
        compiling_text("UCL – t | 30.0 FPS", &work),
        "UCL – t | 30.0 FPS | compiling shaders: DXC 0 running, 12 done | driver 2 building (1 waiting for a slot), 40 done, 5 pipelines queued"
    );
    let failed = CompileCounters { dxc_running: 3, dxc_done: 4, async_failed: 1, ..Default::default() };
    assert_eq!(compiling_text("t", &failed), "t | compiling shaders: DXC 3 running, 4 done | driver 0 building, 0 done, 1 failed");
}

#[test]
fn compile_status_blob_only_and_mixed_match_overlay() {
    use compile_overlay::{CompileCounters, OverlayState};
    let now = std::time::Instant::now();
    let cached = CompileCounters { driver_blob_building: 1, presents: 30, ..Default::default() };
    assert!(cached.active());
    assert_eq!(cached.driver_active(), 1);
    let snap = OverlayState::new().update(now, cached);
    assert!(snap.visible && !snap.bulk);
    assert_eq!(snap.line1, "Compiling shaders: 0 / 1 (driver: 1 running)");
    assert!(compiling_text("t", &cached).contains("driver 1 running (cached blobs: 1)"));

    let mixed = CompileCounters { driver_building: 2, driver_done: 7, driver_waiting: 1, queued: 4, ..cached };
    let snap = OverlayState::new().update(now, mixed);
    assert_eq!(mixed.driver_active(), 3);
    assert_eq!(snap.total - snap.done, 4);
    assert!(snap.line1.contains("driver: 3 running"));
    assert!(compiling_text("t", &mixed).contains("driver 3 running (cached blobs: 1) (1 waiting for a slot), 7 cold builds done"));
}

#[test]
fn compile_status_active_domain_excludes_history_and_held_title() {
    use compile_overlay::CompileCounters;
    let idle = CompileCounters {
        dxc_done: 9, driver_done: 10, async_built: 90, async_failed: 1, title_held: true,
        compile_phase_bulk: true, longest_driver_ms: 60_000, ..Default::default()
    };
    assert!(!idle.active());
    assert_eq!(idle.driver_active(), 0);
    for work in [
        CompileCounters { dxc_running: 1, ..idle },
        CompileCounters { driver_building: 1, ..idle },
        CompileCounters { driver_blob_building: 1, ..idle },
        CompileCounters { driver_waiting: 1, ..idle },
        CompileCounters { queued: 1, ..idle },
    ] {
        assert!(work.active());
    }
    let full = CompileCounters { driver_building: usize::MAX, driver_blob_building: 1, ..idle };
    assert_eq!(full.driver_active(), usize::MAX);
}

#[test]
fn dumped_texels_of_hdr_and_data_formats_have_a_colour() {
    assert_eq!(half_float(0x3C00), 1.0);
    assert_eq!(half_float(0xC000), -2.0);
    assert_eq!(half_float(0x0000), 0.0);
    assert!(half_float(0x0001) > 0.0 && half_float(0x0001) < 1e-6, "a denormal");
    assert!(half_float(0x7C00).is_infinite() && half_float(0x7E00).is_nan());
    // RGBA16F (1, 0, 4, 1): tone-mapped x / (1 + x), square root
    let hdr: Vec<u8> = [0x3C00u16, 0, 0x4400, 0x3C00].iter().flat_map(|h| h.to_le_bytes()).collect();
    assert_eq!(texel_rgb(DXGI_FORMAT_R16G16B16A16_FLOAT, &hdr), Some([180, 0, 228]));
    // a NaN shows (white), a negative value by its size
    let odd: Vec<u8> = [0x7E00u16, 0xBC00, 0, 0].iter().flat_map(|h| h.to_le_bytes()).collect();
    assert_eq!(texel_rgb(DXGI_FORMAT_R16G16B16A16_FLOAT, &odd), Some([255, 180, 0]));
    assert_eq!(texel_rgb(DXGI_FORMAT_R8_UNORM, &[200]), Some([200; 3]));
    assert_eq!(texel_rgb(DXGI_FORMAT_R32_UINT, &[1, 2, 3, 4]), Some([1, 2, 3]));
    assert_eq!(texel_rgb(DXGI_FORMAT_R16G16_UNORM, &[0, 10, 0, 20]), Some([10, 20, 0]));
    assert_eq!(texel_rgb(DXGI_FORMAT_R32_FLOAT, &1.0f32.to_le_bytes()), Some([180; 3]));
    // the formats `rgb` knows go through it
    assert_eq!(texel_rgb(DXGI_FORMAT_R8G8B8A8_UNORM, &[1, 2, 3, 4]), Some([1, 2, 3]));
    assert_eq!(texel_rgb(DXGI_FORMAT_B8G8R8A8_UNORM, &[1, 2, 3, 4]), Some([3, 2, 1]));
    // fewer bytes than the format's texel: no colour (and no read past them)
    assert_eq!(texel_rgb(DXGI_FORMAT_R16G16B16A16_FLOAT, &hdr[..4]), None);
    assert_eq!(texel_rgb(DXGI_FORMAT_BC1_UNORM, &[0; 4]), None, "a format with no texels of its own");
}

#[test]
fn present_ring_overlaps_previous_frame_and_drains_cleanly() {
    let mut ring = PresentRing::new(PRESENT_SLOTS);
    // Frame 1 (p.value == 0) -> slot 0, no wait, no rotation.
    assert_eq!(ring.begin_present(0), (0, 0, None));

    // Frame 2 (p.value == 1 after frame 1 submitted) -> rotates 0 -> 1, no wait (overlaps frame 1).
    assert_eq!(ring.begin_present(1), (1, 0, Some(0)));

    // Frame 3 (p.value == 2 after frame 2 submitted) -> rotates 1 -> 0, waits only for frame 1 (N-2).
    assert_eq!(ring.begin_present(2), (0, 1, Some(1)));
    // Retry on timeout (p.value still 2) stays on slot 0 without rotating again.
    assert_eq!(ring.begin_present(2), (0, 1, None));
    ring.mark_slot_reusable(0);
    assert_eq!(ring.begin_present(2), (0, 0, None));

    // Frame 4 (p.value == 3 after frame 3 submitted) -> rotates 0 -> 1, waits only for frame 2 (N-2).
    assert_eq!(ring.begin_present(3), (1, 2, Some(0)));
    ring.mark_slot_reusable(1);

    // Drain after frame 4 submitted (e.g. UCL_FRAME_DUMP / ResizeBuffers) clears all slots.
    ring.mark_all_drained(4);
    assert_eq!(ring.begin_present(4), (1, 0, None));
    assert_eq!(ring.begin_present(5), (0, 0, Some(1)));

    // 1-slot sync mode waits on every previous frame N-1 without rotating.
    let mut sync = PresentRing::new(1);
    assert_eq!(sync.begin_present(0), (0, 0, None));
    assert_eq!(sync.begin_present(1), (0, 1, None));
    sync.mark_slot_reusable(0);
    assert_eq!(sync.begin_present(2), (0, 2, None));
}

#[test]
fn frame_rate_uses_frame_and_time_deltas() {
    let start = Instant::now();
    let mut rate = FrameRate::new(start, 1_000);
    assert_eq!(
        rate.sample(start + Duration::from_millis(1_500), 1_030),
        20.0
    );
    assert_eq!(
        rate.sample(start + Duration::from_millis(2_750), 1_080),
        40.0
    );
}

#[test]
fn frame_rate_waits_for_a_full_sample() {
    let start = Instant::now();
    let mut rate = FrameRate::new(start, 0);
    assert_eq!(rate.sample(start, 0), 0.0);
    assert_eq!(rate.sample(start + Duration::from_millis(500), 15), 0.0);
    assert_eq!(rate.sample(start + Duration::from_secs(1), 30), 30.0);
    assert_eq!(rate.sample(start + Duration::from_millis(1_500), 35), 30.0);
    assert_eq!(rate.sample(start + Duration::from_secs(2), 40), 10.0);
}

#[test]
fn frame_rate_reports_stalls_and_recovery() {
    let start = Instant::now();
    let mut rate = FrameRate::new(start, 0);
    assert_eq!(rate.sample(start + Duration::from_secs(1), 60), 60.0);
    assert_eq!(rate.sample(start + Duration::from_secs(2), 60), 0.0);
    assert_eq!(rate.sample(start + Duration::from_secs(4), 70), 5.0);
}

// UCL_WINDOW_POS is process-global; one test covers all modes in sequence.
#[test]
fn window_position_modes() {
    unsafe {
        std::env::remove_var("UCL_WINDOW_POS");
        assert_eq!(window_position("auto", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
        assert_eq!(window_position("", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
        assert_eq!(window_position("nonsense", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));
        assert_eq!(window_position("12,abc", 1280, 720), (CW_USEDEFAULT, CW_USEDEFAULT));

        let (cx, cy) = window_position("center", 1280, 720);
        if cx != CW_USEDEFAULT {
            // centered on the primary work area: inside it, and not off its left/top
            let mi = {
                let mon = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
                let mut mi = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
                assert!(GetMonitorInfoW(mon, &mut mi).as_bool());
                mi
            };
            assert!(cx >= mi.rcWork.left && cy >= mi.rcWork.top);
            assert!(cx + 1280 <= mi.rcWork.right || mi.rcWork.right - mi.rcWork.left < 1280);
        }

        // a position far outside every monitor clamps into the nearest work area
        let (x, y) = window_position("100000,100000", 1280, 720);
        let mon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTONEAREST);
        assert!(!mon.is_invalid());

        // the env override wins over the setting
        std::env::set_var("UCL_WINDOW_POS", "center");
        assert_eq!(window_position("auto", 1280, 720), window_position("center", 1280, 720));
        std::env::remove_var("UCL_WINDOW_POS");
    }
}

#[test]
fn parse_present_planes_and_uv_rects() {
    let mut rect0 = [160i32, 90, 800, 450];
    let mut res0: usize = 0x1111_0000;
    let mut res1: usize = 0x2222_0000;
    let mut buf = [0u8; 2 * PLANE_STRIDE];
    let write_u64 = |b: &mut [u8], off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());
    write_u64(&mut buf, 0x08, 1);
    write_u64(&mut buf, 0x10, (&mut res0 as *mut usize) as u64);
    write_u64(&mut buf, 0x18, rect0.as_mut_ptr() as u64);
    write_u64(&mut buf, PLANE_STRIDE + 0x08, 1);
    write_u64(&mut buf, PLANE_STRIDE + 0x10, (&mut res1 as *mut usize) as u64);
    write_u64(&mut buf, PLANE_STRIDE + 0x18, 0);

    let got = unsafe { extract_planes(2, buf.as_ptr()) };
    assert_eq!(got, vec![(res0, Some(rect0)), (res1, None)]);
    assert_eq!(source_uv_rect(got[0].1, 1600, 900), [0.1, 0.1, 0.5, 0.5]);
    assert_eq!(source_uv_rect(got[1].1, 3840, 2160), [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(source_uv_rect(Some([0, 0, 4000, 900]), 1920, 1080), [0.0, 0.0, 1.0, 1.0]);
    let big = vec![0u8; (MAX_PLANES + 2) * PLANE_STRIDE];
    let cap = MAX_PLANES * (PLANE_STRIDE / 8);
    assert_eq!(unsafe { raw_plane_words((MAX_PLANES + 2) as u32, big.as_ptr()) }.len(), cap);
    assert_eq!(unsafe { raw_plane_words(u32::MAX, big.as_ptr()) }.len(), cap);
}

#[test]
fn wine_gdi_updates_suppressed_only_after_swapchain_or_present() {
    assert!(!suppress_gdi_updates(false, 0, false));
    assert!(!suppress_gdi_updates(true, 0, false));
    assert!(!suppress_gdi_updates(false, 5, false));
    assert!(!suppress_gdi_updates(true, 5, false));

    assert!(!suppress_gdi_updates(false, 0, true));
    assert!(suppress_gdi_updates(true, 0, true));
    assert!(suppress_gdi_updates(false, 1, true));
    assert!(suppress_gdi_updates(true, 10, true));
}

#[test]
fn begin_queue_retirement_ignores_untracked_raw_without_deref() {
    // Must check `QUEUES` before touching `raw`'s vtable so a transient Release(1) on an
    // untracked or already-swept queue never dereferences a freed COM pointer.
    assert!(unsafe { begin_queue_retirement(0x10) }.is_none());
}

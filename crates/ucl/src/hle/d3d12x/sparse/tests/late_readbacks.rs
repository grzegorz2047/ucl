use super::*;

struct BeforeLateReadbackHookGuard;

impl Drop for BeforeLateReadbackHookGuard {
    fn drop(&mut self) {
        BEFORE_LATE_READBACK_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

fn set_before_late_readback_hook<F: FnMut() + 'static>(f: F) -> BeforeLateReadbackHookGuard {
    BEFORE_LATE_READBACK_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(f));
    });
    BeforeLateReadbackHookGuard
}

/// A view unmapped at `U`, Q1 prepared at `>= U`, then Q2 gives `w` a reused pool tile:
/// Q1's after-execute stage must skip the copy (`early_copy_view == 1`) while Q2 emits one.
#[test]
fn readback_skips_reused_tile_after_view_unmap() {
    unsafe {
        let Some(mut v) = Views::new(8) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake();
        let (w, c) = (v.w, v.c);
        v.commit(0, 2);
        v.write(0, 2, 303);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Prime a reusable cooled pool tile by mapping and freeing a sibling tile on a helper,
        // or simply let `take_tile` reuse a tile from the pool heap; first unmap `w`'s view at U.
        let _ = v.insert_live_view(w, c);
        v.s.drop_mirror(w);
        assert_eq!(v.s.flush_views(), 1);
        let u_val = v.s.value;
        assert!(u_val > 0);

        // Q1 prepares at `>= U` while `w` has no pool tile.
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        let q1_val = v.s.waited.get(&(q1.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q1_val >= u_val, "Q1 must have waited at >= U ({q1_val} < {u_val})");
        assert!(!v.s.mapped.contains_key(&w));

        // Q2 gives `w` a pool tile and submits.
        v.s.link_mirror(w, c);
        assert!(v.s.new_mirror(w, c, 0, MirrorForce::Asked));
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        let q2_val = v.s.waited.get(&(q2.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q2_val > q1_val);

        // Q1's after-execute must skip `w` (`early_copy_view == 1`) even though `q1_val >= U`.
        v.s.after_execute(&q1, &[(w, 256)], &[]);
        let q1_batches = v.s.readbacks.lock().unwrap().rb_jobs.len();
        if q1_batches > 0 {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
        }
        assert_eq!(q1_batches, 0, "Q1 must not copy from a pool tile installed after view unmap U");
        assert_eq!((v.s.counts.early_copy_view, v.s.counts.early_copy_own), (1, 0));

        // Q2 waited behind the new pool tile, so its after-execute emits a batch.
        v.s.after_execute(&q2, &[(w, 256)], &[]);
        assert_eq!(v.s.readbacks.lock().unwrap().rb_jobs.len(), 1);
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().rb_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Helper: enqueue a 256-byte GPU fill of `fill_byte` into `buf` at `dst_off` on `queue`
/// without waiting (caller controls fences/gates).
unsafe fn enqueue_gpu_fill_256(
    dev: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    buf: &ID3D12Resource,
    dst_off: u64,
    fill_byte: u8,
) -> (ID3D12Resource, ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    let mut up_d = buffer_desc(256);
    up_d.Flags = D3D12_RESOURCE_FLAG_NONE;
    let mut up: Option<ID3D12Resource> = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &up_d,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        None,
        &mut up,
    )
    .expect("upload buf");
    let up = up.expect("upload buf");
    let mut up_ptr = std::ptr::null_mut();
    up.Map(0, None, Some(&mut up_ptr)).expect("map");
    std::ptr::write_bytes(up_ptr as *mut u8, fill_byte, 256);
    up.Unmap(0, None);
    let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
    let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
    list.CopyBufferRegion(buf, dst_off, &up, 0, 256);
    list.Close().expect("close");
    let cmd: ID3D12CommandList = list.cast().expect("cmd");
    super::super::super::real::native_queue_execute(queue, &cmd);
    (up, alloc, list)
}

/// A late synchronous pool readback inside `land_finished_readbacks` must keep both
/// `RB_PENDING` and `rq.landing` non-zero until `readback_ranges` and its deferred `gpu_wrote`
/// notices finish, so a concurrent `settle_readbacks_with` waits for the landed CPU bytes.
#[test]
fn late_pool_readback_keeps_pending_and_landing_until_cpu_bytes_land() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    unsafe {
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 1);
        let (w0, c0) = (v.w, v.c);
        std::ptr::write_bytes(c0 as *mut u8, 0x11, TILE);
        super::super::super::title_textures::forget_known_in(c0, TILE);

        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
        let q2_raw = q2.as_raw() as usize;

        let _ = v.insert_live_view(w0, c0);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        let q1_gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("q1 gate");
        let _unblock = SignalOnDrop(q1_gate.clone(), 1);
        q1.Wait(&q1_gate, 1).expect("gate q1");
        let _q1_fill = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, 0x100, 0x77);
        v.s.after_execute(&q1, &[(w0 + 0x100, 256)], &[]);

        // Replace the live view with pool tile P so Q1's fill lands in P and triggers the late
        // synchronous readback path on landing.
        note_imm_tiles(w0 + 0x40, 8);
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert!(v.s.mapped.contains_key(&w0));
        assert!(v.s.wait_for(v.s.value));

        // Release Q1 and wait until its ImmJob fence completes before moving `State` into the mutex.
        q1_gate.Signal(1).expect("release q1");
        let t0 = Instant::now();
        loop {
            let done = {
                let rq = v.s.readbacks.lock().unwrap();
                rq.imm_jobs
                    .front()
                    .is_some_and(|j| super::super::super::real::fence_completed(&j.fence) >= j.value)
            };
            if done {
                break;
            }
            assert!(t0.elapsed() < Duration::from_secs(5), "Q1 fence did not complete");
            std::thread::sleep(Duration::from_millis(1));
        }

        let rb = Arc::clone(&v.s.readbacks);
        // Keep the `Views` allocations alive on this stack while `State` lives in `state_lock`.
        let mut s = new_state(&v.dev, Vec::new()).expect("placeholder");
        std::mem::swap(&mut v.s, &mut s);
        let state_lock = Arc::new(Mutex::new(Some(s)));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let state_a = Arc::clone(&state_lock);
        let rb_a = Arc::clone(&rb);
        let thread_a = std::thread::spawn(move || {
            let mut entered_tx = Some(entered_tx);
            let mut release_rx = Some(release_rx);
            let rb_hook = Arc::clone(&rb_a);
            let _hook = set_before_late_readback_hook(move || {
                assert!(
                    RB_PENDING.load(Ordering::Acquire) >= 1,
                    "RB_PENDING must stay non-zero until late pool readback finishes"
                );
                assert_eq!(
                    rb_hook.lock().unwrap().landing,
                    1,
                    "rq.landing must stay 1 until late pool readback finishes"
                );
                assert!(
                    wait_and_check_ready(&rb_hook, Drain::TitleDone, 0, None) == ReadyCheck::LandNow,
                    "wait_and_check_ready must still report LandNow before late pool readback completes"
                );
                if let Some(tx) = entered_tx.take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = release_rx.take() {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
            });
            assert!(settle_readbacks_with(&state_a, &rb_a, Drain::TitleDone, 2000, None));
        });

        entered_rx.recv_timeout(Duration::from_secs(5)).expect("thread A did not reach late readback hook");

        let state_b = Arc::clone(&state_lock);
        let rb_b = Arc::clone(&rb);
        let (b_tx, b_rx) = mpsc::channel();
        let thread_b = std::thread::spawn(move || {
            let ok = settle_readbacks_with(&state_b, &rb_b, Drain::TitleDone, 2000, None);
            let mut seen = [0u8; 64];
            std::ptr::copy_nonoverlapping((c0 + 0x100) as *const u8, seen.as_mut_ptr(), 64);
            let _ = b_tx.send((ok, seen));
        });

        assert!(
            b_rx.recv_timeout(Duration::from_millis(80)).is_err(),
            "concurrent settler returned before late pool readback landed CPU bytes"
        );

        let _ = release_tx.send(());
        thread_a.join().unwrap();
        let (b_ok, seen) = b_rx.recv_timeout(Duration::from_secs(5)).expect("thread B did not complete");
        thread_b.join().unwrap();

        assert!(b_ok);
        assert_eq!(seen, [0x77u8; 64], "concurrent settler must observe landed CPU bytes upon return");
        assert_eq!(rb.lock().unwrap().landing, 0);
        assert_eq!(
            super::super::super::title_textures::known_in(c0, TILE),
            vec![(c0 + 0x100, 256)],
            "deferred gpu_wrote notice must arrive after late pool readback"
        );

        // Swap `State` back into `v` before `Views::drop` tears down the mappings.
        let real_state = state_lock.lock().unwrap().take().unwrap();
        v.s = real_state;
        super::super::super::title_textures::forget_known_in(c0, TILE);
        forget_imm_tiles(w0, TILE);
        super::super::super::queue_submit::release(q2_raw, || 0);
    }
}

/// Late synchronous pool readback drops bytes when the tile was relinked to another page
/// (whether after or before `after_execute`) and preserves them across a whole-page move.
#[test]
fn late_pool_readback_drops_bytes_on_relink_and_keeps_whole_move() {
    use std::time::{Duration, Instant};

    unsafe {
        let Some(mut v) = Views::new(8) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 6);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
        let q2_raw = q2.as_raw() as usize;

        // (1) Relink AFTER Q1's `after_execute`: Q1's fill into the pool tile must NOT land
        // into the new page `c1`, and `late_pool_dropped_epoch` must increment.
        let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
        std::ptr::write_bytes(c0 as *mut u8, 0x11, TILE);
        std::ptr::write_bytes(c1 as *mut u8, 0x22, TILE);
        let _ = v.insert_live_view(w0, c0);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        let gate1: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate1");
        let _unblock1 = SignalOnDrop(gate1.clone(), 1);
        q1.Wait(&gate1, 1).expect("gate q1 #1");
        let _fill1 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, 0x100, 0x77);
        v.s.after_execute(&q1, &[(w0 + 0x100, 256)], &[]);

        // Relink `w0 -> c1` (new epoch) and force a pool tile for `w0` on Q2.
        v.s.unlink_kept(w0);
        v.s.link_mirror(w0, c1);
        note_imm_tiles(w0 + 0x40, 8);
        let _ = v.s.before_execute_on(&q2, &[c1], PAGE);
        assert!(v.s.mapped.contains_key(&w0));
        assert!(v.s.wait_for(v.s.value));

        gate1.Signal(1).expect("release gate1");
        let t0 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c1 as *const u8, TILE).iter().all(|&b| b == 0x22),
            "relinked page c1 must not receive older submission's late pool bytes"
        );
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.late_pool_dropped_epoch, 1);
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.late_pool_readback, 0);
        forget_imm_tiles(w0, TILE);

        // (2) Relink BETWEEN Q1's `before_execute` and `after_execute`: `ran_link_epoch`
        // captured at `before_execute` is older than `w1`'s new epoch, so `c3` stays intact.
        let (w1, c2, c3) = (v.w + TILE, v.c + 2 * TILE, v.c + 3 * TILE);
        std::ptr::write_bytes(c2 as *mut u8, 0x33, TILE);
        std::ptr::write_bytes(c3 as *mut u8, 0x44, TILE);
        let _ = v.insert_live_view(w1, c2);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        let gate2: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate2");
        let _unblock2 = SignalOnDrop(gate2.clone(), 1);
        q1.Wait(&gate2, 1).expect("gate q1 #2");
        let _fill2 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, (TILE + 0x100) as u64, 0x88);

        // Relink `w1 -> c3` and materialize a pool tile BEFORE Q1's `after_execute` runs.
        v.s.unlink_kept(w1);
        v.s.link_mirror(w1, c3);
        note_imm_tiles(w1 + 0x40, 8);
        let _ = v.s.before_execute_on(&q2, &[c3], PAGE);
        assert!(v.s.mapped.contains_key(&w1));
        assert!(v.s.wait_for(v.s.value));

        v.s.after_execute(&q1, &[(w1 + 0x100, 256)], &[]);
        gate2.Signal(1).expect("release gate2");
        let t1 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t1.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c3 as *const u8, TILE).iter().all(|&b| b == 0x44),
            "relink between before_execute and after_execute must not leak bytes into c3"
        );
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.late_pool_readback, 0);
        forget_imm_tiles(w1, TILE);

        // (3) Whole-page move (`retarget(..., true)`) preserves `mirror_link_epoch[w2]`, so
        // Q1's late pool readback still lands into the moved page `c5`.
        let (w2, c4, c5) = (v.w + 2 * TILE, v.c + 4 * TILE, v.c + 5 * TILE);
        std::ptr::write_bytes(c4 as *mut u8, 0x55, TILE);
        std::ptr::write_bytes(c5 as *mut u8, 0x55, TILE);
        let _ = v.insert_live_view(w2, c4);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        let gate3: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate3");
        let _unblock3 = SignalOnDrop(gate3.clone(), 1);
        q1.Wait(&gate3, 1).expect("gate q1 #3");
        let _fill3 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, (2 * TILE + 0x100) as u64, 0x99);
        v.s.after_execute(&q1, &[(w2 + 0x100, 256)], &[]);

        v.s.retarget(w2, c4, c5, true);
        note_imm_tiles(w2 + 0x40, 8);
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert!(v.s.mapped.contains_key(&w2));
        assert!(v.s.wait_for(v.s.value));

        gate3.Signal(1).expect("release gate3");
        let t2 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t2.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts((c5 + 0x100) as *const u8, 256).iter().all(|&b| b == 0x99),
            "whole-page move must still receive Q1's late pool bytes in c5"
        );
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.late_pool_readback, 1);

        forget_imm_tiles(w2, TILE);
        super::super::super::title_textures::forget_known_in(v.c, 6 * TILE);
        super::super::super::queue_submit::release(q2_raw, || 0);
    }
}

/// Remapping a window tile to a new CPU page while an older tracked GPU write is still in
/// flight (before `after_execute`, while publishing an async readback plan, or queued in
/// `imm_jobs`) refuses a direct page view so the older GPU write cannot overwrite the new CPU
/// page; once the older write has landed, showing a new-epoch view over an older `gone` batch
/// is allowed and counted in `shown_over_older_gone`.
#[test]
fn relink_refuses_direct_view_while_older_tracked_write_is_in_flight() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    unsafe {
        let Some(mut v) = Views::new(10) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let _ctrl = v.attach_fake_gpu();
        v.commit(0, 9);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");
        let q2_raw = q2.as_raw() as usize;

        // (1) Pre-after-execute gap: Q1 prepared with tracked writes (holding `TrackedWriteGuard`),
        // executed behind a gate, and has NOT entered `after_execute` yet.
        let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
        std::ptr::write_bytes(c0 as *mut u8, 0x11, TILE);
        std::ptr::write_bytes(c1 as *mut u8, 0x22, TILE);
        let _ = v.insert_live_view(w0, c0);
        let (_, guard1) = v.s.before_execute_on_tracked(&q1, &[], PAGE, &[(w0 + 0x100, 256)]);
        assert!(guard1.is_some());

        let gate1: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate1");
        let _unblock1 = SignalOnDrop(gate1.clone(), 1);
        q1.Wait(&gate1, 1).expect("gate q1 #1");
        let _fill1 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, 0x100, 0xAA);

        // Q2 relinks `w0 -> c1` before Q1 enters `after_execute`.
        v.s.unlink_kept(w0);
        v.s.link_mirror(w0, c1);
        let _ = v.s.before_execute_on(&q2, &[c1], PAGE);
        assert!(
            !v.s.page_views.as_ref().unwrap().live.contains_key(&w0),
            "pre-after-execute tracked write must refuse a direct view on relinked tile"
        );
        assert!(v.s.mapped.contains_key(&w0), "refused relinked tile must fall back to a pool tile");
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_tracked_write, 1);

        v.s.after_execute(&q1, &[(w0 + 0x100, 256)], &[]);
        drop(guard1);
        gate1.Signal(1).expect("release gate1");
        let t0 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c1 as *const u8, TILE).iter().all(|&b| b == 0x22),
            "c1 must remain untouched after Q1 finishes"
        );

        // (2) Prepare-to-publish gap: Q1 has prepared an `AsyncReadbackPlan` and dropped its
        // Stage 1 `TrackedWriteGuard`, pausing in `submit_async_readback_inner` before pushing
        // `imm_jobs` so only `SubmittingGuard` covers the tile.
        let (w1, c2, c3) = (v.w + TILE, v.c + 2 * TILE, v.c + 3 * TILE);
        std::ptr::write_bytes(c2 as *mut u8, 0x33, TILE);
        std::ptr::write_bytes(c3 as *mut u8, 0x44, TILE);
        let _ = v.insert_live_view(w1, c2);
        let (_, guard2) = v.s.before_execute_on_tracked(&q1, &[], PAGE, &[(w1 + 0x100, 256)]);
        assert!(guard2.is_some());

        let gate2: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate2");
        let _unblock2 = SignalOnDrop(gate2.clone(), 1);
        q1.Wait(&gate2, 1).expect("gate q1 #2");
        let _fill2 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, (TILE + 0x100) as u64, 0xBB);

        let q1_raw = q1.as_raw() as usize;
        let ran_behind = v.s.waited.get(&q1_raw).copied().unwrap_or(0);
        let ran_epoch = v.s.waited_link_epoch.get(&q1_raw).copied().unwrap_or(0);
        let (plan, excess) = v.s.prepare_after_execute(&q1, &[(w1 + 0x100, 256)], &[], ran_behind, ran_epoch);
        drop(excess);
        let plan = plan.expect("async readback plan");
        drop(guard2); // Only `SubmittingGuard` inside `plan` remains active now.

        let (in_pub_tx, in_pub_rx) = mpsc::channel();
        let (resume_pub_tx, resume_pub_rx) = mpsc::channel();
        let q1_pub = q1.clone();
        let publisher = std::thread::spawn(move || {
            let hook = |_fence: &ID3D12Fence, _val: u64| {
                let _ = in_pub_tx.send(());
                let _ = resume_pub_rx.recv_timeout(Duration::from_secs(5));
            };
            submit_async_readback_inner(&q1_pub, plan, Some(&hook));
        });
        in_pub_rx.recv_timeout(Duration::from_secs(5)).expect("publisher did not reach before_publish hook");

        v.s.unlink_kept(w1);
        v.s.link_mirror(w1, c3);
        let _ = v.s.before_execute_on(&q2, &[c3], PAGE);
        assert!(
            !v.s.page_views.as_ref().unwrap().live.contains_key(&w1),
            "publishing tracked write must refuse a direct view on relinked tile"
        );
        assert!(v.s.mapped.contains_key(&w1), "refused relinked tile must fall back to a pool tile");
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_tracked_write, 2);

        let _ = resume_pub_tx.send(());
        publisher.join().unwrap();
        gate2.Signal(1).expect("release gate2");
        let t1 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t1.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c3 as *const u8, TILE).iter().all(|&b| b == 0x44),
            "c3 must remain untouched after Q1 finishes"
        );

        // (3) Published `ImmJob` window: Q1 has already published its `ImmJob` while gated,
        // and Q2 unmaps and remaps `w2 -> c5`.
        let (w2, c4, c5) = (v.w + 2 * TILE, v.c + 4 * TILE, v.c + 5 * TILE);
        std::ptr::write_bytes(c4 as *mut u8, 0x55, TILE);
        std::ptr::write_bytes(c5 as *mut u8, 0x66, TILE);
        let _ = v.insert_live_view(w2, c4);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);

        let gate3: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("gate3");
        let _unblock3 = SignalOnDrop(gate3.clone(), 1);
        q1.Wait(&gate3, 1).expect("gate q1 #3");
        let _fill3 = enqueue_gpu_fill_256(&v.dev, &q1, &v.buf, (2 * TILE + 0x100) as u64, 0xCC);
        v.s.after_execute(&q1, &[(w2 + 0x100, 256)], &[]);
        assert_eq!(v.s.readbacks.lock().unwrap().imm_jobs.len(), 1);

        v.s.unlink_kept(w2);
        v.s.link_mirror(w2, c5);
        let _ = v.s.before_execute_on(&q2, &[c5], PAGE);
        assert!(
            !v.s.page_views.as_ref().unwrap().live.contains_key(&w2),
            "published ImmJob must refuse a direct view on relinked tile"
        );
        assert!(v.s.mapped.contains_key(&w2));
        assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_tracked_write, 3);

        gate3.Signal(1).expect("release gate3");
        let t2 = Instant::now();
        while !v.s.readbacks.lock().unwrap().imm_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t2.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            std::slice::from_raw_parts(c5 as *const u8, TILE).iter().all(|&b| b == 0x66),
            "c5 must remain untouched after Q1 finishes"
        );

        // (4) Once no older tracked write is in flight, remapping `w3` over an older different-
        // epoch batch still in `gone` succeeds as a direct view and counts `shown_over_older_gone`.
        let (w3, c6, c7) = (v.w + 3 * TILE, v.c + 6 * TILE, v.c + 7 * TILE);
        std::ptr::write_bytes(c6 as *mut u8, 0x71, TILE);
        std::ptr::write_bytes(c7 as *mut u8, 0x72, TILE);
        let _ = v.insert_live_view(w3, c6);
        let ep_old = v.s.mirror_link_epoch[&w3];
        v.s.unlink_kept(w3);
        assert_eq!(v.s.flush_views(), 1);
        assert!(
            v.s.page_views
                .as_ref()
                .unwrap()
                .gone
                .back()
                .is_some_and(|b| b.views.iter().any(|(gw, view)| *gw == w3 && view.c == c6 && view.epoch == ep_old))
        );
        v.s.link_mirror(w3, c7);
        let _ = v.s.before_execute_on(&q2, &[c7], PAGE);
        let pv = v.s.page_views.as_ref().unwrap();
        assert!(pv.live.contains_key(&w3), "new-epoch remap with no older tracked write must show directly");
        assert_eq!(pv.counts.shown_over_older_gone, 1);

        // (5) The same with `UCL_VIEW_WAIT_OLDER=1`: the tile gets memory of its own instead.
        let (w4, c8) = (v.w + 4 * TILE, v.c + 8 * TILE);
        std::ptr::write_bytes(c8 as *mut u8, 0x73, TILE);
        v.s.page_views.as_mut().unwrap().wait_older = true;
        let _ = v.insert_live_view(w4, c6);
        v.s.unlink_kept(w4);
        assert_eq!(v.s.flush_views(), 1);
        v.s.link_mirror(w4, c8);
        let _ = v.s.before_execute_on(&q2, &[c8], PAGE);
        let pv = v.s.page_views.as_ref().unwrap();
        assert!(!pv.live.contains_key(&w4), "no view while the older one may be in use");
        assert_eq!(pv.counts.shown_over_older_gone, 1);
        assert!(v.s.mapped.contains_key(&w4) || pv.again.contains(&w4), "the tile is not forgotten");

        super::super::super::title_textures::forget_known_in(v.c, 9 * TILE);
        super::super::super::queue_submit::release(q2_raw, || 0);
    }
}

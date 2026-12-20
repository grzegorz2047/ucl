use super::*;

/// Q1 prepares while GPU-view tile `w` is linked and refused (`NO_TILES`), then tiles are
/// allowed and Q2's submit allocates `w`'s pool tile. Q1's after-execute stage must not emit
/// a readback batch for `w`, whereas Q2's after-execute stage must emit one.
#[test]
fn readback_skips_refused_view_tile_created_after_queue_wait() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let w = v.w;
        v.commit(0, 2);
        v.write(0, 2, 101);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Give Q1 an initial non-zero sparse wait on a sibling tile.
        v.s.asks.push(w + TILE);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        assert!(v.s.mapped.contains_key(&(w + TILE)));

        // Refuse tile allocation for `w` while Q1 submits; `w` is linked and in `refused`.
        {
            let _no_tiles = NoTilesGuard::on();
            v.s.asks.push(w);
            let _ = v.s.before_execute_on(&q1, &[], PAGE);
        }
        assert!(v.s.mirror_src.contains_key(&w) && v.s.refused.contains(&w) && !v.s.mapped.contains_key(&w));
        let q1_val = v.s.waited.get(&(q1.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q1_val > 0);

        // Tiles are allowed again: Q2's submit creates and fills `w`'s pool tile.
        v.s.no_memory = None;
        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        assert!(v.s.mapped.contains_key(&w));
        let q2_val = v.s.waited.get(&(q2.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q2_val > q1_val);

        // Q1 never waited past `w`'s tile creation, so its after-execute stage emits no batch.
        v.s.after_execute(&q1, &[(w, 256)], &[]);
        let q1_batches = v.s.readbacks.lock().unwrap().rb_jobs.len();
        if q1_batches > 0 {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
        }
        assert_eq!(q1_batches, 0, "Q1 emitted a readback batch for a refused view tile created after Q1's wait");
        assert_eq!((v.s.counts.early_copy_view, v.s.counts.early_copy_own), (1, 0), "expected GPU-view early copy counter to increment");

        // With Q2's wait value, the after-execute stage emits a readback batch as expected.
        v.s.after_execute(&q2, &[(w, 256)], &[]);
        let q2_batches = v.s.readbacks.lock().unwrap().rb_jobs.len();
        assert_eq!(q2_batches, 1, "Q2 should emit a readback batch for a tile it waited behind");
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().rb_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "Q2 readback did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Q1 prepares while `w` shows `c0` with pool tile P, then P is parked and taken back at `w`
/// for `c1` and Q2 submits the clear/fill. Q1's after-execute stage must not emit a batch
/// (which would copy `c0`'s old bytes into `c1`), while Q2's does.
#[test]
fn readback_skips_parked_view_tile_reused_for_other_cpu_after_queue_wait() {
    unsafe {
        let Some(mut v) = Views::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if v.s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c0, c1) = (v.w, v.c, v.c + TILE);
        v.commit(0, 2);
        v.write(0, 1, 201);
        v.write(1, 1, 202);
        let q1 = v.title.clone();
        let q2: ID3D12CommandQueue = v.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        v.s.asks.push(w);
        let _ = v.s.before_execute_on(&q1, &[], PAGE);
        let pool_p = v.s.mapped[&w].pool;
        let q1_val = v.s.waited.get(&(q1.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q1_val > 0);

        // Park P and take it back at `w` for `c1`.
        v.s.drop_mirror(w);
        assert_eq!(v.s.parked.get(&w), Some(&pool_p));
        v.s.link_mirror(w, c1);
        assert!(v.s.new_mirror(w, c1, 0, MirrorForce::Asked));
        assert_eq!(v.s.mapped[&w].pool, pool_p, "expected parked pool tile P to be reused");
        assert_eq!(v.s.mapped[&w].src, c1);

        let _ = v.s.before_execute_on(&q2, &[], PAGE);
        let q2_val = v.s.waited.get(&(q2.as_raw() as usize)).copied().unwrap_or(0);
        assert!(q2_val > q1_val);

        // Q1's after-execute stage must skip `w` so `c0` bytes cannot land in `c1`.
        v.s.after_execute(&q1, &[(w, 256)], &[]);
        let q1_batches = v.s.readbacks.lock().unwrap().rb_jobs.len();
        if q1_batches > 0 {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
        }
        assert_eq!(q1_batches, 0, "Q1 emitted a readback batch for a parked tile reused for another CPU tile");
        assert_eq!((v.s.counts.early_copy_view, v.s.counts.early_copy_own), (1, 0), "expected GPU-view early copy counter to increment");

        // Q2 waited behind the clear/fill for `c1`, so its after-execute stage emits a batch.
        v.s.after_execute(&q2, &[(w, 256)], &[]);
        let q2_batches = v.s.readbacks.lock().unwrap().rb_jobs.len();
        assert_eq!(q2_batches, 1, "Q2 should emit a readback batch for the reused tile");
        let t0 = std::time::Instant::now();
        while !v.s.readbacks.lock().unwrap().rb_jobs.is_empty() {
            let _ = v.s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "Q2 readback did not finish");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let _ = c0;
    }
}

/// Thread A holds Q's submit lease after preparing at an earlier fence value while `w` was
/// refused. Thread B prepares on Q, gives `w` a tile, reserves a higher `waited[q]`, and
/// blocks on Q's lease before its native Wait can run. A's after-execute stage must read
/// `RAN_BEHIND` (not `waited[q]`) and copy nothing of `w`.
#[test]
fn readback_uses_ran_behind_while_peer_wait_is_blocked_on_lease() {
    unsafe {
        let Some(iv) = IsolatedViews::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if iv.state.lock().unwrap().as_ref().unwrap().rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let w = iv.w;
        iv.commit(0, 2);
        iv.write(0, 2, 301);
        let q = iv.title.clone();
        let q_raw = q.as_raw() as usize;

        let run_before = |state_lock: &Mutex<Option<State>>, queue: &ID3D12CommandQueue| {
            let t_entry = std::time::Instant::now();
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let out = before_execute_locked(state_lock, queue, &[], PAGE, q_raw, t_entry, None, &mut look, &mut uploads, &mut timing);
            let _ = timing.finish();
            drop(uploads.take());
            out
        };

        // Give Q an initial wait on sibling tile `w + TILE`, then prepare A with `w` refused.
        iv.state.lock().unwrap().as_mut().unwrap().asks.push(w + TILE);
        assert_eq!(run_before(&iv.state, &q), PreparationOutcome::Ready);
        {
            let _no_tiles = NoTilesGuard::on();
            iv.state.lock().unwrap().as_mut().unwrap().asks.push(w);
            assert_eq!(run_before(&iv.state, &q), PreparationOutcome::Ready);
        }
        let (refused_w, mapped_w, v_a) = {
            let mut g = iv.state.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.no_memory = None;
            (s.refused.contains(&w), s.mapped.contains_key(&w), s.waited.get(&q_raw).copied().unwrap_or(0))
        };
        assert!(refused_w && !mapped_w);
        assert!(v_a > 0);

        // Thread A holds Q's submit lease while thread B creates `w`'s tile, raises
        // `waited[q]`, and blocks on Q's lease before its native Wait can be enqueued.
        let (b_reserved, a_batches, b_handle) = super::super::super::queue_submit::with(q_raw, || {
            let state_b = Arc::clone(&iv.state);
            let q_b = SendQueue(q.clone());
            let b = std::thread::spawn(move || {
                let q_b = q_b;
                let t_entry = std::time::Instant::now();
                let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
                let mut look = None;
                let out = before_execute_locked(&state_b, &q_b.0, &[], PAGE, q_raw, t_entry, None, &mut look, &mut uploads, &mut timing);
                let _ = timing.finish();
                drop(uploads.take());
                out
            });

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut reserved = false;
            while std::time::Instant::now() < deadline {
                if let Ok(g) = iv.state.try_lock() {
                    if let Some(s) = g.as_ref() {
                        if s.mapped.contains_key(&w) && s.waited.get(&q_raw).copied().unwrap_or(0) > v_a {
                            reserved = true;
                            break;
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }

            // While A still holds Q's lease and B's higher Wait is NOT in Q yet, A's
            // readback must see only `v_a` and skip `w`.
            if reserved {
                readback_after_execute_with(&iv.state, &q, &[(w, 256)], &[]);
            }
            let batches = iv.rb.lock().unwrap().rb_jobs.len();
            (reserved, batches, b)
        });

        let b_outcome = b_handle.join().expect("thread B panicked");
        if a_batches > 0 {
            let t0 = std::time::Instant::now();
            while !iv.rb.lock().unwrap().rb_jobs.is_empty() && t0.elapsed() < std::time::Duration::from_secs(5) {
                let _ = settle_readbacks_with(&iv.state, &iv.rb, Drain::TitleDone, 2000, None);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert!(b_reserved, "thread B did not allocate w and advance waited[q] within 5 s");
        assert_eq!(b_outcome, PreparationOutcome::Ready);
        assert_eq!(a_batches, 0, "A copied w while B's wait was still blocked on Q's lease");
        let (early_view, early_own) = {
            let g = iv.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            (s.counts.early_copy_view, s.counts.early_copy_own)
        };
        assert_eq!((early_view, early_own), (1, 0), "expected early_copy_view == 1 from A's skipped copy");
    }
}

/// Thread A prepares on Q while `w` is refused (at fence value `v_a`). Before A executes,
/// thread B prepares on the SAME queue Q, creates `w`'s tile, and sends its Wait(`v_b`) into
/// Q. A then executes a GPU fill of `w` and runs its after-execute stage inside Q's lease:
/// reading `RAN_BEHIND` (`v_b`) instead of `v_a` lets the GPU fill land in `c`.
#[test]
fn readback_accepts_tile_whose_peer_wait_preceded_execute_on_same_queue() {
    unsafe {
        let Some(iv) = IsolatedViews::new(8) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        if iv.state.lock().unwrap().as_ref().unwrap().rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let (w, c) = (iv.w, iv.c);
        iv.commit(0, 2);
        std::ptr::write_bytes(c as *mut u8, 0x11, TILE);
        iv.write(1, 1, 401);
        let q = iv.title.clone();
        let q_raw = q.as_raw() as usize;

        let run_before = |state_lock: &Mutex<Option<State>>, queue: &ID3D12CommandQueue| {
            let t_entry = std::time::Instant::now();
            let (mut uploads, mut timing) = UploadGateTiming::acquire(false);
            let mut look = None;
            let out = before_execute_locked(state_lock, queue, &[], PAGE, q_raw, t_entry, None, &mut look, &mut uploads, &mut timing);
            let _ = timing.finish();
            drop(uploads.take());
            out
        };

        // A prepares while `w` is refused (and sibling `w + TILE` establishes a non-zero `v_a`).
        iv.state.lock().unwrap().as_mut().unwrap().asks.push(w + TILE);
        assert_eq!(run_before(&iv.state, &q), PreparationOutcome::Ready);
        {
            let _no_tiles = NoTilesGuard::on();
            iv.state.lock().unwrap().as_mut().unwrap().asks.push(w);
            assert_eq!(run_before(&iv.state, &q), PreparationOutcome::Ready);
        }
        let v_a = {
            let mut g = iv.state.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.no_memory = None;
            s.waited.get(&q_raw).copied().unwrap_or(0)
        };
        assert!(v_a > 0);

        // B runs on the same queue Q with tiles allowed: allocates `w` and enqueues Wait(v_b).
        assert_eq!(run_before(&iv.state, &q), PreparationOutcome::Ready);
        let (mapped_w, not_before, v_b) = {
            let g = iv.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            (
                s.mapped.contains_key(&w),
                s.mapped.get(&w).map_or(0, |e| e.not_before),
                s.waited.get(&q_raw).copied().unwrap_or(0),
            )
        };
        assert!(mapped_w, "B did not allocate w");
        assert!(v_a < not_before && not_before <= v_b, "expected v_a ({v_a}) < not_before ({not_before}) <= v_b ({v_b})");

        // Build A's GPU write into `w` (offset 0 of `iv.buf`, 256 bytes).
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(256);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        iv.dev
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut up)
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        for i in 0..64u32 {
            *(p as *mut u32).add(i as usize) = 0xBEEF_0000 | i;
        }
        let alloc: ID3D12CommandAllocator = iv.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = iv.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        list.CopyBufferRegion(&iv.buf, 0, &up, 0, 256);
        list.Close().expect("close");

        // A executes its fill and runs its after-execute stage in the same lease hold on Q.
        super::super::super::queue_submit::with(q_raw, || {
            // An adopted queue's hook would replace the isolated RAN_BEHIND entry with
            // the global sparse state's generation before our explicit after-execute.
            pc_execute(&q, &list);
            readback_after_execute_with(&iv.state, &q, &[(w, 256)], &[]);
        });

        let t0 = std::time::Instant::now();
        loop {
            if std::ptr::read_volatile(c as *const u32) == 0xBEEF_0000 {
                break;
            }
            assert!(settle_readbacks_with(&iv.state, &iv.rb, Drain::TitleDone, 2000, None));
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "A's fill of w did not land in c");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        for i in 0..64u32 {
            assert_eq!(*(c as *const u32).add(i as usize), 0xBEEF_0000 | i, "dword {i}");
        }
    }
}

/// Own sparse tiles (`src == 0`) allocated via `ensure_mapped` (both fresh and parked-reuse
/// branches) between Q1's wait and Q1's after-execute stage must be skipped with
/// `early_copy_own` incremented, both on the async readback path and on the synchronous
/// `readback_ranges_with` (`rbq = None`) fallback, while Q2's wait lets the copy run.
#[test]
fn readback_skips_own_tile_committed_or_reused_after_queue_wait_async_and_sync() {
    unsafe {
        let (base, mut s) = test_state_with_reserved(4);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        assert!(!VirtualAlloc(base as *const c_void, 4 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        if s.rbq.is_none() {
            return crate::gpu::recomp::runner::skip_test("no async readback queue");
        }
        let dev = s.dev.clone();
        let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q1");
        let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("q2");

        // Give Q1 an initial non-zero sparse wait via tile 0.
        s.ensure_mapped(base, TILE, |_| (0, 0));
        let _ = s.before_execute_on(&q1, &[], PAGE);
        assert!(s.waited[&(q1.as_raw() as usize)] > 0);

        // Part 1 (async, fresh `ensure_mapped` tile 1): committed after Q1's wait, flushed by Q2.
        let t1 = base + TILE;
        s.ensure_mapped(t1, TILE, |_| (0, 0));
        let _ = s.before_execute_on(&q2, &[], PAGE);
        assert!(s.waited[&(q1.as_raw() as usize)] < s.mapped[&t1].not_before);
        assert!(s.waited[&(q2.as_raw() as usize)] >= s.mapped[&t1].not_before);

        s.after_execute(&q1, &[(t1, 256)], &[]);
        assert_eq!(s.readbacks.lock().unwrap().rb_jobs.len(), 0, "Q1 must skip fresh own tile");
        assert_eq!((s.counts.early_copy_own, s.counts.early_copy_view), (1, 0));

        s.after_execute(&q2, &[(t1, 256)], &[]);
        assert_eq!(s.readbacks.lock().unwrap().rb_jobs.len(), 1, "Q2 should emit batch for own tile");
        let t0 = std::time::Instant::now();
        while !s.readbacks.lock().unwrap().rb_jobs.is_empty() {
            let _ = s.drain_readbacks(Drain::TitleDone);
            assert!(t0.elapsed() < std::time::Duration::from_secs(5));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Part 2 (async, parked-reuse `ensure_mapped` branch on tile 1): decommit -> parks tile 1,
        // Q1 submits at current value, then `ensure_mapped` reuses the parked tile and Q2 flushes.
        let _ = s.before_execute_on(&q1, &[], PAGE);
        let old_pool = s.mapped[&t1].pool;
        s.decommit_range(t1, TILE);
        assert_eq!(s.parked.get(&t1), Some(&old_pool));
        s.ensure_mapped(t1, TILE, |_| (0, 0));
        assert_eq!(s.mapped[&t1].pool, old_pool, "expected parked own tile reuse");
        let _ = s.before_execute_on(&q2, &[], PAGE);
        assert!(s.waited[&(q1.as_raw() as usize)] < s.mapped[&t1].not_before);

        s.after_execute(&q1, &[(t1, 256)], &[]);
        assert_eq!(s.readbacks.lock().unwrap().rb_jobs.len(), 0, "Q1 must skip reused parked own tile");
        assert_eq!(s.counts.early_copy_own, 2);

        // Part 3 (synchronous `readback_ranges_with`, `rbq = None`): tile 2 mapped + GPU-filled
        // after Q1's wait; Q1 must not copy GPU bytes into CPU, while Q2's wait copies them.
        let t2 = base + 2 * TILE;
        let _ = s.before_execute_on(&q1, &[], PAGE);
        s.ensure_mapped(t2, TILE, |_| (0, 0));
        let _ = s.before_execute_on(&q2, &[], PAGE);
        let win_res = s.windows[0].1.clone();
        write_global_res_u32(&mut s, &win_res, (2 * TILE) as u64, 0xA1B2_C3D4);
        std::ptr::write_volatile(t2 as *mut u32, 0);
        s.rbq = None;

        s.after_execute(&q1, &[(t2, 64)], &[]);
        assert_eq!(std::ptr::read_volatile(t2 as *const u32), 0, "sync fallback must skip own tile below not_before");
        assert_eq!(s.counts.early_copy_own, 3);

        s.after_execute(&q2, &[(t2, 64)], &[]);
        assert_eq!(std::ptr::read_volatile(t2 as *const u32), 0xA1B2_C3D4, "sync fallback must copy own tile at >= not_before");
        s.wait_for(s.value);
    }
}

/// `TileEntry::not_before` is set to `State::value + 1` in `materialize`, in-place mirror
/// replacement in `commit_range_with_protection`, and `alias_physical_tile` (when queued to
/// `pending`).
#[test]
fn not_before_is_set_on_materialize_in_place_commit_and_alias() {
    unsafe {
        // 1) `materialize` on a LAZY own tile and `alias_physical_tile` onto a pinned tile.
        let (base, mut s) = test_state_with_reserved(3);
        struct FreeBase(usize);
        impl Drop for FreeBase {
            fn drop(&mut self) {
                unsafe {
                    let _ = VirtualFree(self.0 as *mut c_void, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
                }
            }
        }
        let _free = FreeBase(base);
        s.value = 10;
        s.mapped.insert(base, TileEntry::with_holes(LAZY, 0));
        let mut reused = Vec::new();
        let (got, left) = s.materialize(base, TILE, true, &mut reused);
        assert_eq!((got, left), (1, 0));
        assert_eq!(s.mapped[&base].not_before, s.value + 1, "materialize must set not_before = value + 1");
        assert!(s.mapped[&base].not_before >= 11);

        let pinned_tile = s.mapped[&base].pool;
        s.pinned.insert(pinned_tile, 1);
        s.value = 25;
        let aliased = s.alias_physical_tile(Some(base), base, base + TILE);
        assert!(aliased);
        assert_eq!(
            s.mapped[&(base + TILE)].not_before,
            26,
            "alias_physical_tile pushing to pending must set not_before = value + 1"
        );

        // 2) `commit_range_with_protection` in-place replacement of a linked GPU-view tile.
        let Some(mut v) = Views::new(4) else { return crate::gpu::recomp::runner::skip_test("no reserved buffers") };
        let (w, c) = (v.w, v.c);
        v.commit(0, 1);
        v.s.asks.push(w);
        v.submit(&[]);
        assert!(v.s.mapped.get(&w).is_some_and(|e| e.src == c));
        let val_before = v.s.value;
        v.s.commit_range_with_protection(w, TILE, true);
        assert_eq!(v.s.mapped[&w].src, 0);
        assert_eq!(
            v.s.mapped[&w].not_before,
            val_before + 1,
            "in-place mirror replacement must set not_before = value + 1"
        );
    }
}

/// `RAN_BEHIND` entries belonging to a different `State::generation` count as `0` in
/// `readback_after_execute_with`, and `forget_queue` removes the queue's entry.
#[test]
fn ran_behind_ignores_other_generation_and_forget_queue_removes_entry() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title: ID3D12CommandQueue = iso.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let q_raw = title.as_raw() as usize;
        struct ClearRanBehind(usize);
        impl Drop for ClearRanBehind {
            fn drop(&mut self) {
                RAN_BEHIND.lock().unwrap().remove(&self.0);
            }
        }
        let _clear = ClearRanBehind(q_raw);

        let (state_gen, tile_nb) = {
            let g = iso.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            (s.generation, s.mapped[&iso.base].not_before)
        };
        assert!(tile_nb > 0);

        // Seed RAN_BEHIND with a mismatched generation and a huge value: must resolve to 0.
        record_ran_behind(q_raw, state_gen.wrapping_add(1), tile_nb + 100, 99);
        readback_after_execute_with(&iso.state, &title, &[(iso.base, 256)], &[]);
        assert_eq!(iso.rb.lock().unwrap().rb_jobs.len(), 0, "stale generation in RAN_BEHIND must count as 0");
        assert_eq!(iso.state.lock().unwrap().as_ref().unwrap().counts.early_copy_own, 1);

        // `forget_queue` removes the queue's RAN_BEHIND entry.
        let synthetic_q = 0xDEAD_0000_0040usize;
        record_ran_behind(synthetic_q, state_gen, 42, 7);
        assert_eq!(ran_behind_for(synthetic_q), Some((state_gen, 42, 7)));
        forget_queue(super::super::super::present::QueueId::for_test(synthetic_q));
        assert_eq!(ran_behind_for(synthetic_q), None, "forget_queue must remove RAN_BEHIND entry");
    }
}

/// If `job.list.Close()` fails in `submit_async_readback_inner`, `job.copies` must be cleared
/// so stale bytes already sitting in the recycled staging buffer never land in CPU memory.
#[test]
fn failed_readback_list_close_clears_copies_and_lands_no_stale_bytes() {
    unsafe {
        let iso = IsolatedAsyncState::new();
        let title: ID3D12CommandQueue = iso.dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("title queue");
        let q_raw = title.as_raw() as usize;
        struct ClearRanBehind(usize);
        impl Drop for ClearRanBehind {
            fn drop(&mut self) {
                FAIL_RB_CLOSE.with(|c| c.set(false));
                RAN_BEHIND.lock().unwrap().remove(&self.0);
            }
        }
        let _clear = ClearRanBehind(q_raw);

        let (state_gen, tile_nb) = {
            let mut g = iso.state.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.wait_for(s.value);
            (s.generation, s.mapped[&iso.base].not_before)
        };
        record_ran_behind(q_raw, state_gen, tile_nb, 0);

        // Seed the GPU tile with `0x1111_2222` and perform one real async readback so a
        // recycled staging job in `rb_pool` retains those stale bytes.
        const STALE_GPU: u32 = 0x1111_2222;
        const FRESH_CPU: u32 = 0xDEAD_BEEF;
        let mut up: Option<ID3D12Resource> = None;
        let mut d = buffer_desc(256);
        d.Flags = D3D12_RESOURCE_FLAG_NONE;
        iso.dev
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &d,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut up,
            )
            .expect("upload buffer");
        let up = up.expect("upload buffer");
        let mut p: *mut c_void = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("Map");
        *(p as *mut u32) = STALE_GPU;
        let alloc: ID3D12CommandAllocator = iso.dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
        let list: ID3D12GraphicsCommandList = iso.dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).expect("list");
        let wi = iso.state.lock().unwrap().as_ref().unwrap().window_index(iso.base).unwrap();
        let (wb, wr) = {
            let g = iso.state.lock().unwrap();
            let s = g.as_ref().unwrap();
            (s.windows[wi].0, s.windows[wi].1.clone())
        };
        list.CopyBufferRegion(&wr, (iso.base - wb) as u64, &up, 0, 256);
        list.Close().expect("close");
        super::super::super::queue_submit::with(q_raw, || {
            pc_execute(&title, &list);
            readback_after_execute_with(&iso.state, &title, &[(iso.base, 256)], &[]);
        });
        let t0 = std::time::Instant::now();
        while std::ptr::read_volatile(iso.base as *const u32) != STALE_GPU {
            assert!(settle_readbacks_with(&iso.state, &iso.rb, Drain::TitleDone, 2000, None));
            assert!(t0.elapsed() < std::time::Duration::from_secs(5), "initial readback did not land");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(iso.rb.lock().unwrap().rb_jobs.is_empty());

        // Overwrite CPU memory with FRESH_CPU, then fail `Close` on the next async readback
        // which reuses that pooled job; no stale bytes may land when the fence completes.
        std::ptr::write_volatile(iso.base as *mut u32, FRESH_CPU);
        FAIL_RB_CLOSE.with(|c| c.set(true));
        super::super::super::queue_submit::with(q_raw, || {
            readback_after_execute_with(&iso.state, &title, &[(iso.base, 256)], &[]);
        });
        assert!(!FAIL_RB_CLOSE.with(|c| c.get()), "FAIL_RB_CLOSE hook was not consumed");
        let t1 = std::time::Instant::now();
        while !iso.rb.lock().unwrap().rb_jobs.is_empty() {
            assert!(settle_readbacks_with(&iso.state, &iso.rb, Drain::TitleDone, 2000, None));
            assert!(t1.elapsed() < std::time::Duration::from_secs(5), "failed-close job did not drain");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(
            std::ptr::read_volatile(iso.base as *const u32),
            FRESH_CPU,
            "stale bytes from unexecuted readback job overwrote CPU memory after Close failure"
        );
    }
}

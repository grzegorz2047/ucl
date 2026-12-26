use super::*;

struct BeforeWaitForDurationHookGuard;

impl Drop for BeforeWaitForDurationHookGuard {
    fn drop(&mut self) {
        BEFORE_WAIT_FOR_DURATION_HOOK.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

fn set_before_wait_for_duration_hook<F: FnMut() + 'static>(f: F) -> BeforeWaitForDurationHookGuard {
    BEFORE_WAIT_FOR_DURATION_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(f));
    });
    BeforeWaitForDurationHookGuard
}

/// On Tier-1 devices (`null_tiles_read_zero == false`), `enable_page_views` pre-creates
/// `zero_heap` and returns `false` (leaving `page_views: None`) if heap creation fails.
#[test]
fn tier1_enable_page_views_creates_zero_heap_or_disables_on_heap_failure() {
    struct ResetTier1;
    impl Drop for ResetTier1 {
        fn drop(&mut self) {
            NULL_TILES_READ_ZERO_OVERRIDE.with(|c| c.set(None));
            FAIL_HEAPS.with(|c| c.set(0));
        }
    }

    unsafe {
        let Some(mut v) = Views::new(4) else {
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _reset = ResetTier1;
        NULL_TILES_READ_ZERO_OVERRIDE.with(|c| c.set(Some(false)));
        assert!(!null_tiles_read_zero(&v.dev));

        // 1) All three zero-heap candidate sizes (32, 16, 1) fail -> `enable_page_views` false.
        FAIL_HEAPS.with(|c| c.set(3));
        let (maker_fail, _ctrl_fail) = super::super::super::page_view::fake::FakeViewMaker::new();
        assert!(!v.s.enable_page_views(Box::new(maker_fail)));
        assert!(v.s.page_views.is_none());
        assert!(v.s.zero_heap.is_none());
        assert_eq!(FAIL_HEAPS.with(|c| c.get()), 0);

        // 2) Heap creation succeeds -> `zero_heap` pre-created and `unmap_views` works cleanly.
        let (maker_ok, _ctrl_ok) = super::super::super::page_view::fake::FakeViewMaker::new();
        assert!(v.s.enable_page_views(Box::new(maker_ok)));
        assert!(v.s.page_views.is_some());
        assert!(v.s.zero_heap.is_some(), "Tier-1 enable_page_views must create zero_heap up front");

        let (w0, c0) = (v.w, v.c);
        let _ = v.insert_live_view(w0, c0);
        v.s.source_decommitted_in(c0, TILE);
        assert_eq!(v.s.flush_views(), 1);
        assert!(v.s.wait_for(v.s.value));
    }
}

/// Page-view creation & admission rules: decision function, ask -> view with 10 writes,
/// budget-deferred `later` + write staying a view, refusal / hole / `BEFORE_LINK` decommit,
/// standalone `Uma` committed coherent window refusal, two `w` over one `c` with a buffer's
/// pool tile, stale `pending` entry not refusing, > 64 retired tiles falling back to pool
/// tiles (new heap + `flush_pending`), parked unmap held by fence before MAP, move to an
/// address with an own pool tile, and Tier-1 missing zero heap refusal with pool fallback.
#[test]
fn views_making_ask_writes_budget_refusals_coherent_and_pool_sharing() {
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;

    struct ResetOverrides;
    impl Drop for ResetOverrides {
        fn drop(&mut self) {
            NULL_TILES_READ_ZERO_OVERRIDE.with(|c| c.set(None));
            FAIL_HEAPS.with(|c| c.set(0));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(None));
        }
    }

    // 0) Enablement decision function (`should_enable_page_views` + `try_new_wine_maker` off).
    assert!(super::super::super::page_view::should_enable_page_views(true, true, Some(2), true, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(false, true, Some(2), true, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, false, Some(2), true, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, true, None, true, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, true, Some(1), true, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, true, Some(2), false, false, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, true, Some(2), true, true, false));
    assert!(!super::super::super::page_view::should_enable_page_views(true, true, Some(2), true, false, true));
    assert!(super::super::super::page_view::try_new_wine_maker(false, false, false).is_none());

    unsafe {
        // 1) Ask -> live view (0 pool tiles, 0 fills); 10 CPU writes -> still a live view.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            v.write(0, 1, 1);
            v.ask(1);
            v.submit(&[]);
            assert_eq!(v.s.mirrored, 0);
            assert_eq!(v.s.counts.fills, 0);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&v.w));
            let shown = v.s.page_views.as_ref().unwrap().live[&v.w].c;
            assert_eq!((v.s.tile_seen(v.w, shown), v.s.tile_seen(v.w, shown + 0x1_0000)), (TileSeen::Page, TileSeen::OtherPage));
            assert_eq!(v.s.tile_seen(0, shown), TileSeen::Nothing);
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(0));
            let maps_after_ask = ctrl.map_requests_total();
            let dirty0: Vec<usize> = (0..PAGES_PER_TILE).map(|p| v.c + p * PAGE).collect();
            for k in 2..=11u64 {
                v.write(0, 1, k);
                ctrl.cpu_to_gpu();
                v.submit(&dirty0);
                assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&v.w));
                assert_eq!(v.s.mirrored, 0);
                assert_eq!(v.s.counts.fills, 0);
            }
            assert_eq!(ctrl.map_requests_total(), maps_after_ask, "CPU writes must not re-MAP live view");
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(0));
        }

        // 2) Tile left in `later` by `fill_pages`, its page written, two submits -> still a view
        //    (covers both `fill_later` on submit 2 AND `mirror_writes` while tile is still in `later`).
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.s.fill_pages = PAGES_PER_TILE; // 1 tile per submit
            v.commit(0, 3);
            v.write(0, 3, 20);
            v.ask(3);
            v.submit(&[]);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.live.len(), 1);
                assert!(pv.live.contains_key(&v.w));
                assert_eq!(v.s.later.len(), 2);
            }
            // Write tile 1 (head of `later`) AND tile 2 (still left in `later` after submit 2's budget).
            v.write(1, 2, 21);
            let dirty12: Vec<usize> = (0..2 * PAGES_PER_TILE).map(|p| v.c + TILE + p * PAGE).collect();
            v.submit(&dirty12);
            ctrl.cpu_to_gpu();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.live.len(), 3, "budget-deferred tiles written by CPU must still become views");
                assert_eq!(v.s.mirrored, 0);
                assert_eq!(v.s.counts.fills, 0);
            }
            assert_eq!(v.gpu_bytes(&v.buf.clone(), TILE, TILE), v.cpu_tile(1));
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 2 * TILE, TILE), v.cpu_tile(2));
        }

        // 3) Maker refusal, partial hole, and `BEFORE_LINK` decommit under way -> pool tiles,
        //    refusal reasons counted, no MAP for hole or dying page.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            let (w0, w1, w2) = (v.w, v.w + TILE, v.w + 2 * TILE);
            let (c0, c1, c2) = (v.c, v.c + TILE, v.c + 2 * TILE);
            v.commit(0, 3);
            v.write(0, 3, 30);

            // (a) Maker refusal on `c0` -> pool tile with right bytes.
            ctrl.refuse_cpu(c0, true);
            v.s.asks.push(w0);
            v.submit(&[]);
            assert!(v.s.mapped.contains_key(&w0));
            assert_eq!(v.s.tile_seen(w0, 0), TileSeen::Copy);
            assert!(!v.s.page_views.as_ref().unwrap().live.contains_key(&w0));
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_maker, 1);
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(0));
            ctrl.refuse_cpu(c0, false);

            // (b) Partial hole on `c1` -> MAP not asked, `refused_holes == 1`, pool tile with hole.
            let maps_before_hole = ctrl.map_requests_total();
            assert_ne!(VirtualFree((c1 + 2 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            v.s.asks.push(w1);
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), maps_before_hole, "holed tile must not ask MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_holes, 1);
            assert_eq!(v.s.mapped[&w1].holes, 1u16 << 2);

            // (c) Decommit under way (`BEFORE_LINK` begins `freeing_begins` on `c2`) -> MAP not asked!
            let maps_before_freeing = ctrl.map_requests_total();
            let sources = v.s.sources;
            let freeing_span = Arc::new(Mutex::new(None));
            let fs_cb = Arc::clone(&freeing_span);
            BEFORE_LINK.with(|f| {
                f.set(Some(Box::new(move || {
                    let (span, _) = freeing_begins(sources, c2, PAGE);
                    *fs_cb.lock().unwrap() = Some(span);
                })));
            });
            v.s.asks.push(w2);
            v.submit(&[]);
            if let Some(span) = freeing_span.lock().unwrap().take() {
                freeing_ends(sources, span);
            }
            assert_eq!(ctrl.map_requests_total(), maps_before_freeing, "decommit under way must not ask MAP");
            assert!(v.s.page_views.as_ref().unwrap().counts.refused_holes >= 2);
            assert!(v.s.mapped.contains_key(&w2));
            assert_eq!(v.s.mapped[&w2].holes, 1u16);
        }

        // 4) `c` in a committed coherent window (standalone test `Uma`) -> MAP not asked,
        //    `refused_coherent == 1`, pool tile with right bytes.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let Some(test_uma) = crate::gpu::uma::Uma::for_runtime(16 << 20) else {
                return crate::gpu::recomp::runner::skip_test("no standalone Uma");
            };
            let coh_k = test_uma.committed_window().expect("committed coherent window");
            let coh_c = test_uma.window(coh_k).0;
            assert!(test_uma.is_committed(coh_c));
            std::ptr::write_bytes(coh_c as *mut u8, 0x3C, TILE);

            let ctrl = v.attach_fake_gpu();
            let w0 = v.w;
            v.s.link_mirror(w0, coh_c);
            v.s.later.push_back((w0, coh_c));
            let tq = v.title.clone();
            let _ = v.s.before_execute_on_uma(&tq, &[], PAGE, Some(&test_uma));
            assert_eq!(ctrl.map_requests_total(), 0, "committed coherent source must not ask MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_coherent, 1);
            assert!(v.s.mapped.contains_key(&w0));
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x3C));
        }

        // 5) Two `w` over one `c` (`w0` has placed buffer pool tile -> `w1` refused with
        //    `refused_pool_tile`, MAP not asked), AND move to `c_own` that has an own pool tile.
        {
            let Some(mut v) = Views::new(6) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 3);
            let (w0, w1, w2, w3) = (v.w, v.w + TILE, v.w + 2 * TILE, v.w + 3 * TILE);
            let (c0, c1) = (v.c, v.c + TILE);

            // Buffer over `w0 -> c0`, then ask `w1 -> c0`.
            v.s.link_mirror(w0, c0);
            assert_eq!(v.s.buffer_tiles(w0, TILE).len(), 1);
            v.s.link_mirror(w1, c0);
            v.s.later.push_back((w1, c0));
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), 0, "second w over page with pool tile must not ask MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_pool_tile, 1);
            assert!(v.s.mapped.contains_key(&w1));

            // Live view `w2 -> c1`, `w3` has an own pool tile (`src == 0`), `retarget` `w2` to `w3`.
            assert!(!VirtualAlloc(w3 as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            {
                let _lazy = Lazy::on(false);
                v.s.commit_range(w3, TILE);
            }
            assert!(v.s.mapped.get(&w3).is_some_and(|e| e.src == 0));
            let _ = v.insert_live_view(w2, c1);
            let maps_before = ctrl.map_requests_total();
            v.s.retarget(w2, c1, w3, true);
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), maps_before, "moving to address with own pool tile must not ask MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_pool_tile, 2);
            assert!(v.s.mapped.contains_key(&w2));
            assert!(!v.s.page_views.as_ref().unwrap().live.contains_key(&w2));
        }

        // 6) Stale entry in `pending` (parked, unmapped, freed) does NOT refuse a good view;
        //    and a parked tile's unmap held by a fence blocks MAP until the fence releases.
        {
            let _reset = ResetOverrides;
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 2);
            v.write(0, 2, 60);
            let (w0, w1, c0, c1) = (v.w, v.w + TILE, v.c, v.c + TILE);

            // (a) Stale `pending` entry for `w0` -> still becomes a live view!
            v.s.pending.push(w0);
            v.s.link_mirror(w0, c0);
            v.s.later.push_back((w0, c0));
            v.submit(&[]);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w0), "stale pending must not refuse view");
            assert_eq!(v.s.mirrored, 0);
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(0));

            // (b) Parked tile `w1` unmapped behind a fence -> no MAP before release, view after.
            v.s.link_mirror(w1, c1);
            assert!(v.s.new_mirror(w1, c1, 0, MirrorForce::Asked));
            v.s.flush_pending();
            assert!(v.s.wait_for(v.s.value));
            v.s.park(w1);
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("park gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate park unmap");
            assert!(v.s.flush_parked());
            let maps_before = ctrl.map_requests_total();
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(Duration::from_millis(20))));
            v.s.later.push_back((w1, c1));
            {
                let _no = NoTilesGuard::on();
                v.submit(&[]);
            }
            assert_eq!(ctrl.map_requests_total(), maps_before, "no MAP while parked unmap is held");
            assert!(v.s.page_views.as_ref().unwrap().again.contains(&w1));
            assert!(v.s.page_views.as_ref().unwrap().emptied.contains(&w1));
            assert!(!v.s.refused.contains(&w1));

            gate.Signal(1).expect("release park gate");
            assert!(v.s.wait_for(v.s.value));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(None));
            v.submit(&[]);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w1));
            assert_eq!(v.gpu_bytes(&v.buf.clone(), TILE, TILE), v.cpu_tile(1));
        }

        // 7) Over 64 (70) retired views falling back to pool tiles (new heap in the middle +
        //    `flush_pending` / `send_pending`): no unmap lands over a newly mapped pool tile.
        {
            let Some(mut v) = Views::new(72) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 70);
            let (w0, c0) = (v.w, v.c);
            for i in 0..70usize {
                std::ptr::write_bytes((c0 + i * TILE) as *mut u8, 0x20 + (i as u8 & 0x3F), TILE);
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, 70 * TILE);
            ctrl.set_refuse_all_maps(true);
            let mut dirty = Vec::with_capacity(70 * PAGES_PER_TILE);
            for i in 0..70usize {
                std::ptr::write_bytes((c0 + i * TILE) as *mut u8, 0x80 + (i as u8 & 0x3F), TILE);
                for p in 0..PAGES_PER_TILE {
                    dirty.push(c0 + i * TILE + p * PAGE);
                }
            }
            v.submit(&dirty);
            v.s.flush_pending();
            assert!(v.s.wait_for(v.s.value));
            assert_eq!(v.s.mirrored, 70);
            assert!(v.s.page_views.as_ref().unwrap().live.is_empty());
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x80));
            assert!(v.gpu_bytes(&v.buf.clone(), 69 * TILE, 256).iter().all(|&b| b == (0x80 + (69u8 & 0x3F))));
        }

        // 8) Tier-1 zero heap cannot be made inside `show_pages_with_uma`: 0 MAPs,
        //    `refused_zero_heap == 1`, falls back to pool tile cleanly.
        {
            let _reset = ResetOverrides;
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            assert!(v.s.zero_heap.is_none());
            v.commit(0, 1);
            v.write(0, 1, 88);
            NULL_TILES_READ_ZERO_OVERRIDE.with(|c| c.set(Some(false)));
            FAIL_HEAPS.with(|c| c.set(3));
            v.ask(1);
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), 0, "failed zero heap must not call MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_zero_heap, 1);
            assert!(v.s.mapped.contains_key(&v.w), "must fall back to pool tile when zero heap fails");
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(0));
        }
    }
}

/// Step 5 (`again`), owed pool tiles, partial/16-page decommits, batching, sparse-queue
/// waits, late tiles (submit & worker recovery), `retarget` + stage-2 race, `c1 -> c2 -> c1`
/// fresh offset, `drop_mirror` + `NO_TILES` + buffer recovery, worker single-try refusal on
/// `emptied`, and `stopped` ask refusal.
#[test]
fn views_making_step5_again_owed_tiles_decommits_batches_and_waits() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;

    struct ResetOverrides;
    impl Drop for ResetOverrides {
        fn drop(&mut self) {
            STEP5_BATCH_SIZE.with(|c| c.set(None));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(None));
            FAIL_HEAPS.with(|c| c.set(0));
        }
    }

    unsafe {
        // 1) `fill_pages = 2` tiles, 3 asks + 3 moved views in one submit:
        //    2 views from asks (`later.len() == 1`), ALL 3 moved views become live views.
        {
            let Some(mut v) = Views::new(10) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.s.fill_pages = 2 * PAGES_PER_TILE;
            v.commit(0, 9);
            let (w0, c0) = (v.w, v.c);
            // 3 moved views at tiles 0..3 -> 6..9
            for i in 0..3usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (6 + i) * TILE, true);
            }
            // 3 fresh asks at tiles 3..6
            for i in 3..6usize {
                v.s.asks.push(w0 + i * TILE);
            }
            v.submit(&[]);
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.live.len(), 5, "all 3 moved + 2 of 3 asks must become live views");
            assert_eq!(v.s.later.len(), 1, "3rd ask stays in later due to 2-tile fill budget");
            for i in 0..3usize {
                assert_eq!(pv.live[&(w0 + i * TILE)].c, c0 + (6 + i) * TILE);
            }
            assert!(pv.again.is_empty() && pv.emptied.is_empty());
            assert_eq!(v.s.mirrored, 0);
        }

        // 2) `fill_pages = 1`, 3 moved views, fake refuses all -> all 3 get owed pool tiles;
        //    repeat with `mirror_cap = 0` and 10 ms after a failed heap (`short_of_memory()`),
        //    then with every `CreateHeap` failing -> 1 recovery only, all 3 in `refused`, `moved_no_tile == 3`.
        {
            let _reset = ResetOverrides;
            // (a) `fill_pages = 1` + `mirror_cap = 0` + `no_memory` 10 ms ago -> all 3 get pool tiles.
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.s.fill_pages = PAGES_PER_TILE;
            v.s.mirror_cap = 0;
            v.commit(0, 6);
            let (w0, c0) = (v.w, v.c);
            for i in 0..3usize {
                std::ptr::write_bytes((c0 + (3 + i) * TILE) as *mut u8, 0x41 + i as u8, TILE);
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (3 + i) * TILE, true);
            }
            ctrl.set_refuse_all_maps(true);
            v.s.no_memory = Some(Instant::now() - Duration::from_millis(10));
            assert!(v.s.short_of_memory());
            v.submit(&[]);
            assert_eq!(v.s.mirrored, 3, "all 3 refused moved views must get owed pool tiles past cap & cooldown");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.owed_tiles, 3);
            for i in 0..3usize {
                assert!(v.gpu_bytes(&v.buf.clone(), i * TILE, 256).iter().all(|&b| b == 0x41 + i as u8));
            }

            // (b) Every `CreateHeap` failing -> exactly 1 `take_tile` recovery (2 `CreateHeap` calls, not 6),
            //     all 3 in `refused`, `moved_no_tile == 3`.
            let Some(mut v2) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl2 = v2.attach_fake();
            v2.s.fill_pages = PAGES_PER_TILE;
            v2.s.mirror_cap = 0;
            v2.commit(0, 6);
            let (w2, c2) = (v2.w, v2.c);
            for i in 0..3usize {
                let _ = v2.insert_live_view(w2 + i * TILE, c2 + i * TILE);
                v2.s.retarget(w2 + i * TILE, c2 + i * TILE, c2 + (3 + i) * TILE, true);
            }
            ctrl2.set_refuse_all_maps(true);
            FAIL_HEAPS.with(|c| c.set(10));
            v2.submit(&[]);
            let remaining_fails = FAIL_HEAPS.with(|c| c.get());
            FAIL_HEAPS.with(|c| c.set(0));
            assert_eq!(
                10 - remaining_fails,
                2,
                "3 failing owed tiles must run only 1 take_tile recovery (2 CreateHeap calls), got {}",
                10 - remaining_fails
            );
            let pv2 = v2.s.page_views.as_ref().unwrap();
            assert_eq!(pv2.counts.moved_no_tile, 3);
            assert!(pv2.again.is_empty() && pv2.emptied.is_empty());
            for i in 0..3usize {
                assert!(v2.s.refused.contains(&(w2 + i * TILE)));
            }
        }

        // 3) Live view `retarget(whole)` with `NO_TILES` and all 16 destination pages in `dirty`:
        //    `live[w].c == c2`, `mirrored == 0`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 2);
            v.write(0, 2, 100);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c1, true);
            let dirty_c1: Vec<usize> = (0..PAGES_PER_TILE).map(|p| c1 + p * PAGE).collect();
            {
                let _no = NoTilesGuard::on();
                v.submit(&dirty_c1);
            }
            assert_eq!(v.s.page_views.as_ref().unwrap().live[&w0].c, c1);
            assert_eq!(v.s.mirrored, 0);
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, TILE), v.cpu_tile(1));
        }

        // 4) Partial decommit of `c + 3*PAGE` with no CPU write -> pool tile with `holes == 1<<3`
        //    reading zeros there, link kept; and 16 partial decommits -> `w` in none of
        //    `live`/`mapped`/`again`, link kept.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 2);
            v.write(0, 2, 110);
            let (w0, w1, c0, c1) = (v.w, v.w + TILE, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            assert_ne!(VirtualFree((c0 + 3 * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
            v.s.source_decommitted_in(c0 + 3 * PAGE, PAGE);
            v.submit(&[]);
            v.submit(&[]);
            assert_eq!(v.s.mapped[&w0].holes, 1u16 << 3);
            assert_eq!(v.s.mirror_src.get(&w0), Some(&c0));
            assert!(v.gpu_bytes(&v.buf.clone(), 3 * PAGE, PAGE).iter().all(|&b| b == 0));
            assert_eq!(
                v.gpu_bytes(&v.buf.clone(), 0, PAGE),
                std::slice::from_raw_parts(c0 as *const u8, PAGE)
            );

            // 16 partial decommits on `c1`.
            let _ = v.insert_live_view(w1, c1);
            for p in 0..PAGES_PER_TILE {
                assert_ne!(VirtualFree((c1 + p * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
                v.s.source_decommitted_in(c1 + p * PAGE, PAGE);
            }
            v.submit(&[]);
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(!pv.live.contains_key(&w1) && !v.s.mapped.contains_key(&w1) && !pv.again.contains(&w1));
            assert_eq!(v.s.mirror_src.get(&w1), Some(&c1), "link must stay after 16 partial decommits");
        }

        // 5) Batch size 4, 11 moved views -> 11 views, 3 unmap calls, 0 pool tiles,
        //    `leaving`/`again`/`emptied` empty; same for 11 partial decommits.
        {
            let _reset = ResetOverrides;
            STEP5_BATCH_SIZE.with(|c| c.set(Some(4)));

            let Some(mut v) = Views::new(24) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 22);
            let (w0, c0) = (v.w, v.c);
            for i in 0..11usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (11 + i) * TILE, true);
            }
            v.submit(&[]);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.live.len(), 11);
                assert_eq!(pv.counts.unmap_calls, 3, "11 tiles at batch size 4 must take 3 unmap calls");
                assert_eq!(v.s.mirrored, 0);
                assert!(pv.leaving.is_empty() && pv.again.is_empty() && pv.emptied.is_empty());
            }

            // Now 11 partial decommits of those 11 live views (each cutting page 1).
            for i in 0..11usize {
                let src = c0 + (11 + i) * TILE;
                assert_ne!(VirtualFree((src + PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
                v.s.source_decommitted_in(src + PAGE, PAGE);
            }
            v.submit(&[]);
            for i in 0..11usize {
                assert_eq!(v.s.mapped[&(w0 + i * TILE)].holes, 1u16 << 1);
                assert!(v.gpu_bytes(&v.buf.clone(), i * TILE + PAGE, PAGE).iter().all(|&b| b == 0));
            }
        }

        // 6) `retarget`, then stage-2 flush while sparse queue is held; open gate deterministically
        //    from `wait_for_duration` hook -> no early MAP, ends in `live`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c1, true);
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("s2 gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate sparse");
            assert_eq!(v.s.flush_views_including_again(), 1);
            let hook_ran = Arc::new(AtomicBool::new(false));
            let hook_flag = Arc::clone(&hook_ran);
            let g_sig = gate.clone();
            let _hook = set_before_wait_for_duration_hook(move || {
                hook_flag.store(true, Ordering::Release);
                let _ = g_sig.Signal(1);
            });
            v.submit(&[]);
            drop(_hook);
            assert!(hook_ran.load(Ordering::Acquire), "show_pages must enter wait_for_duration while sparse gate is held");
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.live[&w0].c, c1);
            assert_eq!(v.s.mirrored, 0);
        }

        // 7) `source_decommitted_in` + `VirtualFree` + commit + write + 1 submit with `dirty`
        //    and 0 worker passes -> `live[w]` shows new bytes, `mirrored == 0`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            std::ptr::write_bytes(v.c as *mut u8, 0x11, TILE);
            let _ = v.insert_live_view(v.w, v.c);
            v.s.source_decommitted_in(v.c, TILE);
            assert_ne!(VirtualFree(v.c as *mut c_void, TILE, MEM_DECOMMIT), 0);
            ctrl.decommit_cpu(v.c);
            v.commit(0, 1);
            std::ptr::write_bytes(v.c as *mut u8, 0x99, TILE);
            let dirty: Vec<usize> = (0..PAGES_PER_TILE).map(|p| v.c + p * PAGE).collect();
            v.submit(&dirty);
            assert_eq!(v.s.page_views.as_ref().unwrap().live[&v.w].c, v.c);
            assert_eq!(v.s.mirrored, 0);
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x99));
        }

        // 8) Sparse queue gated, 8 moved views, 1 submit with gate opened inside
        //    `wait_for_duration` hook -> all 8 wait and become live views.
        {
            let Some(mut v) = Views::new(18) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 16);
            let (w0, c0) = (v.w, v.c);
            for i in 0..8usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (8 + i) * TILE, true);
            }
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("60ms gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate 60ms");
            let hook_ran = Arc::new(AtomicBool::new(false));
            let hook_flag = Arc::clone(&hook_ran);
            let g_sig = gate.clone();
            let _hook = set_before_wait_for_duration_hook(move || {
                hook_flag.store(true, Ordering::Release);
                let _ = g_sig.Signal(1);
            });
            v.submit(&[]);
            drop(_hook);
            assert!(hook_ran.load(Ordering::Acquire), "show_pages must wait on sparse gate for all 8 moved views");
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.live.len(), 8);
            assert_eq!(v.s.mirrored, 0);
        }

        // 9) Late tile under `NO_TILES`: held past wait limit -> reads zeros, in `again` +
        //    `emptied`, NOT in `refused`. Release queue -> (a) 2nd submit within 1 s, and
        //    (b) worker round alone (0 submits) both show `live[w] == new_page`.
        {
            let _reset = ResetOverrides;
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(Duration::from_millis(25))));
            // (a) Recovery by 2nd submit within 1 s (with `NO_TILES` still on!).
            {
                let Some(mut v) = Views::new(4) else {
                    return crate::gpu::recomp::runner::skip_test("no reserved buffers");
                };
                let _ctrl = v.attach_fake_gpu();
                v.commit(0, 2);
                std::ptr::write_bytes((v.c + TILE) as *mut u8, 0x5E, TILE);
                let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
                let _ = v.insert_live_view(w0, c0);
                v.s.retarget(w0, c0, c1, true);
                let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("late gate a");
                let _unblock = SignalOnDrop(gate.clone(), 1);
                v.s.queue.Wait(&gate, 1).expect("gate late a");
                {
                    let _no = NoTilesGuard::on();
                    v.submit(&[]);
                }
                {
                    let pv = v.s.page_views.as_ref().unwrap();
                    assert!(!pv.live.contains_key(&w0));
                    assert!(pv.again.contains(&w0) && pv.emptied.contains(&w0));
                    assert!(!v.s.refused.contains(&w0), "late tile must not enter refused");
                    assert!(pv.counts.late >= 1);
                }
                gate.Signal(1).expect("release late a");
                assert!(v.s.wait_for(v.s.value));
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0));
                {
                    let _no = NoTilesGuard::on();
                    v.submit(&[]);
                }
                assert_eq!(v.s.page_views.as_ref().unwrap().live[&w0].c, c1);
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x5E));
            }

            // (b) Recovery by worker thread alone (0 submits!).
            {
                let Some(mut v) = Views::new(4) else {
                    return crate::gpu::recomp::runner::skip_test("no reserved buffers");
                };
                let _ctrl = v.attach_fake();
                v.commit(0, 2);
                let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
                let _ = v.insert_live_view(w0, c0);
                v.s.retarget(w0, c0, c1, true);
                let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("late gate b");
                let _unblock = SignalOnDrop(gate.clone(), 1);
                v.s.queue.Wait(&gate, 1).expect("gate late b");
                {
                    let _no = NoTilesGuard::on();
                    v.submit(&[]);
                }
                assert!(v.s.page_views.as_ref().unwrap().emptied.contains(&w0));
                let snap = ready_snapshot_for(Vec::new());
                let worker = v.into_worker(snap);
                gate.Signal(1).expect("release late b");
                worker.wake();
                worker.wait_until(
                    |s| s.page_views.as_ref().unwrap().live.get(&w0).is_some_and(|vw| vw.c == c1),
                    "worker alone must re-show settled late tile with 0 submits",
                );
            }
        }

        // 10) `w` in `again` AND named in `IMM_TILES.all` under `NO_TILES`: MAP not asked!
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c1, true);
            // Put `w0` in `IMM_TILES.all` (and drain `fresh` so step 5 itself exercises the check).
            note_imm_tiles(w0 + 0x10, 8);
            {
                let mut g = IMM_TILES.lock().unwrap();
                if let Some(t) = g.as_mut() {
                    t.fresh.retain(|&x| x != w0);
                }
            }
            let maps_before = ctrl.map_requests_total();
            {
                let _no = NoTilesGuard::on();
                v.submit(&[]);
            }
            forget_imm_tiles(w0, TILE);
            assert_eq!(ctrl.map_requests_total(), maps_before, "IMM tile in again must never ask MAP");
            assert!(v.s.refused.contains(&w0));
            assert!(v.s.page_views.as_ref().unwrap().again.is_empty());
        }

        // 11) No submit at all: live view over `c1`, `retarget` to `c2`, then in turn
        //     (a) `source_decommitted_in(c2, TILE)`, (b) `forget_mirrors_in(c2, c2+TILE)`,
        //     (c) `decommit_range(w, TILE)` -> worker unmaps `w` and drops `c1`.
        for case in 0..3usize {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c1, true);
            match case {
                0 => v.s.source_decommitted_in(c1, TILE),
                1 => v.s.forget_mirrors_in(c1, c1 + TILE),
                _ => v.s.decommit_range(w0, TILE),
            }
            let snap = ready_snapshot_for(Vec::new());
            let worker = v.into_worker(snap);
            worker.wake();
            worker.wait_until(
                |s| {
                    let pv = s.page_views.as_ref().unwrap();
                    pv.leaving.is_empty() && pv.gone.is_empty()
                },
                "worker must unmap and drop old c1 view with 0 submits",
            );
            assert_eq!(ctrl.drop_requests_total(), 1, "case {case} must drop c1");
            assert_eq!(ctrl.info().held_bytes, 0);
        }

        // 12) `c1 -> c2 -> c1` with `c1` decommitted and re-committed with new bytes between:
        //     after 1 submit GPU reads new bytes and maker received a fresh offset for `c1`.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 2);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            std::ptr::write_bytes(c0 as *mut u8, 0x1A, TILE);
            std::ptr::write_bytes(c1 as *mut u8, 0x2B, TILE);
            let (_, old_off) = v.insert_live_view(w0, c0);
            let maps_before = ctrl.map_requests_total();
            v.s.retarget(w0, c0, c1, true);
            assert_ne!(VirtualFree(c0 as *mut c_void, TILE, MEM_DECOMMIT), 0);
            ctrl.decommit_cpu(c0);
            v.commit(0, 1);
            std::ptr::write_bytes(c0 as *mut u8, 0x3C, TILE);
            v.s.retarget(w0, c1, c0, true);
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), maps_before + 1, "maker must be asked for c1 anew");
            let new_view = &v.s.page_views.as_ref().unwrap().live[&w0];
            assert_eq!(new_view.c, c0);
            assert_ne!(new_view.shown.offset, old_off, "decommitted+recommitted c1 must get a fresh offset");
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x3C));
        }

        // 13) Live view -> `drop_mirror(w)` -> `NO_TILES` + `buffer_tiles(w)` -> submit ->
        //     `w` in `refused`; tiles allowed + cooldown cleared -> submit with NO CPU write ->
        //     `w` shows `c` again!
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            std::ptr::write_bytes(v.c as *mut u8, 0x7D, TILE);
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.drop_mirror(w0);
            {
                let _no = NoTilesGuard::on();
                assert!(v.s.buffer_tiles(w0, TILE).is_empty());
                v.submit(&[]);
            }
            assert!(v.s.refused.contains(&w0));
            v.s.no_memory = None; // simulate > 1 s cooldown elapsed
            v.submit(&[]);
            assert!(!v.s.refused.contains(&w0));
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w0));
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x7D));
        }

        // 14) `emptied` with a tile the maker refuses: worker asks ONCE (never retries every
        //     round), leaves it in `again`, and the next submit gives it an owed pool tile.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w0, c0, c1) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c1, true);
            assert_eq!(v.s.flush_views_including_again(), 1);
            assert!(v.s.wait_for(v.s.value));
            ctrl.set_refuse_all_maps(true);
            let maps_before = ctrl.map_requests_total();
            assert_eq!(v.s.show_emptied_settled(None), 0);
            assert_eq!(ctrl.map_requests_total(), maps_before + 1, "worker must try refused tile once");
            assert!(v.s.page_views.as_ref().unwrap().emptied.is_empty());
            assert!(v.s.page_views.as_ref().unwrap().again.contains(&w0));
            // Calling worker recovery 5 more times must make 0 additional MAP calls.
            for _ in 0..5 {
                assert_eq!(v.s.show_emptied_settled(None), 0);
            }
            assert_eq!(ctrl.map_requests_total(), maps_before + 1);
            // Next submit gives `w0` an owed pool tile.
            v.submit(&[]);
            assert!(v.s.mapped.contains_key(&w0));
            assert!(v.s.page_views.as_ref().unwrap().again.is_empty());
        }

        // 15) `stopped == true` (from `Failed` snapshot): ask gives pool tile, `refused_stopped == 1`, 0 MAPs.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 1);
            v.s.page_views.as_mut().unwrap().stopped = true;
            v.ask(1);
            v.submit(&[]);
            assert_eq!(ctrl.map_requests_total(), 0, "stopped state must never ask MAP");
            assert_eq!(v.s.page_views.as_ref().unwrap().counts.refused_stopped, 1);
            assert!(v.s.mapped.contains_key(&v.w));
        }
    }
}

/// Refused tiles still recover as direct page views while pool memory is capped or in the
/// cooldown (requiring no pool tiles), while a maker-refused page is not re-asked on every
/// write until a whole-tile source decommit clears both `refused` and `maker_refused`.
#[test]
fn refused_tile_recovers_as_page_view_while_pool_waiting_and_whole_decommit_clears_maker_refusal() {
    use std::time::Instant;

    unsafe {
        // (1) `mirror_cap = 0`, 1 hole -> `refused`, commit & write full page, submit -> `live` with right bytes.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            let (w, c) = (v.w, v.c);
            // Commit 15 of 16 4 KiB sub-pages (1 hole at sub-page 15).
            assert!(!VirtualAlloc(c as *const c_void, 15 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_bytes(c as *mut u8, 0x6A, 15 * PAGE);
            v.s.mirror_cap = 0;
            v.s.link_mirror(w, c);
            v.s.later.push_back((w, c));
            v.submit(&[]);
            assert!(v.s.refused.contains(&w), "holed tile at mirror_cap=0 must enter refused");
            assert!(!v.s.page_views.as_ref().unwrap().live.contains_key(&w));

            // Commit the missing sub-page and write the page -> must recover as a direct view.
            assert!(!VirtualAlloc((c + 15 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_bytes(c as *mut u8, 0x6B, TILE);
            ctrl.cpu_wrote(c, 0, TILE);
            v.submit(&[c + 15 * PAGE]);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w), "completed page must show as live view at mirror_cap=0");
            assert!(!v.s.refused.contains(&w));
            ctrl.cpu_to_gpu();
            assert!(v.gpu_bytes(&v.buf.clone(), 0, TILE).iter().all(|&b| b == 0x6B));
        }

        // (2) Failed heap (`NoTilesGuard`) + active `no_memory` cooldown, 1 hole -> `refused`,
        //     commit & write page inside cooldown -> `live` with right bytes.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            let (w, c) = (v.w, v.c);
            assert!(!VirtualAlloc(c as *const c_void, 15 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_bytes(c as *mut u8, 0x7A, 15 * PAGE);
            v.s.link_mirror(w, c);
            v.s.later.push_back((w, c));
            {
                let _no = NoTilesGuard::on();
                v.submit(&[]);
            }
            assert!(v.s.refused.contains(&w));
            assert!(v.s.no_memory.is_some());

            assert!(!VirtualAlloc((c + 15 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_bytes(c as *mut u8, 0x7C, TILE);
            ctrl.cpu_wrote(c, 0, TILE);
            v.s.no_memory = Some(Instant::now());
            v.submit(&[c + 15 * PAGE]);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w), "completed page must show as live view inside no_memory cooldown");
            assert!(!v.s.refused.contains(&w));
            ctrl.cpu_to_gpu();
            assert!(v.gpu_bytes(&v.buf.clone(), 0, TILE).iter().all(|&b| b == 0x7C));
        }

        // (3) Maker refuses once + no pool tile -> `refused` + `maker_refused`; repeat write
        //     while waiting does not re-ask maker; whole decommit + recommit + write inside
        //     cooldown -> `live` with right bytes.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0x8A, TILE);
            ctrl.cpu_wrote(c, 0, TILE);
            ctrl.set_refuse_all_maps(true);
            v.s.link_mirror(w, c);
            v.s.later.push_back((w, c));
            {
                let _no = NoTilesGuard::on();
                v.submit(&[]);
            }
            assert!(v.s.refused.contains(&w));
            assert!(v.s.no_memory.is_some());
            assert_eq!(v.s.page_views.as_ref().unwrap().maker_refused.get(&w), Some(&c));
            let maps_after_first = ctrl.map_requests_total();

            // Second write while still waiting must not re-ask the maker for the same page.
            v.s.no_memory = Some(Instant::now());
            std::ptr::write_bytes(c as *mut u8, 0x8B, TILE);
            v.submit(&[c]);
            assert_eq!(
                ctrl.map_requests_total(),
                maps_after_first,
                "maker-refused page must not be re-asked on every CPU write while waiting"
            );

            // Whole decommit clears both `refused` and `maker_refused`, so recommit + write
            // inside the cooldown shows the page as a live view.
            ctrl.set_refuse_all_maps(false);
            v.s.source_decommitted_in(c, TILE);
            assert!(!v.s.refused.contains(&w), "whole-tile source decommit must clear refused");
            assert!(!v.s.page_views.as_ref().unwrap().maker_refused.contains_key(&w));
            assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
            assert!(!VirtualAlloc(c as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::write_bytes(c as *mut u8, 0x8D, TILE);
            ctrl.cpu_wrote(c, 0, TILE);
            v.s.no_memory = Some(Instant::now());
            v.submit(&[c]);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w), "recommitted page must show as live view inside cooldown");
            ctrl.cpu_to_gpu();
            assert!(v.gpu_bytes(&v.buf.clone(), 0, TILE).iter().all(|&b| b == 0x8D));
        }
    }
}

/// Periodic sparse timing suffix prints every page-view wait, late, owed, remap, and refusal
/// counter when `page_views` is active and produces an empty suffix when disabled.
#[test]
fn page_views_timing_summary_prints_all_counters_and_refusals() {
    let (maker, _ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
    let mut pv = PageViews::new(Box::new(maker));
    pv.live.insert(0x10000, View { at: 0x10000, shown: super::super::super::page_view::ViewRef { offset: 1, id: 1 }, refusals: 0, c: 0x20000, epoch: 1 });
    pv.leaving.insert(0x20000, View { at: 0x20000, shown: super::super::super::page_view::ViewRef { offset: 2, id: 2 }, refusals: 0, c: 0x30000, epoch: 1 });
    pv.again.insert(0x20000);
    pv.emptied.insert(0x20000);
    pv.counts.shown = 101;
    pv.counts.reshown_by_worker = 102;
    pv.counts.dropped = 103;
    pv.counts.late = 104;
    pv.counts.wait_us = 105_000;
    pv.counts.long_waits = 106;
    pv.counts.owed_tiles = 107;
    pv.counts.owed_us = 108_000;
    pv.counts.max_empty_us = 109_000;
    pv.counts.shown_over_older_gone = 110;
    pv.counts.late_pool_readback = 111;
    pv.counts.late_pool_dropped_epoch = 112;
    pv.counts.refused_holes = 201;
    pv.counts.refused_imm = 202;
    pv.counts.refused_state = 203;
    pv.counts.refused_coherent = 204;
    pv.counts.refused_pool_tile = 205;
    pv.counts.refused_tracked_write = 206;
    pv.counts.refused_zero_heap = 207;
    pv.counts.refused_maker = 208;
    pv.counts.refused_stopped = 209;
    pv.counts.refused_drops = 210;
    pv.counts.leaked_drops = 211;

    let line = pv.timing_summary();
    for needle in [
        "live 1, leaving 1, again 1, emptied 1, gone 0",
        "shown 101",
        "reshown 102",
        "dropped 103",
        "late 104",
        "wait_us 105000",
        "long_waits 106",
        "owed_tiles 107 (108000 us)",
        "max_empty_us 109000",
        "shown_over_older_gone 110",
        "late_pool_readback 111 (dropped_epoch 112)",
        "refused (holes 201, imm 202, state 203, coherent 204, pool_tile 205, tracked_write 206, zero_heap 207, maker 208, stopped 209)",
        "drops refused 210 (given up 211)",
    ] {
        assert!(line.contains(needle), "missing {needle:?} in {line:?}");
    }
    let info = super::super::super::page_view::ViewInfo { held_bytes: 3 << 16, orphaned_bytes: 1 << 16, lost: 5, ..Default::default() };
    assert_eq!(
        pv.sample().line(Ok(info)),
        "sparse page views: live=1 leaving=1 gone=0 dropped=103 drops_refused=210 given_up=211 stopped=false wine(held_KiB=192 orphaned_KiB=64 lost=5)"
    );
    assert!(pv.sample().line(Err(-1073741821)).ends_with("wine(QUERY failed 0xc0000003)"));
    let disabled: Option<PageViews> = None;
    assert_eq!(disabled.as_ref().map_or_else(String::new, PageViews::timing_summary), "");
}

/// Multi-batch step-5 submissions share a single wait budget (`long_waits == 1` across 3
/// batches of 4 when gated past 100 ms) and fall back to owed pool tiles cleanly, and
/// `mirror_writes_with_uma` handles `ShowOutcome::Late` both with pool fallback and when no
/// pool tile is available.
#[test]
fn views_shared_wait_budget_late_pool_fallback_and_mirror_writes_late() {
    use std::time::Duration;

    struct ResetBudgetOverrides;
    impl Drop for ResetBudgetOverrides {
        fn drop(&mut self) {
            STEP5_BATCH_SIZE.with(|c| c.set(None));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(None));
        }
    }

    unsafe {
        // (1) Shared wait budget across 3 step-5 batches of 4 (12 moved views, sparse queue
        //     gated, 100 ms limit): waits ONCE (`long_waits == 1`), all 12 late tiles become
        //     owed pool tiles in `mapped`, `again`/`emptied` empty, GPU bytes match after release.
        {
            let _reset = ResetBudgetOverrides;
            STEP5_BATCH_SIZE.with(|c| c.set(Some(4)));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(Duration::from_millis(100))));

            let Some(mut v) = Views::new(26) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake_gpu();
            v.commit(0, 24);
            let (w0, c0) = (v.w, v.c);
            for i in 0..12usize {
                let old_c = c0 + i * TILE;
                let new_c = c0 + (12 + i) * TILE;
                std::ptr::write_bytes(old_c as *mut u8, 0x10 + i as u8, TILE);
                std::ptr::write_bytes(new_c as *mut u8, 0xA0 + i as u8, TILE);
                let _ = v.insert_live_view(w0 + i * TILE, old_c);
                v.s.retarget(w0 + i * TILE, old_c, new_c, true);
            }

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("budget gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate sparse queue");

            v.submit(&[]);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(
                    pv.counts.long_waits, 1,
                    "all 3 step-5 batches must share one 100 ms budget (waited only once)"
                );
                assert_eq!(pv.counts.late, 12);
                assert_eq!(pv.counts.owed_tiles, 12);
                assert!(pv.again.is_empty(), "owed pool fallback must clear again");
                assert!(pv.emptied.is_empty(), "owed pool fallback must clear emptied");
                assert!(pv.live.is_empty());
            }
            for i in 0..12usize {
                assert!(v.s.mapped.contains_key(&(w0 + i * TILE)), "tile {i} must be in mapped");
            }

            gate.Signal(1).expect("release budget gate");
            assert!(v.s.wait_for(v.s.value));
            for i in 0..12usize {
                let got = v.gpu_bytes(&v.buf.clone(), i * TILE, 256);
                assert!(
                    got.iter().all(|&b| b == 0xA0 + i as u8),
                    "tile {i} GPU bytes did not match moved page after gate opened"
                );
            }
        }

        // (2a) `mirror_writes_with_uma` `ShowOutcome::Late` arm with pool fallback:
        //      whole-tile decommit (so `w0` is in `leaving`, not `again`), re-commit + write
        //      with dirty pages while sparse queue is gated -> step 4 unmaps behind gate,
        //      step 6 hits `Late` and allocates a pool tile showing the new bytes.
        {
            let _reset = ResetBudgetOverrides;
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(Duration::from_millis(25))));

            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w0, c0) = (v.w, v.c);
            std::ptr::write_bytes(c0 as *mut u8, 0x21, TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_ne!(VirtualFree(c0 as *mut c_void, TILE, MEM_DECOMMIT), 0);
            ctrl.decommit_cpu(c0);
            v.commit(0, 1);
            std::ptr::write_bytes(c0 as *mut u8, 0xAB, TILE);
            let dirty: Vec<usize> = (0..PAGES_PER_TILE).map(|p| c0 + p * PAGE).collect();

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("mw gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate sparse for mirror_writes");

            v.submit(&dirty);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.counts.late, 1, "mirror_writes must hit ShowOutcome::Late");
                assert!(v.s.mapped.contains_key(&w0), "late mirror_writes tile must fall back to pool tile");
                assert!(pv.again.is_empty());
                assert!(pv.emptied.is_empty());
            }
            gate.Signal(1).expect("release mw gate");
            assert!(v.s.wait_for(v.s.value));
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0xAB));
        }

        // (2b) `mirror_writes_with_uma` `ShowOutcome::Late` arm under `NoTilesGuard`:
        //      no pool tile available -> tile stays in `again` + `emptied` (not `refused`),
        //      and recovers as a live view once the gate opens.
        {
            let _reset = ResetBudgetOverrides;
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(Some(Duration::from_millis(25))));

            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w0, c0) = (v.w, v.c);
            std::ptr::write_bytes(c0 as *mut u8, 0x31, TILE);
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_ne!(VirtualFree(c0 as *mut c_void, TILE, MEM_DECOMMIT), 0);
            ctrl.decommit_cpu(c0);
            v.commit(0, 1);
            std::ptr::write_bytes(c0 as *mut u8, 0xCD, TILE);
            ctrl.cpu_wrote(c0, 0, TILE);
            let dirty: Vec<usize> = (0..PAGES_PER_TILE).map(|p| c0 + p * PAGE).collect();

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("mw notiles gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            v.s.queue.Wait(&gate, 1).expect("gate sparse for mirror_writes no_tiles");

            {
                let _no = NoTilesGuard::on();
                v.submit(&dirty);
            }
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.counts.late, 1);
                assert!(pv.again.contains(&w0));
                assert!(pv.emptied.contains(&w0));
                assert!(!v.s.refused.contains(&w0));
            }
            gate.Signal(1).expect("release mw notiles gate");
            assert!(v.s.wait_for(v.s.value));
            VIEW_WAIT_LIMIT_OVERRIDE.with(|c| c.set(None));
            assert_eq!(v.s.show_emptied_settled(None), 1);
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w0));
            ctrl.cpu_to_gpu();
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0xCD));
        }
    }
}

use super::*;

/// `take_tile` view reclaim, retarget-then-decommit/forget/decommit_range with 0 submits,
/// `commit_range` over live/leaving views (`Lazy::on(true)` and `Lazy::on(false)`),
/// `give_memory` over live views, `buffer_tiles` with/without `NO_TILES` and 64-tile batching,
/// `leak_views_on_replace`, and `to_zero`/`retry_pages` upload guards.
#[test]
fn views_take_tile_guards_commit_buffer_and_retarget_decommit() {
    use std::time::{Duration, Instant};

    struct ResetFailHeaps;
    impl Drop for ResetFailHeaps {
        fn drop(&mut self) {
            FAIL_HEAPS.with(|c| c.set(0));
        }
    }

    unsafe {
        // 1) `take_tile` under STATE with `FAIL_HEAPS = 1` drops a marked finished batch before
        //    retrying `CreateHeap` while leaving `again` untouched; with a never-finishing
        //    queue and `FAIL_HEAPS = 2`, refuses immediately without waiting.
        {
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _reset = ResetFailHeaps;
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });

            // w0: already-marked finished batch in `gone`.
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            v.s.page_views.as_mut().unwrap().gone[0].behind.asked = true;

            // w1: moved view in `leaving` + `again` (must stay untouched by `take_tile`).
            let _ = v.insert_live_view(w0 + TILE, c0 + TILE);
            v.s.retarget(w0 + TILE, c0 + TILE, c0 + 2 * TILE, true);

            FAIL_HEAPS.with(|c| c.set(1));
            let got = v.s.take_tile();
            assert!(got.is_some(), "take_tile retry after dropping finished view batch should succeed");
            assert_eq!(ctrl.drop_requests_total(), 1, "finished batch must drop before 2nd CreateHeap");
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.leaving.len(), 1);
            assert_eq!(pv.again.len(), 1, "take_tile must not unmap `again` views");

            // Never-finishing title queue + FAIL_HEAPS = 2 -> refuses immediately.
            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("never gate");
            let _unblock = SignalOnDrop(gate.clone(), 1);
            let _ = v.insert_live_view(w0 + 2 * TILE, c0 + 3 * TILE);
            v.s.source_decommitted_in(c0 + 3 * TILE, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            {
                let b = v.s.page_views.as_mut().unwrap().gone.back_mut().unwrap();
                b.behind.asked = true;
                b.behind.marks.push((gate, 1));
            }
            v.s.free.clear();
            FAIL_HEAPS.with(|c| c.set(2));
            let t0 = Instant::now();
            let got2 = v.s.take_tile();
            assert!(got2.is_none(), "take_tile must refuse when both CreateHeap attempts fail");
            assert!(t0.elapsed() < Duration::from_millis(200), "take_tile waited {:?} on never-finishing batch", t0.elapsed());
            assert_eq!(ctrl.drop_requests_total(), 1);
        }

        // 2) No submit at all: view over c1 -> `retarget` to c2 -> in turn:
        //    (a) `source_decommitted_in(c2, TILE)`
        //    (b) `forget_mirrors_in(c2, c2 + TILE)`
        //    (c) `decommit_range(w, TILE)`
        //    In every case the worker unmaps `w` and drops `c1` with 0 submits.
        for case in 0..3usize {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w, c1, c2) = (v.w, v.c, v.c + TILE);
            let _ = v.insert_live_view(w, c1);
            v.s.retarget(w, c1, c2, true);
            match case {
                0 => v.s.source_decommitted_in(c2, TILE),
                1 => v.s.forget_mirrors_in(c2, c2 + TILE),
                _ => v.s.decommit_range(w, TILE),
            }
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker(snap);
            worker.wake();
            worker.wait_until(
                |s| {
                    let pv = s.page_views.as_ref().unwrap();
                    pv.live.is_empty() && pv.leaving.is_empty() && pv.gone.is_empty()
                },
                &format!("case {case}: worker must unmap w and drop c1 with 0 submits"),
            );
            assert_eq!(ctrl.drop_requests_total(), 1, "case {case}");
            assert_eq!(ctrl.info().held_bytes, 0, "case {case}");
        }

        // 3) Commit at `w` over a live view (both `Lazy::on(true)` and `Lazy::on(false)`):
        //    no submit -> `w` in neither `live` nor `leaving`, record in `gone`, zeros after
        //    fence, `c` unchanged after 2 submits; then `give_memory` + submit + GPU pattern
        //    stays intact after a 2nd submit.
        let tier2 = {
            let dev = test_device();
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            !software(&dev)
                && dev
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS,
                        &mut o as *mut _ as *mut c_void,
                        std::mem::size_of_val(&o) as u32,
                    )
                    .is_ok()
                && o.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
        };
        let modes: &[bool] = if tier2 { &[false, true] } else { &[false] };
        for &lazy_on in modes {
            let _lazy = Lazy::on(lazy_on);
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0xA5, TILE);
            let _ = v.insert_live_view(w, c);
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0xA5));

            // Commit OS pages at `w` (all zeros) and notify sparse without a submit.
            assert!(!VirtualAlloc(w as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            v.s.commit_range(w, TILE);
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(!pv.live.contains_key(&w) && !pv.leaving.contains_key(&w));
                assert_eq!(pv.gone.len(), 1);
            }
            assert!(v.s.wait_for(v.s.value));
            // Before any submit, after the unmap fence, `w` reads zeros on Tier-2+ (`gpu_bytes`
            // flushes pending mappings; with `Lazy::on(true)` the tile stays `LAZY`).
            if tier2 {
                let zero_check = v.gpu_bytes(&v.buf.clone(), 0, 256);
                assert!(zero_check.iter().all(|&b| b == 0), "lazy={lazy_on}: expected zeros at w after commit");
            }
            v.submit(&[]);
            v.submit(&[]);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.gone.len(), 1, "lazy={lazy_on}: record must still live in gone for gpu_to_cpu");
                assert_eq!(pv.counts.guard, 0, "lazy={lazy_on}: clear must hit pool tile, not upload guard");
            }
            assert!(v.s.wait_for(v.s.value));
            ctrl.gpu_to_cpu();
            assert!(
                v.cpu_tile(0).iter().all(|&b| b == 0xA5),
                "lazy={lazy_on}: c's CPU bytes must remain untouched"
            );

            // `give_memory(w)` + submit -> GPU pattern written at `w` survives a second submit.
            v.s.give_memory(&[(w, TILE)]);
            v.submit(&[]);
            assert_ne!(v.s.mapped[&w].pool, LAZY);
            let pat = vec![0x5Cu8; 256];
            let tq = v.title.clone();
            v.gpu_fill(&tq, 0, &pat);
            v.submit(&[]);
            assert_eq!(v.gpu_bytes(&v.buf.clone(), 0, 256), pat, "lazy={lazy_on}: GPU pattern lost");
        }

        // 3b) Commit guard directly under `Lazy::on(false)` + `NoTilesGuard` (where `insert_tile`
        //     is never reached): `w` must still be unmapped immediately, reading zeros on Tier 2+.
        {
            let _lazy = Lazy::on(false);
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0xA5, TILE);
            let _ = v.insert_live_view(w, c);
            assert!(!VirtualAlloc(w as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            {
                let _no = NoTilesGuard::on();
                v.s.commit_range(w, TILE);
            }
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(!pv.live.contains_key(&w));
                assert!(!pv.leaving.contains_key(&w));
                assert!(!pv.again.contains(&w));
                assert!(!v.s.mapped.contains_key(&w));
                assert_eq!(pv.gone.len(), 1);
                assert_eq!(pv.counts.unmap_calls, 1);
            }
            assert!(v.s.wait_for(v.s.value));
            if tier2 {
                assert!(
                    v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0),
                    "unmapped tile with NO_TILES must read zeros on Tier 2+"
                );
            }
            ctrl.gpu_to_cpu();
            assert!(v.cpu_tile(0).iter().all(|&b| b == 0xA5));
        }

        // 3c) 8 neighbouring live views committed in one `commit_range`: 1 unmap call, 8 tiles, 1 batch.
        for &lazy_on in modes {
            let _lazy = Lazy::on(lazy_on);
            let Some(mut v) = Views::new(10) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            for i in 0..8usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            assert!(!VirtualAlloc(w0 as *const c_void, 8 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            v.s.commit_range(w0, 8 * TILE);
            v.s.views_are_apart();
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.counts.unmap_calls, 1, "lazy={lazy_on}: 8 neighbouring views must unmap in 1 call");
            assert_eq!(pv.counts.unmap_tiles, 8, "lazy={lazy_on}");
            assert_eq!(pv.gone.len(), 1, "lazy={lazy_on}");
        }

        // 4) `drop_mirror(w)` of the ONLY link (so `mirror_src` is empty), then `commit_range`
        //    at `w` before any flush: `w` not in `leaving`; `FakeViewMaker::mapping_queued`
        //    asserts the unmap precedes the pool mapping.
        {
            let _lazy = Lazy::on(false);
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            let _ = v.insert_live_view(w, c);
            v.s.drop_mirror(w);
            assert!(v.s.mirror_src.is_empty());
            assert!(v.s.page_views.as_ref().unwrap().leaving.contains_key(&w));

            assert!(!VirtualAlloc(w as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            v.s.commit_range(w, TILE);
            assert!(v.s.page_views.as_ref().unwrap().called.contains_key(&w));
            assert!(!v.s.page_views.as_ref().unwrap().leaving.contains_key(&w));
            v.s.flush_pending();
            v.s.views_are_apart();
        }

        // 5) `give_memory([(w, TILE)])` over a live view + submit: view stays live, 0 unmaps,
        //    GPU copy into `w` lands in `c` (synced via `ctrl.gpu_to_cpu()`).
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            let _ = v.insert_live_view(w, c);
            v.s.give_memory(&[(w, TILE)]);
            v.submit(&[]);
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.live.contains_key(&w));
            assert_eq!(pv.counts.unmap_calls, 0);
            let pat = vec![0x3Du8; 256];
            let tq = v.title.clone();
            v.gpu_fill(&tq, 0, &pat);
            ctrl.gpu_to_cpu();
            assert_eq!(&v.cpu_tile(0)[..256], &pat[..]);
        }

        // 6-8) Buffer over live view with/without `NO_TILES`, refused recovery, and 64-tile
        //      batching in both `Lazy::on(false)` and `Lazy::on(true)` modes.
        for &lazy_on in modes {
            let _lazy = Lazy::on(lazy_on);

            // 6) Buffer over live view with `NO_TILES`: stays live, bytes right, 0 unmaps.
            //    Allow tiles + `buffer_tiles` + submit: pool tile (`mapping_queued` checks order).
            {
                let Some(mut v) = Views::new(4) else {
                    return crate::gpu::recomp::runner::skip_test("no reserved buffers");
                };
                let _ctrl = v.attach_fake_gpu();
                v.commit(0, 1);
                let (w, c) = (v.w, v.c);
                std::ptr::write_bytes(c as *mut u8, 0x4E, TILE);
                let _ = v.insert_live_view(w, c);
                {
                    let _no = NoTilesGuard::on();
                    let tiles = v.s.buffer_tiles(w, TILE);
                    assert!(tiles.is_empty());
                }
                {
                    let pv = v.s.page_views.as_ref().unwrap();
                    assert!(pv.live.contains_key(&w), "lazy={lazy_on}: live view must survive NO_TILES buffer_tiles");
                    assert_eq!(pv.counts.unmap_calls, 0);
                }
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x4E));

                // Allow tiles -> buffer replaces view cleanly (FakeViewMaker::mapping_queued checks order).
                v.s.no_memory = None;
                let tiles = v.s.buffer_tiles(w, TILE);
                assert_eq!(tiles.len(), 1);
                assert!(v.s.page_views.as_ref().unwrap().called.contains_key(&w));
                v.submit(&[]);
                assert!(v.s.mapped.contains_key(&w));
                assert!(!v.s.page_views.as_ref().unwrap().live.contains_key(&w));
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x4E));
            }

            // 7) Live view -> `drop_mirror(w)` (pair still exists) -> `NO_TILES` -> `buffer_tiles`
            //    -> submit -> `w` in `refused`. Allow tiles, clear `no_memory`, submit with NO CPU
            //    write -> `w` recovers cleanly (as a live page view when allowed, or as a pool tile
            //    when the maker refuses views), showing `c`.
            {
                let Some(mut v) = Views::new(4) else {
                    return crate::gpu::recomp::runner::skip_test("no reserved buffers");
                };
                let ctrl = v.attach_fake_gpu();
                v.commit(0, 1);
                let (w, c) = (v.w, v.c);
                std::ptr::write_bytes(c as *mut u8, 0x91, TILE);
                ctrl.cpu_wrote(c, 0, TILE);
                let _ = v.insert_live_view(w, c);
                v.s.drop_mirror(w);
                {
                    let _no = NoTilesGuard::on();
                    let _ = v.s.buffer_tiles(w, TILE);
                    v.submit(&[]);
                }
                assert!(v.s.refused.contains(&w), "lazy={lazy_on}: linked tile with no view and NO_TILES must enter refused");
                v.s.no_memory = None;
                v.submit(&[]);
                assert!(
                    v.s.page_views.as_ref().unwrap().live.contains_key(&w),
                    "lazy={lazy_on}: refused tile must recover as a live page view after no_memory clears"
                );
                assert!(!v.s.refused.contains(&w));
                ctrl.cpu_to_gpu();
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x91));

                // Companion check: when the maker refuses views, `retry_refused` falls back to a pool tile.
                v.s.drop_mirror(w);
                ctrl.set_refuse_all_maps(true);
                {
                    let _no = NoTilesGuard::on();
                    let _ = v.s.buffer_tiles(w, TILE);
                    v.submit(&[]);
                }
                assert!(v.s.refused.contains(&w));
                v.s.no_memory = None;
                v.submit(&[]);
                assert!(
                    v.s.mapped.contains_key(&w),
                    "lazy={lazy_on}: refused tile must recover as a pool tile when maker refuses views"
                );
                assert!(!v.s.refused.contains(&w));
                assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x91));
            }

            // 8) Buffer over 64 neighbouring live views -> 1 unmap call (and 64 tiles).
            {
                let Some(mut v) = Views::new(66) else {
                    return crate::gpu::recomp::runner::skip_test("no reserved buffers");
                };
                let _ctrl = v.attach_fake();
                let (w0, c0) = (v.w, v.c);
                for i in 0..64usize {
                    let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
                }
                let calls_before = tile_calls();
                let tiles = v.s.buffer_tiles(w0, 64 * TILE);
                let calls_after = tile_calls();
                assert_eq!(tiles.len(), 64);
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.counts.unmap_calls, 1, "lazy={lazy_on}: 64 neighbouring views must unmap in 1 call");
                assert_eq!(pv.counts.unmap_tiles, 64);
                let unmap_calls_delta = (calls_after[2] - calls_before[2]) + (calls_after[6] - calls_before[6]);
                assert!(unmap_calls_delta >= 1, "TILE_CALLS must record the unmap call");
            }
        }

        // 9) `leak_views_on_replace` over a state with live views -> 0 drops.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let _ = v.insert_live_view(v.w, v.c);
            let _ = v.insert_live_view(v.w + TILE, v.c + TILE);
            let mut slot = Some(std::mem::replace(&mut v.s, new_state(&v.dev, Vec::new()).expect("empty")));
            let leaked = leak_views_on_replace(&mut slot);
            assert_eq!(leaked, 2);
            assert_eq!(ctrl.drop_calls(), 0, "replacing state must leak views with 0 DROP calls");
            if let Some(s) = slot.take() {
                s.wait_for(s.value);
                drop(s);
            }
        }

        // 10) `to_zero` and `retry_pages` forced to name a live view -> guard increments,
        //     view stays live, and `c`'s bytes are untouched.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            v.commit(0, 1);
            let (w, c) = (v.w, v.c);
            std::ptr::write_bytes(c as *mut u8, 0xCC, TILE);
            let _ = v.insert_live_view(w, c);

            // Force `to_zero` and `retry_pages` to name `w`.
            v.s.to_zero.insert((w, TILE));
            v.s.retry_pages.push(w);
            v.submit(&[]);
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.counts.guard >= 2, "both to_zero and retry_pages guards must fire (got {})", pv.counts.guard);
            assert!(pv.live.contains_key(&w));
            assert!(v.s.wait_for(v.s.value));
            ctrl.gpu_to_cpu();
            assert!(v.cpu_tile(0).iter().all(|&b| b == 0xCC));
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0xCC));
        }
    }
}

/// Covers submit step-4 batching order, pre-created queue fences, `retarget` preserving
/// `emptied`, partial decommit, `remap_mirrors`, dirty-page & `later` guards,
/// `alias_physical_tile` refusal on unlinked `leaving`, `called` recording across all non-view
/// paths + `prune_called`, whole-call DROP errors & forced refusals, and worker spawn failure.
#[test]
fn views_state_transitions_step4_batching_retarget_emptied_drop_errors_and_worker_start() {
    use std::time::{Duration, Instant};

    struct ResetFailWorkerSpawn;
    impl Drop for ResetFailWorkerSpawn {
        fn drop(&mut self) {
            FAIL_VIEW_WORKER_SPAWN.with(|c| c.set(false));
        }
    }

    unsafe {
        // 1) Step-4 `flush_views` runs BEFORE `map_mirrors` / `mirror_writes`, AND `note_queue`
        //    pre-creates the queue fence entry on submit before any view is retired.
        {
            let Some(mut v) = Views::new(66) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            let (w0, c0) = (v.w, v.c);
            let q_key = v.title.as_raw() as usize;
            assert!(!v.s.queue_fences.contains_key(&q_key));
            v.submit(&[]);
            assert!(
                v.s.queue_fences.contains_key(&q_key),
                "submitting while page_views is Some must pre-create queue_fences entry"
            );

            v.commit(0, 64);
            for i in 0..64usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            v.s.source_decommitted_in(c0, 64 * TILE);
            for i in 0..64usize {
                ctrl.decommit_cpu(c0 + i * TILE);
            }
            // Re-write all 64 pages and submit them in `dirty` with 0 worker passes: step 4
            // must flush all 64 leaving views in ONE unmap call and ONE batch before
            // `mirror_writes` shows all 64 anew as page views.
            let mut dirty = Vec::with_capacity(64 * PAGES_PER_TILE);
            for i in 0..64usize {
                std::ptr::write_bytes((c0 + i * TILE) as *mut u8, 0x61 + (i as u8 & 0x1F), TILE);
                for p in 0..PAGES_PER_TILE {
                    dirty.push(c0 + i * TILE + p * PAGE);
                }
            }
            v.submit(&dirty);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!(pv.counts.unmap_calls, 1, "step-4 flush_views must batch all 64 retired views into 1 unmap call");
                assert_eq!(pv.counts.unmap_tiles, 64);
                assert_eq!(pv.gone.len(), 1);
                assert_eq!(pv.live.len(), 64, "step-6 mirror_writes must re-show all 64 as live page views");
                assert_eq!(v.s.mirrored, 0);
            }
            assert!(v.gpu_bytes(&v.buf.clone(), 0, 256).iter().all(|&b| b == 0x61));
            assert!(v.gpu_bytes(&v.buf.clone(), 63 * TILE, 256).iter().all(|&b| b == (0x61 + (63u8 & 0x1F))));
        }

        // 2) `retarget` on a tile already in `emptied` keeps it in `emptied`; without the
        //    stage-2 flush, a second `retarget` leaves `emptied` empty.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _ = v.insert_live_view(w0, c0);
            v.s.retarget(w0, c0, c0 + TILE, true);
            assert_eq!(v.s.flush_views_including_again(), 1);
            assert!(v.s.page_views.as_ref().unwrap().emptied.contains(&w0));
            v.s.retarget(w0, c0 + TILE, c0 + 2 * TILE, true);
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(pv.again.contains(&w0));
                assert!(pv.emptied.contains(&w0), "retarget must keep an already-emptied tile in emptied");
                assert!(!pv.leaving.contains_key(&w0));
            }

            // Counter-case: second retarget without stage-2 flush leaves `emptied` empty.
            let w1 = w0 + TILE;
            let _ = v.insert_live_view(w1, c0);
            v.s.retarget(w1, c0, c0 + TILE, true);
            v.s.retarget(w1, c0 + TILE, c0 + 2 * TILE, true);
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(pv.again.contains(&w1));
                assert!(!pv.emptied.contains(&w1));
                assert!(pv.leaving.contains_key(&w1));
            }
        }

        // 3) Partial decommit of a live view -> `leaving` + `again`, link kept, `flush_views == 0`.
        //    Dirty submit and manual `later` entry over a live view -> stays live, 0 unmaps.
        //    `alias_physical_tile` on an unlinked `leaving` tile over a pinned pool tile -> false.
        {
            let Some(mut v) = Views::new(6) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 3);
            let (w0, c0) = (v.w, v.c);

            // Partial decommit at c0 + 3 * PAGE.
            let _ = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0 + 3 * PAGE, PAGE);
            v.s.views_are_apart();
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(!pv.live.contains_key(&w0));
                assert!(pv.leaving.contains_key(&w0));
                assert!(pv.again.contains(&w0));
                assert_eq!(v.s.mirror_src.get(&w0), Some(&c0));
            }
            assert_eq!(v.s.flush_views(), 0, "leaving+again tile must not be unmapped by stage-1 flush_views");

            // CPU write + dirty submit + manual `later` entry over a live view -> stays live
            // (while the first submit's Step 5 unmaps and re-shows `w0` from `leaving + again`).
            let (w1, c1) = (w0 + TILE, c0 + TILE);
            let _ = v.insert_live_view(w1, c1);
            std::ptr::write_bytes(c1 as *mut u8, 0x77, TILE);
            let dirty_c1: Vec<usize> = (0..PAGES_PER_TILE).map(|p| c1 + p * PAGE).collect();
            v.submit(&dirty_c1);
            let unmaps_after_step5 = v.s.page_views.as_ref().unwrap().counts.unmap_calls;
            assert_eq!(unmaps_after_step5, 1, "first submit Step 5 must unmap only w0 from leaving+again");
            assert!(v.s.page_views.as_ref().unwrap().live.contains_key(&w0), "w0 must be re-shown live by Step 5");
            v.s.later.push_back((w1, c1));
            v.submit(&[]);
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(pv.live.contains_key(&w1), "dirty submit / later must keep live view intact");
                assert_eq!(v.s.mirrored, 0);
                assert_eq!(pv.counts.unmap_calls, unmaps_after_step5, "live view must not be unmapped by dirty submit or later");
            }

            // `alias_physical_tile` on unlinked `leaving` tile `w2` over pinned pool tile `old`.
            let w2 = w0 + 2 * TILE;
            let w_old = w0 + 3 * TILE;
            let old_tiles = v.s.buffer_tiles(w_old, TILE);
            assert_eq!(old_tiles.len(), 1);
            let old_pool = old_tiles[0].1;
            *v.s.pinned.entry(old_pool).or_default() += 1;
            let _ = v.insert_live_view(w2, c0 + 2 * TILE);
            v.s.drop_mirror(w2);
            assert!(!v.s.mirror_src.contains_key(&w2));
            assert!(v.s.page_views.as_ref().unwrap().leaving.contains_key(&w2));
            assert!(
                !v.s.alias_physical_tile(Some(w_old), 0, w2),
                "alias_physical_tile must refuse an unlinked leaving view tile"
            );
            assert!(!v.s.mapped.contains_key(&w2));
            assert!(v.s.page_views.as_ref().unwrap().leaving.contains_key(&w2));
            let gone_before = v.s.page_views.as_ref().unwrap().gone.len();
            assert!(!VirtualAlloc(w2 as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
            v.s.commit_range(w2, TILE);
            assert!(!v.s.page_views.as_ref().unwrap().leaving.contains_key(&w2));
            assert_eq!(v.s.page_views.as_ref().unwrap().gone.len(), gone_before + 1);
            v.s.pinned.remove(&old_pool);
        }

        // 4) `remap_mirrors` with real page mappings on live views: remap to another page
        //    (`leaving` + `again`, not in `later`) and remap to nothing (`leaving`, unlinked,
        //    neither `again` nor `emptied`).
        if let Some((mut pages, h)) = home_pages(2) {
            if let Some(mut v) = Views::new(4) {
                let _ctrl = v.attach_fake();
                v.commit(0, 2);
                let (w0, c0) = (v.w, v.c);
                let w1 = w0 + TILE;
                let c1 = c0 + TILE;
                let _ = v.insert_live_view(w0, c0);
                let _ = v.insert_live_view(w1, c1);
                // Register both tiles in MIRROR_ASKED so `take_remaps` picks them up.
                let _ = map_mirror(w0, TILE);
                let _ = map_mirror(w1, TILE);

                // Remap w0 -> pool page 0 (`h`), unmap w1 -> nothing.
                map_pages_at(w0, &[[0, 0, 1], [2, 0, 1]], h, 2);
                v.take_remaps(2);
                assert_eq!(v.s.remaps, vec![w0, w1]);
                v.s.remap_mirrors();
                v.s.views_are_apart();
                {
                    let pv = v.s.page_views.as_ref().unwrap();
                    assert!(pv.leaving.contains_key(&w0));
                    assert!(pv.again.contains(&w0));
                    assert_eq!(v.s.mirror_src.get(&w0), Some(&h));
                    assert!(!v.s.later.iter().any(|&(w, _)| w == w0), "remapped live view must enter again, not later");

                    assert!(pv.leaving.contains_key(&w1));
                    assert!(!v.s.mirror_src.contains_key(&w1));
                    assert!(!pv.again.contains(&w1));
                    assert!(!pv.emptied.contains(&w1));
                }
                assert_eq!(crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr()), 1);
            } else {
                let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 2, pages.as_mut_ptr());
                crate::gpu::recomp::runner::skip_test("no reserved buffers");
            }
        } else {
            crate::gpu::recomp::runner::skip_test("no sparse homes");
        }

        // 5) `called` recorded by `flush_pending`, `flush_parked_impl`, `demote_texture_tiles_for`,
        //    and `ensure_mapped` detach while sparse queue is gated, plus `prune_called` above 4096.
        {
            let _lazy = Lazy::on(false);
            let Some(mut v) = Views::new(8) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            let w0 = v.w;
            assert!(!VirtualAlloc(w0 as *const c_void, 4 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());

            let gate: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("called gate");
            let _unblock = SignalOnDrop(gate.clone(), 4);

            // (a) `flush_pending`
            v.s.queue.Wait(&gate, 1).expect("gate 1");
            v.s.commit_range(w0, TILE);
            v.s.flush_pending();
            let done1 = super::super::super::real::fence_completed(&v.s.fence);
            assert!(!v.s.page_views.as_ref().unwrap().is_settled(w0, done1), "flush_pending must record called[w0]");
            gate.Signal(1).expect("sig 1");
            assert!(v.s.wait_for(v.s.value));
            assert!(v.s.page_views.as_ref().unwrap().is_settled(w0, super::super::super::real::fence_completed(&v.s.fence)));

            // (b) `flush_parked_impl`
            v.s.queue.Wait(&gate, 2).expect("gate 2");
            v.s.page_views.as_mut().unwrap().called.remove(&w0);
            v.s.decommit_range(w0, TILE);
            assert!(v.s.flush_parked());
            let done2 = super::super::super::real::fence_completed(&v.s.fence);
            assert!(!v.s.page_views.as_ref().unwrap().is_settled(w0, done2), "flush_parked must record called[w0]");
            gate.Signal(2).expect("sig 2");
            assert!(v.s.wait_for(v.s.value));

            // (c) `demote_texture_tiles_for`
            let w1 = w0 + TILE;
            v.s.commit_range(w1, TILE);
            v.s.flush_pending();
            assert!(v.s.wait_for(v.s.value));
            v.s.page_views.as_mut().unwrap().called.remove(&w1);
            v.s.queue.Wait(&gate, 3).expect("gate 3");
            assert_eq!(v.s.demote_texture_tiles_for(w1, TILE), 1);
            let done3 = super::super::super::real::fence_completed(&v.s.fence);
            assert!(!v.s.page_views.as_ref().unwrap().is_settled(w1, done3), "demote must record called[w1]");
            gate.Signal(3).expect("sig 3");
            assert!(v.s.wait_for(v.s.value));

            // (d) `ensure_mapped` detach: aliased parked tile `w3` (whose pool tile is still
            //     held by `w2`) detached when `take_tile` fails under `Lazy::on(false) + NO_TILES`.
            let w2 = w0 + 2 * TILE;
            let w3 = w0 + 3 * TILE;
            v.s.commit_range(w2, TILE);
            v.s.flush_pending();
            assert!(v.s.wait_for(v.s.value));
            let p2 = v.s.mapped[&w2].pool;
            *v.s.pinned.entry(p2).or_default() += 1;
            assert!(v.s.alias_physical_tile(Some(w2), 0, w3), "setup alias for detach test");
            v.s.flush_pending();
            assert!(v.s.wait_for(v.s.value));
            v.s.decommit_range(w3, TILE);
            assert!(v.s.parked.contains_key(&w3));
            v.s.page_views.as_mut().unwrap().called.remove(&w3);
            v.s.queue.Wait(&gate, 4).expect("gate 4");
            {
                let _no = NoTilesGuard::on();
                v.s.commit_range(w3, TILE);
            }
            assert!(
                v.s.page_views.as_ref().unwrap().called.contains_key(&w3),
                "ensure_mapped detach must record called[w3]"
            );
            let done4 = super::super::super::real::fence_completed(&v.s.fence);
            assert!(!v.s.page_views.as_ref().unwrap().is_settled(w3, done4), "ensure_mapped detach must be unsettled while gated");
            gate.Signal(4).expect("sig 4");
            assert!(v.s.wait_for(v.s.value));
            assert!(v.s.page_views.as_ref().unwrap().is_settled(w3, super::super::super::real::fence_completed(&v.s.fence)));
            v.s.pinned.remove(&p2);

            // (e) `prune_called` with 4097 reached entries + 1 open entry above current fence.
            let future_val = v.s.value + 100;
            {
                let pv = v.s.page_views.as_mut().unwrap();
                pv.called.clear();
                for k in 0..4097usize {
                    pv.called.insert(0x1_0000_0000 + k * TILE, 1);
                }
                pv.called.insert(0x2_0000_0000, future_val);
            }
            v.submit(&[]);
            let pv = v.s.page_views.as_ref().unwrap();
            assert_eq!(pv.called.len(), 1, "prune_called must drop all reached entries and keep only the open one");
            assert_eq!(pv.called.get(&0x2_0000_0000), Some(&future_val));
        }

        // 6) Whole-call DROP `Err` transient retry + persistent failure leak/stop + forced refusal.
        {
            let Some(mut v) = Views::new(6) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            let (w0, c0) = (v.w, v.c);
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });

            // (a) Transient whole-call `Err` once: scratch capacity preserved, maker-wide
            //     `drop_retry_at` set while `has_marked_batch()` stays true so callers wait
            //     out the short pause, then retried and dropped once.
            let (_, off0) = v.insert_live_view(w0, c0);
            v.s.source_decommitted_in(c0, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            ctrl.set_fail_next_drops(1, -1073741823);
            assert_eq!(v.s.views_pass(), 0);
            {
                let pv = v.s.page_views.as_mut().unwrap();
                assert!(pv.drop_entries.capacity() >= super::super::super::page_view::MAX_BATCH);
                assert_eq!(pv.drop_err_streak, 1);
                assert!(!pv.stopped);
                assert!(pv.drop_retry_at.is_some());
                assert!(pv.has_marked_batch(), "paused batch still counts as work that can progress");
                pv.drop_retry_at = Some(Instant::now() + Duration::from_secs(60));
            }
            let calls_during_pause = ctrl.drop_calls();
            assert_eq!(v.s.views_pass(), 0, "pass during maker-wide pause must not call DROP");
            assert_eq!(ctrl.drop_calls(), calls_during_pause);
            v.s.page_views.as_mut().unwrap().drop_retry_at = None;
            assert_eq!(v.s.views_pass(), 1, "second pass must succeed once transient error clears");
            assert_eq!(v.s.page_views.as_ref().unwrap().drop_err_streak, 0);
            assert!(v.s.page_views.as_ref().unwrap().drop_retry_at.is_none());
            assert_eq!(ctrl.count_of(off0), 0);

            // (b) Per-entry refusals: asked again after a pause and dropped; a view that is refused
            //     each time is given up in the end, its memory kept, and never asked for again.
            for (tile, refusals) in [(1, 2u32), (3, MAX_DROP_REFUSALS)] {
                let (_, off1) = v.insert_live_view(w0 + tile * TILE, c0 + tile * TILE);
                v.s.source_decommitted_in(c0 + tile * TILE, TILE);
                assert_eq!(v.s.flush_views(), 1);
                assert!(v.s.wait_for(v.s.value));
                let before = v.s.page_views.as_ref().unwrap().counts.refused_drops;
                for n in 1..=refusals {
                    ctrl.set_force_refuse_next_drops(1);
                    assert_eq!(v.s.views_pass(), 0);
                    let pv = v.s.page_views.as_mut().unwrap();
                    assert_eq!(pv.counts.refused_drops, before + n as u64);
                    assert_eq!(pv.has_marked_batch(), n < MAX_DROP_REFUSALS);
                    if n == MAX_DROP_REFUSALS {
                        break;
                    }
                    assert_eq!(pv.gone.len(), 1);
                    pv.gone[0].retry_at = Some(Instant::now() + Duration::from_secs(60));
                    let calls = ctrl.drop_calls();
                    assert_eq!(v.s.views_pass(), 0);
                    assert_eq!(ctrl.drop_calls(), calls, "not asked during the pause");
                    v.s.page_views.as_mut().unwrap().gone[0].retry_at = None;
                }
                let given_up = refusals == MAX_DROP_REFUSALS;
                assert_eq!(v.s.views_pass(), if given_up { 0 } else { 1 });
                let pv = v.s.page_views.as_ref().unwrap();
                assert_eq!((pv.counts.leaked_drops, pv.gone.len()), (given_up as u64, 0));
                assert_eq!(ctrl.count_of(off1), given_up as usize);
            }

            // (c) Persistent whole-call `Err`: after 8 consecutive failures, batch is marked
            //     failed, `stopped` is set, and no further DROP calls happen.
            let (_, off2) = v.insert_live_view(w0 + 2 * TILE, c0 + 2 * TILE);
            v.s.source_decommitted_in(c0 + 2 * TILE, TILE);
            assert_eq!(v.s.flush_views(), 1);
            assert!(v.s.wait_for(v.s.value));
            ctrl.set_fail_next_drops(20, -1073741823);
            for attempt in 1..=8u32 {
                assert_eq!(v.s.views_pass(), 0);
                let pv = v.s.page_views.as_mut().unwrap();
                assert_eq!(pv.drop_err_streak, attempt);
                if attempt < 8 {
                    assert!(!pv.stopped);
                    assert!(pv.drop_retry_at.is_some());
                    pv.drop_retry_at = None;
                }
            }
            {
                let pv = v.s.page_views.as_ref().unwrap();
                assert!(pv.stopped, "repeated whole-call DROP failures must stop new views");
                assert!(!pv.has_active_gone());
                assert!(!pv.has_marked_batch());
                assert!(pv.gone.back().unwrap().behind.failed);
            }
            let calls_at_stop = ctrl.drop_calls();
            assert_eq!(v.s.views_pass(), 0);
            assert_eq!(ctrl.drop_calls(), calls_at_stop, "failed batch must not retry again");
            assert_eq!(ctrl.count_of(off2), 1);
        }

        // 7) Worker spawn failure during `prepare_page_views_for_global`: disables `page_views`
        //    and `reclaim_views` returns false immediately without waiting.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            assert!(v.s.page_views.is_some());
            let _fail_spawn = ResetFailWorkerSpawn;
            FAIL_VIEW_WORKER_SPAWN.with(|c| c.set(true));
            assert!(!prepare_page_views_for_global(&mut v.s));
            assert!(v.s.page_views.is_none(), "failed worker spawn must disable page_views");
            let t0 = Instant::now();
            assert!(!reclaim_views(Duration::from_secs(2)));
            assert!(t0.elapsed() < Duration::from_secs(1), "reclaim_views must return immediately when worker is not running");
        }
    }
}

/// When an unshown physical page moves between `tile_shows` and `link_mirror` inside
/// `remap_mirrors`, the post-link re-check loop must detect the move and relink the tile to
/// the page's new place (preserving `again` for retired views).
#[test]
fn remap_mirrors_follows_page_move_between_tile_shows_and_link_mirror() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE};
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const PAGE_GRAPHICS_RW: u32 = PAGE_READWRITE | 0x2000;
    unsafe {
        let Some((mut pages, h)) = home_pages(1) else {
            return crate::gpu::recomp::runner::skip_test("no unified memory");
        };
        let Some(mut v) = Views::new(4) else {
            let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
            return crate::gpu::recomp::runner::skip_test("no reserved buffers");
        };
        let _ctrl = v.attach_fake();
        let p = pages[0];
        std::ptr::write_volatile(h as *mut u32, 0x1122_3344);
        let dst = crate::hle::kernelx::VirtualAlloc(
            std::ptr::null_mut(),
            2 * TILE,
            MEM_RESERVE | MEM_64K_PAGES,
            PAGE_GRAPHICS_RW,
        ) as usize;
        assert!(
            dst != 0
                && (crate::gpu::uma::get().is_some_and(|u| u.contains(dst))
                    || crate::hle::kernelx::in_graphics_reservation(dst))
        );

        let (w0, c0) = (v.w, v.c);
        v.commit(0, 1);

        // Case 1: plain remap where `p` moves `h -> dst` between `tile_shows(w0)` and `link_mirror`.
        map_pages_at(w0, &[[0, 0, 1]], h, 1);
        assert_eq!(tile_shows(w0), Under::Cpu(h));
        v.s.remaps.push(w0);
        BEFORE_REMAP_LINK.with(|f| {
            f.set(Some(Box::new(move || {
                let mut one = [p];
                let got = crate::hle::kernelx::MapTitlePhysicalPages(
                    dst as *mut c_void,
                    1,
                    0,
                    PAGE_READWRITE,
                    one.as_mut_ptr(),
                ) as usize;
                assert_eq!(got, dst);
            })));
        });
        v.s.remap_mirrors();
        assert_eq!(v.s.mirror_src.get(&w0), Some(&dst), "remap_mirrors must follow move from h to dst");
        assert!(v.s.later.iter().any(|&(w, c)| w == w0 && c == dst));
        assert!(!lock_sources(v.s.sources).shows(h, h + TILE));
        assert!(lock_sources(v.s.sources).shows(dst, dst + TILE));

        // Case 2: live view on `w0` (`c0`), remapped to `p` at `dst`, while `p` moves `dst -> dst + TILE`
        // between `tile_shows` and `link_mirror` (`dst` unlinked first so `dst` is unshown).
        v.s.drop_mirror(w0);
        assert!(!lock_sources(v.s.sources).shows(dst, dst + TILE));
        let _ = v.insert_live_view(w0, c0);
        v.s.remaps.push(w0);
        BEFORE_REMAP_LINK.with(|f| {
            f.set(Some(Box::new(move || {
                let mut one = [p];
                let got = crate::hle::kernelx::MapTitlePhysicalPages(
                    (dst + TILE) as *mut c_void,
                    1,
                    0,
                    PAGE_READWRITE,
                    one.as_mut_ptr(),
                ) as usize;
                assert_eq!(got, dst + TILE);
            })));
        });
        v.s.remap_mirrors();
        v.s.views_are_apart();
        assert_eq!(v.s.mirror_src.get(&w0), Some(&(dst + TILE)));
        assert!(v.s.page_views.as_ref().unwrap().again.contains(&w0));

        let mut zero = [0usize];
        let _ = crate::hle::kernelx::MapTitlePhysicalPages((dst + TILE) as *mut c_void, 1, 0, PAGE_READWRITE, zero.as_mut_ptr());
        let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
        let _ = crate::hle::kernelx::VirtualFree(dst as *mut c_void, 0, MEM_RELEASE);
    }
}

/// Child-process integration test with real global `STATE`, `sparse::init`, `ucl-view-drops`
/// worker thread, `GLOBAL_HAS_PAGE_VIEWS`, `IMM_NAMING`, real `sparse::readback_now`, quiet ->
/// active worker wake on retire with 0 submits/reclaims, global `sparse::reclaim_views`, and
/// replacing global `STATE` via a second `sparse::init` with live views (0 drops, leaked).
#[test]
fn views_global_init_worker_reclaim_wake_readback_and_replace() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    const CHILD: &str = "UCL_TEST_GLOBAL_PAGE_VIEWS_CHILD";
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;

    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::page_view_states::views_global_init_worker_reclaim_wake_readback_and_replace",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_HEAP_WINDOWS", "1")
            .env("UCL_UMA_WINDOWS", "16")
            .env("UCL_COHERENT_MB", "512")
            .env("UCL_SPARSE_LAZY_WINDOWS", "0")
            .output()
            .expect("spawn global page views child");
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        for line in out.lines().chain(err.lines()).filter(|l| l.starts_with("SKIPPED ")) {
            eprintln!("{line}");
        }
        assert!(
            output.status.success() && out.contains("1 passed"),
            "global page views child failed (status={:?}):\n{out}\n{err}",
            output.status.code()
        );
        return;
    }

    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no UMA");
        };
        if !(0..u.shader_windows()).any(|k| u.is_view_window(k)) {
            return crate::gpu::recomp::runner::skip_test("no view windows");
        }
        let dev = test_device();
        if software(&dev) {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();

        let (maker, ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
        *TEST_INIT_VIEW_MAKER.lock().unwrap() = Some(Box::new(maker));
        let bufs1 = init(&dev);
        assert!(!bufs1.is_empty(), "sparse::init must create windows");
        assert!(GLOBAL_HAS_PAGE_VIEWS.load(Ordering::Acquire), "GLOBAL_HAS_PAGE_VIEWS must be true");
        assert!(GLOBAL_VIEW_WORKER_RUNNING.load(Ordering::Acquire), "ucl-view-drops worker must be running");
        assert!(imm_naming_enabled(), "IMM_NAMING must be true when page views are enabled");

        let tq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        let sz = 39 * TILE;
        let cpu = crate::hle::kernelx::VirtualAlloc(std::ptr::null(), sz, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE) as usize;
        let gpu = crate::hle::kernelx::VirtualAlloc(
            std::ptr::null(),
            sz,
            MEM_RESERVE | MEM_64K_PAGES,
            PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS,
        ) as usize;
        assert_ne!(cpu, 0);
        assert_ne!(gpu, 0);
        assert!(u.is_view(gpu));
        assert!(!VirtualAlloc(cpu as *const c_void, 4 * TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::ptr::write_bytes(cpu as *mut u8, 0x55, 4 * TILE);
        super::super::super::title_textures::forget_known_in(cpu, 4 * TILE);

        // Ask for 3 tiles and run real global `before_execute` -> all 3 become live views.
        map_mirror(gpu, 3 * TILE);
        assert_eq!(before_execute(&tq, &[], PAGE, None), PreparationOutcome::Ready);
        {
            let g = STATE.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert_eq!(pv.live.len(), 3, "global before_execute must create 3 live page views");
            assert_eq!(g.as_ref().unwrap().mirrored, 0);
        }

        // Real global `readback_now` emits `gpu_wrote` into `title_textures::KNOWN` for live view 0.
        readback_now(gpu + 0x100, 0x80);
        assert_eq!(
            super::super::super::title_textures::known_in(cpu, TILE),
            vec![(cpu + 0x100, 0x80)],
            "global readback_now must notify title_textures::KNOWN for live view"
        );
        super::super::super::title_textures::forget_known_in(cpu, 4 * TILE);

        // Quiet -> active worker wake (0 submits, 0 reclaims): retire tile 0 via `source_decommitted`,
        // wait for the real global `ucl-view-drops` thread to unmap and drop it automatically.
        source_decommitted(cpu, TILE);
        let t0 = Instant::now();
        while ctrl.drop_requests_total() < 1 {
            assert!(t0.elapsed() < Duration::from_secs(5), "global ucl-view-drops worker did not wake and drop retired view");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(ctrl.drop_requests_total(), 1);

        // Global `reclaim_views` (stage 2 on moved tile 1 -> drops old page & worker re-shows tile 1).
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.retarget(gpu + TILE, cpu + TILE, cpu + 3 * TILE, true);
        }
        assert!(reclaim_views(Duration::from_secs(2)), "global reclaim_views must drop moved view");
        assert_eq!(ctrl.drop_requests_total(), 2);
        let t1 = Instant::now();
        loop {
            let reshown = {
                let g = STATE.lock().unwrap();
                let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                pv.live.get(&(gpu + TILE)).is_some_and(|vw| vw.c == cpu + 3 * TILE)
            };
            if reshown {
                break;
            }
            assert!(t1.elapsed() < Duration::from_secs(5), "global worker did not re-show moved tile 1");
            std::thread::sleep(Duration::from_millis(5));
        }

        // Production coherent-window refusal through global `Uma`:
        // (a) Submit path: link tile 4 to a 64 KiB block in global Uma's committed window,
        //     push to `later`, call global `before_execute` -> `refused_coherent == 1`, no MAP,
        //     and a pool tile is made.
        let coh1 = u.alloc(TILE, TILE).expect("coherent block 1") as usize;
        let coh2 = u.alloc(TILE, TILE).expect("coherent block 2") as usize;
        assert!(u.is_committed(coh1) && u.is_committed(coh2));
        std::ptr::write_bytes(coh1 as *mut u8, 0x3A, TILE);
        std::ptr::write_bytes(coh2 as *mut u8, 0x3B, TILE);
        let maps_before_coh_submit = ctrl.map_requests_total();
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            s.link_mirror(gpu + 4 * TILE, coh1);
            s.later.push_back((gpu + 4 * TILE, coh1));
        }
        assert_eq!(before_execute(&tq, &[], PAGE, None), PreparationOutcome::Ready);
        {
            let g = STATE.lock().unwrap();
            let s = g.as_ref().unwrap();
            let pv = s.page_views.as_ref().unwrap();
            assert_eq!(pv.counts.refused_coherent, 1, "global submit must refuse coherent-window page");
            assert_eq!(ctrl.map_requests_total(), maps_before_coh_submit, "coherent refusal must not call MAP");
            assert!(!pv.live.contains_key(&(gpu + 4 * TILE)));
            assert!(s.mapped.contains_key(&(gpu + 4 * TILE)), "refused coherent tile must fall back to pool tile");
        }

        // (b) Worker path: retarget live tile 2 to `coh2`, call global `reclaim_views` with
        //     no submit, wait for worker `show_emptied_settled` to see global Uma ->
        //     `refused_coherent == 2`, no MAP, tile stays in `again` and leaves `emptied`.
        let maps_before_coh_worker = ctrl.map_requests_total();
        {
            let mut g = STATE.lock().unwrap();
            let s = g.as_mut().unwrap();
            assert!(s.page_views.as_ref().unwrap().live.contains_key(&(gpu + 2 * TILE)));
            s.retarget(gpu + 2 * TILE, cpu + 2 * TILE, coh2, true);
        }
        assert!(reclaim_views(Duration::from_secs(2)), "global reclaim_views must drop tile 2 old view");
        let t_coh = Instant::now();
        loop {
            let done = {
                let g = STATE.lock().unwrap();
                let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
                pv.counts.refused_coherent >= 2 && !pv.emptied.contains(&(gpu + 2 * TILE))
            };
            if done {
                break;
            }
            assert!(
                t_coh.elapsed() < Duration::from_secs(5),
                "global worker show_emptied_settled did not refuse coherent-window tile"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        {
            let g = STATE.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert_eq!(pv.counts.refused_coherent, 2);
            assert_eq!(ctrl.map_requests_total(), maps_before_coh_worker, "worker coherent refusal must not call MAP");
            assert!(pv.again.contains(&(gpu + 2 * TILE)), "refused worker tile must stay in again");
            assert!(!pv.emptied.contains(&(gpu + 2 * TILE)), "refused worker tile must leave emptied");
            assert!(!pv.live.contains_key(&(gpu + 2 * TILE)));
        }

        // Replace global `STATE` via a second `init(&dev)` while tile 1 is live:
        // old views must be leaked with 0 additional DROPs, and `GLOBAL_HAS_PAGE_VIEWS` / `IMM_NAMING` go false.
        let drops_before_replace = ctrl.drop_requests_total();
        let bufs2 = init(&dev);
        assert!(!bufs2.is_empty());
        assert!(!GLOBAL_HAS_PAGE_VIEWS.load(Ordering::Acquire));
        assert!(!imm_naming_enabled());
        assert_eq!(ctrl.drop_requests_total(), drops_before_replace, "replacing state with live views must do 0 DROPs");

        let _ = u.free(coh1);
        let _ = u.free(coh2);

        let _ = crate::hle::kernelx::VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
        let _ = crate::hle::kernelx::VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        for (_, raw, _) in bufs1.into_iter().chain(bufs2) {
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
    }
}

/// Not-whole `retarget` (e.g. whole `VirtualFree(MEM_DECOMMIT)` of mapped physical pages away
/// from home) retires live views to `leaving` + `later` instead of `again`, so the worker's
/// stage 1 drops them without a submit and reclaim never spills into stage 2.
#[test]
fn retarget_not_whole_drops_decommitted_physical_views_without_submit_or_stage2() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS};
    const CHILD: &str = "UCL_TEST_RETARGET_NOT_WHOLE_CHILD";
    const MEM_64K_PAGES: u32 = 0x2040_0000;
    const PAGE_GRAPHICS_NOACCESS: u32 = 0x800;

    if std::env::var_os(CHILD).is_none() {
        // Part 2 runs in-process on an isolated `Views` + worker: mix 16 whole-moved views
        // with 16 not-whole-moved views and run one reclaim with 0 submits.
        unsafe {
            let Some(mut v) = Views::new(48) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake();
            v.commit(0, 48);
            let (w0, c0) = (v.w, v.c);
            for i in 0..32usize {
                let _ = v.insert_live_view(w0 + i * TILE, c0 + i * TILE);
            }
            // First 16: whole moves (`again` keeps them out of stage 1).
            for i in 0..16usize {
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (32 + i) * TILE, true);
            }
            // Next 16: not-whole moves (`leaving` only, pushed to `later`, eligible for stage 1).
            for i in 16..32usize {
                v.s.retarget(w0 + i * TILE, c0 + i * TILE, c0 + (16 + i) * TILE, false);
            }
            let snap = ready_snapshot_for(vec![v.title.clone()]);
            let worker = v.into_worker_opts(snap, true, 5000);
            assert!(worker.reclaim(Duration::from_secs(2)), "stage-1 reclaim must drop not-whole views");
            assert_eq!(ctrl.drop_requests_total(), 16, "all 16 not-whole views must drop in stage 1");
            let g = worker.state.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0, "stage 2 must not run");
            assert_eq!(pv.leaving.len(), 16, "16 whole-moved views must stay in leaving");
            assert_eq!(pv.again.len(), 16, "16 whole-moved views must stay in again");
            assert!(pv.emptied.is_empty());
        }

        // Part 1 runs in a fresh child process on global `STATE` through real `kernelx`
        // `MapTitlePhysicalPages` + `VirtualFree(MEM_DECOMMIT)` with 0 submits.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "hle::d3d12x::sparse::tests::page_view_states::retarget_not_whole_drops_decommitted_physical_views_without_submit_or_stage2",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("UCL_HEAP_WINDOWS", "1")
            .env("UCL_UMA_WINDOWS", "16")
            .env("UCL_COHERENT_MB", "512")
            .env("UCL_SPARSE_LAZY_WINDOWS", "0")
            .output()
            .expect("spawn not-whole decommit child");
        let out = String::from_utf8_lossy(&output.stdout);
        let err = String::from_utf8_lossy(&output.stderr);
        for line in out.lines().chain(err.lines()).filter(|l| l.starts_with("SKIPPED ")) {
            eprintln!("{line}");
        }
        assert!(
            output.status.success() && out.contains("1 passed"),
            "not-whole decommit child failed (status={:?}):\n{out}\n{err}",
            output.status.code()
        );
        return;
    }

    unsafe {
        let Some(u) = crate::gpu::uma::get() else {
            return crate::gpu::recomp::runner::skip_test("no UMA");
        };
        if !(0..u.shader_windows()).any(|k| u.is_view_window(k)) {
            return crate::gpu::recomp::runner::skip_test("no view windows");
        }
        let dev = test_device();
        if software(&dev) {
            return crate::gpu::recomp::runner::skip_test("no sparse state");
        }
        let _refresh = super::super::super::title_textures::hold_refresh_for_test();
        let (maker, ctrl) = super::super::super::page_view::fake::FakeViewMaker::new();
        *TEST_INIT_VIEW_MAKER.lock().unwrap() = Some(Box::new(maker));
        let bufs = init(&dev);
        assert!(!bufs.is_empty());

        const N: usize = 8;
        const MEM_LARGE_PAGES_FLAG: u32 = 0x2000_0000;
        let sz = 39 * TILE;
        // Reserve a plain write-watched graphics fallback CPU reservation (outside sparse
        // windows so `MapTitlePhysicalPages` does not create own-memory pool tiles at `cpu`),
        // pair a GPU view in the view windows, and map `N` physical pages away from home.
        let cpu = crate::hle::kernelx::VirtualAlloc(
            std::ptr::null(),
            sz,
            MEM_RESERVE | MEM_LARGE_PAGES_FLAG,
            PAGE_READWRITE,
        ) as usize;
        assert!(cpu != 0 && !u.is_sparse(cpu) && !u.is_committed(cpu));
        let _ = crate::hle::kernelx::mirrors::reserved(cpu, sz, MEM_RESERVE | MEM_64K_PAGES, PAGE_READWRITE);
        let gpu = crate::hle::kernelx::VirtualAlloc(
            std::ptr::null(),
            sz,
            MEM_RESERVE | MEM_64K_PAGES,
            PAGE_NOACCESS | PAGE_GRAPHICS_NOACCESS,
        ) as usize;
        assert!(gpu != 0 && u.is_view(gpu));

        let mut pages = [0usize; N];
        let mut count = N;
        assert_ne!(
            crate::hle::kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, pages.as_mut_ptr()),
            0,
            "AllocateTitlePhysicalPages failed"
        );
        assert_eq!(count, N);
        assert_eq!(
            crate::hle::kernelx::MapTitlePhysicalPages(cpu as *mut c_void, N, 0, PAGE_READWRITE, pages.as_mut_ptr()) as usize,
            cpu,
            "MapTitlePhysicalPages must map all {N} physical pages into cpu view"
        );
        std::ptr::write_bytes(cpu as *mut u8, 0x5A, N * TILE);

        #[repr(C)]
        struct TileBatch {
            dest: u64,
            ranges_n: u32,
            _pad: u32,
            ranges: usize,
        }
        let ranges = [[0u32, 0u32, N as u32]];
        let batches = [TileBatch { dest: gpu as u64, ranges_n: 1, _pad: 0, ranges: ranges.as_ptr() as usize }];
        assert!(
            crate::hle::kernelx::mirrors::apply_batches(1, batches.as_ptr() as usize, cpu, N as u32).is_some(),
            "mirrors::apply_batches must bind GPU view tiles to the mapped physical pages"
        );

        let tq: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("queue");
        map_mirror(gpu, N * TILE);
        assert_eq!(before_execute(&tq, &[], PAGE, None), PreparationOutcome::Ready);
        {
            let g = STATE.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert_eq!(pv.live.len(), N, "all {N} mapped physical pages must become live views");
        }

        // Decommit all N mapped physical pages through kernelx with NO subsequent submit.
        assert_ne!(crate::hle::kernelx::VirtualFree(cpu as *mut c_void, N * TILE, MEM_DECOMMIT), 0);

        let t0 = Instant::now();
        while ctrl.drop_requests_total() < N {
            assert!(
                t0.elapsed() < Duration::from_secs(5),
                "worker dropped only {}/{N} decommitted physical-page views without a submit",
                ctrl.drop_requests_total()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(ctrl.drop_requests_total(), N);
        {
            let g = STATE.lock().unwrap();
            let pv = g.as_ref().unwrap().page_views.as_ref().unwrap();
            assert!(pv.live.is_empty() && pv.leaving.is_empty() && pv.again.is_empty() && pv.gone.is_empty());
            assert_eq!(pv.counts.good_views_unmapped_by_reclaim, 0);
        }

        let _ = crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), N, pages.as_mut_ptr());
        let _ = crate::hle::kernelx::VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
        let _ = crate::hle::kernelx::VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        for (_, raw, _) in bufs {
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
    }
}

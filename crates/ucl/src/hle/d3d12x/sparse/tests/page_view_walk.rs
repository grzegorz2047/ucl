use super::*;

/// `ViewMaker::mapping_queued` wired through `State::signal()` enforces unmap/map ordering
/// without manual `note_*` calls: right order passes; mapping while an unmap is held panics;
/// mapping without an unmap panics; mapping a pool tile over a live view panics.
#[test]
fn fake_mapping_queued_catches_order_early_map_missing_unmap_and_pool_over_live() {
    unsafe {
        // 1) Right order passes with zero manual `note_*` calls.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c) = (v.w, v.c);
            let _ = v.insert_live_view(w, c);
            v.s.retire_view(w);
            assert_eq!(v.s.unmap_views(&[w]), 1);
            assert!(v.s.wait_for(v.s.value));
            let _ = v.insert_live_view(w, c);
        }

        // 2) Sparse queue held behind a gate: unmap queued but unfinished -> MAP panics.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c) = (v.w, v.c);
            let (at, _) = v.insert_live_view(w, c);
            let hold_fence: ID3D12Fence = v.dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("hold fence");
            let _release_hold = SignalOnDrop(hold_fence.clone(), 1);
            v.s.queue.Wait(&hold_fence, 1).expect("gate sparse queue");
            v.s.retire_view(w);
            assert_eq!(v.s.unmap_views(&[w]), 1);
            let early = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut offs = Vec::new();
                let _ = v
                    .s
                    .page_views
                    .as_mut()
                    .unwrap()
                    .maker
                    .map(&[super::super::super::page_view::MapReq { cpu: c, at, bytes: TILE }], &mut offs);
            }));
            hold_fence.Signal(1).expect("signal hold");
            assert!(v.s.wait_for(v.s.value));
            assert!(early.is_err(), "MAP while older queued unmap is held must panic");
            let msg = early
                .unwrap_err()
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(msg.contains("older queued unmap"), "unexpected panic message: {msg}");
        }

        // 3) Missing unmap: view is live, calling `signal()` alone does not unmap -> MAP panics.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c) = (v.w, v.c);
            let (at, _) = v.insert_live_view(w, c);
            assert!(v.s.signal());
            assert!(v.s.wait_for(v.s.value));
            let missing = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut offs = Vec::new();
                let _ = v
                    .s
                    .page_views
                    .as_mut()
                    .unwrap()
                    .maker
                    .map(&[super::super::super::page_view::MapReq { cpu: c, at, bytes: TILE }], &mut offs);
            }));
            assert!(missing.is_err(), "MAP over live view with no unmap must panic");
            let msg = missing
                .unwrap_err()
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(msg.contains("missing unmap"), "unexpected panic message: {msg}");
        }

        // 4) Pool tile mapped directly over a live view (bypassing `no_views_at`) -> panics.
        {
            let Some(mut v) = Views::new(4) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let _ctrl = v.attach_fake();
            v.commit(0, 2);
            let (w, c) = (v.w, v.c);
            let _ = v.insert_live_view(w, c);
            let (pool_tile, _) = v.s.take_tile().expect("pool tile");
            let (wb, wr) = (v.s.windows[0].0, v.s.windows[0].1.clone());
            let pool_over = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                v.s.map_tiles(&wr, wb, &[(w, pool_tile)]);
                let _ = v.s.signal();
            }));
            assert!(pool_over.is_err(), "pool tile mapped over live view without unmap must panic");
            let msg = pool_over
                .unwrap_err()
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            assert!(msg.contains("pool tile mapped"), "unexpected panic message: {msg}");
            v.s.wait_for(v.s.value);
        }
    }
}

/// Multi-seed random walk covering the page-view state table on one window tile `w`:
/// reweights operations so live views are active frequently, asserts per-pre-state event
/// minimums across every table state (`live`, `leaving+again`, `emptied`, `pool`, `none`),
/// verifies `views_are_apart` after every step, checks all 4 CPU pages and GPU bytes against
/// the model on every clean submit (with a minimum count of live-view GPU byte checks), and
/// checks exact once-per-record DROP at the end of each seed.
#[test]
fn views_random_walk_state_table_and_gpu_bytes() {
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum PreState {
        Live,
        LeavingAgain,
        Emptied,
        Pool,
        None,
    }

    #[derive(Default, Debug)]
    struct WalkCoverage {
        live_retarget_whole: usize,
        live_retarget_not_whole: usize,
        live_remap: usize,
        live_drop: usize,
        live_whole_decommit: usize,
        live_partial_decommit: usize,
        live_commit_own: usize,
        live_buffer: usize,
        live_imm: usize,
        leaving_again_submit: usize,
        leaving_again_stage2: usize,
        leaving_again_other: usize,
        emptied_worker_reshow: usize,
        emptied_submit: usize,
        pool_events: usize,
        none_show: usize,
        live_gpu_checks: usize,
        pool_gpu_checks: usize,
        own_gpu_checks: usize,
        none_gpu_checks: usize,
        cpu_checks: usize,
    }

    let mut cov = WalkCoverage::default();
    let seeds = [
        0x5EED_C0DE_2026_0505u64,
        0xA11A_57AB_1E20_2601u64,
        0xBADC_0FFE_E0DD_F00Du64,
        0x1234_5678_9ABC_DEF1u64,
    ];

    unsafe {
        for &seed in &seeds {
            let Some(mut v) = Views::new(6) else {
                return crate::gpu::recomp::runner::skip_test("no reserved buffers");
            };
            let ctrl = v.attach_fake_gpu();
            let _snap = set_test_completion_snapshot(|| super::super::super::present::QueueCompletionTry::Ready {
                active: Vec::new(),
                retiring: Vec::new(),
            });
            let w = v.w;
            let pages = [v.c, v.c + TILE, v.c + 2 * TILE, v.c + 3 * TILE];
            let mut committed_mask = [0xFFFFu16; 4];
            let mut model_bytes = vec![vec![0u8; TILE]; 4];
            v.commit(0, 4);
            for p in 0..4usize {
                let fill = 0x10u8 + (p as u8) * 0x11;
                std::ptr::write_bytes(pages[p] as *mut u8, fill, TILE);
                model_bytes[p].fill(fill);
                ctrl.cpu_wrote(pages[p], 0, TILE);
            }
            const WALK_BUF_RES: usize = 0x5150_BEEF;
            let mut own_committed = false;
            let mut own_bytes = vec![0u8; TILE];
            let mut has_buffer = false;
            let mut dirty_pages: Vec<usize> = Vec::new();
            let mut submits = 0usize;
            let mut rng = seed;
            let mut next_u64 = || -> u64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let mut step_val = 1u8;
            for step in 0..1000usize {
                let pre = {
                    let pv = v.s.page_views.as_ref().unwrap();
                    if pv.live.contains_key(&w) {
                        PreState::Live
                    } else if pv.emptied.contains(&w) {
                        PreState::Emptied
                    } else if pv.leaving.contains_key(&w) && pv.again.contains(&w) {
                        PreState::LeavingAgain
                    } else if v.s.mapped.contains_key(&w) {
                        PreState::Pool
                    } else {
                        PreState::None
                    }
                };
                let linked_idx = v
                    .s
                    .mirror_src
                    .get(&w)
                    .and_then(|&cur_c| pages.iter().position(|&x| x == cur_c));
                let has_holes = linked_idx.is_some_and(|i| committed_mask[i] != 0xFFFF);

                // Weighted op choice so live views are frequent and transient or sticky states
                // (own memory, immediates, pinned buffers, pool tiles, partial holes, unlinked)
                // cycle through every state-table cell.
                let r = (next_u64() % 100) as usize;
                let op = if own_committed {
                    if r < 55 { 10 } else { 15 }
                } else if is_imm_tile(w) {
                    if r < 60 { 12 } else if r < 85 { 15 } else { 4 }
                } else if has_buffer {
                    if r < 55 { 11 } else if r < 80 { 15 } else { 8 }
                } else if pre == PreState::Emptied {
                    if has_holes && r < 20 { 2 } else if r < 52 { 13 } else if r < 94 { 15 } else { 4 }
                } else if pre == PreState::LeavingAgain {
                    if r < 34 { 15 } else if r < 68 { 14 } else if r < 79 { 8 } else if r < 90 { 5 } else { 7 }
                } else if pre == PreState::Pool {
                    if r < 22 { 7 } else if r < 34 { 8 } else if r < 52 { 15 } else if r < 64 { 2 } else if r < 74 { 3 } else if r < 84 { 4 } else if r < 92 { 6 } else { 11 }
                } else if linked_idx.is_none() && !v.s.mapped.contains_key(&w) {
                    if r < 60 { 0 } else if r < 85 { 15 } else { 13 }
                } else if has_holes && r < 45 {
                    2
                } else {
                    match r {
                        0..=3 => 0,     // link / ask
                        4..=8 => 2,     // whole 64 KiB commit & write
                        9..=13 => 3,    // 4 KiB sub-page write
                        14..=24 => 4,   // retarget(whole)
                        25..=34 => 5,   // retarget(not whole)
                        35..=42 => 6,   // remap to another page
                        43..=51 => 7,   // unlink / drop_mirror
                        52..=58 => 8,   // whole-tile source decommit
                        59..=64 => 9,   // partial 4 KiB source decommit
                        65..=68 => 10,  // commit own memory at w
                        69..=73 => 11,  // place buffer over w
                        74..=78 => 12,  // immediate naming at w
                        79..=82 => 13,  // worker pass
                        83..=86 => 14,  // stage-2 reclaim flush
                        _ => 15,        // submit
                    }
                };

                // Bias page ops (2, 3, 8, 9) 75% toward the currently linked page.
                let pidx = if matches!(op, 2 | 3 | 8 | 9) && (next_u64() % 4) != 0 {
                    linked_idx.unwrap_or_else(|| (next_u64() % 4) as usize)
                } else {
                    (next_u64() % 4) as usize
                };
                let c = pages[pidx];

                if pre == PreState::Pool && !matches!(op, 0 | 1 | 13 | 14 | 15) {
                    cov.pool_events += 1;
                }

                match op {
                    // 0..=1: link / ask `w -> c`
                    0 | 1 if !own_committed => {
                        if !v.s.mirror_src.contains_key(&w) && !v.s.mapped.contains_key(&w) {
                            // Prefer a whole committed page when linking from None so views form often.
                            let pick = (0..4)
                                .find(|&i| committed_mask[(pidx + i) % 4] == 0xFFFF)
                                .map_or(pidx, |i| (pidx + i) % 4);
                            let cp = pages[pick];
                            v.s.link_mirror(w, cp);
                            v.s.later.push_back((w, cp));
                        }
                    }
                    // 2: whole 64 KiB CPU page commit & write
                    2 => {
                        if committed_mask[pidx] != 0xFFFF {
                            assert!(!VirtualAlloc(c as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
                            committed_mask[pidx] = 0xFFFF;
                        }
                        step_val = step_val.wrapping_add(1).max(1);
                        std::ptr::write_bytes(c as *mut u8, step_val, TILE);
                        model_bytes[pidx].fill(step_val);
                        for sub in 0..PAGES_PER_TILE {
                            dirty_pages.push(c + sub * PAGE);
                        }
                        ctrl.cpu_wrote(c, 0, TILE);
                    }
                    // 3: CPU write to a single 4 KiB sub-page of `c`
                    3 => {
                        let sub = (next_u64() % PAGES_PER_TILE as u64) as usize;
                        if committed_mask[pidx] & (1u16 << sub) == 0 {
                            assert!(!VirtualAlloc((c + sub * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
                            committed_mask[pidx] |= 1u16 << sub;
                            model_bytes[pidx][sub * PAGE..(sub + 1) * PAGE].fill(0);
                        }
                        step_val = step_val.wrapping_add(1).max(1);
                        let off = sub * PAGE;
                        std::ptr::write_bytes((c + off) as *mut u8, step_val, PAGE);
                        model_bytes[pidx][off..off + PAGE].fill(step_val);
                        dirty_pages.push(c + off);
                        ctrl.cpu_wrote(c, off, PAGE);
                    }
                    // 4: `retarget(whole)` to another page
                    4 if !own_committed => {
                        if let Some(&cur_c) = v.s.mirror_src.get(&w) {
                            if let Some(cur_idx) = pages.iter().position(|&x| x == cur_c) {
                                if pre == PreState::Live {
                                    cov.live_retarget_whole += 1;
                                }
                                let dst_idx = (cur_idx + 1 + (next_u64() % 3) as usize) % 4;
                                if committed_mask[dst_idx] != 0xFFFF {
                                    assert!(!VirtualAlloc(pages[dst_idx] as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
                                    committed_mask[dst_idx] = 0xFFFF;
                                }
                                let mut snap = vec![0u8; TILE];
                                for sub in 0..PAGES_PER_TILE {
                                    if committed_mask[cur_idx] & (1u16 << sub) != 0 {
                                        let off = sub * PAGE;
                                        snap[off..off + PAGE].copy_from_slice(&model_bytes[cur_idx][off..off + PAGE]);
                                    }
                                }
                                std::ptr::copy_nonoverlapping(snap.as_ptr(), pages[dst_idx] as *mut u8, TILE);
                                model_bytes[dst_idx] = snap;
                                ctrl.cpu_wrote(pages[dst_idx], 0, TILE);
                                for sub in 0..PAGES_PER_TILE {
                                    dirty_pages.push(pages[dst_idx] + sub * PAGE);
                                }
                                v.s.retarget(w, cur_c, pages[dst_idx], true);
                            }
                        }
                    }
                    // 5: `retarget(not whole)`
                    5 if !own_committed => {
                        if let Some(&cur_c) = v.s.mirror_src.get(&w) {
                            let dst = if cur_c != c { c } else { pages[(pidx + 1) % 4] };
                            if pre == PreState::Live {
                                cov.live_retarget_not_whole += 1;
                            } else if pre == PreState::LeavingAgain {
                                cov.leaving_again_other += 1;
                            }
                            v.s.retarget(w, cur_c, dst, false);
                        }
                    }
                    // 6: remap `w` to another page
                    6 if !own_committed => {
                        let dst = if v.s.mirror_src.get(&w).copied() != Some(c) { c } else { pages[(pidx + 1) % 4] };
                        if pre == PreState::Live {
                            cov.live_remap += 1;
                        }
                        let had_view = v.s.in_live_or_again(w);
                        v.s.unlink_kept(w);
                        v.s.park(w);
                        v.s.link_mirror(w, dst);
                        if had_view {
                            v.s.page_views.as_mut().unwrap().again.insert(w);
                        } else {
                            v.s.later.push_front((w, dst));
                        }
                    }
                    // 7: unlink / drop mirror
                    7 if !own_committed => {
                        if pre == PreState::Live {
                            cov.live_drop += 1;
                        } else if pre == PreState::LeavingAgain {
                            cov.leaving_again_other += 1;
                        }
                        v.s.drop_mirror(w);
                    }
                    // 8: whole-tile source decommit of `c`
                    8 => {
                        if committed_mask[pidx] != 0 {
                            if linked_idx == Some(pidx) {
                                if pre == PreState::Live {
                                    cov.live_whole_decommit += 1;
                                } else if pre == PreState::LeavingAgain {
                                    cov.leaving_again_other += 1;
                                }
                            }
                            v.s.source_decommitted_in(c, TILE);
                            assert_ne!(VirtualFree(c as *mut c_void, TILE, MEM_DECOMMIT), 0);
                            ctrl.decommit_cpu(c);
                            committed_mask[pidx] = 0;
                            model_bytes[pidx].fill(0);
                        }
                    }
                    // 9: partial 4 KiB source decommit of `c`
                    9 => {
                        let sub = (next_u64() % PAGES_PER_TILE as u64) as usize;
                        if committed_mask[pidx] & (1u16 << sub) != 0 {
                            if linked_idx == Some(pidx) && pre == PreState::Live {
                                cov.live_partial_decommit += 1;
                            }
                            v.s.source_decommitted_in(c + sub * PAGE, PAGE);
                            assert_ne!(VirtualFree((c + sub * PAGE) as *mut c_void, PAGE, MEM_DECOMMIT), 0);
                            committed_mask[pidx] &= !(1u16 << sub);
                            model_bytes[pidx][sub * PAGE..(sub + 1) * PAGE].fill(0);
                            if committed_mask[pidx] == 0 {
                                ctrl.decommit_cpu(c);
                            }
                        }
                    }
                    // 10: commit/decommit own memory at `w`
                    10 => {
                        if has_buffer {
                            forget_in(&mut v.s, WALK_BUF_RES);
                            has_buffer = false;
                        }
                        if !own_committed {
                            if pre == PreState::Live {
                                cov.live_commit_own += 1;
                            }
                            assert!(!VirtualAlloc(w as *const c_void, TILE, MEM_COMMIT, PAGE_READWRITE).is_null());
                            step_val = step_val.wrapping_add(1).max(1);
                            std::ptr::write_bytes(w as *mut u8, step_val, TILE);
                            own_bytes.fill(step_val);
                            {
                                let _lazy = Lazy::on(false);
                                v.s.commit_range(w, TILE);
                            }
                            for sub in 0..PAGES_PER_TILE {
                                dirty_pages.push(w + sub * PAGE);
                            }
                            own_committed = true;
                        } else {
                            v.s.decommit_range(w, TILE);
                            assert_ne!(VirtualFree(w as *mut c_void, TILE, MEM_DECOMMIT), 0);
                            own_bytes.fill(0);
                            own_committed = false;
                        }
                    }
                    // 11: place/release buffer over `w`
                    11 if !own_committed => {
                        if has_buffer {
                            forget_in(&mut v.s, WALK_BUF_RES);
                            has_buffer = false;
                        } else if v.s.mirror_src.contains_key(&w) {
                            if pre == PreState::Live {
                                cov.live_buffer += 1;
                            }
                            let tiles = v.s.buffer_tiles(w, TILE);
                            if !tiles.is_empty() {
                                for &(t, tile) in &tiles {
                                    *v.s.pinned.entry(tile).or_default() += 1;
                                    *v.s.pinned_at.entry((t, tile)).or_default() += 1;
                                }
                                v.s.buffers.insert(WALK_BUF_RES, tiles);
                                has_buffer = true;
                            }
                        }
                    }
                    // 12: toggle immediate naming at `w`
                    12 if !own_committed => {
                        if is_imm_tile(w) {
                            forget_imm_tiles(w, TILE);
                        } else {
                            if pre == PreState::Live {
                                cov.live_imm += 1;
                            }
                            note_imm_tiles(w + 0x20, 8);
                        }
                    }
                    // 13: worker pass (`flush_views` + `views_pass` + `show_emptied_settled`)
                    13 => {
                        let _ = v.s.flush_views();
                        let _ = v.s.views_pass();
                        let reshown = v.s.show_emptied_settled(None);
                        if pre == PreState::Emptied && reshown > 0 {
                            cov.emptied_worker_reshow += reshown;
                        }
                    }
                    // 14: stage-2 reclaim flush (`flush_views_including_again`) + `views_pass`
                    14 => {
                        let n_flushed = v.s.flush_views_including_again();
                        if pre == PreState::LeavingAgain && n_flushed > 0 {
                            cov.leaving_again_stage2 += 1;
                        }
                        assert!(v.s.wait_for(v.s.value));
                        let _ = v.s.views_pass();
                    }
                    // 15+: submit
                    _ => {
                        if pre == PreState::LeavingAgain {
                            cov.leaving_again_submit += 1;
                        } else if pre == PreState::Emptied {
                            cov.emptied_submit += 1;
                        }
                        let temp_refuse = (step % 19) == 0 && (submits % 3 == 0);
                        let temp_no_tiles = (step % 23) == 0 && (submits % 3 == 1);
                        if temp_refuse {
                            ctrl.set_refuse_all_maps(true);
                        }
                        if temp_no_tiles {
                            NO_TILES.with(|x| x.set(true));
                        }
                        let mut d = std::mem::take(&mut dirty_pages);
                        d.sort_unstable();
                        d.dedup();
                        v.submit(&d);
                        if temp_no_tiles {
                            NO_TILES.with(|x| x.set(false));
                            v.s.no_memory = None;
                        }
                        if temp_refuse {
                            ctrl.set_refuse_all_maps(false);
                        }
                        submits += 1;
                        if pre == PreState::None && v.s.page_views.as_ref().unwrap().live.contains_key(&w) {
                            cov.none_show += 1;
                        }

                        // Post-submit invariant: a linked `w` whose page has a non-zero committed
                        // byte is in one of `live`, `again`, `later`, `refused`, `mapped`.
                        if !own_committed {
                            if let Some(&cur_c) = v.s.mirror_src.get(&w) {
                                if let Some(ci) = pages.iter().position(|&x| x == cur_c) {
                                    let non_zero = committed_mask[ci] != 0
                                        && model_bytes[ci].iter().any(|&b| b != 0);
                                    if non_zero {
                                        let pv = v.s.page_views.as_ref().unwrap();
                                        let covered = pv.live.contains_key(&w)
                                            || pv.again.contains(&w)
                                            || v.s.later.iter().any(|&(lw, _)| lw == w)
                                            || v.s.refused.contains(&w)
                                            || v.s.mapped.contains_key(&w);
                                        assert!(
                                            covered,
                                            "seed {seed:#x} step {step}: linked non-zero tile w={w:#x} over c={cur_c:#x} not in live/again/later/refused/mapped"
                                        );
                                    }
                                }
                            }
                        }

                        // Verify ALL 4 CPU pages match the model for every committed sub-page.
                        for pi in 0..4usize {
                            for sub in 0..PAGES_PER_TILE {
                                if committed_mask[pi] & (1u16 << sub) != 0 {
                                    let off = sub * PAGE;
                                    let actual = std::slice::from_raw_parts((pages[pi] + off) as *const u8, PAGE);
                                    assert_eq!(
                                        actual,
                                        &model_bytes[pi][off..off + PAGE],
                                        "seed {seed:#x} step {step}: CPU page {pi} sub {sub} diverged from model"
                                    );
                                }
                            }
                        }
                        cov.cpu_checks += 1;

                        // On every clean submit, verify GPU bytes match the model (unless a
                        // still-live placed buffer intentionally keeps a parked pool tile in
                        // `kept` after decommit/unlink).
                        if !temp_refuse && !temp_no_tiles {
                            if v.s.refused.contains(&w) || !v.s.later.is_empty() {
                                v.s.no_memory = None;
                                v.submit(&[]);
                            }
                            if !has_buffer {
                                assert!(
                                    !v.s.kept.contains_key(&w),
                                    "seed {seed:#x} step {step}: unpinned tile w={w:#x} must not remain in kept after submit"
                                );
                            }
                            if !(has_buffer && v.s.kept.contains_key(&w)) {
                                ctrl.cpu_to_gpu();
                                let got = v.gpu_bytes(&v.buf.clone(), 0, TILE);
                                let expected = if own_committed {
                                    cov.own_gpu_checks += 1;
                                    own_bytes.clone()
                                } else if let Some(&cur_c) = v.s.mirror_src.get(&w) {
                                    if v.s.page_views.as_ref().unwrap().live.contains_key(&w) {
                                        cov.live_gpu_checks += 1;
                                    } else if v.s.mapped.contains_key(&w) {
                                        cov.pool_gpu_checks += 1;
                                    } else {
                                        cov.none_gpu_checks += 1;
                                    }
                                    if let Some(ci) = pages.iter().position(|&x| x == cur_c) {
                                        let mut exp = vec![0u8; TILE];
                                        for sub in 0..PAGES_PER_TILE {
                                            if committed_mask[ci] & (1u16 << sub) != 0 {
                                                let off = sub * PAGE;
                                                exp[off..off + PAGE].copy_from_slice(&model_bytes[ci][off..off + PAGE]);
                                            }
                                        }
                                        exp
                                    } else {
                                        vec![0u8; TILE]
                                    }
                                } else {
                                    cov.none_gpu_checks += 1;
                                    vec![0u8; TILE]
                                };
                                assert_eq!(
                                    got, expected,
                                    "seed {seed:#x} step {step} (submit #{submits}): GPU bytes diverged from model (own={own_committed}, linked={:?}, live={}, mapped={}, parked={}, kept={}, has_buffer={has_buffer})",
                                    v.s.mirror_src.get(&w),
                                    v.s.page_views.as_ref().unwrap().live.contains_key(&w),
                                    v.s.mapped.contains_key(&w),
                                    v.s.parked.contains_key(&w),
                                    v.s.kept.contains_key(&w),
                                );
                            }
                        }
                    }
                }
                v.s.views_are_apart();
            }

            // Cleanup & end-of-walk exact-once DROP check for this seed.
            forget_imm_tiles(w, TILE);
            if has_buffer {
                forget_in(&mut v.s, WALK_BUF_RES);
            }
            v.s.drop_mirror(w);
            if own_committed {
                v.s.decommit_range(w, TILE);
                let _ = VirtualFree(w as *mut c_void, TILE, MEM_DECOMMIT);
            }
            let _ = v.s.flush_views_including_again();
            assert!(v.s.wait_for(v.s.value));
            while !v.s.page_views.as_ref().unwrap().gone.is_empty() {
                let _ = v.s.views_pass();
            }
            let pv = v.s.page_views.as_ref().unwrap();
            assert!(pv.live.is_empty() && pv.leaving.is_empty() && pv.again.is_empty() && pv.emptied.is_empty());
            assert_eq!(pv.counts.refused_drops, 0);
            let info = ctrl.info();
            assert_eq!(info.made, info.dropped, "seed {seed:#x}: every created view must be dropped exactly once");
            assert_eq!(info.held_bytes, 0);
            assert_eq!(info.orphaned_bytes, 0);
            assert!(info.made >= 15, "seed {seed:#x}: expected >= 15 created views, got {}", info.made);
        }

        // Assert coverage minimums for every state-table cell and byte-check category.
        assert!(cov.live_retarget_whole >= 10, "coverage: {cov:?}");
        assert!(cov.live_retarget_not_whole >= 5, "coverage: {cov:?}");
        assert!(cov.live_remap >= 5, "coverage: {cov:?}");
        assert!(cov.live_drop >= 5, "coverage: {cov:?}");
        assert!(cov.live_whole_decommit >= 5, "coverage: {cov:?}");
        assert!(cov.live_partial_decommit >= 5, "coverage: {cov:?}");
        assert!(cov.live_commit_own >= 2, "coverage: {cov:?}");
        assert!(cov.live_buffer >= 3, "coverage: {cov:?}");
        assert!(cov.live_imm >= 3, "coverage: {cov:?}");
        assert!(cov.leaving_again_submit >= 10, "coverage: {cov:?}");
        assert!(cov.leaving_again_stage2 >= 5, "coverage: {cov:?}");
        assert!(cov.leaving_again_other >= 5, "coverage: {cov:?}");
        assert!(cov.emptied_worker_reshow >= 5, "coverage: {cov:?}");
        assert!(cov.emptied_submit >= 2, "coverage: {cov:?}");
        assert!(cov.pool_events >= 10, "coverage: {cov:?}");
        assert!(cov.none_show >= 20, "coverage: {cov:?}");
        assert!(cov.live_gpu_checks >= 40, "coverage: {cov:?}");
        assert!(cov.pool_gpu_checks >= 10, "coverage: {cov:?}");
        assert!(cov.own_gpu_checks >= 3, "coverage: {cov:?}");
        assert!(cov.none_gpu_checks >= 5, "coverage: {cov:?}");
        assert!(cov.cpu_checks >= 100, "coverage: {cov:?}");
    }
}

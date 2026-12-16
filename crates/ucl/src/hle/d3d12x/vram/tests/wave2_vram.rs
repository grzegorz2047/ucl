use super::*;

#[test]
fn coarse_reserve_prevents_zero_mapped_starvation_under_budget_refusal() {
    assert_eq!(COARSE_RESERVE_TILES, 64);
    assert_eq!(parse_coarse_reserve_tiles(None), COARSE_RESERVE_TILES);
    assert_eq!(parse_coarse_reserve_tiles(Some("0")), 0);
    assert_eq!(parse_coarse_reserve_tiles(Some("off")), 0);
    assert_eq!(parse_coarse_reserve_tiles(Some("32")), 32);
    assert_eq!(parse_coarse_reserve_tiles(Some("9999")), 1024);

    let default_reserve = resolved_coarse_reserve_tiles();
    {
        let _g = set_test_coarse_reserve_tiles(16);
        assert_eq!(resolved_coarse_reserve_tiles(), 16);
    }
    assert_eq!(resolved_coarse_reserve_tiles(), default_reserve);

    let now = Instant::now();
    let pool_pages = 128u32;
    let mut pool = TilePool::with_coarse_reserve(COARSE_RESERVE_TILES);
    pool.add_heap_at(0, pool_pages, true);

    // Fine-mip `Normal` bursts consume all 64 non-reserved tiles while 64 tiles are held back in
    // `coarse_reserve` for `CoarseTailEmergency` (`mapped_tiles == 0`) requests.
    let fine1 = pool
        .take_batch_with_policy(
            64,
            None,
            true,
            now,
            pool_pages,
            TilePool::PRESSURE_PACK_HEAPS,
            PoolBudgetPolicy::Normal,
            true,
            || None,
        )
        .expect("normal fine burst within non-reserved capacity must succeed");
    assert_eq!(fine1.len(), 64);
    assert_eq!(pool.coarse_reserve_free_for_class(true), COARSE_RESERVE_TILES);
    assert_eq!(pool.coarse_reserve_free_total(), COARSE_RESERVE_TILES);
    assert_eq!(pool.free_tiles_for_class(true), 0);

    // Next normal fine-mip request is refused when budget blocks new heaps — coarse reserve stays untouched.
    let fine_refused = pool.take_batch_with_policy(
        1,
        None,
        true,
        now,
        pool_pages,
        TilePool::PRESSURE_PACK_HEAPS,
        PoolBudgetPolicy::Normal,
        true,
        || None,
    );
    assert!(fine_refused.is_none(), "normal request must never steal from COARSE_RESERVE_TILES");
    assert_eq!(pool.coarse_reserve_free_for_class(true), COARSE_RESERVE_TILES);

    // Zero-mapped `CoarseTailEmergency` allocations (1..=4 tiles) succeed directly out of the
    // dedicated reserve without allocating a new heap.
    let mut make_calls = 0usize;
    for req in [1usize, 2, 4, 4] {
        let got = pool
            .take_batch_with_policy(
                req,
                None,
                true,
                now,
                pool_pages,
                TilePool::PRESSURE_PACK_HEAPS,
                PoolBudgetPolicy::CoarseTailEmergency,
                true,
                || {
                    make_calls += 1;
                    None
                },
            )
            .expect("coarse-tail emergency must succeed from COARSE_RESERVE_TILES");
        assert_eq!(got.len(), req);
    }
    assert_eq!(make_calls, 0);
    assert_eq!(pool.coarse_reserve_free_for_class(true), COARSE_RESERVE_TILES - 11);

    // Failed emergency request larger than remaining reserve rolls back every popped tile cleanly.
    let before_res = pool.coarse_reserve_free_for_class(true);
    let too_big = pool.take_batch_with_policy(
        before_res + 4,
        None,
        true,
        now,
        pool_pages,
        TilePool::PRESSURE_PACK_HEAPS,
        PoolBudgetPolicy::CoarseTailEmergency,
        true,
        || None,
    );
    assert!(too_big.is_none());
    assert_eq!(pool.coarse_reserve_free_for_class(true), before_res);
    assert_eq!(pool.free_tiles_for_class(true), 0);

    // Empty-heap reclamation relocates unmapped reserve tiles onto another partial heap so the
    // emptied heap seals back to the OS while keeping `coarse_reserve` intact.
    let mut pool2 = TilePool::with_coarse_reserve(8);
    pool2.add_heap_at(0, 16, true);
    pool2.refill_coarse_reserve(true, 16, 8);
    pool2.add_heap_at(1, 16, true);
    for _ in 0..4 {
        let _ = pool2.free_by_heap[1].pop().unwrap();
        pool2.free_total -= 1;
    }
    // Heap 0 has 8 reserve + 8 free (0 live tiles); Heap 1 has 4 live + 12 free.
    assert_eq!(pool2.coarse_reserve_free_for_class(true), 8);
    let reclaimed = pool2.reclaim_empty_heaps_with_meta(0, 16);
    assert_eq!(reclaimed.len(), 1);
    assert_eq!(reclaimed[0].0, 0, "heap 0 with 0 live tiles must seal after reserve relocates to heap 1");
    assert_eq!(pool2.coarse_reserve_free_for_class(true), 8, "coarse reserve must stay full");

    // On complete idle teardown (`keep_spare == 0` and zero live tiles anywhere in the class),
    // the last empty heap also seals cleanly to zero live heaps.
    let mut pool3 = TilePool::with_coarse_reserve(8);
    pool3.add_heap_at(0, 16, true);
    pool3.refill_coarse_reserve(true, 16, 8);
    let reclaimed_idle = pool3.reclaim_empty_heaps_with_meta(0, 16);
    assert_eq!(reclaimed_idle.len(), 1);
    assert_eq!(reclaimed_idle[0].0, 0);
    assert_eq!(pool3.coarse_reserve_free_for_class(true), 0);
}

#[test]
fn widened_coarse_tail_emergency_and_layer4c_16mib_cap() {
    assert_eq!(COARSE_TAIL_EMERGENCY_MAX_TILES, 4);
    assert_eq!(COARSE_EMERGENCY_OVER_OS_CAP_BYTES, 16 << 20);
    assert_eq!(parse_coarse_emergency_cap_bytes(None), 16 << 20);
    assert_eq!(parse_coarse_emergency_cap_bytes(Some("0")), 0);
    assert_eq!(parse_coarse_emergency_cap_bytes(Some("off")), 0);
    assert_eq!(parse_coarse_emergency_cap_bytes(Some("8")), 8 << 20);
    assert_eq!(parse_coarse_emergency_cap_bytes(Some("999")), 64 << 20);

    let default_cap = resolved_coarse_emergency_cap_bytes();
    {
        let _g = set_test_coarse_emergency_cap_bytes(8 << 20);
        assert_eq!(resolved_coarse_emergency_cap_bytes(), 8 << 20);
    }
    assert_eq!(resolved_coarse_emergency_cap_bytes(), default_cap);

    // `CoarseTailEmergency` applies strictly to `1..=4` tiles when the texture has 0 mapped mips.
    assert_eq!(pool_budget_policy_for_level_group(false, 0), PoolBudgetPolicy::Normal);
    for n in 1..=4 {
        assert_eq!(
            pool_budget_policy_for_level_group(false, n),
            PoolBudgetPolicy::CoarseTailEmergency,
            "zero-mapped group of {n} tiles must use CoarseTailEmergency"
        );
        assert_eq!(
            pool_budget_policy_for_level_group(true, n),
            PoolBudgetPolicy::Normal,
            "already-mapped texture must use Normal even for small {n}-tile groups"
        );
    }
    assert_eq!(pool_budget_policy_for_level_group(false, 5), PoolBudgetPolicy::Normal);
    assert_eq!(pool_budget_policy_for_level_group(false, 16), PoolBudgetPolicy::Normal);

    // Layer 4C bounded 16 MiB over-OS emergency quota strictly enforces cap and releases cleanly.
    let quota = CoarseEmergencyQuota::new();
    let chunk = COARSE_EMERGENCY_HEAP_PAGES as u64 * PAGE as u64;
    assert_eq!(chunk, 4 << 20);
    for step in 1..=4u64 {
        assert!(quota.try_claim(chunk, COARSE_EMERGENCY_OVER_OS_CAP_BYTES));
        assert_eq!(quota.used_bytes(), step * chunk);
    }
    assert!(
        !quota.try_claim(chunk, COARSE_EMERGENCY_OVER_OS_CAP_BYTES),
        "5th 4 MiB emergency heap must be refused at the 16 MiB cap"
    );
    assert_eq!(quota.snapshot(), (16 << 20, 4, 1));

    // Releasing one 4 MiB emergency heap frees exact headroom for one more claim, and excess
    // release saturates safely at zero.
    quota.release(chunk);
    assert_eq!(quota.used_bytes(), 12 << 20);
    assert!(quota.try_claim(chunk, COARSE_EMERGENCY_OVER_OS_CAP_BYTES));
    assert_eq!(quota.used_bytes(), 16 << 20);
    quota.release(64 << 20);
    assert_eq!(quota.used_bytes(), 0);
}

#[test]
fn untracked_srv_pinning_blocks_live_eviction_while_tracked_srvs_evict_in_two_phases() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    assert!(parse_live_mip_evict(None));
    assert!(parse_live_mip_evict(Some("1")));
    assert!(!parse_live_mip_evict(Some("0")));
    assert!(!parse_live_mip_evict(Some("off")));
    {
        let _g = set_test_live_mip_evict_enabled(false);
        assert!(!live_mip_evict_enabled());
    }

    // `TOUCH_UNTRACKED_SRV` bit must never collide with telemetry `TOUCH_*` flags.
    assert_eq!(TOUCH_UNTRACKED_SRV & (TOUCH_SRV | TOUCH_BARRIER | TOUCH_COPY | TOUCH_WRITE), 0);

    let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct SrvTrackReset;
    impl Drop for SrvTrackReset {
        fn drop(&mut self) {
            set_srv_tracking_for_test(false);
        }
    }
    set_srv_tracking_for_test(true);
    let _srv_track_reset = SrvTrackReset;
    let fake_res = 0xDEAD_BEEF_1230usize;
    clear_untracked_srv(fake_res);
    assert!(!is_untracked_srv_resource(fake_res));
    note_touch(fake_res, TOUCH_UNTRACKED_SRV);
    assert!(
        is_untracked_srv_resource(fake_res),
        "TOUCH_UNTRACKED_SRV must pin resource even when unregistered and tile telemetry is off"
    );
    clear_untracked_srv(fake_res);
    assert!(!is_untracked_srv_resource(fake_res));
    drop(_srv_track_reset);

    let mk_tex2d_srv = |most_detailed: u32, mip_levels: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: most_detailed,
                MipLevels: mip_levels,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let mip0_only = mk_tex2d_srv(0, 1);
    let full_chain = mk_tex2d_srv(0, 6);
    let buf_srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        ..Default::default()
    };
    assert!(!srv_can_clamp_to(6, Some(&mip0_only), 1));
    assert!(!srv_can_clamp_to(6, Some(&buf_srv), 1));
    assert!(srv_can_clamp_to(6, Some(&full_chain), 2));
    assert!(srv_can_clamp_to(6, None, 2));
    assert!(!srv_can_clamp_to(6, Some(&mk_tex2d_srv(0, 2)), 2));

    // Verify `TrackedSrvs` copy escape-hatch pins (`COPY_NON_SHARED` and `RAW_OVERWRITE`).
    let mut tracked = TrackedSrvs::default();
    let s0 = SrvSlot { heap_generation: 1, slot: 0 };
    let s_non_shared = SrvSlot { heap_generation: 2, slot: 0 };
    let words_ok = [1, 2, 3, 4, 5, 6, 7, 8];
    let words_raw = [9, 9, 9, 9, 9, 9, 9, 9];
    tracked.write(
        s0,
        Some(TrackedSrv {
            generation: 0,
            device: 1,
            resource: 0x1000,
            pc_srv: 10,
            shared_srv: 20,
            index: 1,
            desc: Some(full_chain),
            words: words_ok,
        }),
    );
    assert_eq!(tracked.slot_count_for_resource(0x1000), 1);
    assert_eq!(tracked.collect_entries_for_resource(0x1000).len(), 1);
    let (_, pins_non_shared) = tracked.copy_range_with_effects(
        1,
        &[(s0, 11, 0, 2, s_non_shared, true, false, words_ok, words_ok)],
    );
    assert_eq!(pins_non_shared, vec![(0x1000, crate::hle::d3d12x::real::ViewAtPinFlags::COPY_NON_SHARED)]);
    let (_, pins_raw) = tracked.copy_range_with_effects(
        1,
        &[(s0, 12, 22, 3, SrvSlot { heap_generation: 1, slot: 1 }, true, true, words_raw, words_raw)],
    );
    assert_eq!(pins_raw, vec![(0x1000, crate::hle::d3d12x::real::ViewAtPinFlags::RAW_OVERWRITE)]);

    // Build a 6-mip tiled texture with all 4 groups mapped: 16, 4, 1 standard + 1 packed tail.
    let base_refused_count = REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
    for g in &mut lv.groups {
        g.3 = true;
    }
    lv.min_srv_mip = Some(0);
    lv.last_activity_ms = 1_000;

    let fence_val = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut sm = LiveEvictStateMachine::new();
    let orig_srvs = [full_chain, full_chain];
    let mut live_srvs = orig_srvs;

    // 1. Fail closed when `untracked_srv == true`.
    assert_eq!(
        sm.begin_phase1(&mut lv, true, &mut live_srvs, 5_000, LIVE_MIP_EVICT_MIN_COLD_MS, 2, CoolingFence::from_test_atomic(fence_val.clone(), 1)),
        None,
        "untracked_srv=true must strictly block Phase-1 live fine-mip eviction"
    );
    assert_eq!(sm.phase, LiveEvictPhase::Idle);
    assert_eq!(lv.mapped_tiles(), 22);

    // 2. Fail closed when texture is still hot (< min_cold_ms).
    assert_eq!(
        sm.begin_phase1(&mut lv, false, &mut live_srvs, 1_500, LIVE_MIP_EVICT_MIN_COLD_MS, 2, CoolingFence::from_test_atomic(fence_val.clone(), 1)),
        None
    );

    // 3. Fail closed if any tracked SRV is single-mip mip-0 only.
    let mut mixed_srvs = [full_chain, mip0_only];
    assert_eq!(
        sm.begin_phase1(&mut lv, false, &mut mixed_srvs, 5_000, LIVE_MIP_EVICT_MIN_COLD_MS, 2, CoolingFence::from_test_atomic(fence_val.clone(), 1)),
        None
    );

    // 4. Phase 1 succeeds on cold tracked texture: clamps SRVs, arms pending_evict_cutoff & refused_min_mip.
    let cutoff = sm.begin_phase1(
        &mut lv,
        false,
        &mut live_srvs,
        5_000,
        LIVE_MIP_EVICT_MIN_COLD_MS,
        2,
        CoolingFence::from_test_atomic(fence_val.clone(), 5),
    );
    assert_eq!(cutoff, Some(2));
    assert_eq!(sm.phase, LiveEvictPhase::ClampedWaitingFence { target_cutoff: 2 });
    assert_eq!(lv.pending_evict_cutoff, 2);
    assert_eq!(lv.refused_min_mip, 2);
    for s in &live_srvs {
        assert_eq!(unsafe { s.Anonymous.Texture2D.ResourceMinLODClamp }, 2.0);
    }
    // Before GPU fence reaches 5, Phase 2 must NOT unmap any tile.
    assert_eq!(sm.poll_phase2(&mut lv, false), 0);
    assert_eq!(lv.mapped_tiles(), 22);

    // 5. Phase 2 completes once GPU fence reaches 5: frees 16 + 4 = 20 fine tiles, keeps coarsest 2 tiles resident.
    fence_val.store(5, std::sync::atomic::Ordering::Release);
    let freed = sm.poll_phase2(&mut lv, false);
    assert_eq!(freed, 20);
    assert_eq!(sm.phase, LiveEvictPhase::Evicted { evicted_min_mip: 2 });
    assert_eq!(lv.pending_evict_cutoff, 0);
    assert_eq!(lv.evicted_min_mip, 2);
    assert!(!lv.groups[0].3 && !lv.groups[1].3, "evicted fine mips 0..2 must be unmapped");
    assert!(lv.groups[2].3 && lv.groups[3].3, "coarsest resident mip + packed tail must stay 100% resident");
    assert_eq!(lv.finest_mapped_mip(), Some(2));
    assert_eq!(lv.mapped_tiles(), 2);

    // 6. Re-streaming finer mips lowers ResourceMinLODClamp back to 0.0 after tiles map & upload.
    lv.groups[1].3 = true;
    lv.groups[0].3 = true;
    sm.finish_restream(&mut lv, &orig_srvs, &mut live_srvs);
    assert_eq!(sm.phase, LiveEvictPhase::Idle);
    assert_eq!(lv.evicted_min_mip, 0);
    assert_eq!(lv.refused_min_mip, 0);
    for s in &live_srvs {
        assert_eq!(unsafe { s.Anonymous.Texture2D.ResourceMinLODClamp }, 0.0);
    }
    assert_eq!(
        REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed),
        base_refused_count
    );

    // 7. Late `untracked_srv = true` arriving while waiting on fence aborts Phase 2 cleanly without unmapping.
    let fence2 = Arc::new(std::sync::atomic::AtomicU64::new(0));
    assert_eq!(
        sm.begin_phase1(&mut lv, false, &mut live_srvs, 9_000, LIVE_MIP_EVICT_MIN_COLD_MS, 1, CoolingFence::from_test_atomic(fence2.clone(), 1)),
        Some(1)
    );
    fence2.store(1, std::sync::atomic::Ordering::Release);
    assert_eq!(sm.poll_phase2(&mut lv, true), 0);
    assert_eq!(lv.mapped_tiles(), 22);
    assert_eq!(lv.pending_evict_cutoff, 0);
    lv.set_refused_min_mip(0);
    assert_eq!(
        REFUSED_CLAMP_TEXTURE_COUNT.load(std::sync::atomic::Ordering::Relaxed),
        base_refused_count
    );
}

#[test]
fn draining_pool_selection_and_compaction_state_transitions() {
    let now = Instant::now();
    let pool_pages = 16u32;
    let mut pool = TilePool::with_coarse_reserve(0);
    // Heap 0: 10 free / 16 (62.5% free -> denser destination pool, NOT draining).
    // Heap 1: 12 free / 16 (75.0% free -> draining candidate, 4 live tiles).
    // Heap 2: 14 free / 16 (87.5% free -> draining candidate, 2 live tiles -> cheapest!).
    // Heap 3: 13 free / 16 (81.25% free) + 1 cooling tile -> excluded while cooling.
    // Heap 4: 16 free / 16 (100% empty) -> excluded (already directly sealable).
    for h in 0..5u32 {
        pool.add_heap_at(h, pool_pages, true);
    }
    let take_from_heap = |pool: &mut TilePool, h: usize, n: usize| -> Vec<Tile> {
        let mut tiles = Vec::with_capacity(n);
        for _ in 0..n {
            let t = pool.free_by_heap[h].pop().unwrap();
            pool.free_total -= 1;
            tiles.push((h as u32, t));
        }
        tiles
    };
    let _live0 = take_from_heap(&mut pool, 0, 6);
    let _live1 = take_from_heap(&mut pool, 1, 4);
    let live2 = take_from_heap(&mut pool, 2, 2);
    let live3 = take_from_heap(&mut pool, 3, 3);
    pool.push_cooling(live3[0], now);

    let cands = pool.draining_compaction_candidates(pool_pages);
    assert_eq!(cands.len(), 2, "only heaps 1 and 2 are >=75% free without cooling/reserve tiles");
    assert_eq!(
        cands[0],
        DrainingHeapCandidate { heap: 2, evictable: true, capacity: 16, free_tiles: 14, live_tiles: 2 }
    );
    assert_eq!(
        cands[1],
        DrainingHeapCandidate { heap: 1, evictable: true, capacity: 16, free_tiles: 12, live_tiles: 4 }
    );

    // A draining heap holding a `coarse_reserve` tile must also be excluded from compaction.
    pool.add_heap_at(5, pool_pages, true);
    let _live5 = take_from_heap(&mut pool, 5, 1);
    let res5 = take_from_heap(&mut pool, 5, 1);
    pool.coarse_reserve[1].extend(res5);
    let cands_with_reserve = pool.draining_compaction_candidates(pool_pages);
    assert!(cands_with_reserve.iter().all(|c| c.heap != 5));
    pool.coarse_reserve[1].clear();

    // Destination allocation draws strictly from denser pool (Heap 0), never from draining/empty heaps.
    let dst = pool
        .take_from_denser_pools(2, true, 2, pool_pages)
        .expect("denser heap 0 has 10 free tiles");
    assert_eq!(dst.len(), 2);
    assert!(dst.iter().all(|&(h, _)| h == 0), "all migrated destination tiles must land in denser heap 0");
    assert!(
        pool.take_from_denser_pools(99, true, 2, pool_pages).is_none(),
        "insufficient denser space must fail closed without touching draining heaps"
    );

    // Lock drained Heap 2, stamp its old tiles behind a `CoolingFence`, and drive `CompactionTracker`.
    let fence_val = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let copy_fence = CoolingFence::from_test_atomic(fence_val.clone(), 7);
    let mut tracker = CompactionTracker::new();
    assert_eq!(tracker.phase, CompactionPhase::Idle);
    assert!(tracker.begin_plan(2, live2.len()));
    assert_eq!(tracker.phase, CompactionPhase::Planned { src_heap: 2, live_tiles: 2 });
    assert!(tracker.mark_copying(live2.len(), copy_fence.clone()));
    assert_eq!(tracker.phase, CompactionPhase::Copying { src_heap: 2, migrated_tiles: 2 });

    pool.lock_draining_heap(2);
    for t in live2 {
        pool.push_cooling_fenced(t, now, copy_fence.clone());
    }
    // Locked Heap 2 must never be picked by fresh allocations while cooling.
    let fresh = pool
        .take_batch_with_policy(4, Some(2), true, now, pool_pages, 4, PoolBudgetPolicy::Bypass, false, || None)
        .unwrap();
    assert!(fresh.iter().all(|&(h, _)| h != 2));
    assert_eq!(tracker.poll(), CompactionPhase::Copying { src_heap: 2, migrated_tiles: 2 });

    // Once copy fence completes, tracker reaches `ReadyToReclaim` and Heap 2 seals even with `keep_spare = 1`.
    fence_val.store(7, std::sync::atomic::Ordering::Release);
    assert_eq!(tracker.poll(), CompactionPhase::ReadyToReclaim { src_heap: 2 });
    pool.drain_cooling(now);
    let reclaimed = pool.reclaim_empty_heaps_with_meta(1, pool_pages);
    assert!(reclaimed.iter().any(|&(h, _, _, _)| h == 2), "compacted drained heap 2 must seal back to OS");
    assert!(tracker.finish_reclaimed());
    assert_eq!(tracker.phase, CompactionPhase::Idle);

    // Device-removed / abort transitions cleanly to `RolledBack` and allows later planning.
    assert!(tracker.begin_plan(1, 4));
    tracker.rollback();
    assert_eq!(tracker.phase, CompactionPhase::RolledBack);
    assert!(tracker.begin_plan(1, 4));
}

#[test]
fn zero_mapped_refusals_per_interval_delta_and_mip_range_formatting() {
    let tracker = ZeroMappedRefusalDeltaTracker::new();
    assert_eq!(tracker.snapshot_for(0), (0, 0));
    assert_eq!(tracker.snapshot_for(3), (3, 3));
    assert_eq!(tracker.snapshot_for(3), (3, 0));
    assert_eq!(tracker.snapshot_for(10), (10, 7));
    tracker.reset(10);
    assert_eq!(tracker.snapshot_for(12), (12, 2));

    // Verify global `zero_mapped_refusals_snapshot()` / `zero_mapped_refusals_total()` delta contract.
    {
        let _lock = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved = ZERO_MAPPED_REFUSALS.load(std::sync::atomic::Ordering::Relaxed);
        let _ = zero_mapped_refusals_snapshot(); // establish clean baseline == saved
        ZERO_MAPPED_REFUSALS.fetch_add(5, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(zero_mapped_refusals_total(), saved + 5);
        assert_eq!(zero_mapped_refusals_snapshot(), (saved + 5, 5));
        assert_eq!(zero_mapped_refusals_snapshot(), (saved + 5, 0));
        ZERO_MAPPED_REFUSALS.store(saved, std::sync::atomic::Ordering::Relaxed);
        let _ = zero_mapped_refusals_snapshot();
    }

    // Verify Codex #2288 mapped mip-range formatter.
    let mut lv = Levels::new(&[(0, 16), (16, 4), (20, 1)], Some((21, 1)), 22, 6).unwrap();
    assert_eq!(format_mapped_mip_range(&lv), "none");
    lv.groups[3].3 = true;
    assert_eq!(format_mapped_mip_range(&lv), "3..6");
    lv.groups[1].3 = true;
    lv.groups[2].3 = true;
    assert_eq!(format_mapped_mip_range(&lv), "1..6");
    lv.groups[0].3 = true;
    assert_eq!(format_mapped_mip_range(&lv), "0..6");
}
